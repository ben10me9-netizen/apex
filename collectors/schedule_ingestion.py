"""Read-only NBA/NFL schedule and results planning using ESPN."""

import argparse
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any

import requests

from database.path import get_database_path
from sports_data.espn_client import ESPNClient

logger = logging.getLogger(__name__)

SPORT_PATHS = {"nba": "basketball", "nfl": "football"}
DEFAULT_DAYS = 7

SEASON_MONTH_RANGES = {
    "nba": {
        "2026-27": (date(2026, 10, 1), date(2027, 6, 30)),
        "2025-26": (date(2025, 10, 1), date(2026, 6, 30)),
        "2024-25": (date(2024, 10, 1), date(2025, 6, 30)),
        "2023-24": (date(2023, 10, 1), date(2024, 6, 30)),
    },
    "nfl": {
        "2026": (date(2026, 9, 1), date(2027, 2, 28)),
        "2025": (date(2025, 9, 1), date(2026, 2, 28)),
        "2024": (date(2024, 9, 1), date(2025, 2, 28)),
        "2023": (date(2023, 9, 1), date(2024, 2, 29)),
    },
}


class ScheduleIngestionError(ValueError):
    """Raised when schedule data cannot be safely ingested."""


@dataclass(frozen=True)
class ScheduleTeam:
    team_id: int
    league_key: str
    espn_team_id: str
    team_name: str

    @property
    def source_team_id(self) -> str:
        prefix = f"{self.league_key}:"
        if not self.espn_team_id.startswith(prefix):
            raise ScheduleIngestionError(
                f"Team {self.team_id} has invalid ESPN ID {self.espn_team_id!r}"
            )
        source_id = self.espn_team_id[len(prefix):].strip()
        if not source_id:
            raise ScheduleIngestionError(
                f"Team {self.team_id} has an empty ESPN team ID"
            )
        return source_id


@dataclass(frozen=True)
class ScheduleEvent:
    league_key: str
    espn_event_id: str
    event_date_utc: str
    home_team_id: int
    away_team_id: int
    status: str | None
    score_home: int | None
    score_away: int | None
    raw_response: dict[str, Any]


@dataclass
class SchedulePlan:
    summary: dict[str, dict[str, int]]
    actions: list[dict[str, Any]]
    raw_responses: list[dict[str, Any]]
    errors: list[str]
    skipped: list[str]

    @property
    def ready(self) -> bool:
        return not self.errors

    def report(self, database_path: Path, start: date, end: date) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "dry_run": True,
            "database_path": str(database_path),
            "date_range": {
                "start": start.isoformat(),
                "end": end.isoformat(),
            },
            "leagues": self.summary,
            "skipped": self.skipped,
            "errors": self.errors,
        }


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _int_score(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def iso_utc(value: Any) -> str | None:
    text = _text(value)
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    except (TypeError, ValueError):
        return None


def load_team_map(connection: sqlite3.Connection) -> dict[str, dict[str, ScheduleTeam]]:
    rows = connection.execute(
        """SELECT t.team_id, l.league_key, t.espn_team_id, t.team_name
           FROM teams AS t
           JOIN leagues AS l ON l.league_id = t.league_id
           WHERE l.league_key IN ('nba', 'nfl')
           ORDER BY l.league_key, t.team_id"""
    ).fetchall()
    result = {"nba": {}, "nfl": {}}
    for row in rows:
        team = ScheduleTeam(
            team_id=row["team_id"],
            league_key=row["league_key"],
            espn_team_id=row["espn_team_id"] or "",
            team_name=row["team_name"] or "",
        )
        source_id = team.source_team_id
        if source_id in result[team.league_key]:
            raise ScheduleIngestionError(
                f"Duplicate ESPN team ID {source_id!r} for {team.league_key}"
            )
        result[team.league_key][source_id] = team
    for league, team_map in result.items():
        expected = 30 if league == "nba" else 32
        if len(team_map) != expected:
            raise ScheduleIngestionError(
                f"Expected {expected} {league.upper()} team mappings; "
                f"found {len(team_map)}"
            )
    return result


def parse_status(event: dict[str, Any]) -> tuple[str | None, bool]:
    status = event.get("status")
    if not isinstance(status, dict):
        return None, False
    status_type = status.get("type")
    if not isinstance(status_type, dict):
        description = _text(status.get("description"))
        return description, False
    description = (
        _text(status_type.get("description"))
        or _text(status_type.get("name"))
        or _text(status_type.get("detail"))
    )
    state = (_text(status_type.get("state")) or "").lower()
    name = (_text(status_type.get("name")) or "").lower()
    completed = bool(status_type.get("completed")) or state == "post"
    return description or name or state or None, completed


def parse_schedule_payload(
    payload: dict[str, Any],
    league_key: str,
    team_map: dict[str, ScheduleTeam],
) -> list[ScheduleEvent]:
    if not isinstance(payload, dict):
        raise ScheduleIngestionError("ESPN scoreboard response is not a JSON object")
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        raise ScheduleIngestionError("ESPN scoreboard response has no events array")

    parsed = []
    seen_ids = set()
    for event in raw_events:
        if not isinstance(event, dict):
            continue
        source_event_id = _text(event.get("id"))
        if not source_event_id:
            continue
        if source_event_id in seen_ids:
            continue
        seen_ids.add(source_event_id)

        competitions = event.get("competitions")
        if not isinstance(competitions, list) or not competitions:
            continue
        competition = competitions[0]
        if not isinstance(competition, dict):
            continue

        event_date = iso_utc(
            competition.get("date")
            or event.get("date")
            or competition.get("startDate")
        )
        competitors = competition.get("competitors")
        if not isinstance(competitors, list):
            continue

        home_team_id = None
        away_team_id = None
        home_score = None
        away_score = None
        for competitor in competitors:
            if not isinstance(competitor, dict):
                continue
            team = competitor.get("team")
            if not isinstance(team, dict):
                continue
            source_team_id = _text(team.get("id"))
            if not source_team_id or source_team_id not in team_map:
                continue
            team_record = team_map[source_team_id]
            score = _int_score(competitor.get("score"))
            home_away = (_text(competitor.get("homeAway")) or "").lower()
            if home_away == "home":
                home_team_id = team_record.team_id
                home_score = score
            elif home_away == "away":
                away_team_id = team_record.team_id
                away_score = score

        if event_date is None or home_team_id is None or away_team_id is None:
            continue
        status, _ = parse_status(event)
        parsed.append(
            ScheduleEvent(
                league_key=league_key,
                espn_event_id=source_event_id,
                event_date_utc=event_date,
                home_team_id=home_team_id,
                away_team_id=away_team_id,
                status=status,
                score_home=home_score,
                score_away=away_score,
                raw_response=event,
            )
        )
    return parsed


def build_scoreboard_url(league_key: str, day: date) -> str:
    sport_path = SPORT_PATHS[league_key]
    return (
        "https://site.api.espn.com/apis/site/v2/sports/"
        f"{sport_path}/{league_key}/scoreboard"
        f"?dates={day.strftime('%Y%m%d')}&limit=1000"
    )


def build_month_scoreboard_url(league_key: str, month: date) -> str:
    sport_path = SPORT_PATHS[league_key]
    return (
        "https://site.api.espn.com/apis/site/v2/sports/"
        f"{sport_path}/{league_key}/scoreboard"
        f"?dates={month.strftime('%Y%m')}&limit=1000"
    )


def iter_month_starts(start: date, end: date):
    current = date(start.year, start.month, 1)
    while current <= end:
        yield current
        if current.month == 12:
            current = date(current.year + 1, 1, 1)
        else:
            current = date(current.year, current.month + 1, 1)


def fetch_monthly_schedule_range(
    client: ESPNClient,
    league_key: str,
    team_map: dict[str, ScheduleTeam],
    start: date,
    end: date,
) -> tuple[list[ScheduleEvent], list[str], list[str]]:
    events = []
    errors = []
    skipped = []
    seen_ids = set()
    for month in iter_month_starts(start, end):
        url = build_month_scoreboard_url(league_key, month)
        try:
            payload = client.get(url)
            month_events = parse_schedule_payload(payload, league_key, team_map)
        except (requests.exceptions.RequestException, ScheduleIngestionError, ValueError) as exc:
            errors.append(f"{league_key.upper()} {month.strftime('%Y-%m')}: {exc}")
            continue
        for event in month_events:
            if event.espn_event_id in seen_ids:
                continue
            seen_ids.add(event.espn_event_id)
            events.append(event)
    return events, errors, skipped


def fetch_schedule_range(
    client: ESPNClient,
    league_key: str,
    team_map: dict[str, ScheduleTeam],
    start: date,
    end: date,
) -> tuple[list[ScheduleEvent], list[str], list[str]]:
    events = []
    errors = []
    skipped = []
    current = start
    seen_ids = set()
    while current <= end:
        url = build_scoreboard_url(league_key, current)
        try:
            payload = client.get(url)
            day_events = parse_schedule_payload(payload, league_key, team_map)
        except (requests.exceptions.RequestException, ScheduleIngestionError, ValueError) as exc:
            errors.append(f"{league_key.upper()} {current.isoformat()}: {exc}")
            current += timedelta(days=1)
            continue

        for event in day_events:
            if event.espn_event_id in seen_ids:
                continue
            seen_ids.add(event.espn_event_id)
            events.append(event)
        current += timedelta(days=1)
    return events, errors, skipped


def build_schedule_plan(
    connection: sqlite3.Connection,
    nba_events: list[ScheduleEvent],
    nfl_events: list[ScheduleEvent],
    nba_errors: list[str],
    nfl_errors: list[str],
) -> SchedulePlan:
    errors = list(nba_errors) + list(nfl_errors)
    skipped = []
    summary = {
        league: {
            "fetched": 0,
            "unique": 0,
            "inserts": 0,
            "updates": 0,
            "unchanged": 0,
            "skipped": 0,
        }
        for league in ("nba", "nfl")
    }

    league_rows = {
        row["league_key"]: row
        for row in connection.execute(
            """SELECT l.league_id, l.league_key, s.sport_id
               FROM leagues AS l
               JOIN sports AS s ON s.sport_id = l.sport_id
               WHERE l.league_key IN ('nba', 'nfl')"""
        ).fetchall()
    }
    existing = {
        row["espn_event_id"]: row
        for row in connection.execute(
            """SELECT event_id, espn_event_id, league_id, home_team_id,
                      away_team_id, sport_id, event_date_utc, status,
                      score_home, score_away
               FROM events
               WHERE espn_event_id IS NOT NULL"""
        ).fetchall()
    }

    actions = []
    raw_responses = []
    seen_event_ids = set()
    for events in (nba_events, nfl_events):
        for event in events:
            league_key = event.league_key
            summary[league_key]["fetched"] += 1
            if event.espn_event_id in seen_event_ids:
                continue
            seen_event_ids.add(event.espn_event_id)

            status_lower = (event.status or "").lower()
            postponed_or_cancelled = (
                "postpon" in status_lower
                or "cancel" in status_lower
                or "cancell" in status_lower
            )

            _, completed = parse_status(event.raw_response)
            if completed and (event.score_home is None or event.score_away is None):
                summary[league_key]["skipped"] += 1
                skipped.append(
                    f"{league_key.upper()} event {event.espn_event_id}: "
                    "completed game is missing one or both scores"
                )
                continue
            if (
                current_existing := existing.get(event.espn_event_id)
            ) is not None:
                existing_is_final = (
                    (_text(current_existing["status"]) or "").lower().find("final") >= 0
                )
                incoming_is_incomplete = (
                    event.score_home is None
                    or event.score_away is None
                    or (
                        not completed
                        and event.score_home == 0
                        and event.score_away == 0
                    )
                )
                if existing_is_final and incoming_is_incomplete:
                    summary[league_key]["skipped"] += 1
                    skipped.append(
                        f"{league_key.upper()} event {event.espn_event_id}: "
                        "refused to replace final scores with incomplete scores"
                    )
                    continue
            if event.home_team_id == event.away_team_id:
                summary[league_key]["skipped"] += 1
                skipped.append(
                    f"{league_key.upper()} event {event.espn_event_id}: "
                    "home and away team are the same"
                )
                continue

            summary[league_key]["unique"] += 1
            if league_key not in league_rows:
                summary[league_key]["skipped"] += 1
                skipped.append(
                    f"{league_key.upper()} event {event.espn_event_id}: "
                    "local league mapping is missing"
                )
                continue

            league_row = league_rows[league_key]
            current = existing.get(event.espn_event_id)
            if current is None:
                action = "insert"
            else:
                changes = (
                    current["league_id"] != league_row["league_id"]
                    or current["home_team_id"] != event.home_team_id
                    or current["away_team_id"] != event.away_team_id
                    or current["sport_id"] != league_row["sport_id"]
                    or current["event_date_utc"] != event.event_date_utc
                    or current["status"] != event.status
                    or (
                        not postponed_or_cancelled
                        and (
                            current["score_home"] != event.score_home
                            or current["score_away"] != event.score_away
                        )
                    )
                )
                action = "update" if changes else "unchanged"

            summary[league_key][
                "inserts" if action == "insert"
                else "updates" if action == "update"
                else "unchanged"
            ] += 1
            actions.append(
                {
                    "action": action,
                    "league_id": league_row["league_id"],
                    "sport_id": league_row["sport_id"],
                    **{
                        key: value
                        for key, value in event.__dict__.items()
                        if key != "raw_response"
                    },
                    "event_id": current["event_id"] if current else None,
                }
            )
            raw_responses.append(
                {
                    "espn_event_id": event.espn_event_id,
                    "raw_json": json.dumps(
                        event.raw_response,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                    "source": f"espn_{league_key}_scoreboard",
                }
            )

    return SchedulePlan(
        summary=summary,
        actions=actions,
        raw_responses=raw_responses,
        errors=errors,
        skipped=skipped,
    )


def run_schedule_dry_run(
    start: date,
    end: date,
    database_path: str | Path | None = None,
    client: ESPNClient | None = None,
) -> dict[str, Any]:
    if end < start:
        raise ScheduleIngestionError("Schedule end date cannot precede start date")

    path = Path(database_path).resolve() if database_path else get_database_path()
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        team_maps = load_team_map(connection)
    finally:
        connection.close()

    roster_client = client or ESPNClient(
        timeout=15,
        max_retries=2,
        request_interval=0.2,
    )
    nba_events, nba_errors, _ = fetch_schedule_range(
        roster_client, "nba", team_maps["nba"], start, end
    )
    nfl_events, nfl_errors, _ = fetch_schedule_range(
        roster_client, "nfl", team_maps["nfl"], start, end
    )

    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        plan = build_schedule_plan(
            connection,
            nba_events,
            nfl_events,
            nba_errors,
            nfl_errors,
        )
    finally:
        connection.close()
    return plan.report(path, start, end)


def run_history_dry_run(
    database_path: str | Path | None = None,
    client: ESPNClient | None = None,
) -> dict[str, Any]:
    path = Path(database_path).resolve() if database_path else get_database_path()
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        team_maps = load_team_map(connection)
    finally:
        connection.close()

    roster_client = client or ESPNClient(
        timeout=15,
        max_retries=2,
        request_interval=0.2,
    )
    nba_events = []
    nfl_events = []
    all_errors = []
    season_coverage = {}

    for league in ("nba", "nfl"):
        season_coverage[league] = {}
        for season_name, (start, end) in SEASON_MONTH_RANGES[league].items():
            events, errors, skipped = fetch_monthly_schedule_range(
                roster_client,
                league,
                team_maps[league],
                start,
                end,
            )
            season_coverage[league][season_name] = {
                "start": start.isoformat(),
                "end": end.isoformat(),
                "events": len(events),
                "errors": len(errors),
                "skipped": len(skipped),
            }
            all_errors.extend(errors)
            if league == "nba":
                nba_events.extend(events)
            else:
                nfl_events.extend(events)

    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        plan = build_schedule_plan(
            connection,
            nba_events,
            nfl_events,
            all_errors,
            [],
        )
    finally:
        connection.close()

    report = plan.report(
        path,
        min(
            season_range[0]
            for ranges in SEASON_MONTH_RANGES.values()
            for season_range in ranges.values()
        ),
        max(
            season_range[1]
            for ranges in SEASON_MONTH_RANGES.values()
            for season_range in ranges.values()
        ),
    )
    report["coverage"] = season_coverage
    report["mode"] = "history_dry_run"
    return report


def _record_failed_batch(
    database_path: Path,
    league: str,
    month: date,
    error: str,
    records_processed: int = 0,
) -> None:
    connection = sqlite3.connect(database_path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute(
            """INSERT INTO collection_runs
               (sport_key, run_type, status, records_processed, records_inserted,
                records_updated, records_failed, start_utc, end_utc,
                source_list, notes)
               VALUES (?, 'schedule_ingestion', 'failed', ?, 0, 0, 1,
                       datetime('now'), datetime('now'), 'espn', ?)""",
            (
                league,
                records_processed,
                f"{month.strftime('%Y-%m')}: {error}",
            ),
        )
        connection.commit()
    finally:
        connection.close()


def run_history_import(
    database_path: str | Path | None = None,
    client: ESPNClient | None = None,
) -> dict[str, Any]:
    path = Path(database_path).resolve() if database_path else get_database_path()
    roster_client = client or ESPNClient(
        timeout=15,
        max_retries=2,
        request_interval=0.2,
    )

    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        team_maps = load_team_map(connection)
    finally:
        connection.close()

    totals = {
        league: {
            "batches": 0,
            "failed_batches": 0,
            "fetched": 0,
            "unique": 0,
            "inserts": 0,
            "updates": 0,
            "unchanged": 0,
            "skipped": 0,
        }
        for league in ("nba", "nfl")
    }
    failures = []

    for league in ("nba", "nfl"):
        for season_name, (start, end) in SEASON_MONTH_RANGES[league].items():
            for month in iter_month_starts(start, end):
                totals[league]["batches"] += 1
                try:
                    events, fetch_errors, skipped = fetch_monthly_schedule_range(
                        roster_client,
                        league,
                        team_maps[league],
                        date(month.year, month.month, 1),
                        date(
                            month.year,
                            month.month,
                            (
                                29
                                if month.month == 2
                                and month.year % 4 == 0
                                and (
                                    month.year % 100 != 0
                                    or month.year % 400 == 0
                                )
                                else 28
                            ),
                        )
                        if month.month == 2
                        else (
                            date(month.year, month.month, 30)
                            if month.month in (4, 6, 9, 11)
                            else date(month.year, month.month, 31)
                        ),
                    )
                    if fetch_errors:
                        raise ScheduleIngestionError("; ".join(fetch_errors))

                    write_connection = sqlite3.connect(path)
                    write_connection.row_factory = sqlite3.Row
                    try:
                        write_connection.execute("PRAGMA foreign_keys = ON")
                        write_connection.execute("BEGIN IMMEDIATE")
                        nba_events = events if league == "nba" else []
                        nfl_events = events if league == "nfl" else []
                        plan = build_schedule_plan(
                            write_connection,
                            nba_events,
                            nfl_events,
                            [],
                            [],
                        )
                        if not plan.ready:
                            raise ScheduleIngestionError(
                                "; ".join(plan.errors)
                            )
                        _apply_schedule_plan(write_connection, plan)
                        foreign_key_errors = write_connection.execute(
                            "PRAGMA foreign_key_check"
                        ).fetchall()
                        if foreign_key_errors:
                            raise ScheduleIngestionError(
                                f"Foreign-key violations: {foreign_key_errors}"
                            )
                        write_connection.commit()
                    except Exception:
                        write_connection.rollback()
                        raise
                    finally:
                        write_connection.close()

                    counts = plan.summary[league]
                    totals[league]["fetched"] += counts["fetched"]
                    totals[league]["unique"] += counts["unique"]
                    totals[league]["inserts"] += counts["inserts"]
                    totals[league]["updates"] += counts["updates"]
                    totals[league]["unchanged"] += counts["unchanged"]
                    totals[league]["skipped"] += counts["skipped"]
                except Exception as exc:
                    message = (
                        f"{league.upper()} {season_name} "
                        f"{month.strftime('%Y-%m')}: {exc}"
                    )
                    failures.append(message)
                    totals[league]["failed_batches"] += 1
                    try:
                        _record_failed_batch(
                            path,
                            league,
                            month,
                            str(exc),
                            totals[league].get("fetched", 0),
                        )
                    except Exception as record_exc:
                        failures.append(
                            f"{league.upper()} {month.strftime('%Y-%m')} "
                            f"failure could not be recorded: {record_exc}"
                        )

    return {
        "ready": not failures,
        "database_path": str(path),
        "totals": totals,
        "failures": failures,
    }


def _apply_schedule_plan(connection: sqlite3.Connection, plan: SchedulePlan) -> dict[str, int]:
    if not plan.ready:
        raise ScheduleIngestionError(
            "Refusing to write an invalid schedule plan: " + "; ".join(plan.errors)
        )

    started = datetime.now(timezone.utc)
    run_ids: dict[str, int] = {}
    for league in ("nba", "nfl"):
        counts = plan.summary[league]
        if counts["fetched"] == 0:
            continue
        cursor = connection.execute(
            """INSERT INTO collection_runs
               (sport_key, run_type, status, records_processed, records_inserted,
                records_updated, records_failed, start_utc, source_list)
               VALUES (?, 'schedule_ingestion', 'running', ?, ?, ?, ?, datetime('now'), 'espn')""",
            (
                league,
                counts["fetched"],
                counts["inserts"],
                counts["updates"],
                counts["skipped"],
            ),
        )
        run_ids[league] = cursor.lastrowid

    for action in plan.actions:
        if action["action"] == "insert":
            connection.execute(
                """INSERT INTO events
                   (espn_event_id, league_id, home_team_id, away_team_id, sport_id,
                    event_date_utc, status, score_home, score_away, date_added, last_updated)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    action["espn_event_id"],
                    action["league_id"],
                    action["home_team_id"],
                    action["away_team_id"],
                    action["sport_id"],
                    action["event_date_utc"],
                    action["status"],
                    action["score_home"],
                    action["score_away"],
                    started.isoformat(),
                    started.isoformat(),
                ),
            )
        elif action["action"] == "update":
            cursor = connection.execute(
                """UPDATE events
                   SET league_id = ?, home_team_id = ?, away_team_id = ?, sport_id = ?,
                       event_date_utc = ?, status = ?, score_home = ?, score_away = ?,
                       last_updated = ?
                   WHERE event_id = ? AND espn_event_id = ?""",
                (
                    action["league_id"],
                    action["home_team_id"],
                    action["away_team_id"],
                    action["sport_id"],
                    action["event_date_utc"],
                    action["status"],
                    action["score_home"],
                    action["score_away"],
                    datetime.now(timezone.utc).isoformat(),
                    action["event_id"],
                    action["espn_event_id"],
                ),
            )
            if cursor.rowcount != 1:
                raise ScheduleIngestionError(
                    f"Event update no longer matches ESPN ID {action['espn_event_id']}"
                )

    for response in plan.raw_responses:
        league = response["source"].removeprefix("espn_").removesuffix("_scoreboard")
        event_row = connection.execute(
            "SELECT event_id FROM events WHERE espn_event_id = ?",
            (response["espn_event_id"],),
        ).fetchone()
        record_id = event_row[0] if event_row is not None else None
        connection.execute(
            """INSERT INTO raw_responses
               (table_name, record_id, run_id, raw_json, retrieval_timestamp, source)
               VALUES ('events', ?, ?, ?, ?, ?)""",
            (
                record_id,
                run_ids[league],
                response["raw_json"],
                response["retrieved_at"],
                response["source"],
            ),
        )

    finished = datetime.now(timezone.utc)
    for run_id in run_ids.values():
        connection.execute(
            """UPDATE collection_runs
               SET status = 'success', end_utc = ?, duration_seconds = ?
               WHERE run_id = ?""",
            (
                finished.isoformat(),
                int((finished - started).total_seconds()),
                run_id,
            ),
        )
    return run_ids


def run_schedule_import(
    start: date,
    end: date,
    database_path: str | Path | None = None,
    client: ESPNClient | None = None,
) -> dict[str, Any]:
    report = run_schedule_dry_run(
        start=start,
        end=end,
        database_path=database_path,
        client=client,
    )
    if not report["ready"]:
        return report

    path = Path(database_path).resolve() if database_path else get_database_path()
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN IMMEDIATE")

        team_maps = load_team_map(connection)
        roster_client = client or ESPNClient(
            timeout=15,
            max_retries=2,
            request_interval=0.2,
        )
        nba_events, nba_errors, _ = fetch_schedule_range(
            roster_client, "nba", team_maps["nba"], start, end
        )
        nfl_events, nfl_errors, _ = fetch_schedule_range(
            roster_client, "nfl", team_maps["nfl"], start, end
        )
        plan = build_schedule_plan(
            connection,
            nba_events,
            nfl_events,
            nba_errors,
            nfl_errors,
        )
        if not plan.ready:
            raise ScheduleIngestionError(
                "Refusing import: " + "; ".join(plan.errors)
            )

        run_ids = _apply_schedule_plan(connection, plan)
        foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
        if foreign_key_errors:
            raise ScheduleIngestionError(
                f"Foreign-key violations after import: {foreign_key_errors}"
            )

        raw_count = connection.execute(
            "SELECT COUNT(*) FROM raw_responses WHERE run_id IN (?, ?)",
            (run_ids["nba"], run_ids["nfl"]),
        ).fetchone()[0]
        if raw_count != len(plan.raw_responses):
            raise ScheduleIngestionError(
                f"Expected {len(plan.raw_responses)} raw responses; stored {raw_count}"
            )
        connection.commit()
        report["persisted"] = True
        report["leagues"] = plan.summary
        report["skipped"] = plan.skipped
        report["errors"] = plan.errors
        return report
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dry-run NBA/NFL ESPN schedule and results collection."
    )
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument(
        "--history",
        action="store_true",
        help="Dry-run current and prior four season coverage.",
    )
    args = parser.parse_args()
    if args.history:
        report = run_history_dry_run()
        print(json.dumps(report, indent=2))
        return 0 if report["ready"] else 1
    end = args.end or date.today()
    start = args.start or (end - timedelta(days=DEFAULT_DAYS - 1))
    report = run_schedule_dry_run(start=start, end=end)
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
