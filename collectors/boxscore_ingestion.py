"""Read-only ESPN team/player box-score parsing and no-write planning."""

import argparse
from dataclasses import dataclass
import json
import sqlite3
from pathlib import Path
from typing import Any

import requests

from database.path import get_database_path
from sports_data.espn_client import ESPNClient


SPORT_PATHS = {"nba": "basketball/nba", "nfl": "football/nfl"}


class BoxScoreError(ValueError):
    """Raised when a box-score response cannot be safely parsed."""


@dataclass(frozen=True)
class TeamBoxScore:
    league_key: str
    espn_team_id: str
    local_team_id: int | None
    home_away: str | None
    statistics: dict[str, str]


@dataclass(frozen=True)
class PlayerBoxScore:
    league_key: str
    espn_player_id: str
    category: str
    local_player_id: int | None
    espn_team_id: str
    local_team_id: int | None
    display_name: str | None
    jersey: str | None
    position: str | None
    statistics: dict[str, str]


@dataclass
class BoxScorePlan:
    event_id: str
    league_key: str
    team_stats: list[TeamBoxScore]
    player_stats: list[PlayerBoxScore]
    missing_team_mappings: list[str]
    missing_player_mappings: list[str]
    raw_response: dict[str, Any]
    errors: list[str]

    @property
    def ready(self) -> bool:
        return not self.errors


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _statistics_by_name(items: list[Any]) -> dict[str, str]:
    statistics = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        name = (
            _text(item.get("name"))
            or _text(item.get("label"))
            or _text(item.get("abbreviation"))
        )
        if not name:
            continue
        display_value = item.get("displayValue")
        if display_value is None:
            display_value = item.get("value")
        statistics[name] = _text(display_value) or ""
    return statistics


def parse_team_box_scores(
    payload: dict[str, Any],
    league_key: str,
    team_map: dict[str, int],
) -> list[TeamBoxScore]:
    boxscore = payload.get("boxscore")
    if not isinstance(boxscore, dict):
        raise BoxScoreError("Summary response has no boxscore object")
    teams = boxscore.get("teams")
    if not isinstance(teams, list):
        raise BoxScoreError("Boxscore has no teams array")

    parsed = []
    seen_team_ids = set()
    for team_block in teams:
        if not isinstance(team_block, dict):
            continue
        team = team_block.get("team")
        if not isinstance(team, dict):
            continue
        source_team_id = _text(team.get("id"))
        if not source_team_id:
            raise BoxScoreError("Team box-score block has no ESPN team ID")
        if source_team_id in seen_team_ids:
            raise BoxScoreError(
                f"Duplicate team box-score block for ESPN team ID {source_team_id}"
            )
        seen_team_ids.add(source_team_id)
        statistics = team_block.get("statistics")
        parsed.append(
            TeamBoxScore(
                league_key=league_key,
                espn_team_id=source_team_id,
                local_team_id=team_map.get(source_team_id),
                home_away=_text(team_block.get("homeAway")),
                statistics=(
                    _statistics_by_name(statistics)
                    if isinstance(statistics, list)
                    else {}
                ),
            )
        )
    if not parsed:
        raise BoxScoreError("Boxscore contains no team blocks")
    return parsed


def parse_player_box_scores(
    payload: dict[str, Any],
    league_key: str,
    team_map: dict[str, int],
    player_map: dict[str, int],
) -> tuple[list[PlayerBoxScore], list[str]]:
    boxscore = payload.get("boxscore")
    if not isinstance(boxscore, dict):
        raise BoxScoreError("Summary response has no boxscore object")
    player_groups = boxscore.get("players")
    if not isinstance(player_groups, list):
        raise BoxScoreError("Boxscore has no player groups")

    parsed = []
    missing = []
    seen_athlete_ids = set()
    for group in player_groups:
        if not isinstance(group, dict):
            continue
        team = group.get("team")
        if not isinstance(team, dict):
            continue
        source_team_id = _text(team.get("id"))
        if not source_team_id:
            raise BoxScoreError("Player box-score group has no ESPN team ID")
        local_team_id = team_map.get(source_team_id)

        categories = group.get("statistics")
        if not isinstance(categories, list):
            continue
        for category in categories:
            if not isinstance(category, dict):
                continue
            category_name = (
                _text(category.get("name"))
                or _text(category.get("text"))
                or "general"
            )
            names = category.get("names")
            labels = category.get("labels")
            keys = category.get("keys")
            if not isinstance(names, list):
                names = []
            if not isinstance(labels, list):
                labels = []
            if not isinstance(keys, list):
                keys = []

            athletes = category.get("athletes")
            if not isinstance(athletes, list):
                continue
            for athlete_row in athletes:
                if not isinstance(athlete_row, dict):
                    continue
                athlete = athlete_row.get("athlete")
                if not isinstance(athlete, dict):
                    continue
                source_player_id = _text(athlete.get("id"))
                if not source_player_id:
                    continue
                espn_player_id = f"{league_key}:{source_player_id}"
                athlete_key = (category_name, source_player_id)
                if athlete_key in seen_athlete_ids:
                    continue
                seen_athlete_ids.add(athlete_key)
                local_player_id = player_map.get(espn_player_id)
                if local_player_id is None:
                    missing.append(espn_player_id)

                stats = athlete_row.get("stats")
                if not isinstance(stats, list):
                    stats = []
                stat_values = {}
                column_names = names or labels or keys
                for index, value in enumerate(stats):
                    if index < len(column_names):
                        stat_name = _text(column_names[index])
                    elif index < len(labels):
                        stat_name = _text(labels[index])
                    else:
                        stat_name = f"stat_{index}"
                    if stat_name:
                        stat_values[stat_name] = _text(value) or ""

                position = athlete.get("position")
                if isinstance(position, dict):
                    position = (
                        _text(position.get("abbreviation"))
                        or _text(position.get("displayName"))
                        or _text(position.get("name"))
                    )

                parsed.append(
                    PlayerBoxScore(
                        league_key=league_key,
                        espn_player_id=espn_player_id,
                        category=category_name,
                        local_player_id=local_player_id,
                        espn_team_id=source_team_id,
                        local_team_id=local_team_id,
                        display_name=_text(athlete.get("displayName")),
                        jersey=_text(athlete.get("jersey")),
                        position=_text(position),
                        statistics=stat_values,
                    )
                )
    return parsed, sorted(set(missing))


def load_boxscore_maps(
    connection: sqlite3.Connection,
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, int]]]:
    team_maps = {"nba": {}, "nfl": {}}
    player_maps = {"nba": {}, "nfl": {}}
    team_rows = connection.execute(
        """SELECT t.team_id, l.league_key, t.espn_team_id
           FROM teams AS t JOIN leagues AS l ON l.league_id=t.league_id
           WHERE l.league_key IN ('nba','nfl')"""
    ).fetchall()
    for row in team_rows:
        espn_team_id = row["espn_team_id"] or ""
        prefix = f"{row['league_key']}:"
        if espn_team_id.startswith(prefix):
            source_id = espn_team_id[len(prefix):]
            team_maps[row["league_key"]][source_id] = row["team_id"]

    player_rows = connection.execute(
        """SELECT player_id, espn_player_id, sport_key
           FROM players
           WHERE espn_player_id IS NOT NULL
             AND lower(trim(player_name)) <> 'team placeholder'"""
    ).fetchall()
    for row in player_rows:
        espn_id = row["espn_player_id"]
        if espn_id and row["sport_key"] in player_maps:
            player_maps[row["sport_key"]][espn_id] = row["player_id"]
    return team_maps, player_maps


def fetch_boxscore(
    client: ESPNClient,
    league_key: str,
    espn_event_id: str,
) -> dict[str, Any]:
    sport_path = SPORT_PATHS.get(league_key)
    if sport_path is None:
        raise BoxScoreError(f"Unsupported league {league_key}")
    url = (
        "https://site.api.espn.com/apis/site/v2/sports/"
        f"{sport_path}/summary?event={espn_event_id}"
    )
    payload = client.get(url)
    if not isinstance(payload, dict):
        raise BoxScoreError("ESPN summary response is not a JSON object")
    return payload


def build_boxscore_dry_run_plan(
    connection: sqlite3.Connection,
    league_key: str,
    espn_event_id: str,
    payload: dict[str, Any],
) -> BoxScorePlan:
    team_maps, player_maps = load_boxscore_maps(connection)
    missing_team_mappings = []
    errors = []
    try:
        team_stats = parse_team_box_scores(
            payload,
            league_key,
            team_maps[league_key],
        )
        for team in team_stats:
            if team.local_team_id is None:
                missing_team_mappings.append(team.espn_team_id)
        player_stats, missing_player_mappings = parse_player_box_scores(
            payload,
            league_key,
            team_maps[league_key],
            player_maps[league_key],
        )
    except (BoxScoreError, ValueError) as exc:
        errors.append(str(exc))
        team_stats = []
        missing_player_mappings = []
        player_stats = []

    if missing_team_mappings:
        errors.append(
            f"Missing local team mappings: {', '.join(sorted(set(missing_team_mappings)))}"
        )
    if missing_player_mappings:
        errors.append(
            f"Missing local player mappings: {', '.join(missing_player_mappings)}"
        )
    return BoxScorePlan(
        event_id=espn_event_id,
        league_key=league_key,
        team_stats=team_stats,
        player_stats=player_stats,
        missing_team_mappings=sorted(set(missing_team_mappings)),
        missing_player_mappings=missing_player_mappings,
        raw_response=payload,
        errors=errors,
    )


def run_boxscore_dry_run(
    event_pairs: list[tuple[str, str]],
    database_path: str | Path | None = None,
    client: ESPNClient | None = None,
) -> dict[str, Any]:
    path = Path(database_path).resolve() if database_path else get_database_path()
    roster_client = client or ESPNClient(
        timeout=15,
        max_retries=2,
        request_interval=0.2,
    )
    plans = []
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        for league_key, event_id in event_pairs:
            try:
                payload = fetch_boxscore(roster_client, league_key, event_id)
                plan = build_boxscore_dry_run_plan(
                    connection,
                    league_key,
                    event_id,
                    payload,
                )
            except (requests.exceptions.RequestException, BoxScoreError) as exc:
                plan = BoxScorePlan(
                    event_id=event_id,
                    league_key=league_key,
                    team_stats=[],
                    player_stats=[],
                    missing_team_mappings=[],
                    missing_player_mappings=[],
                    raw_response={},
                    errors=[str(exc)],
                )
            plans.append(plan)
    finally:
        connection.close()

    return {
        "ready": all(plan.ready for plan in plans),
        "dry_run": True,
        "database_path": str(path),
        "events": [
            {
                "event_id": plan.event_id,
                "league": plan.league_key,
                "team_stats": len(plan.team_stats),
                "player_stats": len(plan.player_stats),
                "missing_team_mappings": plan.missing_team_mappings,
                "missing_player_mappings": plan.missing_player_mappings,
                "errors": plan.errors,
            }
            for plan in plans
        ],
        "schema_change_required": True,
        "safe_without_schema": "Raw ESPN summary JSON can be stored in raw_responses; normalized team/player game statistics cannot.",
    }


def run_historical_boxscore_dry_run(
    database_path: str | Path | None = None,
    client: ESPNClient | None = None,
    limit: int | None = None,
    league_keys: tuple[str, ...] | list[str] | None = None,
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
        selected_leagues = tuple(
            league
            for league in (league_keys or ("nba", "nfl"))
            if league in ("nba", "nfl")
        )
        if not selected_leagues:
            raise BoxScoreError("league_keys must contain nba and/or nfl")
        placeholders = ",".join("?" for _ in selected_leagues)
        sql = (
            """SELECT e.event_id, e.espn_event_id, l.league_key,
                      e.event_date_utc, e.status
               FROM events AS e
               JOIN leagues AS l ON l.league_id=e.league_id
               WHERE l.league_key IN ({placeholders})
               ORDER BY l.league_key, e.event_date_utc, e.event_id"""
        ).format(placeholders=placeholders)
        params = list(selected_leagues)
        if limit is not None:
            if limit < 1:
                raise BoxScoreError("limit must be greater than zero")
            sql += " LIMIT ?"
            params.append(limit)
            event_rows = connection.execute(sql, tuple(params)).fetchall()
        else:
            event_rows = connection.execute(sql, tuple(params)).fetchall()
        team_maps, player_maps = load_boxscore_maps(connection)
    finally:
        connection.close()

    summary = {
        league: {
            "events_checked": 0,
            "responses_parsed": 0,
            "team_stat_records": 0,
            "player_stat_records": 0,
            "missing_team_mappings": 0,
            "missing_player_mappings": 0,
            "failed_fetches": 0,
        }
        for league in ("nba", "nfl")
    }
    missing_players = set()
    missing_teams = set()
    failures = []

    for row in event_rows:
        league_key = row["league_key"]
        event_id = row["espn_event_id"]
        summary[league_key]["events_checked"] += 1
        try:
            payload = fetch_boxscore(roster_client, league_key, event_id)
            team_stats = parse_team_box_scores(
                payload,
                league_key,
                team_maps[league_key],
            )
            player_stats, missing = parse_player_box_scores(
                payload,
                league_key,
                team_maps[league_key],
                player_maps[league_key],
            )
        except (requests.exceptions.RequestException, BoxScoreError, ValueError) as exc:
            summary[league_key]["failed_fetches"] += 1
            failures.append(f"{league_key.upper()} {event_id}: {exc}")
            continue

        summary[league_key]["responses_parsed"] += 1
        summary[league_key]["team_stat_records"] += sum(
            len(team.statistics) for team in team_stats
        )
        summary[league_key]["player_stat_records"] += sum(
            len(player.statistics) for player in player_stats
        )
        for team in team_stats:
            if team.local_team_id is None:
                missing_teams.add(f"{league_key}:{team.espn_team_id}")
        for player_id in missing:
            missing_players.add(player_id)

    summary["nba"]["missing_team_mappings"] = len(
        [team_id for team_id in missing_teams if team_id.startswith("nba:")]
    )
    summary["nfl"]["missing_team_mappings"] = len(
        [team_id for team_id in missing_teams if team_id.startswith("nfl:")]
    )
    summary["nba"]["missing_player_mappings"] = len(
        [player_id for player_id in missing_players if player_id.startswith("nba:")]
    )
    summary["nfl"]["missing_player_mappings"] = len(
        [player_id for player_id in missing_players if player_id.startswith("nfl:")]
    )
    return {
        "ready": not failures,
        "dry_run": True,
        "database_path": str(path),
        "events_considered": len(event_rows),
        "summary": summary,
        "missing_team_source_ids": sorted(missing_teams)[:100],
        "missing_team_mapping_count": len(missing_teams),
        "missing_player_source_ids": sorted(missing_players)[:100],
        "missing_player_mapping_count": len(missing_players),
        "failures": failures[:100],
        "failure_count": len(failures),
        "would_insert_team_stats": (
            summary["nba"]["team_stat_records"]
            + summary["nfl"]["team_stat_records"]
        ),
        "would_insert_player_stats": (
            summary["nba"]["player_stat_records"]
            + summary["nfl"]["player_stat_records"]
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Dry-run ESPN NBA/NFL team and player box-score parsing."
    )
    parser.add_argument(
        "--event",
        action="append",
        default=[],
        help="League and ESPN event ID as league:event_id.",
    )
    args = parser.parse_args()
    pairs = []
    for value in args.event:
        if ":" not in value:
            parser.error("--event must use league:event_id")
        league_key, event_id = value.split(":", 1)
        pairs.append((league_key.lower(), event_id))
    if not pairs:
        pairs = [("nba", "401910002"), ("nfl", "401873066")]
    report = run_boxscore_dry_run(pairs)
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
