"""Resumable ESPN NBA/NFL normalized box-score collection."""

import argparse
from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path
from typing import Any

import requests

from database.path import get_database_path
from collectors.boxscore_ingestion import (
    BoxScoreError,
    fetch_boxscore,
    load_boxscore_maps,
    parse_player_box_scores,
    parse_team_box_scores,
)
from sports_data.espn_client import ESPNClient


class StatsIngestionError(ValueError):
    pass


def build_stats_plan(
    connection: sqlite3.Connection,
    league_key: str,
    espn_event_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    event = connection.execute(
        """SELECT e.event_id, e.status, e.home_team_id, e.away_team_id
           FROM events e
           JOIN leagues l ON l.league_id=e.league_id
           WHERE l.league_key=? AND e.espn_event_id=?""",
        (league_key, espn_event_id),
    ).fetchone()
    if event is None:
        return {
            "event_id": None,
            "team_actions": [],
            "player_actions": [],
            "missing_team_mappings": [],
            "missing_player_mappings": [],
            "skipped": [f"Unknown local event mapping for ESPN event {espn_event_id}"],
        }

    status = (event["status"] or "").lower()
    if "final" not in status:
        return {
            "event_id": event["event_id"],
            "team_actions": [],
            "player_actions": [],
            "missing_team_mappings": [],
            "missing_player_mappings": [],
            "skipped": [f"Event {espn_event_id} is not final"],
        }

    team_maps, player_maps = load_boxscore_maps(connection)
    team_stats = parse_team_box_scores(
        payload,
        league_key,
        team_maps[league_key],
    )
    expected_team_ids = {event["home_team_id"], event["away_team_id"]}
    actual_team_ids = {
        team.local_team_id for team in team_stats
        if team.local_team_id is not None
    }
    if (
        len(team_stats) != 2
        or any(not team.statistics for team in team_stats)
        or actual_team_ids != expected_team_ids
    ):
        raise StatsIngestionError(
            f"Incomplete team box score for ESPN event {espn_event_id}"
        )

    player_stats, missing_players = parse_player_box_scores(
        payload,
        league_key,
        team_maps[league_key],
        player_maps[league_key],
    )
    if not any(player.statistics for player in player_stats):
        raise StatsIngestionError(
            f"Incomplete player box score for ESPN event {espn_event_id}"
        )

    team_actions = []
    missing_team_mappings = []
    retrieval = datetime.now(timezone.utc).isoformat()
    for team_stat in team_stats:
        if team_stat.local_team_id is None:
            missing_team_mappings.append(team_stat.espn_team_id)
            continue
        for stat_key, stat_value in team_stat.statistics.items():
            if stat_value == "":
                continue
            existing = connection.execute(
                """SELECT 1 FROM game_team_stats
                   WHERE event_id=? AND team_id=? AND espn_team_id=? 
                     AND category='general' AND stat_key=?""",
                (
                    event["event_id"],
                    team_stat.local_team_id,
                    f"{league_key}:{team_stat.espn_team_id}",
                    stat_key,
                ),
            ).fetchone()
            team_actions.append(
                {
                    "action": "unchanged" if existing else "insert",
                    "event_id": event["event_id"],
                    "team_id": team_stat.local_team_id,
                    "espn_team_id": f"{league_key}:{team_stat.espn_team_id}",
                    "category": "general",
                    "stat_key": stat_key,
                    "stat_label": stat_key,
                    "stat_value": stat_value,
                    "retrieval_timestamp": retrieval,
                }
            )

    player_actions = []
    for player_stat in player_stats:
        if player_stat.local_player_id is None:
            continue
        if player_stat.local_team_id is None:
            continue
        for stat_key, stat_value in player_stat.statistics.items():
            if stat_value == "":
                continue
            existing = connection.execute(
                """SELECT 1 FROM game_player_stats
                   WHERE event_id=? AND espn_player_id=? AND espn_team_id=? 
                     AND category=? AND stat_key=?""",
                (
                    event["event_id"],
                    player_stat.espn_player_id,
                    f"{league_key}:{player_stat.espn_team_id}",
                    player_stat.category,
                    stat_key,
                ),
            ).fetchone()
            player_actions.append(
                {
                    "action": "unchanged" if existing else "insert",
                    "event_id": event["event_id"],
                    "player_id": player_stat.local_player_id,
                    "team_id": player_stat.local_team_id,
                    "espn_player_id": player_stat.espn_player_id,
                    "espn_team_id": f"{league_key}:{player_stat.espn_team_id}",
                    "category": player_stat.category,
                    "stat_key": stat_key,
                    "stat_label": stat_key,
                    "stat_value": stat_value,
                    "retrieval_timestamp": retrieval,
                }
            )

    return {
        "event_id": event["event_id"],
        "team_actions": team_actions,
        "player_actions": player_actions,
        "missing_team_mappings": missing_team_mappings,
        "missing_player_mappings": missing_players,
        "raw_response": payload,
        "skipped": [],
    }


def apply_stats_plan(
    connection: sqlite3.Connection,
    plan: dict[str, Any],
    raw_response_run_id: int | None,
):
    if plan["event_id"] is None:
        return 0
    inserted = 0
    for action in plan["team_actions"]:
        if action["action"] != "insert":
            continue
        cursor = connection.execute(
            """INSERT INTO game_team_stats
               (event_id, team_id, espn_team_id, category, stat_key, stat_label,
                stat_value, source, retrieval_timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'espn', ?)""",
            (
                action["event_id"],
                action["team_id"],
                action["espn_team_id"],
                action["category"],
                action["stat_key"],
                action["stat_label"],
                action["stat_value"],
                action["retrieval_timestamp"],
            ),
        )
        inserted += cursor.rowcount

    for action in plan["player_actions"]:
        if action["action"] != "insert":
            continue
        cursor = connection.execute(
            """INSERT INTO game_player_stats
               (event_id, player_id, team_id, espn_player_id, espn_team_id,
                category, stat_key, stat_label, stat_value, source,
                retrieval_timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'espn', ?)""",
            (
                action["event_id"],
                action["player_id"],
                action["team_id"],
                action["espn_player_id"],
                action["espn_team_id"],
                action["category"],
                action["stat_key"],
                action["stat_label"],
                action["stat_value"],
                action["retrieval_timestamp"],
            ),
        )
        inserted += cursor.rowcount

    if plan.get("raw_response") is not None:
        source = "espn_boxscore"
        retrieval = datetime.now(timezone.utc).isoformat()
        connection.execute(
            """INSERT OR IGNORE INTO raw_responses
               (table_name, record_id, run_id, raw_json, retrieval_timestamp, source)
               VALUES ('game_team_stats', ?, ?, ?, ?, ?)""",
            (
                plan["event_id"],
                raw_response_run_id,
                json.dumps(
                    plan["raw_response"],
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                retrieval,
                source,
            ),
        )
    return inserted


def load_validation_events(
    connection: sqlite3.Connection,
    league_key: str,
    limit: int,
) -> list[sqlite3.Row]:
    return connection.execute(
        """SELECT e.event_id, e.espn_event_id
           FROM events e
           JOIN leagues l ON l.league_id=e.league_id
           WHERE l.league_key=? AND e.status LIKE '%Final%'
           ORDER BY e.event_date_utc DESC, e.event_id DESC
           LIMIT ?""",
        (league_key, limit),
    ).fetchall()


def run_stats_validation(
    limit_per_league: int = 10,
    write: bool = False,
    database_path: str | Path | None = None,
    client: ESPNClient | None = None,
) -> dict[str, Any]:
    path = Path(database_path).resolve() if database_path else get_database_path()
    roster_client = client or ESPNClient(
        timeout=15,
        max_retries=2,
        request_interval=0.5,
    )
    read_connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    read_connection.row_factory = sqlite3.Row
    read_connection.execute("PRAGMA query_only = ON")
    summary = {}
    try:
        for league_key in ("nba", "nfl"):
            events = load_validation_events(
                read_connection,
                league_key,
                limit_per_league,
            )
            summary[league_key] = {
                "events_considered": len(events),
                "responses_parsed": 0,
                "team_records": 0,
                "player_records": 0,
                "missing_team_mappings": 0,
                "missing_player_mappings": 0,
                "inserted": 0,
                "unchanged": 0,
                "failed": 0,
                "skipped": [],
            }
            plans = []
            for event in events:
                try:
                    payload = fetch_boxscore(
                        roster_client,
                        league_key,
                        event["espn_event_id"],
                    )
                    plan = build_stats_plan(
                        read_connection,
                        league_key,
                        event["espn_event_id"],
                        payload,
                    )
                    plans.append(plan)
                    summary[league_key]["responses_parsed"] += 1
                    summary[league_key]["team_records"] += sum(
                        action["action"] != "unchanged"
                        for action in plan["team_actions"]
                    )
                    summary[league_key]["player_records"] += sum(
                        action["action"] != "unchanged"
                        for action in plan["player_actions"]
                    )
                    summary[league_key]["missing_team_mappings"] += len(
                        plan["missing_team_mappings"]
                    )
                    summary[league_key]["missing_player_mappings"] += len(
                        plan["missing_player_mappings"]
                    )
                    summary[league_key]["unchanged"] += sum(
                        action["action"] == "unchanged"
                        for action in plan["team_actions"] + plan["player_actions"]
                    )
                    summary[league_key]["skipped"].extend(plan["skipped"])
                except (requests.exceptions.RequestException, BoxScoreError, ValueError) as exc:
                    summary[league_key]["failed"] += 1
                    summary[league_key]["skipped"].append(
                        f"{event['espn_event_id']}: {exc}"
                    )

            if write and plans:
                write_connection = sqlite3.connect(path)
                write_connection.row_factory = sqlite3.Row
                try:
                    write_connection.execute("PRAGMA foreign_keys = ON")
                    write_connection.execute("BEGIN IMMEDIATE")
                    cursor = write_connection.execute(
                        """INSERT INTO collection_runs
                           (sport_key, run_type, status, records_processed,
                            records_inserted, records_updated, records_failed,
                            start_utc, source_list)
                           VALUES (?, 'stats_ingestion', 'running', ?, 0, 0, ?, datetime('now'), 'espn')""",
                        (
                            league_key,
                            len(events),
                            summary[league_key]["failed"],
                        ),
                    )
                    run_id = cursor.lastrowid
                    for plan in plans:
                        summary[league_key]["inserted"] += apply_stats_plan(
                            write_connection,
                            plan,
                            run_id,
                        )
                    write_connection.execute(
                        """UPDATE collection_runs
                           SET status='success', records_inserted=?,
                               end_utc=datetime('now')
                           WHERE run_id=?""",
                        (
                            summary[league_key]["inserted"],
                            run_id,
                        ),
                    )
                    foreign_key_errors = write_connection.execute(
                        "PRAGMA foreign_key_check"
                    ).fetchall()
                    if foreign_key_errors:
                        raise StatsIngestionError(
                            f"Foreign-key violations: {foreign_key_errors}"
                        )
                    write_connection.commit()
                except Exception:
                    write_connection.rollback()
                    raise
                finally:
                    write_connection.close()
    finally:
        read_connection.close()

    return {
        "dry_run": not write,
        "database_write_performed": write,
        "database_path": str(path),
        "by_league": summary,
    }


def load_pending_final_events(
    connection: sqlite3.Connection,
    league_key: str,
    offset: int,
    limit: int,
    season_label: str | None = None,
    exclude_event_ids: set[int] | None = None,
) -> list[sqlite3.Row]:
    sql = """SELECT e.event_id, e.espn_event_id, e.event_date_utc
           FROM events e
           JOIN leagues l ON l.league_id=e.league_id
           WHERE l.league_key=?
             AND lower(COALESCE(e.status, '')) LIKE '%final%'
             AND (
                 NOT EXISTS (
                     SELECT 1 FROM game_team_stats g
                     WHERE g.event_id=e.event_id AND g.team_id=e.home_team_id
                 )
                 OR NOT EXISTS (
                     SELECT 1 FROM game_team_stats g
                     WHERE g.event_id=e.event_id AND g.team_id=e.away_team_id
                 )
                 OR NOT EXISTS (
                     SELECT 1 FROM game_player_stats p
                     WHERE p.event_id=e.event_id
                 )
             )"""
    params: list[Any] = [league_key]
    if season_label is not None:
        start_date, end_date = nba_season_bounds(season_label)
        if league_key != "nba":
            raise StatsIngestionError("Season filtering is supported only for NBA")
        sql += " AND e.event_date_utc >= ? AND e.event_date_utc < ?"
        params.extend((start_date, end_date))
    excluded = sorted(exclude_event_ids or ())
    if excluded:
        sql += " AND e.event_id NOT IN (" + ",".join("?" for _ in excluded) + ")"
        params.extend(excluded)
    sql += " ORDER BY e.event_date_utc, e.event_id LIMIT ? OFFSET ?"
    params.extend((limit, offset))
    return connection.execute(sql, tuple(params)).fetchall()


def nba_season_bounds(season_label: str) -> tuple[str, str]:
    try:
        start_year_text, end_year_text = season_label.split("-", 1)
        start_year = int(start_year_text)
        end_year = int(end_year_text)
    except (AttributeError, ValueError) as exc:
        raise StatsIngestionError(
            f"Invalid NBA season label: {season_label}"
        ) from exc
    if len(start_year_text) != 4 or end_year not in {
        start_year + 1,
        (start_year + 1) % 100,
    }:
        raise StatsIngestionError(f"Invalid NBA season label: {season_label}")
    return f"{start_year}-10-01", f"{start_year + 1}-07-01"


def checkpoint_path(database_path: Path) -> Path:
    path = database_path.parent / "data" / "stats_collection_checkpoint.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_checkpoint(database_path: Path) -> dict[str, Any]:
    path = checkpoint_path(database_path)
    if not path.is_file():
        return {
            "completed_event_ids": [],
            "failed_event_ids": [],
            "missing_player_ids": [],
            "by_league": {
                "nba": {"processed": 0, "inserted": 0, "failed": 0, "skipped": 0},
                "nfl": {"processed": 0, "inserted": 0, "failed": 0, "skipped": 0},
            },
            "by_season": {},
        }
    try:
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        checkpoint.setdefault("by_season", {})
        return checkpoint
    except (json.JSONDecodeError, OSError):
        return {
            "completed_event_ids": [],
            "failed_event_ids": [],
            "missing_player_ids": [],
            "by_league": {
                "nba": {"processed": 0, "inserted": 0, "failed": 0, "skipped": 0},
                "nfl": {"processed": 0, "inserted": 0, "failed": 0, "skipped": 0},
            },
            "by_season": {},
        }


def save_checkpoint(database_path: Path, checkpoint: dict[str, Any]) -> None:
    path = checkpoint_path(database_path)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(checkpoint, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def run_full_historical_stats(
    database_path: str | Path | None = None,
    batch_size: int = 25,
    request_interval: float = 0.5,
    max_batches: int | None = None,
    league_keys: tuple[str, ...] = ("nba", "nfl"),
    season_labels: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    if batch_size < 1:
        raise StatsIngestionError("batch_size must be greater than zero")
    if request_interval < 0:
        raise StatsIngestionError("request_interval cannot be negative")

    path = Path(database_path).resolve() if database_path else get_database_path()
    checkpoint = load_checkpoint(path)
    completed_ids = set(checkpoint["completed_event_ids"])
    failed_ids = set(checkpoint["failed_event_ids"])
    missing_player_ids = set(checkpoint["missing_player_ids"])
    client = ESPNClient(
        timeout=15,
        max_retries=2,
        request_interval=request_interval,
    )

    totals = {
        "batches_run": 0,
        "batches_remaining": 0,
        "completed_event_ids": len(completed_ids),
        "failed_event_ids": len(failed_ids),
        "missing_player_ids": len(missing_player_ids),
        "by_league": checkpoint["by_league"],
    }

    selected_leagues = tuple(
        league for league in league_keys
        if league in ("nba", "nfl")
    )
    if not selected_leagues:
        raise StatsIngestionError("league_keys must contain nba and/or nfl")
    if season_labels and "nba" not in selected_leagues:
        raise StatsIngestionError("NBA season labels require the nba league")
    for season_label in season_labels or ():
        nba_season_bounds(season_label)

    season_totals: dict[str, dict[str, Any]] = {}

    for league_key in selected_leagues:
        seasons = (
            tuple(season_labels)
            if league_key == "nba" and season_labels is not None
            else (None,)
        )
        for season_label in seasons:
            season_key = (
                f"{league_key}:{season_label}"
                if season_label is not None
                else f"{league_key}:all"
            )
            season_state = checkpoint["by_season"].setdefault(
                season_key,
                {
                    "events_processed": 0,
                    "events_imported": 0,
                    "failed_event_ids": [],
                    "team_stats_inserted": 0,
                    "player_stats_inserted": 0,
                    "unresolved_player_ids": [],
                },
            )
            season_failed_ids = set(season_state["failed_event_ids"])
            season_missing_ids = set(season_state["unresolved_player_ids"])
            attempted_ids: set[int] = set()
            read_connection = sqlite3.connect(
                path.resolve().as_uri() + "?mode=ro",
                uri=True,
            )
            read_connection.row_factory = sqlite3.Row
            read_connection.execute("PRAGMA query_only = ON")
            try:
                while True:
                    if max_batches is not None and totals["batches_run"] >= max_batches:
                        break
                    events = load_pending_final_events(
                        read_connection,
                        league_key,
                        0,
                        batch_size,
                        season_label=season_label,
                        exclude_event_ids=attempted_ids,
                    )
                    if not events:
                        break

                    plans = []
                    batch_failures = []
                    failure_responses = []
                    batch_missing_players = set()
                    for event in events:
                        attempted_ids.add(event["event_id"])
                        payload = None
                        try:
                            payload = fetch_boxscore(
                                client,
                                league_key,
                                event["espn_event_id"],
                            )
                            plan = build_stats_plan(
                                read_connection,
                                league_key,
                                event["espn_event_id"],
                                payload,
                            )
                            plans.append(plan)
                            batch_missing_players.update(
                                plan["missing_player_mappings"]
                            )
                        except (
                            requests.exceptions.RequestException,
                            BoxScoreError,
                            ValueError,
                        ) as exc:
                            batch_failures.append(
                                {
                                    "event_id": event["event_id"],
                                    "espn_event_id": event["espn_event_id"],
                                    "league": league_key,
                                    "error": f"{type(exc).__name__}: {exc}",
                                }
                            )
                            if payload is not None:
                                failure_responses.append((event["event_id"], payload))
                            failed_ids.add(event["event_id"])
                            checkpoint["by_league"][league_key]["failed"] += 1

                    inserted = 0
                    team_inserted = 0
                    player_inserted = 0
                    write_connection = sqlite3.connect(path)
                    write_connection.row_factory = sqlite3.Row
                    try:
                        write_connection.execute("PRAGMA foreign_keys = ON")
                        write_connection.execute("BEGIN IMMEDIATE")
                        cursor = write_connection.execute(
                            """INSERT INTO collection_runs
                               (sport_key, run_type, status, records_processed,
                                records_inserted, records_updated, records_failed,
                                start_utc, source_list)
                               VALUES (?, 'stats_ingestion', 'running', ?, 0, 0, ?,
                                       datetime('now'), 'espn')""",
                            (league_key, len(events), len(batch_failures)),
                        )
                        run_id = cursor.lastrowid
                        for plan in plans:
                            team_inserted += sum(
                                action["action"] == "insert"
                                for action in plan["team_actions"]
                            )
                            player_inserted += sum(
                                action["action"] == "insert"
                                for action in plan["player_actions"]
                            )
                            inserted += apply_stats_plan(
                                write_connection,
                                plan,
                                run_id,
                            )
                            if plan["event_id"] is not None:
                                completed_ids.add(plan["event_id"])
                                failed_ids.discard(plan["event_id"])
                                season_failed_ids.discard(plan["event_id"])
                                checkpoint["by_league"][league_key]["processed"] += 1
                        for event_id, payload in failure_responses:
                            write_connection.execute(
                                """INSERT OR IGNORE INTO raw_responses
                                   (table_name, record_id, run_id, raw_json,
                                    retrieval_timestamp, source)
                                   VALUES ('game_team_stats', ?, ?, ?, ?,
                                           'espn_boxscore')""",
                                (
                                    event_id,
                                    run_id,
                                    json.dumps(
                                        payload,
                                        ensure_ascii=False,
                                        separators=(",", ":"),
                                    ),
                                    datetime.now(timezone.utc).isoformat(),
                                ),
                            )
                        run_status = (
                            "partial_failure" if batch_failures else "success"
                        )
                        write_connection.execute(
                            """UPDATE collection_runs
                               SET status=?, records_inserted=?, end_utc=datetime('now')
                               WHERE run_id=?""",
                            (run_status, inserted, run_id),
                        )
                        foreign_key_errors = write_connection.execute(
                            "PRAGMA foreign_key_check"
                        ).fetchall()
                        if foreign_key_errors:
                            raise StatsIngestionError(
                                f"Foreign-key violations: {foreign_key_errors}"
                            )
                        write_connection.commit()
                    except Exception:
                        write_connection.rollback()
                        raise
                    finally:
                        write_connection.close()

                    missing_player_ids.update(batch_missing_players)
                    season_missing_ids.update(batch_missing_players)
                    for failure in batch_failures:
                        season_failed_ids.add(failure["event_id"])
                    season_state["events_processed"] += len(events)
                    season_state["events_imported"] += len(plans)
                    season_state["failed_event_ids"] = sorted(season_failed_ids)
                    season_state["team_stats_inserted"] += team_inserted
                    season_state["player_stats_inserted"] += player_inserted
                    season_state["unresolved_player_ids"] = sorted(season_missing_ids)
                    checkpoint["completed_event_ids"] = sorted(completed_ids)
                    checkpoint["failed_event_ids"] = sorted(failed_ids)
                    checkpoint["missing_player_ids"] = sorted(missing_player_ids)
                    checkpoint["by_league"][league_key]["inserted"] += inserted
                    checkpoint["last_batch"] = {
                        "league": league_key,
                        "season": season_label,
                        "events": [event["espn_event_id"] for event in events],
                        "failures": batch_failures,
                        "events_processed": len(events),
                        "events_imported": len(plans),
                        "events_skipped_complete": 0,
                        "team_stats_inserted": team_inserted,
                        "player_stats_inserted": player_inserted,
                        "unresolved_player_ids": len(batch_missing_players),
                    }
                    save_checkpoint(path, checkpoint)
                    totals["batches_run"] += 1
                    totals["completed_event_ids"] = len(completed_ids)
                    totals["failed_event_ids"] = len(failed_ids)
                    totals["missing_player_ids"] = len(missing_player_ids)
                    season_totals[season_key] = {
                        "events_processed": season_state["events_processed"],
                        "events_imported": season_state["events_imported"],
                        "failed_events": len(season_failed_ids),
                        "team_stats_inserted": season_state["team_stats_inserted"],
                        "player_stats_inserted": season_state["player_stats_inserted"],
                        "unresolved_player_ids": len(season_missing_ids),
                    }
                    print(json.dumps(checkpoint["last_batch"], indent=2), flush=True)
            finally:
                read_connection.close()

    totals["batches_remaining"] = 0
    totals["by_league"] = checkpoint["by_league"]
    totals["by_season"] = season_totals
    totals["checkpoint"] = str(checkpoint_path(path))
    totals["missing_player_cache"] = str(
        path.parent / "data" / "historical_missing_player_ids.json"
    )
    (path.parent / "data" / "historical_missing_player_ids.json").write_text(
        json.dumps(
            sorted(missing_player_ids),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Resumable NBA/NFL box-score statistics validation."
    )
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    report = run_stats_validation(
        limit_per_league=args.limit,
        write=args.write,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
