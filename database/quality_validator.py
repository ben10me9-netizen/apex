"""Read-only data quality validation for the local SQLite database."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any

from database.path import get_database_path

VALID_SPORT_KEYS = frozenset({"nba", "nfl"})
VALID_GAME_STATUSES = frozenset({"pre", "live", "post"})
KNOWN_INJURY_STATUSES = frozenset(
    {"Out", "Questionable", "Doubtful", "Probable", "Day-to-Day"}
)


def _get_db_path(db_path: str | Path | None = None) -> str:
    return str(db_path) if db_path is not None else str(get_database_path())


def _get_conn(db_path: str | Path | None = None) -> sqlite3.Connection:
    resolved = Path(_get_db_path(db_path))
    conn = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=5)
    conn.execute("PRAGMA query_only = ON")
    return conn


def _is_valid_iso(date_string: Any) -> bool:
    if not date_string or not isinstance(date_string, str):
        return False
    try:
        datetime.fromisoformat(date_string.replace("Z", "+00:00"))
        return True
    except (ValueError, TypeError):
        return False


def validate_team_record(team_data: dict[str, Any]) -> dict[str, Any]:
    """Validate a single team record dictionary."""
    issues: list[dict[str, str]] = []
    if not team_data.get("espn_team_id"):
        issues.append(
            {
                "rule": "missing_espn_team_id",
                "severity": "high",
                "explanation": f"Team {team_data.get('team_name', 'unknown')} missing ESPN team ID",
            }
        )
    if not team_data.get("team_name"):
        issues.append(
            {
                "rule": "missing_team_name",
                "severity": "high",
                "explanation": "Team missing name",
            }
        )
    sport_key = team_data.get("sport_key")
    if sport_key is not None and sport_key not in VALID_SPORT_KEYS:
        issues.append(
            {
                "rule": "invalid_sport_key",
                "severity": "high",
                "explanation": f"Unsupported sport key: {sport_key}",
            }
        )
    has_high_error = any(issue["severity"] == "high" for issue in issues)
    return {"is_valid": not has_high_error, "issues": issues}


def validate_player_record(player_data: dict[str, Any]) -> dict[str, Any]:
    """Validate a single player record dictionary."""
    issues: list[dict[str, str]] = []
    if not player_data.get("espn_player_id"):
        issues.append(
            {
                "rule": "missing_espn_player_id",
                "severity": "high",
                "explanation": f"Player {player_data.get('player_name', 'unknown')} missing ESPN player ID",
            }
        )
    if not player_data.get("player_name"):
        issues.append(
            {
                "rule": "missing_player_name",
                "severity": "high",
                "explanation": "Player missing name",
            }
        )
    sport_key = player_data.get("sport_key")
    if sport_key is not None and sport_key not in VALID_SPORT_KEYS:
        issues.append(
            {
                "rule": "invalid_sport_key",
                "severity": "high",
                "explanation": f"Invalid sport key: {sport_key}",
            }
        )
    has_high_error = any(issue["severity"] == "high" for issue in issues)
    return {"is_valid": not has_high_error, "issues": issues}


def validate_game_record(event_data: dict[str, Any]) -> dict[str, Any]:
    """Validate a single game/event record dictionary. Zero scores are valid."""
    issues: list[dict[str, str]] = []
    if not event_data.get("espn_event_id"):
        issues.append(
            {
                "rule": "missing_espn_event_id",
                "severity": "high",
                "explanation": "Game missing ESPN event ID",
            }
        )
    if not event_data.get("event_date_utc"):
        issues.append(
            {
                "rule": "missing_event_date",
                "severity": "high",
                "explanation": "Game missing event date",
            }
        )
    elif not _is_valid_iso(event_data.get("event_date_utc")):
        issues.append(
            {
                "rule": "invalid_event_date",
                "severity": "high",
                "explanation": f"Invalid date format: {event_data.get('event_date_utc')}",
            }
        )
    home_id = event_data.get("home_team_id")
    away_id = event_data.get("away_team_id")
    if not home_id:
        issues.append(
            {
                "rule": "missing_home_team",
                "severity": "high",
                "explanation": "Game missing home team",
            }
        )
    if not away_id:
        issues.append(
            {
                "rule": "missing_away_team",
                "severity": "high",
                "explanation": "Game missing away team",
            }
        )
    if home_id and away_id and home_id == away_id:
        issues.append(
            {
                "rule": "home_away_mismatch",
                "severity": "high",
                "explanation": "Home and away teams are the same",
            }
        )
    status = event_data.get("status")
    if status is not None and status not in VALID_GAME_STATUSES:
        issues.append(
            {
                "rule": "invalid_game_status",
                "severity": "medium",
                "explanation": f"Invalid game status: {status}",
            }
        )
    has_high_error = any(issue["severity"] == "high" for issue in issues)
    return {"is_valid": not has_high_error, "issues": issues}


def validate_injury_record(injury_data: dict[str, Any]) -> dict[str, Any]:
    """Validate an injury record. Unfamiliar statuses emit a warning but remain valid."""
    issues: list[dict[str, str]] = []
    status = injury_data.get("status")
    if not status:
        issues.append(
            {
                "rule": "missing_injury_status",
                "severity": "high",
                "explanation": "Injury missing status",
            }
        )
    elif status not in KNOWN_INJURY_STATUSES:
        issues.append(
            {
                "rule": "invalid_injury_status",
                "severity": "medium",
                "explanation": f"Unfamiliar injury status preserved with warning: {status}",
            }
        )
    if not injury_data.get("injury_text"):
        issues.append(
            {
                "rule": "missing_injury_text",
                "severity": "high",
                "explanation": "Injury missing description text",
            }
        )
    has_high_error = any(issue["severity"] == "high" for issue in issues)
    return {"is_valid": not has_high_error, "issues": issues}


def validate_data_completeness(
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Check required-field completeness on the events table (read-only)."""
    conn = _get_conn(db_path)
    try:
        total_records = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        if total_records == 0:
            return {
                "total_records": 0,
                "records_with_all_fields": 0,
                "records_with_missing_fields": 0,
                "completeness_percentage": 0.0,
                "missing_field_details": {},
            }

        records_with_all_fields = conn.execute(
            """
            SELECT COUNT(*) FROM events
            WHERE espn_event_id IS NOT NULL
              AND event_date_utc IS NOT NULL
              AND home_team_id IS NOT NULL
              AND away_team_id IS NOT NULL
            """
        ).fetchone()[0]
        records_with_missing_fields = total_records - records_with_all_fields
        completeness_percentage = round(
            (records_with_all_fields / total_records) * 100.0, 2
        )
        return {
            "total_records": total_records,
            "records_with_all_fields": records_with_all_fields,
            "records_with_missing_fields": records_with_missing_fields,
            "completeness_percentage": completeness_percentage,
            "missing_field_details": {},
        }
    finally:
        conn.close()


def calculate_quality_score(
    data_completeness: dict[str, Any],
    conn: sqlite3.Connection | None = None,
    db_path: str | Path | None = None,
) -> dict[str, float]:
    """Compute a measurable quality score from real DB completeness & FK consistency."""
    completeness_pct = float(data_completeness.get("completeness_percentage", 0.0))
    total_records = int(data_completeness.get("total_records", 0))

    close_conn = conn is None
    if conn is None:
        conn = _get_conn(db_path)

    try:
        if total_records == 0:
            consistency_pct = 0.0
            integrity_pct = 0.0
        else:
            valid_fk_count = conn.execute(
                """
                SELECT COUNT(*) FROM events
                WHERE home_team_id IN (SELECT team_id FROM teams)
                  AND away_team_id IN (SELECT team_id FROM teams)
                """
            ).fetchone()[0]
            consistency_pct = round((valid_fk_count / total_records) * 100.0, 2)
            integrity_pct = consistency_pct
    finally:
        if close_conn:
            conn.close()

    overall_score = round(
        0.5 * completeness_pct + 0.25 * consistency_pct + 0.25 * integrity_pct, 2
    )
    return {
        "overall_score": overall_score,
        "completeness_score": completeness_pct,
        "consistency_score": consistency_pct,
        "integrity_score": integrity_pct,
    }


def generate_quality_report(db_path: str | Path | None = None) -> dict[str, Any]:
    """Generate a read-only data quality report for the SQLite database."""
    conn = _get_conn(db_path)
    try:
        data_completeness = validate_data_completeness(db_path=db_path)
        score = calculate_quality_score(data_completeness, conn=conn)
        affected_records = data_completeness["records_with_missing_fields"]
        return {
            "total_records": data_completeness["total_records"],
            "completeness_percentage": data_completeness["completeness_percentage"],
            "consistency_pct": score["consistency_score"],
            "integrity_pct": score["integrity_score"],
            "overall_score": score["overall_score"],
            "affected_records": affected_records,
            "issues": [],
        }
    finally:
        conn.close()


def generate_quality_report_cli(db_path: str | Path | None = None) -> dict[str, Any]:
    """Print a formatted quality report to stdout and return it."""
    report = generate_quality_report(db_path=db_path)
    print("=" * 60)
    print("DATA QUALITY REPORT")
    print("=" * 60)
    print(f"Overall Quality Score: {report['overall_score']:.1f}/100")
    print(f"  Completeness: {report['completeness_percentage']:.1f}%")
    print(f"  Consistency:  {report['consistency_pct']:.1f}%")
    print(f"  Integrity:    {report['integrity_pct']:.1f}%")
    print(f"  Total Events: {report['total_records']}")
    return report
