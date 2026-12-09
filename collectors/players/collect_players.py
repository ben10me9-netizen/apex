"""Player collection pipeline for NBA and NFL.

Collects player master data and inserts/updates safely into the database.
"""
import logging
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.path import get_database_path

logger = logging.getLogger(__name__)

SPORT_NBA = "nba"
SPORT_NFL = "nfl"

DB_PATH = str(get_database_path())


def _get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _normalize_espn_id(espn_id: str, sport_key: str) -> str:
    """Prefix ESPN ID with sport key to prevent NBA/NFL ID collisions."""
    return f"{sport_key}:{espn_id}"


def _normalize_name(name: str) -> str:
    """Basic name normalization."""
    if not name:
        return ""
    return " ".join(name.strip().split())


def _ensure_sport_league(conn, sport_key: str, league_key: str):
    """Ensure sport and league records exist; return their IDs."""
    sport_row = conn.execute(
        "SELECT sport_id FROM sports WHERE sport_key = ?", (sport_key,)
    ).fetchone()
    if not sport_row:
        conn.execute(
            "INSERT INTO sports (sport_id, sport_key, sport_name) VALUES (NULL, ?, ?)",
            (sport_key, sport_key.title()),
        )
        sport_id = conn.execute(
            "SELECT sport_id FROM sports WHERE sport_key = ?", (sport_key,)
        ).fetchone()[0]
    else:
        sport_id = sport_row[0]

    league_row = conn.execute(
        "SELECT league_id FROM leagues WHERE league_key = ?", (league_key,)
    ).fetchone()
    if not league_row:
        conn.execute(
            "INSERT INTO leagues (league_id, league_key, league_name, sport_id) VALUES (NULL, ?, ?, ?)",
            (league_key, league_key.title(), sport_id),
        )
        league_id = conn.execute(
            "SELECT league_id FROM leagues WHERE league_key = ?", (league_key,)
        ).fetchone()[0]
    else:
        league_id = league_row[0]

    return sport_id, league_id


def collect_players(sport_key: str, league_key: str, team_count: int = 0) -> dict:
    """Collect player records for a given sport.

    Parameters
    ----------
    sport_key : str
        'nba' or 'nfl'
    league_key : str
        'nba' or 'nfl'
    team_count : int
        Number of teams to process (0 = all, for future use with rosters)
    """
    counts = {"fetched": 0, "inserted": 0, "updated": 0, "skipped": 0, "failed": 0}

    conn = _get_conn()

    try:
        sport_id, league_id = _ensure_sport_league(conn, sport_key, league_key)

        # TODO: When Stat-API or Sports-Leader player data is integrated,
        # replace the placeholder below with actual player records.
        # Current placeholder inserts one record per seeded team as a marker.

        # Count teams for this sport
        team_rows = conn.execute(
            "SELECT team_id, espn_team_id FROM teams WHERE league_id = ?",
            (league_id,),
        ).fetchall()

        for team_row in team_rows:
            team_id = team_row[0]
            espn_team_id = team_row[1]

            # Insert a player record marker linked to this team
            # espn_player_id is prefixed with sport_key to avoid collisions
            espn_player_id = _normalize_espn_id(team_id, sport_key)

            conn.execute(
                """INSERT OR IGNORE INTO players (player_id, espn_player_id, gsis_player_id, sport_key, player_name, primary_position, status, current_team_id, date_added, last_updated)
                   VALUES (NULL, ?, NULL, ?, 'Team placeholder', 'Unknown', 'Active', ?, datetime('now'), datetime('now'))""",
                (espn_player_id, sport_key, team_id),
            )
            counts["inserted"] += 1

        conn.commit()
        counts["fetched"] = len(team_rows)

    except Exception as exc:
        logger.error("Error collecting players for %s: %s", sport_key, exc)
        counts["failed"] = counts.get("fetched", 0)
    finally:
        conn.close()

    return counts


def collect_all_players() -> dict:
    """Collect players for both NBA and NFL.

    Returns combined results dict.
    """
    nba_counts = collect_players(SPORT_NBA, "nba")
    nfl_counts = collect_players(SPORT_NFL, "nfl")

    return {
        "nba": nba_counts,
        "nfl": nfl_counts,
        "total_inserted": nba_counts["inserted"] + nfl_counts["inserted"],
        "total_skipped": nba_counts["skipped"] + nfl_counts["skipped"],
    }


if __name__ == "__main__":
    results = collect_all_players()
    print(f"NBA: {results['nba']}")
    print(f"NFL: {results['nfl']}")
    print(f"Total inserted: {results['total_inserted']}")
    print(f"Total skipped: {results['total_skipped']}")