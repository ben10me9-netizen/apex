import json, logging, sqlite3
from datetime import datetime

import requests

from database.path import get_database_path
from sports_data.espn_client import ESPNClient

logger = logging.getLogger(__name__)

NBA_TEAMS_URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams?limit=1000"
NFL_TEAMS_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams?limit=1000"


def fetch_espn_teams(client: ESPNClient, url: str) -> dict:
    """Fetch teams from ESPN API endpoint."""
    try:
        data = client.get(url)
    except Exception as exc:
        logger.error("Failed to fetch teams from %s: %s", url, exc)
        raise
    return data


def seed_teams() -> dict:
    """Seed NBA and NFL teams into the SQLite database.

    Uses parameterized SQL, idempotent inserts/updates via UPSERT.
    Returns dict with counts per sport.
    """
    client = ESPNClient()
    results = {"nba": {}, "nfl": {}}

    # NBA seeding
    print("=== Seeding NBA Teams ===")
    nba_data = fetch_espn_teams(client, NBA_TEAMS_URL)
    nba_counts = process_teams(c=nba_data, sport_key="nba", league_key="nba")
    results["nba"] = nba_counts

    # NFL seeding
    print("=== Seeding NFL Teams ===")
    nfl_data = fetch_espn_teams(client, NFL_TEAMS_URL)
    nfl_counts = process_teams(c=nfl_data, sport_key="nfl", league_key="nfl")
    results["nfl"] = nfl_counts

    return results


def process_teams(c: dict, sport_key: str, league_key: str) -> dict:
    """Process and store teams for one sport into the database.

    UPSERT based on espn_team_id. Reports counts.
    """
    counts = {"fetched": 0, "inserted": 0, "updated": 0, "skipped": 0}

    sports_list = c.get("sports", [{}])
    if not sports_list:
        print("  No sports data in response")
        return counts
    leagues_list = sports_list[0].get("leagues", [{}])
    if not leagues_list:
        print("  No leagues data in response")
        return counts
    teams_raw = leagues_list[0].get("teams", [])
    # Each item is {"team": {...}} - extract the team dict
    teams_list = []
    for item in teams_raw:
        team_obj = item.get("team", {})
        if team_obj:
            teams_list.append(team_obj)
    counts["fetched"] = len(teams_list)

    db = str(get_database_path())
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA foreign_keys=ON")

    # Ensure sport exists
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

    # Ensure league exists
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

    for team in teams_list:
        try:
            espn_team_id = f"{sport_key}:{str(team.get('id', ''))}"
            team_name = team.get("displayName", "") or team.get("name", "")
            abbreviation = team.get("abbreviation", "")
            # Conference/division not available at this endpoint level
            conference = ""
            division = ""

            if not espn_team_id or not team_name:
                counts["skipped"] += 1
                logger.warning("Skipping team with missing id/name: %s", team)
                continue

            # UPSERT: insert or replace based on espn_team_id UNIQUE constraint
            conn.execute(
                """INSERT INTO teams (team_id, league_id, espn_team_id, team_name, team_abbreviation, conference, division, date_added, last_updated)
                   VALUES (NULL, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
                   ON CONFLICT(espn_team_id)
                   DO UPDATE SET
                       league_id = excluded.league_id,
                       team_name = excluded.team_name,
                       team_abbreviation = excluded.team_abbreviation,
                       conference = excluded.conference,
                       division = excluded.division,
                       last_updated = datetime('now')""",
                (
                    league_id,
                    espn_team_id,
                    team_name,
                    abbreviation,
                    conference,
                    division,
                ),
            )
            counts["inserted"] += 1
        except Exception as exc:
            logger.error("Error processing team: %s, error: %s", team, exc)
            counts["skipped"] += 1

    conn.commit()
    conn.close()
    print(f"  Teams fetched: {counts['fetched']}, inserted: {counts['inserted']}, updated: {counts['updated']}, skipped: {counts['skipped']}")
    return counts


if __name__ == "__main__":
    results = seed_teams()
    print("\n=== Seeding Summary ===")
    print(f"NBA: {results['nba']}")
    print(f"NFL: {results['nfl']}")