"""NFL Roster Collector.

Collects NFL roster information (players) from ESPN API.
Verified endpoint: https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team_id}/roster
Returns HTTP 200 with athlete list including IDs, names, positions, status.
"""

import sys
import os
import json
import logging
from sports_data.espn_client import ESPNClient

logger = logging.getLogger(__name__)


def fetch_nfl_roster(client: ESPNClient, team_id: int, timeout: int = 15) -> dict:
    """Fetch NFL roster for a specific team from ESPN API.

    Args:
        client: ESPNClient instance.
        team_id: ESPN team ID.
        timeout: Request timeout in seconds.

    Returns:
        Dict with roster data, or empty dict on failure.
    """
    url = f"https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team_id}/roster"
    data = client.get(url)

    athletes = data.get("athletes", [])
    logger.info(f"Fetched {len(athletes)} NFL roster players for team {team_id}")
    return data


def parse_nfl_roster(data: dict, team_id: int) -> list:
    """Parse NFL roster from ESPN data.

    Args:
        data: Raw ESPN roster data.
        team_id: ESPN team ID the roster belongs to.

    Returns:
        List of dicts with parsed player information.
    """
    players = []
    for a in data.get("athletes", []):
        player = {
            "espn_player_id": a.get("id"),
            "player_name": a.get("displayName"),
            "position": a.get("position", {}).get("abbreviation", "") if isinstance(a.get("position"), dict) else "",
            "status": a.get("status", {}).get("type", "") if isinstance(a.get("status"), dict) else "",
        }
        players.append(player)
    return players


def collect_nfl_roster(team_id: int) -> dict:
    """Main collection function for NFL roster.

    Args:
        team_id: ESPN team ID to fetch roster for.

    Returns:
        Dict with 'success' flag, 'players' list, 'count', and 'error' if any.
    """
    client = ESPNClient(timeout=15, request_interval=2.0)
    data = fetch_nfl_roster(client, team_id)

    if not data:
        return {"success": False, "players": [], "count": 0, "error": "No data fetched"}

    players = parse_nfl_roster(data, team_id)
    return {
        "success": True,
        "players": players,
        "count": len(players),
        "error": None,
        "team_id": team_id,
    }


if __name__ == "__main__":
    # Example: fetch roster for a known NFL team (KC = 10)
    test_team_id = 10
    result = collect_nfl_roster(test_team_id)
    print(f"NFL Roster Collection (team {test_team_id}):")
    print(f"  Success: {result['success']}")
    print(f"  Players: {result['count']}")
    if result["players"]:
        p = result["players"][0]
        print(f"  First player: {p['player_name']} (ID: {p['espn_player_id']}, Pos: {p['position']})")
    if result["error"]:
        print(f"  Error: {result['error']}")