"""NFL Teams Collector.

Collects NFL team information from ESPN API.
Verified endpoint: https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams
Returns HTTP 200 with team list (count varies; may be 0 outside season).
Important: Empty team list (0 teams) is treated as collection failure.
"""

import sys
import os
import json
import logging
from sports_data.espn_client import ESPNClient

logger = logging.getLogger(__name__)


def fetch_nfl_teams(client: ESPNClient, timeout: int = 15) -> dict:
    """Fetch NFL teams from ESPN API.

    Args:
        client: ESPNClient instance.
        timeout: Request timeout in seconds.

    Returns:
        Dict with teams data, or empty dict on failure or empty team list.
    """
    url = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams"
    data = client.get(url)

    teams_list = data.get("teams", [])
    
    # CRITICAL: Treat empty team list as collection failure
    if not teams_list:
        logger.warning("NFL teams endpoint returned 0 teams - treating as collection failure")
        return {"success": False, "teams": [], "count": 0, "error": "Empty team list - possibly offseason or API issue"}

    logger.info(f"Fetched {len(teams_list)} NFL teams")
    return data


def parse_nfl_teams(data: dict) -> list:
    """Parse NFL teams from ESPN data.

    Args:
        data: Raw ESPN data dict.

    Returns:
        List of dicts with parsed team information.
    """
    teams = []
    for t in data.get("teams", []):
        team = {
            "espn_team_id": t.get("id"),
            "team_name": t.get("displayName"),
            "team_abbreviation": t.get("abbreviation"),
            # Conference and division may be nested or missing depending on season
            "conference": t.get("conference", ""),
            "division": t.get("division", ""),
            "record": t.get("record", {}).get("items", [{}])[0].get("summary", "") if t.get("record", {}).get("items") else "",
        }
        teams.append(team)
    return teams


def collect_nfl_teams() -> dict:
    """Main collection function for NFL teams.

    Returns:
        Dict with 'success' flag, 'teams' list, 'count', and 'error' if any.
    """
    client = ESPNClient(timeout=15, request_interval=2.0)
    data = fetch_nfl_teams(client)

    if not data or data.get("success") == False:
        return {"success": False, "teams": [], "count": 0, "error": data.get("error", "Unknown error")}

    teams = parse_nfl_teams(data)
    return {
        "success": True,
        "teams": teams,
        "count": len(teams),
        "error": None,
    }


if __name__ == "__main__":
    result = collect_nfl_teams()
    print(f"NFL Teams Collection:")
    print(f"  Success: {result['success']}")
    print(f"  Teams: {result['count']}")
    if result["teams"]:
        t = result["teams"][0]
        print(f"  First team: {t['team_name']} ({t['team_abbreviation']}) - ID: {t['espn_team_id']}")
    if result["error"]:
        print(f"  Error: {result['error']}")