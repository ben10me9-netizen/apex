"""NBA Teams Collector.

Collects NBA team information from ESPN API.
Verified endpoint: https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams
Returns HTTP 200 with team list including IDs, names, abbreviations, records.
"""

import sys
import os
import json
import logging
from sports_data.espn_client import ESPNClient

logger = logging.getLogger(__name__)


def fetch_nba_teams(client: ESPNClient, timeout: int = 15) -> dict:
    """Fetch NBA teams from ESPN API.

    Args:
        client: ESPNClient instance.
        timeout: Request timeout in seconds.

    Returns:
        Dict with teams data, or empty dict on failure.
    """
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams"
    data = client.get(url)

    teams_list = data.get("teams", [])
    logger.info(f"Fetched {len(teams_list)} NBA teams")
    return data


def parse_nba_teams(data: dict) -> list:
    """Parse NBA teams from ESPN data.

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
            "conference": t.get("conference", {}).get("name") if isinstance(t.get("conference"), dict) else "",
            "division": t.get("division", {}).get("name") if isinstance(t.get("division"), dict) else "",
            "record": t.get("record", {}).get("items", [{}])[0].get("summary", "") if t.get("record", {}).get("items") else "",
        }
        teams.append(team)
    return teams


def collect_nba_teams() -> dict:
    """Main collection function for NBA teams.

    Returns:
        Dict with 'success' flag, 'teams' list, 'count', and 'error' if any.
    """
    client = ESPNClient(timeout=15, request_interval=2.0)
    data = fetch_nba_teams(client)

    if not data:
        return {"success": False, "teams": [], "count": 0, "error": "No data fetched"}

    teams = parse_nba_teams(data)
    return {
        "success": True,
        "teams": teams,
        "count": len(teams),
        "error": None,
    }


if __name__ == "__main__":
    result = collect_nba_teams()
    print(f"NBA Teams Collection:")
    print(f"  Success: {result['success']}")
    print(f"  Teams: {result['count']}")
    if result["teams"]:
        t = result["teams"][0]
        print(f"  First team: {t['team_name']} ({t['team_abbreviation']}) - ID: {t['espn_team_id']}")
    if result["error"]:
        print(f"  Error: {result['error']}")