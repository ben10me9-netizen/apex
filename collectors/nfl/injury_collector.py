"""NFL Injury Reports Collector.

Collects NFL injury information from ESPN API.
Verified endpoint: https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries
Returns HTTP 200 with injury blocks by team. Status values include Out, Questionable, Probable.
"""

import sys
import os
import json
import logging
from sports_data.espn_client import ESPNClient

logger = logging.getLogger(__name__)


def fetch_nfl_injuries(client: ESPNClient, timeout: int = 15) -> dict:
    """Fetch NFL injury reports from ESPN API.

    Args:
        client: ESPNClient instance.
        timeout: Request timeout in seconds.

    Returns:
        Dict with injury data, or empty dict on failure.
    """
    url = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
    data = client.get(url)

    injury_blocks = data.get("injuries", [])
    logger.info(f"Fetched NFL injury blocks for {len(injury_blocks)} teams")
    return data


def parse_nfl_injuries(data: dict) -> list:
    """Parse NFL injury reports from ESPN data.

    Args:
        data: Raw ESPN injury data.

    Returns:
        List of dicts with parsed injury information.
    """
    injuries = []
    for block in data.get("injuries", []):
        team_name = block.get("displayName", "N/A")
        for inj in block.get("injuries", []):
            athlete = inj.get("athlete", {}).get("displayName", "N/A")
            status = inj.get("status", "N/A")
            comment = inj.get("shortComment", "N/A")
            injury = {
                "team_name": team_name,
                "player_name": athlete,
                "status": status,
                "description": comment,
            }
            injuries.append(injury)
    return injuries


def collect_nfl_injuries() -> dict:
    """Main collection function for NFL injury reports.

    Returns:
        Dict with 'success' flag, 'injuries' list, 'count', and 'error' if any.
    """
    client = ESPNClient(timeout=15, request_interval=2.0)
    data = fetch_nfl_injuries(client)

    if not data:
        return {"success": False, "injuries": [], "count": 0, "error": "No data fetched"}

    injuries = parse_nfl_injuries(data)
    return {
        "success": True,
        "injuries": injuries,
        "count": len(injuries),
        "error": None,
    }


if __name__ == "__main__":
    result = collect_nfl_injuries()
    print(f"NFL Injury Reports Collection:")
    print(f"  Success: {result['success']}")
    print(f"  Injuries: {result['count']}")
    if result["injuries"]:
        for inf in result["injuries"][:3]:
            print(f"  - {inf['player_name']}: {inf['status']} - {inf['description']}")
    if result["error"]:
        print(f"  Error: {result['error']}")