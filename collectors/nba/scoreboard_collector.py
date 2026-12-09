"""NBA Scoreboard and Schedule Collector.

Collects NBA games with scores, status, and odds from ESPN API.
Verified endpoint: https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard
Returns HTTP 200 with games data.
"""

import sys
import os
import json
import logging
from datetime import datetime, timezone

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from sports_data.espn_client import ESPNClient

logger = logging.getLogger(__name__)


def fetch_nba_scoreboard(client: ESPNClient, timeout: int = 15) -> dict:
    """Fetch NBA scoreboard/games from ESPN API.

    Args:
        client: ESPNClient instance.
        timeout: Request timeout in seconds.

    Returns:
        Dict with games data, or empty dict on failure.
    """
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
    data = client.get(url)

    # Validate we have events
    events = data.get("events", [])
    if not events:
        logger.warning("NBA scoreboard returned no events")
        return {}

    logger.info(f"Fetched {len(events)} NBA games from scoreboard")
    return data


def parse_nba_games(data: dict) -> list:
    """Parse NBA games from ESPN scoreboard data.

    Args:
        data: Raw ESPN scoreboard data.

    Returns:
        List of dicts with parsed game information.
    """
    games = []
    for ev in data.get("events", []):
        comp = ev.get("competitions", [{}])[0]
        comps = comp.get("competitors", [])

        if len(comps) < 2:
            continue

        home = next((c for c in comps if c.get("homeAway") == "home"), comps[0])
        away = next((c for c in comps if c.get("homeAway") == "away"), comps[1])

        home_name = home["team"]["displayName"]
        away_name = away["team"]["displayName"]
        home_id = home["team"]["id"]
        away_id = away["team"]["id"]
        home_abbr = home["team"].get("abbreviation", "")
        away_abbr = away["team"].get("abbreviation", "")

        # Status
        status_state = ev.get("status", {}).get("type", {}).get("state", "pre")

        # Odds
        odds_list = comp.get("odds", [])
        odds_provider = odds_list[0].get("provider", {}).get("name", "") if odds_list else ""
        home_ml = odds_list[0].get("homeTeamOdds", {}).get("moneyLine", "") if odds_list else ""
        away_ml = odds_list[0].get("awayTeamOdds", {}).get("moneyLine", "") if odds_list else ""
        home_spread = odds_list[0].get("homeTeamOdds", {}).get("spreadOdds", "") if odds_list else ""
        away_spread = odds_list[0].get("awayTeamOdds", {}).get("spreadOdds", "") if odds_list else ""
        over_under = odds_list[0].get("overUnder", "") if odds_list else ""

        game = {
            "event_id": ev.get("id"),
            "season": ev.get("season"),
            "status": status_state,
            "start_time": ev.get("status", {}).get("type", {}).get("shortDetail", ""),
            "home_id": home_id,
            "home_name": home_name,
            "home_abbr": home_abbr,
            "away_id": away_id,
            "away_name": away_name,
            "away_abbr": away_abbr,
            "home_record": home.get("records", [{}])[0].get("summary", "") if home.get("records") else "",
            "away_record": away.get("records", [{}])[0].get("summary", "") if away.get("records") else "",
            "home_ml": home_ml,
            "away_ml": away_ml,
            "home_spread": home_spread,
            "away_spread": away_spread,
            "over_under": over_under,
            "odds_provider": odds_provider,
        }
        games.append(game)

    return games


def collect_nba_scoreboard() -> dict:
    """Main collection function for NBA scoreboard.

    Returns:
        Dict with 'success' flag, 'games' list, 'count', and 'error' if any.
    """
    client = ESPNClient(timeout=15, request_interval=2.0)
    data = fetch_nba_scoreboard(client)

    if not data:
        return {"success": False, "games": [], "count": 0, "error": "No data fetched"}

    games = parse_nba_games(data)
    return {
        "success": True,
        "games": games,
        "count": len(games),
        "error": None,
    }


if __name__ == "__main__":
    result = collect_nba_scoreboard()
    print(f"NBA Scoreboard Collection:")
    print(f"  Success: {result['success']}")
    print(f"  Games: {result['count']}")
    if result["games"]:
        g = result["games"][0]
        print(f"  First game: {g['home_name']} vs {g['away_name']} (Status: {g['status']})")
    if result["error"]:
        print(f"  Error: {result['error']}")