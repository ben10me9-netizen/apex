"""Apex Quant v4 — Free Confirmed Starting Lineups & NHL Starting Goalie Feed.

Fetches free ESPN game summary feeds to detect confirmed NBA starting 5s,
confirmed NHL starting goalies (flagging backup goalies), and NFL pre-game
starter/inactive updates without consuming any paid API credits.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any

import requests

_SPORT_PATHS = {
    "NBA": "basketball/nba",
    "NHL": "hockey/nhl",
    "NFL": "football/nfl",
    "CBB": "basketball/mens-college-basketball",
}

_LINEUP_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_LINEUP_CACHE_TTL = 180.0  # 3 minutes


def fetch_game_lineup_status(
    sport: str,
    event_id: str,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Fetch confirmed starters / NHL starting goalies for a single ESPN event."""
    sp = str(sport).upper()
    ev_id = str(event_id or "").strip()
    path = _SPORT_PATHS.get(sp)
    if not path or not ev_id:
        return {"event_id": ev_id, "confirmed": False, "starters_by_team": {}, "nhl_goalies": {}, "notes": []}

    cache_key = (sp, ev_id)
    now = time.time()
    if not force_refresh:
        cached = _LINEUP_CACHE.get(cache_key)
        if cached and (now - cached[0]) < _LINEUP_CACHE_TTL:
            return cached[1]

    url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/summary?event={ev_id}"
    starters_by_team: dict[str, list[dict[str, Any]]] = {}
    nhl_goalies: dict[str, dict[str, Any]] = {}
    notes: list[str] = []

    try:
        resp = requests.get(url, timeout=4.5)
        if resp.status_code == 200:
            data = resp.json()

            # 1. Check boxscore players for confirmed starters / starting goalies
            for team_blk in (data.get("boxscore") or {}).get("players") or []:
                team_abbr = str((team_blk.get("team") or {}).get("abbreviation") or "").upper()
                if not team_abbr:
                    continue
                team_starters: list[dict[str, Any]] = []
                for stat_grp in team_blk.get("statistics") or []:
                    grp_name = str(stat_grp.get("name") or "").lower()
                    for ath_entry in stat_grp.get("athletes") or []:
                        ath = ath_entry.get("athlete") or {}
                        name = str(ath.get("displayName") or "").strip()
                        pos = str((ath.get("position") or {}).get("abbreviation") or "").upper()
                        is_starter = bool(ath_entry.get("starter"))
                        if not name:
                            continue
                        if is_starter:
                            team_starters.append({"name": name, "pos": pos})
                        if sp == "NHL" and (pos == "G" or "goalie" in grp_name):
                            if is_starter or team_abbr not in nhl_goalies:
                                nhl_goalies[team_abbr] = {
                                    "name": name,
                                    "confirmed": is_starter,
                                    "status": "Confirmed Starter" if is_starter else "Projected / Listed",
                                }
                if team_starters:
                    starters_by_team[team_abbr] = team_starters[:6]

            # 2. Check rosters / gameInfo / injuries for probable starting goalies or late scratches
            for inj_blk in data.get("injuries") or []:
                team_abbr = str((inj_blk.get("team") or {}).get("abbreviation") or "").upper()
                for item in (inj_blk.get("injuries") or [])[:6]:
                    ath = item.get("athlete") or {}
                    name = str(ath.get("displayName") or "")
                    pos = str((ath.get("position") or {}).get("abbreviation") or "").upper()
                    status = str(item.get("status") or "")
                    if name and status:
                        if sp == "NHL" and pos == "G" and status.lower() in ("out", "injured reserve", "day-to-day"):
                            notes.append(f"{team_abbr} Goalie {name} ({status}) — backup goalie boost alert")
    except Exception:
        pass

    result = {
        "event_id": ev_id,
        "sport": sp,
        "confirmed": bool(starters_by_team or any(g.get("confirmed") for g in nhl_goalies.values())),
        "starters_by_team": starters_by_team,
        "nhl_goalies": nhl_goalies,
        "notes": notes,
    }
    _LINEUP_CACHE[cache_key] = (now, result)
    return result


def fetch_slate_lineups(
    sport: str,
    games: list[dict[str, Any]],
    force_refresh: bool = False,
) -> dict[str, dict[str, Any]]:
    """Fetch confirmed lineups/goalies across a slate of games in parallel."""
    sp = str(sport).upper()
    ev_ids = [str(g.get("event_id", "")) for g in (games or []) if g.get("event_id")]
    if not ev_ids:
        return {}
    out: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(ev_ids)))) as pool:
        futs = {eid: pool.submit(fetch_game_lineup_status, sp, eid, force_refresh) for eid in ev_ids}
        for eid, fut in futs.items():
            try:
                out[eid] = fut.result()
            except Exception:
                pass
    return out
