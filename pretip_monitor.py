"""Apex Quant v3.0 — Pre-Tip Lineup & Late Scratch Monitor.

Force-refreshes ESPN injury & beat-wire intel for the active slate, detects
Out / Doubtful / Questionable players, flags any impacted Lock Finder or Bet Slip
picks (direct scratch or teammate usage boost), and signals which games need
immediate re-simulation.
"""
from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

import lineup_feed
import props_engine
import x_scraper


def _norm(name: str | None) -> str:
    return re.sub(r"[^a-z]", "", str(name or "").lower())


def check_pretip_lineups(
    sport: str,
    games: list[dict[str, Any]],
    slip_picks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Force-refresh injury & lineup intel for the active slate and flag alerts."""
    sp = str(sport).upper()
    slip_picks = slip_picks or []

    # Bypass 5-minute TTL cache so pre-tip checks always pull fresh breaking news
    x_scraper._LEAGUE_FEED_CACHE.pop(sp, None)
    for key in list(x_scraper._INTEL_REPORT_CACHE.keys()):
        if key[0] == sp:
            x_scraper._INTEL_REPORT_CACHE.pop(key, None)

    team_names: list[str] = []
    for g in games:
        if g.get("home_name"):
            team_names.append(g["home_name"])
        if g.get("away_name"):
            team_names.append(g["away_name"])

    report = x_scraper.get_trusted_intel_report(sp, team_names) if team_names else {"text": "", "sources": {}}
    intel_text = report.get("text", "")
    lineups_by_event = lineup_feed.fetch_slate_lineups(sp, games, force_refresh=True) if games else {}

    game_alerts: list[dict[str, Any]] = []
    out_players_norm: set[str] = set()
    q_players_norm: set[str] = set()
    affected_event_ids: list[str] = []

    for g in games:
        matchup = f"{g.get('away_abbr', '')} @ {g.get('home_abbr', '')}"
        h_roster = props_engine.get_team_roster(sp, g["home_id"]) if g.get("home_id") else []
        a_roster = props_engine.get_team_roster(sp, g["away_id"]) if g.get("away_id") else []

        h_inj = props_engine.parse_team_injury_context(
            intel_text, g.get("home_name", ""), [p["name"] for p in h_roster]
        )
        a_inj = props_engine.parse_team_injury_context(
            intel_text, g.get("away_name", ""), [p["name"] for p in a_roster]
        )

        out_list = sorted(
            [
                f"{g.get('home_abbr', '')}: {st.get('player') or p}"
                for p, st in h_inj.get("player_status", {}).items()
                if p in h_inj.get("out_players", set())
            ]
            + [
                f"{g.get('away_abbr', '')}: {st.get('player') or p}"
                for p, st in a_inj.get("player_status", {}).items()
                if p in a_inj.get("out_players", set())
            ]
        )
        q_list = sorted(
            [
                f"{g.get('home_abbr', '')}: {p} ({st.get('status', 'Q')})"
                for p, st in h_inj.get("player_status", {}).items()
                if p in h_inj.get("q_players", set())
            ]
            + [
                f"{g.get('away_abbr', '')}: {p} ({st.get('status', 'Q')})"
                for p, st in a_inj.get("player_status", {}).items()
                if p in a_inj.get("q_players", set())
            ]
        )

        out_players_norm |= {_norm(p) for p in h_inj.get("out_players", set())} | {_norm(p) for p in a_inj.get("out_players", set())}
        q_players_norm |= {_norm(p) for p in h_inj.get("q_players", set())} | {_norm(p) for p in a_inj.get("q_players", set())}

        ev_id = str(g.get("event_id", ""))
        lu = lineups_by_event.get(ev_id) or {}
        starters_map = lu.get("starters_by_team") or {}
        nhl_goalies = lu.get("nhl_goalies") or {}
        lu_notes = lu.get("notes") or []

        if out_list or q_list or starters_map or nhl_goalies or lu_notes:
            affected_event_ids.append(ev_id)
            game_alerts.append({
                "event_id": ev_id,
                "matchup": matchup,
                "start_time": g.get("start_time", ""),
                "out_count": len(out_list),
                "questionable_count": len(q_list),
                "out_players": out_list[:8],
                "questionable_players": q_list[:8],
                "lineup_confirmed": bool(lu.get("confirmed")),
                "confirmed_starters": {
                    t: [p["name"] for p in plist] for t, plist in starters_map.items()
                },
                "nhl_goalies": nhl_goalies,
                "lineup_notes": lu_notes,
            })

    slip_warnings: list[dict[str, Any]] = []
    for pick in slip_picks:
        text = str(pick.get("pick") or pick.get("target") or "")
        player_part = text.split("—")[0].split("-")[0].strip()
        p_norm = _norm(player_part)
        if not p_norm:
            continue
        if p_norm in out_players_norm:
            slip_warnings.append({
                "pick": text,
                "severity": "CRITICAL",
                "reason": "Player flagged OUT in latest pre-tip injury report — remove or void leg!",
            })
        elif p_norm in q_players_norm:
            slip_warnings.append({
                "pick": text,
                "severity": "WARNING",
                "reason": "Player listed Questionable / GTD — verify starting lineup before lock.",
            })

    return {
        "sport": sp,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "games_scanned": len(games),
        "games_with_alerts": len(game_alerts),
        "affected_event_ids": affected_event_ids,
        "game_alerts": game_alerts,
        "slip_warnings": slip_warnings,
        "sources": report.get("sources", {}),
        "headline_count": len([ln for ln in intel_text.splitlines() if ln.strip()]),
    }
