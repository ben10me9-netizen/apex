"""Apex Quant v3.0 — Weekly Schedule, Odds Capacity & Payout Roadmap Planner.

Fetches the real upcoming 7-day ESPN schedule across NBA, NFL, NHL, and CBB,
computes each day's realistic parlay odds capacity across any custom Min–Max
odds range (down to -2500 alt floors), and connects directly to the 7-Gate
Context Brain + XGBoost Hybrid + Correlated SGP engine to build any day's
multi-sport parlay in 1 click.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import math
import time
from typing import Any, Callable
from zoneinfo import ZoneInfo

import requests

from stats_engine import SPORT_ENDPOINTS, parse_american_odds

ET = ZoneInfo("America/New_York")
_SCHEDULE_CACHE: dict[tuple[tuple[str, ...], int], tuple[float, dict[str, list[dict[str, Any]]]]] = {}
_SCHEDULE_CACHE_TTL = 600.0


def _am_to_dec(am: int | float) -> float:
    v = float(am)
    if v >= 100.0:
        return 1.0 + v / 100.0
    if v <= -100.0:
        return 1.0 + 100.0 / abs(v)
    return 1.50


def _dec_to_am(dec: float) -> int:
    d = max(1.01, float(dec))
    if d >= 2.0:
        return int(round((d - 1.0) * 100.0))
    return int(round(-100.0 / (d - 1.0)))


def _implied_prob_from_dec(dec: float) -> float:
    return min(0.98, max(0.02, 1.0 / max(1.01, float(dec))))


def _fetch_sport_day_games(sport: str, date_str: str) -> list[dict[str, Any]]:
    cfg = SPORT_ENDPOINTS.get(sport)
    if not cfg:
        return []
    base_url = cfg["scoreboard"]
    sep = "&" if "?" in base_url else "?"
    url = f"{base_url}{sep}dates={date_str}"
    try:
        resp = requests.get(url, timeout=4.5)
        if resp.status_code != 200:
            return []
        data = resp.json()
        out = []
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            competitors = comp.get("competitors", [])
            if len(competitors) < 2:
                continue
            home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
            state = ev.get("status", {}).get("type", {}).get("state", "pre")

            odds_list = comp.get("odds", [])
            book = odds_list[0] if odds_list else {}
            h_odds_obj = book.get("homeTeamOdds", {})
            a_odds_obj = book.get("awayTeamOdds", {})
            h_ml_am, h_ml_dec = parse_american_odds(h_odds_obj.get("moneyLine"))
            a_ml_am, a_ml_dec = parse_american_odds(a_odds_obj.get("moneyLine"))
            h_sp_am, _ = parse_american_odds(h_odds_obj.get("spreadOdds"))
            a_sp_am, _ = parse_american_odds(a_odds_obj.get("spreadOdds"))
            raw_spread = float(book["spread"]) if book.get("spread") is not None else None
            home_spread = None
            if raw_spread is not None:
                abs_sp = abs(raw_spread)
                if a_odds_obj.get("favorite") is True:
                    home_spread = abs_sp
                elif h_odds_obj.get("favorite") is True:
                    home_spread = -abs_sp
                else:
                    home_spread = raw_spread

            h_team = home.get("team", {})
            a_team = away.get("team", {})
            out.append({
                "sport": sport,
                "event_id": str(ev.get("id", "")),
                "state": state,
                "start_time": ev.get("status", {}).get("type", {}).get("shortDetail", ""),
                "home_id": str(h_team.get("id", "")),
                "home_name": h_team.get("displayName", ""),
                "home_abbr": h_team.get("abbreviation", ""),
                "home_record": (home.get("records") or [{}])[0].get("summary", "0-0"),
                "away_id": str(a_team.get("id", "")),
                "away_name": a_team.get("displayName", ""),
                "away_abbr": a_team.get("abbreviation", ""),
                "away_record": (away.get("records") or [{}])[0].get("summary", "0-0"),
                "matchup": f"{a_team.get('abbreviation', '')} @ {h_team.get('abbreviation', '')}",
                "provider": book.get("provider", {}).get("name", "DraftKings"),
                "spread": home_spread,
                "over_under": float(book["overUnder"]) if book.get("overUnder") is not None else None,
                "home_ml": h_ml_am,
                "home_ml_dec": h_ml_dec,
                "away_ml": a_ml_am,
                "away_ml_dec": a_ml_dec,
                "home_spread_odds": h_sp_am,
                "away_spread_odds": a_sp_am,
            })
        return out
    except Exception:
        return []


def fetch_upcoming_week_schedule(
    sports: list[str] | None = None,
    days: int = 7,
) -> dict[str, list[dict[str, Any]]]:
    """Fetch real upcoming ESPN games for the next `days` calendar days in ET."""
    clean_sports = [s.upper() for s in (sports or ["NBA", "NFL", "NHL"]) if s.upper() in SPORT_ENDPOINTS]
    if not clean_sports:
        clean_sports = ["NBA", "NFL", "NHL"]
    days = max(1, min(14, int(days)))

    cache_key = (tuple(sorted(clean_sports)), days)
    now_ts = time.time()
    cached = _SCHEDULE_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < _SCHEDULE_CACHE_TTL:
        return cached[1]

    today_et = datetime.now(ET).date()
    date_list = [(today_et + timedelta(days=i)) for i in range(days)]
    by_date: dict[str, list[dict[str, Any]]] = {d.isoformat(): [] for d in date_list}

    tasks = []
    for d in date_list:
        d_iso = d.isoformat()
        d_compact = d.strftime("%Y%m%d")
        for sp in clean_sports:
            tasks.append((sp, d_iso, d_compact))

    def _run_task(item):
        sp, d_iso, d_compact = item
        return d_iso, _fetch_sport_day_games(sp, d_compact)

    with ThreadPoolExecutor(max_workers=min(12, max(2, len(tasks)))) as pool:
        for d_iso, games in pool.map(_run_task, tasks):
            by_date[d_iso].extend(games)

    _SCHEDULE_CACHE[cache_key] = (now_ts, by_date)
    return by_date


def build_weekly_roadmap(
    sports: list[str] | None = None,
    days: int = 7,
    picks_per_game: int = 2,
    avg_leg_odds: int | None = None,
    min_leg_odds: int = -900,
    max_leg_odds: int = -300,
    target_decimal: float = 10.0,
    start_stake: float = 2.0,
    mode: str = "smart_rollover",
    reinvest_pct: float = 50.0,
    edge_boost_pct: float = 3.0,
    schedule_override: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Build a 7-day odds capacity & payout roadmap across any custom Min–Max odds range."""
    schedule = schedule_override if schedule_override is not None else fetch_upcoming_week_schedule(sports, days)
    picks_per_game = max(1, min(6, int(picks_per_game)))
    target_dec = max(1.5, min(500.0, float(target_decimal)))
    start_stake = max(0.5, float(start_stake))
    reinvest_frac = max(0.1, min(1.0, float(reinvest_pct) / 100.0))

    if avg_leg_odds is not None:
        low_am = int(avg_leg_odds)
        high_am = int(avg_leg_odds)
        leg_dec = _am_to_dec(avg_leg_odds)
    else:
        low_am, high_am = sorted((int(min_leg_odds), int(max_leg_odds)))
        dec_low = _am_to_dec(low_am)
        dec_high = _am_to_dec(high_am)
        # Geometric midpoint decimal across the user's chosen range
        leg_dec = math.sqrt(dec_low * dec_high)
        avg_leg_odds = _dec_to_am(leg_dec)

    raw_imp = _implied_prob_from_dec(leg_dec)
    est_leg_prob = min(0.96, max(0.35, raw_imp + (float(edge_boost_pct) / 100.0) * (1.0 - raw_imp) * 2.0))

    legs_needed_for_target = max(1, min(25, int(math.ceil(math.log(target_dec) / max(1e-6, math.log(leg_dec))))))

    roadmap_days: list[dict[str, Any]] = []
    rolling_stake = start_stake
    total_locked_profit = 0.0
    total_staked_fixed = 0.0
    total_potential_fixed_profit = 0.0
    qualifying_days = 0
    total_games_week = 0

    for d_iso in sorted(schedule.keys()):
        games = [g for g in schedule[d_iso] if g.get("state") != "post"]
        total_games = len(games)
        total_games_week += total_games

        by_sport: dict[str, int] = defaultdict(int)
        for g in games:
            by_sport[g["sport"]] += 1

        usable_games = min(total_games, 12)
        max_quality_picks = min(25, usable_games * picks_per_game)
        max_achievable_dec = round(min(999.0, leg_dec ** max_quality_picks), 2) if max_quality_picks > 0 else 1.0
        can_hit_target = max_quality_picks >= legs_needed_for_target and total_games >= 1

        if len(by_sport) >= 2 and total_games >= 10:
            slate_grade = "Mega Multi-Sport Day"
        elif total_games >= 8:
            slate_grade = "Heavy Slate"
        elif total_games >= 3:
            slate_grade = "Standard Slate"
        elif total_games >= 1:
            slate_grade = "Light Slate"
        else:
            slate_grade = "Off Day"

        if can_hit_target:
            qualifying_days += 1
            planned_legs = legs_needed_for_target
            planned_dec = round(leg_dec ** planned_legs, 2)
            planned_am = _dec_to_am(planned_dec)
            est_hit_pct = round((est_leg_prob ** planned_legs) * 100.0, 1)

            if mode == "fixed":
                day_stake = round(start_stake, 2)
                day_payout = round(day_stake * planned_dec, 2)
                day_profit = round(day_payout - day_stake, 2)
                total_staked_fixed += day_stake
                total_potential_fixed_profit += day_profit
                banked_today = 0.0
            elif mode == "full_rollover":
                day_stake = round(rolling_stake, 2)
                day_payout = round(day_stake * planned_dec, 2)
                day_profit = round(day_payout - day_stake, 2)
                rolling_stake = day_payout
                banked_today = 0.0
            else:
                day_stake = round(rolling_stake, 2)
                day_payout = round(day_stake * planned_dec, 2)
                day_profit = round(day_payout - day_stake, 2)
                next_stake = round(max(start_stake, day_payout * reinvest_frac), 2)
                banked_today = round(max(0.0, day_payout - next_stake), 2)
                total_locked_profit += banked_today
                rolling_stake = next_stake
        else:
            planned_legs = max_quality_picks
            planned_dec = max_achievable_dec if max_quality_picks > 0 else 0.0
            planned_am = _dec_to_am(planned_dec) if planned_dec > 1.01 else 0
            est_hit_pct = round((est_leg_prob ** planned_legs) * 100.0, 1) if planned_legs > 0 else 0.0
            day_stake = 0.0
            day_payout = 0.0
            day_profit = 0.0
            banked_today = 0.0

        dt_obj = datetime.strptime(d_iso, "%Y-%m-%d")
        roadmap_days.append({
            "date": d_iso,
            "day_label": dt_obj.strftime("%a, %b %d"),
            "total_games": total_games,
            "games_by_sport": dict(by_sport),
            "sample_matchups": [f"{g['sport']}: {g['matchup']}" for g in games[:8]],
            "slate_grade": slate_grade,
            "max_quality_picks": max_quality_picks,
            "max_achievable_dec": max_achievable_dec,
            "legs_needed_for_target": legs_needed_for_target,
            "can_hit_target": can_hit_target,
            "planned_legs": planned_legs,
            "planned_dec": planned_dec,
            "planned_am": planned_am,
            "est_hit_prob_pct": est_hit_pct,
            "day_stake": day_stake,
            "potential_payout": day_payout,
            "potential_profit": day_profit,
            "banked_profit": banked_today,
        })

    if mode == "fixed":
        projected_end_bankroll = round(start_stake + total_potential_fixed_profit, 2)
        summary_note = (
            f"Fixed ${start_stake:.2f}/day across {qualifying_days} qualifying target days "
            f"(total risked ${total_staked_fixed:.2f})."
        )
    elif mode == "full_rollover":
        projected_end_bankroll = round(rolling_stake, 2)
        summary_note = (
            f"Full rollover starting at ${start_stake:.2f} across {qualifying_days} target days "
            f"(high variance — every hit rolls into the next day)."
        )
    else:
        projected_end_bankroll = round(total_locked_profit + rolling_stake, 2)
        summary_note = (
            f"Smart Rollover: reinvests {reinvest_pct:.0f}% of each hit and locks "
            f"{100.0 - reinvest_pct:.0f}% as safe profit (${total_locked_profit:.2f} locked)."
        )

    return {
        "days": roadmap_days,
        "summary": {
            "total_games_week": total_games_week,
            "qualifying_days": qualifying_days,
            "legs_needed_for_target": legs_needed_for_target,
            "min_leg_odds": low_am,
            "max_leg_odds": high_am,
            "avg_leg_odds": int(avg_leg_odds),
            "avg_leg_dec": round(leg_dec, 3),
            "est_single_leg_hit_pct": round(est_leg_prob * 100.0, 1),
            "target_decimal": target_dec,
            "target_american": _dec_to_am(target_dec),
            "start_stake": start_stake,
            "mode": mode,
            "projected_end_bankroll": projected_end_bankroll,
            "total_locked_profit": round(total_locked_profit, 2),
            "note": summary_note,
        },
    }


def build_day_parlay_plan(
    date_iso: str,
    sports: list[str] | None = None,
    min_leg_odds: int = -900,
    max_leg_odds: int = -300,
    target_decimal: float = 10.0,
    picks_per_game: int = 2,
    stake: float = 2.0,
    live_only: bool = False,
    selected_markets: list[str] | None = None,
    include_game_picks: bool = True,
    model_loader: Callable[[str, dict[str, Any]], list[dict[str, Any]]] | None = None,
    nfl_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Connect a Weekly Planner date directly to the 7-Gate Lock Brain + SGP Copula builder."""
    import context_brain
    import sgp_engine

    clean_sports = [s.upper() for s in (sports or ["NBA", "NFL", "NHL"]) if s.upper() in SPORT_ENDPOINTS]
    low_am, high_am = sorted((int(min_leg_odds), int(max_leg_odds)))
    target_dec = max(1.5, min(500.0, float(target_decimal)))
    picks_per_game = max(1, min(6, int(picks_per_game)))
    stake = max(0.5, float(stake))

    d_compact = date_iso.replace("-", "")
    games_by_sport: dict[str, list[dict[str, Any]]] = {}
    with ThreadPoolExecutor(max_workers=max(1, len(clean_sports))) as pool:
        futs = {sp: pool.submit(_fetch_sport_day_games, sp, d_compact) for sp in clean_sports}
        for sp, fut in futs.items():
            gs = [g for g in fut.result() if g.get("state") != "post"]
            if gs:
                games_by_sport[sp] = gs[:8]  # cap at 8 games per sport for fast response

    if not games_by_sport:
        return {
            "date": date_iso,
            "legs": [],
            "message": f"No upcoming games found on {date_iso} for {', '.join(clean_sports)}.",
        }

    all_candidates: list[dict[str, Any]] = []
    for sp, gs in games_by_sport.items():
        res = context_brain.find_high_confidence_picks(
            sport=sp,
            games=gs,
            min_odds=low_am,
            max_odds=high_am,
            include_props=True,
            include_game_picks=include_game_picks,
            selected_markets=selected_markets,
            limit=30,
            live_books_only=live_only,
            nfl_data=nfl_data if sp == "NFL" else None,
            model_loader=model_loader,
        )
        all_candidates.extend(res.get("picks") or [])

    # Always prioritize real pulled sportsbook lines ahead of Model Est. previews
    all_candidates.sort(
        key=lambda p: (
            1 if str(p.get("source", "")) != "Model Est." else 0,
            float(p.get("lock_score", 0.0)),
            float(p.get("hit_prob_pct", 0.0)),
        ),
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    per_game_counts: dict[str, int] = defaultdict(int)
    seen_targets: set[tuple[str, str]] = set()
    running_dec = 1.0

    for cand in all_candidates:
        if len(selected) >= 25 or running_dec >= target_dec:
            break
        ev_key = f"{cand.get('sport')}|{cand.get('event_id') or cand.get('matchup')}"
        if per_game_counts[ev_key] >= picks_per_game:
            continue
        t_key = (ev_key, str(cand.get("target") or "").lower())
        if t_key in seen_targets:
            continue
        dec = float(cand.get("decimal_odds") or _am_to_dec(cand.get("american_odds", -200)))
        if dec <= 1.01:
            continue
        selected.append(cand)
        per_game_counts[ev_key] += 1
        seen_targets.add(t_key)
        running_dec *= dec

    if not selected:
        return {
            "date": date_iso,
            "legs": [],
            "message": f"No qualified picks passed the 7-Gate Context Brain in [{low_am}, {high_am}] for {date_iso}. Try widening the odds range or unchecking Live-only.",
        }

    sgp_sim = sgp_engine.simulate_correlated_sgp(selected, sims=20000)
    total_dec = round(running_dec, 2)
    total_am = _dec_to_am(total_dec)
    live_count = sum(1 for c in selected if str(c.get("source", "")) != "Model Est.")
    preview_count = len(selected) - live_count

    return {
        "date": date_iso,
        "leg_count": len(selected),
        "target_decimal": target_dec,
        "target_reached": total_dec >= target_dec * 0.92,
        "total_decimal": total_dec,
        "total_american": total_am,
        "stake": round(stake, 2),
        "potential_payout": round(stake * total_dec, 2),
        "potential_profit": round(stake * (total_dec - 1.0), 2),
        "correlated_hit_prob_pct": sgp_sim["correlated_hit_prob_pct"],
        "naive_hit_prob_pct": sgp_sim["naive_hit_prob_pct"],
        "correlation_lift_pct": sgp_sim["correlation_lift_pct"],
        "synergy_verdict": sgp_sim["synergy_verdict"],
        "live_legs_count": live_count,
        "preview_legs_count": preview_count,
        "legs": selected,
        "message": (
            f"Built {len(selected)}-leg parlay ({total_dec}x / {'+' if total_am > 0 else ''}{total_am}) "
            f"for {date_iso}: {live_count} live FanDuel legs, {preview_count} model-preview legs."
        ),
    }
