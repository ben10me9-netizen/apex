import re
import time
import requests
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from stats_engine import SPORT_ENDPOINTS, get_deep_team_profile
from probability_utils import (
    blend_two_way_probabilities,
    blend_with_market,
    normalize_two_way_probabilities,
    devig_two_way_probabilities,
    stable_seed,
)
from form_utils import (
    DEFAULT_MIN_RATIO,
    form_label,
    form_rejection,
    recent_form,
)
import context_brain
import prop_ml_engine

try:
    from live_prop_lines import fetch_live_book_props, fetch_fanduel_alt_props, get_fanduel_snapshot_info
except ImportError:
    def fetch_live_book_props(*args, **kwargs):
        return {}

    def fetch_fanduel_alt_props(*args, **kwargs):
        return {}

    def get_fanduel_snapshot_info(*args, **kwargs):
        return {"status": "Unavailable", "age_label": "Unavailable", "captured_at": "", "age_hours": None, "fresh": False}


def _norm_player(name: str) -> str:
    s = str(name).lower().strip()
    s = re.sub(r"[.’']", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _american_to_implied(odds):
    o = float(odds)
    return (100.0 / (o + 100.0) * 100.0) if o > 0 else (abs(o) / (abs(o) + 100.0) * 100.0)


def _prob_to_am(prob_pct):
    p = min(0.96, max(0.04, prob_pct / 100.0))
    if p >= 0.5:
        return int(round(-100.0 * p / (1.0 - p)))
    return int(round(100.0 * (1.0 - p) / p))


def decimal_to_american_int(dec_odds):
    d = float(dec_odds)
    if d >= 2.0:
        return int(round((d - 1.0) * 100.0))
    if d > 1.005:
        return int(round(-100.0 / (d - 1.0)))
    return -10000


def decimal_to_american_str(dec_odds):
    val = decimal_to_american_int(dec_odds)
    return f"+{val}" if val > 0 else f"{val}"


def _am_to_dec(am_odds):
    o = float(am_odds)
    if o > 0:
        return 1.0 + (o / 100.0)
    if o < 0:
        return 1.0 + (100.0 / abs(o))
    return 1.91


def _simulate_positive_yards(rng, mean_val, std_val, sims):
    """Right-skewed Gamma simulation for NFL yardage so floor milestones (10+, 30+) match true non-negative yard distributions."""
    m = max(2.0, float(mean_val))
    s = max(3.5, min(float(std_val), m * 0.52))
    shape = (m / s) ** 2
    scale = (s ** 2) / m
    return rng.gamma(shape, scale, sims)


_ROSTER_CACHE = {}
_RAW_GAMELOG_CACHE = {}
_PROPS_CACHE_TTL = 600.0


def get_team_roster(sport, team_id):
    cfg = SPORT_ENDPOINTS.get(sport, {})
    if not cfg.get("roster"):
        return []
    cache_key = (str(sport), str(team_id))
    now_ts = time.time()
    cached = _ROSTER_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < _PROPS_CACHE_TTL:
        return list(cached[1])
    url = cfg["roster"].format(team_id=team_id)
    players = []
    try:
        data = requests.get(url, timeout=8).json()
        athletes = data.get("athletes", [])
        for entry in athletes:
            if "items" in entry:
                for p in entry["items"]:
                    players.append(
                        {
                            "id": p.get("id"),
                            "name": p.get("displayName"),
                            "pos": p.get("position", {}).get("abbreviation", "UTIL"),
                            "status": p.get("status", {}).get("type", "active"),
                        }
                    )
            else:
                players.append(
                    {
                        "id": entry.get("id"),
                        "name": entry.get("displayName"),
                        "pos": entry.get("position", {}).get("abbreviation", "UTIL"),
                        "status": entry.get("status", {}).get("type", "active"),
                    }
                )
    except Exception:
        pass
    active = [p for p in players if p["id"] and p["status"] == "active"]
    if active:
        _ROSTER_CACHE[cache_key] = (now_ts, active)
    return list(active)


def get_player_gamelog_analysis(sport, athlete_id, opponent_abbr, is_home_tonight):
    cfg = SPORT_ENDPOINTS.get(sport, {})
    if not cfg.get("gamelog") or not athlete_id:
        return None
    cache_key = (str(sport), str(athlete_id))
    now_ts = time.time()
    cached = _RAW_GAMELOG_CACHE.get(cache_key)
    raw_logs = None
    merged_by_event = None
    if cached and (now_ts - cached[0]) < _PROPS_CACHE_TTL:
        raw_logs, merged_by_event = cached[1]
    else:
        url = cfg["gamelog"].format(athlete_id=athlete_id)
        try:
            data = requests.get(url, timeout=7).json()
            top_labels = data.get("labels", [])
            events_meta = data.get("events", {})
            season_types = data.get("seasonTypes", [])
            if not season_types:
                return None

            merged_by_event = {}
            event_order = []

            for st in season_types:
                for cat in st.get("categories", []):
                    cat_name = str(cat.get("name", "")).lower()
                    cat_labels = cat.get("labels") or top_labels
                    if not cat_labels:
                        continue

                    for ev in cat.get("events", []):
                        ev_id = str(ev.get("eventId"))
                        stats = ev.get("stats", [])
                        if len(stats) != len(cat_labels):
                            continue

                        if ev_id not in merged_by_event:
                            ev_info = events_meta.get(ev_id, {})
                            opp = ev_info.get("opponent", {}).get("abbreviation", "")
                            at_vs = ev_info.get("atVs", "vs")
                            merged_by_event[ev_id] = {
                                "_opp": opp,
                                "_is_home": (at_vs != "@"),
                            }
                            event_order.append(ev_id)

                        row = merged_by_event[ev_id]
                        for lbl, val in zip(cat_labels, stats):
                            if sport == "NFL" and lbl == "YDS":
                                if "pass" in cat_name:
                                    row["PASS_YDS"] = val
                                elif "rush" in cat_name:
                                    row["RUSH_YDS"] = val
                                elif "receiv" in cat_name:
                                    row["REC_YDS"] = val
                                else:
                                    row["YDS"] = val
                            else:
                                row[lbl] = val

            raw_logs = [merged_by_event[eid] for eid in event_order]
            _RAW_GAMELOG_CACHE[cache_key] = (now_ts, (raw_logs, merged_by_event))
        except Exception:
            return None

    min_games_req = 3 if sport == "NFL" else 4
    if not raw_logs or len(raw_logs) < min_games_req:
        return None

    last15 = raw_logs[:15]
    last10 = raw_logs[:10]
    last5 = raw_logs[:5]
    venue_logs = [g for g in raw_logs[:15] if g.get("_is_home") == is_home_tonight]
    h2h = [g for g in raw_logs if g.get("_opp", "").upper() == opponent_abbr.upper()]

    return {
        "last15": last15,
        "last10": last10,
        "last5": last5,
        "venue_logs": venue_logs if len(venue_logs) >= 2 else last10,
        "h2h": h2h,
        "by_event": merged_by_event,
    }


def _parse_single_val(raw):
    if raw is None:
        return None
    try:
        if "-" in str(raw) and not str(raw).startswith("-"):
            return float(str(raw).split("-")[0])
        return float(str(raw).replace(",", ""))
    except Exception:
        return None


def parse_stat_series(logs, key):
    combo_map = {
        "PR": ["PTS", "REB"],
        "PRA": ["PTS", "REB", "AST"],
        "PA": ["PTS", "AST"],
        "RA": ["REB", "AST"],
    }
    vals = []
    if key in combo_map:
        parts = combo_map[key]
        for g in logs:
            nums = [_parse_single_val(g.get(k)) for k in parts]
            if all(n is not None for n in nums):
                vals.append(sum(nums))
        return vals

    alias_map = {
        "SOG": ("SOG", "S"),
    }
    keys_to_try = alias_map.get(key, (key,))
    for g in logs:
        v = None
        for k in keys_to_try:
            v = _parse_single_val(g.get(k))
            if v is not None:
                break
        if v is not None:
            vals.append(v)
    return vals


def _parse_minutes(raw):
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in {"-", "--"}:
        return None
    if ":" in text:
        try:
            minutes, seconds = text.split(":", 1)
            return float(minutes) + float(seconds) / 60.0
        except ValueError:
            return None
    return _parse_single_val(text)


def _historical_over_rate(values, line):
    over_hits = sum(1 for value in values if value > line)
    under_hits = sum(1 for value in values if value < line)
    decided = over_hits + under_hits
    rate = (over_hits / decided * 100.0) if decided else 0.0
    return over_hits, decided, rate


def _minutes_projection(logs):
    values = [value for value in (_parse_minutes(row.get("MIN")) for row in logs[:15]) if value is not None and value > 0]
    if not values:
        return None
    recent5 = values[:5]
    recent10 = values[:10]
    projected = (0.50 * float(np.mean(recent5))) + (0.30 * float(np.mean(recent10))) + (0.20 * float(np.mean(values)))
    return {
        "projected": round(projected, 1),
        "l10_average": round(float(np.mean(recent10)), 1),
        "recent_low": round(float(np.percentile(recent10, 20)), 1),
        "recent_high": round(float(np.percentile(recent10, 80)), 1),
        "sample_count": len(values),
        "recent_values": [round(value, 1) for value in recent10],
    }


def _per_minute_values(logs, stat_key):
    rates = []
    for row in logs:
        minutes = _parse_minutes(row.get("MIN"))
        values = parse_stat_series([row], stat_key)
        if minutes and minutes > 0 and values:
            rates.append(values[0] / minutes)
    return rates


def _availability_from_status(status):
    low = str(status or "").lower()
    if re.search(r"\b(out|inactive|ir|ruled out|will not play|won't play)\b", low):
        return "out", 0.0
    if "doubtful" in low or "not expected to play" in low:
        return "doubtful", 0.25
    if any(term in low for term in ("questionable", "game-time decision", "gtd", "day-to-day", "day to day")):
        return "questionable", 0.65
    if "probable" in low or "expected to play" in low:
        return "probable", 0.90
    if any(term in low for term in ("available", "cleared to play", "will play")):
        return "available", 0.97
    return None, None


def _availability_minutes_factor(status):
    return {
        "reported out": 0.75,
        "doubtful": 0.80,
        "questionable": 0.90,
        "probable": 0.96,
        "available": 0.98,
        "out": 1.0,
    }.get(status, 1.0)


def parse_pct_series(logs, key):
    made, att = 0.0, 0.0
    for g in logs:
        raw = str(g.get(key, ""))
        if "-" in raw:
            parts = raw.split("-")
            try:
                made += float(parts[0])
                att += float(parts[1])
            except Exception:
                pass
    return (made / att * 100.0) if att > 0 else 0.0, (att / max(1, len(logs)))


def parse_team_injury_context(intel_text, team_name, roster_names=None):
    out_players = set()
    q_players = set()
    player_status = {}
    out_guards = 0
    out_bigs = 0
    team_tok = team_name.split()[-1].lower()
    roster_names = roster_names or []

    for line in intel_text.splitlines():
        low = line.lower()
        match = re.search(r"\]\s*([^(]+)\(([^)]+)\)\s*[—-]\s*([^:]+):", line)
        player_name = None
        position = ""
        status_text = ""
        source = "reported"
        if match and team_tok in low:
            player_name = _norm_player(match.group(1))
            position = match.group(2).strip().upper()
            status_text = match.group(3).strip()
            source = "ESPN injury report"
        elif line.startswith("[X @") and roster_names:
            post = line.split("]", 1)[-1]
            for sentence in re.split(r"(?<=[.!?;])\s+", post):
                normalized_sentence = _norm_player(sentence)
                for name in roster_names:
                    normalized_name = _norm_player(name)
                    if normalized_name and re.search(
                        rf"(?<![a-z0-9]){re.escape(normalized_name)}(?![a-z0-9])",
                        normalized_sentence,
                    ):
                        player_name = normalized_name
                        status_text = sentence
                        source = "X report (unconfirmed)"
                        break
                if player_name:
                    break
        if not player_name:
            continue

        status, probability = _availability_from_status(status_text)
        if status is None:
            continue
        previous = player_status.get(player_name)
        if previous and previous["source"] == "ESPN injury report" and source.startswith("X"):
            continue
        if source.startswith("X") and status == "out":
            status, probability = "reported out", 0.15
        elif source.startswith("X") and status == "probable":
            probability = 0.80
        player_status[player_name] = {
            "status": status,
            "availability_probability": probability,
            "minutes_factor": _availability_minutes_factor(status),
            "source": source,
        }
        if status == "out" and source == "ESPN injury report":
            out_players.add(player_name)
            if position in {"G", "PG", "SG", "WR", "QB", "LW", "RW"}:
                out_guards += 1
            elif position in {"C", "PF", "F", "RB", "TE", "D"}:
                out_bigs += 1
        elif status in {"questionable", "doubtful", "reported out"}:
            q_players.add(player_name)

    total_out = len(out_players)
    team_drag_pts = min(9.0, total_out * 2.5)
    return {
        "out_players": out_players,
        "q_players": q_players,
        "out_guards": out_guards,
        "out_bigs": out_bigs,
        "total_out": total_out,
        "team_drag_pts": team_drag_pts,
        "player_status": player_status,
    }


def _estimate_effective_spread(game, home_prof, away_prof, home_inj, away_inj):
    if game.get("spread") is not None:
        base_spread = float(game["spread"])
    else:
        ml_h = game.get("home_ml_dec") or (_am_to_dec(game["home_ml"]) if game.get("home_ml") is not None else None)
        ml_a = game.get("away_ml_dec") or (_am_to_dec(game["away_ml"]) if game.get("away_ml") is not None else None)
        if ml_h and ml_a:
            p_h = (1.0 / ml_h) / ((1.0 / ml_h) + (1.0 / ml_a))
            base_spread = round(-(p_h - 0.5) * 32.0, 1)
        else:
            h_net = home_prof.get("avgPointsFor", 112.0) - home_prof.get("avgPointsAgainst", 112.0)
            a_net = away_prof.get("avgPointsFor", 112.0) - away_prof.get("avgPointsAgainst", 112.0)
            base_spread = round(-((h_net - a_net) + 3.0), 1)

    net_inj_shift = (home_inj["team_drag_pts"] - away_inj["team_drag_pts"]) * 0.65
    return round(base_spread + net_inj_shift, 1)


def _simulate_bimodal_distribution(rng, proj, true_std, sims, is_discrete, blowout_prob, bench_factor=0.74):
    if blowout_prob <= 0.05:
        if is_discrete:
            return rng.poisson(max(0.2, proj), sims)
        return rng.normal(proj, true_std, sims)

    n_bench = int(sims * blowout_prob)
    n_normal = sims - n_bench
    if is_discrete:
        s_norm = rng.poisson(max(0.2, proj), n_normal)
        s_bench = rng.poisson(max(0.15, proj * bench_factor), n_bench)
    else:
        s_norm = rng.normal(proj, true_std, n_normal)
        s_bench = rng.normal(proj * bench_factor, true_std * 0.85, n_bench)
    return np.concatenate([s_norm, s_bench])


def _has_two_sided_market_prices(entry):
    return bool(
        entry
        and entry.get("over_odds") is not None
        and entry.get("under_odds") is not None
        and entry.get("_has_over_odds", True)
        and entry.get("_has_under_odds", True)
    )


def _evaluate_against_market(sim_dist, live_entry, fallback_line, blend_market=True):
    def conditional_probabilities(line):
        over_prob = float(np.mean(sim_dist > line))
        under_prob = float(np.mean(sim_dist < line))
        non_push_prob = over_prob + under_prob
        if non_push_prob <= 0:
            raise ValueError("Simulation has no non-push outcomes at the selected line")
        return over_prob / non_push_prob, under_prob / non_push_prob

    if live_entry:
        line = live_entry["line"]
        model_over, model_under = normalize_two_way_probabilities(
            float(np.mean(sim_dist > line)),
            float(np.mean(sim_dist < line)),
        )
        if blend_market and _has_two_sided_market_prices(live_entry):
            over_probability, under_probability = blend_two_way_probabilities(
                model_over,
                model_under,
                live_entry["over_odds"],
                live_entry["under_odds"],
            )
            over_prob = over_probability * 100.0
            under_prob = under_probability * 100.0
        else:
            over_prob = model_over * 100.0
            under_prob = model_under * 100.0
        over_ev = over_prob - _american_to_implied(live_entry["over_odds"])
        under_ev = under_prob - _american_to_implied(live_entry["under_odds"])

        if under_prob >= 58.0 and under_ev > over_ev:
            return "Under", line, round(under_prob, 1), live_entry["under_odds"], round(under_ev, 1), live_entry["book"]
        return "Over", line, round(over_prob, 1), live_entry["over_odds"], round(over_ev, 1), live_entry["book"]

    over_prob, _ = conditional_probabilities(fallback_line)
    over_prob *= 100.0
    return "Over", fallback_line, round(over_prob, 1), -115, round(over_prob - 53.5, 1), "Model Est."


def _blend_prop_probability_with_market(model_probability_pct, live_entry):
    market_over, _ = devig_two_way_probabilities(
        live_entry["over_odds"], live_entry["under_odds"]
    )
    return blend_with_market(float(model_probability_pct) / 100.0, market_over) * 100.0


def _build_snapshot_synthetic_models(
    sport, game, live_books, fd_alt_ladders, roster_lookup, abs_spread, script_badge, sims,
    availability_by_player=None, intel_sources=None, intel_fetched_at=None,
):
    models = []
    availability_by_player = availability_by_player or {}
    all_pairs = set(live_books.keys()) | set(fd_alt_ladders.keys())

    for p_norm, stat_label in sorted(all_pairs):
        le = live_books.get((p_norm, stat_label))
        rungs = fd_alt_ladders.get((p_norm, stat_label), [])

        if le:
            base_proj = float(le["line"])
        elif rungs:
            # Find the rung closest to -120 or scale from the median rung
            mid_rung = sorted(rungs, key=lambda r: abs(int(r["am_odds"]) + 120))[0]
            imp = _american_to_implied(mid_rung["am_odds"]) / 100.0
            scale = 1.45 if imp >= 0.85 else (1.25 if imp >= 0.70 else 1.05)
            base_proj = round(float(mid_rung["line"]) * scale, 1)
        else:
            continue

        info = roster_lookup.get(p_norm, {})
        disp_name = info.get("name") or p_norm.title()
        team_abbr = info.get("team", f"{game['away_abbr']}/{game['home_abbr']}")
        opp_abbr = info.get("opp", "")
        pos = info.get("pos", "UTIL")
        availability = availability_by_player.get(p_norm, {
            "status": "No injury flag found (not confirmed active)",
            "availability_probability": 1.0,
            "minutes_factor": 1.0,
            "source": "No player status matched",
        })
        if availability["availability_probability"] <= 0:
            continue
        base_proj *= availability.get("minutes_factor", 1.0)

        is_disc = stat_label in ["3-Pointers Made", "Assists", "Shots on Goal", "Goals", "Receptions"]
        true_std = max(1.5 if is_disc else 4.5, round(base_proj * 0.28, 2))
        rng = np.random.default_rng(stable_seed(sport, game.get("home_id"), game.get("away_id"), disp_name, stat_label))

        if is_disc:
            sim_dist = rng.poisson(max(0.3, base_proj), sims)
        elif sport == "NFL" and "Yards" in stat_label:
            sim_dist = _simulate_positive_yards(rng, base_proj, true_std, sims)
        else:
            sim_dist = rng.normal(base_proj, true_std, sims)
        if availability["availability_probability"] < 1.0:
            active = rng.random(sims) < availability["availability_probability"]
            sim_dist = np.where(active, sim_dist, 0.0)

        synth_s10 = list(np.linspace(base_proj * 0.65, base_proj * 1.35, 10))

        models.append(
            {
                "player": disp_name,
                "p_norm": p_norm,
                "team": team_abbr,
                "pos": pos,
                "opp": opp_abbr,
                "stat_type": stat_label,
                "is_questionable": availability["availability_probability"] < 1.0,
                "is_star_anchor": True,
                "abs_spread": abs_spread,
                "script_badge": script_badge,
                "proj": round(float(np.mean(sim_dist)), 1),
                "proj_if_active": round(base_proj, 1),
                "true_std": true_std,
                "minutes_projected": None,
                "minutes_l10_average": None,
                "minutes_recent_low": None,
                "minutes_recent_high": None,
                "minutes_sample_count": 0,
                "availability_status": availability["status"],
                "availability_probability": availability["availability_probability"],
                "availability_source": availability["source"],
                "intel_sources": intel_sources or {},
                "intel_fetched_at": intel_fetched_at,
                "l10": round(base_proj, 1),
                "l5": round(base_proj, 1),
                "s15": synth_s10,
                "s10": synth_s10,
                "venue_avg": f"Market Implied: {base_proj:.1f}",
                "style": "FanDuel Market-Only Fallback",
                "splits": f"FD Line: {base_proj:.1f}",
                "h2h": "FanDuel Snapshot Anchor",
                "usage_boost": "FanDuel Snapshot Line",
                "sim_dist": sim_dist,
                "live_entry": le,
                "fd_alt_rungs": rungs if rungs else None,
            }
        )
    return models


def _prepare_game_player_models(sport, game, intel_text=None, sims=25000, preferred_books="FanDuel", intel_report=None):
    if sport not in ["NBA", "NFL", "NHL", "CBB"]:
        return [], 0.0
    if intel_report is None:
        if intel_text is None:
            from x_scraper import get_trusted_intel_report
            intel_report = get_trusted_intel_report(sport, [game["home_name"], game["away_name"]])
            intel_text = intel_report["text"]
        else:
            intel_report = {"text": intel_text or "", "sources": {}, "fetched_at": ""}
    else:
        intel_text = intel_report.get("text", "")
    intel_sources = intel_report.get("sources", {})
    intel_fetched_at = intel_report.get("fetched_at")

    raw_live_books = fetch_live_book_props(sport, game["home_name"], game["away_name"], preferred_books=preferred_books)
    raw_fd_alts = fetch_fanduel_alt_props(sport, game["home_name"], game["away_name"], preferred_books=preferred_books)
    snapshot_info = get_fanduel_snapshot_info(sport, game["home_name"], game["away_name"])

    live_books = {(_norm_player(k[0]), k[1]): v for k, v in raw_live_books.items()}
    fd_alt_ladders = {(_norm_player(k[0]), k[1]): v for k, v in raw_fd_alts.items()}
    snapshot_players = {pk[0] for pk in live_books.keys()} | {pk[0] for pk in fd_alt_ladders.keys()}

    with ThreadPoolExecutor(max_workers=4) as meta_pool:
        h_prof_fut = meta_pool.submit(get_deep_team_profile, sport, game["home_id"], game["home_name"])
        a_prof_fut = meta_pool.submit(get_deep_team_profile, sport, game["away_id"], game["away_name"])
        h_ros_fut = meta_pool.submit(get_team_roster, sport, game["home_id"])
        a_ros_fut = meta_pool.submit(get_team_roster, sport, game["away_id"])
        home_prof = h_prof_fut.result()
        away_prof = a_prof_fut.result()
        rosters = {
            game["home_abbr"]: h_ros_fut.result(),
            game["away_abbr"]: a_ros_fut.result(),
        }

    base_half = SPORT_ENDPOINTS[sport]["base_total"] / 2.0
    home_def_mult = (home_prof.get("avgPointsAgainst", base_half) / base_half) if base_half else 1.0
    away_def_mult = (away_prof.get("avgPointsAgainst", base_half) / base_half) if base_half else 1.0

    sides = [
        (game["home_id"], game["home_name"], game["home_abbr"], game["away_abbr"], True, away_def_mult, away_prof),
        (game["away_id"], game["away_name"], game["away_abbr"], game["home_abbr"], False, home_def_mult, home_prof),
    ]
    home_inj = parse_team_injury_context(
        intel_text, game["home_name"], [p["name"] for p in rosters[game["home_abbr"]]]
    )
    away_inj = parse_team_injury_context(
        intel_text, game["away_name"], [p["name"] for p in rosters[game["away_abbr"]]]
    )
    injuries_by_team = {game["home_abbr"]: home_inj, game["away_abbr"]: away_inj}
    availability_by_player = {
        player_name: status
        for context in injuries_by_team.values()
        for player_name, status in context["player_status"].items()
    }

    coupled_sim = context_brain.simulate_coupled_game(
        sport, game, home_prof, away_prof, home_inj=home_inj, away_inj=away_inj, sims=sims
    )
    eff_spread = _estimate_effective_spread(game, home_prof, away_prof, home_inj, away_inj)
    abs_spread = abs(eff_spread)
    blowout_mask = coupled_sim["blowout_mask"]
    ot_mask = coupled_sim["ot_mask"]
    blowout_bench_prob = coupled_sim["blowout_prob"]

    if blowout_bench_prob >= 0.35 or abs_spread >= 14.5:
        blowout_tag = f"⚠️ High Blowout Risk ({blowout_bench_prob*100:.0f}% sim / {abs_spread:.1f} spr)"
        script_badge = f"⚠️ Blowout ({abs_spread:.1f})"
    elif blowout_bench_prob >= 0.22 or abs_spread >= 10.5:
        blowout_tag = f"⚠️ Moderate Blowout ({blowout_bench_prob*100:.0f}% sim / {abs_spread:.1f} spr)"
        script_badge = f"⚠️ Mid-Spread ({abs_spread:.1f})"
    else:
        blowout_tag = f"Competitive Script ({blowout_bench_prob*100:.0f}% blowout risk)"
        script_badge = f"🟢 Competitive ({abs_spread:.1f})"

    tasks = []
    roster_lookup = {}
    max_roster_scan = 45 if sport == "NFL" else 20

    for team_id, team_name, team_abbr, opp_abbr, is_home, opp_def_mult, opp_prof in sides:
        roster = rosters[team_abbr]
        team_inj = injuries_by_team[team_abbr]
        for p in roster:
            roster_lookup[_norm_player(p["name"])] = {
                "name": p["name"],
                "team": team_abbr,
                "opp": opp_abbr,
                "pos": p["pos"],
                "status": p["status"],
            }
        roster.sort(key=lambda p: 0 if _norm_player(p["name"]) in snapshot_players else 1)
        out_added = 0
        for player in roster[:max_roster_scan]:
            p_norm = _norm_player(player["name"])
            is_out = p_norm in team_inj["out_players"]
            if is_out:
                if out_added >= 3:
                    continue
                out_added += 1
            if sport == "NFL" and snapshot_players and p_norm not in snapshot_players and player["pos"] not in ["QB", "RB", "WR", "TE"]:
                continue
            tasks.append((player, team_abbr, opp_abbr, is_home, opp_def_mult, opp_prof, team_inj, is_out))

    def fetch_task(t):
        player, team_abbr, opp_abbr, is_home, opp_def_mult, opp_prof, team_inj, is_out = t
        return (
            player,
            team_abbr,
            opp_abbr,
            is_home,
            opp_def_mult,
            opp_prof,
            team_inj,
            is_out,
            get_player_gamelog_analysis(sport, player["id"], opp_abbr, is_home),
        )

    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(fetch_task, tasks))

    # Build team-wide event-ID gamelog maps for WITH vs WITHOUT teammate synergy
    team_gamelogs_by_player: dict[str, dict[str, dict]] = {}
    for player, team_abbr, _, _, _, _, _, _, log_data in results:
        if not log_data:
            continue
        pn = _norm_player(player["name"])
        team_gamelogs_by_player.setdefault(team_abbr, {})[pn] = {
            "name": player["name"],
            "pos": player["pos"],
            "by_event": log_data.get("by_event", {}),
        }

    bball_markets = [
        ("PTS", "Points"),
        ("PR", "PR"),
        ("PRA", "PRA"),
        ("PA", "PA"),
        ("RA", "RA"),
        ("REB", "Rebounds"),
        ("AST", "Assists"),
        ("3PT", "3-Pointers Made"),
    ]

    nfl_markets = [
        ("PASS_YDS", "Passing Yards", 110.0, 215.0),
        ("RUSH_YDS", "Rushing Yards", 12.0, 65.0),
        ("REC_YDS", "Receiving Yards", 12.0, 65.0),
        ("REC", "Receptions", 1.5, 5.5),
    ]

    models = []
    modeled_pairs = set()

    for player, team_abbr, opp_abbr, is_home, opp_def_mult, opp_prof, team_inj, is_out, log_data in results:
        p_norm = _norm_player(player["name"])
        in_snapshot = p_norm in snapshot_players
        if is_out or not log_data:
            continue

        schedule_ctx = coupled_sim["home_schedule"] if is_home else coupled_sim["away_schedule"]
        nhl_goalie_ctx = coupled_sim["nhl_home_goalie"] if is_home else coupled_sim["nhl_away_goalie"]
        nfl_weather_ctx = coupled_sim["nfl_weather"]
        trailing_mask = coupled_sim["home_trailing_mask"] if is_home else coupled_sim["away_trailing_mask"]
        leading_mask = coupled_sim["away_trailing_mask"] if is_home else coupled_sim["home_trailing_mask"]
        team_mates_logs = team_gamelogs_by_player.get(team_abbr, {})
        player_by_event = log_data.get("by_event", {})

        l15 = log_data["last15"]
        l10 = log_data["last10"]
        l5 = log_data["last5"]
        v_logs = log_data["venue_logs"]
        h2h = log_data["h2h"]
        venue_label = "Home" if is_home else "Away"
        availability = team_inj["player_status"].get(p_norm, {
            "status": "No injury flag found (not confirmed active)",
            "availability_probability": 1.0,
            "minutes_factor": 1.0,
            "source": "No player status matched",
        })
        availability_probability = float(availability["availability_probability"])
        availability_minutes_factor = float(availability.get("minutes_factor", 1.0))
        is_self_questionable = availability_probability < 0.99

        if sport in ["NBA", "CBB"]:
            minute_projection = _minutes_projection(l15)
            mins = [value for value in (_parse_minutes(row.get("MIN")) for row in l10) if value is not None and value > 0]
            avg_min = float(np.mean(mins)) if mins else 0.0
            if avg_min < 22.0 and not in_snapshot:
                continue

            fg_pct, fga_pg = parse_pct_series(l10, "FG")
            tp_pct, tpa_pg = parse_pct_series(l10, "3PT")
            ft_pct, fta_pg = parse_pct_series(l10, "FT")

            opp_3p = opp_prof.get("threePointFieldGoalPct", 35.8)
            opp_blk = opp_prof.get("avgBlocks", 4.8)
            opp_reb = opp_prof.get("avgRebounds", 43.0)

            if tpa_pg >= 6.0:
                archetype = f"3PT Sniper ({tpa_pg:.1f} 3PA/G @ {tp_pct:.1f}%)"
                style_mult = 1.04 if opp_3p >= 36.5 else (0.97 if opp_3p <= 33.8 else 1.0)
                matchup_note = f"vs {opp_abbr} 3P Def ({opp_3p:.1f}%)"
            elif fta_pg >= 4.8 or fg_pct >= 54.0:
                archetype = f"Paint/Rim Finisher ({fta_pg:.1f} FTA/G @ {fg_pct:.1f}% FG)"
                style_mult = 1.04 if (opp_blk <= 4.4 or opp_reb <= 41.8) else (0.97 if opp_blk >= 5.6 else 1.0)
                matchup_note = f"vs {opp_abbr} Paint Def ({opp_blk:.1f} BLK)"
            else:
                archetype = f"Balanced Creator ({fga_pg:.1f} FGA/G @ {fg_pct:.1f}% FG)"
                style_mult = 1.0
                matchup_note = f"vs {opp_abbr} Overall Def"

            player_blowout_prob = blowout_bench_prob if avg_min >= 27.5 else 0.0
            min_risk = context_brain.detect_minutes_restriction_and_foul_risk(
                l15, availability["status"], availability_probability
            )

            for stat_key, stat_label in bball_markets:
                s15 = parse_stat_series(l15, stat_key)
                s10 = parse_stat_series(l10, stat_key)
                s5 = parse_stat_series(l5, stat_key)
                sv = parse_stat_series(v_logs, stat_key)
                if len(s10) < 4:
                    continue

                mean_10 = float(np.mean(s10))
                mean_5 = float(np.mean(s5)) if s5 else mean_10
                mean_venue = float(np.mean(sv)) if sv else mean_10
                min_avg_req = 1.2 if stat_key == "3PT" else (7.0 if stat_key in ["PR", "PRA", "PA", "RA"] else 3.5)
                if mean_10 < min_avg_req and (p_norm, stat_label) not in fd_alt_ladders:
                    continue

                dvp = context_brain.compute_dvp_multiplier(
                    sport, opp_abbr, player["pos"], stat_key, opp_prof=opp_prof
                )
                synergy = context_brain.compute_teammate_synergy(
                    sport,
                    player["name"],
                    player["pos"],
                    stat_key,
                    player_by_event,
                    team_mates_logs,
                    roster_lookup,
                    team_inj["out_players"],
                )
                h2h_vals = parse_stat_series(h2h, stat_key)
                h2h_adj = context_brain.compute_h2h_adjustment(h2h_vals, mean_10)

                role_reason = (
                    f"Availability scenario: {availability['status']} ({availability_probability:.0%} estimated to play; {availability['source']})"
                    if is_self_questionable
                    else synergy["label"]
                )
                if min_risk["ramp_up_detected"] or min_risk["high_foul_risk"]:
                    role_reason = f"{role_reason} | {min_risk['label']}"
                if player_blowout_prob > 0:
                    role_reason = f"{role_reason} | {blowout_tag}"

                rate_10 = _per_minute_values(l10, stat_key)
                rate_5 = _per_minute_values(l5, stat_key)
                rate_venue = _per_minute_values(v_logs, stat_key)
                use_minutes_model = bool(minute_projection and rate_10 and rate_5)
                blended_def_mult = (0.35 * (0.55 + 0.45 * opp_def_mult)) + (0.65 * dvp["multiplier"])
                raw_context_mult = (
                    blended_def_mult
                    * style_mult
                    * synergy["multiplier"]
                    * h2h_adj["multiplier"]
                    * schedule_ctx["pace_mult"]
                    * schedule_ctx["efficiency_mult"]
                )
                context_mult = float(np.clip(raw_context_mult, 0.78, 1.28))

                ml_mins = None
                effective_minutes = None
                if minute_projection:
                    min_hist_vals = [
                        value for value in (_parse_minutes(row.get("MIN")) for row in l15)
                        if value is not None and value > 0
                    ]
                    venue_min_vals = [
                        value for value in (_parse_minutes(row.get("MIN")) for row in v_logs)
                        if value is not None and value > 0
                    ]
                    ml_mins = prop_ml_engine.predict_minutes_ml(
                        sport,
                        min_hist_vals,
                        venue_min_vals,
                        is_home,
                        rest_days=float(schedule_ctx.get("rest_days", 2.0) or 2.0),
                        opp_dvp_mult=float(dvp.get("multiplier", 1.0)),
                    )
                    base_min = (
                        0.72 * minute_projection["projected"] + 0.28 * ml_mins
                        if ml_mins is not None
                        else minute_projection["projected"]
                    )
                    effective_minutes = (
                        base_min
                        * availability_minutes_factor
                        * schedule_ctx["minutes_mult"]
                        * min_risk["foul_minutes_drag"]
                    )
                    if min_risk["ramp_up_detected"] and min_risk["capped_minutes"] is not None:
                        effective_minutes = min(
                            effective_minutes,
                            min_risk["capped_minutes"] * availability_minutes_factor,
                        )

                if use_minutes_model:
                    blended_rate = (
                        0.40 * float(np.mean(rate_10))
                        + 0.35 * float(np.mean(rate_5))
                        + 0.25 * float(np.mean(rate_venue or rate_10))
                    )
                    conditional_proj = blended_rate * effective_minutes * context_mult
                else:
                    conditional_proj = (
                        (0.40 * mean_10) + (0.35 * mean_5) + (0.25 * mean_venue)
                    ) * context_mult * availability_minutes_factor * schedule_ctx["minutes_mult"]

                true_std = max(1.4, float(np.std(s15 if len(s15) >= 8 else s10, ddof=1)))
                rng = np.random.default_rng(stable_seed(sport, game.get("home_id"), game.get("away_id"), player["name"], stat_label))
                is_disc = stat_key in ["3PT", "AST"]

                if use_minutes_model:
                    rate_values = _per_minute_values(l15, stat_key) or rate_10
                    minute_values = [value for value in (_parse_minutes(row.get("MIN")) for row in l15) if value is not None and value > 0]
                    sampled_rates = rng.choice(rate_values, size=sims)
                    sampled_minutes = rng.choice(minute_values, size=sims)
                    mean_m_hist = float(np.mean(minute_values))
                    sampled_minutes = np.maximum(
                        0.0,
                        effective_minutes + (sampled_minutes - mean_m_hist) * min_risk["minutes_std_mult"],
                    )
                    sim_dist = sampled_rates * sampled_minutes * context_mult
                else:
                    sim_dist = _simulate_bimodal_distribution(
                        rng, conditional_proj, true_std, sims, is_discrete=is_disc,
                        blowout_prob=0.0, bench_factor=0.74
                    )

                if avg_min >= 27.5:
                    sim_dist = np.where(blowout_mask, sim_dist * 0.74, sim_dist)
                sim_dist = np.where(ot_mask & (~blowout_mask), sim_dist * 1.10, sim_dist)

                if availability_probability < 1.0:
                    active = rng.random(sims) < availability_probability
                    sim_dist = np.where(active, sim_dist, 0.0)

                # Blend with trained XGBoost prop model (v3.0 Hybrid) when available
                ml_info = None
                if sport == "NBA" and stat_key in ("PTS", "REB", "AST", "3PT") and availability_probability >= 0.99:
                    min_hist_for_ml = [
                        value for value in (_parse_minutes(row.get("MIN")) for row in l15)
                        if value is not None and value > 0
                    ]
                    ml_info = prop_ml_engine.predict_stat_ml(
                        sport,
                        stat_key,
                        s15,
                        min_hist_for_ml,
                        sv,
                        is_home,
                        rest_days=float(schedule_ctx.get("rest_days", 2.0) or 2.0),
                        opp_dvp_mult=float(dvp.get("multiplier", 1.0)),
                    )
                    if ml_info and ml_info.get("ml_proj") is not None:
                        sim_mean_raw = float(np.mean(sim_dist))
                        if sim_mean_raw > 0.25:
                            blended_target = 0.72 * sim_mean_raw + 0.28 * float(ml_info["ml_proj"])
                            scale = float(np.clip(blended_target / sim_mean_raw, 0.85, 1.15))
                            sim_dist = np.maximum(0.0, sim_dist * scale)

                proj = float(np.mean(sim_dist))
                true_std = float(np.std(sim_dist))

                h2h_note = h2h_adj["label"] if h2h_adj["games"] > 0 else f"1st vs {opp_abbr}"
                context_breakdown = {
                    "synergy": synergy,
                    "dvp": dvp,
                    "h2h": h2h_adj,
                    "schedule_pace": schedule_ctx,
                    "minutes_risk": min_risk,
                    "weather": None,
                    "goalie": None,
                    "ml_hybrid": {
                        "ml_proj": ml_info.get("ml_proj") if ml_info else None,
                        "ml_mae": ml_info.get("ml_mae") if ml_info else None,
                        "ml_minutes": ml_mins,
                    },
                    "blowout_prob": round(blowout_bench_prob, 4),
                    "net_context_mult": round(context_mult, 4),
                    "p10": round(float(np.percentile(sim_dist, 10)), 1),
                    "p20": round(float(np.percentile(sim_dist, 20)), 1),
                    "median": round(float(np.median(sim_dist)), 1),
                    "p90": round(float(np.percentile(sim_dist, 90)), 1),
                }

                modeled_pairs.add((p_norm, stat_label))
                models.append(
                    {
                        "player": player["name"],
                        "p_norm": p_norm,
                        "team": team_abbr,
                        "pos": player["pos"],
                        "opp": opp_abbr,
                        "stat_type": stat_label,
                        "is_questionable": is_self_questionable,
                        "is_star_anchor": mean_10 >= (18.0 if stat_key == "PTS" else 24.0),
                        "abs_spread": abs_spread,
                        "script_badge": script_badge,
                        "proj": round(proj, 1),
                        "proj_if_active": round(conditional_proj, 1),
                        "true_std": round(true_std, 2),
                        "minutes_projected": round(effective_minutes, 1) if effective_minutes is not None else None,
                        "minutes_l10_average": minute_projection["l10_average"] if minute_projection else None,
                        "minutes_recent_low": minute_projection["recent_low"] if minute_projection else None,
                        "minutes_recent_high": minute_projection["recent_high"] if minute_projection else None,
                        "minutes_sample_count": minute_projection["sample_count"] if minute_projection else 0,
                        "availability_status": availability["status"],
                        "availability_probability": availability_probability,
                        "availability_source": availability["source"],
                        "intel_sources": intel_sources,
                        "intel_fetched_at": intel_fetched_at,
                        "l10": round(mean_10, 1),
                        "l5": round(mean_5, 1),
                        "s15": s15,
                        "s10": s10,
                        "venue_avg": f"{venue_label}: {mean_venue:.1f}",
                        "style": f"{archetype} | {matchup_note} | {dvp['label']}",
                        "splits": f"FG {fg_pct:.1f}% | 3P {tp_pct:.1f}% | FT {ft_pct:.1f}% | {avg_min:.1f} L10 MIN | projection {effective_minutes:.1f} MIN | {schedule_ctx['label']}" if effective_minutes is not None else f"FG {fg_pct:.1f}% | 3P {tp_pct:.1f}% | FT {ft_pct:.1f}% | {avg_min:.1f} L10 MIN | {schedule_ctx['label']}",
                        "h2h": f"{h2h_note} | {blowout_tag}",
                        "usage_boost": role_reason,
                        "context_breakdown": context_breakdown,
                        "sim_dist": sim_dist,
                        "live_entry": live_books.get((p_norm, stat_label)),
                        "fd_alt_rungs": fd_alt_ladders.get((p_norm, stat_label)),
                    }
                )

        elif sport == "NHL":
            for stat_key, stat_label in [("SOG", "Shots on Goal"), ("PTS", "Points"), ("G", "Goals")]:
                s15 = parse_stat_series(l15, stat_key)
                s10 = parse_stat_series(l10, stat_key)
                s5 = parse_stat_series(l5, stat_key)
                sv = parse_stat_series(v_logs, stat_key)
                if len(s10) < 5:
                    continue
                mean_10 = float(np.mean(s10))
                mean_5 = float(np.mean(s5)) if s5 else mean_10
                mean_venue = float(np.mean(sv)) if sv else mean_10
                if mean_10 < 0.45:
                    continue

                dvp = context_brain.compute_dvp_multiplier(
                    sport, opp_abbr, player["pos"], stat_label, opp_prof=opp_prof
                )
                synergy = context_brain.compute_teammate_synergy(
                    sport,
                    player["name"],
                    player["pos"],
                    stat_key,
                    player_by_event,
                    team_mates_logs,
                    roster_lookup,
                    team_inj["out_players"],
                )
                h2h_adj = context_brain.compute_h2h_adjustment(parse_stat_series(h2h, stat_key), mean_10)
                goalie_mult = nhl_goalie_ctx["skater_scoring_mult"] if stat_key in ("G", "PTS") else 1.0
                net_mult = float(np.clip(
                    ((0.35 * (0.55 + 0.45 * opp_def_mult)) + (0.65 * dvp["multiplier"]))
                    * synergy["multiplier"]
                    * h2h_adj["multiplier"]
                    * goalie_mult
                    * schedule_ctx["efficiency_mult"],
                    0.80,
                    1.25,
                ))
                role_reason = (
                    f"Availability scenario: {availability['status']} ({availability_probability:.0%} estimated to play; {availability['source']})"
                    if is_self_questionable
                    else f"{synergy['label']} | {nhl_goalie_ctx['label']}"
                )

                conditional_proj = ((0.40 * mean_10) + (0.35 * mean_5) + (0.25 * mean_venue)) * net_mult * availability_minutes_factor
                rng = np.random.default_rng(stable_seed(sport, game.get("home_id"), game.get("away_id"), player["name"], stat_label))
                sim_dist = rng.poisson(max(0.2, conditional_proj), sims).astype(float)
                sim_dist = np.where(ot_mask, sim_dist * 1.06, sim_dist)
                if availability_probability < 1.0:
                    sim_dist = np.where(rng.random(sims) < availability_probability, sim_dist, 0.0)
                proj = float(np.mean(sim_dist))
                modeled_pairs.add((p_norm, stat_label))
                models.append(
                    {
                        "player": player["name"],
                        "p_norm": p_norm,
                        "team": team_abbr,
                        "pos": player["pos"],
                        "opp": opp_abbr,
                        "stat_type": stat_label,
                        "is_questionable": is_self_questionable,
                        "is_star_anchor": mean_10 >= 2.8,
                        "abs_spread": abs_spread,
                        "script_badge": "🟢 NHL Script",
                        "proj": round(proj, 2),
                        "proj_if_active": round(conditional_proj, 2),
                        "true_std": round(float(np.std(s10)), 2),
                        "minutes_projected": None,
                        "minutes_l10_average": None,
                        "minutes_recent_low": None,
                        "minutes_recent_high": None,
                        "minutes_sample_count": 0,
                        "availability_status": availability["status"],
                        "availability_probability": availability_probability,
                        "availability_source": availability["source"],
                        "intel_sources": intel_sources,
                        "intel_fetched_at": intel_fetched_at,
                        "l10": round(mean_10, 2),
                        "l5": round(mean_5, 2),
                        "s15": s15,
                        "s10": s10,
                        "venue_avg": f"{venue_label}: {mean_venue:.2f}",
                        "style": f"Top-6 / PP Skater ({player['pos']}) | {dvp['label']}",
                        "splits": f"L10: {mean_10:.2f} | L5: {mean_5:.2f} | {venue_label}: {mean_venue:.2f} | {schedule_ctx['label']}",
                        "h2h": f"{h2h_adj['label']} | {nhl_goalie_ctx['label']}",
                        "usage_boost": role_reason,
                        "context_breakdown": {
                            "synergy": synergy,
                            "dvp": dvp,
                            "h2h": h2h_adj,
                            "schedule_pace": schedule_ctx,
                            "minutes_risk": None,
                            "weather": None,
                            "goalie": nhl_goalie_ctx,
                            "blowout_prob": round(blowout_bench_prob, 4),
                            "net_context_mult": round(net_mult, 4),
                            "p10": round(float(np.percentile(sim_dist, 10)), 2),
                            "p20": round(float(np.percentile(sim_dist, 20)), 2),
                            "median": round(float(np.median(sim_dist)), 2),
                            "p90": round(float(np.percentile(sim_dist, 90)), 2),
                        },
                        "sim_dist": sim_dist,
                        "live_entry": live_books.get((p_norm, stat_label)),
                        "fd_alt_rungs": fd_alt_ladders.get((p_norm, stat_label)),
                    }
                )

        elif sport == "NFL":
            for stat_key, stat_label, min_req, star_thresh in nfl_markets:
                has_fd_market = ((p_norm, stat_label) in fd_alt_ladders) or ((p_norm, stat_label) in live_books)
                if not has_fd_market:
                    if stat_key == "PASS_YDS" and player["pos"] != "QB":
                        continue
                    if stat_key in ["RUSH_YDS", "REC_YDS", "REC"] and player["pos"] == "QB":
                        continue

                s15 = parse_stat_series(l15, stat_key)
                s10 = parse_stat_series(l10, stat_key)
                s5 = parse_stat_series(l5, stat_key)
                sv = parse_stat_series(v_logs, stat_key)
                if len(s10) < 3:
                    continue

                mean_10 = float(np.mean(s10))
                mean_5 = float(np.mean(s5)) if s5 else mean_10
                mean_venue = float(np.mean(sv)) if sv else mean_10
                if mean_10 < min_req and not has_fd_market:
                    continue

                dvp = context_brain.compute_dvp_multiplier(
                    sport, opp_abbr, player["pos"], stat_key, opp_prof=opp_prof
                )
                synergy = context_brain.compute_teammate_synergy(
                    sport,
                    player["name"],
                    player["pos"],
                    stat_key,
                    player_by_event,
                    team_mates_logs,
                    roster_lookup,
                    team_inj["out_players"],
                )
                h2h_adj = context_brain.compute_h2h_adjustment(parse_stat_series(h2h, stat_key), mean_10)
                wx_mult = (
                    nfl_weather_ctx["pass_mult"]
                    if stat_key in ("PASS_YDS", "REC_YDS", "REC")
                    else nfl_weather_ctx["rush_mult"]
                )
                net_mult = float(np.clip(
                    ((0.35 * (0.55 + 0.45 * opp_def_mult)) + (0.65 * dvp["multiplier"]))
                    * synergy["multiplier"]
                    * h2h_adj["multiplier"]
                    * wx_mult,
                    0.78,
                    1.26,
                ))
                role_reason = (
                    f"Availability scenario: {availability['status']} ({availability_probability:.0%} estimated to play; {availability['source']})"
                    if is_self_questionable
                    else f"{synergy['label']} | {nfl_weather_ctx['label']}"
                )

                conditional_proj = ((0.40 * mean_10) + (0.35 * mean_5) + (0.25 * mean_venue)) * net_mult * availability_minutes_factor
                true_std = max(1.8 if stat_key == "REC" else 7.5, float(np.std(s10, ddof=1)))
                rng = np.random.default_rng(stable_seed(sport, game.get("home_id"), game.get("away_id"), player["name"], stat_label))

                if stat_key == "REC":
                    sim_dist = rng.poisson(max(0.5, conditional_proj), sims).astype(float)
                else:
                    # Use right-skewed Gamma distribution so NFL yardage never dips below zero
                    sim_dist = _simulate_positive_yards(rng, conditional_proj, true_std, sims)

                # Couple NFL yardage/receptions to trailing/leading game scripts
                if stat_key in ("PASS_YDS", "REC_YDS", "REC"):
                    sim_dist = np.where(trailing_mask, sim_dist * 1.08, sim_dist)
                elif stat_key == "RUSH_YDS":
                    sim_dist = np.where(leading_mask, sim_dist * 1.08, np.where(trailing_mask, sim_dist * 0.91, sim_dist))

                if availability_probability < 1.0:
                    sim_dist = np.where(rng.random(sims) < availability_probability, sim_dist, 0.0)
                proj = float(np.mean(sim_dist))

                modeled_pairs.add((p_norm, stat_label))
                models.append(
                    {
                        "player": player["name"],
                        "p_norm": p_norm,
                        "team": team_abbr,
                        "pos": player["pos"],
                        "opp": opp_abbr,
                        "stat_type": stat_label,
                        "is_questionable": is_self_questionable,
                        "is_star_anchor": mean_10 >= star_thresh,
                        "abs_spread": abs_spread,
                        "script_badge": script_badge,
                        "proj": round(proj, 1),
                        "proj_if_active": round(conditional_proj, 1),
                        "true_std": round(true_std, 2),
                        "minutes_projected": None,
                        "minutes_l10_average": None,
                        "minutes_recent_low": None,
                        "minutes_recent_high": None,
                        "minutes_sample_count": 0,
                        "availability_status": availability["status"],
                        "availability_probability": availability_probability,
                        "availability_source": availability["source"],
                        "intel_sources": intel_sources,
                        "intel_fetched_at": intel_fetched_at,
                        "l10": round(mean_10, 1),
                        "l5": round(mean_5, 1),
                        "s15": s15,
                        "s10": s10,
                        "venue_avg": f"{venue_label}: {mean_venue:.1f}",
                        "style": f"Primary {player['pos']} Option | {dvp['label']}",
                        "splits": f"L10: {mean_10:.1f} | L5: {mean_5:.1f} | {venue_label}: {mean_venue:.1f} | {nfl_weather_ctx['label']}",
                        "h2h": f"{h2h_adj['label']} | {blowout_tag}",
                        "usage_boost": role_reason,
                        "context_breakdown": {
                            "synergy": synergy,
                            "dvp": dvp,
                            "h2h": h2h_adj,
                            "schedule_pace": schedule_ctx,
                            "minutes_risk": None,
                            "weather": nfl_weather_ctx,
                            "goalie": None,
                            "blowout_prob": round(blowout_bench_prob, 4),
                            "net_context_mult": round(net_mult, 4),
                            "p10": round(float(np.percentile(sim_dist, 10)), 1),
                            "p20": round(float(np.percentile(sim_dist, 20)), 1),
                            "median": round(float(np.median(sim_dist)), 1),
                            "p90": round(float(np.percentile(sim_dist, 90)), 1),
                        },
                        "sim_dist": sim_dist,
                        "live_entry": live_books.get((p_norm, stat_label)),
                        "fd_alt_rungs": fd_alt_ladders.get((p_norm, stat_label)),
                    }
                )

    missing_live = {k: v for k, v in live_books.items() if k not in modeled_pairs}
    missing_alts = {k: v for k, v in fd_alt_ladders.items() if k not in modeled_pairs}
    if missing_live or missing_alts:
        models.extend(
            _build_snapshot_synthetic_models(
                sport, game, missing_live, missing_alts, roster_lookup, abs_spread, script_badge, sims,
                availability_by_player=availability_by_player, intel_sources=intel_sources,
                intel_fetched_at=intel_fetched_at,
            )
        )

    for model in models:
        is_market_only = model.get("style") == "FanDuel Market-Only Fallback"
        if is_market_only:
            model["projection_source"] = "Market-only fallback; no matched player logs"
        elif sport in ["NBA", "CBB"] and model.get("minutes_projected") is not None:
            model["projection_source"] = "Player game logs + game-level minutes projection + matchup factors"
        else:
            model["projection_source"] = "Player game logs + matchup factors; minutes projection unavailable"
        model["snapshot_info"] = snapshot_info

    return models, abs_spread


def analyze_deep_player_props(
    sport, game, intel_text=None, sims=25000, preferred_books="FanDuel", intel_report=None,
):
    models, _ = _prepare_game_player_models(
        sport, game, intel_text=intel_text, sims=sims,
        preferred_books=preferred_books, intel_report=intel_report,
    )
    candidates = []
    for m in models:
        has_player_logs = m.get("projection_source") != "Market-only fallback; no matched player logs"
        fallback_line = round((m["proj"] - 0.35 * m["true_std"]) * 2) / 2.0
        side, line, hit_prob, book_odds, ev_pct, line_src = _evaluate_against_market(
            m["sim_dist"],
            m["live_entry"],
            fallback_line,
            blend_market=has_player_logs,
        )

        _, _, real_l10_rate = _historical_over_rate(m["s10"], line)
        has_market_line = bool(m.get("live_entry") or m.get("fd_alt_rungs"))
        if hit_prob >= 55.0 and ((has_player_logs and real_l10_rate >= 50.0) or has_market_line):
            candidates.append(
                {
                    "player": m["player"],
                    "team": m["team"],
                    "pos": m["pos"],
                    "opp": m["opp"],
                    "stat_type": m["stat_type"],
                    "is_questionable": m["is_questionable"],
                    "market": f"{side} {line:.1f} {m['stat_type']}",
                    "line": line,
                    "book_odds": book_odds,
                    "ev_pct": ev_pct,
                    "line_source": line_src,
                    "projection_source": m.get("projection_source", "Player game logs + matchup factors"),
                    "snapshot_info": m.get("snapshot_info", {}),
                    "proj": m["proj"],
                    "true_std": m["true_std"],
                    "l10": m["l10"] if has_player_logs else "N/A",
                    "l5": m["l5"] if has_player_logs else "N/A",
                    "form": recent_form(m.get("s10") or []) if has_player_logs else None,
                    "real_l10_hit": f"{int(round(real_l10_rate))}%" if has_player_logs else "Unavailable — market-only estimate",
                    "venue_avg": m["venue_avg"],
                    "hit_prob": hit_prob,
                    "style": m["style"],
                    "splits": m["splits"],
                    "h2h": m["h2h"],
                    "usage_boost": m["usage_boost"],
                    "context_breakdown": m.get("context_breakdown"),
                    "simulated_p20": (m.get("context_breakdown") or {}).get("p20"),
                    "minutes_projected": m.get("minutes_projected"),
                    "minutes_l10_average": m.get("minutes_l10_average"),
                    "minutes_recent_low": m.get("minutes_recent_low"),
                    "minutes_recent_high": m.get("minutes_recent_high"),
                    "minutes_sample_count": m.get("minutes_sample_count", 0),
                    "availability_status": m.get("availability_status", "No injury flag found (not confirmed active)"),
                    "availability_probability": m.get("availability_probability", 1.0),
                    "availability_source": m.get("availability_source", "No player status matched"),
                    "intel_sources": m.get("intel_sources", {}),
                    "intel_fetched_at": m.get("intel_fetched_at"),
                }
            )

    candidates.sort(key=lambda x: (x["ev_pct"], x["hit_prob"]), reverse=True)
    return candidates[:30]


def _generate_all_verified_alt_candidates(
    sport,
    games_list,
    min_am=-1650,
    max_am=-250,
    selected_markets=None,
    skip_questionable=False,
    skip_blowouts=False,
    max_spread=10.5,
    live_books_only=True,
    preferred_books="FanDuel",
    nfl_data=None,
    min_form_ratio=DEFAULT_MIN_RATIO,
    require_recent_clear=True,
    include_market_only=False,
):
    from x_scraper import get_trusted_intel_report

    low_am = min(min_am, max_am)
    high_am = max(min_am, max_am)

    # NFL uses nflverse player-game logs. Before a supported Ontario book feed
    # is configured, allow explicit model-only reference lines with no book quote.
    if sport == "NFL":
        import nfl_data_engine
        if nfl_data is None:
            nfl_data, _ = nfl_data_engine.load_nfl_data(nfl_data_engine.nfl_seasons(), props_only=True)
        nfl_candidates = []
        is_single_game = len(games_list) == 1
        for game in games_list[:12]:
            if not is_single_game and skip_blowouts and abs(float(game.get("spread") or 0.0)) >= max_spread:
                continue
            if not live_books_only:
                nfl_candidates.extend(nfl_data_engine.model_only_alt_candidates(
                    nfl_data, game, min_am=low_am, max_am=high_am,
                    selected_markets=selected_markets,
                    min_form_ratio=min_form_ratio,
                    require_recent_clear=require_recent_clear,
                ))
                continue
            main_lines = fetch_live_book_props("NFL", game["home_name"], game["away_name"])
            alt_lines = fetch_fanduel_alt_props("NFL", game["home_name"], game["away_name"])
            candidates_before = len(nfl_candidates)
            nfl_candidates.extend(nfl_data_engine.verified_alt_candidates(
                nfl_data, game, main_lines, alt_lines,
                min_am=low_am, max_am=high_am, selected_markets=selected_markets,
                skip_questionable=skip_questionable,
                min_form_ratio=min_form_ratio,
                require_recent_clear=require_recent_clear,
            ))
            # Fallback to model estimates if snapshot has no verified lines for this game
            if len(nfl_candidates) == candidates_before:
                nfl_candidates.extend(nfl_data_engine.model_only_alt_candidates(
                    nfl_data, game, min_am=low_am, max_am=high_am,
                    selected_markets=selected_markets,
                    min_form_ratio=min_form_ratio,
                    require_recent_clear=require_recent_clear,
                ))
        return nfl_candidates

    def scan_one_game(g):
        g_sport = g.get("sport", sport)
        intel = get_trusted_intel_report(g_sport, [g["home_name"], g["away_name"]])
        models, abs_spread = _prepare_game_player_models(
            g_sport, g, sims=25000, preferred_books=preferred_books, intel_report=intel
        )
        if skip_blowouts and abs_spread >= max_spread:
            return []

        game_rungs = []
        min_l10_gate = 50.0 if g_sport == "NFL" else 70.0
        min_s15_gate = 46.0 if g_sport == "NFL" else 66.7

        for m in models:
            if skip_questionable and m["is_questionable"]:
                continue
            if selected_markets and m["stat_type"] not in selected_markets:
                continue

            has_player_logs = m.get("projection_source") != "Market-only fallback; no matched player logs"
            if not has_player_logs and not include_market_only:
                # A market-only model has no player logs behind it: its "projection"
                # is the book's own line. Excluded from the board unless asked for.
                continue

            proj = m["proj"]
            displayed_l10 = m["l10"] if has_player_logs else "N/A"
            displayed_l5 = m["l5"] if has_player_logs else "N/A"
            sim_vals = m["sim_dist"]
            s10 = m["s10"]
            s15 = m["s15"]
            star_bonus = 4.0 if m.get("is_star_anchor") else 0.0
            # Recent-form check: newest-first per-stat series already on the model.
            # Market-only models carry a synthetic linspace in s10, so never judge form on it.
            form = recent_form(m.get("s10") or []) if has_player_logs else None

            # 1. Real FanDuel alternate ladders from snapshot
            real_fd_rungs = m.get("fd_alt_rungs")
            if real_fd_rungs:
                for rung in real_fd_rungs:
                    ln = rung["line"]
                    book_am = rung["am_odds"]
                    book_dec = rung["dec_odds"]
                    milestone = rung["milestone"]
                    book_src = rung["book"]

                    if not (low_am <= book_am <= high_am):
                        continue

                    rejection = form_rejection(
                        form,
                        ln,
                        min_ratio=min_form_ratio,
                        require_recent_clear=require_recent_clear,
                    )
                    if rejection:
                        continue

                    l10_hits, l10_decided, l10_pct = _historical_over_rate(s10, ln)
                    s15_hits, _, s15_pct = _historical_over_rate(s15, ln)

                    if has_player_logs and (l10_pct < min_l10_gate or s15_pct < min_s15_gate):
                        continue

                    sim_hit_pct = round(float(np.mean(sim_vals > ln)) * 100.0, 1)
                    availability_uncertain = m.get("availability_probability", 1.0) < 0.99
                    model_hit = (
                        sim_hit_pct if availability_uncertain or not has_player_logs
                        else round((0.55 * sim_hit_pct) + (0.45 * l10_pct), 1)
                    )
                    calibrated_hit = model_hit
                    if has_player_logs:
                        main_line = m.get("live_entry")
                        if (
                            _has_two_sided_market_prices(main_line)
                            and abs(float(main_line["line"]) - float(ln)) < 1e-9
                        ):
                            calibrated_hit = _blend_prop_probability_with_market(
                                model_hit, main_line
                            )
                    implied_pct = _american_to_implied(book_am)

                    if calibrated_hit < 60.0:
                        continue

                    fair_am = _prob_to_am(calibrated_hit)
                    ev_edge = round(calibrated_hit - implied_pct, 1)

                    game_rungs.append(
                        {
                            "Sport": g_sport,
                            "Player": m["player"],
                            "Team": m["team"],
                            "Matchup": f"{g['away_abbr']} @ {g['home_abbr']}",
                            "Script": m["script_badge"],
                            "Market": m["stat_type"],
                            "Alt Line Pick": f"Over {ln:.1f} {m['stat_type']} ({milestone})",
                            "Book Odds": f"{book_am:+d} ({book_dec:.2f})",
                            "Fair Odds": f"{fair_am:+d}",
                            "Source": book_src,
                            "Decimal": book_dec,
                            "Hit Prob %": calibrated_hit,
                            "EV Edge %": ev_edge,
                            "Star Bonus": star_bonus,
                            "Form": form_label(form),
                            "Form Bonus": (form or {}).get("score", 0.0),
                            "Real L10 Hit": f"{l10_hits}/{l10_decided} ({int(round(l10_pct))}%)" if has_player_logs and l10_decided else "Unavailable — market-only estimate",
                            "Proj": m["proj"],
                            "L10": displayed_l10,
                            "L5": displayed_l5,
                            "Context": m["usage_boost"],
                            "Projected Minutes": m.get("minutes_projected"),
                            "L10 Minutes": m.get("minutes_l10_average"),
                            "Recent Minutes Range": f"{m['minutes_recent_low']:.1f}–{m['minutes_recent_high']:.1f}" if m.get("minutes_recent_low") is not None else "Unavailable",
                            "Availability": m.get("availability_status"),
                            "Availability Probability": round(m.get("availability_probability", 1.0) * 100.0, 1),
                            "Availability Source": m.get("availability_source"),
                            "Intel Sources": m.get("intel_sources", {}),
                            "Intel Fetched At": m.get("intel_fetched_at"),
                            "Projection Source": m.get("projection_source", "Player game logs + matchup factors"),
                            "Snapshot Age": m.get("snapshot_info", {}).get("age_label", "Unavailable"),
                            "Snapshot Status": m.get("snapshot_info", {}).get("status", "Unavailable"),
                        }
                    )

            # 2. Real FanDuel main-line prop from snapshot
            elif m.get("live_entry"):
                le = m["live_entry"]
                ln = le["line"]
                book_am = int(le["over_odds"])
                book_dec = round(_am_to_dec(book_am), 2)
                if low_am <= book_am <= high_am:
                    rejection = form_rejection(
                        form,
                        ln,
                        min_ratio=min_form_ratio,
                        require_recent_clear=require_recent_clear,
                    )
                    if rejection:
                        continue
                    l10_hits, l10_decided, l10_pct = _historical_over_rate(s10, ln)
                    s15_hits, _, s15_pct = _historical_over_rate(s15, ln)
                    if not has_player_logs or (l10_pct >= min_l10_gate and s15_pct >= min_s15_gate):
                        sim_hit_pct = round(float(np.mean(sim_vals > ln)) * 100.0, 1)
                        availability_uncertain = m.get("availability_probability", 1.0) < 0.99
                        model_hit = (
                            sim_hit_pct if availability_uncertain or not has_player_logs
                            else round((0.55 * sim_hit_pct) + (0.45 * l10_pct), 1)
                        )
                        calibrated_hit = model_hit
                        if has_player_logs and _has_two_sided_market_prices(le):
                            calibrated_hit = _blend_prop_probability_with_market(
                                model_hit, le
                            )
                        implied_pct = _american_to_implied(book_am)
                        if calibrated_hit >= 56.0:
                            game_rungs.append(
                                {
                                    "Sport": g_sport,
                                    "Player": m["player"],
                                    "Team": m["team"],
                                    "Matchup": f"{g['away_abbr']} @ {g['home_abbr']}",
                                    "Script": m["script_badge"],
                                    "Market": m["stat_type"],
                                    "Alt Line Pick": f"Over {ln:.1f} {m['stat_type']}",
                                    "Book Odds": f"{book_am:+d} ({book_dec:.2f})",
                                    "Fair Odds": f"{_prob_to_am(calibrated_hit):+d}",
                                    "Source": le["book"],
                                    "Decimal": book_dec,
                                    "Hit Prob %": calibrated_hit,
                                    "EV Edge %": round(calibrated_hit - implied_pct, 1),
                                    "Star Bonus": star_bonus,
                                    "Form": form_label(form),
                                    "Form Bonus": (form or {}).get("score", 0.0),
                                    "Real L10 Hit": f"{l10_hits}/{l10_decided} ({int(round(l10_pct))}%)" if has_player_logs and l10_decided else "Unavailable — market-only estimate",
                                    "Proj": m["proj"],
                                    "L10": displayed_l10,
                                    "L5": displayed_l5,
                                    "Context": m["usage_boost"],
                                    "Projected Minutes": m.get("minutes_projected"),
                                    "L10 Minutes": m.get("minutes_l10_average"),
                                    "Recent Minutes Range": f"{m['minutes_recent_low']:.1f}–{m['minutes_recent_high']:.1f}" if m.get("minutes_recent_low") is not None else "Unavailable",
                                    "Availability": m.get("availability_status"),
                                    "Availability Probability": round(m.get("availability_probability", 1.0) * 100.0, 1),
                                    "Availability Source": m.get("availability_source"),
                                    "Intel Sources": m.get("intel_sources", {}),
                                    "Intel Fetched At": m.get("intel_fetched_at"),
                                    "Projection Source": m.get("projection_source", "Player game logs + matchup factors"),
                                    "Snapshot Age": m.get("snapshot_info", {}).get("age_label", "Unavailable"),
                                    "Snapshot Status": m.get("snapshot_info", {}).get("status", "Unavailable"),
                                }
                            )

            # 3. Model-estimated fallback (only if user unchecks 'FanDuel Live Only')
            elif not live_books_only and has_player_logs:
                is_discrete = m["stat_type"] in ["3-Pointers Made", "Assists", "Shots on Goal", "Goals", "Receptions"]
                if is_discrete:
                    candidate_lines = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5]
                else:
                    start_ln = max(1.5, round((proj * 0.40) * 2) / 2.0)
                    step_val = 5.0 if "Yards" in m["stat_type"] else 0.5
                    candidate_lines = [start_ln + (step_val * i) for i in range(60)]

                for ln in candidate_lines:
                    if ln >= proj:
                        break
                    l10_hits, l10_decided, l10_pct = _historical_over_rate(s10, ln)
                    s15_hits, _, s15_pct = _historical_over_rate(s15, ln)
                    if l10_pct < 75.0 or s15_pct < 70.0:
                        continue

                    sim_hit_pct = round(float(np.mean(sim_vals > ln)) * 100.0, 1)
                    availability_uncertain = m.get("availability_probability", 1.0) < 0.99
                    calibrated_hit = (
                        sim_hit_pct if availability_uncertain
                        else round((0.60 * sim_hit_pct) + (0.40 * l10_pct), 1)
                    )
                    if calibrated_hit >= 95.0:
                        continue

                    fair_am = _prob_to_am(calibrated_hit)
                    fair_dec = 100.0 / calibrated_hit
                    book_dec = round(max(1.06, fair_dec * 0.975), 2)
                    book_am = decimal_to_american_int(book_dec)

                    if low_am <= book_am <= high_am:
                        rejection = form_rejection(
                            form,
                            ln,
                            min_ratio=min_form_ratio,
                            require_recent_clear=require_recent_clear,
                        )
                        if rejection:
                            continue
                        game_rungs.append(
                            {
                                "Sport": g_sport,
                                "Player": m["player"],
                                "Team": m["team"],
                                "Matchup": f"{g['away_abbr']} @ {g['home_abbr']}",
                                "Script": m["script_badge"],
                                "Market": m["stat_type"],
                                "Alt Line Pick": f"Over {ln:.1f} {m['stat_type']}",
                                "Book Odds": f"{book_am:+d} ({book_dec:.2f})",
                                "Fair Odds": f"{fair_am:+d}",
                                "Source": "Model Est.",
                                "Decimal": book_dec,
                                "Hit Prob %": calibrated_hit,
                                "EV Edge %": 0.5,
                                "Star Bonus": star_bonus,
                                "Form": form_label(form),
                                "Form Bonus": (form or {}).get("score", 0.0),
                                "Real L10 Hit": f"{l10_hits}/{l10_decided} ({int(round(l10_pct))}%)" if has_player_logs and l10_decided else "Unavailable — market-only estimate",
                                "Proj": m["proj"],
                                "L10": displayed_l10,
                                "L5": displayed_l5,
                                "Context": m["usage_boost"],
                                "Projected Minutes": m.get("minutes_projected"),
                                "L10 Minutes": m.get("minutes_l10_average"),
                                "Recent Minutes Range": f"{m['minutes_recent_low']:.1f}–{m['minutes_recent_high']:.1f}" if m.get("minutes_recent_low") is not None else "Unavailable",
                                "Availability": m.get("availability_status"),
                                "Availability Probability": round(m.get("availability_probability", 1.0) * 100.0, 1),
                                "Availability Source": m.get("availability_source"),
                                "Intel Sources": m.get("intel_sources", {}),
                                "Intel Fetched At": m.get("intel_fetched_at"),
                                "Projection Source": m.get("projection_source", "Player game logs + matchup factors"),
                                "Snapshot Age": m.get("snapshot_info", {}).get("age_label", "Unavailable"),
                                "Snapshot Status": m.get("snapshot_info", {}).get("status", "Unavailable"),
                            }
                        )
        return game_rungs

    with ThreadPoolExecutor(max_workers=6) as pool:
        nested = list(pool.map(scan_one_game, games_list[:12]))

    return [item for sub in nested for item in sub]


def find_verified_alt_lines_for_slate(
    sport,
    games_list,
    min_am=-1650,
    max_am=-250,
    limit=20,
    selected_markets=None,
    skip_questionable=False,
    allow_multiple_per_player=True,
    skip_blowouts=False,
    max_spread=10.5,
    live_books_only=True,
    preferred_books="FanDuel",
    nfl_data=None,
    min_form_ratio=DEFAULT_MIN_RATIO,
    require_recent_clear=True,
    include_market_only=False,
):
    all_rungs = _generate_all_verified_alt_candidates(
        sport,
        games_list,
        min_am=min_am,
        max_am=max_am,
        selected_markets=selected_markets,
        skip_questionable=skip_questionable,
        skip_blowouts=skip_blowouts,
        max_spread=max_spread,
        live_books_only=live_books_only,
        preferred_books=preferred_books,
        nfl_data=nfl_data,
        min_form_ratio=min_form_ratio,
        require_recent_clear=require_recent_clear,
        include_market_only=include_market_only,
    )
    all_rungs.sort(
        key=lambda x: (
            x["Source"] != "Model Est.",
            x["Hit Prob %"] + x["Star Bonus"] + float(x.get("Form Bonus", 0.0)) + float(x.get("Matchup Bonus", 0.0)),
        ),
        reverse=True,
    )

    seen_pm = set()
    out = []
    for item in all_rungs:
        key = (item["Player"], item["Market"])
        if key not in seen_pm:
            seen_pm.add(key)
            out.append(item)
    return out[:limit]


def estimate_cross_sport_joint_hit_probability(sport, legs, sims=35000):
    """
    Estimates multi-leg parlay and Same-Game Parlay (SGP) joint hit probability across
    NBA, NHL, CBB, and CFB using an empirical Gaussian Copula correlation matrix.
    
    Models intra-player stat correlations (e.g., Points + Assists, PRA, Shots + Goals),
    teammate synergy/competition, and pace correlations with Positive Semi-Definite repair.
    """
    count = len(legs)
    if count <= 1:
        p = float(legs[0].get("Hit Prob %", 0.0)) / 100.0 if legs else 0.0
        return {"probability": p, "method": "single-leg probability", "correlations_modeled": 0}

    from statistics import NormalDist
    corr = np.eye(count, dtype=float)
    paired = 0

    intra_player_rhos = {
        ("Points", "PRA"): 0.72,
        ("Points", "PR"): 0.68,
        ("Points", "PA"): 0.65,
        ("Points", "3-Pointers Made"): 0.58,
        ("Rebounds", "PRA"): 0.52,
        ("Rebounds", "PR"): 0.58,
        ("Rebounds", "RA"): 0.54,
        ("Assists", "PRA"): 0.48,
        ("Assists", "PA"): 0.52,
        ("Assists", "RA"): 0.50,
        ("Passing Yards", "Pass Attempts"): 0.74,
        ("Passing Yards", "Pass Completions"): 0.76,
        ("Passing Yards", "Passing TDs"): 0.52,
        ("Rushing Yards", "Rush Attempts"): 0.70,
        ("Receiving Yards", "Receptions"): 0.72,
        ("Goals", "Shots on Goal"): 0.62,
        ("Goals", "Points"): 0.80,
        ("Assists", "Points"): 0.75,
    }

    for i in range(count):
        for j in range(i + 1, count):
            p1 = str(legs[i].get("Player", "")).lower().strip()
            p2 = str(legs[j].get("Player", "")).lower().strip()
            m1 = legs[i].get("Market", "")
            m2 = legs[j].get("Market", "")
            g1 = legs[i].get("Game", legs[i].get("Matchup", ""))
            g2 = legs[j].get("Game", legs[j].get("Matchup", ""))
            s1 = str(legs[i].get("Side", "Over")).lower()
            s2 = str(legs[j].get("Side", "Over")).lower()

            rho = 0.0
            if p1 and p2 and p1 == p2:
                rho = intra_player_rhos.get((m1, m2)) or intra_player_rhos.get((m2, m1)) or 0.35
                if (s1 == "under" and s2 == "over") or (s1 == "over" and s2 == "under"):
                    rho = -rho
                paired += 1
            elif g1 and g2 and g1 == g2:
                if ("assist" in m1.lower() and "point" in m2.lower()) or ("point" in m1.lower() and "assist" in m2.lower()):
                    rho = 0.22 if (s1 == s2) else -0.18
                    paired += 1
                elif "rebound" in m1.lower() and "rebound" in m2.lower():
                    rho = -0.15 if (s1 == s2) else 0.12
                    paired += 1
                else:
                    rho = 0.10 if (s1 == s2) else -0.08
                    paired += 1

            if abs(rho) > 0.001:
                corr[i, j] = corr[j, i] = float(np.clip(rho, -0.75, 0.75))

    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    corr_psd = eigenvectors @ np.diag(np.maximum(eigenvalues, 1e-6)) @ eigenvectors.T
    scale = np.sqrt(np.diag(corr_psd))
    corr_psd = corr_psd / np.outer(scale, scale)

    seed_val = stable_seed("cross-sport-parlay", sport, count, *[l.get("Player", "") for l in legs])
    rng = np.random.default_rng(seed_val)
    z = rng.multivariate_normal(np.zeros(count), corr_psd, size=int(sims), check_valid="ignore")

    thresholds = []
    for leg in legs:
        hit_prob = float(np.clip(float(leg.get("Hit Prob %", 50.0)) / 100.0, 0.005, 0.995))
        is_under = str(leg.get("Side", "Over")).lower() == "under"
        thresh = NormalDist().inv_cdf(hit_prob if is_under else (1.0 - hit_prob))
        thresholds.append((thresh, is_under))

    hit_matrix = np.zeros_like(z, dtype=bool)
    for idx, (thresh, is_under) in enumerate(thresholds):
        hit_matrix[:, idx] = (z[:, idx] <= thresh) if is_under else (z[:, idx] >= thresh)

    joint_hit = float(np.mean(np.all(hit_matrix, axis=1)))
    method = (
        f"Gaussian Copula SGP correlation simulation ({paired} pairs correlated)"
        if paired > 0
        else "independent-leg estimate (uncorrelated game legs)"
    )
    return {"probability": joint_hit, "method": method, "correlations_modeled": paired}


def build_alt_line_parlay(
    sport,
    games_list,
    target_decimal=4.00,
    min_am=-1650,
    max_am=-350,
    leg_count=12,
    exact_legs=False,
    selected_markets=None,
    skip_questionable=False,
    skip_blowouts=False,
    max_spread=10.5,
    live_books_only=True,
    preferred_books="FanDuel",
    nfl_data=None,
    min_form_ratio=DEFAULT_MIN_RATIO,
    require_recent_clear=True,
    include_market_only=False,
    **kwargs,
):
    if "max_legs" in kwargs and leg_count == 12:
        leg_count = int(kwargs["max_legs"])

    all_rungs = _generate_all_verified_alt_candidates(
        sport,
        games_list,
        min_am=min_am,
        max_am=max_am,
        selected_markets=selected_markets,
        skip_questionable=skip_questionable,
        skip_blowouts=skip_blowouts,
        max_spread=max_spread,
        live_books_only=live_books_only,
        preferred_books=preferred_books,
        nfl_data=nfl_data,
        min_form_ratio=min_form_ratio,
        require_recent_clear=require_recent_clear,
        include_market_only=include_market_only,
    )
    if not all_rungs:
        return None

    low_am = min(min_am, max_am)
    high_am = max(min_am, max_am)
    min_leg_dec = round(1.0 + (100.0 / abs(low_am)), 2)
    max_leg_dec = round(1.0 + (100.0 / abs(high_am)), 2)
    max_possible_dec = round(max_leg_dec**leg_count, 2)

    avg_bound_dec = (min_leg_dec + max_leg_dec) / 2.0
    est_needed_legs = int(round(np.log(max(1.5, target_decimal)) / np.log(max(1.06, avg_bound_dec))))
    effective_target_legs = leg_count if exact_legs else max(3, min(16, est_needed_legs))
    ideal_leg_dec = target_decimal ** (1.0 / effective_target_legs)
    ideal_leg_dec = max(min_leg_dec, min(max_leg_dec, ideal_leg_dec))

    best_per_pm = {}
    for item in all_rungs:
        dist = abs(float(item["Decimal"]) - ideal_leg_dec)
        live_b = 6.0 if item.get("Source") != "Model Est." else 0.0
        star_b = float(item.get("Star Bonus", 0.0))
        ev_b = max(0.0, float(item.get("EV Edge %", 0.0))) * 1.2
        form_b = float(item.get("Form Bonus", 0.0))
        matchup_b = float(item.get("Matchup Bonus", 0.0))
        score = float(item["Hit Prob %"]) + live_b + star_b + ev_b + form_b + matchup_b - (dist * 35.0)
        pm_key = (item["Player"], item["Market"])
        if pm_key not in best_per_pm or score > best_per_pm[pm_key][0]:
            best_per_pm[pm_key] = (score, item)

    ranked_candidates = [pair[1] for pair in sorted(best_per_pm.values(), key=lambda x: x[0], reverse=True)]

    chosen_legs = []
    used_pm = set()
    player_leg_counts = {}
    cum_dec = 1.0
    combined_prob = 1.0

    for item in ranked_candidates:
        if len(chosen_legs) >= leg_count:
            break
        if (not exact_legs) and cum_dec >= target_decimal and len(chosen_legs) >= 2:
            break
        pm = (item["Player"], item["Market"])
        if pm in used_pm or player_leg_counts.get(item["Player"], 0) >= 2:
            continue
        chosen_legs.append(item)
        used_pm.add(pm)
        player_leg_counts[item["Player"]] = player_leg_counts.get(item["Player"], 0) + 1
        cum_dec *= float(item["Decimal"])
        combined_prob *= float(item["Hit Prob %"]) / 100.0

    if cum_dec < target_decimal and chosen_legs:
        pm_rungs_map = {}
        for r in all_rungs:
            pm_rungs_map.setdefault((r["Player"], r["Market"]), []).append(r)
        for k in pm_rungs_map:
            pm_rungs_map[k].sort(key=lambda x: float(x["Decimal"]))

        for idx, leg in enumerate(chosen_legs):
            if cum_dec >= target_decimal:
                break
            for alt_rung in pm_rungs_map.get((leg["Player"], leg["Market"]), []):
                if float(alt_rung["Decimal"]) > float(leg["Decimal"]):
                    cum_dec = (cum_dec / float(leg["Decimal"])) * float(alt_rung["Decimal"])
                    combined_prob = (combined_prob / (float(leg["Hit Prob %"]) / 100.0)) * (
                        float(alt_rung["Hit Prob %"]) / 100.0
                    )
                    chosen_legs[idx] = alt_rung
                    leg = alt_rung
                    if cum_dec >= target_decimal:
                        break

    total_dec = round(cum_dec, 2)
    independent_prob = combined_prob
    probability_method = "independent-leg estimate"
    if sport == "NFL" and nfl_data:
        try:
            from nfl_data_engine import estimate_joint_hit_probability
            joint = estimate_joint_hit_probability(nfl_data, chosen_legs)
            combined_prob = float(joint["probability"])
            probability_method = joint["method"]
        except Exception:
            probability_method = "independent fallback (joint simulation unavailable)"
    else:
        try:
            joint = estimate_cross_sport_joint_hit_probability(sport, chosen_legs)
            combined_prob = float(joint["probability"])
            probability_method = joint["method"]
        except Exception:
            probability_method = "independent-leg estimate"
    math_note = ""
    if total_dec < target_decimal * 0.92:
        math_note = (
            f"Note: At Max Leg Odds {high_am} ({max_leg_dec:.2f}x), {leg_count} legs cap around "
            f"{decimal_to_american_str(max_possible_dec)} ({max_possible_dec:.2f}x). "
            f"Raise Max Leg Odds (e.g., -250) or increase Leg Count to hit {decimal_to_american_str(target_decimal)}."
        )

    return {
        "legs": chosen_legs,
        "leg_count": len(chosen_legs),
        "total_decimal": total_dec,
        "total_american": decimal_to_american_str(total_dec),
        "combined_hit_prob": round(combined_prob * 100.0, 1),
        "independent_hit_prob": round(independent_prob * 100.0, 1),
        "probability_method": probability_method,
        "target_decimal": target_decimal,
        "target_american": decimal_to_american_str(target_decimal),
        "math_note": math_note,
    }
