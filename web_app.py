from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from stats_engine import fetch_all_games
import props_engine
from props_engine import analyze_deep_player_props, find_verified_alt_lines_for_slate, build_alt_line_parlay
from parlay_history import get_parlay_tickets, get_parlay_legs, log_bet_ticket, settle_parlay_ticket, get_calibration_report
import live_bet_tracker
import live_prop_lines
import nfl_data_engine
import prop_ml_engine
import sgp_engine
import bankroll_engine
import pretip_monitor
import weekly_planner
import auto_retrainer
import csv
import numpy as np
from stats_engine import get_deep_team_profile, SPORT_ENDPOINTS
from team_history_engine import analyze_team_recent_games
from probability_utils import blend_with_two_way_market
from form_utils import form_label, form_rejection, recent_form
from ml_trainer import predict_xgb_home_win_prob
from syndicate_bot import spread_to_win_prob, prob_to_american
from grader import run_grader
import context_brain
from x_scraper import (
    get_trusted_intel_report,
    get_x_auth_status,
    test_x_session,
)

ROOT = Path(__file__).parent
WEB = ROOT / "webapp"
SPORTS = {"NBA", "NFL", "NHL", "CBB", "CFB"}

# Player-prop models for one game are expensive (25k sims per player-market), and
# the ladder asks for the same game twice (player list, then rungs). Cache briefly.
_MODEL_CACHE = {}
_MODEL_CACHE_TTL = 600.0
_MODEL_CACHE_MAX = 16


def _game_models(sport, game):
    import time

    key = (sport, str(game.get("event_id")))
    entry = _MODEL_CACHE.get(key)
    now = time.time()
    if entry and (now - entry[0]) < _MODEL_CACHE_TTL:
        return entry[1]
    intel_report = get_trusted_intel_report(sport, [game["home_name"], game["away_name"]])
    models, _ = props_engine._prepare_game_player_models(
        sport, game, sims=25000, preferred_books="FanDuel", intel_report=intel_report
    )
    while len(_MODEL_CACHE) >= _MODEL_CACHE_MAX:
        _MODEL_CACHE.pop(next(iter(_MODEL_CACHE)))
    _MODEL_CACHE[key] = (now, models)
    return models


def _build_all_snapshot_prop_rows(sport, games, min_am, max_am, selected_markets=None):
    low_am, high_am = sorted((int(min_am), int(max_am)))
    nfl_data = _nfl_prop_data_cached() if sport == "NFL" else None

    def scan_game(game):
        rows = []
        matchup = f"{game['away_abbr']} @ {game['home_abbr']}"
        if sport == "NFL":
            main_lines = live_prop_lines.fetch_live_book_props(
                "NFL", game["home_name"], game["away_name"], preferred_books="FanDuel"
            )
            alt_lines = live_prop_lines.fetch_fanduel_alt_props(
                "NFL", game["home_name"], game["away_name"], preferred_books="FanDuel"
            )
            analyzed_rows, _, _ = nfl_data_engine.analyze_game(
                nfl_data,
                game,
                main_lines,
                alt_lines,
                selected_markets=selected_markets,
            )
            main_quotes = {
                (nfl_data_engine._norm(key[0]), key[1]): quote
                for key, quote in (main_lines or {}).items()
                if isinstance(key, tuple) and len(key) == 2
            }
            for model in analyzed_rows:
                line = float(model["Line"])
                market = model["Market"]
                if model["Line Type"] == "Alternate":
                    quote_sides = [(
                        "Over", model.get("Book Odds"),
                        model.get("Over Probability"),
                    )]
                    book = "FanDuel US feed"
                else:
                    quote = main_quotes.get((
                        nfl_data_engine._norm(model["Player"]), market
                    ))
                    if quote is None:
                        quote_sides = [(
                            model["Side"], model.get("Book Odds"),
                            model.get("Sim. Probability"),
                        )]
                        book = "FanDuel US feed"
                    else:
                        quote_sides = []
                        book = quote.get("book", "FanDuel US feed")
                        for side in ("Over", "Under"):
                            side_key = side.lower()
                            if quote.get(f"_has_{side_key}_odds") is False:
                                continue
                            odds = quote.get(f"{side_key}_odds")
                            probability = model.get(f"{side} Probability")
                            if odds is not None:
                                quote_sides.append((side, odds, probability))

                recent_values = [
                    float(record["Value"])
                    for record in model.get("Recent Games", [])
                    if isinstance(record, dict) and record.get("Value") is not None
                ]
                decided_values = [value for value in recent_values if value != line]
                for side, raw_odds, probability in quote_sides:
                    if raw_odds is None or probability is None:
                        continue
                    odds = int(raw_odds)
                    if not low_am <= odds <= high_am:
                        continue
                    implied = props_engine._american_to_implied(odds)
                    side_hits = (
                        sum(value > line for value in decided_values)
                        if side == "Over"
                        else sum(value < line for value in decided_values)
                    )
                    historical_rate = (
                        100.0 * side_hits / len(decided_values)
                        if decided_values else None
                    )
                    pick = f"{side} {line:g} {market}"
                    if model.get("Milestone"):
                        pick += f" ({model['Milestone']})"
                    rows.append({
                        "Sport": sport,
                        "Game": matchup,
                        "Event ID": str(game.get("event_id", "")),
                        "Player": model["Player"],
                        "Team": model.get("Team", ""),
                        "Market": market,
                        "Side": side,
                        "Line": line,
                        "Pick": pick,
                        "Odds": odds,
                        "Decimal": round(props_engine._am_to_dec(odds), 3),
                        "Book": book,
                        "Hit Prob %": round(float(np.clip(probability, 0.0, 100.0)), 1),
                        "Implied Prob %": round(implied, 1),
                        "Model Edge %": round(float(probability) - implied, 1),
                        "Projection": model["Projection"],
                        "L10 Average": model.get("L10 Avg"),
                        "L5 Average": model.get("L5 Avg"),
                        "L10 Hit %": (
                            round(historical_rate, 1)
                            if historical_rate is not None else None
                        ),
                        "Recent Form": form_label(
                            nfl_data_engine._row_recent_form(model)
                        ),
                        "Projection Source": (
                            f"nflverse weekly player logs + "
                            f"{model.get('Projection Method', 'NFL player-stat simulation')}"
                        ),
                        "Snapshot Status": "Saved snapshot",
                        "Snapshot Age": model.get("Snapshot Age", "Unavailable"),
                        "Projected TOI": None,
                        "Projected Minutes": None,
                    })
            return rows

        for model in _game_models(sport, game):
            market = model["stat_type"]
            if selected_markets and market not in selected_markets:
                continue
            distribution = np.asarray(model.get("sim_dist", []), dtype=float)
            if not len(distribution):
                continue

            has_player_logs = (
                model.get("projection_source")
                != "Market-only fallback; no matched player logs"
            )
            form = recent_form(model.get("s10") or []) if has_player_logs else None
            main = model.get("live_entry")
            quotes = []
            if main:
                for side in ("over", "under"):
                    odds = main.get(f"{side}_odds")
                    if main.get(f"_has_{side}_odds") is False or odds is None:
                        continue
                    odds = int(odds)
                    if low_am <= odds <= high_am:
                        quotes.append((
                            float(main["line"]), side, odds,
                            main.get("book", "FanDuel"),
                        ))
            for rung in model.get("fd_alt_rungs") or []:
                odds = int(rung["am_odds"])
                if low_am <= odds <= high_am:
                    quotes.append((
                        float(rung["line"]), "over", odds,
                        rung.get("book", "FanDuel"),
                    ))

            seen_quotes = set()
            for line, side, odds, book in quotes:
                quote_key = (line, side, odds, book)
                if quote_key in seen_quotes:
                    continue
                seen_quotes.add(quote_key)

                over_probability = float(np.mean(distribution > line)) * 100.0
                under_probability = float(np.mean(distribution < line)) * 100.0
                probability = over_probability if side == "over" else under_probability
                if main and abs(float(main["line"]) - line) < 1e-9 and props_engine._has_two_sided_market_prices(main):
                    calibrated_over = props_engine._blend_prop_probability_with_market(
                        over_probability, main
                    )
                    probability = calibrated_over if side == "over" else 100.0 - calibrated_over

                values = (
                    [float(value) for value in (model.get("s10") or [])]
                    if has_player_logs else []
                )
                historical = [value for value in values if value != line]
                if side == "over":
                    historical_hits = sum(value > line for value in historical)
                else:
                    historical_hits = sum(value < line for value in historical)
                historical_rate = (
                    100.0 * historical_hits / len(historical) if historical else None
                )
                implied = props_engine._american_to_implied(odds)
                rows.append({
                    "Sport": sport,
                    "Game": matchup,
                    "Event ID": str(game.get("event_id", "")),
                    "Player": model["player"],
                    "Team": model.get("team", ""),
                    "Market": market,
                    "Side": side.title(),
                    "Line": line,
                    "Pick": f"{side.title()} {line:g} {market}",
                    "Odds": odds,
                    "Decimal": round(props_engine._am_to_dec(odds), 3),
                    "Book": book,
                    "Hit Prob %": round(float(np.clip(probability, 0.0, 100.0)), 1),
                    "Implied Prob %": round(implied, 1),
                    "Model Edge %": round(float(probability) - implied, 1),
                    "Projection": round(float(model["proj"]), 2),
                    "L10 Average": (
                        round(float(model["l10"]), 2)
                        if has_player_logs and isinstance(model.get("l10"), (int, float))
                        else None
                    ),
                    "L5 Average": (
                        round(float(model["l5"]), 2)
                        if has_player_logs and isinstance(model.get("l5"), (int, float))
                        else None
                    ),
                    "L10 Hit %": round(historical_rate, 1) if historical_rate is not None else None,
                    "Recent Form": form_label(form),
                    "Projection Source": model.get(
                        "projection_source", "Player game logs + matchup factors"
                    ),
                    "Snapshot Status": model.get("snapshot_info", {}).get("status", "Unavailable"),
                    "Snapshot Age": model.get("snapshot_info", {}).get("age_label", "Unavailable"),
                    "Projected TOI": model.get("time_on_ice_projected"),
                    "Projected Minutes": model.get("minutes_projected"),
                })
        return rows

    selected_games = list(games[:12])
    with ThreadPoolExecutor(max_workers=min(3, max(1, len(selected_games)))) as pool:
        rows = [row for group in pool.map(scan_game, selected_games) for row in group]
    rows.sort(
        key=lambda row: (
            row["Model Edge %"],
            row["Hit Prob %"],
            row["L10 Hit %"] if row["L10 Hit %"] is not None else -1.0,
        ),
        reverse=True,
    )
    return rows


_NFL_DATA_CACHE = {}


def _nfl_prop_data_cached():
    import time

    seasons = tuple(nfl_data_engine.nfl_seasons())
    entry = _NFL_DATA_CACHE.get("props")
    now = time.time()
    if entry and entry[1] == seasons and (now - entry[0]) < 86400:
        return entry[2]
    data, _ = nfl_data_engine.load_nfl_data(seasons, props_only=True)
    _NFL_DATA_CACHE["props"] = (now, seasons, data)
    return data


def _nfl_data_cached():
    import time

    entry = _NFL_DATA_CACHE.get("data")
    now = time.time()
    if entry and (now - entry[0]) < 600:
        return entry[1]
    data, _ = nfl_data_engine.load_nfl_data(nfl_data_engine.nfl_seasons())
    _NFL_DATA_CACHE["data"] = (now, data)
    return data


def _norm_text(value):
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def _nfl_prop_detail(game, player, market, line):
    """Build one NFL player-market detail from nflverse logs.

    The ESPN prop builder only models four NFL markets (passing, rushing,
    receiving yards and receptions) and silently falls back to the book line for
    everything else, which produced projections that had no player data behind
    them. This path uses the same nflverse engine as the NFL cards, for one
    player only, so it stays fast.
    """
    market_lookup = {_norm_text(key): key for key in nfl_data_engine.NFL_MARKET_STATS}
    market = market_lookup.get(_norm_text(market), "")
    if not market:
        return {
            "error": "This market is not modelled for NFL. Available: "
            + ", ".join(sorted(nfl_data_engine.NFL_MARKET_STATS))
        }
    data = _nfl_data_cached()
    stats = data.get("Weekly player stats")
    if stats is None or getattr(stats, "empty", True):
        return {"error": "nflverse weekly player stats are unavailable right now."}

    player_name = str(player)
    player_id = nfl_data_engine._id_for_line_player(player_name, stats)
    history = nfl_data_engine._player_history(stats, player_name, market, player_id)
    if history is None or getattr(history, "empty", True):
        return {"error": f"No NFL game logs matched {player_name} for {market}."}

    position_col = nfl_data_engine._find_col(history, "position")
    team_col = nfl_data_engine._find_col(history, "recent_team", "team")
    position = (
        str(history[position_col].dropna().iloc[-1]) if position_col and history[position_col].notna().any() else "?"
    )
    team = str(history[team_col].dropna().iloc[-1]).upper() if team_col and history[team_col].notna().any() else ""
    home_abbr = str(game.get("home_abbr", "")).upper()
    away_abbr = str(game.get("away_abbr", "")).upper()
    if team == home_abbr:
        opponent = away_abbr
    elif team == away_abbr:
        opponent = home_abbr
    else:
        return {"error": f"{player_name} is not on either team in this game."}

    use_line = float(line or 0.0)
    if not use_line:
        use_line = float(history[nfl_data_engine.NFL_MARKET_STATS[market]].dropna().astype(float).tail(5).mean())

    sim = nfl_data_engine._sim_market(
        history,
        stats,
        market,
        opponent,
        position,
        use_line,
        snap_data=data.get("Snap counts"),
        player_id=player_id,
        team_pass_rate=nfl_data_engine._recent_team_pass_rate(data, stats, team),
        league_pass_rate=nfl_data_engine._league_pass_rate(data, stats),
    )
    if not sim:
        return {"error": f"Not enough recent {market} logs for {player_name}."}

    raw_samples = sim.get("samples")
    samples = np.asarray(raw_samples if raw_samples is not None else [], dtype=float)
    records = [
        rec
        for rec in (nfl_data_engine._recent_game_records(history, nfl_data_engine.NFL_MARKET_STATS[market], limit=15) or [])
        if isinstance(rec, dict) and rec.get("Value") is not None
    ]
    newest_first = [float(rec["Value"]) for rec in reversed(records)]
    form = recent_form(newest_first)
    over = float(np.mean(samples > use_line) * 100.0) if len(samples) else None
    under = float(np.mean(samples < use_line) * 100.0) if len(samples) else None

    def _stat(fn):
        return float(fn(samples)) if len(samples) else None

    return {
        "player": player_name,
        "team": team,
        "opponent": opponent,
        "position": position,
        "market": market,
        "projection": sim.get("projection"),
        "standard_deviation": round(float(np.std(samples)), 1) if len(samples) else None,
        "line": use_line,
        "l10_average": sim.get("last10"),
        "l5_average": sim.get("last5"),
        "l10_values": newest_first[:10],
        "l5_values": newest_first[:5],
        "form": form,
        "form_label": form_label(form),
        "recent3_values": newest_first[:3],
        "s15_values": newest_first[-15:],
        "simulated_over_hit": over,
        "simulated_under_hit": under,
        "simulated_mean": _stat(np.mean),
        "simulated_median": _stat(np.median),
        "simulated_p10": _stat(lambda s: np.percentile(s, 10)),
        "simulated_p90": _stat(lambda s: np.percentile(s, 90)),
        "projection_source": f"nflverse weekly logs + {sim.get('projection_method', 'bootstrap')} · opponent factor {sim.get('opponent_factor')}",
        "line_source": "Line from the selected NFL card",
        "venue_average": f"Opponent factor {sim.get('opponent_factor')}",
        "style": f"{position} · {sim.get('games')} logged games",
        "splits": f"L10 hit {round(float(sim.get('over_l10', 0)) * 100)}% · L15 hit {round(float(sim.get('over_l15', 0)) * 100)}%",
        "matchup_context": f"vs {opponent}",
        "usage_context": f"{sim.get('games')} logged games · opponent factor {sim.get('opponent_factor')}",
        "questionable": False,
        "sample_count": len(newest_first),
        "real_logs": True,
        "minutes_projected": None,
        "minutes_l10_average": None,
        "minutes_recent_low": None,
        "minutes_recent_high": None,
        "minutes_sample_count": 0,
        "availability_status": "Not confirmed — check the NFL injury report",
        "availability_probability": None,
        "availability_source": "nflverse logs (injury status shown on the card)",
        "intel_sources": {},
        "intel_fetched_at": None,
    }


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items() if k != "sim_dist"}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if hasattr(value, "item"):
        return json_safe(value.item())
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def detailed_simulation(sport, game, sims=25000):
    cfg = SPORT_ENDPOINTS[sport]
    hp = get_deep_team_profile(sport, game["home_id"], game["home_name"])
    ap = get_deep_team_profile(sport, game["away_id"], game["away_name"])
    h_hist = analyze_team_recent_games(sport, game["home_id"], game["home_name"])
    a_hist = analyze_team_recent_games(sport, game["away_id"], game["away_name"])

    coupled = context_brain.simulate_coupled_game(
        sport, game, hp, ap, home_hist=h_hist, away_hist=a_hist, sims=sims
    )
    h = coupled["h_scores"]
    a = coupled["a_scores"]
    margin = coupled["margins"]
    cushion = 2 if sport == "NHL" else (5.5 if sport in {"NBA", "CBB"} else 6.5)

    final_prob = coupled["model_home_win_prob"]
    market_blend = blend_with_two_way_market(
        final_prob, game.get("home_ml"), game.get("away_ml")
    )
    if market_blend is not None:
        final_prob = market_blend
    else:
        market_prob = spread_to_win_prob(game.get("spread"), cfg["std_dev"])
        if market_prob is not None:
            final_prob = max(market_prob - 0.07, min(market_prob + 0.07, final_prob))

    coupled["model_home_win_prob"] = float(final_prob)
    coupled["model_away_win_prob"] = float(1.0 - final_prob)
    game_markets = context_brain.evaluate_game_markets(sport, game, coupled)

    return {
        "home_win_prob": round(final_prob * 100, 1),
        "away_win_prob": round((1.0 - final_prob) * 100, 1),
        "home_comfort_pct": round(float(np.mean(margin >= cushion) * 100), 1),
        "away_comfort_pct": round(float(np.mean(-margin >= cushion) * 100), 1),
        "proj_home_score": round(float(np.mean(h)), 1),
        "proj_away_score": round(float(np.mean(a)), 1),
        "fair_spread": round(float(coupled["pure_fair_spread"]), 1),
        "fair_total": round(float(coupled["pure_fair_total"]), 1),
        "h_sims": h.tolist(),
        "a_sims": a.tolist(),
        "h_hist": h_hist,
        "a_hist": a_hist,
        "game_markets": game_markets,
        "context_notes": coupled.get("context_notes", []),
        "blowout_prob": round(coupled.get("blowout_prob", 0.0) * 100.0, 1),
        "weather": (coupled.get("nfl_weather") or {}).get("label"),
        "pace_mult": coupled.get("pace_mult"),
    }


def game_script(sport, game, sim):
    if sport == "NHL":
        blowout, close, unit = 3.0, 1.0, "goals"
        high, elevated, low = 2.0, 1.5, 0.5
    elif sport in {"NFL", "CFB"}:
        blowout, close, unit = 14.0, 7.0, "points"
        high, elevated, low = 14.0, 9.0, 5.0
    else:
        blowout, close, unit = 15.0, 7.0, "points"
        high, elevated, low = 14.5, 10.5, 5.0
    h = np.asarray(sim["h_sims"])
    a = np.asarray(sim["a_sims"])
    margin = h - a
    spread = game.get("spread")
    favorite_home = True if spread is not None and float(spread) < 0 else False
    if spread is not None and abs(float(spread)) == 0:
        favorite_home = float(sim["fair_spread"]) < 0
    favorite = game["home_name"] if favorite_home else game["away_name"]
    favorite_margin = margin if favorite_home else -margin
    blowout_pct = float(np.mean(favorite_margin >= blowout) * 100)
    close_pct = float(np.mean(np.abs(margin) <= close) * 100)
    underdog_blowout_pct = float(np.mean(favorite_margin <= -blowout) * 100)
    abs_spread = abs(float(spread)) if spread is not None else None
    if (abs_spread is not None and abs_spread >= high) or blowout_pct >= 35:
        label, rank = "High blowout watch", 3
    elif (abs_spread is not None and abs_spread >= elevated) or blowout_pct >= 22:
        label, rank = "Elevated separation risk", 2
    elif (abs_spread is None or abs_spread <= low) and close_pct >= 40:
        label, rank = "Competitive lean", 0
    else:
        label, rank = "Mixed signals", 1
    return {
        "label": label, "rank": rank, "favorite": favorite,
        "market_spread": abs_spread, "blowout_margin": blowout,
        "margin_unit": unit, "favorite_blowout_pct": blowout_pct,
        "underdog_blowout_pct": underdog_blowout_pct,
        "close_margin": close, "close_game_pct": close_pct,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "ApexWeb/0.1"

    def log_message(self, fmt, *args):
        print("[web] " + fmt % args)

    def _check_access_auth(self) -> bool:
        """Enforce optional HTTP Basic Auth when APEX_ACCESS_PASSWORD is set in .env."""
        required_pw = os.environ.get("APEX_ACCESS_PASSWORD", "").strip()
        if not required_pw:
            return True
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Basic "):
            import base64
            try:
                decoded = base64.b64decode(auth[6:].strip()).decode("utf-8", errors="ignore")
                _user, _, pw = decoded.partition(":")
                if pw == required_pw:
                    return True
            except Exception:
                pass
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="Apex Quant"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"Authentication required.")
        return False

    def send_json(self, data, status=200):
        body = json.dumps(json_safe(data), ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        size = min(int(self.headers.get("Content-Length", "0")), 2_000_000)
        return json.loads(self.rfile.read(size) or b"{}")

    def do_GET(self):
        if not self._check_access_auth():
            return
        req = urlparse(self.path)
        if req.path == "/api/health":
            return self.send_json({
                "ok": True,
                "app": "Apex Quant",
                "engine": "existing Python model",
                "version": "3.0-apex-hybrid",
                "lock_brain": True,
                "ml_hybrid": bool(prop_ml_engine.get_prop_ml_report().get("markets")),
            })
        if req.path == "/api/bankroll":
            return self.send_json(bankroll_engine.get_bankroll_config())
        if req.path == "/api/model-diagnostics":
            return self.send_json({
                "prop_ml": prop_ml_engine.get_prop_ml_report(),
                "live_calibration": get_calibration_report(),
                "bankroll": bankroll_engine.get_bankroll_config(),
                "auto_retrain": auto_retrainer.get_auto_retrain_status(),
            })
        if req.path == "/api/auto-retrain/status":
            return self.send_json(auto_retrainer.get_auto_retrain_status())
        if req.path == "/api/x/auth/status":
            return self.send_json(get_x_auth_status())
        if req.path == "/api/games":
            sport = parse_qs(req.query).get("sport", ["NBA"])[0].upper()
            if sport not in SPORTS:
                return self.send_json({"error": "Unsupported sport"}, 400)
            try:
                return self.send_json({"sport": sport, "games": fetch_all_games(sport)})
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path == "/api/odds/status":
            return self.send_json(live_prop_lines.get_fanduel_api_status())
        if req.path == "/api/tickets":
            result = []
            for ticket in get_parlay_tickets():
                ticket["legs"] = get_parlay_legs(ticket["ticket_id"])
                result.append(ticket)
            return self.send_json({"tickets": result})
        if req.path == "/api/live":
            try:
                return self.send_json(live_bet_tracker.refresh_pending_tickets())
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path == "/api/paper-picks":
            path = ROOT / "picks_history.csv"
            if not path.is_file():
                return self.send_json({"picks": []})
            with path.open("r", newline="", encoding="utf-8-sig") as handle:
                picks = list(csv.DictReader(handle))
            return self.send_json({"picks": picks[::-1][:500]})
        if req.path == "/api/odds/status":
            return self.send_json(live_prop_lines.get_fanduel_api_status())
        if req.path == "/api/nfl/status":
            try:
                seasons = nfl_data_engine.nfl_seasons()
                data, _ = nfl_data_engine.load_nfl_data(seasons)
                return self.send_json({"seasons": seasons, "tables": {k: int(len(v)) for k, v in data.items()}, "news": "Advisory only"})
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path == "/" or req.path == "/index.html":
            return self.send_file(WEB / "index.html", "text/html; charset=utf-8")
        if req.path.startswith("/assets/"):
            asset = (WEB / req.path.removeprefix("/assets/")).resolve()
            if WEB.resolve() not in asset.parents:
                return self.send_error(403)
            content_type = "text/css; charset=utf-8" if asset.suffix == ".css" else "application/javascript; charset=utf-8"
            return self.send_file(asset, content_type)
        return self.send_error(404)

    def send_file(self, path, content_type):
        if not path.is_file():
            return self.send_error(404)
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not self._check_access_auth():
            return
        req = urlparse(self.path)
        payload = self.read_json()
        if req.path == "/api/x/auth/test":
            result, status = test_x_session()
            return self.send_json(result, status)
        if req.path == "/api/prop-detail":
            sport = str(payload.get("sport", "NBA")).upper()
            player = str(payload.get("player", "")).strip().lower()
            market = str(payload.get("market", "")).strip().lower()
            if sport not in SPORTS:
                return self.send_json({"error": "Unsupported sport"}, 400)
            try:
                games = fetch_all_games(sport)
                req_date = str(payload.get("date") or "").strip()
                if req_date:
                    day_games = weekly_planner._fetch_sport_day_games(sport, req_date.replace("-", ""))
                    if day_games:
                        games = day_games + games
                req_event_id = str(payload.get("event_id") or "").strip()
                game_id_match = str(payload.get("matchup", "")).strip().lower()
                game = None
                if req_event_id:
                    game = next((g for g in games if str(g.get("event_id", "")) == req_event_id), None)
                if not game:
                    for g in games:
                        pair_abbr = f"{g.get('away_abbr', '')} @ {g.get('home_abbr', '')}".lower()
                        if pair_abbr == game_id_match or (g.get('away_abbr', '').lower() in game_id_match and g.get('home_abbr', '').lower() in game_id_match):
                            game = g
                            break
                        if g.get('away_name', '').lower() in game_id_match or g.get('home_name', '').lower() in game_id_match:
                            game = g
                            break
                if not game and games:
                    game = games[0]
                if not game:
                    return self.send_json({"error": "Current game not found."}, 404)

                if sport == "NFL":
                    detail = _nfl_prop_detail(game, player, market, payload.get("line"))
                    if detail.get("error"):
                        return self.send_json(detail, 404)
                    return self.send_json(detail)

                models = _game_models(sport, game)
                model = None
                def norm_name(value):
                    return "".join(ch for ch in str(value).lower() if ch.isalnum())
                p_norm = norm_name(player)
                for item in models:
                    name_match = norm_name(item.get("player", "")) == p_norm or p_norm in norm_name(item.get("player", ""))
                    item_market = str(item.get("stat_type", "")).strip().lower()
                    stat_match = item_market == market or item_market in market or market in item_market
                    if name_match and stat_match:
                        model = item
                        break
                if not model:
                    for item in models:
                        if norm_name(item.get("player", "")) == p_norm:
                            model = item
                            break
                if not model:
                    return self.send_json(
                        {"error": f"No modelled {market} line for {player} in this game."}, 404
                    )

                intel_report = get_trusted_intel_report(sport, [game["home_name"], game["away_name"]])
                sim = np.asarray(model.get("sim_dist", []), dtype=float)
                line = float(payload.get("line", 0) or 0)
                if not line:
                    import re
                    match = re.search(r"(-?\d+(?:\.\d+)?)", str(payload.get("pick", "")))
                    line = float(match.group(1)) if match else float(model.get("proj", 0))
                s10 = [float(x) for x in model.get("s10", [])[-10:]]
                s15 = [float(x) for x in model.get("s15", s10)[-15:]]
                s5 = s10[:5] if s10 else []
                over_hits = float(np.mean(sim > line) * 100.0) if len(sim) and line else None
                under_hits = float(np.mean(sim < line) * 100.0) if len(sim) and line else None
                has_real_logs = model.get("projection_source") != "Market-only fallback; no matched player logs"
                form = recent_form(s10) if (has_real_logs and s10) else None
                sim_hist = None
                if len(sim) >= 50:
                    lo_v = float(np.percentile(sim, 1))
                    hi_v = float(np.percentile(sim, 99))
                    if hi_v > lo_v:
                        counts, edges = np.histogram(sim, bins=24, range=(lo_v, hi_v))
                        sim_hist = {
                            "counts": [int(c) for c in counts],
                            "edges": [round(float(e), 2) for e in edges],
                            "min": round(lo_v, 2),
                            "max": round(hi_v, 2),
                        }
                return self.send_json({
                    "player": model.get("player"),
                    "team": model.get("team"),
                    "opponent": model.get("opp"),
                    "position": model.get("pos"),
                    "market": model.get("stat_type"),
                    "projection": model.get("proj"),
                    "standard_deviation": model.get("true_std"),
                    "line": line,
                    "sim_histogram": sim_hist,
                    "l10_average": model.get("l10"),
                    "l5_average": model.get("l5"),
                    "l10_values": s10,
                    "l5_values": s5,
                    "form": form,
                    "form_label": form_label(form) if form else "Baseline",
                    "recent3_values": s10[:3] if s10 else [],
                    "s15_values": s15,
                    "simulated_over_hit": over_hits,
                    "simulated_under_hit": under_hits,
                    "simulated_mean": float(np.mean(sim)) if len(sim) else None,
                    "simulated_median": float(np.median(sim)) if len(sim) else None,
                    "simulated_p10": float(np.percentile(sim, 10)) if len(sim) else None,
                    "simulated_p20": float(np.percentile(sim, 20)) if len(sim) else None,
                    "simulated_p90": float(np.percentile(sim, 90)) if len(sim) else None,
                    "context_breakdown": model.get("context_breakdown"),
                    "lock_evaluation": {
                        "p20_floor": (model.get("context_breakdown") or {}).get("p20"),
                        "blowout_prob": (model.get("context_breakdown") or {}).get("blowout_prob"),
                        "net_context_mult": (model.get("context_breakdown") or {}).get("net_context_mult"),
                        "ramp_up_detected": ((model.get("context_breakdown") or {}).get("minutes_risk") or {}).get("ramp_up_detected", False),
                    },
                    "projection_source": model.get("projection_source", "Player game logs + matchup factors"),
                    "line_source": str(payload.get("source", "Model")),
                    "venue_average": model.get("venue_avg"),
                    "style": model.get("style"),
                    "splits": model.get("splits"),
                    "matchup_context": model.get("h2h"),
                    "usage_context": model.get("usage_boost"),
                    "questionable": model.get("is_questionable", False),
                    "sample_count": len(s10),
                    "real_logs": has_real_logs,
                    "minutes_projected": model.get("minutes_projected"),
                    "minutes_l10_average": model.get("minutes_l10_average"),
                    "minutes_recent_low": model.get("minutes_recent_low"),
                    "minutes_recent_high": model.get("minutes_recent_high"),
                    "minutes_sample_count": model.get("minutes_sample_count", 0),
                    "availability_status": model.get("availability_status"),
                    "availability_probability": model.get("availability_probability", 1.0),
                    "availability_source": model.get("availability_source"),
                    "intel_sources": intel_report.get("sources", {}),
                    "intel_fetched_at": intel_report.get("fetched_at"),
                })
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path == "/api/grade":
            try:
                run_grader()
                return self.send_json({"ok": True})
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 400)
        if req.path == "/api/settle":
            try:
                settle_parlay_ticket(
                    str(payload.get("ticket_id", "")), payload.get("result", "LOST"),
                    payload.get("actual_payout"),
                    payload.get("leg_results", []),
                )
                return self.send_json({"ok": True})
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 400)
        if req.path == "/api/analyze":
            sport = str(payload.get("sport", "NBA")).upper()
            if sport not in SPORTS:
                return self.send_json({"error": "Unsupported sport"}, 400)
            try:
                games = fetch_all_games(sport)
                game = next((g for g in games if str(g.get("event_id")) == str(payload.get("event_id"))), None)
                if not game:
                    return self.send_json({"error": "Game is no longer on the current slate. Refresh games and retry."}, 404)
                intel_report = get_trusted_intel_report(sport, [game["home_name"], game["away_name"]])
                props = analyze_deep_player_props(
                    sport, game, sims=25000, preferred_books="FanDuel", intel_report=intel_report
                )
                return self.send_json({
                    "game": game,
                    "props": props,
                    "intel_status": intel_report["sources"],
                    "intel_fetched_at": intel_report["fetched_at"],
                    "note": "Player availability and minutes are estimates. Check source status and freshness.",
                })
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path in {"/api/simulate", "/api/top-plays", "/api/scripts"}:
            sport = str(payload.get("sport", "NBA")).upper()
            if sport not in SPORTS:
                return self.send_json({"error": "Unsupported sport"}, 400)
            try:
                games = fetch_all_games(sport)
                if req.path == "/api/top-plays":
                    rows = []
                    for game in [g for g in games if g["state"] == "pre"]:
                        sim = detailed_simulation(sport, game, 15000)
                        favorite_home = sim["home_win_prob"] >= sim["away_win_prob"]
                        favorite_name = game["home_name"] if favorite_home else game["away_name"]
                        favorite_abbr = game["home_abbr"] if favorite_home else game["away_abbr"]
                        win_conf = sim["home_win_prob"] if favorite_home else sim["away_win_prob"]
                        control = sim["home_comfort_pct"] if favorite_home else sim["away_comfort_pct"]
                        am = game["home_ml"] if favorite_home else game["away_ml"]
                        dec = game["home_ml_dec"] if favorite_home else game["away_ml_dec"]
                        if am is None:
                            am = prob_to_american(win_conf / 100.0)
                            dec = round(1.0 / (win_conf / 100.0), 3)

                        best_market = None
                        if sim.get("game_markets"):
                            best_market = max(
                                sim["game_markets"],
                                key=lambda m: (m.get("ev_edge_pct", -99), m.get("hit_prob_pct", 0)),
                            )
                        rows.append({
                            "matchup": f"{game['away_name']} @ {game['home_name']}",
                            "short_matchup": f"{game['away_abbr']} @ {game['home_abbr']}",
                            "event_id": str(game["event_id"]),
                            "pick": best_market["pick"] if (best_market and best_market.get("ev_edge_pct", 0) >= 1.5) else f"{favorite_name} ML",
                            "market_type": best_market["market"] if (best_market and best_market.get("ev_edge_pct", 0) >= 1.5) else "Moneyline",
                            "ev_edge": best_market["ev_edge_pct"] if best_market else None,
                            "reasons": sim.get("context_notes", []),
                            "team_abbr": favorite_abbr,
                            "american": best_market["american_odds"] if (best_market and best_market.get("ev_edge_pct", 0) >= 1.5) else am,
                            "decimal": best_market["decimal_odds"] if (best_market and best_market.get("ev_edge_pct", 0) >= 1.5) else dec,
                            "win_conf": best_market["hit_prob_pct"] if (best_market and best_market.get("ev_edge_pct", 0) >= 1.5) else win_conf,
                            "wire_control": control,
                            "predicted": f"{game['away_abbr']} {sim['proj_away_score']} - {game['home_abbr']} {sim['proj_home_score']}",
                            "spread": game["spread"], "total": game["over_under"],
                        })
                    return self.send_json({"plays": rows})
                if req.path == "/api/scripts":
                    rows = []
                    for game in [g for g in games if g["state"] == "pre"]:
                        sim = detailed_simulation(sport, game, 15000)
                        rows.append({"game": game, "script": game_script(sport, game, sim), "sim": sim})
                    return self.send_json({"scripts": rows})
                event_id = str(payload.get("event_id", ""))
                game = next((g for g in games if str(g["event_id"]) == event_id), None)
                if not game:
                    return self.send_json({"error": "Choose a current game."}, 404)
                sim = detailed_simulation(sport, game, int(payload.get("sims", 25000)))
                return self.send_json({"game": game, "simulation": sim})
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path == "/api/bankroll":
            try:
                updated = bankroll_engine.update_bankroll_config(payload)
                return self.send_json(updated)
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 400)
        if req.path == "/api/sgp-simulate":
            try:
                legs = payload.get("legs") or []
                sim = sgp_engine.simulate_correlated_sgp(legs, sims=int(payload.get("sims", 25000)))
                sizing = bankroll_engine.size_single_bet(
                    hit_prob_pct=sim["correlated_hit_prob_pct"],
                    american_odds=int(payload.get("book_odds") or sim["fair_sgp_american_odds"]),
                    tier="Tier 2",
                )
                sim["sizing"] = sizing
                return self.send_json(sim)
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 400)
        if req.path == "/api/weekly-planner":
            try:
                res = weekly_planner.build_weekly_roadmap(
                    sports=payload.get("sports") or ["NBA", "NFL", "NHL"],
                    days=int(payload.get("days", 7)),
                    picks_per_game=int(payload.get("picks_per_game", 2)),
                    avg_leg_odds=int(payload["avg_leg_odds"]) if payload.get("avg_leg_odds") is not None else None,
                    min_leg_odds=int(payload.get("min_leg_odds", -900)),
                    max_leg_odds=int(payload.get("max_leg_odds", -300)),
                    target_decimal=float(payload.get("target_decimal", 10.0)),
                    start_stake=float(payload.get("start_stake", 2.0)),
                    mode=str(payload.get("mode", "smart_rollover")),
                    reinvest_pct=float(payload.get("reinvest_pct", 50.0)),
                )
                return self.send_json(res)
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path == "/api/weekly-planner/build-parlay":
            try:
                sports_list = payload.get("sports") or ["NBA", "NFL", "NHL"]
                nfl_data = _nfl_prop_data_cached() if "NFL" in [str(s).upper() for s in sports_list] else None
                res = weekly_planner.build_day_parlay_plan(
                    date_iso=str(payload.get("date", "")),
                    sports=sports_list,
                    min_leg_odds=int(payload.get("min_leg_odds", -900)),
                    max_leg_odds=int(payload.get("max_leg_odds", -300)),
                    target_decimal=float(payload.get("target_decimal", 10.0)),
                    picks_per_game=int(payload.get("picks_per_game", 2)),
                    stake=float(payload.get("stake", 2.0)),
                    live_only=bool(payload.get("live_only", False)),
                    selected_markets=payload.get("markets") or None,
                    include_game_picks=bool(payload.get("include_game_picks", True)),
                    model_loader=_game_models,
                    nfl_data=nfl_data,
                )
                return self.send_json(res)
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path == "/api/pretip-check":
            sport = str(payload.get("sport", "NBA")).upper()
            if sport not in SPORTS:
                return self.send_json({"error": "Unsupported sport"}, 400)
            try:
                games = fetch_all_games(sport)
                res = pretip_monitor.check_pretip_lineups(
                    sport, games, slip_picks=payload.get("slip") or []
                )
                # Invalidate cached models for games with new injury/lineup alerts
                for ev_id in res.get("affected_event_ids", []):
                    _MODEL_CACHE.pop((sport, str(ev_id)), None)
                return self.send_json(res)
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path == "/api/lock-picks":
            sport = str(payload.get("sport", "NBA")).upper()
            if sport not in SPORTS:
                return self.send_json({"error": "Unsupported sport"}, 400)
            try:
                games = fetch_all_games(sport)
                event_ids = {str(v) for v in payload.get("event_ids", [])}
                selected = [g for g in games if not event_ids or str(g.get("event_id")) in event_ids]
                nfl_data = _nfl_prop_data_cached() if sport == "NFL" else None
                res = context_brain.find_high_confidence_picks(
                    sport=sport,
                    games=selected,
                    min_odds=int(payload.get("min_odds", -450)),
                    max_odds=int(payload.get("max_odds", 130)),
                    include_props=bool(payload.get("include_props", True)),
                    include_game_picks=bool(payload.get("include_game_picks", True)),
                    selected_markets=payload.get("markets") or None,
                    limit=int(payload.get("limit", 15)),
                    live_books_only=bool(payload.get("live_only", False)),
                    nfl_data=nfl_data,
                    model_loader=_game_models,
                )
                portfolio = bankroll_engine.size_portfolio(res.get("picks", []))
                res["picks"] = portfolio["picks"]
                res["bankroll_summary"] = {
                    k: portfolio[k]
                    for k in ("bankroll", "risk_profile", "total_recommended_stake", "total_exposure_pct", "max_daily_exposure_pct", "daily_cap_applied")
                }
                res["sgp_stacks"] = sgp_engine.find_top_correlated_sgps(
                    sport, res["picks"], max_legs=3, limit=4
                )
                return self.send_json(res)
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path in {"/api/pull-lines", "/api/find-props", "/api/build-parlay", "/api/all-props", "/api/game-script", "/api/player-explorer"}:
            sport = str(payload.get("sport", "NBA")).upper()
            if sport not in SPORTS:
                return self.send_json({"error": "Unsupported sport"}, 400)
            try:
                games = fetch_all_games(sport)
                event_ids = {str(v) for v in payload.get("event_ids", [])}
                selected = [g for g in games if not event_ids or str(g.get("event_id")) in event_ids]
                if req.path == "/api/pull-lines":
                    if not selected:
                        return self.send_json({"error": "Choose at least one current game first."}, 400)
                    ok, message = live_prop_lines.pull_fanduel_slate_snapshot(
                        sport,
                        selected,
                        include_threes=bool(payload.get("include_threes", False)),
                        selected_markets=payload.get("markets") or None,
                    )
                    if ok:
                        _MODEL_CACHE.clear()
                    return self.send_json({"ok": bool(ok), "message": message, "status": live_prop_lines.get_fanduel_api_status()})
                if req.path == "/api/find-props":
                    nfl_data = _nfl_prop_data_cached() if sport == "NFL" else None
                    max_odds = int(payload.get("max_odds", 800))
                    if sport == "NFL" and max_odds <= -200:
                        max_odds = 800
                    rows = find_verified_alt_lines_for_slate(
                        sport, selected, min_am=int(payload.get("min_odds", -1200)),
                        max_am=max_odds, limit=int(payload.get("limit", 20)),
                        selected_markets=payload.get("markets") or None,
                        skip_questionable=bool(payload.get("skip_questionable", False)),
                        skip_blowouts=bool(payload.get("skip_blowouts", False)),
                        max_spread=float(payload.get("max_spread", 10.5)),
                        live_books_only=bool(payload.get("live_only", False)),
                        preferred_books="FanDuel",
                        nfl_data=nfl_data,
                    )
                    return self.send_json({"picks": rows})
                if req.path == "/api/all-props":
                    if not selected:
                        return self.send_json({"error": "Select at least one game."}, 400)
                    rows = _build_all_snapshot_prop_rows(
                        sport,
                        selected,
                        int(payload.get("min_odds", -1650)),
                        int(payload.get("max_odds", 800)),
                        payload.get("markets") or None,
                    )
                    return self.send_json({"props": rows})
                if req.path == "/api/build-parlay":
                    nfl_data = _nfl_prop_data_cached() if sport == "NFL" else None
                    max_odds = int(payload.get("max_odds", -300))
                    if sport == "NFL" and max_odds <= -200:
                        max_odds = 800
                    result = build_alt_line_parlay(
                        sport, selected, target_decimal=float(payload.get("target_decimal", 2.0)),
                        min_am=int(payload.get("min_odds", -1200)), max_am=max_odds,
                        leg_count=int(payload.get("leg_count", 5)), exact_legs=bool(payload.get("exact_legs", False)),
                        selected_markets=payload.get("markets") or None,
                        skip_questionable=bool(payload.get("skip_questionable", False)),
                        skip_blowouts=bool(payload.get("skip_blowouts", False)),
                        max_spread=float(payload.get("max_spread", 10.5)),
                        live_books_only=bool(payload.get("live_only", False)), preferred_books="FanDuel",
                        nfl_data=nfl_data,
                    )
                    return self.send_json({"parlay": result})
                game_id = str(payload.get("event_id", ""))
                game = next((g for g in games if str(g.get("event_id")) == game_id), None)
                if not game:
                    return self.send_json({"error": "Choose a current game and refresh the slate."}, 404)
                if req.path == "/api/ladder":
                    try:
                        models = _game_models(sport, game)

                        def norm(value):
                            return "".join(ch for ch in str(value).lower() if ch.isalnum())

                        want_player = norm(payload.get("player", ""))
                        want_market = str(payload.get("market", "")).strip().lower()

                        if not want_player:
                            players = []
                            seen = set()
                            for m in models:
                                key = (norm(m.get("player")), m.get("stat_type"))
                                if key in seen:
                                    continue
                                seen.add(key)
                                players.append(
                                    {
                                        "player": m.get("player"),
                                        "team": m.get("team"),
                                        "market": m.get("stat_type"),
                                        "proj": m.get("proj"),
                                        "l10": m.get("l10"),
                                        "line": (m.get("live_entry") or {}).get("line"),
                                        "has_alts": bool(m.get("fd_alt_rungs")),
                                        "has_logs": m.get("projection_source") != "Market-only fallback; no matched player logs",
                                    }
                                )
                            players.sort(key=lambda r: (str(r["player"]), str(r["market"])))
                            return self.send_json({"players": players, "count": len(players)})

                        model = None
                        for m in models:
                            if norm(m.get("player")) != want_player:
                                continue
                            item_market = str(m.get("stat_type", "")).lower()
                            if item_market == want_market or want_market in item_market or item_market in want_market:
                                model = m
                                break
                        if model is None:
                            model = next((m for m in models if norm(m.get("player")) == want_player), None)
                        if model is None:
                            return self.send_json({"error": "Player not found in this game."}, 404)

                        sim = np.asarray(model.get("sim_dist", []), dtype=float)
                        s10 = [float(x) for x in (model.get("s10") or [])]
                        has_logs = model.get("projection_source") != "Market-only fallback; no matched player logs"
                        form = recent_form(s10) if has_logs else None
                        live = model.get("live_entry") or None
                        alts = model.get("fd_alt_rungs") or []
                        proj = float(model.get("proj") or 0.0)
                        rungs = []

                        def add_rung(line_value, am_odds, source, book=None):
                            line_value = float(line_value)
                            sim_over = float(np.mean(sim > line_value) * 100.0) if len(sim) else 0.0
                            hits, decided, l10_rate = props_engine._historical_over_rate(s10, line_value)
                            if has_logs and decided:
                                model_hit = round((0.55 * sim_over) + (0.45 * l10_rate), 1)
                            else:
                                model_hit = round(sim_over, 1)
                            if (
                                live
                                and am_odds is not None
                                and abs(float(live.get("line", -1)) - line_value) < 1e-9
                                and props_engine._has_two_sided_market_prices(live)
                            ):
                                model_hit = round(
                                    props_engine._blend_prop_probability_with_market(model_hit, live), 1
                                )
                            if am_odds is None:
                                am_odds = int(props_engine._prob_to_am(model_hit))
                            implied = props_engine._american_to_implied(am_odds)
                            reason = form_rejection(form, line_value)
                            rungs.append(
                                {
                                    "line": line_value,
                                    "odds": int(am_odds),
                                    "decimal": round(props_engine._am_to_dec(am_odds), 2),
                                    "hit_prob": model_hit,
                                    "sim_over": round(sim_over, 1),
                                    "implied": round(implied, 1),
                                    "ev_edge": round(model_hit - implied, 1),
                                    "l10_record": f"{hits}/{decided} ({int(round(l10_rate))}%)" if decided else "Unavailable",
                                    "source": source,
                                    "book": book or source,
                                    "form_blocked": bool(reason),
                                    "form_reason": reason or "",
                                }
                            )

                        if alts:
                            for rung in alts:
                                add_rung(rung["line"], rung.get("am_odds"), "FanDuel snapshot", rung.get("book"))
                        elif live:
                            add_rung(live["line"], live.get("over_odds"), "FanDuel snapshot", live.get("book"))
                        else:
                            is_discrete = str(model.get("stat_type")) in [
                                "3-Pointers Made", "Assists", "Shots on Goal", "Goals", "Receptions",
                            ]
                            step = 1.0 if is_discrete else (5.0 if "Yards" in str(model.get("stat_type")) else 0.5)
                            line_value = 0.5 if is_discrete else max(0.5, round((proj * 0.4) * 2) / 2.0)
                            while line_value < max(1.0, proj * 1.35) and len(rungs) < 14:
                                add_rung(line_value, None, "Model estimate")
                                line_value += step

                        rungs.sort(key=lambda r: r["line"])
                        return self.send_json(
                            {
                                "player": model.get("player"),
                                "team": model.get("team"),
                                "opponent": model.get("opp"),
                                "market": model.get("stat_type"),
                                "projection": model.get("proj"),
                                "standard_deviation": model.get("true_std"),
                                "l10": model.get("l10"),
                                "l5": model.get("l5"),
                                "form": form,
                                "form_label": form_label(form),
                                "has_logs": has_logs,
                                "rungs": rungs,
                                "note": (
                                    "NO PLAYER DATA for this market: the projection is the book line itself, "
                                    "so these rungs are odds-only, not simulated from game logs."
                                    if not has_logs
                                    else (
                                        "FanDuel snapshot prices"
                                        if alts or live
                                        else "No book price for this market — rungs are model estimates with fair odds"
                                    )
                                ),
                            }
                        )
                    except Exception as exc:
                        return self.send_json({"error": str(exc)}, 502)
                if req.path == "/api/game-script":
                    if sport != "NFL":
                        return self.send_json({"error": "Detailed historical game simulation is currently available in NFL Data Lab."}, 400)
                    data, _ = nfl_data_engine.load_nfl_data(nfl_data_engine.nfl_seasons())
                    return self.send_json({"simulation": nfl_data_engine.simulate_game(data, game), "insights": nfl_data_engine.game_matchup_insights(data, game)})
                if req.path == "/api/player-explorer":
                    if sport == "NFL":
                        data, _ = nfl_data_engine.load_nfl_data(nfl_data_engine.nfl_seasons())
                        rows, _ = nfl_data_engine.model_projection_rows(data, game)
                        return self.send_json({"players": rows, "source": "nflverse current/previous season logs"})
                    intel_report = get_trusted_intel_report(sport, [game["home_name"], game["away_name"]])
                    return self.send_json({
                        "players": analyze_deep_player_props(
                            sport, game, sims=25000, intel_report=intel_report
                        ),
                        "source": "Player logs + projected minutes + matchup context",
                        "intel_status": intel_report["sources"],
                        "intel_fetched_at": intel_report["fetched_at"],
                    })
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 502)
        if req.path == "/api/tickets":
            try:
                ticket_id = log_bet_ticket(
                    payload.get("legs", []), float(payload.get("wager", 0)),
                    str(payload.get("total_american", "N/A")), float(payload.get("total_decimal", 1)),
                    float(payload.get("combined_hit_probability", 0)),
                    bet_type=payload.get("bet_type", "Parlay"),
                    sportsbook=payload.get("sportsbook", "Paper tracker"),
                )
                return self.send_json({"ticket_id": ticket_id}, 201)
            except Exception as exc:
                return self.send_json({"error": str(exc)}, 400)
        return self.send_json({"error": "Not found"}, 404)


if __name__ == "__main__":
    host = os.environ.get("APEX_WEB_HOST", "0.0.0.0")
    port = int(os.environ.get("APEX_WEB_PORT", "8888"))
    auto_retrainer.start_auto_retrain_daemon(initial_delay_seconds=15.0)
    print(f"Apex Quant web app available at http://{host}:{port}")
    print("Automatic background brain retrainer active (7-day cycle).")
    ThreadingHTTPServer((host, port), Handler).serve_forever()
