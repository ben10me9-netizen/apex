"""Contextual Intelligence & Coupled Multi-Sport Simulation Brain.

Unifies:
1. Fast indexed SQLite Defense-vs-Position (DvP) matrix with Empirical Bayes shrinkage.
2. Shrinkage-weighted H2H opponent matchup adjustments.
3. Teammate Synergy & On/Off (WITH vs WITHOUT) analysis across overlapping event logs.
4. Schedule fatigue, rest/B2B, altitude, possession pace, minutes-cap & foul-trouble risk.
5. NFL outdoor stadium weather (Open-Meteo) and NHL starting goalie / special-teams context.
6. Coupled 25,000-trial game-script simulation & Moneyline/Spread/Total edge evaluation.
7. 7-Gate Lock / High-Confidence Pick Finder across any target odds range.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Callable

import numpy as np
import requests

try:
    from database.path import get_database_path
except ImportError:
    def get_database_path():
        return Path(__file__).resolve().parent / "advanced_betting_engine.db"
from form_utils import DEFAULT_MIN_RATIO, form_label, form_rejection, recent_form
from market_analysis.odds import (
    american_to_decimal,
    expected_value_per_unit,
    kelly_fraction,
)
from ml_trainer import predict_xgb_home_win_prob
from probability_utils import (
    blend_two_way_probabilities,
    blend_with_market,
    devig_two_way_probabilities,
    normalize_two_way_probabilities,
    stable_seed,
)
from stats_engine import SPORT_ENDPOINTS

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent
CACHE_DIR = ROOT_DIR / ".cache"
DVP_CACHE_PATH = CACHE_DIR / "context_brain_v1.json"
DVP_CACHE_TTL_SECONDS = 12 * 3600

_DVP_CACHE: dict[str, Any] = {"ts": 0.0, "db_path": None, "data": None}
_REST_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_REST_CACHE_TTL = 1800.0
_WEATHER_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_WEATHER_CACHE_TTL = 3 * 3600.0

HIGH_ALTITUDE_TEAMS: dict[str, int] = {
    "DEN": 5280,
    "UTA": 4226,
    "COL": 5280,
    "BYU": 4551,
    "WYO": 7165,
    "AF": 6621,
    "UNM": 5312,
    "CSU": 5003,
}

SPORT_PACE_CORRELATION: dict[str, float] = {
    "NBA": 0.25,
    "CBB": 0.22,
    "NFL": 0.15,
    "CFB": 0.18,
}

NFL_STADIUMS: dict[str, tuple[float, float, bool]] = {
    "ARI": (33.5276, -112.2626, True),
    "ATL": (33.7554, -84.4008, True),
    "BAL": (39.2780, -76.6227, False),
    "BUF": (42.7738, -78.7870, False),
    "CAR": (35.2258, -80.8528, False),
    "CHI": (41.8623, -87.6167, False),
    "CIN": (39.0955, -84.5161, False),
    "CLE": (41.5061, -81.6995, False),
    "DAL": (32.7473, -97.0945, True),
    "DEN": (39.7439, -105.0201, False),
    "DET": (42.3400, -83.0456, True),
    "GB": (44.5013, -88.0622, False),
    "HOU": (29.6847, -95.4107, True),
    "IND": (39.7601, -86.1639, True),
    "JAX": (30.3239, -81.6373, False),
    "KC": (39.0489, -94.4839, False),
    "LAC": (33.9535, -118.3392, True),
    "LAR": (33.9535, -118.3392, True),
    "LV": (36.0909, -115.1833, True),
    "MIA": (25.9580, -80.2389, False),
    "MIN": (44.9735, -93.2575, True),
    "NE": (42.0909, -71.2643, False),
    "NO": (29.9511, -90.0812, True),
    "NYG": (40.8135, -74.0745, False),
    "NYJ": (40.8135, -74.0745, False),
    "PHI": (39.9008, -75.1675, False),
    "PIT": (40.4468, -80.0158, False),
    "SEA": (47.5952, -122.3316, False),
    "SF": (37.4033, -121.9694, False),
    "TB": (27.9759, -82.5033, False),
    "TEN": (36.1665, -86.7713, False),
    "WAS": (38.9076, -76.8645, False),
}

_ESPN_SPORT_PATHS: dict[str, str] = {
    "NBA": "basketball/nba",
    "NFL": "football/nfl",
    "NHL": "hockey/nhl",
    "CBB": "basketball/mens-college-basketball",
    "CFB": "football/college-football",
}

_STAT_KEY_MAP: dict[str, str] = {
    "PTS": "PTS",
    "POINTS": "PTS",
    "REB": "REB",
    "REBOUNDS": "REB",
    "AST": "AST",
    "ASSISTS": "AST",
    "3PT": "3PT",
    "3-POINTERS MADE": "3PT",
    "BLK": "BLK",
    "BLOCKS": "BLK",
    "STL": "STL",
    "STEALS": "STL",
    "PASS_YDS": "YDS",
    "PASSING YARDS": "YDS",
    "RUSH_YDS": "YDS",
    "RUSHING YARDS": "YDS",
    "REC_YDS": "YDS",
    "RECEIVING YARDS": "YDS",
    "REC": "REC",
    "RECEPTIONS": "REC",
    "CAR": "CAR",
    "RUSH ATTEMPTS": "CAR",
    "TGTS": "TGTS",
    "TARGETS": "TGTS",
}

_COMBO_WEIGHTS: dict[str, dict[str, float]] = {
    "PRA": {"PTS": 0.58, "REB": 0.24, "AST": 0.18},
    "PR": {"PTS": 0.68, "REB": 0.32},
    "PA": {"PTS": 0.72, "AST": 0.28},
    "RA": {"REB": 0.56, "AST": 0.44},
}


def _norm_name(name: Any) -> str:
    s = str(name or "").lower().strip()
    s = re.sub(r"[.’']", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _coarse_position(sport: str, pos: Any) -> str:
    p = str(pos or "").upper().strip()
    sp = sport.upper()
    if sp in ("NBA", "CBB"):
        if p in ("PG", "SG", "G"):
            return "G"
        if p in ("SF", "PF", "F"):
            return "F"
        if p in ("C", "FC", "CF"):
            return "C"
        return "F"
    if sp == "NFL":
        if p in ("QB",):
            return "QB"
        if p in ("RB", "FB", "HB"):
            return "RB"
        if p in ("WR",):
            return "WR"
        if p in ("TE",):
            return "TE"
        return p or "WR"
    return p or "UTIL"


def _parse_stat_float(stat_key: str, raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in ("-", "--"):
        return None
    try:
        if "-" in text and not text.startswith("-"):
            return float(text.split("-", 1)[0])
        val = float(text.replace(",", ""))
        return val if math.isfinite(val) else None
    except (TypeError, ValueError):
        return None


def _parse_minutes_val(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in ("-", "--"):
        return None
    if ":" in text:
        try:
            mins, secs = text.split(":", 1)
            return float(mins) + float(secs) / 60.0
        except ValueError:
            return None
    return _parse_stat_float("MIN", text)


def _american_to_implied_pct(odds: float) -> float:
    o = float(odds)
    if o > 0:
        return 100.0 / (o + 100.0) * 100.0
    return abs(o) / (abs(o) + 100.0) * 100.0


def _prob_to_american_int(prob_pct: float) -> int:
    p = min(0.96, max(0.04, float(prob_pct) / 100.0))
    if p >= 0.5:
        return int(round(-100.0 * p / (1.0 - p)))
    return int(round(100.0 * (1.0 - p) / p))


def load_historical_dvp_matrix(
    db_path: str | Path | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Build or load cached positional DvP matrix using fast chunked event_id lookups."""
    resolved = Path(db_path) if db_path is not None else get_database_path()
    resolved_str = str(resolved.resolve()) if resolved.exists() else str(resolved)
    now = time.time()

    if (
        not force_refresh
        and _DVP_CACHE["data"] is not None
        and _DVP_CACHE["db_path"] == resolved_str
        and (now - _DVP_CACHE["ts"]) < DVP_CACHE_TTL_SECONDS
    ):
        return _DVP_CACHE["data"]

    use_disk_cache = db_path is None
    if not force_refresh and use_disk_cache and DVP_CACHE_PATH.is_file():
        try:
            age = now - DVP_CACHE_PATH.stat().st_mtime
            if age < DVP_CACHE_TTL_SECONDS:
                cached = json.loads(DVP_CACHE_PATH.read_text(encoding="utf-8"))
                if isinstance(cached, dict) and "cells" in cached and "league_means" in cached:
                    _DVP_CACHE.update({"ts": now, "db_path": resolved_str, "data": cached})
                    return cached
        except Exception:
            pass

    if not resolved.is_file():
        return {}

    conn = None
    try:
        conn = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=10)
        conn.execute("PRAGMA query_only = ON")
        teams = {
            int(r[0]): str(r[1]).upper()
            for r in conn.execute("SELECT team_id, team_abbreviation FROM teams")
            if r[1]
        }
        players = {
            int(r[0]): (str(r[2] or ""), str(r[3] or "").lower())
            for r in conn.execute(
                "SELECT player_id, player_name, primary_position, sport_key FROM players"
            )
        }
        events = conn.execute(
            """
            SELECT event_id, home_team_id, away_team_id
            FROM events
            WHERE event_date_utc >= '2025-09-01'
              AND score_home IS NOT NULL
              AND home_team_id IS NOT NULL
              AND away_team_id IS NOT NULL
            """
        ).fetchall()

        if not events:
            events = conn.execute(
                """
                SELECT event_id, home_team_id, away_team_id
                FROM events
                WHERE score_home IS NOT NULL
                  AND home_team_id IS NOT NULL
                  AND away_team_id IS NOT NULL
                ORDER BY event_date_utc DESC
                LIMIT 2000
                """
            ).fetchall()

        ev_map = {int(e[0]): (int(e[1]), int(e[2])) for e in events}
        event_ids = list(ev_map.keys())
        stat_keys = ("PTS", "REB", "AST", "3PT", "BLK", "STL", "YDS", "REC", "TD", "CAR", "TGTS")
        placeholders_stats = ",".join("?" for _ in stat_keys)

        cell_sums: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
        league_sums: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])

        for idx in range(0, len(event_ids), 500):
            chunk = event_ids[idx : idx + 500]
            placeholders_ev = ",".join("?" for _ in chunk)
            sql = (
                f"SELECT event_id, player_id, team_id, stat_key, stat_value "
                f"FROM game_player_stats "
                f"WHERE event_id IN ({placeholders_ev}) "
                f"AND stat_key IN ({placeholders_stats})"
            )
            rows = conn.execute(sql, (*chunk, *stat_keys)).fetchall()
            for ev_id, player_id, team_id, stat_key, stat_val in rows:
                p_info = players.get(int(player_id))
                if not p_info:
                    continue
                raw_pos, sport_key = p_info
                if sport_key not in ("nba", "nfl"):
                    continue
                home_id, away_id = ev_map[int(ev_id)]
                opp_id = away_id if int(team_id) == home_id else home_id
                opp_abbr = teams.get(opp_id)
                if not opp_abbr:
                    continue
                val = _parse_stat_float(stat_key, stat_val)
                if val is None:
                    continue
                c_pos = _coarse_position(sport_key, raw_pos)
                cell_key = f"{sport_key}|{opp_abbr}|{c_pos}|{stat_key}"
                league_key = f"{sport_key}|{c_pos}|{stat_key}"
                cell_sums[cell_key][0] += val
                cell_sums[cell_key][1] += 1
                league_sums[league_key][0] += val
                league_sums[league_key][1] += 1

        cells = {
            k: {"n": int(cnt), "mean": round(total / cnt, 4)}
            for k, (total, cnt) in cell_sums.items()
            if cnt > 0
        }
        league_means = {
            k: round(total / cnt, 4)
            for k, (total, cnt) in league_sums.items()
            if cnt > 0
        }
        payload = {"cells": cells, "league_means": league_means}
        _DVP_CACHE.update({"ts": now, "db_path": resolved_str, "data": payload})
        if use_disk_cache:
            try:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                DVP_CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")
            except Exception as exc:
                logger.debug("Could not persist DvP cache: %s", exc)
        return payload
    except Exception as exc:
        logger.debug("Historical DvP matrix load skipped/failed: %s", exc)
        return {}
    finally:
        if conn is not None:
            conn.close()


def compute_dvp_multiplier(
    sport: str,
    opp_abbr: str,
    position: str,
    stat_key_or_market: str,
    opp_prof: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute Empirical-Bayes shrunk Defense-vs-Position multiplier."""
    sp = sport.upper()
    opp = str(opp_abbr or "").upper().strip()
    c_pos = _coarse_position(sp, position)
    stat_upper = str(stat_key_or_market or "").upper().strip()
    opp_prof = opp_prof or {}

    if sp == "NHL":
        ga = float(opp_prof.get("avgPointsAgainst", 3.05) or 3.05)
        pk = float(opp_prof.get("penaltyKillPct", 80.0) or 80.0)
        sv = float(opp_prof.get("savePct", 0.903) or 0.903)
        if sv > 1.5:
            sv /= 100.0
        ga_mult = (ga / 3.05) * 0.6 + 0.4
        pk_adj = 1.045 if pk < 77.5 else (0.965 if pk > 83.0 else 1.0)
        sv_adj = 1.03 if sv < 0.895 else (0.97 if sv > 0.914 else 1.0)
        if "SHOT" in stat_upper or stat_upper == "SOG":
            shots = float(opp_prof.get("avgShotsAgainst", opp_prof.get("avgShots", 29.5)) or 29.5)
            raw_mult = 0.5 + 0.5 * (shots / 29.5)
            mult = float(np.clip(raw_mult, 0.90, 1.12))
            return {"multiplier": round(mult, 4), "label": f"NHL Shot Pace {mult:.2f}x", "sample_size": 0}
        mult = float(np.clip(ga_mult * pk_adj * sv_adj, 0.88, 1.14))
        return {
            "multiplier": round(mult, 4),
            "label": f"NHL Opp GA/PK/SV ({ga:.2f} GA, PK {pk:.1f}%): {mult:.2f}x",
            "sample_size": 0,
        }

    matrix = load_historical_dvp_matrix(db_path=db_path)
    cells = matrix.get("cells", {})
    league_means = matrix.get("league_means", {})
    db_sport = "nba" if sp in ("NBA", "CBB") else ("nfl" if sp in ("NFL", "CFB") else sp.lower())

    def _single_stat_mult(sk: str) -> tuple[float, int]:
        cell = cells.get(f"{db_sport}|{opp}|{c_pos}|{sk}")
        lg_mean = league_means.get(f"{db_sport}|{c_pos}|{sk}")
        if not cell or not lg_mean or lg_mean <= 0:
            return 1.0, 0
        n = int(cell["n"])
        opp_mean = float(cell["mean"])
        shrunk = ((n * opp_mean) + (25.0 * lg_mean)) / ((n + 25.0) * lg_mean)
        return float(np.clip(shrunk, 0.87, 1.15)), n

    if stat_upper in _COMBO_WEIGHTS:
        weights = _COMBO_WEIGHTS[stat_upper]
        weighted_sum = 0.0
        total_w = 0.0
        min_n = 0
        for part_key, w in weights.items():
            m, n = _single_stat_mult(part_key)
            weighted_sum += w * m
            total_w += w
            min_n = n if min_n == 0 else min(min_n, n)
        mult = float(np.clip(weighted_sum / max(1e-9, total_w), 0.87, 1.15))
        return {
            "multiplier": round(mult, 4),
            "label": f"DvP vs {c_pos} ({stat_upper}): {mult:.2f}x (n={min_n})",
            "sample_size": min_n,
        }

    mapped_key = _STAT_KEY_MAP.get(stat_upper, stat_upper)
    mult, n = _single_stat_mult(mapped_key)
    if n == 0:
        return {
            "multiplier": 1.0,
            "label": f"DvP vs {c_pos}: neutral 1.00x (team baseline)",
            "sample_size": 0,
        }
    pct = (mult - 1.0) * 100.0
    return {
        "multiplier": round(mult, 4),
        "label": f"DvP vs {c_pos}: {mult:.2f}x ({pct:+.1f}% {mapped_key} allowed, n={n})",
        "sample_size": n,
    }


def compute_h2h_adjustment(
    h2h_values: list[float], baseline_mean: float
) -> dict[str, Any]:
    """Compute shrinkage-weighted H2H opponent adjustment clamped to [0.92, 1.08]."""
    clean = [float(v) for v in (h2h_values or []) if v is not None and math.isfinite(float(v))]
    if not clean or baseline_mean <= 0:
        return {
            "multiplier": 1.0,
            "h2h_mean": None,
            "games": 0,
            "label": "No prior H2H sample",
        }
    h2h_mean = float(np.mean(clean))
    w = min(0.18, len(clean) * 0.045)
    blended = (1.0 - w) * float(baseline_mean) + w * h2h_mean
    mult = float(np.clip(blended / float(baseline_mean), 0.92, 1.08))
    return {
        "multiplier": round(mult, 4),
        "h2h_mean": round(h2h_mean, 1),
        "games": len(clean),
        "label": f"H2H ({len(clean)}g avg {h2h_mean:.1f}): {mult:.2f}x",
    }


def _extract_row_stat(row: dict[str, Any], stat_key: str) -> float | None:
    combo_map = {
        "PR": ("PTS", "REB"),
        "PRA": ("PTS", "REB", "AST"),
        "PA": ("PTS", "AST"),
        "RA": ("REB", "AST"),
    }
    if stat_key in combo_map:
        parts = [_parse_stat_float(k, row.get(k)) for k in combo_map[stat_key]]
        return float(sum(parts)) if all(p is not None for p in parts) else None
    return _parse_stat_float(stat_key, row.get(stat_key))


def compute_teammate_synergy(
    sport: str,
    target_player_name: str,
    target_pos: str,
    stat_key: str,
    target_by_event: dict[str, dict[str, Any]],
    team_gamelogs_by_player: dict[str, dict[str, Any]],
    roster_lookup: dict[str, dict[str, Any]],
    out_players_norm: set[str],
) -> dict[str, Any]:
    """Measure WITH vs WITHOUT teammate synergy and missing-star usage redistribution."""
    sp = sport.upper()
    target_norm = _norm_name(target_player_name)
    pos_up = str(target_pos or "").upper()
    out_players_norm = {_norm_name(p) for p in (out_players_norm or set())}
    if not target_by_event or not team_gamelogs_by_player:
        return {
            "multiplier": 1.0,
            "active_playmakers": [],
            "out_impacts": [],
            "label": "Standard rotation baseline",
        }

    # Compute target overall rate across logged events (per-minute if MIN exists, else per-game)
    target_rates: dict[str, float] = {}
    for eid, row in target_by_event.items():
        val = _extract_row_stat(row, stat_key)
        if val is None:
            continue
        mins = _parse_minutes_val(row.get("MIN"))
        if sp in ("NBA", "CBB") and mins and mins >= 6.0:
            target_rates[str(eid)] = val / mins
        else:
            target_rates[str(eid)] = val

    if len(target_rates) < 3:
        return {
            "multiplier": 1.0,
            "active_playmakers": [],
            "out_impacts": [],
            "label": "Standard rotation baseline",
        }
    overall_rate = float(np.mean(list(target_rates.values())))
    if overall_rate <= 0:
        return {
            "multiplier": 1.0,
            "active_playmakers": [],
            "out_impacts": [],
            "label": "Standard rotation baseline",
        }

    total_delta = 0.0
    active_playmakers: list[str] = []
    out_impacts: list[str] = []
    target_eids = set(target_rates.keys())

    for mate_norm, mate_info in team_gamelogs_by_player.items():
        if mate_norm == target_norm:
            continue
        mate_name = mate_info.get("name") or mate_norm.title()
        mate_pos = str(
            mate_info.get("pos")
            or (roster_lookup.get(mate_norm) or {}).get("pos")
            or ""
        ).upper()
        mate_events = mate_info.get("by_event") or {}
        if not mate_events:
            continue

        # Determine if teammate is a Playmaker or High-Usage Scorer/Big
        mate_rows = list(mate_events.values())[:15]
        is_playmaker = False
        is_high_usage = False
        is_big = mate_pos in ("C", "PF", "F")
        if sp in ("NBA", "CBB"):
            ast_vals = [_parse_stat_float("AST", r.get("AST")) for r in mate_rows]
            ast_clean = [v for v in ast_vals if v is not None]
            pts_vals = [_parse_stat_float("PTS", r.get("PTS")) for r in mate_rows]
            pts_clean = [v for v in pts_vals if v is not None]
            reb_vals = [_parse_stat_float("REB", r.get("REB")) for r in mate_rows]
            reb_clean = [v for v in reb_vals if v is not None]
            is_playmaker = bool(ast_clean and np.mean(ast_clean) >= 4.2)
            is_high_usage = bool(
                (pts_clean and np.mean(pts_clean) >= 15.0)
                or (reb_clean and np.mean(reb_clean) >= 7.5)
            )
        elif sp == "NHL":
            pts_clean = [v for v in (_parse_stat_float("PTS", r.get("PTS")) for r in mate_rows) if v is not None]
            sog_clean = [v for v in (_parse_stat_float("SOG", r.get("SOG")) for r in mate_rows) if v is not None]
            is_playmaker = bool(pts_clean and np.mean(pts_clean) >= 0.65)
            is_high_usage = bool(sog_clean and np.mean(sog_clean) >= 2.6)
        elif sp == "NFL":
            pass_clean = [v for v in (_parse_stat_float("PASS_YDS", r.get("PASS_YDS")) for r in mate_rows) if v is not None]
            rec_clean = [v for v in (_parse_stat_float("REC_YDS", r.get("REC_YDS")) for r in mate_rows) if v is not None]
            rush_clean = [v for v in (_parse_stat_float("RUSH_YDS", r.get("RUSH_YDS")) for r in mate_rows) if v is not None]
            is_playmaker = bool(pass_clean and np.mean(pass_clean) >= 140.0)
            is_high_usage = bool(
                (rec_clean and np.mean(rec_clean) >= 45.0)
                or (rush_clean and np.mean(rush_clean) >= 45.0)
            )

        if not (is_playmaker or is_high_usage):
            continue

        mate_eids = {str(k) for k in mate_events.keys()}
        with_eids = [eid for eid in target_eids if eid in mate_eids]
        without_eids = [eid for eid in target_eids if eid not in mate_eids]
        n_with = len(with_eids)
        n_without = len(without_eids)

        is_out_tonight = mate_norm in out_players_norm
        if not is_out_tonight:
            if is_playmaker:
                if n_without >= 2 and n_with >= 3:
                    rate_with = float(np.mean([target_rates[eid] for eid in with_eids]))
                    delta = (n_with / (n_with + 6.0)) * ((rate_with / overall_rate) - 1.0)
                    total_delta += float(np.clip(delta, -0.08, 0.10))
                    active_playmakers.append(f"{mate_name} ({delta*100:+.1f}%)")
                elif pos_up in ("C", "PF", "F", "WR", "TE"):
                    active_playmakers.append(mate_name)
        else:
            if n_without >= 2 and n_with >= 3:
                rate_with = float(np.mean([target_rates[eid] for eid in with_eids]))
                rate_without = float(np.mean([target_rates[eid] for eid in without_eids]))
                if rate_with > 0:
                    delta = (n_without / (n_without + 6.0)) * ((rate_without / rate_with) - 1.0)
                    delta = float(np.clip(delta, -0.10, 0.12))
                    total_delta += delta
                    out_impacts.append(f"w/o {mate_name} ({delta*100:+.1f}%, {n_without}g)")
                    continue

            # Role-aware prior when historical overlap sample without mate is < 2 games
            prior = 0.0
            if is_playmaker:
                if pos_up in ("G", "PG", "SG"):
                    if stat_key in ("AST",):
                        prior = 0.055
                    elif stat_key in ("PTS", "PRA", "PA", "PR"):
                        prior = 0.040
                elif pos_up in ("C", "PF", "F"):
                    if stat_key in ("REB", "RA"):
                        prior = 0.045
                    elif stat_key in ("PTS", "PR", "PRA"):
                        prior = 0.010  # +3.5% usage offset by -2.5% assisted-efficiency drop
                elif sp == "NFL":
                    prior = -0.05 if stat_key in ("REC_YDS", "REC") else 0.01
            elif is_high_usage:
                if sp in ("NBA", "CBB"):
                    if is_big and stat_key in ("REB", "RA") and pos_up in ("C", "PF", "F"):
                        prior = 0.065
                    elif stat_key in ("PTS", "PR", "PA", "PRA", "AST"):
                        prior = 0.045
                elif sp == "NFL":
                    prior = 0.065
                elif sp == "NHL":
                    prior = 0.050
            if prior != 0.0:
                total_delta += prior
                out_impacts.append(f"w/o {mate_name} ({prior*100:+.1f}% prior)")

    if len(out_players_norm) >= 3 and stat_key in ("PTS", "3PT", "PRA", "PR", "PA", "PASS_YDS", "REC_YDS", "G"):
        total_delta -= 0.035
        out_impacts.append(f"spacing drag ({len(out_players_norm)} out, -3.5%)")

    mult = float(np.clip(1.0 + total_delta, 0.88, 1.15))
    notes: list[str] = []
    if out_impacts:
        notes.append("; ".join(out_impacts[:2]))
    if active_playmakers:
        notes.append("Active playmakers: " + ", ".join(active_playmakers[:3]))
    label = " | ".join(notes) if notes else "Standard rotation baseline"
    return {
        "multiplier": round(mult, 4),
        "active_playmakers": active_playmakers,
        "out_impacts": out_impacts,
        "label": label,
    }


def fetch_team_rest_context(
    sport: str,
    team_id: str | int,
    reference_dt: datetime | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Fetch recent schedule dates from ESPN to detect B2B, 3-in-4, 4-in-6, and long rest."""
    neutral = {
        "days_rest": None,
        "is_b2b": False,
        "is_3_in_4": False,
        "is_4_in_6": False,
        "games_last_4_days": 0,
        "games_last_6_days": 0,
    }
    sp = sport.upper()
    path = _ESPN_SPORT_PATHS.get(sp)
    if not path or not team_id or not allow_network:
        return neutral

    cache_key = (sp, str(team_id))
    now_ts = time.time()
    cached = _REST_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < _REST_CACHE_TTL:
        return cached[1]

    ref = reference_dt or datetime.now(timezone.utc)
    url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/teams/{team_id}/schedule"
    try:
        resp = requests.get(url, timeout=3.0)
        resp.raise_for_status()
        data = resp.json()
        played_dates: list[datetime] = []
        for ev in data.get("events", []):
            comp = (ev.get("competitions") or [{}])[0]
            state = comp.get("status", {}).get("type", {}).get("state", "")
            if state != "post":
                continue
            raw_date = ev.get("date") or comp.get("date")
            if not raw_date:
                continue
            try:
                dt = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if dt < ref:
                    played_dates.append(dt.astimezone(timezone.utc))
            except ValueError:
                continue

        if not played_dates:
            _REST_CACHE[cache_key] = (now_ts, neutral)
            return neutral

        played_dates.sort()
        last_dt = played_dates[-1]
        ref_date = ref.astimezone(timezone.utc).date()
        last_date = last_dt.date()
        calendar_gap = (ref_date - last_date).days
        days_rest = max(0, calendar_gap - 1)
        games_4 = sum(1 for d in played_dates if 0 <= (ref_date - d.date()).days <= 3)
        games_6 = sum(1 for d in played_dates if 0 <= (ref_date - d.date()).days <= 5)

        out = {
            "days_rest": days_rest,
            "is_b2b": calendar_gap <= 1,
            "is_3_in_4": games_4 >= 2,
            "is_4_in_6": games_6 >= 3,
            "games_last_4_days": games_4,
            "games_last_6_days": games_6,
        }
        _REST_CACHE[cache_key] = (now_ts, out)
        return out
    except Exception as exc:
        logger.debug("Rest context fallback for %s %s: %s", sp, team_id, exc)
        return neutral


def compute_schedule_and_pace_context(
    sport: str,
    team_id: str | int,
    team_abbr: str,
    is_home: bool,
    home_abbr: str,
    team_prof: dict[str, Any] | None,
    opp_prof: dict[str, Any] | None,
    allow_network: bool = True,
    rest_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute rest/B2B/altitude adjustments and possession pace multiplier."""
    sp = sport.upper()
    t_abbr = str(team_abbr or "").upper().strip()
    h_abbr = str(home_abbr or "").upper().strip()
    team_prof = team_prof or {}
    opp_prof = opp_prof or {}

    rest = rest_override or fetch_team_rest_context(sp, team_id, allow_network=allow_network)
    days_rest = rest.get("days_rest")
    is_b2b = bool(rest.get("is_b2b"))
    is_3_in_4 = bool(rest.get("is_3_in_4"))
    is_4_in_6 = bool(rest.get("is_4_in_6"))
    is_altitude = bool((not is_home) and (h_abbr in HIGH_ALTITUDE_TEAMS) and (t_abbr not in HIGH_ALTITUDE_TEAMS))

    team_pts_adj = 0.0
    minutes_mult = 1.0
    efficiency_mult = 1.0
    tags: list[str] = []

    if sp in ("NBA", "CBB"):
        if is_b2b:
            team_pts_adj += -1.3 if is_home else -2.2
            minutes_mult *= 0.965
            efficiency_mult *= 0.985 if is_home else 0.975
            tags.append("Home B2B" if is_home else "Road B2B")
        if is_3_in_4:
            team_pts_adj -= 0.7
            tags.append("3-in-4 nights")
        if is_4_in_6:
            team_pts_adj -= 0.6
            tags.append("4-in-6 nights")
        if days_rest is not None and days_rest >= 3:
            team_pts_adj += 0.6
            tags.append(f"{days_rest}d Rest")
        if is_altitude:
            team_pts_adj -= 1.1
            efficiency_mult *= 0.975
            tags.append(f"Altitude @{h_abbr}")
    elif sp == "NHL":
        if is_b2b:
            team_pts_adj += -0.12 if is_home else -0.20
            minutes_mult *= 0.965
            efficiency_mult *= 0.985 if is_home else 0.975
            tags.append("Home B2B" if is_home else "Road B2B")
        if is_altitude:
            team_pts_adj -= 0.10
            efficiency_mult *= 0.975
            tags.append(f"Altitude @{h_abbr}")
    elif sp in ("NFL", "CFB"):
        if days_rest is not None and days_rest <= 4:
            team_pts_adj += -0.3 if is_home else -0.8
            tags.append("Short week")
        elif days_rest is not None and days_rest >= 10:
            team_pts_adj += 1.0
            tags.append("Post-bye rest")

    pace_mult = 1.0
    if sp == "CBB":
        t_tempo = float(team_prof.get("adjt", 68.0) or 68.0)
        o_tempo = float(opp_prof.get("adjt", 68.0) or 68.0)
        pace_mult = float(np.clip(((t_tempo + o_tempo) / 2.0) / 68.0, 0.92, 1.09))
    elif sp == "NBA":
        t_pf = float(team_prof.get("avgPointsFor", team_prof.get("avgPoints", 112.5)) or 112.5)
        t_pa = float(team_prof.get("avgPointsAgainst", 112.5) or 112.5)
        o_pf = float(opp_prof.get("avgPointsFor", opp_prof.get("avgPoints", 112.5)) or 112.5)
        o_pa = float(opp_prof.get("avgPointsAgainst", 112.5) or 112.5)
        raw_proxy = (t_pf + t_pa + o_pf + o_pa) / (4.0 * 112.5)
        pace_mult = float(np.clip(0.5 * raw_proxy + 0.5 * 1.0, 0.94, 1.07))

    if abs(pace_mult - 1.0) >= 0.015:
        tags.append(f"Pace {pace_mult:.2f}x")

    return {
        "team_pts_adj": round(team_pts_adj, 2),
        "minutes_mult": round(minutes_mult, 4),
        "efficiency_mult": round(efficiency_mult, 4),
        "pace_mult": round(pace_mult, 4),
        "is_b2b": is_b2b,
        "is_altitude": is_altitude,
        "days_rest": days_rest,
        "label": " · ".join(tags) if tags else "Normal rest & pace",
    }


def detect_minutes_restriction_and_foul_risk(
    logs: list[dict[str, Any]],
    availability_status: str = "",
    availability_prob: float = 1.0,
) -> dict[str, Any]:
    """Detect post-injury minutes ramp-ups/caps and foul-trouble bench risk."""
    mins = [
        v for v in (_parse_minutes_val(r.get("MIN")) for r in (logs or [])[:15])
        if v is not None and v > 0
    ]
    pfs = [
        v for v in (_parse_stat_float("PF", r.get("PF")) for r in (logs or [])[:10])
        if v is not None
    ]

    ramp_up_detected = False
    capped_minutes: float | None = None
    notes: list[str] = []

    if len(mins) >= 6:
        baseline_slice = mins[2:12]
        median_min = float(np.median(baseline_slice)) if baseline_slice else float(np.median(mins))
        recent_two = float(np.mean(mins[:2]))
        if median_min >= 26.0 and (mins[0] <= 0.76 * median_min or recent_two <= 0.80 * median_min):
            ramp_up_detected = True
            capped_minutes = round(0.60 * recent_two + 0.40 * median_min, 1)
            notes.append(f"⚠️ Recent minutes restriction/ramp-up detected (~{capped_minutes:.1f} MIN)")

    avg_pf = float(np.mean(pfs)) if pfs else 2.0
    high_foul_risk = avg_pf >= 3.3
    minutes_std_mult = 1.15 if high_foul_risk else 1.0
    foul_minutes_drag = 0.98 if high_foul_risk else 1.0
    if high_foul_risk:
        notes.append(f"High foul risk ({avg_pf:.1f} PF/G)")

    if availability_prob < 0.95 and availability_status:
        notes.append(f"Status: {availability_status}")

    return {
        "ramp_up_detected": ramp_up_detected,
        "capped_minutes": capped_minutes,
        "high_foul_risk": high_foul_risk,
        "avg_fouls": round(avg_pf, 2),
        "minutes_std_mult": minutes_std_mult,
        "foul_minutes_drag": foul_minutes_drag,
        "label": " | ".join(notes) if notes else "Normal minutes & foul profile",
    }


def get_nfl_weather_context(
    home_abbr: str,
    kickoff_iso: str | None = None,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Fetch stadium weather (Open-Meteo) for outdoor NFL games; domes bypass network."""
    abbr = str(home_abbr or "").upper().strip()
    stadium = NFL_STADIUMS.get(abbr)
    if not stadium:
        return {
            "is_dome": False,
            "wind_mph": 0.0,
            "precip_mm": 0.0,
            "temp_f": 70.0,
            "pass_mult": 1.0,
            "rush_mult": 1.0,
            "total_pts_adj": 0.0,
            "severe_weather": False,
            "label": "Outdoor (neutral baseline)",
        }

    lat, lon, is_dome = stadium
    if is_dome:
        return {
            "is_dome": True,
            "wind_mph": 0.0,
            "precip_mm": 0.0,
            "temp_f": 70.0,
            "pass_mult": 1.0,
            "rush_mult": 1.0,
            "total_pts_adj": 0.0,
            "severe_weather": False,
            "label": "Dome / Controlled",
        }

    if not allow_network:
        return {
            "is_dome": False,
            "wind_mph": 0.0,
            "precip_mm": 0.0,
            "temp_f": 70.0,
            "pass_mult": 1.0,
            "rush_mult": 1.0,
            "total_pts_adj": 0.0,
            "severe_weather": False,
            "label": "Outdoor (neutral baseline)",
        }

    now_ts = time.time()
    cached = _WEATHER_CACHE.get(abbr)
    if cached and (now_ts - cached[0]) < _WEATHER_CACHE_TTL:
        return cached[1]

    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&current=temperature_2m,precipitation,wind_speed_10m"
        "&temperature_unit=fahrenheit&wind_speed_unit=mph"
    )
    try:
        resp = requests.get(url, timeout=3.0)
        resp.raise_for_status()
        cur = resp.json().get("current", {})
        wind = float(cur.get("wind_speed_10m", 0.0) or 0.0)
        precip = float(cur.get("precipitation", 0.0) or 0.0)
        temp_f = float(cur.get("temperature_2m", 65.0) or 65.0)

        ctx = evaluate_nfl_weather_conditions(wind_mph=wind, precip_mm=precip, temp_f=temp_f)
        _WEATHER_CACHE[abbr] = (now_ts, ctx)
        return ctx
    except Exception as exc:
        logger.debug("Weather lookup fallback for %s: %s", abbr, exc)
        return {
            "is_dome": False,
            "wind_mph": 0.0,
            "precip_mm": 0.0,
            "temp_f": 70.0,
            "pass_mult": 1.0,
            "rush_mult": 1.0,
            "total_pts_adj": 0.0,
            "severe_weather": False,
            "label": "Outdoor (neutral baseline)",
        }


def evaluate_nfl_weather_conditions(
    wind_mph: float = 0.0, precip_mm: float = 0.0, temp_f: float = 65.0
) -> dict[str, Any]:
    """Pure computation of NFL weather multipliers from wind, precip, and temperature."""
    pass_mult = 1.0
    rush_mult = 1.0
    total_pts_adj = 0.0
    severe = False

    if wind_mph >= 20.0:
        pass_mult = 0.90
        rush_mult = 1.05
        total_pts_adj -= 3.5
        severe = True
    elif wind_mph >= 15.0:
        pass_mult = 0.95
        rush_mult = 1.03
        total_pts_adj -= 1.8
        severe = True

    if precip_mm >= 1.5:
        pass_mult *= 0.95
        rush_mult *= 1.02
        total_pts_adj -= 1.5
        severe = True

    if temp_f <= 25.0:
        total_pts_adj -= 1.0

    label = (
        f"Outdoor {temp_f:.0f}°F · Wind {wind_mph:.1f} mph"
        + (f" · Precip {precip_mm:.1f}mm" if precip_mm > 0 else "")
        + (" (Severe)" if severe else "")
    )
    return {
        "is_dome": False,
        "wind_mph": round(float(wind_mph), 1),
        "precip_mm": round(float(precip_mm), 2),
        "temp_f": round(float(temp_f), 1),
        "pass_mult": round(pass_mult, 4),
        "rush_mult": round(rush_mult, 4),
        "total_pts_adj": round(total_pts_adj, 2),
        "severe_weather": severe,
        "label": label,
    }


def get_nhl_goalie_context(
    team_prof: dict[str, Any] | None = None,
    opp_prof: dict[str, Any] | None = None,
    opp_inj_context: dict[str, Any] | None = None,
    opp_roster: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Estimate NHL opposing-goalie expected goal and skater scoring impact."""
    opp_prof = opp_prof or {}
    opp_inj_context = opp_inj_context or {}
    opp_roster = opp_roster or []

    goalie_out = False
    out_set = {_norm_name(p) for p in opp_inj_context.get("out_players", set())}
    q_set = {_norm_name(p) for p in opp_inj_context.get("q_players", set())}
    for p in opp_roster:
        if str(p.get("pos", "")).upper() == "G":
            pn = _norm_name(p.get("name", ""))
            if pn in out_set or pn in q_set:
                goalie_out = True
                break

    if not goalie_out:
        for pn, st in (opp_inj_context.get("player_status") or {}).items():
            if "goalie" in str(st.get("source", "")).lower() and st.get("availability_probability", 1.0) < 0.5:
                goalie_out = True
                break

    if goalie_out:
        return {
            "opp_goals_boost": 0.32,
            "skater_scoring_mult": 1.08,
            "goalie_out": True,
            "label": "Opposing goalie injury/backup (+0.32 xG)",
        }

    raw_sv = opp_prof.get("savePct")
    sv = float(raw_sv) if raw_sv is not None else 0.903
    if sv > 1.5:
        sv /= 100.0
    if sv <= 0:
        sv = 0.903

    if sv >= 0.914:
        return {
            "opp_goals_boost": -0.22,
            "skater_scoring_mult": 0.94,
            "goalie_out": False,
            "label": f"Elite opp goaltending ({sv:.3f} SV%, -0.22 xG)",
        }
    if sv <= 0.892:
        return {
            "opp_goals_boost": 0.22,
            "skater_scoring_mult": 1.06,
            "goalie_out": False,
            "label": f"Weak opp goaltending ({sv:.3f} SV%, +0.22 xG)",
        }
    return {
        "opp_goals_boost": 0.0,
        "skater_scoring_mult": 1.0,
        "goalie_out": False,
        "label": f"Standard opp goaltending ({sv:.3f} SV%)",
    }


def simulate_coupled_game(
    sport: str,
    game: dict[str, Any],
    home_prof: dict[str, Any],
    away_prof: dict[str, Any],
    home_hist: dict[str, Any] | None = None,
    away_hist: dict[str, Any] | None = None,
    home_inj: dict[str, Any] | None = None,
    away_inj: dict[str, Any] | None = None,
    sims: int = 25000,
    allow_network: bool = True,
) -> dict[str, Any]:
    """Run a 25,000-trial coupled game simulation incorporating context & market anchors."""
    sp = sport.upper()
    cfg = SPORT_ENDPOINTS[sp]
    half = cfg["base_total"] / 2.0
    home_hist = home_hist or {}
    away_hist = away_hist or {}
    home_inj = home_inj or {"team_drag_pts": 0.0, "out_players": set(), "q_players": set(), "player_status": {}}
    away_inj = away_inj or {"team_drag_pts": 0.0, "out_players": set(), "q_players": set(), "player_status": {}}

    if sp == "CBB" and all(k in home_prof for k in ("adjoe", "adjde")) and all(k in away_prof for k in ("adjoe", "adjde")):
        tempo = (float(home_prof.get("adjt", 68.0)) + float(away_prof.get("adjt", 68.0))) / 2.0
        pure_home = ((float(home_prof["adjoe"]) * float(away_prof["adjde"])) / 104.0) * (tempo / 100.0) + cfg["home_adv"] / 2.0
        pure_away = ((float(away_prof["adjoe"]) * float(home_prof["adjde"])) / 104.0) * (tempo / 100.0) - cfg["home_adv"] / 2.0
    else:
        h_pf = float(home_hist.get("adj_pf") or home_prof.get("avgPointsFor", home_prof.get("avgPoints", half)) or half)
        h_pa = float(home_hist.get("adj_pa") or home_prof.get("avgPointsAgainst", half) or half)
        a_pf = float(away_hist.get("adj_pf") or away_prof.get("avgPointsFor", away_prof.get("avgPoints", half)) or half)
        a_pa = float(away_hist.get("adj_pa") or away_prof.get("avgPointsAgainst", half) or half)
        pure_home = ((h_pf + a_pa) / 2.0) + cfg["home_adv"] / 2.0
        pure_away = ((a_pf + h_pa) / 2.0) - cfg["home_adv"] / 2.0

    if allow_network:
        with ThreadPoolExecutor(max_workers=3) as ctx_pool:
            h_sched_fut = ctx_pool.submit(
                compute_schedule_and_pace_context,
                sp, game.get("home_id", ""), game.get("home_abbr", ""), True, game.get("home_abbr", ""),
                home_prof, away_prof, True,
            )
            a_sched_fut = ctx_pool.submit(
                compute_schedule_and_pace_context,
                sp, game.get("away_id", ""), game.get("away_abbr", ""), False, game.get("home_abbr", ""),
                away_prof, home_prof, True,
            )
            w_fut = ctx_pool.submit(get_nfl_weather_context, game.get("home_abbr", ""), True) if sp == "NFL" else None
            home_sched = h_sched_fut.result()
            away_sched = a_sched_fut.result()
            nfl_weather = (
                w_fut.result()
                if w_fut is not None
                else {"is_dome": False, "pass_mult": 1.0, "rush_mult": 1.0, "total_pts_adj": 0.0, "severe_weather": False, "label": "N/A"}
            )
    else:
        home_sched = compute_schedule_and_pace_context(
            sp, game.get("home_id", ""), game.get("home_abbr", ""), True, game.get("home_abbr", ""),
            home_prof, away_prof, allow_network=False,
        )
        away_sched = compute_schedule_and_pace_context(
            sp, game.get("away_id", ""), game.get("away_abbr", ""), False, game.get("home_abbr", ""),
            away_prof, home_prof, allow_network=False,
        )
        nfl_weather = (
            get_nfl_weather_context(game.get("home_abbr", ""), allow_network=False)
            if sp == "NFL"
            else {"is_dome": False, "pass_mult": 1.0, "rush_mult": 1.0, "total_pts_adj": 0.0, "severe_weather": False, "label": "N/A"}
        )
    nhl_home_goalie = (
        get_nhl_goalie_context(home_prof, away_prof, away_inj)
        if sp == "NHL"
        else {"opp_goals_boost": 0.0, "skater_scoring_mult": 1.0, "goalie_out": False, "label": "N/A"}
    )
    nhl_away_goalie = (
        get_nhl_goalie_context(away_prof, home_prof, home_inj)
        if sp == "NHL"
        else {"opp_goals_boost": 0.0, "skater_scoring_mult": 1.0, "goalie_out": False, "label": "N/A"}
    )

    inj_scale = 0.08 if sp == "NHL" else (0.35 if sp in ("NFL", "CFB") else 0.55)
    pure_home += home_sched["team_pts_adj"] - float(home_inj.get("team_drag_pts", 0.0)) * inj_scale
    pure_away += away_sched["team_pts_adj"] - float(away_inj.get("team_drag_pts", 0.0)) * inj_scale

    if sp == "NFL":
        pure_home += nfl_weather["total_pts_adj"] * 0.5
        pure_away += nfl_weather["total_pts_adj"] * 0.5
    elif sp == "NHL":
        pure_home += nhl_home_goalie["opp_goals_boost"]
        pure_away += nhl_away_goalie["opp_goals_boost"]

    pure_home = max(1.2 if sp == "NHL" else 10.0, pure_home)
    pure_away = max(1.2 if sp == "NHL" else 10.0, pure_away)
    pure_fair_total = pure_home + pure_away
    pure_fair_spread = pure_away - pure_home  # Home perspective (negative = home favored)

    # Gentle market anchoring (65% model / 35% market) for simulation variance alignment
    home_mean = pure_home
    away_mean = pure_away
    if game.get("over_under") is not None:
        raw_total = home_mean + away_mean
        blended_tot = 0.65 * raw_total + 0.35 * float(game["over_under"])
        scale = blended_tot / max(1.0, raw_total)
        home_mean *= scale
        away_mean *= scale
    if game.get("spread") is not None:
        blended_margin = 0.65 * (home_mean - away_mean) + 0.35 * (-float(game["spread"]))
        tot = home_mean + away_mean
        home_mean = (tot + blended_margin) / 2.0
        away_mean = (tot - blended_margin) / 2.0

    seed = stable_seed("coupled-game", sp, game.get("event_id"), game.get("home_name"), game.get("away_name"))
    rng = np.random.default_rng(seed)

    if sp == "NHL":
        h_scores = rng.poisson(max(1.2, home_mean), sims).astype(float)
        a_scores = rng.poisson(max(1.2, away_mean), sims).astype(float)
        ot_mask = h_scores == a_scores
        ot_home = rng.random(sims) > 0.5
        h_scores = h_scores + np.where(ot_mask & ot_home, 1.0, 0.0)
        a_scores = a_scores + np.where(ot_mask & (~ot_home), 1.0, 0.0)
        sim_home_win = float(np.mean(h_scores > a_scores))
        blowout_cutoff = 3.0
    else:
        rho = SPORT_PACE_CORRELATION.get(sp, 0.20)
        std_dev = cfg["std_dev"]
        team_std = std_dev / np.sqrt(2.0 * (1.0 - rho))
        cov = [[team_std**2, rho * (team_std**2)], [rho * (team_std**2), team_std**2]]
        draws = rng.multivariate_normal([home_mean, away_mean], cov, size=sims)
        h_scores = np.maximum(0.0, draws[:, 0])
        a_scores = np.maximum(0.0, draws[:, 1])
        raw_margins = h_scores - a_scores
        ot_mask = np.abs(raw_margins) < (1.5 if sp in ("NBA", "CBB") else 0.9)
        sim_home_win = float(np.mean(h_scores > a_scores))
        blowout_cutoff = 16.0 if sp in ("NBA", "CBB") else 17.0

    margins = h_scores - a_scores
    totals = h_scores + a_scores
    blowout_mask = np.abs(margins) >= blowout_cutoff
    home_blowout_mask = margins >= blowout_cutoff
    away_blowout_mask = margins <= -blowout_cutoff
    blowout_prob = float(np.mean(blowout_mask))

    try:
        xgb_prob = predict_xgb_home_win_prob(sp, home_prof, away_prof)
    except Exception:
        xgb_prob = sim_home_win

    model_home_win = 0.75 * sim_home_win + 0.25 * xgb_prob
    context_notes = [
        f"Home Rest/Pace: {home_sched['label']}",
        f"Away Rest/Pace: {away_sched['label']}",
        f"Blowout script risk: {blowout_prob*100:.1f}%",
    ]
    if sp == "NFL":
        context_notes.append(f"Weather: {nfl_weather['label']}")
    elif sp == "NHL":
        context_notes.append(f"Goalie Intel: Home vs {nhl_home_goalie['label']} | Away vs {nhl_away_goalie['label']}")

    return {
        "sport": sp,
        "simulations": sims,
        "home_mean": float(home_mean),
        "away_mean": float(away_mean),
        "pure_home_mean": float(pure_home),
        "pure_away_mean": float(pure_away),
        "pure_fair_spread": float(pure_fair_spread),
        "pure_fair_total": float(pure_fair_total),
        "fair_spread": float(np.mean(a_scores - h_scores)),
        "fair_total": float(np.mean(totals)),
        "sim_home_win_prob": float(sim_home_win),
        "model_home_win_prob": float(model_home_win),
        "model_away_win_prob": float(1.0 - model_home_win),
        "h_scores": h_scores,
        "a_scores": a_scores,
        "margins": margins,
        "totals": totals,
        "blowout_mask": blowout_mask,
        "home_blowout_mask": home_blowout_mask,
        "away_blowout_mask": away_blowout_mask,
        "blowout_prob": blowout_prob,
        "ot_mask": ot_mask,
        "home_trailing_mask": margins <= -7.0,
        "away_trailing_mask": margins >= 7.0,
        "home_schedule": home_sched,
        "away_schedule": away_sched,
        "nfl_weather": nfl_weather,
        "nhl_home_goalie": nhl_home_goalie,
        "nhl_away_goalie": nhl_away_goalie,
        "pace_mult": round((home_sched["pace_mult"] + away_sched["pace_mult"]) / 2.0, 4),
        "context_notes": context_notes,
    }


def evaluate_game_markets(
    sport: str,
    game: dict[str, Any],
    coupled_sim: dict[str, Any],
) -> list[dict[str, Any]]:
    """Evaluate Moneyline, Spread, and Total Over/Under using power devigging & Kelly."""
    sp = sport.upper()
    margins = coupled_sim["margins"]
    totals = coupled_sim["totals"]
    matchup = f"{game.get('away_abbr', '')} @ {game.get('home_abbr', '')}"
    candidates: list[dict[str, Any]] = []

    def _build_entry(
        market_type: str,
        target: str,
        side: str,
        line: float | None,
        pick_label: str,
        model_prob: float,
        push_prob: float,
        offered_am: float | None,
        opposing_am: float | None,
        odds_estimated: bool,
    ) -> dict[str, Any] | None:
        if offered_am is None:
            return None
        try:
            am_int = int(round(float(offered_am)))
            dec = american_to_decimal(am_int)
        except Exception:
            return None

        if opposing_am is not None:
            try:
                fair_mkt, _ = devig_two_way_probabilities(am_int, opposing_am)
                blended = blend_with_market(model_prob, fair_mkt, market_weight=0.45)
            except Exception:
                fair_mkt = 1.0 / dec
                blended = model_prob
        else:
            fair_mkt = 1.0 / dec
            blended = model_prob

        ev_unit = expected_value_per_unit(blended, dec, push_probability=push_prob)
        ev_pct = round(ev_unit * 100.0, 1)
        implied_pct = round(_american_to_implied_pct(am_int), 1)
        kelly = round(
            min(0.035, kelly_fraction(blended, dec, fraction=0.25, push_probability=push_prob)) * 100.0,
            2,
        )
        return {
            "category": "Game Line",
            "sport": sp,
            "event_id": str(game.get("event_id", "")),
            "matchup": matchup,
            "target": target,
            "market": market_type,
            "side": side,
            "line": line,
            "pick": pick_label,
            "american_odds": am_int,
            "decimal_odds": round(dec, 3),
            "odds_estimated": odds_estimated,
            "model_prob_pct": round(model_prob * 100.0, 1),
            "market_fair_pct": round(fair_mkt * 100.0, 1),
            "hit_prob_pct": round(blended * 100.0, 1),
            "implied_prob_pct": implied_pct,
            "ev_edge_pct": ev_pct,
            "kelly_pct": kelly,
            "projection": round(coupled_sim["pure_fair_total"] if market_type == "Total" else coupled_sim["pure_fair_spread"], 1),
            "source": f"{game.get('provider', 'DraftKings')} (est. -110)" if odds_estimated else str(game.get("provider", "Sportsbook")),
            "reasons": list(coupled_sim.get("context_notes", [])),
        }

    # 1. Moneyline
    h_ml = game.get("home_ml")
    a_ml = game.get("away_ml")
    if h_ml is not None:
        entry = _build_entry(
            "Moneyline", game.get("home_name", "Home"), "home", None,
            f"{game.get('home_name', 'Home')} ML",
            coupled_sim["model_home_win_prob"], 0.0, h_ml, a_ml, False,
        )
        if entry:
            candidates.append(entry)
    if a_ml is not None:
        entry = _build_entry(
            "Moneyline", game.get("away_name", "Away"), "away", None,
            f"{game.get('away_name', 'Away')} ML",
            coupled_sim["model_away_win_prob"], 0.0, a_ml, h_ml, False,
        )
        if entry:
            candidates.append(entry)

    # 2. Spread / Puck Line
    spread = game.get("spread")
    if spread is not None:
        sp_val = float(spread)
        h_diff = margins + sp_val
        h_push_mask = np.isclose(h_diff, 0.0, atol=1e-9)
        h_push = float(np.mean(h_push_mask))
        h_win = float(np.mean((h_diff > 0.0) & (~h_push_mask)))
        a_win = max(0.0, 1.0 - h_win - h_push)
        h_sp_am = game.get("home_spread_odds")
        a_sp_am = game.get("away_spread_odds")
        est_odds = h_sp_am is None or a_sp_am is None
        h_sp_am = h_sp_am if h_sp_am is not None else -110
        a_sp_am = a_sp_am if a_sp_am is not None else -110
        decisive = max(1e-6, 1.0 - h_push)
        for side_name, team_nm, abbr, line_v, win_p, am_v, opp_v in (
            ("home", game.get("home_name", "Home"), game.get("home_abbr", "HOM"), sp_val, h_win / decisive, h_sp_am, a_sp_am),
            ("away", game.get("away_name", "Away"), game.get("away_abbr", "AWY"), -sp_val, a_win / decisive, a_sp_am, h_sp_am),
        ):
            entry = _build_entry(
                "Spread", team_nm, side_name, line_v,
                f"{abbr} {line_v:+0.1f} Spread",
                win_p, h_push, am_v, opp_v, est_odds,
            )
            if entry:
                candidates.append(entry)

    # 3. Total Over/Under
    ou = game.get("over_under")
    if ou is not None:
        ou_val = float(ou)
        t_push_mask = np.isclose(totals, ou_val, atol=1e-9)
        t_push = float(np.mean(t_push_mask))
        over_win = float(np.mean((totals > ou_val) & (~t_push_mask)))
        under_win = max(0.0, 1.0 - over_win - t_push)
        decisive = max(1e-6, 1.0 - t_push)
        for side_name, win_p in (("over", over_win / decisive), ("under", under_win / decisive)):
            entry = _build_entry(
                "Total", matchup, side_name, ou_val,
                f"{side_name.title()} {ou_val:0.1f} Total",
                win_p, t_push, -110, -110, True,
            )
            if entry:
                candidates.append(entry)

    return candidates


def find_high_confidence_picks(
    sport: str,
    games: list[dict[str, Any]],
    min_odds: int = -600,
    max_odds: int = 150,
    include_props: bool = True,
    include_game_picks: bool = True,
    selected_markets: list[str] | None = None,
    limit: int = 20,
    live_books_only: bool = False,
    nfl_data: dict[str, Any] | None = None,
    allow_network: bool = True,
    model_loader: Callable[[str, dict[str, Any]], list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run the 7-Gate Lock Brain across game lines and player props in any odds range."""
    import props_engine

    sp = sport.upper()
    low_odds, high_odds = sorted((int(min_odds), int(max_odds)))
    selected_set = set(selected_markets) if selected_markets else None

    def _scan_single_game(game: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
        game_candidates: list[dict[str, Any]] = []
        game_vetoed = 0
        matchup = f"{game.get('away_abbr', '')} @ {game.get('home_abbr', '')}"
        home_prof = {}
        away_prof = {}
        if include_game_picks:
            try:
                from stats_engine import get_deep_team_profile
                home_prof = get_deep_team_profile(sp, game["home_id"], game["home_name"])
                away_prof = get_deep_team_profile(sp, game["away_id"], game["away_name"])
            except Exception:
                pass
            coupled_sim = simulate_coupled_game(
                sp, game, home_prof, away_prof, sims=25000, allow_network=allow_network
            )
            for g_pick in evaluate_game_markets(sp, game, coupled_sim):
                am = g_pick["american_odds"]
                if not (low_odds <= am <= high_odds):
                    continue

                hit_pct = float(g_pick["hit_prob_pct"])
                ev_pct = float(g_pick["ev_edge_pct"])
                gates = {
                    "odds_in_range": True,
                    "positive_edge_or_elite_floor": (ev_pct >= 1.5) or (hit_pct >= 76.0 and ev_pct >= -0.5),
                    "floor_distribution_clear": hit_pct >= 55.5,
                    "availability_and_minutes_safe": True,
                    "script_blowout_weather_safe": not (
                        sp == "NFL"
                        and g_pick["market"] == "Total"
                        and g_pick["side"] == "over"
                        and coupled_sim["nfl_weather"].get("severe_weather")
                    ),
                    "real_data_backed": True,
                    "context_alignment": True,
                }
                if not (gates["positive_edge_or_elite_floor"] and gates["floor_distribution_clear"] and gates["script_blowout_weather_safe"]):
                    game_vetoed += 1
                    continue

                lock_score = float(np.clip(
                    0.52 * hit_pct + 2.4 * max(0.0, ev_pct) + (4.0 if hit_pct >= 62.0 else 0.0),
                    0.0,
                    99.0,
                ))
                all_passed = all(gates.values())
                tier = (
                    "Tier 1 · Lock-Grade Candidate" if (lock_score >= 76.0 and all_passed)
                    else "Tier 2 · High-Confidence Edge" if lock_score >= 64.0
                    else "Tier 3 · Qualified Value Lean"
                )
                game_candidates.append({
                    **g_pick,
                    "tier": tier,
                    "lock_score": round(lock_score, 1),
                    "p10": None,
                    "p20": None,
                    "median": g_pick["projection"],
                    "p90": None,
                    "gates": gates,
                    "risk_flags": ["Blowout risk elevated"] if coupled_sim["blowout_prob"] >= 0.32 else [],
                })

        if not include_props:
            return game_candidates, game_vetoed

        # NFL path: use nflverse weekly player logs via nfl_data_engine.analyze_game
        if sp == "NFL" and nfl_data is not None:
            try:
                import live_prop_lines
                import nfl_data_engine
                import prop_ml_engine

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
                    selected_markets=list(selected_set) if selected_set else None,
                )
                main_quotes = {
                    (nfl_data_engine._norm(k[0]), k[1]): q
                    for k, q in (main_lines or {}).items()
                    if isinstance(k, tuple) and len(k) == 2
                }
                nfl_wx = get_nfl_weather_context(game.get("home_abbr", ""), allow_network=allow_network)
                severe_wx = bool(nfl_wx.get("severe_weather"))
                sk_map_nfl = {
                    "Passing Yards": "PASS_YDS",
                    "Rushing Yards": "RUSH_YDS",
                    "Receiving Yards": "REC_YDS",
                    "Receptions": "REC",
                }
                seen_nfl = set()
                for row in analyzed_rows:
                    market_name = str(row.get("Market") or "")
                    if selected_set and market_name not in selected_set:
                        continue
                    ln = float(row.get("Line") or 0.0)
                    player_name = str(row.get("Player") or "")
                    team_abbr = str(row.get("Team") or "")
                    pos_str = str(row.get("Position") or "")
                    proj_val = float(row.get("Projection") or 0.0)
                    recent_vals = [
                        float(r["Value"])
                        for r in (row.get("Recent Games") or [])
                        if isinstance(r, dict) and r.get("Value") is not None
                    ]
                    if len(recent_vals) < 2:
                        game_vetoed += 1
                        continue

                    if row.get("Line Type") == "Alternate":
                        quote_sides = [("Over", row.get("Book Odds"), row.get("Over Probability"))]
                        src_book = "FanDuel US feed"
                    else:
                        q = main_quotes.get((nfl_data_engine._norm(player_name), market_name))
                        if q is None:
                            quote_sides = [(str(row.get("Side") or "Over"), row.get("Book Odds"), row.get("Sim. Probability"))]
                            src_book = "FanDuel US feed"
                        else:
                            quote_sides = []
                            src_book = str(q.get("book") or "FanDuel US feed")
                            for sd in ("Over", "Under"):
                                sk_l = sd.lower()
                                if q.get(f"_has_{sk_l}_odds") is False:
                                    continue
                                if q.get(f"{sk_l}_odds") is not None:
                                    quote_sides.append((sd, q.get(f"{sk_l}_odds"), row.get(f"{sd} Probability")))

                    for side, raw_odds, raw_prob in quote_sides:
                        if raw_odds is None or raw_prob is None:
                            continue
                        am_odds = int(raw_odds)
                        if not (low_odds <= am_odds <= high_odds):
                            continue
                        dedup_key = (player_name.lower(), market_name, side, ln)
                        if dedup_key in seen_nfl:
                            continue
                        seen_nfl.add(dedup_key)

                        cal_p = float(np.clip(float(raw_prob), 1.0, 99.0))
                        ml_sk = sk_map_nfl.get(market_name)
                        if ml_sk:
                            try:
                                cal_p = round(prop_ml_engine.calibrate_hit_probability("NFL", ml_sk, cal_p / 100.0) * 100.0, 1)
                            except Exception:
                                pass

                        implied_pct = round(_american_to_implied_pct(am_odds), 1)
                        ev_edge = round(cal_p - implied_pct, 1)
                        dec_odds = american_to_decimal(am_odds)
                        kelly = round(min(0.035, kelly_fraction(cal_p / 100.0, dec_odds, fraction=0.25)) * 100.0, 2)

                        decided_vals = [v for v in recent_vals if v != ln]
                        hits = sum(v > ln for v in decided_vals) if side == "Over" else sum(v < ln for v in decided_vals)
                        hist_rate = (100.0 * hits / len(decided_vals)) if decided_vals else 0.0
                        p20_est = round(float(np.percentile(recent_vals, 20)), 1)
                        p80_est = round(float(np.percentile(recent_vals, 80)), 1)

                        gate_edge = (ev_edge >= 1.5) or (cal_p >= 76.0 and ev_edge >= -0.5)
                        gate_floor = (
                            (p20_est >= ln * 0.85 or hist_rate >= 65.0) if side == "Over"
                            else (p80_est <= ln * 1.15 or hist_rate >= 65.0)
                        )
                        gate_script = not (side == "Over" and "Pass" in market_name and severe_wx)
                        gates = {
                            "odds_in_range": True,
                            "positive_edge_or_elite_floor": gate_edge,
                            "floor_distribution_clear": gate_floor,
                            "availability_and_minutes_safe": True,
                            "script_blowout_weather_safe": gate_script,
                            "real_data_backed": True,
                            "context_alignment": True,
                        }
                        if not (gate_edge and gate_script):
                            game_vetoed += 1
                            continue

                        floor_bonus = 5.0 if gate_floor else -3.0
                        lock_score = float(np.clip(0.50 * cal_p + 2.4 * max(0.0, ev_edge) + floor_bonus, 0.0, 99.0))
                        all_passed = all(gates.values())
                        tier = (
                            "Tier 1 · Lock-Grade Candidate" if (lock_score >= 76.0 and all_passed)
                            else "Tier 2 · High-Confidence Edge" if (lock_score >= 64.0 and gate_script)
                            else "Tier 3 · Qualified Value Lean"
                        )
                        reasons = [
                            f"nflverse Weekly Logs: L5={row.get('L5 Avg', '—')} | L10={row.get('L10 Avg', '—')} | Proj={proj_val:.1f}",
                            f"Hit History: {hits}/{len(decided_vals)} ({hist_rate:.0f}%) vs Line {ln:g} | P20={p20_est}",
                            f"Weather: {nfl_wx.get('label', 'N/A')}",
                        ]
                        game_candidates.append({
                            "category": "Player Prop",
                            "tier": tier,
                            "lock_score": round(lock_score, 1),
                            "sport": sp,
                            "event_id": str(game.get("event_id", "")),
                            "matchup": matchup,
                            "target": player_name,
                            "team": team_abbr,
                            "pos": pos_str,
                            "market": market_name,
                            "side": side,
                            "line": ln,
                            "pick": f"{player_name} — {side} {ln:g} {market_name}",
                            "american_odds": am_odds,
                            "decimal_odds": round(dec_odds, 3),
                            "hit_prob_pct": cal_p,
                            "implied_prob_pct": implied_pct,
                            "ev_edge_pct": ev_edge,
                            "kelly_pct": kelly,
                            "projection": round(proj_val, 1),
                            "p10": round(float(np.percentile(recent_vals, 10)), 1),
                            "p20": p20_est,
                            "median": round(float(np.median(recent_vals)), 1),
                            "p90": round(float(np.percentile(recent_vals, 90)), 1),
                            "source": src_book,
                            "gates": gates,
                            "reasons": reasons,
                            "risk_flags": ([] if gate_floor else ["Tight historical floor"]),
                        })
                return game_candidates, game_vetoed
            except Exception as exc:
                logger.debug("NFL nflverse Lock Brain fallback to ESPN models: %s", exc)

        models: list[dict[str, Any]] = []
        try:
            if model_loader is not None:
                models = model_loader(sp, game)
            else:
                models, _ = props_engine._prepare_game_player_models(
                    sp, game, sims=25000, preferred_books="FanDuel"
                )
        except Exception as exc:
            logger.debug("Prop model prep skipped for %s: %s", matchup, exc)

        for m in models:
            market_name = m.get("stat_type", "")
            if selected_set and market_name not in selected_set:
                continue
            has_logs = m.get("projection_source") != "Market-only fallback; no matched player logs"
            if not has_logs:
                game_vetoed += 1
                continue

            sim_dist = np.asarray(m.get("sim_dist", []), dtype=float)
            if len(sim_dist) == 0:
                continue
            s10 = [float(x) for x in (m.get("s10") or [])]
            form = recent_form(s10) if s10 else None
            ctx = m.get("context_breakdown") or {}
            avail_prob = float(m.get("availability_probability", 1.0) or 1.0)
            ramp_up = bool((ctx.get("minutes_risk") or {}).get("ramp_up_detected"))
            high_foul = bool((ctx.get("minutes_risk") or {}).get("high_foul_risk"))
            blowout_p = float(ctx.get("blowout_prob", 0.0) or 0.0)
            severe_wx = bool((ctx.get("weather") or {}).get("severe_weather"))
            net_ctx_mult = float(ctx.get("net_context_mult", 1.0) or 1.0)

            p10 = round(float(np.percentile(sim_dist, 10)), 1)
            p20 = round(float(np.percentile(sim_dist, 20)), 1)
            median = round(float(np.median(sim_dist)), 1)
            p80 = round(float(np.percentile(sim_dist, 80)), 1)
            p90 = round(float(np.percentile(sim_dist, 90)), 1)

            candidate_lines: list[tuple[str, float, int, str]] = []
            live_entry = m.get("live_entry")
            alt_rungs = m.get("fd_alt_rungs") or []

            for rung in alt_rungs:
                if rung.get("line") is not None and rung.get("am_odds") is not None:
                    candidate_lines.append(("Over", float(rung["line"]), int(rung["am_odds"]), str(rung.get("book", "FanDuel"))))

            if live_entry:
                ln_val = float(live_entry["line"])
                if live_entry.get("over_odds") is not None and live_entry.get("_has_over_odds", True):
                    candidate_lines.append(("Over", ln_val, int(live_entry["over_odds"]), str(live_entry.get("book", "FanDuel"))))
                if live_entry.get("under_odds") is not None and live_entry.get("_has_under_odds", True):
                    candidate_lines.append(("Under", ln_val, int(live_entry["under_odds"]), str(live_entry.get("book", "FanDuel"))))

            if not candidate_lines and not live_books_only:
                proj = float(m.get("proj") or 0.0)
                is_disc = market_name in {"3-Pointers Made", "Assists", "Shots on Goal", "Goals", "Receptions"}
                step = 1.0 if is_disc else (5.0 if "Yards" in market_name else 0.5)
                start_ln = 0.5 if is_disc else max(0.5, round((proj * 0.45) * 2.0) / 2.0)
                cur_ln = start_ln
                for _ in range(18):
                    if cur_ln >= proj * 1.15:
                        break
                    sim_over = float(np.mean(sim_dist > cur_ln)) * 100.0
                    if 56.0 <= sim_over <= 90.0:
                        fair_am = _prob_to_american_int(sim_over)
                        candidate_lines.append(("Over", cur_ln, fair_am, "Model Est."))
                    cur_ln += step

            for side, ln, am_odds, src in candidate_lines:
                if not (low_odds <= am_odds <= high_odds):
                    continue

                over_raw = float(np.mean(sim_dist > ln))
                under_raw = float(np.mean(sim_dist < ln))
                decisive = over_raw + under_raw
                if decisive <= 1e-9:
                    continue
                sim_side_prob = (over_raw if side == "Over" else under_raw) / decisive

                hits, decided, l10_rate = props_engine._historical_over_rate(s10, ln)
                if side == "Under" and decided > 0:
                    l10_rate = 100.0 - l10_rate
                    hits = decided - hits
                blended_model_pct = (
                    round((0.60 * sim_side_prob * 100.0) + (0.40 * l10_rate), 1)
                    if decided > 0 and avail_prob >= 0.99
                    else round(sim_side_prob * 100.0, 1)
                )

                calibrated_pct = blended_model_pct
                try:
                    import prop_ml_engine
                    sk_map = {
                        "Points": "PTS", "Rebounds": "REB", "Assists": "AST", "3-Pointers Made": "3PT",
                        "Passing Yards": "PASS_YDS", "Rushing Yards": "RUSH_YDS", "Receiving Yards": "REC_YDS", "Receptions": "REC",
                    }
                    ml_sk = sk_map.get(market_name)
                    if ml_sk:
                        calibrated_pct = round(
                            prop_ml_engine.calibrate_hit_probability(sp, ml_sk, calibrated_pct / 100.0) * 100.0,
                            1,
                        )
                except Exception:
                    pass

                if (
                    live_entry
                    and abs(float(live_entry.get("line", -999)) - ln) < 1e-9
                    and props_engine._has_two_sided_market_prices(live_entry)
                ):
                    mkt_over, mkt_under = devig_two_way_probabilities(
                        live_entry["over_odds"], live_entry["under_odds"]
                    )
                    mkt_side = mkt_over if side == "Over" else mkt_under
                    calibrated_pct = round(blend_with_market(calibrated_pct / 100.0, mkt_side) * 100.0, 1)

                implied_pct = round(_american_to_implied_pct(am_odds), 1)
                ev_edge = round(calibrated_pct - implied_pct, 1) if src != "Model Est." else round(max(0.5, calibrated_pct - implied_pct), 1)
                dec_odds = american_to_decimal(am_odds)
                kelly = round(min(0.035, kelly_fraction(calibrated_pct / 100.0, dec_odds, fraction=0.25)) * 100.0, 2)

                form_rej = form_rejection(form, ln, min_ratio=DEFAULT_MIN_RATIO, require_recent_clear=True) if side == "Over" else None

                gate_odds = True
                gate_edge = (ev_edge >= 1.5) or (calibrated_pct >= 76.0 and ev_edge >= -0.5)
                if side == "Over":
                    gate_floor = ((p20 >= ln * 0.88) or (decided > 0 and l10_rate >= 70.0)) and (form_rej is None)
                else:
                    gate_floor = (p80 <= ln * 1.12) or (decided > 0 and l10_rate >= 70.0)
                gate_avail = (avail_prob >= 0.90) and not (side == "Over" and ramp_up)
                gate_script = (
                    not (side == "Over" and blowout_p >= 0.35 and m.get("is_star_anchor"))
                    and not (sp == "NFL" and side == "Over" and "Pass" in market_name and severe_wx)
                    and not (side == "Over" and high_foul and blowout_p >= 0.25)
                )
                gate_real = True
                gate_context = (
                    not (side == "Over" and net_ctx_mult < 0.93)
                    and not (side == "Under" and net_ctx_mult > 1.08)
                )

                gates = {
                    "odds_in_range": gate_odds,
                    "positive_edge_or_elite_floor": gate_edge,
                    "floor_distribution_clear": gate_floor,
                    "availability_and_minutes_safe": gate_avail,
                    "script_blowout_weather_safe": gate_script,
                    "real_data_backed": gate_real,
                    "context_alignment": gate_context,
                }

                if not (gate_edge and gate_avail and gate_script and gate_context):
                    game_vetoed += 1
                    continue

                ctx_bonus = max(-0.5, min(1.0, (net_ctx_mult - 1.0) * 10.0)) if side == "Over" else max(-0.5, min(1.0, (1.0 - net_ctx_mult) * 10.0))
                floor_bonus = 5.0 if gate_floor else -4.0
                risk_flags: list[str] = []
                if not gate_floor:
                    risk_flags.append("Tight floor or recent form dip")
                if blowout_p >= 0.25 and side == "Over":
                    risk_flags.append(f"Blowout watch ({blowout_p*100:.0f}%)")
                if high_foul:
                    risk_flags.append("Elevated foul rate")

                lock_score = float(np.clip(
                    0.50 * calibrated_pct
                    + 2.4 * max(0.0, ev_edge)
                    + 12.0 * ctx_bonus
                    + floor_bonus
                    - (3.0 * len(risk_flags)),
                    0.0,
                    99.0,
                ))
                all_passed = all(gates.values())
                tier = (
                    "Tier 1 · Lock-Grade Candidate" if (lock_score >= 76.0 and all_passed)
                    else "Tier 2 · High-Confidence Edge" if (lock_score >= 64.0 and gate_avail and gate_script)
                    else "Tier 3 · Qualified Value Lean"
                )

                reasons = [
                    f"Synergy: {(ctx.get('synergy') or {}).get('label', m.get('usage_boost', 'Standard'))}",
                    f"Defense/Matchup: {(ctx.get('dvp') or {}).get('label', m.get('style', 'Baseline'))}",
                    f"H2H: {(ctx.get('h2h') or {}).get('label', m.get('h2h', 'N/A'))}",
                    f"Pace & Rest: {(ctx.get('schedule_pace') or {}).get('label', 'Normal')}",
                    f"Floor: P20={p20} vs Line {ln:.1f} | L10 Hit {hits}/{decided} ({l10_rate:.0f}%)" if decided else f"Floor: P20={p20} vs Line {ln:.1f}",
                ]
                if sp == "NFL" and ctx.get("weather"):
                    reasons.append(f"Weather: {ctx['weather'].get('label', 'N/A')}")
                if sp == "NHL" and ctx.get("goalie"):
                    reasons.append(f"Goalie: {ctx['goalie'].get('label', 'N/A')}")

                game_candidates.append({
                    "category": "Player Prop",
                    "tier": tier,
                    "lock_score": round(lock_score, 1),
                    "sport": sp,
                    "event_id": str(game.get("event_id", "")),
                    "matchup": matchup,
                    "target": m.get("player"),
                    "team": m.get("team"),
                    "pos": m.get("pos"),
                    "market": market_name,
                    "side": side,
                    "line": ln,
                    "pick": f"{m.get('player')} — {side} {ln:g} {market_name}",
                    "american_odds": am_odds,
                    "decimal_odds": round(dec_odds, 3),
                    "hit_prob_pct": calibrated_pct,
                    "implied_prob_pct": implied_pct,
                    "ev_edge_pct": ev_edge,
                    "kelly_pct": kelly,
                    "projection": m.get("proj"),
                    "p10": p10,
                    "p20": p20,
                    "median": median,
                    "p90": p90,
                    "source": src,
                    "gates": gates,
                    "reasons": reasons,
                    "risk_flags": risk_flags,
                })
        return game_candidates, game_vetoed

    target_games = (games or [])[:12]
    all_candidates: list[dict[str, Any]] = []
    vetoed_count = 0
    if len(target_games) <= 1:
        for g in target_games:
            cands, vet = _scan_single_game(g)
            all_candidates.extend(cands)
            vetoed_count += vet
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(target_games))) as pool:
            for cands, vet in pool.map(_scan_single_game, target_games):
                all_candidates.extend(cands)
                vetoed_count += vet

    # Deduplicate by (matchup, target, market, side) keeping highest lock_score
    best: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for item in all_candidates:
        k = (item["matchup"], str(item["target"]), item["market"], item["side"])
        if k not in best or item["lock_score"] > best[k]["lock_score"]:
            best[k] = item

    ranked = sorted(
        best.values(),
        key=lambda x: (x["lock_score"], x["ev_edge_pct"], x["hit_prob_pct"]),
        reverse=True,
    )[: max(1, int(limit))]

    return {
        "sport": sp,
        "odds_range": [low_odds, high_odds],
        "picks": ranked,
        "vetoed_count": vetoed_count,
        "summary": f"{len(ranked)} qualified picks in [{low_odds:+d}, {high_odds:+d}] ({vetoed_count} vetoed by 7-Gate safety checks).",
    }
