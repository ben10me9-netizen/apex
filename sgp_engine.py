"""Apex Quant v3.0 — Empirical Joint-Simulation Same-Game Parlay (SGP) Engine.

Computes historical teammate, cross-stat, and game-script correlation matrices
and simulates 2–6 leg Same-Game Parlays jointly via a Gaussian Copula mapped onto
each leg's exact 25,000-trial empirical simulation distribution.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations
import json
import logging
import math
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = ROOT / "advanced_betting_engine.db"
SGP_CORR_CACHE_PATH = ROOT / ".cache" / "sgp_correlations_v1.json"
SGP_CORR_TTL_SECONDS = 86400.0 * 7

_MEM_CORR_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}

# Domain-backed correlation priors (used directly or as shrinkage prior when n < 15)
SAME_PLAYER_PRIORS: dict[tuple[str, str], float] = {
    ("PTS", "3PT"): 0.58,
    ("PTS", "PR"): 0.86,
    ("PTS", "PA"): 0.85,
    ("PTS", "PRA"): 0.80,
    ("REB", "PR"): 0.56,
    ("REB", "RA"): 0.72,
    ("REB", "PRA"): 0.52,
    ("AST", "PA"): 0.58,
    ("AST", "RA"): 0.68,
    ("AST", "PRA"): 0.48,
    ("PTS", "AST"): 0.14,
    ("PTS", "REB"): 0.16,
    ("REB", "AST"): 0.10,
    ("3PT", "PRA"): 0.48,
    ("PASS_YDS", "RUSH_YDS"): -0.06,
    ("REC_YDS", "REC"): 0.78,
    ("RUSH_YDS", "REC_YDS"): 0.12,
    ("GOALS", "SOG"): 0.52,
    ("POINTS", "GOALS"): 0.68,
    ("POINTS", "ASSISTS"): 0.62,
}

STAT_LABEL_TO_KEY = {
    "Points": "PTS",
    "Rebounds": "REB",
    "Assists": "AST",
    "3-Pointers Made": "3PT",
    "PR": "PR",
    "PA": "PA",
    "PRA": "PRA",
    "RA": "RA",
    "Passing Yards": "PASS_YDS",
    "Rushing Yards": "RUSH_YDS",
    "Receiving Yards": "REC_YDS",
    "Receptions": "REC",
    "Shots on Goal": "SOG",
    "Goals": "GOALS",
}


def _norm_stat_key(raw: str | None) -> str:
    if not raw:
        return "PTS"
    s = str(raw).strip()
    return STAT_LABEL_TO_KEY.get(s, s.upper())


def _coarse_pos(sport: str, pos: str | None) -> str:
    p = str(pos or "").upper().strip()
    sp = str(sport or "").upper()
    if sp in ("NBA", "CBB"):
        if p in ("PG", "SG", "G"):
            return "G"
        if p in ("SF", "PF", "F"):
            return "F"
        if "C" in p:
            return "C"
        return "G"
    if sp in ("NFL", "CFB"):
        if p in ("QB", "RB", "WR", "TE"):
            return p
        return "WR"
    return p or "UTIL"


def _fast_norm_cdf(z: np.ndarray) -> np.ndarray:
    """Fast vectorized standard normal CDF using Abramowitz & Stegun approximation."""
    # Accurate to ~1.5e-7 everywhere, pure NumPy (no scipy dependency needed)
    abs_z = np.abs(z) / math.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * abs_z)
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erf_abs = 1.0 - poly * np.exp(-abs_z * abs_z)
    erf_z = np.where(z >= 0.0, erf_abs, -erf_abs)
    return 0.5 * (1.0 + erf_z)


def _prob_to_american(prob: float) -> int:
    p = float(np.clip(prob, 0.01, 0.99))
    if p >= 0.5:
        return int(round(-100.0 * p / (1.0 - p)))
    return int(round(100.0 * (1.0 - p) / p))


def load_empirical_correlations(
    db_path: Path | str = DEFAULT_DB_PATH,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Load or compute empirical position-pair & cross-stat correlations from SQLite."""
    now = time.time()
    if not force_refresh and _MEM_CORR_CACHE["data"] is not None:
        if (now - _MEM_CORR_CACHE["ts"]) < SGP_CORR_TTL_SECONDS:
            return _MEM_CORR_CACHE["data"]

    if not force_refresh and SGP_CORR_CACHE_PATH.is_file():
        try:
            age = now - SGP_CORR_CACHE_PATH.stat().st_mtime
            if age < SGP_CORR_TTL_SECONDS:
                data = json.loads(SGP_CORR_CACHE_PATH.read_text(encoding="utf-8"))
                if isinstance(data, dict) and "same_team_pos" in data:
                    _MEM_CORR_CACHE["ts"] = now
                    _MEM_CORR_CACHE["data"] = data
                    return data
        except Exception:
            pass

    resolved = Path(db_path)
    if not resolved.is_file():
        return {"same_team_pos": {}, "opp_team_pos": {}, "same_player": {}}

    conn = None
    try:
        conn = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=15)
        conn.execute("PRAGMA query_only = ON")
        players = {
            int(r[0]): (str(r[1] or ""), str(r[2] or "").lower())
            for r in conn.execute("SELECT player_id, primary_position, sport_key FROM players")
        }
        events = conn.execute(
            """
            SELECT event_id, sport_id
            FROM events
            WHERE event_date_utc >= '2025-10-01'
              AND score_home IS NOT NULL
            ORDER BY event_date_utc DESC
            LIMIT 900
            """
        ).fetchall()
        ev_sport = {int(e[0]): ("NBA" if int(e[1]) == 1 else "NFL") for e in events if int(e[1]) in (1, 2)}
        ev_ids = list(ev_sport.keys())

        stat_keys = ("PTS", "REB", "AST", "3PT", "YDS", "REC")
        ph_stats = ",".join("?" for _ in stat_keys)
        # event_id -> team_id -> list of (pos, stat_key, val)
        ev_rows: dict[int, dict[int, list[tuple[int, str, str, float]]]] = defaultdict(lambda: defaultdict(list))

        for idx in range(0, len(ev_ids), 300):
            chunk = ev_ids[idx : idx + 300]
            ph_ev = ",".join("?" for _ in chunk)
            sql = (
                f"SELECT event_id, player_id, team_id, category, stat_key, stat_value "
                f"FROM game_player_stats "
                f"WHERE event_id IN ({ph_ev}) AND stat_key IN ({ph_stats})"
            )
            for ev_id, pid, tid, cat, skey, sval in conn.execute(sql, (*chunk, *stat_keys)):
                sp = ev_sport.get(int(ev_id))
                if not sp:
                    continue
                text = str(sval or "").strip()
                if skey == "3PT" and "-" in text:
                    text = text.split("-", 1)[0]
                try:
                    val = float(text)
                except ValueError:
                    continue
                if sp == "NFL" and skey == "YDS":
                    c_low = str(cat or "").lower()
                    if c_low == "passing":
                        skey = "PASS_YDS"
                    elif c_low == "rushing":
                        skey = "RUSH_YDS"
                    elif c_low == "receiving":
                        skey = "REC_YDS"
                    else:
                        continue
                raw_pos, _ = players.get(int(pid), ("", sp.lower()))
                cpos = _coarse_pos(sp, raw_pos)
                ev_rows[int(ev_id)][int(tid)].append((int(pid), cpos, skey, val))

        # Accumulate paired observations for position-pair correlations
        same_team_pairs: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
        opp_team_pairs: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))

        for ev_id, team_map in ev_rows.items():
            sp = ev_sport[ev_id]
            team_ids = list(team_map.keys())
            # Aggregate per team per (pos, stat) using top-1 performer to avoid bench noise
            team_top: dict[int, dict[tuple[str, str], float]] = {}
            for tid, items in team_map.items():
                best: dict[tuple[str, str], float] = {}
                for _pid, cpos, skey, val in items:
                    k = (cpos, skey)
                    if k not in best or val > best[k]:
                        best[k] = val
                team_top[tid] = best

            for tid, best in team_top.items():
                keys = sorted(best.keys())
                for i in range(len(keys)):
                    for j in range(i + 1, len(keys)):
                        k1, k2 = keys[i], keys[j]
                        if k1[0] == k2[0] and k1[1] == k2[1]:
                            continue
                        pkey = f"{sp}|{k1[0]}:{k1[1]}|{k2[0]}:{k2[1]}"
                        same_team_pairs[pkey][0].append(best[k1])
                        same_team_pairs[pkey][1].append(best[k2])

            if len(team_ids) == 2:
                b1, b2 = team_top[team_ids[0]], team_top[team_ids[1]]
                for k1, v1 in b1.items():
                    for k2, v2 in b2.items():
                        if k1[1] == k2[1]:
                            a, b = sorted([f"{k1[0]}:{k1[1]}", f"{k2[0]}:{k2[1]}"])
                            pkey = f"{sp}|{a}|{b}"
                            opp_team_pairs[pkey][0].append(v1)
                            opp_team_pairs[pkey][1].append(v2)

        def _summarize(pair_map):
            out = {}
            for k, (xs, ys) in pair_map.items():
                if len(xs) >= 25:
                    arr_x = np.asarray(xs, dtype=float)
                    arr_y = np.asarray(ys, dtype=float)
                    if np.std(arr_x) > 1e-6 and np.std(arr_y) > 1e-6:
                        r = float(np.corrcoef(arr_x, arr_y)[0, 1])
                        if math.isfinite(r):
                            out[k] = {"r": round(float(np.clip(r, -0.75, 0.85)), 3), "n": len(xs)}
            return out

        payload = {
            "same_team_pos": _summarize(same_team_pairs),
            "opp_team_pos": _summarize(opp_team_pairs),
            "computed_at": int(now),
        }
        try:
            SGP_CORR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            SGP_CORR_CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")
        except Exception:
            pass
        _MEM_CORR_CACHE["ts"] = now
        _MEM_CORR_CACHE["data"] = payload
        return payload
    except Exception as exc:
        logger.debug("Empirical SGP correlation build skipped: %s", exc)
        return {"same_team_pos": {}, "opp_team_pos": {}}
    finally:
        if conn is not None:
            conn.close()


def estimate_leg_correlation(
    leg_a: dict[str, Any],
    leg_b: dict[str, Any],
    corr_cache: dict[str, Any] | None = None,
) -> tuple[float, str]:
    """Estimate signed correlation rho in [-0.80, 0.85] between two parlay legs."""
    ev_a = str(leg_a.get("event_id") or leg_a.get("matchup") or "")
    ev_b = str(leg_b.get("event_id") or leg_b.get("matchup") or "")
    if not ev_a or ev_a != ev_b:
        return 0.0, "Independent games"

    sp = str(leg_a.get("sport") or leg_b.get("sport") or "NBA").upper()
    side_a = str(leg_a.get("side") or "Over").lower()
    side_b = str(leg_b.get("side") or "Over").lower()
    dir_a = -1.0 if side_a == "under" else 1.0
    dir_b = -1.0 if side_b == "under" else 1.0
    sign = dir_a * dir_b

    cat_a = str(leg_a.get("category") or "Player Prop")
    cat_b = str(leg_b.get("category") or "Player Prop")
    st_a = _norm_stat_key(leg_a.get("stat_type") or leg_a.get("market"))
    st_b = _norm_stat_key(leg_b.get("stat_type") or leg_b.get("market"))

    # Game-line + Player-prop coupling
    if cat_a != "Player Prop" or cat_b != "Player Prop":
        if cat_a != "Player Prop" and cat_b != "Player Prop":
            return round(0.12 * sign, 3), "Same-game line script coupling"
        g_leg = leg_a if cat_a != "Player Prop" else leg_b
        g_mkt = str(g_leg.get("market") or "").lower()
        if "total" in g_mkt:
            return round(0.24 * sign, 3), "Game Total ↔ Player Volume"
        return round(0.14 * sign, 3), "Game Script ↔ Player Output"

    p_a = str(leg_a.get("player") or leg_a.get("target") or "").strip().lower()
    p_b = str(leg_b.get("player") or leg_b.get("target") or "").strip().lower()
    team_a = str(leg_a.get("team") or "").upper()
    team_b = str(leg_b.get("team") or "").upper()
    pos_a = _coarse_pos(sp, leg_a.get("pos"))
    pos_b = _coarse_pos(sp, leg_b.get("pos"))

    # 1. Same player, two markets
    if p_a and p_a == p_b:
        if st_a == st_b:
            return round(0.95 * sign, 3), "Same player & stat"
        prior = SAME_PLAYER_PRIORS.get((st_a, st_b)) or SAME_PLAYER_PRIORS.get((st_b, st_a), 0.25)
        return round(prior * sign, 3), f"Same-player {st_a}/{st_b} synergy"

    cache = corr_cache or {}
    same_team = bool(team_a and team_a == team_b)

    # 2. Same team, two teammates
    if same_team:
        pair_key_1 = f"{sp}|{pos_a}:{st_a}|{pos_b}:{st_b}"
        pair_key_2 = f"{sp}|{pos_b}:{st_b}|{pos_a}:{st_a}"
        emp = (cache.get("same_team_pos") or {}).get(pair_key_1) or (cache.get("same_team_pos") or {}).get(pair_key_2)

        # Domain prior for teammate stacks
        if sp == "NFL" and {pos_a, pos_b} & {"QB"} and {st_a, st_b} >= {"PASS_YDS", "REC_YDS"}:
            prior, label = 0.62, "QB ↔ Pass-Catcher stack"
        elif sp == "NFL" and {pos_a, pos_b} & {"QB"} and {st_a, st_b} >= {"PASS_YDS", "REC"}:
            prior, label = 0.48, "QB ↔ Receiver receptions stack"
        elif sp in ("NBA", "CBB") and (("AST" in (st_a, st_b) or "PA" in (st_a, st_b)) and ("PTS" in (st_a, st_b) or "3PT" in (st_a, st_b) or "PR" in (st_a, st_b))):
            prior, label = 0.26, "Playmaker AST ↔ Scorer PTS stack"
        elif sp in ("NBA", "CBB") and st_a == "PTS" and st_b == "PTS":
            prior, label = 0.08, "Teammate pace/blowout coupling"
        elif sp in ("NBA", "CBB") and st_a == "REB" and st_b == "REB":
            prior, label = -0.14, "Teammate rebound cannibalization"
        else:
            prior, label = 0.10, "Teammate shared game-script"

        if emp and emp.get("n", 0) >= 25:
            w = min(0.65, emp["n"] / (emp["n"] + 40.0))
            rho = (1.0 - w) * prior + w * float(emp["r"])
            label = f"{label} (n={emp['n']} hist)"
        else:
            rho = prior
        return round(float(np.clip(rho * sign, -0.75, 0.80)), 3), label

    # 3. Opposing teams in the same game (pace / shootout correlation)
    a_tok, b_tok = sorted([f"{pos_a}:{st_a}", f"{pos_b}:{st_b}"])
    opp_emp = (cache.get("opp_team_pos") or {}).get(f"{sp}|{a_tok}|{b_tok}")
    prior = 0.14 if st_a in ("PTS", "AST", "PRA", "PR", "PA", "PASS_YDS", "REC_YDS") else 0.06
    if opp_emp and opp_emp.get("n", 0) >= 25:
        w = min(0.55, opp_emp["n"] / (opp_emp["n"] + 50.0))
        rho = (1.0 - w) * prior + w * float(opp_emp["r"])
    else:
        rho = prior
    return round(float(np.clip(rho * sign, -0.50, 0.55)), 3), "Shootout / Pace game-script"


def _nearest_psd(mat: np.ndarray) -> np.ndarray:
    """Project a symmetric correlation matrix onto the nearest PSD correlation matrix."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, 1e-4)
    psd = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(psd), 1e-8))
    corr = psd / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr


def simulate_correlated_sgp(
    legs: list[dict[str, Any]],
    sims: int = 25000,
    corr_cache: dict[str, Any] | None = None,
    seed: int = 2026,
) -> dict[str, Any]:
    """Simulate a 2+ leg parlay jointly using a Gaussian Copula over each leg's distribution."""
    n = len(legs)
    if n == 0:
        return {
            "legs": 0,
            "correlated_hit_prob_pct": 0.0,
            "naive_hit_prob_pct": 0.0,
            "correlation_lift_pct": 0.0,
            "fair_sgp_american_odds": 100,
            "fair_sgp_decimal_odds": 2.0,
            "pairwise_insights": [],
            "synergy_verdict": "No legs selected",
        }

    if corr_cache is None:
        corr_cache = load_empirical_correlations()

    # Build pairwise correlation matrix & human-readable insights
    corr = np.eye(n, dtype=float)
    insights: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            rho, label = estimate_leg_correlation(legs[i], legs[j], corr_cache)
            corr[i, j] = rho
            corr[j, i] = rho
            if abs(rho) >= 0.05:
                insights.append({
                    "leg_a": legs[i].get("pick") or legs[i].get("player") or f"Leg {i+1}",
                    "leg_b": legs[j].get("pick") or legs[j].get("player") or f"Leg {j+1}",
                    "rho": rho,
                    "label": label,
                    "direction": "positive" if rho > 0 else "negative",
                })

    psd_corr = _nearest_psd(corr)
    chol = np.linalg.cholesky(psd_corr)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((sims, n)) @ chol.T
    u = _fast_norm_cdf(z)  # Uniform(0, 1) correlated marginals

    leg_hits = np.ones((sims, n), dtype=bool)
    naive_prob = 1.0

    for i, leg in enumerate(legs):
        p_leg = float(leg.get("hit_prob_pct", 55.0)) / 100.0
        p_leg = float(np.clip(p_leg, 0.02, 0.98))
        sim_dist = leg.get("sim_dist")
        line = leg.get("line")
        side = str(leg.get("side") or "Over").lower()

        if sim_dist is not None and len(sim_dist) >= 100 and line is not None:
            sorted_dist = np.sort(np.asarray(sim_dist, dtype=float))
            idx = np.clip((u[:, i] * (len(sorted_dist) - 1)).astype(int), 0, len(sorted_dist) - 1)
            drawn = sorted_dist[idx]
            if side == "under":
                hits_i = drawn < float(line)
            else:
                hits_i = drawn > float(line)
            leg_hits[:, i] = hits_i
            naive_prob *= float(np.mean(hits_i))
        else:
            # Map correlated uniform directly to leg's calibrated probability threshold
            leg_hits[:, i] = u[:, i] <= p_leg
            naive_prob *= p_leg

    joint_prob = float(np.mean(np.all(leg_hits, axis=1)))
    joint_pct = round(joint_prob * 100.0, 2)
    naive_pct = round(naive_prob * 100.0, 2)
    lift_pct = round(joint_pct - naive_pct, 2)

    fair_dec = round(1.0 / max(0.01, joint_prob), 3)
    fair_am = _prob_to_american(joint_prob)

    if lift_pct >= 1.5:
        verdict = "Strong Positive Synergy Stack"
    elif lift_pct >= 0.4:
        verdict = "Mild Positive Correlation"
    elif lift_pct <= -1.5:
        verdict = "Negative Correlation Conflict — Caution"
    else:
        verdict = "Neutral / Independent"

    return {
        "legs": n,
        "correlated_hit_prob_pct": joint_pct,
        "naive_hit_prob_pct": naive_pct,
        "correlation_lift_pct": lift_pct,
        "fair_sgp_american_odds": fair_am,
        "fair_sgp_decimal_odds": fair_dec,
        "pairwise_insights": insights,
        "synergy_verdict": verdict,
        "correlation_matrix": [[round(float(v), 3) for v in row] for row in psd_corr],
    }


def find_top_correlated_sgps(
    sport: str,
    lock_picks: list[dict[str, Any]],
    max_legs: int = 3,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Build top positively correlated Same-Game Parlay stacks from qualified picks."""
    corr_cache = load_empirical_correlations()
    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in lock_picks:
        ev = str(p.get("event_id") or p.get("matchup") or "")
        if ev:
            by_event[ev].append(p)

    stacks: list[dict[str, Any]] = []
    for ev, pool in by_event.items():
        # Deduplicate to best pick per player+market so stacks are realistic
        seen = set()
        clean_pool = []
        for p in sorted(pool, key=lambda x: float(x.get("lock_score", 0.0)), reverse=True):
            key = (str(p.get("target") or "").lower(), str(p.get("market") or ""))
            if key in seen:
                continue
            seen.add(key)
            clean_pool.append(p)
            if len(clean_pool) >= 8:
                break

        if len(clean_pool) < 2:
            continue

        for k in range(2, min(max_legs, len(clean_pool)) + 1):
            for combo in combinations(clean_pool, k):
                # Require distinct players/targets in an SGP stack
                targets = {str(c.get("target") or "").lower() for c in combo}
                if len(targets) < k:
                    continue
                sim = simulate_correlated_sgp(list(combo), sims=12000, corr_cache=corr_cache)
                if sim["correlation_lift_pct"] < 0.25 or sim["correlated_hit_prob_pct"] < 28.0:
                    continue
                score = sim["correlated_hit_prob_pct"] * 0.55 + sim["correlation_lift_pct"] * 6.0
                stacks.append({
                    "sport": sport.upper(),
                    "event_id": ev,
                    "matchup": combo[0].get("matchup", ""),
                    "leg_count": k,
                    "legs": [
                        {
                            "pick": c.get("pick"),
                            "target": c.get("target"),
                            "market": c.get("market"),
                            "side": c.get("side"),
                            "line": c.get("line"),
                            "american_odds": c.get("american_odds"),
                            "hit_prob_pct": c.get("hit_prob_pct"),
                        }
                        for c in combo
                    ],
                    "correlated_hit_prob_pct": sim["correlated_hit_prob_pct"],
                    "naive_hit_prob_pct": sim["naive_hit_prob_pct"],
                    "correlation_lift_pct": sim["correlation_lift_pct"],
                    "fair_sgp_american_odds": sim["fair_sgp_american_odds"],
                    "fair_sgp_decimal_odds": sim["fair_sgp_decimal_odds"],
                    "synergy_verdict": sim["synergy_verdict"],
                    "pairwise_insights": sim["pairwise_insights"],
                    "stack_score": round(score, 2),
                })

    stacks.sort(key=lambda s: (s["stack_score"], s["correlation_lift_pct"]), reverse=True)
    return stacks[:limit]
