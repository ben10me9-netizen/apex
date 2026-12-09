"""Apex Quant v3.0 — Historical ML Prop & Minutes Hybrid + Walk-Forward Calibration.

Trains gradient-boosted (XGBoost) minutes and stat-projection models on the local
read-only SQLite boxscore database (`advanced_betting_engine.db`) with strict
chronological walk-forward validation (no future leakage) and fits per-market
isotonic probability calibration curves.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import logging
import math
from pathlib import Path
import sqlite3
from typing import Any

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor

import context_brain

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = ROOT / "advanced_betting_engine.db"
MODELS_DIR = ROOT / "models"
PROP_ML_ARTIFACT = MODELS_DIR / "prop_ml_v3.joblib"
PROP_ML_REPORT = MODELS_DIR / "prop_ml_report.json"

FEATURE_NAMES = [
    "l3_mean",
    "l5_mean",
    "l10_mean",
    "l15_mean",
    "l10_std",
    "trend_l5_vs_l15",
    "l5_min_or_vol",
    "l10_min_or_vol",
    "min_or_vol_trend",
    "is_home",
    "rest_days",
    "is_b2b",
    "opp_dvp_mult",
    "venue_mean",
]

NBA_TARGETS = ["MIN", "PTS", "REB", "AST", "3PT"]
NFL_TARGETS = ["PASS_YDS", "RUSH_YDS", "REC_YDS", "REC"]

_LOADED_BUNDLE: dict[str, Any] | None = None
_LOAD_ATTEMPTED = False


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _parse_stat_value(stat_key: str, raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text in ("--", "-", "DNP", "N/A"):
        return None
    if stat_key in ("3PT", "FG", "FT") and "-" in text:
        text = text.split("-", 1)[0]
    elif "/" in text:
        text = text.split("/", 1)[0]
    elif ":" in text:
        parts = text.split(":")
        try:
            return float(parts[0]) + float(parts[1]) / 60.0
        except Exception:
            return None
    try:
        val = float(text)
        return val if math.isfinite(val) else None
    except ValueError:
        return None


def _parse_event_date(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    try:
        clean = str(date_str).replace("Z", "+00:00")
        return datetime.fromisoformat(clean)
    except Exception:
        try:
            return datetime.strptime(str(date_str)[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except Exception:
            return None


def _load_player_sequences(
    db_path: Path | str = DEFAULT_DB_PATH,
    min_date: str = "2025-09-01",
) -> dict[str, dict[int, list[dict[str, Any]]]]:
    """Load chronological per-player boxscore histories for NBA and NFL."""
    resolved = Path(db_path)
    if not resolved.is_file():
        return {"NBA": {}, "NFL": {}}

    conn = sqlite3.connect(resolved.as_uri() + "?mode=ro", uri=True, timeout=15)
    conn.execute("PRAGMA query_only = ON")
    try:
        teams = {
            int(r[0]): str(r[1]).upper()
            for r in conn.execute("SELECT team_id, team_abbreviation FROM teams")
            if r[1]
        }
        players = {
            int(r[0]): (str(r[1] or ""), str(r[2] or ""), str(r[3] or "").lower())
            for r in conn.execute(
                "SELECT player_id, player_name, primary_position, sport_key FROM players"
            )
        }
        events_nba = conn.execute(
            """
            SELECT event_id, sport_id, event_date_utc, home_team_id, away_team_id
            FROM events
            WHERE sport_id = 1
              AND event_date_utc >= ?
              AND score_home IS NOT NULL
              AND home_team_id IS NOT NULL
              AND away_team_id IS NOT NULL
            ORDER BY event_date_utc ASC
            LIMIT 1200
            """,
            (min_date,),
        ).fetchall()
        events_nfl = conn.execute(
            """
            SELECT event_id, sport_id, event_date_utc, home_team_id, away_team_id
            FROM events
            WHERE sport_id = 2
              AND event_date_utc >= ?
              AND score_home IS NOT NULL
              AND home_team_id IS NOT NULL
              AND away_team_id IS NOT NULL
            ORDER BY event_date_utc ASC
            LIMIT 500
            """,
            (min_date,),
        ).fetchall()
        events = sorted(events_nba + events_nfl, key=lambda r: str(r[2] or ""))

        ev_meta: dict[int, dict[str, Any]] = {}
        for ev_id, sport_id, ev_date, h_id, a_id in events:
            sp = "NBA" if int(sport_id) == 1 else ("NFL" if int(sport_id) == 2 else None)
            if not sp:
                continue
            ev_meta[int(ev_id)] = {
                "sport": sp,
                "date": _parse_event_date(ev_date),
                "date_str": str(ev_date or ""),
                "home_id": int(h_id),
                "away_id": int(a_id),
            }

        event_ids = list(ev_meta.keys())
        stat_keys = ("MIN", "PTS", "REB", "AST", "3PT", "YDS", "REC", "CAR", "TGTS")
        ph_stats = ",".join("?" for _ in stat_keys)

        # (sport, player_id, event_id) -> box dict
        boxes: dict[tuple[str, int, int], dict[str, Any]] = {}

        for idx in range(0, len(event_ids), 400):
            chunk = event_ids[idx : idx + 400]
            ph_ev = ",".join("?" for _ in chunk)
            sql = (
                f"SELECT event_id, player_id, team_id, category, stat_key, stat_value "
                f"FROM game_player_stats "
                f"WHERE event_id IN ({ph_ev}) AND stat_key IN ({ph_stats})"
            )
            for ev_id, pid, tid, cat, skey, sval in conn.execute(sql, (*chunk, *stat_keys)):
                ev = ev_meta.get(int(ev_id))
                if not ev:
                    continue
                sp = ev["sport"]
                val = _parse_stat_value(skey, sval)
                if val is None:
                    continue
                p_info = players.get(int(pid), ("", "", sp.lower()))
                box_key = (sp, int(pid), int(ev_id))
                box = boxes.get(box_key)
                if box is None:
                    is_home = int(tid) == ev["home_id"]
                    opp_id = ev["away_id"] if is_home else ev["home_id"]
                    box = {
                        "event_id": int(ev_id),
                        "date": ev["date"],
                        "date_str": ev["date_str"],
                        "is_home": 1.0 if is_home else 0.0,
                        "opp_abbr": teams.get(opp_id, ""),
                        "pos": p_info[1],
                        "stats": {},
                    }
                    boxes[box_key] = box

                cat_low = str(cat or "").lower()
                if sp == "NBA":
                    box["stats"][skey] = val
                else:
                    if skey == "YDS":
                        if cat_low == "passing":
                            box["stats"]["PASS_YDS"] = val
                        elif cat_low == "rushing":
                            box["stats"]["RUSH_YDS"] = val
                        elif cat_low == "receiving":
                            box["stats"]["REC_YDS"] = val
                    elif skey in ("REC", "CAR", "TGTS"):
                        box["stats"][skey] = val

        sequences: dict[str, dict[int, list[dict[str, Any]]]] = {"NBA": defaultdict(list), "NFL": defaultdict(list)}
        for (sp, pid, _ev_id), box in boxes.items():
            sequences[sp][pid].append(box)
        for sp in ("NBA", "NFL"):
            for pid in sequences[sp]:
                sequences[sp][pid].sort(key=lambda g: g["date_str"])
        return sequences
    finally:
        conn.close()


def build_feature_vector(
    history_vals: list[float],
    vol_vals: list[float],
    venue_vals: list[float],
    is_home: bool,
    rest_days: float,
    opp_dvp_mult: float,
) -> np.ndarray:
    """Build the 14-feature vector used by both offline training and live inference."""
    arr = [float(v) for v in history_vals if v is not None and math.isfinite(float(v))]
    l3 = float(np.mean(arr[:3])) if arr else 0.0
    l5 = float(np.mean(arr[:5])) if arr else 0.0
    l10 = float(np.mean(arr[:10])) if arr else 0.0
    l15 = float(np.mean(arr[:15])) if arr else l10
    l10_std = float(np.std(arr[:10], ddof=1)) if len(arr[:10]) >= 2 else max(1.0, l10 * 0.25)
    trend = l5 - l15

    v_arr = [float(v) for v in vol_vals if v is not None and math.isfinite(float(v))]
    l5_vol = float(np.mean(v_arr[:5])) if v_arr else 0.0
    l10_vol = float(np.mean(v_arr[:10])) if v_arr else l5_vol
    vol_trend = l5_vol - l10_vol

    ven_arr = [float(v) for v in venue_vals if v is not None and math.isfinite(float(v))]
    venue_mean = float(np.mean(ven_arr[:8])) if ven_arr else l10

    r_days = float(np.clip(rest_days, 0.0, 10.0))
    is_b2b = 1.0 if r_days <= 1.0 else 0.0

    return np.array(
        [
            l3,
            l5,
            l10,
            l15,
            l10_std,
            trend,
            l5_vol,
            l10_vol,
            vol_trend,
            1.0 if is_home else 0.0,
            r_days,
            is_b2b,
            float(opp_dvp_mult),
            venue_mean,
        ],
        dtype=float,
    )


def train_and_evaluate_prop_models(
    db_path: Path | str = DEFAULT_DB_PATH,
    save_path: Path | str = PROP_ML_ARTIFACT,
    report_path: Path | str = PROP_ML_REPORT,
    min_date: str = "2025-09-01",
) -> dict[str, Any]:
    """Train walk-forward XGBoost prop models + isotonic calibrators and save artifact."""
    sequences = _load_player_sequences(db_path=db_path, min_date=min_date)
    dvp_matrix = context_brain.load_historical_dvp_matrix(db_path=db_path)
    dvp_memo: dict[tuple[str, str, str, str], float] = {}

    def _fast_dvp(sp_name: str, opp: str, pos: str, tgt: str) -> float:
        if not dvp_matrix:
            return 1.0
        dk = (sp_name, opp, pos, tgt)
        val = dvp_memo.get(dk)
        if val is None:
            info = context_brain.compute_dvp_multiplier(sp_name, opp, pos, tgt, db_path=db_path)
            val = float(info.get("multiplier", 1.0))
            dvp_memo[dk] = val
        return val

    models_dict: dict[str, Any] = {}
    calibrators_dict: dict[str, Any] = {}
    metrics_report: dict[str, Any] = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "db_path": str(db_path),
        "feature_names": list(FEATURE_NAMES),
        "markets": {},
    }

    sport_targets = [("NBA", NBA_TARGETS), ("NFL", NFL_TARGETS)]

    for sport, targets in sport_targets:
        player_map = sequences.get(sport, {})
        for target in targets:
            rows_X: list[np.ndarray] = []
            rows_y: list[float] = []
            rows_date: list[str] = []

            min_history = 5 if sport == "NBA" else 3
            vol_key = (
                "MIN"
                if sport == "NBA"
                else ("CAR" if target == "RUSH_YDS" else ("TGTS" if target in ("REC_YDS", "REC") else "PASS_YDS"))
            )

            for _pid, games in player_map.items():
                if len(games) <= min_history:
                    continue
                for i in range(min_history, len(games)):
                    cur = games[i]
                    y_val = cur["stats"].get(target)
                    if y_val is None:
                        continue
                    if sport == "NBA" and float(cur["stats"].get("MIN", 0.0) or 0.0) < 8.0:
                        continue

                    past = games[max(0, i - 15) : i]
                    # Most recent first to match live props_engine ordering
                    past_rev = list(reversed(past))
                    hist_vals = [g["stats"].get(target) for g in past_rev if g["stats"].get(target) is not None]
                    if len(hist_vals) < min_history:
                        continue
                    vol_vals = [g["stats"].get(vol_key) for g in past_rev if g["stats"].get(vol_key) is not None]
                    venue_vals = [
                        g["stats"].get(target)
                        for g in past_rev
                        if g["is_home"] == cur["is_home"] and g["stats"].get(target) is not None
                    ]

                    prev_date = past[-1]["date"]
                    cur_date = cur["date"]
                    rest_days = 2.0 if sport == "NBA" else 7.0
                    if prev_date and cur_date:
                        rest_days = max(0.0, float((cur_date - prev_date).days))

                    dvp_mult = _fast_dvp(
                        sport,
                        cur["opp_abbr"],
                        cur["pos"],
                        target if target != "MIN" else "PTS",
                    )

                    vec = build_feature_vector(
                        hist_vals,
                        vol_vals,
                        venue_vals,
                        bool(cur["is_home"]),
                        rest_days,
                        dvp_mult,
                    )
                    rows_X.append(vec)
                    rows_y.append(float(y_val))
                    rows_date.append(cur["date_str"])

            key = f"{sport}_{target}"
            if len(rows_y) < 120:
                logger.info("Skipping %s: only %d samples", key, len(rows_y))
                continue

            # Strict chronological walk-forward split (75% train -> 25% out-of-sample test)
            order = np.argsort(rows_date)
            X_all = np.vstack([rows_X[idx] for idx in order])
            y_all = np.array([rows_y[idx] for idx in order], dtype=float)
            split_idx = int(len(y_all) * 0.75)

            X_train, X_test = X_all[:split_idx], X_all[split_idx:]
            y_train, y_test = y_all[:split_idx], y_all[split_idx:]

            model = XGBRegressor(
                n_estimators=140,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=5,
                random_state=42,
                n_jobs=4,
                verbosity=0,
            )
            model.fit(X_train, y_train)
            preds_test = np.maximum(0.0, model.predict(X_test))

            # Compare against naive L10 rolling mean baseline
            baseline_preds = X_test[:, 2]  # l10_mean
            ml_mae = float(mean_absolute_error(y_test, preds_test))
            base_mae = float(mean_absolute_error(y_test, baseline_preds))
            ml_rmse = float(root_mean_squared_error(y_test, preds_test))
            residuals = y_test - preds_test
            res_std = max(1.0, float(np.std(residuals, ddof=1)))

            # Fit walk-forward Isotonic probability calibrator across realistic lines
            cal_raw_probs: list[float] = []
            cal_outcomes: list[float] = []
            for pred_i, actual_i, std_i in zip(preds_test, y_test, np.maximum(res_std * 0.65, X_test[:, 4])):
                sigma = max(1.0, 0.5 * res_std + 0.5 * float(std_i))
                for offset in (-0.75, -0.25, 0.25, 0.75):
                    line = max(0.5, round((float(pred_i) + offset * sigma) * 2.0) / 2.0)
                    p_over = _normal_cdf((float(pred_i) - line) / sigma)
                    cal_raw_probs.append(float(np.clip(p_over, 0.02, 0.98)))
                    cal_outcomes.append(1.0 if float(actual_i) > line else 0.0)

            iso = IsotonicRegression(y_min=0.03, y_max=0.97, out_of_bounds="clip")
            raw_arr = np.array(cal_raw_probs, dtype=float)
            out_arr = np.array(cal_outcomes, dtype=float)
            iso.fit(raw_arr, out_arr)
            cal_arr = iso.predict(raw_arr)
            raw_brier = float(brier_score_loss(out_arr, raw_arr))
            cal_brier = float(brier_score_loss(out_arr, cal_arr))

            # Refit final regressor on 100% of historical data for live production inference
            final_model = XGBRegressor(
                n_estimators=140,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                min_child_weight=5,
                random_state=42,
                n_jobs=4,
                verbosity=0,
            )
            final_model.fit(X_all, y_all)

            models_dict[key] = final_model
            calibrators_dict[key] = iso
            metrics_report["markets"][key] = {
                "sport": sport,
                "stat": target,
                "total_samples": int(len(y_all)),
                "oos_samples": int(len(y_test)),
                "ml_mae": round(ml_mae, 3),
                "baseline_l10_mae": round(base_mae, 3),
                "mae_improvement_pct": round(((base_mae - ml_mae) / max(1e-6, base_mae)) * 100.0, 2),
                "ml_rmse": round(ml_rmse, 3),
                "residual_std": round(res_std, 3),
                "raw_brier": round(raw_brier, 4),
                "calibrated_brier": round(cal_brier, 4),
            }

    bundle = {
        "models": models_dict,
        "calibrators": calibrators_dict,
        "report": metrics_report,
    }

    save_p = Path(save_path)
    save_p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, save_p, compress=3)

    rep_p = Path(report_path)
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(metrics_report, indent=2), encoding="utf-8")

    global _LOADED_BUNDLE, _LOAD_ATTEMPTED
    _LOADED_BUNDLE = bundle
    _LOAD_ATTEMPTED = True
    return metrics_report


def _ensure_loaded() -> dict[str, Any] | None:
    global _LOADED_BUNDLE, _LOAD_ATTEMPTED
    if _LOAD_ATTEMPTED:
        return _LOADED_BUNDLE
    _LOAD_ATTEMPTED = True
    if PROP_ML_ARTIFACT.is_file():
        try:
            _LOADED_BUNDLE = joblib.load(PROP_ML_ARTIFACT)
        except Exception as exc:
            logger.warning("Failed to load prop_ml_v3 artifact: %s", exc)
            _LOADED_BUNDLE = None
    return _LOADED_BUNDLE


def predict_minutes_ml(
    sport: str,
    min_history: list[float],
    venue_mins: list[float],
    is_home: bool,
    rest_days: float = 2.0,
    opp_dvp_mult: float = 1.0,
) -> float | None:
    """Predict expected NBA minutes using the trained XGBoost minutes model."""
    sp = str(sport).upper()
    if sp != "NBA" or len(min_history) < 3:
        return None
    bundle = _ensure_loaded()
    if not bundle:
        return None
    model = bundle.get("models", {}).get("NBA_MIN")
    if model is None:
        return None
    vec = build_feature_vector(
        min_history, min_history, venue_mins, is_home, rest_days, opp_dvp_mult
    ).reshape(1, -1)
    try:
        val = float(model.predict(vec)[0])
        return round(float(np.clip(val, 6.0, 44.0)), 2)
    except Exception:
        return None


def predict_stat_ml(
    sport: str,
    stat_key: str,
    stat_history: list[float],
    vol_history: list[float],
    venue_history: list[float],
    is_home: bool,
    rest_days: float = 2.0,
    opp_dvp_mult: float = 1.0,
) -> dict[str, Any] | None:
    """Predict a player's expected stat output via the trained XGBoost model."""
    sp = str(sport).upper()
    sk = str(stat_key).upper()
    bundle = _ensure_loaded()
    if not bundle or len(stat_history) < 3:
        return None
    key = f"{sp}_{sk}"
    model = bundle.get("models", {}).get(key)
    if model is None:
        return None
    vec = build_feature_vector(
        stat_history, vol_history, venue_history, is_home, rest_days, opp_dvp_mult
    ).reshape(1, -1)
    try:
        pred = max(0.0, float(model.predict(vec)[0]))
        meta = bundle.get("report", {}).get("markets", {}).get(key, {})
        return {
            "ml_proj": round(pred, 2),
            "ml_mae": meta.get("ml_mae"),
            "residual_std": meta.get("residual_std"),
            "mae_improvement_pct": meta.get("mae_improvement_pct"),
            "oos_samples": meta.get("oos_samples", 0),
        }
    except Exception:
        return None


def calibrate_hit_probability(
    sport: str,
    stat_key: str,
    raw_prob_0_to_1: float,
    blend_weight: float = 0.45,
) -> float:
    """Blend raw simulation probability with the walk-forward isotonic calibrator."""
    raw = float(np.clip(raw_prob_0_to_1, 0.01, 0.99))
    bundle = _ensure_loaded()
    if not bundle:
        return raw
    sp = str(sport).upper()
    sk = str(stat_key).upper()
    cal = bundle.get("calibrators", {}).get(f"{sp}_{sk}")
    if cal is None:
        return raw
    try:
        iso_p = float(cal.predict(np.array([raw], dtype=float))[0])
        blended = (1.0 - blend_weight) * raw + blend_weight * iso_p
        return float(np.clip(blended, 0.02, 0.98))
    except Exception:
        return raw


def get_prop_ml_report() -> dict[str, Any]:
    """Return walk-forward out-of-sample backtest and calibration metrics."""
    bundle = _ensure_loaded()
    if bundle and "report" in bundle:
        return bundle["report"]
    if PROP_ML_REPORT.is_file():
        try:
            return json.loads(PROP_ML_REPORT.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"trained_at": None, "markets": {}}


if __name__ == "__main__":
    rep = train_and_evaluate_prop_models()
    print(json.dumps(rep, indent=2))
