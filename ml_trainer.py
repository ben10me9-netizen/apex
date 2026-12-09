"""XGBoost win-probability model trained on real historical SQLite games.

Builds strictly chronological, leak-free pre-game rolling team features from
`advanced_betting_engine.db` (read-only) and evaluates on a later holdout split.
"""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import xgboost as xgb

from database.path import get_database_path

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "xgb_sports_model.json"
META_PATH = BASE_DIR / "xgb_model_meta.json"
FEATURE_NAMES = [
    "net_eff_diff",
    "shooting_diff",
    "tov_diff",
    "reb_diff",
    "home_adv_norm",
]

_CACHED_MODEL: xgb.XGBClassifier | None = None


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    except (TypeError, ValueError):
        return None


def _sport_scale(league_key: str) -> float:
    key = league_key.upper()
    if key == "NHL":
        return 4.0
    if key in ("NFL", "CFB"):
        return 0.7
    return 1.0


def build_historical_dataset_from_db(
    db_path: str | Path | None = None,
    min_prior_games: int = 5,
    window: int = 20,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build a strictly leak-free chronological dataset from real SQLite games.

    For every completed game ordered by `event_date_utc ASC, event_id ASC`,
    features are computed ONLY from each team's prior completed games in the
    same league (sliding window of up to `window` games).
    """
    resolved_db = Path(db_path) if db_path is not None else get_database_path()
    if not resolved_db.is_file():
        raise FileNotFoundError(f"SQLite database not found at {resolved_db}")

    conn = sqlite3.connect(resolved_db.as_uri() + "?mode=ro", uri=True, timeout=10)
    conn.execute("PRAGMA query_only = ON")
    try:
        events = conn.execute(
            """
            SELECT
                e.event_id,
                LOWER(l.league_key) AS league_key,
                e.event_date_utc,
                e.home_team_id,
                e.away_team_id,
                e.score_home,
                e.score_away
            FROM events e
            JOIN leagues l ON l.league_id = e.league_id
            WHERE e.score_home IS NOT NULL
              AND e.score_away IS NOT NULL
              AND e.score_home != e.score_away
              AND e.home_team_id IS NOT NULL
              AND e.away_team_id IS NOT NULL
            ORDER BY e.event_date_utc ASC, e.event_id ASC
            """
        ).fetchall()

        stat_rows = conn.execute(
            """
            SELECT event_id, team_id, stat_key, stat_value
            FROM game_team_stats
            WHERE stat_key IN ('fieldGoalPct', 'turnovers', 'totalRebounds')
            """
        ).fetchall()
    finally:
        conn.close()

    # Map (event_id, team_id) -> {stat_key: float}
    box_stats: dict[tuple[int, int], dict[str, float]] = defaultdict(dict)
    for event_id, team_id, stat_key, stat_value in stat_rows:
        parsed = _safe_float(stat_value)
        if parsed is not None:
            box_stats[(int(event_id), int(team_id))][stat_key] = parsed

    # Per-(league, team) rolling pre-game histories
    team_history: dict[tuple[str, int], deque[dict[str, float | None]]] = defaultdict(
        lambda: deque(maxlen=window)
    )

    features: list[list[float]] = []
    targets: list[int] = []
    league_counts: dict[str, int] = defaultdict(int)
    first_date: str | None = None
    last_date: str | None = None

    def _avg(records: deque[dict[str, float | None]], key: str, default: float) -> float:
        vals = [r[key] for r in records if r[key] is not None]
        return float(np.mean(vals)) if vals else default

    for (
        event_id,
        league_key,
        event_date_utc,
        home_team_id,
        away_team_id,
        score_home,
        score_away,
    ) in events:
        h_key = (league_key, int(home_team_id))
        a_key = (league_key, int(away_team_id))
        h_hist = team_history[h_key]
        a_hist = team_history[a_key]

        # Emit training row ONLY from strictly prior games (zero lookahead)
        if len(h_hist) >= min_prior_games and len(a_hist) >= min_prior_games:
            scale = _sport_scale(league_key)
            h_pf = _avg(h_hist, "pf", 0.0)
            h_pa = _avg(h_hist, "pa", 0.0)
            a_pf = _avg(a_hist, "pf", 0.0)
            a_pa = _avg(a_hist, "pa", 0.0)

            net_eff_diff = ((h_pf - h_pa) - (a_pf - a_pa)) * scale
            shooting_diff = _avg(h_hist, "fg_pct", 45.0) - _avg(a_hist, "fg_pct", 45.0)
            tov_diff = _avg(a_hist, "tov", 13.0) - _avg(h_hist, "tov", 13.0)
            reb_diff = _avg(h_hist, "reb", 38.0) - _avg(a_hist, "reb", 38.0)
            home_adv_norm = 1.2 if league_key in ("cbb", "cfb") else 1.0

            features.append(
                [net_eff_diff, shooting_diff, tov_diff, reb_diff, home_adv_norm]
            )
            targets.append(1 if float(score_home) > float(score_away) else 0)
            league_counts[league_key] += 1
            if first_date is None:
                first_date = str(event_date_utc)
            last_date = str(event_date_utc)

        # Update rolling histories AFTER emitting the pre-game feature vector
        h_box = box_stats.get((int(event_id), int(home_team_id)), {})
        a_box = box_stats.get((int(event_id), int(away_team_id)), {})
        h_hist.append(
            {
                "pf": float(score_home),
                "pa": float(score_away),
                "fg_pct": h_box.get("fieldGoalPct"),
                "tov": h_box.get("turnovers"),
                "reb": h_box.get("totalRebounds"),
            }
        )
        a_hist.append(
            {
                "pf": float(score_away),
                "pa": float(score_home),
                "fg_pct": a_box.get("fieldGoalPct"),
                "tov": a_box.get("turnovers"),
                "reb": a_box.get("totalRebounds"),
            }
        )

    if len(features) < 50:
        raise ValueError(
            f"Insufficient historical games to train XGBoost model (found {len(features)} eligible rows)."
        )

    summary = {
        "total_eligible_games": len(features),
        "league_counts": dict(league_counts),
        "date_range_utc": [first_date, last_date],
        "min_prior_games": min_prior_games,
        "rolling_window": window,
    }
    return np.asarray(features, dtype=float), np.asarray(targets, dtype=int), summary


def build_and_load_xgb_model(
    force_retrain: bool = False,
    db_path: str | Path | None = None,
) -> xgb.XGBClassifier:
    """Train on real chronological SQLite games or load the saved XGBoost model."""
    global _CACHED_MODEL

    model = xgb.XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.80,
        colsample_bytree=0.85,
        min_child_weight=8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        eval_metric="logloss",
        random_state=42,
    )

    if MODEL_PATH.is_file() and not force_retrain:
        try:
            model.load_model(str(MODEL_PATH))
            _CACHED_MODEL = model
            return model
        except Exception as exc:
            logger.warning("Failed to load existing XGBoost model, retraining: %s", exc)

    X, y, ds_summary = build_historical_dataset_from_db(db_path=db_path)

    # Strict chronological 80/20 train/holdout split (no future leakage)
    split_idx = int(len(X) * 0.80)
    X_train, X_val = X[:split_idx], X[split_idx:]
    y_train, y_val = y[:split_idx], y[split_idx:]

    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    model.save_model(str(MODEL_PATH))

    val_probs = model.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= 0.5).astype(int)
    accuracy = float(np.mean(val_preds == y_val))
    brier = float(np.mean((val_probs - y_val) ** 2))
    eps = 1e-15
    val_probs_clipped = np.clip(val_probs, eps, 1.0 - eps)
    log_loss = float(
        -np.mean(
            y_val * np.log(val_probs_clipped)
            + (1 - y_val) * np.log(1 - val_probs_clipped)
        )
    )

    feature_importances = {
        name: round(float(imp), 4)
        for name, imp in zip(FEATURE_NAMES, model.feature_importances_)
    }

    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": "real_sqlite_historical_games",
        "split_method": "chronological_80_20",
        "training_samples": int(len(X_train)),
        "validation_samples": int(len(X_val)),
        "validation_accuracy_pct": round(accuracy * 100.0, 2),
        "validation_brier_score": round(brier, 4),
        "validation_log_loss": round(log_loss, 4),
        "feature_importances": feature_importances,
        "dataset_summary": ds_summary,
        "calibration": "chronological out-of-sample holdout on real NBA/NFL games",
    }
    try:
        META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("Could not write XGBoost metadata file: %s", exc)

    _CACHED_MODEL = model
    return model


def get_xgb_model() -> xgb.XGBClassifier:
    """Lazy-load the XGBoost model on first prediction."""
    global _CACHED_MODEL
    if _CACHED_MODEL is None:
        _CACHED_MODEL = build_and_load_xgb_model(force_retrain=False)
    return _CACHED_MODEL


def get_model_metadata() -> dict[str, Any]:
    """Return training metadata and out-of-sample holdout validation statistics."""
    if META_PATH.is_file():
        try:
            return json.loads(META_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {
        "status": "untrained",
        "data_source": "real_sqlite_historical_games",
        "training_samples": 0,
        "validation_samples": 0,
    }


def predict_xgb_home_win_prob(
    sport: str, hp: dict[str, Any], ap: dict[str, Any]
) -> float:
    """Predict Home Win Probability using the trained XGBoost model."""
    if "adjoe" in hp and "adjde" in hp and "adjoe" in ap and "adjde" in ap:
        home_net = hp["adjoe"] - hp["adjde"]
        away_net = ap["adjoe"] - ap["adjde"]
        net_diff = home_net - away_net
    else:
        h_pf = hp.get("avgPointsFor", hp.get("avgPoints", 0))
        h_pa = hp.get("avgPointsAgainst", 0)
        a_pf = ap.get("avgPointsFor", ap.get("avgPoints", 0))
        a_pa = ap.get("avgPointsAgainst", 0)
        scale = _sport_scale(sport)
        net_diff = ((h_pf - h_pa) - (a_pf - a_pa)) * scale

    shooting_diff = hp.get("fieldGoalPct", 45.0) - ap.get("fieldGoalPct", 45.0)
    tov_diff = ap.get("avgTurnovers", 13.0) - hp.get("avgTurnovers", 13.0)
    reb_diff = hp.get("avgRebounds", 38.0) - ap.get("avgRebounds", 38.0)
    home_adv_norm = 1.2 if sport.upper() in ("CBB", "CFB") else 1.0

    X_row = np.array(
        [[net_diff, shooting_diff, tov_diff, reb_diff, home_adv_norm]], dtype=float
    )
    model = get_xgb_model()
    prob = float(model.predict_proba(X_row)[0][1])
    return round(prob, 4)


if __name__ == "__main__":
    build_and_load_xgb_model(force_retrain=True)
    print(json.dumps(get_model_metadata(), indent=2))
