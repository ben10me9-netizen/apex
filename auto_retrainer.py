"""Apex Quant v4 — Automatic Background Self-Retraining Brain Loop.

Runs automatically inside the web server as a lightweight daemon thread.
Checks every 6 hours whether the XGBoost prop models (`models/prop_ml_v3.joblib`),
historical DvP matrix (`.cache/context_brain_v1.json`), or empirical SGP
correlation matrix (`.cache/sgp_correlations_v1.json`) are older than 7 days
(or missing) and refreshes + hot-reloads them automatically with zero downtime.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / ".cache" / "auto_retrain_state.json"
RETRAIN_INTERVAL_DAYS = 7.0
CHECK_POLL_SECONDS = 6 * 3600  # check every 6 hours

_THREAD_STARTED = False
_LOCK = threading.Lock()


def _read_state() -> dict[str, Any]:
    if STATE_FILE.is_file():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def _write_state(state: dict[str, Any]) -> None:
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception:
        pass


def _is_stale(path: Path, max_age_days: float = RETRAIN_INTERVAL_DAYS) -> bool:
    if not path.is_file():
        return True
    age_sec = time.time() - path.stat().st_mtime
    return age_sec >= (max_age_days * 86400.0)


def check_and_retrain_if_needed(force: bool = False) -> dict[str, Any]:
    """Refresh stale DvP, SGP correlation, and XGBoost prop artifacts automatically."""
    import context_brain
    import prop_ml_engine
    import sgp_engine

    now = datetime.now(timezone.utc)
    state = _read_state()
    state["last_checked_at"] = now.isoformat()
    state["mode"] = "Automatic Background Daemon (every 7 days)"

    needs_ml = force or _is_stale(prop_ml_engine.PROP_ML_ARTIFACT)
    needs_dvp = force or _is_stale(context_brain.DVP_CACHE_PATH)
    needs_sgp = force or _is_stale(sgp_engine.SGP_CORR_CACHE_PATH)

    if not (needs_ml or needs_dvp or needs_sgp):
        if prop_ml_engine.PROP_ML_ARTIFACT.is_file():
            mtime = datetime.fromtimestamp(prop_ml_engine.PROP_ML_ARTIFACT.stat().st_mtime, tz=timezone.utc)
            state["last_retrained_at"] = state.get("last_retrained_at") or mtime.isoformat()
            state["next_retrain_due"] = (mtime + timedelta(days=RETRAIN_INTERVAL_DAYS)).isoformat()
        state["status"] = "Up to date"
        _write_state(state)
        return state

    state["status"] = "Retraining in background..."
    _write_state(state)

    refreshed: list[str] = []
    errors: list[str] = []

    if needs_dvp:
        try:
            context_brain.load_historical_dvp_matrix(force_refresh=True)
            refreshed.append("DvP Matrix")
        except Exception as exc:
            errors.append(f"DvP: {exc}")

    if needs_sgp:
        try:
            sgp_engine.load_empirical_correlations(force_refresh=True)
            refreshed.append("SGP Correlations")
        except Exception as exc:
            errors.append(f"SGP: {exc}")

    if needs_ml:
        try:
            prop_ml_engine.train_and_evaluate_prop_models()
            refreshed.append("XGBoost Prop & Minutes Models")
        except Exception as exc:
            errors.append(f"Prop ML: {exc}")

    finished = datetime.now(timezone.utc)
    state["last_retrained_at"] = finished.isoformat()
    state["next_retrain_due"] = (finished + timedelta(days=RETRAIN_INTERVAL_DAYS)).isoformat()
    state["last_refreshed_components"] = refreshed
    state["last_errors"] = errors
    state["status"] = "Completed" if not errors else f"Partial ({len(errors)} warnings)"
    _write_state(state)
    logger.info("Auto-retrain cycle finished: refreshed=%s errors=%s", refreshed, errors)
    return state


def get_auto_retrain_status() -> dict[str, Any]:
    """Return current automatic retraining daemon status for the UI."""
    import prop_ml_engine

    state = _read_state()
    if not state.get("last_retrained_at") and prop_ml_engine.PROP_ML_ARTIFACT.is_file():
        mtime = datetime.fromtimestamp(prop_ml_engine.PROP_ML_ARTIFACT.stat().st_mtime, tz=timezone.utc)
        state["last_retrained_at"] = mtime.isoformat()
        state["next_retrain_due"] = (mtime + timedelta(days=RETRAIN_INTERVAL_DAYS)).isoformat()
    state.setdefault("mode", "Automatic Background Daemon (every 7 days)")
    state.setdefault("status", "Active & Monitoring")
    state["daemon_running"] = _THREAD_STARTED
    return state


def start_auto_retrain_daemon(initial_delay_seconds: float = 15.0) -> None:
    """Start the non-blocking background auto-retrain thread once per process."""
    global _THREAD_STARTED
    with _LOCK:
        if _THREAD_STARTED:
            return
        _THREAD_STARTED = True

    def _loop() -> None:
        time.sleep(max(1.0, initial_delay_seconds))
        while True:
            try:
                check_and_retrain_if_needed(force=False)
            except Exception as exc:
                logger.debug("Auto-retrain loop error: %s", exc)
            time.sleep(CHECK_POLL_SECONDS)

    t = threading.Thread(target=_loop, name="apex-auto-retrain", daemon=True)
    t.start()
