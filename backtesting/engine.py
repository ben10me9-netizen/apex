from __future__ import annotations

from collections import defaultdict
from math import sqrt
import sqlite3
from statistics import mean
from typing import Any

from analysis.engine import AnalysisEngine
from backtesting.calibration import (
    MIN_CALIBRATION_TRAINING_SIZE,
    PlattCalibrator,
    calibration_summary,
)
from backtesting.metrics import brier_score, log_loss
from simulation.game import simulate_game


DEFAULT_TEST_GAMES = 300
DEFAULT_SIMULATIONS = 1000
MIN_CALIBRATION_HOLDOUT_SIZE = 30


def _classification_metrics(
    records: list[dict[str, Any]],
    probability_key: str,
) -> dict[str, Any]:
    eligible = [
        row for row in records
        if row["outcome"] in (0, 1) and row.get(probability_key) is not None
    ]
    if not eligible:
        return {
            "evaluated_games": 0,
            "accuracy": None,
            "brier_score": None,
            "log_loss": None,
            "calibration": calibration_summary([], []),
        }
    probabilities = [row[probability_key] for row in eligible]
    outcomes = [row["outcome"] for row in eligible]
    correct = sum(
        (probability >= 0.5) == bool(outcome)
        for probability, outcome in zip(probabilities, outcomes)
    )
    return {
        "evaluated_games": len(eligible),
        "accuracy": correct / len(eligible),
        "brier_score": brier_score(probabilities, outcomes),
        "log_loss": log_loss(probabilities, outcomes),
        "calibration": calibration_summary(probabilities, outcomes),
    }


def _score_metrics(records: list[dict[str, Any]], prefix: str) -> dict[str, Any]:
    eligible = [
        row for row in records
        if row.get(f"{prefix}_home_score") is not None
        and row.get(f"{prefix}_away_score") is not None
    ]
    if not eligible:
        return {
            "score_evaluated_games": 0,
            "score_mae": None,
            "score_rmse": None,
            "score_bias": None,
            "home_score_mae": None,
            "away_score_mae": None,
            "home_score_bias": None,
            "away_score_bias": None,
        }
    home_errors = [
        row[f"{prefix}_home_score"] - row["actual_home_score"]
        for row in eligible
    ]
    away_errors = [
        row[f"{prefix}_away_score"] - row["actual_away_score"]
        for row in eligible
    ]
    errors = home_errors + away_errors
    return {
        "score_evaluated_games": len(eligible),
        "score_mae": mean(abs(error) for error in errors),
        "score_rmse": sqrt(mean(error * error for error in errors)),
        "score_bias": mean(errors),
        "home_score_mae": mean(abs(error) for error in home_errors),
        "away_score_mae": mean(abs(error) for error in away_errors),
        "home_score_bias": mean(home_errors),
        "away_score_bias": mean(away_errors),
    }


def _model_metrics(
    records: list[dict[str, Any]],
    probability_key: str,
    prefix: str,
) -> dict[str, Any]:
    return {
        **_classification_metrics(records, probability_key),
        **_score_metrics(records, prefix),
    }


def _season_key(league: str, event_date: str | None) -> str:
    if not event_date:
        return "unassigned"
    year = AnalysisEngine._season_start_year(league, event_date)
    return AnalysisEngine._season_label(league, year)


def _calibration_evaluation(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    eligible = [
        row for row in records if row["outcome"] in (0, 1)
    ]
    split_index = int(len(eligible) * 0.70)
    if split_index < len(eligible):
        holdout_start = eligible[split_index]["event_date_utc"]
        training = [
            row for row in eligible
            if row["event_date_utc"] < holdout_start
        ]
        holdout = [
            row for row in eligible
            if row["event_date_utc"] >= holdout_start
        ]
    else:
        training = eligible
        holdout = []
    result: dict[str, Any] = {
        "available": False,
        "method": "Platt scaling fitted only on earlier rolling-origin predictions",
        "training_size": len(training),
        "holdout_size": len(holdout),
        "calibrated_metrics": None,
        "raw_holdout_metrics": None,
        "reason": None,
    }
    if len(training) < MIN_CALIBRATION_TRAINING_SIZE:
        result["reason"] = (
            f"Need at least {MIN_CALIBRATION_TRAINING_SIZE} earlier predictions "
            "to fit calibration."
        )
        return result
    if len(holdout) < MIN_CALIBRATION_HOLDOUT_SIZE:
        result["reason"] = (
            f"Need at least {MIN_CALIBRATION_HOLDOUT_SIZE} later predictions "
            "to evaluate calibration."
        )
        return result
    training_probabilities = [row["model_home_probability"] for row in training]
    training_outcomes = [row["outcome"] for row in training]
    if len(set(training_outcomes)) < 2:
        result["reason"] = "Calibration training data contains only one outcome class."
        return result

    calibrator = PlattCalibrator().fit(
        training_probabilities, training_outcomes
    )
    holdout_probabilities = [row["model_home_probability"] for row in holdout]
    holdout_outcomes = [row["outcome"] for row in holdout]
    calibrated_probabilities = calibrator.predict(holdout_probabilities)
    raw_metrics = {
        "brier_score": brier_score(holdout_probabilities, holdout_outcomes),
        "log_loss": log_loss(holdout_probabilities, holdout_outcomes),
        "calibration": calibration_summary(holdout_probabilities, holdout_outcomes),
    }
    calibrated_metrics = {
        "brier_score": brier_score(calibrated_probabilities, holdout_outcomes),
        "log_loss": log_loss(calibrated_probabilities, holdout_outcomes),
        "calibration": calibration_summary(
            calibrated_probabilities, holdout_outcomes
        ),
    }
    result.update({
        "available": True,
        "slope": calibrator.slope,
        "intercept": calibrator.intercept,
        "training_first_date": training[0]["event_date_utc"],
        "training_last_date": training[-1]["event_date_utc"],
        "holdout_first_date": holdout[0]["event_date_utc"],
        "holdout_last_date": holdout[-1]["event_date_utc"],
        "raw_holdout_metrics": raw_metrics,
        "calibrated_metrics": calibrated_metrics,
        "brier_improvement": raw_metrics["brier_score"] - calibrated_metrics["brier_score"],
        "log_loss_improvement": raw_metrics["log_loss"] - calibrated_metrics["log_loss"],
        "reason": None,
    })
    return result


def evaluate_recent_games(
    league: str,
    test_games: int = DEFAULT_TEST_GAMES,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int | None = 42,
    engine: AnalysisEngine | None = None,
) -> dict[str, Any]:
    league = league.lower()
    if league not in ("nba", "nfl"):
        raise ValueError("league must be nba or nfl")
    if test_games < 1 or test_games > 10000:
        raise ValueError("test_games must be between 1 and 10000")
    if simulations < 1 or simulations > 10000:
        raise ValueError("simulations must be between 1 and 10000")

    analysis_engine = engine or AnalysisEngine()
    connection = sqlite3.connect(
        analysis_engine.database_path.as_uri() + "?mode=ro", uri=True
    )
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        games = connection.execute(
            """SELECT e.event_id, e.event_date_utc, e.score_home, e.score_away
               FROM events e
               JOIN leagues l ON l.league_id=e.league_id
               WHERE l.league_key=?
                 AND lower(coalesce(e.status,'')) LIKE '%final%'
                 AND e.score_home IS NOT NULL AND e.score_away IS NOT NULL
               ORDER BY e.event_date_utc DESC, e.event_id DESC
               LIMIT ?""",
            (league, test_games),
        ).fetchall()
    finally:
        connection.close()

    chronological_games = list(reversed(games))
    records: list[dict[str, Any]] = []
    skipped_details: list[dict[str, Any]] = []
    skipped_by_reason: dict[str, int] = defaultdict(int)
    season_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sample_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ties_excluded_from_probability_metrics = 0

    for index, game in enumerate(chronological_games):
        prediction = simulate_game(
            game["event_id"],
            league,
            simulations=simulations,
            seed=None if seed is None else seed + index,
            engine=analysis_engine,
        )
        season = _season_key(league, game["event_date_utc"])
        if not prediction["available"]:
            reason = prediction.get("warning", "Prediction unavailable.")
            skipped_by_reason[reason] += 1
            skipped_details.append({
                "event_id": game["event_id"],
                "event_date_utc": game["event_date_utc"],
                "season": season,
                "reason": reason,
            })
            season_rows[season].append({"available": False})
            continue

        model_home_probability = prediction["probabilities"]["home_win"]
        baseline_home_probability = prediction["simple_baseline"]["home_win_probability"]
        is_tie = game["score_home"] == game["score_away"]
        row = {
            "event_id": game["event_id"],
            "event_date_utc": game["event_date_utc"],
            "season": season,
            "outcome": (
                None if is_tie else int(game["score_home"] > game["score_away"])
            ),
            "model_home_probability": model_home_probability,
            "baseline_home_probability": baseline_home_probability,
            "model_home_score": prediction["game_projection"]["home_score"]["mean"],
            "model_away_score": prediction["game_projection"]["away_score"]["mean"],
            "baseline_home_score": prediction["simple_baseline"]["home_score"],
            "baseline_away_score": prediction["simple_baseline"]["away_score"],
            "actual_home_score": game["score_home"],
            "actual_away_score": game["score_away"],
            "minimum_prior_team_games": min(
                prediction["home_team"]["prior_games"],
                prediction["away_team"]["prior_games"],
            ),
        }
        records.append(row)
        season_rows[season].append(row)
        sample_bucket = (
            "3-4" if row["minimum_prior_team_games"] < 5
            else "5-9" if row["minimum_prior_team_games"] < 10
            else "10-19" if row["minimum_prior_team_games"] < 20
            else "20+"
        )
        sample_rows[sample_bucket].append(row)
        if is_tie:
            ties_excluded_from_probability_metrics += 1

    evaluated_records = [row for row in records if row["outcome"] in (0, 1)]
    model_metrics = _model_metrics(
        records, "model_home_probability", "model"
    )
    baseline_metrics = _model_metrics(
        records, "baseline_home_probability", "baseline"
    )
    per_season = {}
    for season in sorted(season_rows):
        season_records = season_rows[season]
        available_records = [
            row for row in season_records if row.get("event_id") is not None
        ]
        per_season[season] = {
            "eligible_games": len(season_records),
            "predicted_games": len(available_records),
            "skipped_games": sum(
                not row.get("event_id") for row in season_records
            ),
            "model": _model_metrics(
                available_records, "model_home_probability", "model"
            ),
            "simple_baseline": _model_metrics(
                available_records, "baseline_home_probability", "baseline"
            ),
        }

    calibration = _calibration_evaluation(evaluated_records)
    sample_size_effects = {
        bucket: {
            "games": len(rows),
            "model": _model_metrics(rows, "model_home_probability", "model"),
            "simple_baseline": _model_metrics(
                rows, "baseline_home_probability", "baseline"
            ),
        }
        for bucket, rows in sample_rows.items()
    }
    for row in records:
        row.pop("outcome", None)
        row.pop("minimum_prior_team_games", None)

    return {
        "available": bool(evaluated_records),
        "league": league,
        "method": "rolling-origin; each prediction uses only completed games before the target timestamp",
        "test_games_requested": test_games,
        "eligible_games_considered": len(chronological_games),
        "predicted_games": len(records),
        "evaluated_games": len(evaluated_records),
        "skipped_games": len(skipped_details),
        "skipped_by_reason": dict(skipped_by_reason),
        "skipped_game_details": skipped_details,
        "ties_excluded_from_probability_metrics": ties_excluded_from_probability_metrics,
        "model": model_metrics,
        "simple_baseline": baseline_metrics,
        "recency_weighted_vs_simple_baseline": {
            "brier_improvement": (
                baseline_metrics["brier_score"] - model_metrics["brier_score"]
                if model_metrics["brier_score"] is not None
                and baseline_metrics["brier_score"] is not None
                else None
            ),
            "log_loss_improvement": (
                baseline_metrics["log_loss"] - model_metrics["log_loss"]
                if model_metrics["log_loss"] is not None
                and baseline_metrics["log_loss"] is not None
                else None
            ),
            "score_mae_improvement": (
                baseline_metrics["score_mae"] - model_metrics["score_mae"]
                if model_metrics["score_mae"] is not None
                and baseline_metrics["score_mae"] is not None
                else None
            ),
            "interpretation": "Positive values favor the recency-weighted model; this comparison is descriptive, not a significance test.",
        },
        "per_season": per_season,
        "sample_size_effects": sample_size_effects,
        "calibration": calibration,
        "chronological_order": "ascending",
        "future_data_leakage_prevented": True,
        "market_odds_available": False,
        "predictions": records,
        "limitations": [
            "The simulation is an uncalibrated score baseline; calibration is evaluated separately on a later chronological holdout.",
            "The simple baseline uses unweighted pre-game home/away scoring averages.",
            "Monte Carlo probabilities have simulation error and results depend on the simulation count.",
            "No betting odds, injuries, or confirmed lineups are included.",
            "Performance differences do not establish that recency weights improve generally; results require repeated validation.",
        ],
    }
