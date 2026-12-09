from __future__ import annotations

from math import exp, log
from typing import Iterable


MIN_CALIBRATION_TRAINING_SIZE = 50


class PlattCalibrator:
    def __init__(self, regularization: float = 0.1):
        if regularization < 0:
            raise ValueError("regularization must be non-negative")
        self.regularization = regularization
        self.slope = 1.0
        self.intercept = 0.0
        self.fitted = False

    def fit(
        self,
        probabilities: Iterable[float],
        outcomes: Iterable[int],
    ) -> PlattCalibrator:
        probability_values = list(probabilities)
        outcome_values = list(outcomes)
        if len(probability_values) != len(outcome_values):
            raise ValueError("probabilities and outcomes must have equal lengths")
        if len(probability_values) < MIN_CALIBRATION_TRAINING_SIZE:
            raise ValueError(
                f"at least {MIN_CALIBRATION_TRAINING_SIZE} training rows are required"
            )
        if any(not 0 <= value <= 1 for value in probability_values):
            raise ValueError("probabilities must be between zero and one")
        if any(value not in (0, 1) for value in outcome_values):
            raise ValueError("outcomes must be binary")
        if len(set(outcome_values)) != 2:
            raise ValueError("training outcomes must contain both classes")

        logits = [
            log(min(max(value, 1e-6), 1 - 1e-6) /
                (1 - min(max(value, 1e-6), 1 - 1e-6)))
            for value in probability_values
        ]
        slope = 1.0
        intercept = 0.0
        for _ in range(100):
            gradient_slope = self.regularization * (slope - 1.0)
            gradient_intercept = self.regularization * intercept
            hessian_slope = self.regularization
            hessian_cross = 0.0
            hessian_intercept = self.regularization
            for logit, outcome in zip(logits, outcome_values):
                fitted = _sigmoid(slope * logit + intercept)
                variance = fitted * (1 - fitted)
                residual = fitted - outcome
                gradient_slope += residual * logit
                gradient_intercept += residual
                hessian_slope += variance * logit * logit
                hessian_cross += variance * logit
                hessian_intercept += variance
            determinant = (
                hessian_slope * hessian_intercept
                - hessian_cross * hessian_cross
            )
            if determinant <= 1e-12:
                break
            step_slope = (
                hessian_intercept * gradient_slope
                - hessian_cross * gradient_intercept
            ) / determinant
            step_intercept = (
                hessian_slope * gradient_intercept
                - hessian_cross * gradient_slope
            ) / determinant
            slope -= step_slope
            intercept -= step_intercept
            if abs(step_slope) + abs(step_intercept) < 1e-8:
                break

        self.slope = slope
        self.intercept = intercept
        self.fitted = True
        return self

    def predict(self, probabilities: Iterable[float]) -> list[float]:
        if not self.fitted:
            raise ValueError("calibrator must be fitted on training data first")
        return [
            _sigmoid(
                self.slope
                * log(
                    min(max(value, 1e-6), 1 - 1e-6)
                    / (1 - min(max(value, 1e-6), 1 - 1e-6))
                )
                + self.intercept
            )
            for value in probabilities
        ]


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + exp(-value))
    exponent = exp(value)
    return exponent / (1 + exponent)


def calibration_summary(
    probabilities: Iterable[float],
    outcomes: Iterable[int],
    bins: int = 10,
) -> dict:
    probability_values = list(probabilities)
    outcome_values = list(outcomes)
    if len(probability_values) != len(outcome_values):
        raise ValueError("probabilities and outcomes must have equal lengths")
    if bins < 1:
        raise ValueError("bins must be greater than zero")
    if not probability_values:
        return {"available": False, "sample_size": 0, "ece": None, "bins": []}

    result_bins = []
    weighted_error = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        selected = [
            (probability, outcome)
            for probability, outcome in zip(probability_values, outcome_values)
            if lower <= probability < upper
            or (index == bins - 1 and probability == 1)
        ]
        if not selected:
            continue
        average_probability = sum(item[0] for item in selected) / len(selected)
        observed_rate = sum(item[1] for item in selected) / len(selected)
        weighted_error += (
            abs(average_probability - observed_rate)
            * len(selected)
            / len(probability_values)
        )
        result_bins.append({
            "lower": lower,
            "upper": upper,
            "count": len(selected),
            "mean_probability": average_probability,
            "observed_rate": observed_rate,
        })
    return {
        "available": True,
        "sample_size": len(probability_values),
        "ece": weighted_error,
        "bins": result_bins,
    }
