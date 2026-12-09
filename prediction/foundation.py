from dataclasses import dataclass
from math import exp, log
from typing import Iterable

from analysis.recency import recency_weighted_mean


@dataclass(frozen=True)
class PredictionResult:
    prediction_type: str
    value: float | None
    confidence: str
    uncertainty: dict[str, float | None]
    limitations: list[str]
    synthetic_test_only: bool = False


def guarded_probability(
    probability: float | None,
    sample_size: int,
) -> PredictionResult:
    if probability is not None and not 0 <= probability <= 1:
        raise ValueError("probability must be between zero and one")
    if probability is None or sample_size < 1:
        return PredictionResult(
            prediction_type="probability",
            value=None,
            confidence="none",
            uncertainty={"low": None, "high": None},
            limitations=[
                "No validated statistical sample is available.",
                "A probability cannot be inferred or claimed.",
            ],
        )
    return PredictionResult(
        prediction_type="probability",
        value=probability,
        confidence="low" if sample_size < 30 else "medium",
        uncertainty={"low": max(0.0, probability - 0.10), "high": min(1.0, probability + 0.10)},
        limitations=["Synthetic or low-quality estimates require external validation."],
    )


def expected_value(
    probability: float | None,
    decimal_odds: float | None,
) -> float | None:
    if probability is None or decimal_odds is None:
        return None
    if probability < 0 or probability > 1:
        raise ValueError("probability must be between zero and one")
    if decimal_odds <= 1:
        raise ValueError("decimal odds must be greater than one")
    return probability * (decimal_odds - 1) - (1 - probability)


def recency_weighted_projection(
    season_averages: dict[str, float],
    recency_weights: dict[str, float],
    sample_size: int,
) -> PredictionResult:
    value = recency_weighted_mean(season_averages, recency_weights)
    if value is None or sample_size < 1:
        return PredictionResult(
            prediction_type="recency_weighted_projection",
            value=None,
            confidence="none",
            uncertainty={"low": None, "high": None},
            limitations=["No usable historical sample is available."],
        )
    return PredictionResult(
        prediction_type="recency_weighted_projection",
        value=value,
        confidence="low" if sample_size < 30 else "medium",
        uncertainty={"low": None, "high": None},
        limitations=[
            "Experimental recency-weighted baseline; not a calibrated prediction.",
            "Uncertainty intervals require a validated model and sufficient data.",
        ],
    )
