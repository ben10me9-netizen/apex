from math import isfinite
from typing import Mapping


RECENCY_BUCKETS = ("current", "previous", "two_seasons", "older")


def recency_weighted_mean(
    season_values: Mapping[str, float],
    weights: Mapping[str, float],
) -> float | None:
    for bucket in RECENCY_BUCKETS:
        weight = weights.get(bucket, 0.0)
        if not isfinite(weight) or weight < 0:
            raise ValueError("Recency weights must be finite and non-negative")

    available = {}
    for bucket in RECENCY_BUCKETS:
        value = season_values.get(bucket)
        weight = weights.get(bucket, 0.0)
        if value is None or not isfinite(value):
            continue
        if weight > 0:
            available[bucket] = (value, weight)

    total_weight = sum(weight for _, weight in available.values())
    if total_weight <= 0:
        return None
    return sum(value * weight for value, weight in available.values()) / total_weight
