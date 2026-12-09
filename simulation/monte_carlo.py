from dataclasses import dataclass
import random
from statistics import mean, median
from typing import Iterable


@dataclass(frozen=True)
class DistributionSummary:
    count: int
    mean: float
    median: float
    p10: float
    p25: float
    p75: float
    p90: float


def percentile(values: list[float], percentile_value: float) -> float:
    if not values:
        raise ValueError("Cannot calculate percentile of empty values")
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile_value
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def summarize(values: Iterable[float]) -> DistributionSummary:
    samples = [float(value) for value in values]
    if not samples:
        raise ValueError("Simulation produced no values")
    return DistributionSummary(
        count=len(samples),
        mean=mean(samples),
        median=median(samples),
        p10=percentile(samples, 0.10),
        p25=percentile(samples, 0.25),
        p75=percentile(samples, 0.75),
        p90=percentile(samples, 0.90),
    )


def monte_carlo_normal(
    baseline: float,
    uncertainty: float,
    simulations: int = 10000,
    seed: int | None = None,
) -> DistributionSummary:
    if simulations < 1:
        raise ValueError("simulations must be greater than zero")
    if uncertainty < 0:
        raise ValueError("uncertainty cannot be negative")
    rng = random.Random(seed)
    values = [rng.gauss(baseline, uncertainty) for _ in range(simulations)]
    return summarize(values)
