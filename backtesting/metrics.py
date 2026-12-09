from math import log
from typing import Iterable


def brier_score(probabilities: Iterable[float], outcomes: Iterable[int]) -> float:
    probability_list = list(probabilities)
    outcome_list = list(outcomes)
    if len(probability_list) != len(outcome_list) or not probability_list:
        raise ValueError("probabilities and outcomes must have equal non-zero lengths")
    if any(probability < 0 or probability > 1 for probability in probability_list):
        raise ValueError("probabilities must be between zero and one")
    if any(outcome not in (0, 1) for outcome in outcome_list):
        raise ValueError("binary outcomes must be zero or one")
    return sum(
        (probability - outcome) ** 2
        for probability, outcome in zip(probability_list, outcome_list)
    ) / len(probability_list)


def log_loss(probabilities: Iterable[float], outcomes: Iterable[int]) -> float:
    probability_list = list(probabilities)
    outcome_list = list(outcomes)
    if len(probability_list) != len(outcome_list) or not probability_list:
        raise ValueError("probabilities and outcomes must have equal non-zero lengths")
    epsilon = 1e-15
    losses = []
    for probability, outcome in zip(probability_list, outcome_list):
        if probability < 0 or probability > 1:
            raise ValueError("probabilities must be between zero and one")
        if outcome not in (0, 1):
            raise ValueError("binary outcomes must be zero or one")
        p = min(max(probability, epsilon), 1 - epsilon)
        losses.append(-(outcome * log(p) + (1 - outcome) * log(1 - p)))
    return sum(losses) / len(losses)


def chronological_split(
    rows: list[dict],
    date_key: str,
    train_fraction: float,
) -> tuple[list[dict], list[dict]]:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    ordered = sorted(rows, key=lambda row: str(row[date_key]))
    split = int(len(ordered) * train_fraction)
    return ordered[:split], ordered[split:]
