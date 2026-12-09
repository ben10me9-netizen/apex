from __future__ import annotations

from math import isfinite
from typing import Literal


OddsFormat = Literal["american", "decimal"]


def _finite_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    number = float(value)
    if not isfinite(number):
        raise ValueError(f"{name} must be a finite number")
    return number


def validate_probability(value: float, name: str = "probability") -> float:
    number = _finite_number(value, name)
    if not 0 <= number <= 1:
        raise ValueError(f"{name} must be between zero and one")
    return number


def american_to_decimal(odds: float) -> float:
    value = _finite_number(odds, "American odds")
    if value == 0:
        raise ValueError("American odds cannot be zero")
    if value > 0:
        return 1 + value / 100
    return 1 + 100 / abs(value)


def decimal_to_american(odds: float) -> int:
    value = _finite_number(odds, "decimal odds")
    if value <= 1:
        raise ValueError("decimal odds must be greater than one")
    if value >= 2:
        return round((value - 1) * 100)
    return round(-100 / (value - 1))


def to_decimal_odds(odds: float, odds_format: OddsFormat) -> float:
    if odds_format == "american":
        return american_to_decimal(odds)
    if odds_format == "decimal":
        value = _finite_number(odds, "decimal odds")
        if value <= 1:
            raise ValueError("decimal odds must be greater than one")
        return value
    raise ValueError("odds_format must be 'american' or 'decimal'")


def implied_probability(odds: float, odds_format: OddsFormat) -> float:
    return 1 / to_decimal_odds(odds, odds_format)


def vig_adjusted_probabilities(
    odds_by_outcome: dict[str, float],
    odds_format: OddsFormat,
) -> dict[str, float]:
    if len(odds_by_outcome) < 2:
        raise ValueError("at least two outcome prices are required to remove vig")
    raw = {
        outcome: implied_probability(price, odds_format)
        for outcome, price in odds_by_outcome.items()
    }
    overround = sum(raw.values())
    if overround <= 0:
        raise ValueError("implied probabilities must have a positive sum")
    return {outcome: probability / overround for outcome, probability in raw.items()}


def break_even_odds(
    win_probability: float,
    push_probability: float = 0,
) -> dict[str, float | int | None]:
    win_probability = validate_probability(win_probability, "win_probability")
    push_probability = validate_probability(push_probability, "push_probability")
    if win_probability + push_probability > 1:
        raise ValueError("win and push probabilities cannot sum above one")
    if win_probability == 0:
        return {"decimal": None, "american": None}
    decimal_odds = (1 - push_probability) / win_probability
    if decimal_odds < 1:
        raise ValueError("probabilities imply invalid break-even odds")
    american_odds = (
        decimal_to_american(decimal_odds) if decimal_odds > 1 else None
    )
    return {"decimal": decimal_odds, "american": american_odds}


def expected_value_per_unit(
    win_probability: float,
    decimal_odds: float,
    push_probability: float = 0,
) -> float:
    win_probability = validate_probability(win_probability, "win_probability")
    push_probability = validate_probability(push_probability, "push_probability")
    decimal_odds = _finite_number(decimal_odds, "decimal odds")
    if decimal_odds <= 1:
        raise ValueError("decimal odds must be greater than one")
    if win_probability + push_probability > 1:
        raise ValueError("win and push probabilities cannot sum above one")
    loss_probability = 1 - win_probability - push_probability
    return win_probability * (decimal_odds - 1) - loss_probability


def kelly_fraction(
    win_probability: float,
    decimal_odds: float,
    fraction: float = 0.25,
    push_probability: float = 0,
) -> float:
    win_probability = validate_probability(win_probability, "win_probability")
    push_probability = validate_probability(push_probability, "push_probability")
    fraction = validate_probability(fraction, "fraction")
    decimal_odds = _finite_number(decimal_odds, "decimal odds")
    if decimal_odds <= 1:
        raise ValueError("decimal odds must be greater than one")
    if win_probability + push_probability > 1:
        raise ValueError("win and push probabilities cannot sum above one")

    loss_probability = 1 - win_probability - push_probability
    decisive_probability = win_probability + loss_probability
    if decisive_probability == 0:
        return 0.0
    net_win = decimal_odds - 1
    full_kelly = (
        win_probability * net_win - loss_probability
    ) / (net_win * decisive_probability)
    return max(0.0, min(1.0, full_kelly)) * fraction


def american_odds_in_range(
    odds: float,
    minimum: float | None = None,
    maximum: float | None = None,
) -> bool:
    odds = _finite_number(odds, "American odds")
    if odds == 0:
        raise ValueError("American odds cannot be zero")
    if minimum is not None:
        minimum = _finite_number(minimum, "minimum American odds")
    if maximum is not None:
        maximum = _finite_number(maximum, "maximum American odds")
    if minimum is not None and maximum is not None and minimum > maximum:
        raise ValueError("minimum American odds cannot exceed maximum American odds")
    if minimum is not None and odds < minimum:
        return False
    if maximum is not None and odds > maximum:
        return False
    return True
