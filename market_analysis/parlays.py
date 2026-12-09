from __future__ import annotations

from math import prod

from market_analysis.odds import validate_probability


def combined_american_odds(american_prices: list[float]) -> float:
    if not american_prices:
        raise ValueError("at least one American price is required")
    from market_analysis.odds import american_to_decimal

    decimal_combined = prod(american_to_decimal(price) for price in american_prices)
    if decimal_combined <= 1:
        raise ValueError("combined decimal odds must be greater than one")
    if decimal_combined >= 2:
        return round((decimal_combined - 1) * 100)
    return round(-100 / (decimal_combined - 1))


def independence_approximation(probabilities: list[float]) -> dict:
    if not probabilities:
        raise ValueError("at least one probability is required")
    validated = [
        validate_probability(probability, f"leg_{index}_probability")
        for index, probability in enumerate(probabilities)
    ]
    combined = prod(validated)
    return {
        "combined_probability": combined,
        "method": "independence_approximation",
        "correlation_adjusted": False,
        "limitation": (
            "Shared-game and market correlations are not modeled. This estimate "
            "may be materially inaccurate."
        ),
    }
