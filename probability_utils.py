import math
import zlib


MARKET_BLEND_WEIGHT = 0.55


def american_to_implied_probability(odds):
    value = float(odds)
    if not math.isfinite(value) or value == 0:
        raise ValueError("American odds must be a finite non-zero number")
    if value > 0:
        return 100.0 / (value + 100.0)
    return abs(value) / (abs(value) + 100.0)


def devig_power(implied_a, implied_b):
    """
    Power devigging method (Buchdahl/Clarke). Solves implied_a^k + implied_b^k = 1.
    Eliminates favorite-longshot bias by removing more vig from heavy underdogs.
    """
    if abs(implied_a - implied_b) < 1e-9:
        return 0.5, 0.5
    k = 1.05
    for _ in range(40):
        val = (implied_a**k) + (implied_b**k) - 1.0
        if abs(val) < 1e-12:
            break
        deriv = (implied_a**k) * math.log(implied_a) + (implied_b**k) * math.log(implied_b)
        if abs(deriv) < 1e-12:
            break
        k -= val / deriv
    pa = implied_a**k
    pb = implied_b**k
    total = pa + pb
    return pa / total, pb / total


def devig_two_way_probabilities(odds_a, odds_b, method="power"):
    """
    Devigs two-way market odds into true fair probabilities.
    
    Methods:
      - 'power' (default): Solves for exponential power k (Buchdahl/Clarke) to correct
        for the favorite-longshot bias.
      - 'additive' / 'proportional': Standard proportional normalization.
    """
    implied_a = american_to_implied_probability(odds_a)
    implied_b = american_to_implied_probability(odds_b)
    total = implied_a + implied_b
    if total <= 0:
        raise ValueError("Two-way odds must imply a positive combined probability")

    if method in ("additive", "proportional"):
        return implied_a / total, implied_b / total

    # Default: Power devigging
    try:
        return devig_power(implied_a, implied_b)
    except Exception:
        return implied_a / total, implied_b / total


def normalize_two_way_probabilities(probability_a, probability_b):
    probability_a = float(probability_a)
    probability_b = float(probability_b)
    if (
        not math.isfinite(probability_a)
        or not math.isfinite(probability_b)
        or probability_a < 0.0
        or probability_b < 0.0
    ):
        raise ValueError("Two-way probabilities must be finite and non-negative")
    total = probability_a + probability_b
    if total <= 0.0:
        raise ValueError("Two-way probabilities must have a positive sum")
    return probability_a / total, probability_b / total


def blend_two_way_probabilities(
    model_a, model_b, odds_a, odds_b, market_weight=MARKET_BLEND_WEIGHT
):
    model_a, model_b = normalize_two_way_probabilities(model_a, model_b)
    market_a, market_b = devig_two_way_probabilities(odds_a, odds_b)
    return (
        blend_with_market(model_a, market_a, market_weight),
        blend_with_market(model_b, market_b, market_weight),
    )


def blend_with_market(model_probability, market_probability, market_weight=MARKET_BLEND_WEIGHT):
    model_probability = float(model_probability)
    market_probability = float(market_probability)
    market_weight = float(market_weight)
    if not 0.0 <= model_probability <= 1.0:
        raise ValueError("Model probability must be between 0 and 1")
    if not 0.0 <= market_probability <= 1.0:
        raise ValueError("Market probability must be between 0 and 1")
    if not 0.0 <= market_weight <= 1.0:
        raise ValueError("Market weight must be between 0 and 1")
    return (1.0 - market_weight) * model_probability + market_weight * market_probability


def blend_with_two_way_market(model_probability, home_odds, away_odds, market_weight=MARKET_BLEND_WEIGHT):
    if home_odds is None or away_odds is None:
        return None
    home_market_probability, _ = devig_two_way_probabilities(home_odds, away_odds)
    return blend_with_market(model_probability, home_market_probability, market_weight)


def stable_seed(*parts):
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return zlib.crc32(payload) & 0xFFFFFFFF
