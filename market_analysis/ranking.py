from __future__ import annotations

from collections.abc import Iterable
from math import isfinite
from typing import Any

from market_analysis.odds import (
    OddsFormat,
    break_even_odds,
    expected_value_per_unit,
    implied_probability,
    kelly_fraction,
    to_decimal_odds,
    validate_probability,
    vig_adjusted_probabilities,
)


def assess_candidate(
    *,
    market_type: str,
    side: str | None = None,
    market_line: float | None = None,
    requires_line: bool = True,
    candidate_id: str | None = None,
    offered_odds: float | None = None,
    opposing_odds: float | None = None,
    odds_format: OddsFormat = "american",
    model_probability: float | None = None,
    probability_status: str = "unavailable",
    push_probability: float = 0,
    sample_size: int = 0,
    market_backtest_validated: bool = False,
    market_backtest_samples: int = 0,
    minimum_sample_size: int = 30,
    minimum_market_backtest_samples: int = 100,
    quote_age_seconds: float | None = None,
    maximum_quote_age_seconds: float = 900,
    quote_source: str | None = None,
    bookmaker: str | None = None,
    market_period: str | None = None,
    quote_timestamp: str | None = None,
    required_data_complete: bool = False,
    availability_required: bool = False,
    availability_status: str | None = None,
    injury_information_required: bool = False,
    injury_status: str | None = None,
    fractional_kelly: float = 0.25,
) -> dict[str, Any]:
    if probability_status not in {"validated", "experimental", "unavailable"}:
        raise ValueError("probability_status must be validated, experimental, or unavailable")
    if sample_size < 0 or market_backtest_samples < 0:
        raise ValueError("sample sizes cannot be negative")
    if model_probability is not None:
        validate_probability(model_probability, "model_probability")
    validate_probability(push_probability, "push_probability")
    if model_probability is not None and model_probability + push_probability > 1:
        raise ValueError("win and push probabilities cannot sum above one")
    validate_probability(fractional_kelly, "fractional_kelly")
    if minimum_sample_size < 0 or minimum_market_backtest_samples < 0:
        raise ValueError("minimum sample sizes cannot be negative")
    if not isfinite(maximum_quote_age_seconds) or maximum_quote_age_seconds < 0:
        raise ValueError("maximum_quote_age_seconds must be finite and nonnegative")
    if quote_age_seconds is not None and (
        not isfinite(quote_age_seconds) or quote_age_seconds < 0
    ):
        raise ValueError("quote_age_seconds must be finite and nonnegative")
    if market_line is not None and (
        isinstance(market_line, bool)
        or not isinstance(market_line, (int, float))
        or not isfinite(float(market_line))
    ):
        raise ValueError("market_line must be a finite number or None")
    if odds_format not in {"american", "decimal"}:
        raise ValueError("odds_format must be 'american' or 'decimal'")
    if not 0 <= fractional_kelly <= 1:
        raise ValueError("fractional_kelly must be between zero and one")

    blockers: list[str] = []
    offered_decimal = None
    raw_implied_probability = None
    no_vig_probability = None
    probability_edge = None
    experimental_probability_edge = None
    if offered_odds is None:
        blockers.append("No real price is available for this side.")
    else:
        offered_decimal = to_decimal_odds(offered_odds, odds_format)
        raw_implied_probability = implied_probability(offered_odds, odds_format)
        if quote_age_seconds is None:
            blockers.append("The market quote timestamp is unavailable.")
        elif quote_age_seconds > maximum_quote_age_seconds:
            blockers.append(
                "The stored market quote is stale; refresh before evaluating it."
            )
    quote_fresh = (
        offered_decimal is not None
        and quote_age_seconds is not None
        and quote_age_seconds <= maximum_quote_age_seconds
    )
    if opposing_odds is None:
        blockers.append("The opposing price is missing; a vig-adjusted market probability is unavailable.")
    elif offered_odds is not None and quote_fresh:
        no_vig = vig_adjusted_probabilities(
            {"selected": offered_odds, "opposing": opposing_odds},
            odds_format,
        )
        no_vig_probability = no_vig["selected"]

    if requires_line and market_line is None:
        blockers.append("No real market line is available.")
    if model_probability is None or probability_status == "unavailable":
        blockers.append("No model probability is available for this market.")
    elif probability_status == "experimental":
        blockers.append("The model probability is experimental and uncalibrated.")
    if probability_status != "validated":
        blockers.append("No validated probability is available for this market.")
    if sample_size < minimum_sample_size:
        blockers.append(
            f"Model sample size {sample_size} is below the configured minimum {minimum_sample_size}."
        )
    if not market_backtest_validated:
        blockers.append("Market-specific out-of-sample validation is unavailable.")
    if market_backtest_samples < minimum_market_backtest_samples:
        blockers.append(
            "Market-specific validation sample is below the configured minimum "
            f"{minimum_market_backtest_samples}."
        )
    if not required_data_complete:
        blockers.append("Required data is incomplete or its coverage is unverified.")
    if availability_required and availability_status != "known":
        blockers.append("Player availability is unknown.")
    if injury_information_required and injury_status != "known":
        blockers.append("Injury context is unknown.")
    if model_probability is not None and no_vig_probability is not None:
        conditional_probability = (
            model_probability / (1 - push_probability)
            if push_probability < 1
            else None
        )
        if probability_status == "validated":
            probability_edge = (
                conditional_probability - no_vig_probability
                if conditional_probability is not None
                else None
            )
        elif probability_status == "experimental":
            experimental_probability_edge = (
                conditional_probability - no_vig_probability
                if conditional_probability is not None
                else None
            )

    experimental_ev = None
    expected_value = None
    expected_value_status = "unavailable"
    if model_probability is not None and offered_decimal is not None and quote_fresh:
        raw_ev = expected_value_per_unit(
            model_probability, offered_decimal, push_probability
        )
        if probability_status == "experimental":
            experimental_ev = raw_ev
            expected_value_status = "experimental_only_not_an_edge"
        elif probability_status == "validated":
            expected_value = raw_ev
            expected_value_status = "calculated_from_validated_probability"

    if expected_value is not None and expected_value <= 0:
        blockers.append("Expected value is not positive at the available price.")

    eligible = not blockers
    break_even = (
        break_even_odds(model_probability, push_probability)
        if model_probability is not None and probability_status == "validated"
        else None
    )
    kelly = (
        kelly_fraction(
            model_probability,
            offered_decimal,
            fraction=fractional_kelly,
            push_probability=push_probability,
        )
        if eligible and model_probability is not None and offered_decimal is not None
        else None
    )
    return {
        "market_type": market_type,
        "candidate_id": candidate_id,
        "side": side,
        "market_line": market_line,
        "status": "eligible" if eligible else "rejected",
        "eligible": eligible,
        "offered_odds": offered_odds,
        "odds_format": odds_format,
        "decimal_odds": offered_decimal,
        "quote_age_seconds": quote_age_seconds,
        "maximum_quote_age_seconds": maximum_quote_age_seconds,
        "quote_fresh": quote_fresh,
        "quote_source": quote_source,
        "bookmaker": bookmaker,
        "market_period": market_period,
        "quote_timestamp": quote_timestamp,
        "raw_implied_probability": raw_implied_probability,
        "vig_adjusted_implied_probability": no_vig_probability,
        "model_probability": model_probability,
        "push_probability": push_probability,
        "conditional_model_probability": (
            model_probability / (1 - push_probability)
            if model_probability is not None and push_probability < 1
            else None
        ),
        "probability_status": probability_status,
        "probability_edge": probability_edge,
        "experimental_probability_edge": experimental_probability_edge,
        "expected_value_per_unit": expected_value,
        "experimental_expected_value_per_unit": experimental_ev,
        "expected_value_status": expected_value_status,
        "break_even_odds": break_even,
        "fractional_kelly_fraction": fractional_kelly if kelly is not None else None,
        "kelly_fraction": kelly,
        "sample_size": sample_size,
        "market_backtest_samples": market_backtest_samples,
        "market_backtest_validated": market_backtest_validated,
        "availability_status": availability_status,
        "injury_status": injury_status,
        "blockers": blockers,
    }


def rank_opportunities(
    candidates: Iterable[dict[str, Any]],
) -> dict[str, Any]:
    assessments = [assess_candidate(**candidate) for candidate in candidates]
    eligible = [candidate for candidate in assessments if candidate["eligible"]]
    rejected = [candidate for candidate in assessments if not candidate["eligible"]]
    eligible.sort(
        key=lambda candidate: (
            -candidate["expected_value_per_unit"],
            -candidate["probability_edge"],
            -candidate["market_backtest_samples"],
            -candidate["sample_size"],
            candidate["market_type"],
            candidate["side"] or "",
        )
    )
    for rank, candidate in enumerate(eligible, start=1):
        candidate["rank"] = rank
    return {
        "ranked": eligible,
        "rejected": rejected,
        "ranking_policy": (
            "Eligibility gates are applied first. Eligible positive-EV candidates "
            "are ordered by expected value, probability edge, validation sample, "
            "and model sample; configured minimum sample gates apply. No combined "
            "confidence score is used."
        ),
    }
