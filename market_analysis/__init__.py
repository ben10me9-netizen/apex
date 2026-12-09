"""Market math and opportunity assessment; no wagering or data acquisition."""

from market_analysis.odds import (
    american_odds_in_range,
    american_to_decimal,
    break_even_odds,
    decimal_to_american,
    expected_value_per_unit,
    implied_probability,
    kelly_fraction,
    validate_probability,
    vig_adjusted_probabilities,
)
from market_analysis.ranking import assess_candidate, rank_opportunities
from market_analysis.provider import (
    ConfiguredOddsApiProvider,
    DisabledMarketDataProvider,
    MarketDataBatch,
    MarketDataProvider,
    MarketQuote,
    StoredESPNMarketDataProvider,
    parse_espn_market_quotes,
)
from market_analysis.propline_provider import (
    ProplineMCPProvider,
    ProplineProviderError,
    match_provider_event,
    normalize_propline_odds,
)

__all__ = [
    "ConfiguredOddsApiProvider",
    "american_odds_in_range",
    "american_to_decimal",
    "assess_candidate",
    "break_even_odds",
    "decimal_to_american",
    "expected_value_per_unit",
    "implied_probability",
    "kelly_fraction",
    "DisabledMarketDataProvider",
    "MarketDataBatch",
    "MarketDataProvider",
    "MarketQuote",
    "rank_opportunities",
    "ProplineMCPProvider",
    "ProplineProviderError",
    "StoredESPNMarketDataProvider",
    "match_provider_event",
    "normalize_propline_odds",
    "parse_espn_market_quotes",
    "validate_probability",
    "vig_adjusted_probabilities",
]
