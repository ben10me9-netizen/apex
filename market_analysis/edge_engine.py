"""Edge Engine for Advanced Betting Engine.

Computes Expected Value (EV), model-market blending, Kelly Criterion bankroll
allocation, and ranks all betting opportunities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from market_analysis.odds import (
    american_to_decimal,
    expected_value_per_unit,
    implied_probability,
    kelly_fraction,
)


@dataclass
class BettingOpportunity:
    sport: str
    matchup: str
    commence_time: str
    market_type: str  # 'moneyline', 'spread', 'total', 'player_prop'
    bet_target: str   # Team or Player name
    side: str         # 'home', 'away', 'over', 'under'
    line: float | None
    american_odds: float
    decimal_odds: float
    bookmaker: str
    source: str
    model_prob: float
    market_prob: float
    blended_prob: float
    edge_pct: float
    ev_pct: float
    kelly_stake_pct: float
    rating: str       # '⭐⭐⭐ High Value', '⭐⭐ Medium Value', '⭐ Lean'
    notes: str


class EdgeEngine:
    """Calculates EV, applies Kelly bankroll sizing, and ranks value opportunities."""

    def __init__(
        self,
        min_ev_threshold: float = 1.5,
        model_weight: float = 0.55,
        fractional_kelly: float = 0.25,
        max_stake_pct: float = 3.5,
    ) -> None:
        self.min_ev_threshold = min_ev_threshold
        self.model_weight = model_weight
        self.fractional_kelly = fractional_kelly
        self.max_stake_pct = max_stake_pct

    def evaluate_bet(
        self,
        sport: str,
        matchup: str,
        commence_time: str,
        market_type: str,
        bet_target: str,
        side: str,
        line: float | None,
        american_odds: float,
        model_prob: float,
        fair_market_prob: float,
        bookmaker: str,
        source: str,
        notes: str = "",
    ) -> BettingOpportunity | None:
        """Evaluate edge and EV against real offered odds."""
        try:
            decimal_odds = american_to_decimal(american_odds)
        except Exception:
            return None

        # Blend model with devigged market consensus
        blended_prob = (self.model_weight * model_prob) + ((1.0 - self.model_weight) * fair_market_prob)

        # Expected Value
        ev_unit = expected_value_per_unit(blended_prob, decimal_odds)
        ev_pct = round(ev_unit * 100.0, 2)
        edge_pct = round((blended_prob - fair_market_prob) * 100.0, 2)

        # Fractional Kelly sizing
        raw_kelly = min(self.max_stake_pct / 100.0, kelly_fraction(blended_prob, decimal_odds, self.fractional_kelly))
        kelly_pct = round(raw_kelly * 100.0, 2)

        if ev_pct < self.min_ev_threshold:
            return None

        if ev_pct >= 5.0:
            rating = "⭐⭐⭐ High Value"
        elif ev_pct >= 3.0:
            rating = "⭐⭐ Medium Value"
        else:
            rating = "⭐ Lean"

        return BettingOpportunity(
            sport=sport.upper(),
            matchup=matchup,
            commence_time=commence_time,
            market_type=market_type,
            bet_target=bet_target,
            side=side,
            line=line,
            american_odds=american_odds,
            decimal_odds=decimal_odds,
            bookmaker=bookmaker,
            source=source,
            model_prob=round(model_prob, 4),
            market_prob=round(fair_market_prob, 4),
            blended_prob=round(blended_prob, 4),
            edge_pct=edge_pct,
            ev_pct=ev_pct,
            kelly_stake_pct=kelly_pct,
            rating=rating,
            notes=notes,
        )

    def rank_opportunities(self, opportunities: list[BettingOpportunity]) -> list[BettingOpportunity]:
        """Rank opportunities by EV% descending."""
        return sorted(opportunities, key=lambda x: x.ev_pct, reverse=True)
