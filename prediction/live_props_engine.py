"""Live Player Props and Parlay Engine for Advanced Betting Engine 2.0.

Pulls live player prop lines from PropLine MCP (and live books),
simulates distribution outcomes (Poisson / Gaussian), computes +EV edge,
and constructs mathematically sound parlay tickets with joint probabilities.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
import logging
from typing import Any
import numpy as np

from market_analysis.live_odds_service import SUPPORTED_SPORTS, LiveOddsService, MarketQuoteClean
from market_analysis.odds import (
    american_to_decimal,
    decimal_to_american,
    expected_value_per_unit,
    implied_probability,
    kelly_fraction,
)
from prediction.prop_simulator import PlayerPropSimulator

logger = logging.getLogger(__name__)


@dataclass
class SimulatedProp:
    sport: str
    matchup: str
    player_name: str
    team: str
    stat_type: str
    side: str  # 'over' or 'under'
    line: float
    american_odds: float
    decimal_odds: float
    bookmaker: str
    source: str
    projected_val: float
    simulated_hit_prob: float
    fair_market_prob: float
    blended_prob: float
    ev_edge_pct: float
    kelly_stake_pct: float
    rating: str


@dataclass
class ParlayLeg:
    sport: str
    matchup: str
    selection: str
    market_type: str
    line: float | None
    american_odds: float
    decimal_odds: float
    bookmaker: str
    win_prob: float


@dataclass
class ParlayTicket:
    legs: list[ParlayLeg]
    leg_count: int
    combined_decimal_odds: float
    combined_american_odds: int
    joint_win_prob: float
    fair_american_odds: int
    parlay_ev_pct: float
    recommended_stake_pct: float
    rating: str


class LivePropsAndParlayEngine:
    """Simulates props and builds +EV parlays."""

    def __init__(self, simulations: int = 10000) -> None:
        self.odds_service = LiveOddsService()
        self.prop_simulator = PlayerPropSimulator(simulations=simulations)

    async def get_analyzed_props(
        self,
        sport: str = "NBA",
        min_ev: float = 1.0,
        markets: tuple[str, ...] = ("player_points", "player_rebounds", "player_assists"),
    ) -> list[SimulatedProp]:
        """Fetch live player prop quotes from PropLine MCP, run simulations, and rank by EV."""
        quotes = await self.odds_service.fetch_propline_player_props(sport, prop_markets=markets)
        if not quotes:
            return []

        simulated_props: list[SimulatedProp] = []
        for q in quotes:
            if q.line is None:
                continue

            # Estimate baseline projection based on line & book pricing
            # When Over has minus money, market anticipates higher mean
            line = q.line
            imp = q.fair_market_prob
            # Projected mean calibrated from line and implied probability
            proj = line + (imp - 0.5) * (line * 0.15)

            sim_res = self.prop_simulator.simulate_prop(
                sport=q.sport,
                stat_name=q.market_type,
                player_avg=proj,
                line=line,
                side=q.side,
            )

            raw_sim_prob = sim_res["simulated_prob"]
            # Blend model with devigged market consensus
            blended_prob = (0.55 * raw_sim_prob) + (0.45 * q.fair_market_prob)

            try:
                dec = q.decimal_odds
                ev_unit = expected_value_per_unit(blended_prob, dec)
                ev_pct = round(ev_unit * 100.0, 2)
            except Exception:
                continue

            # Calculate Kelly stake
            raw_kelly = min(0.035, kelly_fraction(blended_prob, dec, fraction=0.25))
            kelly_pct = round(raw_kelly * 100.0, 2)

            if ev_pct < min_ev:
                continue

            rating = "⭐⭐⭐ High Value" if ev_pct >= 5.0 else ("⭐⭐ Solid Value" if ev_pct >= 2.5 else "⭐ Lean")

            clean_stat = (
                q.market_type.replace("prop_player_", "")
                .replace("player_", "")
                .replace("_", " ")
                .title()
            )

            simulated_props.append(
                SimulatedProp(
                    sport=q.sport,
                    matchup=q.matchup,
                    player_name=q.target,
                    team=q.home_team if q.side == "home" else q.away_team,
                    stat_type=clean_stat,
                    side=q.side.upper(),
                    line=line,
                    american_odds=q.american_odds,
                    decimal_odds=dec,
                    bookmaker=q.bookmaker,
                    source=q.source,
                    projected_val=round(proj, 1),
                    simulated_hit_prob=round(raw_sim_prob * 100.0, 1),
                    fair_market_prob=round(q.fair_market_prob * 100.0, 1),
                    blended_prob=round(blended_prob * 100.0, 1),
                    ev_edge_pct=ev_pct,
                    kelly_stake_pct=kelly_pct,
                    rating=rating,
                )
            )

        # Sort by EV descending
        return sorted(simulated_props, key=lambda x: x.ev_edge_pct, reverse=True)

    def calculate_custom_parlay(self, legs: list[dict[str, Any]]) -> ParlayTicket:
        """Calculate combined odds, joint probability, and EV for a custom parlay ticket."""
        if not legs:
            raise ValueError("Parlay requires at least one leg.")

        parlay_legs: list[ParlayLeg] = []
        comb_dec = 1.0
        joint_prob = 1.0

        for leg_data in legs:
            amer_odds = float(leg_data.get("american_odds", -110))
            dec_odds = american_to_decimal(amer_odds)
            win_prob = float(leg_data.get("win_prob", implied_probability(amer_odds, "american")))
            if win_prob > 1.0:  # normalize percentage (e.g. 75.0 -> 0.75)
                win_prob /= 100.0

            leg = ParlayLeg(
                sport=leg_data.get("sport", "NBA"),
                matchup=leg_data.get("matchup", "Matchup"),
                selection=leg_data.get("selection", "Selection"),
                market_type=leg_data.get("market_type", "prop"),
                line=float(leg_data["line"]) if leg_data.get("line") is not None else None,
                american_odds=amer_odds,
                decimal_odds=dec_odds,
                bookmaker=leg_data.get("bookmaker", "Sportsbook"),
                win_prob=win_prob,
            )
            parlay_legs.append(leg)
            comb_dec *= dec_odds
            joint_prob *= win_prob

        comb_dec = round(comb_dec, 2)
        comb_amer = decimal_to_american(comb_dec)
        fair_amer = decimal_to_american(1.0 / max(0.001, joint_prob))

        # Expected value of the parlay
        ev_unit = expected_value_per_unit(joint_prob, comb_dec)
        parlay_ev = round(ev_unit * 100.0, 2)

        # Kelly stake
        raw_kelly = min(0.025, kelly_fraction(joint_prob, comb_dec, fraction=0.15))
        stake_pct = round(raw_kelly * 100.0, 2)

        rating = "⭐⭐⭐ High Value" if parlay_ev >= 6.0 else ("⭐⭐ Solid Value" if parlay_ev >= 2.0 else "⭐ Speculative Lean")

        return ParlayTicket(
            legs=parlay_legs,
            leg_count=len(parlay_legs),
            combined_decimal_odds=comb_dec,
            combined_american_odds=comb_amer,
            joint_win_prob=round(joint_prob * 100.0, 1),
            fair_american_odds=fair_amer,
            parlay_ev_pct=parlay_ev,
            recommended_stake_pct=stake_pct,
            rating=rating,
        )

    async def generate_top_parlays(
        self,
        sport: str = "NBA",
        target_legs: int = 3,
        min_leg_prob: float = 65.0,
    ) -> list[ParlayTicket]:
        """Automatically construct +EV multi-leg parlays from high-probability legs."""
        props = await self.get_analyzed_props(sport=sport, min_ev=0.5)
        # Filter for high probability legs to maximize hit frequency
        safe_legs = [p for p in props if p.blended_prob >= min_leg_prob]
        if len(safe_legs) < target_legs:
            # Fall back to top available props
            safe_legs = props[:6]

        if len(safe_legs) < 2:
            return []

        # Deduplicate to at most 1 leg per player/game
        chosen_legs: list[dict[str, Any]] = []
        seen_players = set()
        seen_matchups = set()

        for p in safe_legs:
            if p.player_name in seen_players or p.matchup in seen_matchups:
                continue
            seen_players.add(p.player_name)
            seen_matchups.add(p.matchup)
            chosen_legs.append({
                "sport": p.sport,
                "matchup": p.matchup,
                "selection": f"{p.player_name} {p.side} {p.line} {p.stat_type}",
                "market_type": "player_prop",
                "line": p.line,
                "american_odds": p.american_odds,
                "bookmaker": p.bookmaker,
                "win_prob": p.blended_prob,
            })
            if len(chosen_legs) >= target_legs:
                break

        if len(chosen_legs) >= 2:
            ticket = self.calculate_custom_parlay(chosen_legs)
            return [ticket]

        return []
