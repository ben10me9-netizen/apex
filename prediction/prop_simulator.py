"""Player Prop Projection and Simulation Engine for Advanced Betting Engine.

Simulates individual player performance distributions against PropLine MCP lines
to find sharp +EV prop betting opportunities.
"""

from __future__ import annotations

import logging
from typing import Any
import numpy as np

logger = logging.getLogger(__name__)


class PlayerPropSimulator:
    """Quantitative player prop projection engine using Monte Carlo distributions."""

    def __init__(self, simulations: int = 10000) -> None:
        self.simulations = simulations

    def simulate_prop(
        self,
        sport: str,
        stat_name: str,
        player_avg: float,
        line: float,
        side: str = "over",
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Simulate single player prop outcome probability.

        Returns:
            dict with simulated_prob, player_avg, line, side
        """
        rng = np.random.default_rng(seed)

        if sport.upper() == "NHL" or ("goal" in stat_name.lower()) or ("touchdown" in stat_name.lower()):
            # Poisson distribution for discrete low-count events
            samples = rng.poisson(max(0.05, player_avg), self.simulations)
        else:
            # Gaussian with 25-35% CV (coefficient of variation) typical for sports props
            std_dev = max(1.2, player_avg * 0.28)
            samples = rng.normal(player_avg, std_dev, self.simulations)
            samples = np.maximum(0.0, samples)

        if side.lower() == "over":
            win_prob = float(np.mean(samples > line))
        else:
            win_prob = float(np.mean(samples < line))

        return {
            "sport": sport.upper(),
            "stat_name": stat_name,
            "player_avg": player_avg,
            "line": line,
            "side": side.lower(),
            "simulated_prob": win_prob,
        }
