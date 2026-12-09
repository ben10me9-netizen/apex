"""High-Performance Vectorized Monte Carlo Simulation Engine.

Simulates game distributions using sport-specific statistical models:
- NBA / CBB / NFL / CFB: Correlated bivariate Gaussian with home advantage & shared tempo
- NHL: Poisson distribution for low counts with overtime resolution
"""

from __future__ import annotations

import logging
from typing import Any
import numpy as np

from market_analysis.live_odds_service import SUPPORTED_SPORTS

logger = logging.getLogger(__name__)

# Empirical positive score correlation driven by shared game pace/tempo
SPORT_PACE_CORRELATION: dict[str, float] = {
    "NBA": 0.25,
    "CBB": 0.22,
    "NFL": 0.15,
    "CFB": 0.18,
}


class VectorizedGameSimulator:
    """Vectorized simulation engine using NumPy for sub-second 10,000 run trials."""

    def __init__(self, default_simulations: int = 10000) -> None:
        self.default_simulations = default_simulations

    def simulate(
        self,
        sport: str,
        home_pf: float,
        home_pa: float,
        away_pf: float,
        away_pa: float,
        home_adj: float = 0.0,
        away_adj: float = 0.0,
        simulations: int | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """Run vectorized Monte Carlo simulation for game matchup."""
        n_sims = simulations or self.default_simulations
        sport_up = sport.upper()
        cfg = SUPPORTED_SPORTS.get(sport_up)
        if not cfg:
            raise ValueError(f"Unsupported sport: {sport}")

        home_adv = cfg["home_adv"]
        std_dev = cfg["std_dev"]

        # Base mean ratings adjusted for opponent defense & injuries
        home_mean = ((home_pf + away_pa) / 2.0) + (home_adv / 2.0) + home_adj
        away_mean = ((away_pf + home_pa) / 2.0) - (home_adv / 2.0) + away_adj

        rng = np.random.default_rng(seed)

        if sport_up == "NHL":
            home_scores = rng.poisson(max(1.2, home_mean), n_sims)
            away_scores = rng.poisson(max(1.2, away_mean), n_sims)
            ties = home_scores == away_scores
            # 50/50 overtime resolution for regular season
            ot_winner_home = rng.random(n_sims) > 0.5
            home_wins = (home_scores > away_scores) | (ties & ot_winner_home)
            home_win_prob = float(np.mean(home_wins))
        else:
            rho = SPORT_PACE_CORRELATION.get(sport_up, 0.20)
            # Preserve margin std_dev = sqrt(2 * team_std^2 * (1 - rho))
            team_std = std_dev / np.sqrt(2.0 * (1.0 - rho))
            cov = [
                [team_std**2, rho * (team_std**2)],
                [rho * (team_std**2), team_std**2],
            ]
            draws = rng.multivariate_normal([home_mean, away_mean], cov, size=n_sims)
            home_scores = np.maximum(0.0, draws[:, 0])
            away_scores = np.maximum(0.0, draws[:, 1])
            home_win_prob = float(np.mean(home_scores > away_scores))

        away_win_prob = 1.0 - home_win_prob
        fair_spread = float(np.mean(away_scores - home_scores))
        fair_total = float(np.mean(home_scores + away_scores))

        margins = home_scores - away_scores
        totals = home_scores + away_scores

        return {
            "sport": sport_up,
            "home_mean": float(home_mean),
            "away_mean": float(away_mean),
            "home_win_prob": home_win_prob,
            "away_win_prob": away_win_prob,
            "fair_spread": fair_spread,
            "fair_total": fair_total,
            "margins": margins,
            "totals": totals,
            "simulations": n_sims,
        }

    def evaluate_spread_with_push(
        self, sim_result: dict[str, Any], spread: float, is_home: bool
    ) -> tuple[float, float]:
        """Return (win_prob, push_prob) for covering a spread.

        spread is given from the team's perspective (e.g. -3.5 or +3.5).
        """
        margins = sim_result["margins"]
        diff = (margins + spread) if is_home else (-margins + spread)
        pushes = np.isclose(diff, 0.0, atol=1e-9)
        wins = (diff > 0.0) & (~pushes)
        return float(np.mean(wins)), float(np.mean(pushes))

    def evaluate_spread(
        self, sim_result: dict[str, Any], spread: float, is_home: bool
    ) -> float:
        """Calculate push-adjusted probability of covering a spread."""
        win_prob, push_prob = self.evaluate_spread_with_push(sim_result, spread, is_home)
        decisive = 1.0 - push_prob
        if decisive <= 1e-9:
            return 0.5
        return float(win_prob / decisive)

    def evaluate_total_with_push(
        self, sim_result: dict[str, Any], line: float, side: str
    ) -> tuple[float, float]:
        """Return (win_prob, push_prob) for an Over or Under total."""
        totals = sim_result["totals"]
        pushes = np.isclose(totals, line, atol=1e-9)
        if side.lower() == "over":
            wins = (totals > line) & (~pushes)
        else:
            wins = (totals < line) & (~pushes)
        return float(np.mean(wins)), float(np.mean(pushes))

    def evaluate_total(
        self, sim_result: dict[str, Any], line: float, side: str
    ) -> float:
        """Calculate push-adjusted probability of Over or Under for total points."""
        win_prob, push_prob = self.evaluate_total_with_push(sim_result, line, side)
        decisive = 1.0 - push_prob
        if decisive <= 1e-9:
            return 0.5
        return float(win_prob / decisive)
