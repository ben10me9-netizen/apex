"""Master Orchestrator for Advanced Betting Engine.

Coordinates live market data (PropLine MCP), AI injury analysis (Groq),
vectorized game simulations (NumPy), player prop projections, and +EV ranking.
"""

from __future__ import annotations

import asyncio
import csv
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
from typing import Any

from market_analysis.edge_engine import BettingOpportunity, EdgeEngine
from market_analysis.live_odds_service import SUPPORTED_SPORTS, LiveOddsService, MarketQuoteClean
from prediction.ai_adjuster import AIInjuryAdjuster, get_live_injuries, get_team_stats, resolve_espn_team_id
from prediction.prop_simulator import PlayerPropSimulator
from simulation.vectorized_sim import VectorizedGameSimulator
import context_brain

logger = logging.getLogger(__name__)


class EngineOrchestrator:
    """Master workflow orchestrator for Advanced Betting Engine."""

    def __init__(
        self,
        min_ev: float = 1.5,
        model_weight: float = 0.55,
        simulations: int = 10000,
        main_lines_only: bool = True,
    ) -> None:
        self.odds_service = LiveOddsService()
        self.ai_adjuster = AIInjuryAdjuster()
        self.simulator = VectorizedGameSimulator(default_simulations=simulations)
        self.prop_simulator = PlayerPropSimulator(simulations=simulations)
        self.edge_engine = EdgeEngine(min_ev_threshold=min_ev, model_weight=model_weight)
        self.main_lines_only = main_lines_only

    def _is_realistic_main_line(self, sport: str, market_type: str, line: float | None, odds: float) -> bool:
        """Filter out extreme alternate/teaser lines to focus on playable market edges."""
        if not self.main_lines_only:
            return True

        # Restrict extreme odds outliers (e.g. -2000 or +3000)
        if odds < -350 or odds > +450:
            return False

        if market_type == "total" and line is not None:
            # Check realistic game total ranges
            ranges = {
                "NBA": (195.0, 255.0),
                "NFL": (32.0, 60.0),
                "NHL": (4.5, 8.0),
                "CBB": (120.0, 165.0),
                "CFB": (38.0, 75.0),
            }
            low, high = ranges.get(sport.upper(), (0.0, 1000.0))
            if line < low or line > high:
                return False

        if market_type == "spread" and line is not None:
            # Check realistic spread ranges
            max_sp = {"NBA": 18.5, "NFL": 16.5, "NHL": 2.5, "CBB": 22.0, "CFB": 32.0}.get(sport.upper(), 30.0)
            if abs(line) > max_sp:
                return False

        return True

    async def scan_sport(self, sport: str) -> list[BettingOpportunity]:
        """Perform end-to-end quant scan for a single sport."""
        sport_up = sport.upper()
        cfg = SUPPORTED_SPORTS.get(sport_up)
        if not cfg:
            logger.warning("Unsupported sport: %s", sport)
            return []

        print(f"🔍 [{sport_up}] Fetching live market quotes via PropLine MCP...")
        quotes = await self.odds_service.get_live_game_quotes(sport_up)
        if not quotes:
            print(f"⚠️ [{sport_up}] No active pre-game quotes available.")
            return []

        print(f"📊 [{sport_up}] Found {len(quotes)} live market quotes across sportsbooks.")
        injuries = await asyncio.to_thread(get_live_injuries, cfg["espn"])
        default_pts = cfg["base_total"] / 2.0

        # Group quotes by matchup
        matchups: dict[str, list[MarketQuoteClean]] = {}
        for q in quotes:
            matchups.setdefault(q.matchup, []).append(q)

        opportunities: list[BettingOpportunity] = []

        for matchup_str, quote_group in matchups.items():
            sample_q = quote_group[0]
            home_team = sample_q.home_team
            away_team = sample_q.away_team
            commence = sample_q.commence_time

            # Retrieve team scoring stats from ESPN using full team names (resolved to numeric IDs)
            home_pf, home_pa = await asyncio.to_thread(
                get_team_stats, cfg["espn"], home_team, default_pts
            )
            away_pf, away_pa = await asyncio.to_thread(
                get_team_stats, cfg["espn"], away_team, default_pts
            )

            # AI injury and matchup adjustment
            home_inj = injuries.get(home_team, "")
            away_inj = injuries.get(away_team, "")
            h_adj, a_adj, ai_summary = await asyncio.to_thread(
                self.ai_adjuster.analyze_matchup,
                sport_up,
                home_team,
                away_team,
                home_inj,
                away_inj,
            )

            # Contextual rest/B2B/altitude, NFL weather, and NHL goalie adjustments
            h_id = await asyncio.to_thread(resolve_espn_team_id, cfg["espn"], home_team)
            a_id = await asyncio.to_thread(resolve_espn_team_id, cfg["espn"], away_team)
            h_sched = await asyncio.to_thread(
                context_brain.compute_schedule_and_pace_context,
                sport_up, h_id, home_team.split()[-1][:3].upper(), True, home_team.split()[-1][:3].upper(), {}, {}
            )
            a_sched = await asyncio.to_thread(
                context_brain.compute_schedule_and_pace_context,
                sport_up, a_id, away_team.split()[-1][:3].upper(), False, home_team.split()[-1][:3].upper(), {}, {}
            )
            h_adj += h_sched["team_pts_adj"]
            a_adj += a_sched["team_pts_adj"]
            ctx_tags = [t for t in (ai_summary, h_sched["label"], a_sched["label"]) if t and "Normal" not in t]
            if sport_up == "NFL":
                wx = await asyncio.to_thread(context_brain.get_nfl_weather_context, home_team.split()[-1][:3].upper())
                h_adj += wx["total_pts_adj"] * 0.5
                a_adj += wx["total_pts_adj"] * 0.5
                if wx.get("severe_weather"):
                    ctx_tags.append(wx["label"])
            elif sport_up == "NHL":
                g_ctx = context_brain.get_nhl_goalie_context(opp_inj_context={"q_players": {away_inj}} if away_inj else None)
                h_adj += g_ctx["opp_goals_boost"]
                if g_ctx.get("goalie_out"):
                    ctx_tags.append(g_ctx["label"])
            ai_summary = " | ".join(ctx_tags) if ctx_tags else ai_summary

            # Run 10k vectorized Monte Carlo simulations
            sim_res = self.simulator.simulate(
                sport=sport_up,
                home_pf=home_pf,
                home_pa=home_pa,
                away_pf=away_pf,
                away_pa=away_pa,
                home_adj=h_adj,
                away_adj=a_adj,
            )

            # Evaluate each quote in group
            for q in quote_group:
                if not self._is_realistic_main_line(sport_up, q.market_type, q.line, q.american_odds):
                    continue

                model_prob: float | None = None
                target_desc = q.target

                if q.market_type == "moneyline":
                    model_prob = sim_res["home_win_prob"] if q.side == "home" else sim_res["away_win_prob"]
                elif q.market_type == "spread" and q.line is not None:
                    is_home = (q.side == "home")
                    model_prob = self.simulator.evaluate_spread(sim_res, q.line, is_home=is_home)
                    target_desc = f"{q.target} {q.line:+0.1f}"
                elif q.market_type == "total" and q.line is not None:
                    model_prob = self.simulator.evaluate_total(sim_res, q.line, side=q.side)
                    target_desc = f"{q.side.upper()} {q.line:0.1f}"

                if model_prob is None:
                    continue

                opp = self.edge_engine.evaluate_bet(
                    sport=sport_up,
                    matchup=matchup_str,
                    commence_time=commence,
                    market_type=q.market_type,
                    bet_target=target_desc,
                    side=q.side,
                    line=q.line,
                    american_odds=q.american_odds,
                    model_prob=model_prob,
                    fair_market_prob=q.fair_market_prob,
                    bookmaker=q.bookmaker,
                    source=q.source,
                    notes=ai_summary,
                )
                if opp:
                    opportunities.append(opp)

        # Deduplicate to keep best bookmaker price for identical bet target
        deduped: dict[str, BettingOpportunity] = {}
        for o in opportunities:
            key = f"{o.matchup}_{o.market_type}_{o.bet_target}_{o.side}"
            if key not in deduped or o.ev_pct > deduped[key].ev_pct:
                deduped[key] = o

        return self.edge_engine.rank_opportunities(list(deduped.values()))

    async def scan_all_sports(self, sports: list[str] | None = None) -> list[BettingOpportunity]:
        """Scan all sports and return combined ranked opportunities."""
        target_sports = sports or ["NBA", "NFL", "NHL", "CBB", "CFB"]
        all_opps: list[BettingOpportunity] = []
        for sp in target_sports:
            try:
                opps = await self.scan_sport(sp)
                all_opps.extend(opps)
            except Exception as exc:
                logger.error("Error scanning sport %s: %s", sp, exc)
        return self.edge_engine.rank_opportunities(all_opps)

    def save_to_csv(self, opportunities: list[BettingOpportunity], filename: str = "data/ranked_picks.csv") -> None:
        """Save ranked opportunities to CSV."""
        filepath = Path(filename)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "Timestamp", "Sport", "Matchup", "Commence_Time", "Market", "Target",
                "Line", "Odds", "Bookmaker", "Source", "Model_Prob%", "Fair_Market_Prob%",
                "Blended_Prob%", "Edge%", "EV%", "Kelly_Stake%", "Rating", "AI_Intel"
            ])
            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            for o in opportunities:
                writer.writerow([
                    now_str, o.sport, o.matchup, o.commence_time, o.market_type, o.bet_target,
                    o.line if o.line is not None else "ML", f"{int(o.american_odds):+d}" if o.american_odds else "",
                    o.bookmaker, o.source, f"{o.model_prob*100:.1f}%", f"{o.market_prob*100:.1f}%",
                    f"{o.blended_prob*100:.1f}%", f"{o.edge_pct:.1f}%", f"{o.ev_pct:.1f}%",
                    f"{o.kelly_stake_pct:.2f}%", o.rating, o.notes
                ])
