"""CLI and Background Runner for Advanced Betting Engine 2.0.

Provides immediate scan of live games and player props via PropLine MCP,
runs AI injury analysis + 10k Monte Carlo simulations, calculates +EV edges,
and displays beautiful ranked opportunities.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime
import os
import sys
import time

# Ensure project root is on path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from orchestrator import EngineOrchestrator


def print_banner() -> None:
    print(r"""
======================================================================
  ⚡ ADVANCED BETTING ENGINE 2.0 (QUANT + PROPLINE MCP + GROQ AI) ⚡
======================================================================
    """)


def print_table(opportunities: list) -> None:
    if not opportunities:
        print("\n  ❌ No bets found exceeding your +EV threshold.\n")
        return

    print(f"\n🎯 FOUND {len(opportunities)} HIGH-VALUE (+EV) BETTING OPPORTUNITIES:\n")
    header = (
        f"{'RATING':<18} | {'SPORT':<5} | {'MATCHUP / TARGET':<38} | "
        f"{'BOOKMAKER':<12} | {'ODDS':<6} | {'MODEL%':<7} | {'EV%':<7} | {'KELLY%':<7}"
    )
    print(header)
    print("-" * len(header))

    for opp in opportunities:
        odds_str = f"{int(opp.american_odds):+d}" if opp.american_odds else ""
        target_str = f"{opp.matchup[:24]} ({opp.bet_target})"
        print(
            f"{opp.rating:<18} | {opp.sport:<5} | {target_str:<38} | "
            f"{opp.bookmaker[:12]:<12} | {odds_str:<6} | {opp.model_prob*100:>5.1f}% | "
            f"{opp.ev_pct:>+5.1f}% | {opp.kelly_stake_pct:>5.2f}%"
        )
    print("-" * len(header))


async def run_scan(args: argparse.Namespace) -> None:
    orchestrator = EngineOrchestrator(
        min_ev=args.min_ev,
        model_weight=args.model_weight,
        simulations=args.sims,
        main_lines_only=not args.all_lines,
    )

    sports = [args.sport.upper()] if args.sport else ["NBA", "NFL", "NHL", "CBB", "CFB"]
    start_time = time.time()
    opps = await orchestrator.scan_all_sports(sports)
    elapsed = time.time() - start_time

    print_table(opps)
    print(f"\n⏱️ Scan completed in {elapsed:.2f} seconds across {', '.join(sports)}.")

    if args.save:
        orchestrator.save_to_csv(opps, args.save)
        print(f"💾 Picks successfully logged to: {args.save}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Advanced Betting Engine 2.0 CLI")
    parser.add_argument("--sport", type=str, default=None, help="Sport to analyze (NBA, NFL, NHL, CBB, CFB)")
    parser.add_argument("--min-ev", type=float, default=2.0, help="Minimum EV percentage threshold (default: 2.0)")
    parser.add_argument("--model-weight", type=float, default=0.55, help="Weight given to model vs market (default: 0.55)")
    parser.add_argument("--sims", type=int, default=10000, help="Number of Monte Carlo simulations per game (default: 10000)")
    parser.add_argument("--all-lines", action="store_true", help="Include extreme alternate lines and longshots (default: realistic main lines only)")
    parser.add_argument("--save", type=str, default="data/ranked_picks.csv", help="CSV path to save ranked picks")
    parser.add_argument("--daemon", action="store_true", help="Run continuously on an interval")
    parser.add_argument("--interval", type=int, default=60, help="Daemon interval in minutes (default: 60)")

    args = parser.parse_args()
    print_banner()

    if args.daemon:
        print(f"🔄 Running daemon scanner every {args.interval} minutes. Press Ctrl+C to exit.\n")
        while True:
            try:
                print(f"\n⏰ [{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Starting scheduled scan...")
                asyncio.run(run_scan(args))
                print(f"💤 Sleeping for {args.interval} minutes...")
                time.sleep(args.interval * 60)
            except KeyboardInterrupt:
                print("\n👋 Stopping daemon.")
                break
            except Exception as e:
                print(f"⚠️ Error during scan: {e}")
                time.sleep(30)
    else:
        asyncio.run(run_scan(args))


if __name__ == "__main__":
    main()
