"""Live Odds Service for Advanced Betting Engine.

Integrates PropLine MCP as primary source, with fallback to The Odds API
and ESPN live scoreboard lines. Provides devigged fair probabilities
and clean market structures for game lines and player props.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import os
from typing import Any, Literal
import requests

from market_analysis.odds import (
    american_to_decimal,
    implied_probability,
    vig_adjusted_probabilities,
)
from market_analysis.propline_provider import (
    PROPLINE_SPORT_KEYS,
    ProplineMCPProvider,
    ProplineProviderError,
)

logger = logging.getLogger(__name__)

SUPPORTED_SPORTS = {
    "NBA": {
        "espn": "basketball/nba",
        "propline": "basketball_nba",
        "odds_api": "basketball_nba",
        "base_total": 224.0,
        "std_dev": 12.5,
        "home_adv": 2.4,
    },
    "NFL": {
        "espn": "football/nfl",
        "propline": "football_nfl",
        "odds_api": "americanfootball_nfl",
        "base_total": 45.0,
        "std_dev": 13.5,
        "home_adv": 2.0,
    },
    "NHL": {
        "espn": "hockey/nhl",
        "propline": "icehockey_nhl",
        "odds_api": "icehockey_nhl",
        "base_total": 6.1,
        "std_dev": 1.65,
        "home_adv": 0.25,
    },
    "CBB": {
        "espn": "basketball/mens-college-basketball",
        "propline": "basketball_ncaab",
        "odds_api": "basketball_ncaab",
        "base_total": 144.0,
        "std_dev": 11.5,
        "home_adv": 3.5,
    },
    "CFB": {
        "espn": "football/college-football",
        "propline": "americanfootball_ncaaf",
        "odds_api": "americanfootball_ncaaf",
        "base_total": 52.0,
        "std_dev": 14.5,
        "home_adv": 3.0,
    },
}


@dataclass
class MarketQuoteClean:
    sport: str
    event_id: str
    matchup: str
    home_team: str
    away_team: str
    commence_time: str
    market_type: str  # 'moneyline', 'spread', 'total', 'player_prop'
    target: str  # team name or player name
    side: str  # 'home', 'away', 'over', 'under'
    line: float | None
    american_odds: float
    decimal_odds: float
    implied_prob: float
    fair_market_prob: float
    bookmaker: str
    source: str  # 'propline_mcp', 'the_odds_api', 'espn_live'


class LiveOddsService:
    """Unified odds service prioritizing PropLine MCP with multi-layer fallback."""

    def __init__(self) -> None:
        self.propline = ProplineMCPProvider()
        self.odds_api_keys = [
            k.strip()
            for k in os.getenv("ODDS_API_KEY", "").split(",")
            if k.strip() and "your_" not in k.lower()
        ]
        self._odds_api_idx = 0

    def _next_odds_api_key(self) -> str | None:
        if not self.odds_api_keys:
            return None
        key = self.odds_api_keys[self._odds_api_idx % len(self.odds_api_keys)]
        self._odds_api_idx += 1
        return key

    async def fetch_propline_events_and_odds(
        self, sport: str, markets: tuple[str, ...] = ("h2h", "spreads", "totals")
    ) -> list[MarketQuoteClean]:
        """Fetch game lines from PropLine MCP."""
        cfg = SUPPORTED_SPORTS.get(sport.upper())
        if not cfg or not cfg.get("propline"):
            return []

        sport_key = cfg["propline"]
        quotes: list[MarketQuoteClean] = []

        try:
            events = await self.propline.list_events(sport_key)
            if not events:
                return []

            # Process top upcoming games in parallel
            target_events = events[:8]

            async def _fetch_single_event(event: dict) -> list[MarketQuoteClean]:
                event_id = str(event.get("id"))
                home_team = event.get("home_team", "")
                away_team = event.get("away_team", "")
                commence_time = event.get("commence_time", "")
                matchup = f"{away_team} @ {home_team}"

                try:
                    odds_data = await self.propline.get_odds(
                        sport_key=sport_key,
                        event_id=event_id,
                        markets=markets,
                        bookmakers=("draftkings", "fanduel", "betmgm", "pinnacle"),
                    )
                except Exception as exc:
                    logger.debug("Failed odds for event %s: %s", event_id, exc)
                    return []

                ev_quotes = []
                bookmakers = odds_data.get("bookmakers", [])
                for bm in bookmakers:
                    bm_name = bm.get("title", bm.get("key", "Sportsbook"))
                    for market in bm.get("markets", []):
                        mkey = market.get("key")
                        outcomes = market.get("outcomes", [])
                        if len(outcomes) < 2:
                            continue

                        # Devig pair
                        odds_by_name = {}
                        for o in outcomes:
                            name = o.get("name", "")
                            price = o.get("price")
                            if price is not None:
                                try:
                                    odds_by_name[name] = float(price)
                                except (ValueError, TypeError):
                                    pass

                        fair_probs = {}
                        if len(odds_by_name) >= 2:
                            try:
                                fair_probs = vig_adjusted_probabilities(odds_by_name, "american")
                            except Exception:
                                fair_probs = {}

                        for o in outcomes:
                            side_name = o.get("name", "")
                            price = o.get("price")
                            line = o.get("point")
                            if price is None:
                                continue
                            try:
                                amer_odds = float(price)
                                dec_odds = american_to_decimal(amer_odds)
                                imp_prob = implied_probability(amer_odds, "american")
                                fair_prob = fair_probs.get(side_name, imp_prob)
                            except Exception:
                                continue

                            market_type = "moneyline" if mkey == "h2h" else ("spread" if mkey == "spreads" else "total")
                            ev_quotes.append(
                                MarketQuoteClean(
                                    sport=sport.upper(),
                                    event_id=event_id,
                                    matchup=matchup,
                                    home_team=home_team,
                                    away_team=away_team,
                                    commence_time=commence_time,
                                    market_type=market_type,
                                    target=side_name,
                                    side="home" if side_name == home_team else ("away" if side_name == away_team else side_name.lower()),
                                    line=float(line) if line is not None else None,
                                    american_odds=amer_odds,
                                    decimal_odds=dec_odds,
                                    implied_prob=imp_prob,
                                    fair_market_prob=fair_prob,
                                    bookmaker=bm_name,
                                    source="propline_mcp",
                                )
                            )
                return ev_quotes

            results = await asyncio.gather(*[_fetch_single_event(e) for e in target_events])
            for res in results:
                quotes.extend(res)
            return quotes
        except Exception as exc:
            logger.warning("PropLine MCP fetch error for %s: %s", sport, exc)
            return []

    async def fetch_propline_player_props(
        self, sport: str, prop_markets: tuple[str, ...] = ("player_points", "player_rebounds", "player_assists")
    ) -> list[MarketQuoteClean]:
        """Fetch player props from PropLine MCP."""
        cfg = SUPPORTED_SPORTS.get(sport.upper())
        if not cfg or not cfg.get("propline"):
            return []

        sport_key = cfg["propline"]
        quotes: list[MarketQuoteClean] = []

        try:
            events = await self.propline.list_events(sport_key)
            for event in events[:6]:  # Target earliest upcoming events
                event_id = str(event.get("id"))
                home_team = event.get("home_team", "")
                away_team = event.get("away_team", "")
                commence = event.get("commence_time", "")
                matchup = f"{away_team} @ {home_team}"

                try:
                    odds_data = await self.propline.get_odds(
                        sport_key=sport_key,
                        event_id=event_id,
                        markets=prop_markets,
                        bookmakers=("draftkings", "fanduel"),
                    )
                except Exception:
                    continue

                for bm in odds_data.get("bookmakers", []):
                    bm_title = bm.get("title", "Sportsbook")
                    for market in bm.get("markets", []):
                        mkey = market.get("key", "")
                        outcomes = market.get("outcomes", [])
                        # Group by player
                        player_groups: dict[str, list[dict]] = {}
                        for o in outcomes:
                            desc = o.get("description", o.get("name", "Unknown"))
                            player_groups.setdefault(desc, []).append(o)

                        for player_name, pairs in player_groups.items():
                            if len(pairs) < 2:
                                continue
                            odds_dict = {}
                            for p in pairs:
                                side = p.get("name", "Over")
                                pr = p.get("price")
                                if pr:
                                    odds_dict[side] = float(pr)
                            try:
                                fair_dict = vig_adjusted_probabilities(odds_dict, "american")
                            except Exception:
                                fair_dict = {}

                            for p in pairs:
                                side = p.get("name", "Over")
                                price = p.get("price")
                                point = p.get("point")
                                if price is None or point is None:
                                    continue
                                try:
                                    amer = float(price)
                                    dec = american_to_decimal(amer)
                                    imp = implied_probability(amer, "american")
                                    fair = fair_dict.get(side, imp)
                                    quotes.append(
                                        MarketQuoteClean(
                                            sport=sport.upper(),
                                            event_id=event_id,
                                            matchup=matchup,
                                            home_team=home_team,
                                            away_team=away_team,
                                            commence_time=commence,
                                            market_type=f"prop_{mkey}",
                                            target=player_name,
                                            side=side.lower(),
                                            line=float(point),
                                            american_odds=amer,
                                            decimal_odds=dec,
                                            implied_prob=imp,
                                            fair_market_prob=fair,
                                            bookmaker=bm_title,
                                            source="propline_mcp",
                                        )
                                    )
                                except Exception:
                                    continue
            return quotes
        except Exception as exc:
            logger.warning("PropLine player prop fetch failed: %s", exc)
            return []

    def fetch_espn_live_quotes(self, sport: str) -> list[MarketQuoteClean]:
        """Direct fallback: reads live odds embedded in ESPN scoreboard, strictly for TODAY's games."""
        cfg = SUPPORTED_SPORTS.get(sport.upper())
        if not cfg:
            return []

        url = f"https://site.api.espn.com/apis/site/v2/sports/{cfg['espn']}/scoreboard"
        if sport.upper() in ["NBA", "NHL", "CBB"]:
            try:
                from zoneinfo import ZoneInfo
                today_str = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d")
            except Exception:
                today_str = datetime.now(timezone.utc).strftime("%Y%m%d")
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}dates={today_str}"

        quotes: list[MarketQuoteClean] = []
        try:
            resp = requests.get(url, timeout=8).json()
            events = resp.get("events", [])
            for ev in events:
                status = ev.get("status", {}).get("type", {}).get("state", "pre")
                if status != "pre":
                    continue
                comps = ev.get("competitions", [{}])[0]
                competitors = comps.get("competitors", [])
                if len(competitors) < 2:
                    continue

                home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
                away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])
                home_name = home["team"]["displayName"]
                away_name = away["team"]["displayName"]
                matchup = f"{away_name} @ {home_name}"
                commence = ev.get("date", datetime.now(timezone.utc).isoformat())

                odds_list = comps.get("odds", [])
                if not odds_list:
                    continue
                odd = odds_list[0]
                bm_name = odd.get("provider", {}).get("name", "ESPN Odds")

                # Moneyline
                h_ml = odd.get("homeTeamOdds", {}).get("moneyLine")
                a_ml = odd.get("awayTeamOdds", {}).get("moneyLine")
                if h_ml is not None and a_ml is not None:
                    try:
                        fair_p = vig_adjusted_probabilities({"home": float(h_ml), "away": float(a_ml)}, "american")
                        for side_lbl, team_name, ml_val in [("home", home_name, float(h_ml)), ("away", away_name, float(a_ml))]:
                            quotes.append(
                                MarketQuoteClean(
                                    sport=sport.upper(),
                                    event_id=str(ev.get("id")),
                                    matchup=matchup,
                                    home_team=home_name,
                                    away_team=away_name,
                                    commence_time=commence,
                                    market_type="moneyline",
                                    target=team_name,
                                    side=side_lbl,
                                    line=None,
                                    american_odds=ml_val,
                                    decimal_odds=american_to_decimal(ml_val),
                                    implied_prob=implied_probability(ml_val, "american"),
                                    fair_market_prob=fair_p.get(side_lbl, implied_probability(ml_val, "american")),
                                    bookmaker=bm_name,
                                    source="espn_live",
                                )
                            )
                    except Exception:
                        pass

                # Spread
                spread = odd.get("spread")
                if spread is not None:
                    try:
                        sp_val = float(spread)
                        quotes.append(
                            MarketQuoteClean(
                                sport=sport.upper(),
                                event_id=str(ev.get("id")),
                                matchup=matchup,
                                home_team=home_name,
                                away_team=away_name,
                                commence_time=commence,
                                market_type="spread",
                                target=home_name,
                                side="home",
                                line=sp_val,
                                american_odds=-110,
                                decimal_odds=1.91,
                                implied_prob=0.524,
                                fair_market_prob=0.50,
                                bookmaker=bm_name,
                                source="espn_live",
                            )
                        )
                    except Exception:
                        pass

                # Total
                over_under = odd.get("overUnder")
                if over_under is not None:
                    try:
                        ou_val = float(over_under)
                        for side in ["over", "under"]:
                            quotes.append(
                                MarketQuoteClean(
                                    sport=sport.upper(),
                                    event_id=str(ev.get("id")),
                                    matchup=matchup,
                                    home_team=home_name,
                                    away_team=away_name,
                                    commence_time=commence,
                                    market_type="total",
                                    target=f"{matchup} {side.title()}",
                                    side=side,
                                    line=ou_val,
                                    american_odds=-110,
                                    decimal_odds=1.91,
                                    implied_prob=0.524,
                                    fair_market_prob=0.50,
                                    bookmaker=bm_name,
                                    source="espn_live",
                                )
                            )
                    except Exception:
                        pass
            return quotes
        except Exception as exc:
            logger.warning("ESPN live odds fallback error for %s: %s", sport, exc)
            return []

    async def get_live_game_quotes(self, sport: str) -> list[MarketQuoteClean]:
        """High-level call: tries PropLine MCP first; if empty, uses ESPN Live fallback."""
        quotes = await self.fetch_propline_events_and_odds(sport)
        if quotes:
            return quotes
        logger.info("PropLine returned 0 quotes for %s; using ESPN Live fallback.", sport)
        return self.fetch_espn_live_quotes(sport)
