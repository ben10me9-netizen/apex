from __future__ import annotations

from dataclasses import dataclass
import json
from math import isfinite
import os
from pathlib import Path
import sqlite3
from typing import Protocol


@dataclass(frozen=True)
class MarketQuote:
    event_id: int
    market_type: str
    side: str
    line: float | None
    american_odds: float | None
    source: str
    bookmaker: str | None
    market_period: str
    retrieved_at: str


@dataclass(frozen=True)
class MarketDataBatch:
    quotes: list[MarketQuote]
    warnings: list[str]


class MarketDataProvider(Protocol):
    enabled: bool

    def quotes_for_events(
        self,
        league: str | None,
        event_ids: list[int],
    ) -> MarketDataBatch:
        ...


def _american_price(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if price != 0 and isfinite(price) else None


def _line_value(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        line = float(value)
        return line if isfinite(line) else None
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower().removeprefix("o").removeprefix("u")
    try:
        line = float(normalized)
    except ValueError:
        return None
    return line if isfinite(line) else None


def _odds_objects(payload: object) -> list[dict]:
    found: list[dict] = []
    if isinstance(payload, dict):
        value = payload.get("odds")
        if isinstance(value, list):
            found.extend(item for item in value if isinstance(item, dict))
        for key, child in payload.items():
            if key != "odds":
                found.extend(_odds_objects(child))
    elif isinstance(payload, list):
        for child in payload:
            found.extend(_odds_objects(child))
    return found


def parse_espn_market_quotes(
    event_id: int,
    raw_json: str,
    source: str,
    retrieved_at: str,
) -> list[MarketQuote]:
    if source not in {"espn_nba_scoreboard", "espn_nfl_scoreboard"}:
        return []
    payload = json.loads(raw_json)
    quotes: list[MarketQuote] = []
    for odds in _odds_objects(payload):
        provider_info = odds.get("provider")
        bookmaker = (
            provider_info.get("name")
            if isinstance(provider_info, dict)
            else None
        )
        total_line = _line_value(odds.get("overUnder"))
        for market_type, key, sides in (
            ("moneyline", "moneyline", ("home", "away")),
            ("spread", "pointSpread", ("home", "away")),
            ("game_total", "total", ("over", "under")),
        ):
            market = odds.get(key)
            if not isinstance(market, dict):
                continue
            for side in sides:
                side_data = market.get(side)
                if not isinstance(side_data, dict):
                    continue
                for period in ("open", "close"):
                    period_data = side_data.get(period)
                    if not isinstance(period_data, dict):
                        continue
                    line = _line_value(period_data.get("line"))
                    if market_type == "game_total" and line is None:
                        line = total_line
                    price = _american_price(period_data.get("odds"))
                    if line is None and price is None:
                        continue
                    quotes.append(MarketQuote(
                        event_id=event_id,
                        market_type=market_type,
                        side=side,
                        line=line,
                        american_odds=price,
                        source=source,
                        bookmaker=bookmaker,
                        market_period=period,
                        retrieved_at=retrieved_at,
                    ))
    return quotes


class StoredESPNMarketDataProvider:
    enabled = True
    external = False

    def __init__(self, database_path: Path) -> None:
        self.database_path = database_path

    def quotes_for_events(
        self,
        league: str | None,
        event_ids: list[int],
    ) -> MarketDataBatch:
        if not event_ids or not self.database_path.is_file():
            return MarketDataBatch([], [])
        sources = {
            "nba": ("espn_nba_scoreboard",),
            "nfl": ("espn_nfl_scoreboard",),
            None: ("espn_nba_scoreboard", "espn_nfl_scoreboard"),
        }.get(league)
        if sources is None:
            raise ValueError(f"Unsupported market-data league: {league}")

        placeholders = ",".join("?" for _ in event_ids)
        source_placeholders = ",".join("?" for _ in sources)
        connection = sqlite3.connect(
            self.database_path.as_uri() + "?mode=ro",
            uri=True,
            timeout=5,
        )
        try:
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA query_only=ON")
            tables = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if not {"raw_responses", "events"}.issubset(tables):
                return MarketDataBatch(
                    [],
                    ["Stored scoreboard responses or events are unavailable."],
                )
            rows = connection.execute(
                f"""SELECT rr.response_id, rr.record_id, rr.raw_json,
                           rr.retrieval_timestamp, rr.source
                    FROM raw_responses rr
                    JOIN events e ON e.event_id=rr.record_id
                    WHERE rr.table_name='events'
                      AND rr.source IN ({source_placeholders})
                      AND rr.record_id IN ({placeholders})
                      AND instr(rr.raw_json, '"odds"') > 0
                    ORDER BY rr.retrieval_timestamp DESC, rr.response_id DESC""",
                (*sources, *event_ids),
            ).fetchall()
        finally:
            connection.close()

        quotes: list[MarketQuote] = []
        warnings: list[str] = []
        seen: set[tuple[int, str, str, str, str | None]] = set()
        for row in rows:
            try:
                event_quotes = parse_espn_market_quotes(
                    row["record_id"],
                    row["raw_json"],
                    row["source"],
                    row["retrieval_timestamp"],
                )
            except json.JSONDecodeError:
                warnings.append(
                    f"Stored scoreboard response {row['response_id']} is not valid JSON."
                )
                continue
            for quote in event_quotes:
                key = (
                    quote.event_id,
                    quote.market_type,
                    quote.side,
                    quote.market_period,
                    quote.bookmaker,
                )
                if key not in seen:
                    seen.add(key)
                    quotes.append(quote)
        return MarketDataBatch(quotes, warnings)


class DisabledMarketDataProvider:
    enabled = False
    external = True

    def quotes_for_events(
        self,
        league: str | None,
        event_ids: list[int],
    ) -> MarketDataBatch:
        return MarketDataBatch([], ["External market-data provider is disabled."])


class ConfiguredOddsApiProvider:
    """Optional provider shell. It never makes live requests unless explicitly enabled."""

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self.external = True
        self.api_key = os.environ.get("ODDS_API_KEY")

    def quotes_for_events(
        self,
        league: str | None,
        event_ids: list[int],
    ) -> MarketDataBatch:
        if not self.enabled:
            return MarketDataBatch([], ["The Odds API adapter is disabled."])
        if not self.api_key or "your_" in self.api_key.lower():
            return MarketDataBatch([], ["ODDS_API_KEY is not configured."])
        return MarketDataBatch(
            [],
            ["Live HTTP retrieval is not enabled in this build."],
        )
