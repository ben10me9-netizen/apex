from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client

logger = logging.getLogger(__name__)

PROPLINE_SPORT_KEYS = {
    "nba": "basketball_nba",
    "nfl": "football_nfl",
}

GAME_MARKETS = ("h2h", "spreads", "totals")

PLAYER_MARKETS = {
    "nba": (
        "player_points",
        "player_rebounds",
        "player_assists",
        "player_threes",
        "player_steals",
        "player_blocks",
        "player_points_rebounds_assists",
        "player_points_rebounds",
        "player_points_assists",
        "player_rebounds_assists",
        "player_blocks_steals",
        "player_double_double",
        "player_triple_double",
        "player_fantasy_score",
    ),
    "nfl": (
        "player_pass_yds",
        "player_pass_tds",
        "player_pass_completions",
        "player_rush_yds",
        "player_reception_yds",
        "player_receptions",
        "player_anytime_td",
        "player_rush_tds",
        "player_reception_tds",
        "player_1st_td",
        "player_2plus_td",
        "player_3plus_td",
        "player_pass_rush_yds",
        "player_rush_reception_yds",
    ),
}

_NORMALIZED_MARKETS = {
    "player_pass_yds": "passing_yards",
    "player_pass_tds": "passing_touchdowns",
    "player_pass_completions": "passing_completions",
    "player_rush_yds": "rushing_yards",
    "player_reception_yds": "receiving_yards",
    "player_receptions": "receptions",
    "player_anytime_td": "anytime_touchdown",
    "player_rush_tds": "rushing_touchdowns",
    "player_reception_tds": "receiving_touchdowns",
    "player_1st_td": "first_touchdown",
    "player_2plus_td": "two_or_more_touchdowns",
    "player_3plus_td": "three_or_more_touchdowns",
}


class ProplineProviderError(RuntimeError):
    def __init__(self, code: str, public_message: str) -> None:
        super().__init__(public_message)
        self.code = code
        self.public_message = public_message


def _default_config_path() -> Path:
    configured = os.environ.get("PROPLINE_MCP_CONFIG")
    if configured:
        return Path(configured).expanduser()
    copilot_home = os.environ.get("COPILOT_HOME")
    root = Path(copilot_home).expanduser() if copilot_home else Path.home() / ".copilot"
    return root / "mcp-config.json"


def _validated_endpoint(url: object) -> str:
    if not isinstance(url, str):
        raise ProplineProviderError(
            "configuration_error",
            "PropLine MCP URL is missing from its runtime configuration.",
        )
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise ProplineProviderError(
            "configuration_error",
            "PropLine MCP URL is invalid.",
        ) from exc
    if (
        parsed.scheme != "https"
        or parsed.hostname != "mcp.prop-line.com"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or port not in (None, 443)
    ):
        raise ProplineProviderError(
            "configuration_error",
            "PropLine MCP must use its configured HTTPS endpoint.",
        )
    return url


def _validated_headers(value: object) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ProplineProviderError(
            "configuration_error",
            "PropLine MCP headers must be a key/value object.",
        )
    headers: dict[str, str] = {}
    allowed = {"authorization", "x-api-key"}
    for key, header_value in value.items():
        if (
            not isinstance(key, str)
            or key.lower() not in allowed
            or not isinstance(header_value, str)
            or not header_value
            or "\r" in header_value
            or "\n" in header_value
        ):
            raise ProplineProviderError(
                "configuration_error",
                "PropLine MCP has an unsupported or invalid authentication header.",
            )
        headers[key] = header_value
    return headers


def _load_runtime_configuration(
    config_path: Path | None = None,
) -> tuple[str, dict[str, str]]:
    if config_path is None:
        environment_url = os.environ.get("PROPLINE_MCP_URL")
        if environment_url:
            return _validated_endpoint(environment_url), {}

    path = config_path or _default_config_path()
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProplineProviderError(
            "configuration_error",
            "PropLine MCP is not configured for the backend runtime.",
        ) from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ProplineProviderError(
            "configuration_error",
            "PropLine MCP runtime configuration could not be read.",
        ) from exc

    if not isinstance(config, dict) or not isinstance(config.get("mcpServers"), dict):
        raise ProplineProviderError(
            "configuration_error",
            "PropLine MCP runtime configuration has an invalid structure.",
        )
    server = config["mcpServers"].get("propline")
    if not isinstance(server, dict) or server.get("type") != "http":
        raise ProplineProviderError(
            "configuration_error",
            "A remote HTTP PropLine MCP server is not configured.",
        )
    return (
        _validated_endpoint(server.get("url")),
        _validated_headers(server.get("headers")),
    )


def _json_from_tool_result(result: Any) -> object:
    if getattr(result, "isError", False):
        raise ProplineProviderError(
            "tool_error",
            "PropLine MCP returned an error for the requested data.",
        )
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, (dict, list)):
        return structured
    for content in getattr(result, "content", []):
        text = getattr(content, "text", None)
        if not isinstance(text, str):
            continue
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            continue
    raise ProplineProviderError(
        "invalid_response",
        "PropLine MCP returned data in an unsupported format.",
    )


class ProplineMCPProvider:
    """Read-only runtime client for the configured PropLine remote MCP server."""

    def __init__(
        self,
        config_path: Path | None = None,
    ) -> None:
        try:
            self.url, self.headers = _load_runtime_configuration(config_path)
            self.configuration_error: ProplineProviderError | None = None
        except ProplineProviderError as exc:
            self.url = None
            self.headers = {}
            self.configuration_error = exc

    @property
    def configured(self) -> bool:
        return self.url is not None

    def _require_configuration(self) -> tuple[str, dict[str, str]]:
        if self.configuration_error is not None:
            raise self.configuration_error
        if self.url is None:
            raise ProplineProviderError(
                "configuration_error",
                "PropLine MCP is not configured for the backend runtime.",
            )
        return self.url, self.headers

    async def health(self) -> dict[str, Any]:
        if not self.configured:
            return {
                "provider": "propline_mcp",
                "configured": False,
                "connected": False,
                "available": False,
                "message": self.configuration_error.public_message,
            }
        try:
            url, headers = self._require_configuration()
            async with streamablehttp_client(
                url,
                headers=headers,
                timeout=20,
                sse_read_timeout=30,
            ) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.list_tools()
            tool_names = {tool.name for tool in result.tools}
            required_tools = {
                "propline_list_events",
                "propline_get_odds",
            }
            missing = sorted(required_tools - tool_names)
            return {
                "provider": "propline_mcp",
                "configured": True,
                "connected": True,
                "available": not missing,
                "tool_count": len(tool_names),
                "required_tools_missing": missing,
                "message": (
                    "PropLine MCP is reachable."
                    if not missing
                    else "PropLine MCP is reachable but required read-only tools are missing."
                ),
                "later_integration_tools": [
                    name
                    for name in (
                        "propline_search_players",
                        "propline_get_player_history",
                        "propline_get_player_trends",
                        "propline_get_injuries",
                        "propline_get_lineups",
                        "propline_get_event_stats",
                    )
                    if name in tool_names
                ],
            }
        except ProplineProviderError as exc:
            return {
                "provider": "propline_mcp",
                "configured": True,
                "connected": False,
                "available": False,
                "error_code": exc.code,
                "message": exc.public_message,
            }
        except Exception as exc:
            logger.warning(
                "PropLine MCP health check failed (%s).",
                type(exc).__name__,
            )
            return {
                "provider": "propline_mcp",
                "configured": True,
                "connected": False,
                "available": False,
                "error_code": "connection_error",
                "message": "Could not connect to PropLine MCP.",
            }

    async def _call_tool(self, name: str, arguments: dict[str, object]) -> object:
        url, headers = self._require_configuration()
        try:
            async with streamablehttp_client(
                url,
                headers=headers,
                timeout=40,
                sse_read_timeout=90,
            ) as (read_stream, write_stream, _):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.call_tool(name, arguments)
            return _json_from_tool_result(result)
        except ProplineProviderError:
            raise
        except Exception as exc:
            logger.warning(
                "PropLine MCP tool %s failed (%s).",
                name,
                type(exc).__name__,
            )
            raise ProplineProviderError(
                "connection_error",
                "Could not retrieve data from PropLine MCP.",
            ) from exc

    async def list_events(self, sport_key: str) -> list[dict[str, Any]]:
        payload = await self._call_tool(
            "propline_list_events",
            {"sport_key": sport_key, "live": False},
        )
        if isinstance(payload, dict):
            payload = payload.get("events", payload.get("data"))
        if not isinstance(payload, list):
            raise ProplineProviderError(
                "invalid_response",
                "PropLine MCP returned an invalid event list.",
            )
        return [event for event in payload if isinstance(event, dict)]

    async def get_odds(
        self,
        sport_key: str,
        event_id: str,
        markets: tuple[str, ...],
        bookmakers: tuple[str, ...],
    ) -> dict[str, Any]:
        payload = await self._call_tool(
            "propline_get_odds",
            {
                "sport_key": sport_key,
                "event_id": event_id,
                "markets": ",".join(markets),
                "bookmakers": ",".join(bookmakers),
            },
        )
        if not isinstance(payload, dict):
            raise ProplineProviderError(
                "invalid_response",
                "PropLine MCP returned an invalid odds response.",
            )
        return payload


def _parse_utc(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def _event_identity_matches(
    local_event: dict[str, Any],
    provider_event: dict[str, Any],
) -> bool:
    if local_event.get("home_team_name") != provider_event.get("home_team"):
        return False
    if local_event.get("away_team_name") != provider_event.get("away_team"):
        return False
    local_start = _parse_utc(local_event.get("event_date_utc"))
    provider_start = _parse_utc(provider_event.get("commence_time"))
    return local_start is not None and local_start == provider_start


def match_provider_event(
    local_events: list[dict[str, Any]],
    provider_event: dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None, str]:
    provider_espn_id = provider_event.get("espn_event_id")
    if provider_espn_id is not None:
        candidates = [
            event
            for event in local_events
            if str(event.get("espn_event_id")) == str(provider_espn_id)
            and _event_identity_matches(event, provider_event)
        ]
        method = "espn_event_id"
    else:
        candidates = [
            event
            for event in local_events
            if _event_identity_matches(event, provider_event)
        ]
        method = "exact_teams_and_commence_time"

    if len(candidates) == 1:
        return candidates[0], method, "matched"
    if len(candidates) > 1:
        return None, None, "ambiguous"
    return None, None, "unmatched"


def _number(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if number == number and abs(number) != float("inf") else None


def _market_category(key: str, description: str) -> str:
    if key == "h2h":
        return "moneyline"
    if key == "spreads":
        return "spread"
    if key == "totals":
        return (
            "team_total"
            if description.lower().startswith("team total")
            else "game_total"
        )
    if key.startswith("player_"):
        return _NORMALIZED_MARKETS.get(key, key.removeprefix("player_"))
    return key


def _suspended(*objects: dict[str, Any]) -> bool:
    for item in objects:
        if item.get("suspended") is True or item.get("is_suspended") is True:
            return True
        if item.get("suspended_at"):
            return True
        if str(item.get("status", "")).lower() in {"suspended", "closed"}:
            return True
    return False


def normalize_propline_odds(
    payload: dict[str, Any],
    local_event: dict[str, Any],
    now: datetime | None = None,
    max_quote_age_seconds: int = 15 * 60,
) -> list[dict[str, Any]]:
    bookmakers = payload.get("bookmakers")
    if not isinstance(bookmakers, list):
        raise ProplineProviderError(
            "invalid_response",
            "PropLine odds response did not contain a bookmaker list.",
        )
    as_of = now or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=timezone.utc)
    as_of = as_of.astimezone(timezone.utc)
    quotes: list[dict[str, Any]] = []

    for bookmaker in bookmakers:
        if not isinstance(bookmaker, dict):
            continue
        markets = bookmaker.get("markets", [])
        if not isinstance(markets, list):
            raise ProplineProviderError(
                "invalid_response",
                "PropLine bookmaker data contained an invalid market list.",
            )
        for market in markets:
            if not isinstance(market, dict):
                continue
            market_key = str(market.get("key", ""))
            description = str(market.get("description", ""))
            category = _market_category(market_key, description)
            outcomes = market.get("outcomes", [])
            if outcomes is None:
                continue
            if not isinstance(outcomes, list):
                raise ProplineProviderError(
                    "invalid_response",
                    "PropLine market data contained an invalid outcome list.",
                )
            for outcome in outcomes:
                if not isinstance(outcome, dict):
                    continue
                timestamp_value = (
                    outcome.get("last_seen_at")
                    or market.get("last_update")
                    or payload.get("last_update")
                )
                timestamp = _parse_utc(timestamp_value)
                age = (
                    (as_of - timestamp).total_seconds()
                    if timestamp is not None
                    else None
                )
                if age is not None and age < -60:
                    age = None
                elif age is not None and age < 0:
                    age = 0.0
                stale = (
                    age > max_quote_age_seconds
                    if age is not None
                    else None
                )
                is_suspended = _suspended(bookmaker, market, outcome)
                price = _number(outcome.get("price"))
                if price == 0:
                    price = None
                status = (
                    "suspended"
                    if is_suspended
                    else "unpriced"
                    if price is None
                    else "stale"
                    if stale is True
                    else "available"
                    if stale is False
                    else "freshness_unknown"
                )
                player_name = outcome.get("description") or outcome.get("player")
                provider_player_id = next(
                    (
                        outcome[key]
                        for key in ("player_id", "provider_player_id", "participant_id")
                        if outcome.get(key) is not None
                    ),
                    None,
                )
                quotes.append({
                    "local_event_id": local_event["event_id"],
                    "espn_event_id": local_event.get("espn_event_id"),
                    "provider_event_id": str(payload.get("id", "")),
                    "market_type": category,
                    "provider_market_key": market_key,
                    "market_description": description,
                    "line_type": market.get("line_type"),
                    "selection": outcome.get("name"),
                    "player_name": player_name,
                    "provider_player_id": provider_player_id,
                    "local_player_id": None,
                    "player_identity_status": (
                        "provider_id_present_local_unmapped"
                        if provider_player_id is not None
                        else "unmapped_exact_identity_required"
                    ) if player_name else None,
                    "line": _number(outcome.get("point")),
                    "american_odds": price,
                    "bookmaker_key": bookmaker.get("key"),
                    "bookmaker": bookmaker.get("title"),
                    "quote_timestamp": timestamp_value,
                    "last_change_at": (
                        outcome.get("last_change_at")
                        or market.get("last_change_at")
                    ),
                    "age_seconds": round(age, 3) if age is not None else None,
                    "stale": stale,
                    "suspended": is_suspended,
                    "status": status,
                    "source": "prop_line",
                })
    return quotes
