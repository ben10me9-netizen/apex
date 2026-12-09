"""Read-only local API for the AdvancedBettingEngine dashboard."""

from contextlib import contextmanager
from datetime import datetime, timezone
from math import isclose
import os
from pathlib import Path
import sqlite3
import sys
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from analysis.engine import AnalysisEngine, AnalysisRequest
from backtesting.engine import evaluate_recent_games
from backtesting.player import evaluate_player_projections
from simulation.game import simulate_game
from simulation.monte_carlo import monte_carlo_normal
from prediction.foundation import guarded_probability
from market_analysis.provider import (
    DisabledMarketDataProvider,
    MarketQuote,
    StoredESPNMarketDataProvider,
)
from market_analysis.propline_provider import (
    GAME_MARKETS,
    PLAYER_MARKETS,
    PROPLINE_SPORT_KEYS,
    ProplineMCPProvider,
    ProplineProviderError,
    match_provider_event,
    normalize_propline_odds,
)
from market_analysis.ranking import assess_candidate, rank_opportunities

from database.path import get_database_path

DB_PATH = get_database_path()
MARKET_QUOTE_MAX_AGE_SECONDS = 15 * 60

EXPECTED_TABLES = (
    "sports",
    "leagues",
    "teams",
    "players",
    "events",
    "roster_members",
    "injury_reports",
    "collection_runs",
    "raw_responses",
    "game_team_stats",
    "game_player_stats",
    "player_team_history",
)
SUPPORTED_LEAGUES = ("nba", "nfl")
MAX_PAGE_SIZE = 200

app = FastAPI(
    title="AdvancedBettingEngine Local API",
    description="Read-only access to the local sports analytics database.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ],
    allow_credentials=False,
    allow_methods=["GET"],
    allow_headers=["*"],
)


@contextmanager
def database_connection() -> Iterator[sqlite3.Connection]:
    if not DB_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"SQLite database is unavailable at {DB_PATH}.",
        )

    connection = None
    try:
        connection = sqlite3.connect(
            DB_PATH.as_uri() + "?mode=ro",
            uri=True,
            timeout=5,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
    except sqlite3.Error as exc:
        if connection is not None:
            connection.close()
        raise HTTPException(
            status_code=503,
            detail=f"Could not open the SQLite database read-only: {exc}",
        ) from exc

    try:
        yield connection
    finally:
        connection.close()


def existing_tables(connection: sqlite3.Connection) -> set[str]:
    return {
        row["name"]
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        )
    }


def table_columns(connection: sqlite3.Connection, table: str) -> set[str]:
    return {
        row["name"]
        for row in connection.execute(f'PRAGMA table_info("{table}")')
    }


def market_quote_age_seconds(
    retrieved_at: str,
    now: datetime,
) -> float | None:
    try:
        timestamp = datetime.fromisoformat(retrieved_at.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return None
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    age = (now - timestamp.astimezone(timezone.utc)).total_seconds()
    return max(0.0, age) if age >= -60 else None


def opposing_market_quote(
    quote: MarketQuote,
    quotes: list[MarketQuote],
) -> MarketQuote | None:
    opposing_side = {
        "home": "away",
        "away": "home",
        "over": "under",
        "under": "over",
    }.get(quote.side)
    if opposing_side is None:
        return None

    for candidate in quotes:
        if (
            candidate.event_id != quote.event_id
            or candidate.market_type != quote.market_type
            or candidate.side != opposing_side
            or candidate.bookmaker != quote.bookmaker
            or candidate.source != quote.source
            or candidate.market_period != quote.market_period
            or candidate.retrieved_at != quote.retrieved_at
        ):
            continue
        if quote.market_type == "moneyline":
            line_matches = quote.line is None and candidate.line is None
        elif quote.market_type == "spread":
            line_matches = (
                quote.line is not None
                and candidate.line is not None
                and isclose(quote.line, -candidate.line, abs_tol=0.01)
            )
        else:
            line_matches = (
                quote.line is not None
                and candidate.line is not None
                and isclose(quote.line, candidate.line, abs_tol=0.01)
            )
        if line_matches:
            return candidate
    return None


def table_status(
    connection: sqlite3.Connection,
    available_tables: set[str],
) -> dict[str, dict[str, int | bool | None]]:
    result: dict[str, dict[str, int | bool | None]] = {}
    for table in EXPECTED_TABLES:
        available = table in available_tables
        count = (
            connection.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
            if available
            else None
        )
        result[table] = {"available": available, "row_count": count}
    return result


def selected_columns(
    connection: sqlite3.Connection,
    table: str,
    candidates: tuple[str, ...],
) -> list[str]:
    available = table_columns(connection, table)
    return [column for column in candidates if column in available]


def fetch_rows(
    connection: sqlite3.Connection,
    table: str,
    candidates: tuple[str, ...],
    order_by: str | None = None,
    limit: int | None = None,
    offset: int = 0,
) -> list[dict]:
    columns = selected_columns(connection, table, candidates)
    select_clause = (
        ", ".join(f'"{column}"' for column in columns)
        if columns
        else "1 AS record_available"
    )
    sql = f'SELECT {select_clause} FROM "{table}"'
    if order_by and order_by in table_columns(connection, table):
        sql += f' ORDER BY "{order_by}"'
    params: tuple[int, ...] = ()
    if limit is not None:
        sql += " LIMIT ? OFFSET ?"
        params = (limit, offset)
    return [dict(row) for row in connection.execute(sql, params).fetchall()]


def league_count_map(
    connection: sqlite3.Connection,
    available_tables: set[str],
    table: str,
    key_column: str,
) -> dict[str, int] | None:
    if table not in available_tables or "leagues" not in available_tables:
        return None

    columns = table_columns(connection, table)
    league_columns = table_columns(connection, "leagues")
    if (
        key_column not in columns
        or "league_id" not in columns
        or "league_id" not in league_columns
        or "league_key" not in league_columns
    ):
        return None

    query = (
        f'SELECT l.league_key, COUNT(t."{key_column}") '
        f'FROM "{table}" t JOIN leagues l ON t.league_id = l.league_id '
        "GROUP BY l.league_key"
    )
    return {row[0]: row[1] for row in connection.execute(query)}


def player_counts_by_league(
    connection: sqlite3.Connection,
    available_tables: set[str],
) -> tuple[dict[str, int] | None, dict[str, int] | None]:
    if "players" not in available_tables:
        return None, None
    columns = table_columns(connection, "players")
    if "sport_key" not in columns or "player_id" not in columns:
        return None, None

    player_counts: dict[str, int] = {}
    placeholders: dict[str, int] = {}
    has_name = "player_name" in columns
    placeholder_expression = (
        "SUM(CASE WHEN lower(trim(player_name)) = 'team placeholder' "
        "THEN 1 ELSE 0 END)"
        if has_name
        else "NULL"
    )
    rows = connection.execute(
        "SELECT sport_key, COUNT(player_id), "
        f"{placeholder_expression} FROM players GROUP BY sport_key"
    )
    for sport_key, count, placeholder_count in rows:
        player_counts[sport_key] = count
        if placeholder_count is not None:
            placeholders[sport_key] = placeholder_count
    return player_counts, placeholders if has_name else None


def latest_collection_run(
    connection: sqlite3.Connection,
    available_tables: set[str],
) -> dict:
    if "collection_runs" not in available_tables:
        return {"status": "unavailable", "total_runs": None, "latest_run": None}

    columns = table_columns(connection, "collection_runs")
    total_runs = connection.execute(
        "SELECT COUNT(*) FROM collection_runs"
    ).fetchone()[0]
    if total_runs == 0:
        return {"status": "no_runs", "total_runs": 0, "latest_run": None}

    sort_column = "start_utc" if "start_utc" in columns else (
        "run_id" if "run_id" in columns else None
    )
    if sort_column is None:
        return {
            "status": "records_present",
            "total_runs": total_runs,
            "latest_run": None,
        }

    candidates = (
        "run_id",
        "sport_key",
        "run_type",
        "status",
        "records_processed",
        "records_inserted",
        "records_updated",
        "records_failed",
        "start_utc",
        "end_utc",
    )
    fields = selected_columns(connection, "collection_runs", candidates)
    latest = fetch_rows(
        connection,
        "collection_runs",
        tuple(fields),
        order_by=sort_column,
        limit=1,
    )
    return {
        "status": "runs_recorded",
        "total_runs": total_runs,
        "latest_run": latest[0] if latest else None,
    }


def missing_table_response(table: str) -> dict:
    return {
        "available": False,
        "items": [],
        "count": None,
        "total": None,
        "warning": f"Table '{table}' does not exist in this database.",
    }


def validate_league(league: str | None) -> None:
    if league is not None and league not in SUPPORTED_LEAGUES:
        raise HTTPException(
            status_code=422,
            detail=f"league must be one of: {', '.join(SUPPORTED_LEAGUES)}",
        )


def local_upcoming_events(
    connection: sqlite3.Connection,
    league: str,
) -> list[dict]:
    if not {"events", "leagues", "teams"}.issubset(existing_tables(connection)):
        raise HTTPException(
            status_code=503,
            detail="Game, league, or team tables are unavailable.",
        )
    rows = connection.execute(
        """SELECT e.event_id, e.espn_event_id, e.event_date_utc,
                  e.status, e.home_team_id, h.team_name AS home_team_name,
                  h.espn_team_id AS home_espn_team_id,
                  e.away_team_id, a.team_name AS away_team_name,
                  a.espn_team_id AS away_espn_team_id,
                  l.league_key
           FROM events e
           JOIN leagues l ON l.league_id=e.league_id
           JOIN teams h ON h.team_id=e.home_team_id
           JOIN teams a ON a.team_id=e.away_team_id
           WHERE l.league_key=?
             AND e.event_date_utc >= datetime('now')
             AND lower(coalesce(e.status,'')) NOT LIKE '%final%'
             AND lower(coalesce(e.status,'')) NOT LIKE '%cancel%'
             AND lower(coalesce(e.status,'')) NOT LIKE '%postpon%'
           ORDER BY e.event_date_utc, e.event_id""",
        (league,),
    ).fetchall()
    return [dict(row) for row in rows]


def local_event_by_id(
    connection: sqlite3.Connection,
    league: str,
    event_id: int,
) -> dict | None:
    if not {"events", "leagues", "teams"}.issubset(existing_tables(connection)):
        raise HTTPException(
            status_code=503,
            detail="Game, league, or team tables are unavailable.",
        )
    row = connection.execute(
        """SELECT e.event_id, e.espn_event_id, e.event_date_utc,
                  e.status, e.home_team_id, h.team_name AS home_team_name,
                  h.espn_team_id AS home_espn_team_id,
                  e.away_team_id, a.team_name AS away_team_name,
                  a.espn_team_id AS away_espn_team_id,
                  l.league_key
           FROM events e
           JOIN leagues l ON l.league_id=e.league_id
           JOIN teams h ON h.team_id=e.home_team_id
           JOIN teams a ON a.team_id=e.away_team_id
           WHERE l.league_key=? AND e.event_id=?""",
        (league, event_id),
    ).fetchone()
    return dict(row) if row else None


def map_exact_local_player_ids(
    connection: sqlite3.Connection,
    quotes: list[dict],
    league: str,
) -> None:
    if "players" not in existing_tables(connection):
        return
    columns = table_columns(connection, "players")
    if not {"player_id", "espn_player_id", "sport_key"}.issubset(columns):
        return

    cache: dict[str, list[int]] = {}
    for quote in quotes:
        source_id = quote.get("provider_player_id")
        if not isinstance(source_id, str) or not source_id:
            continue
        if source_id not in cache:
            rows = connection.execute(
                """SELECT player_id
                   FROM players
                   WHERE sport_key=? AND espn_player_id=?
                   LIMIT 2""",
                (league, source_id),
            ).fetchall()
            cache[source_id] = [row["player_id"] for row in rows]
        matches = cache[source_id]
        if len(matches) == 1:
            quote["local_player_id"] = matches[0]
            quote["player_identity_status"] = "matched_exact_espn_id"
        elif len(matches) > 1:
            quote["player_identity_status"] = "ambiguous_exact_espn_id"


@app.get("/api/health")
def health() -> dict:
    try:
        with database_connection() as connection:
            tables = existing_tables(connection)
            table_info = table_status(connection, tables)
        missing_tables = [
            table for table, info in table_info.items() if not info["available"]
        ]
        return {
            "status": "degraded" if missing_tables else "healthy",
            "database": {
                "path": str(DB_PATH),
                "exists": True,
                "connected": True,
                "read_only": True,
                "sqlite_version": sqlite3.sqlite_version,
            },
            "missing_tables": missing_tables,
            "error": None,
        }
    except HTTPException as exc:
        return {
            "status": "unavailable",
            "database": {
                "path": str(DB_PATH),
                "exists": DB_PATH.is_file(),
                "connected": False,
                "read_only": True,
                "sqlite_version": sqlite3.sqlite_version,
            },
            "missing_tables": list(EXPECTED_TABLES),
            "error": exc.detail,
        }


@app.get("/api/overview")
def overview() -> dict:
    with database_connection() as connection:
        available_tables = existing_tables(connection)
        tables = table_status(connection, available_tables)
        counts = {
            table: tables[table]["row_count"]
            for table in EXPECTED_TABLES
        }
        team_counts = league_count_map(
            connection,
            available_tables,
            "teams",
            "team_id",
        )
        event_counts = league_count_map(
            connection,
            available_tables,
            "events",
            "event_id",
        )
        player_counts, placeholder_counts = player_counts_by_league(
            connection,
            available_tables,
        )

        by_league = {}
        for league in SUPPORTED_LEAGUES:
            by_league[league] = {
                "teams": team_counts.get(league, 0) if team_counts is not None else None,
                "players": (
                    player_counts.get(league, 0)
                    if player_counts is not None
                    else None
                ),
                "player_placeholders": (
                    placeholder_counts.get(league, 0)
                    if placeholder_counts is not None
                    else None
                ),
                "events": (
                    event_counts.get(league, 0)
                    if event_counts is not None
                    else None
                ),
            }

        event_dates = None
        if "events" in available_tables:
            event_columns = table_columns(connection, "events")
            if "event_date_utc" in event_columns:
                date_row = connection.execute(
                    "SELECT MIN(event_date_utc), MAX(event_date_utc) FROM events"
                ).fetchone()
                event_dates = {"earliest": date_row[0], "latest": date_row[1]}

        collection = latest_collection_run(connection, available_tables)
        missing_tables = [
            table for table, info in tables.items() if not info["available"]
        ]
        return {
            "database": {
                "status": "degraded" if missing_tables else "healthy",
                "path": str(DB_PATH),
                "read_only": True,
                "sqlite_version": sqlite3.sqlite_version,
            },
            "counts": counts,
            "tables": tables,
            "by_league": by_league,
            "event_dates": event_dates,
            "collection": collection,
            "warnings": [
                f"Table '{table}' does not exist."
                for table in missing_tables
            ],
        }


@app.get("/api/sports")
def sports() -> dict:
    with database_connection() as connection:
        tables = existing_tables(connection)
        if "sports" not in tables:
            return missing_table_response("sports")
        items = fetch_rows(
            connection,
            "sports",
            ("sport_id", "sport_key", "sport_name"),
            order_by="sport_key",
        )
        return {
            "available": True,
            "items": items,
            "count": len(items),
            "warning": None,
        }


@app.get("/api/teams")
def teams(
    league: str | None = None,
    limit: int = Query(default=100, ge=1, le=MAX_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
) -> dict:
    validate_league(league)
    with database_connection() as connection:
        tables = existing_tables(connection)
        if "teams" not in tables:
            return missing_table_response("teams")

        joins = ""
        where = ""
        params: tuple = ()
        warning = None
        if league is not None:
            if (
                "leagues" not in tables
                or "league_id" not in table_columns(connection, "teams")
                or not {"league_id", "league_key"}.issubset(
                    table_columns(connection, "leagues")
                )
            ):
                return {
                    "available": True,
                    "items": [],
                    "count": 0,
                    "total": None,
                    "limit": limit,
                    "offset": offset,
                    "warning": "League filtering is unavailable because the required league columns are missing.",
                }
            joins = " JOIN leagues l ON t.league_id = l.league_id"
            where = " WHERE l.league_key = ?"
            params = (league,)

        selected = selected_columns(
            connection,
            "teams",
            (
                "team_id",
                "league_id",
                "espn_team_id",
                "team_name",
                "team_abbreviation",
                "conference",
                "division",
            ),
        )
        select_clause = ", ".join(f't."{column}"' for column in selected) or "1"
        if league is not None:
            select_clause += ", l.league_key AS league_key"
        elif "leagues" in tables and "league_id" in table_columns(connection, "teams"):
            joins = " LEFT JOIN leagues l ON t.league_id = l.league_id"
            select_clause += ", l.league_key AS league_key"
        count = connection.execute(
            f"SELECT COUNT(*) FROM teams t{joins}{where}",
            params,
        ).fetchone()[0]
        order_by = (
            ' ORDER BY t."team_name"'
            if "team_name" in table_columns(connection, "teams")
            else ""
        )
        items = [
            dict(row)
            for row in connection.execute(
                f"SELECT {select_clause} FROM teams t{joins}{where}"
                f"{order_by} LIMIT ? OFFSET ?",
                params + (limit, offset),
            ).fetchall()
        ]
        return {
            "available": True,
            "items": items,
            "count": len(items),
            "total": count,
            "limit": limit,
            "offset": offset,
            "warning": warning,
        }


@app.get("/api/players")
def players(
    league: str | None = None,
    limit: int = Query(default=100, ge=1, le=MAX_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
) -> dict:
    validate_league(league)
    with database_connection() as connection:
        tables = existing_tables(connection)
        if "players" not in tables:
            return missing_table_response("players")

        columns = table_columns(connection, "players")
        if league is not None and "sport_key" not in columns:
            return {
                "available": True,
                "items": [],
                "count": 0,
                "total": None,
                "placeholder_count": None,
                "limit": limit,
                "offset": offset,
                "warning": "League filtering is unavailable because players.sport_key is missing.",
            }

        where = " WHERE sport_key = ?" if league is not None else ""
        params: tuple = (league,) if league is not None else ()
        selected = selected_columns(
            connection,
            "players",
            (
                "player_id",
                "espn_player_id",
                "gsis_player_id",
                "sport_key",
                "player_name",
                "primary_position",
                "status",
                "current_team_id",
            ),
        )
        select_clause = ", ".join(f'"{column}"' for column in selected) or "1"
        if "player_name" in columns:
            select_clause += (
                ", CASE WHEN lower(trim(player_name)) = 'team placeholder' "
                "THEN 1 ELSE 0 END AS is_placeholder"
            )
        count = connection.execute(
            f"SELECT COUNT(*) FROM players{where}",
            params,
        ).fetchone()[0]
        placeholder_count = None
        if "player_name" in columns:
            placeholder_count = connection.execute(
                "SELECT COUNT(*) FROM players"
                + where
                + (" AND " if where else " WHERE ")
                + "lower(trim(player_name)) = 'team placeholder'",
                params,
            ).fetchone()[0]

        order_by = (
            ' ORDER BY "sport_key", "player_name"'
            if {"sport_key", "player_name"}.issubset(columns)
            else ""
        )
        items = [
            dict(row)
            for row in connection.execute(
                f"SELECT {select_clause} FROM players{where}{order_by} "
                "LIMIT ? OFFSET ?",
                params + (limit, offset),
            ).fetchall()
        ]
        for item in items:
            item["is_placeholder"] = bool(item.get("is_placeholder", False))
        return {
            "available": True,
            "items": items,
            "count": len(items),
            "total": count,
            "placeholder_count": placeholder_count,
            "limit": limit,
            "offset": offset,
            "warning": None,
        }


@app.get("/api/analysis/player/{player_id}")
def player_analysis(
    player_id: int,
    league: str = Query(...),
    stat_key: str | None = None,
    opponent_team_id: int | None = None,
    as_of: str | None = None,
) -> dict:
    validate_league(league)
    engine = AnalysisEngine(database_path=DB_PATH)
    try:
        return engine.analyze(
            AnalysisRequest(
                league=league,
                entity_type="player",
                entity_id=player_id,
                stat_key=stat_key,
                opponent_team_id=opponent_team_id,
                as_of=as_of,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/analysis/team/{team_id}")
def team_analysis(
    team_id: int,
    league: str = Query(...),
    as_of: str | None = None,
) -> dict:
    validate_league(league)
    engine = AnalysisEngine(database_path=DB_PATH)
    try:
        return engine.analyze(
            AnalysisRequest(
                league=league,
                entity_type="team",
                entity_id=team_id,
                as_of=as_of,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/games")
def games(
    league: str = Query(...),
    limit: int = Query(default=100, ge=1, le=MAX_PAGE_SIZE),
    offset: int = Query(default=0, ge=0),
    upcoming_only: bool = True,
    date: str | None = None,
) -> dict:
    validate_league(league)
    date_filter = ""
    if date:
        try:
            datetime.strptime(date, "%Y-%m-%d")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="date must use YYYY-MM-DD") from exc
        date_filter = " AND date(e.event_date_utc)=date(?)"
        date_parameters: tuple[object, ...] = (league, date)
    else:
        date_parameters = (league,)
    if upcoming_only:
        date_filter = (
            " AND e.event_date_utc >= datetime('now') "
            "AND lower(coalesce(e.status,'')) NOT LIKE '%final%'"
            "AND lower(coalesce(e.status,'')) NOT LIKE '%cancel%'"
            "AND lower(coalesce(e.status,'')) NOT LIKE '%postpon%'"
            + date_filter
        )
    with database_connection() as connection:
        if not {"events", "leagues", "teams"}.issubset(existing_tables(connection)):
            return {
                "available": False,
                "items": [],
                "count": 0,
                "total": None,
                "warning": "Game, league, or team tables are unavailable.",
            }
        base = (
            " FROM events e JOIN leagues l ON l.league_id=e.league_id "
            "JOIN teams h ON h.team_id=e.home_team_id "
            "JOIN teams a ON a.team_id=e.away_team_id "
            "WHERE l.league_key=?"
            + date_filter
        )
        total = connection.execute(
            "SELECT COUNT(*)" + base, date_parameters
        ).fetchone()[0]
        rows = connection.execute(
            """SELECT e.event_id, e.espn_event_id, e.event_date_utc,
                      e.status, e.home_team_id, h.team_name AS home_team_name,
                      e.away_team_id, a.team_name AS away_team_name,
                      e.score_home, e.score_away"""
            + base
            + " ORDER BY e.event_date_utc, e.event_id LIMIT ? OFFSET ?",
            (*date_parameters, limit, offset),
        ).fetchall()
    return {
        "available": True,
        "items": [dict(row) for row in rows],
        "count": len(rows),
        "total": total,
        "limit": limit,
        "offset": offset,
        "upcoming_only": upcoming_only,
        "warning": None if total else "No matching games are available.",
    }


@app.get("/api/provider/status")
def odds_provider_status() -> dict:
    configured_key = os.environ.get("ODDS_API_KEY")
    configured = bool(
        configured_key
        and configured_key.strip()
        and "your_" not in configured_key.lower()
    )
    return {
        "available": configured,
        "enabled": False,
        "provider": "odds_api" if configured else None,
        "credentials_configured": configured,
        "live_retrieval": False,
        "player_props_available": False,
        "game_markets_available": True,
        "stored_raw_snapshots_available": True,
        "supported_markets": [
            "moneyline",
            "spread",
            "game_total",
        ],
        "unsupported_markets": [
            "player_props",
            "team_total",
        ],
        "message": (
            "An ODDS_API_KEY is configured, but no live provider adapter is enabled."
            if configured
            else "No usable ODDS_API_KEY is configured. Stored ESPN game snapshots remain available; live player props are unavailable."
        ),
    }


@app.get("/api/propline/status")
async def propline_status() -> dict:
    return await ProplineMCPProvider().health()


@app.get("/api/propline/events")
async def propline_events(league: str = Query(...)) -> dict:
    validate_league(league)
    provider = ProplineMCPProvider()
    try:
        events = await provider.list_events(PROPLINE_SPORT_KEYS[league])
    except ProplineProviderError as exc:
        raise HTTPException(
            status_code=503 if exc.code == "configuration_error" else 502,
            detail=exc.public_message,
        ) from exc

    with database_connection() as connection:
        local_events = local_upcoming_events(connection, league)

    items = []
    for event in events:
        local_event, method, status = match_provider_event(local_events, event)
        items.append({
            "provider_event_id": str(event.get("id", "")),
            "espn_event_id": event.get("espn_event_id"),
            "sport_key": event.get("sport_key"),
            "home_team": event.get("home_team"),
            "provider_home_team_id": event.get("home_team_id"),
            "away_team": event.get("away_team"),
            "provider_away_team_id": event.get("away_team_id"),
            "commence_time": event.get("commence_time"),
            "matched": status == "matched",
            "match_status": status,
            "match_method": method,
            "local_event": local_event,
        })

    matched_count = sum(item["matched"] for item in items)
    return {
        "available": True,
        "provider": "propline_mcp",
        "league": league,
        "items": items,
        "count": len(items),
        "matched_count": matched_count,
        "unmatched_count": len(items) - matched_count,
        "warning": (
            None
            if matched_count
            else "No PropLine events matched local ESPN events by exact identity and start time."
        ),
    }


@app.get("/api/propline/events/{event_id}/odds")
async def propline_event_odds(
    event_id: int,
    league: str = Query(...),
    market_type: str = Query(default="game"),
    markets: str | None = None,
    bookmakers: str = Query(default="draftkings,fanduel"),
    line_type: str = Query(default="main"),
) -> dict:
    validate_league(league)
    if market_type not in {"game", "player"}:
        raise HTTPException(
            status_code=422,
            detail="market_type must be 'game' or 'player'.",
        )
    if line_type not in {"main", "all"}:
        raise HTTPException(
            status_code=422,
            detail="line_type must be 'main' or 'all'.",
        )

    allowed_markets = (
        GAME_MARKETS if market_type == "game" else PLAYER_MARKETS[league]
    )
    requested_markets = (
        tuple(dict.fromkeys(part.strip() for part in markets.split(",") if part.strip()))
        if markets is not None
        else allowed_markets
    )
    if not requested_markets or any(
        market not in allowed_markets for market in requested_markets
    ):
        raise HTTPException(
            status_code=422,
            detail=f"Requested market keys are not supported for {league} {market_type} markets.",
        )

    requested_books = tuple(
        dict.fromkeys(part.strip().lower() for part in bookmakers.split(",") if part.strip())
    )
    allowed_books = {
        "bovada", "draftkings", "fanduel", "pinnacle", "betmgm", "betrivers",
        "unibet", "betway", "hardrock", "fanatics", "betus", "betonlineag",
        "lowvig", "onexbet", "tab_au", "rebet", "fliff", "courtside",
        "sportzino", "heritage", "jazzsports", "youwager", "thrillzz",
        "prizepicks", "underdog", "sleeper", "dabble", "parlayplay", "pick6",
        "kalshi", "polymarket", "polymarket_us", "matchbook", "smarkets",
        "novig", "prophetx", "sxbet",
    }
    if not requested_books or any(book not in allowed_books for book in requested_books):
        raise HTTPException(
            status_code=422,
            detail="One or more bookmaker keys are unsupported.",
        )

    with database_connection() as connection:
        local_event = local_event_by_id(connection, league, event_id)
    if local_event is None:
        raise HTTPException(
            status_code=404,
            detail="The requested local event does not exist for this league.",
        )

    provider = ProplineMCPProvider()
    try:
        provider_events = await provider.list_events(PROPLINE_SPORT_KEYS[league])
    except ProplineProviderError as exc:
        raise HTTPException(
            status_code=503 if exc.code == "configuration_error" else 502,
            detail=exc.public_message,
        ) from exc

    matches = []
    for event in provider_events:
        matched, method, status = match_provider_event([local_event], event)
        if matched is not None and status == "matched":
            matches.append((event, method))
    if not matches:
        raise HTTPException(
            status_code=404,
            detail="No exact PropLine event match exists for this local ESPN game.",
        )
    if len(matches) > 1:
        raise HTTPException(
            status_code=409,
            detail="More than one PropLine event matched this local ESPN game.",
        )
    provider_event, match_method = matches[0]

    try:
        payload = await provider.get_odds(
            PROPLINE_SPORT_KEYS[league],
            str(provider_event.get("id")),
            requested_markets,
            requested_books,
        )
    except ProplineProviderError as exc:
        raise HTTPException(
            status_code=503 if exc.code == "configuration_error" else 502,
            detail=exc.public_message,
        ) from exc

    try:
        quotes = normalize_propline_odds(
            payload,
            local_event,
            max_quote_age_seconds=MARKET_QUOTE_MAX_AGE_SECONDS,
        )
    except ProplineProviderError as exc:
        raise HTTPException(status_code=502, detail=exc.public_message) from exc
    if line_type == "main":
        quotes = [quote for quote in quotes if quote["line_type"] == "main"]
    with database_connection() as connection:
        map_exact_local_player_ids(connection, quotes, league)
    return {
        "available": True,
        "provider": "propline_mcp",
        "league": league,
        "event": {
            "local_event_id": local_event["event_id"],
            "espn_event_id": local_event.get("espn_event_id"),
            "provider_espn_event_id": provider_event.get("espn_event_id"),
            "provider_event_id": str(provider_event.get("id", "")),
            "home_team": local_event["home_team_name"],
            "provider_home_team_id": provider_event.get("home_team_id"),
            "away_team": local_event["away_team_name"],
            "provider_away_team_id": provider_event.get("away_team_id"),
            "commence_time": local_event["event_date_utc"],
            "match_method": match_method,
        },
        "market_type": market_type,
        "line_type_filter": line_type,
        "markets_requested": list(requested_markets),
        "bookmakers_requested": list(requested_books),
        "quotes": quotes,
        "count": len(quotes),
        "stale_quote_count": sum(quote["stale"] is True for quote in quotes),
        "suspended_quote_count": sum(quote["suspended"] for quote in quotes),
        "freshness_unknown_count": sum(
            quote["stale"] is None for quote in quotes
        ),
        "warning": None if quotes else "PropLine returned no quotes for these markets.",
    }


@app.get("/api/props")
def player_props(
    league: str | None = None,
    event_ids: str | None = None,
    market: str | None = None,
    min_odds: int | None = None,
    max_odds: int | None = None,
    pick_count: int = Query(default=5, ge=1, le=50),
) -> dict:
    if league is not None:
        validate_league(league)
    if min_odds is not None and max_odds is not None and min_odds > max_odds:
        raise HTTPException(
            status_code=422,
            detail="min_odds must be less than or equal to max_odds",
        )

    selected_event_ids = []
    if event_ids:
        try:
            selected_event_ids = [
                int(value.strip()) for value in event_ids.split(",") if value.strip()
            ]
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail="event_ids must be a comma-separated list of integers",
            ) from exc

    return {
        "available": False,
        "league": league,
        "provider": odds_provider_status(),
        "selected_event_ids": selected_event_ids,
        "market": market,
        "odds_filter": {
            "min_american": min_odds,
            "max_american": max_odds,
            "pick_count": pick_count,
            "boundary_behavior": (
                "American odds are compared numerically; -1600 is lower than -350,"
                " and +100 is higher than -350."
            ),
        },
        "props": [],
        "count": 0,
        "warning": "No live or stored player-prop lines are available.",
        "limitations": [
            "The existing ESPN stored snapshots contain game markets, not player props.",
            "No odds provider is enabled.",
            "No player availability or injury feed is confirmed.",
        ],
    }


@app.post("/api/parlays")
def parlay_status(payload: dict) -> dict:
    legs = payload.get("legs")
    if legs is not None and not isinstance(legs, list):
        raise HTTPException(status_code=422, detail="legs must be a list")
    return {
        "available": False,
        "mode": payload.get("mode", "manual"),
        "candidate_parlays": [],
        "count": 0,
        "warning": "Parlay construction is unavailable until real legs and odds are available.",
        "limitations": [
            "No live or stored player-prop legs are available.",
            "No reliable combined probability is available.",
            "Correlated legs cannot be modeled safely without sufficient joint observations.",
        ],
    }


@app.get("/api/players/search")
def search_players(
    league: str = Query(...),
    q: str = Query(..., min_length=2, max_length=80),
    limit: int = Query(default=30, ge=1, le=100),
) -> dict:
    validate_league(league)
    with database_connection() as connection:
        columns = table_columns(connection, "players") if "players" in existing_tables(connection) else set()
        if not {"player_id", "sport_key", "player_name"}.issubset(columns):
            return {
                "available": False, "items": [], "count": 0,
                "warning": "Player search requires player ID, league, and name columns.",
            }
        rows = connection.execute(
            """SELECT player_id, sport_key, player_name, espn_player_id,
                      primary_position, current_team_id
               FROM players
               WHERE sport_key=? AND player_name LIKE ?
                 AND lower(trim(player_name)) != 'team placeholder'
               ORDER BY player_name LIMIT ?""",
            (league, f"%{q.strip()}%", limit),
        ).fetchall()
    return {
        "available": True,
        "items": [dict(row) for row in rows],
        "count": len(rows),
        "warning": None,
    }


@app.get("/api/projections/player/{player_id}")
def player_projection(
    player_id: int,
    league: str = Query(...),
    metric: str = Query(...),
    opponent_team_id: int | None = None,
    as_of: str | None = None,
) -> dict:
    validate_league(league)
    try:
        return AnalysisEngine(database_path=DB_PATH).project_player(
            player_id, league, metric, as_of, opponent_team_id
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/simulation/game/{event_id}")
def game_simulation(
    event_id: int,
    league: str = Query(...),
    simulations: int = Query(default=10000, ge=1, le=100000),
    seed: int | None = None,
) -> dict:
    validate_league(league)
    try:
        return simulate_game(
            event_id,
            league,
            simulations=simulations,
            seed=seed,
            engine=AnalysisEngine(database_path=DB_PATH),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/predictions/game/{event_id}")
def game_prediction(
    event_id: int,
    league: str = Query(...),
    simulations: int = Query(default=10000, ge=1, le=100000),
    seed: int | None = None,
) -> dict:
    result = game_simulation(event_id, league, simulations, seed)
    if result.get("available"):
        result["market_projections"] = {
            "moneyline": {
                "home_win_probability": result["probabilities"]["home_win"],
                "away_win_probability": result["probabilities"]["away_win"],
                "calibrated": False,
            },
            "spread": {
                "projected_home_margin": result["game_projection"]["home_margin"]["mean"],
                "market_line": None,
            },
            "total": {
                "projected_points": result["game_projection"]["total_points"]["mean"],
                "market_line": None,
            },
        }
    return {
        **result,
        "prediction_type": "uncalibrated historical score baseline",
        "market_odds_required_for_expected_value": True,
        "expected_value": None,
        "warning": (
            "Probabilities are an experimental model output, not a validated betting recommendation."
            if result.get("available")
            else result.get("warning")
        ),
    }


@app.get("/api/market-analysis")
def market_analysis(
    league: str | None = None,
    limit: int = Query(default=8, ge=1, le=25),
    simulations: int = Query(default=1000, ge=1, le=20000),
    seed: int | None = 42,
) -> dict:
    if league is not None:
        validate_league(league)

    provider = StoredESPNMarketDataProvider(DB_PATH)
    external_provider = DisabledMarketDataProvider()
    as_of = datetime.now(timezone.utc)
    now = as_of.isoformat(timespec="seconds").replace("+00:00", "Z")
    with database_connection() as connection:
        available_tables = existing_tables(connection)
        if not {"events", "leagues", "teams"}.issubset(available_tables):
            return {
                "available": False,
                "league": league,
                "upcoming_event_total": 0,
                "provider": {
                    "enabled": provider.enabled,
                    "name": "stored_espn_snapshots",
                    "quotes_returned": 0,
                    "external_provider_enabled": external_provider.enabled,
                },
                "market_data": {
                    "quotes_available": False,
                    "stored_game_line_rows": 0,
                    "fresh_quotes": 0,
                    "stale_quotes": 0,
                    "message": "Required schedule tables are unavailable.",
                },
                "supported_market_categories": [],
                "player_market_status": [],
                "games": [],
                "opportunity_ranking": {
                    "ranked": [],
                    "rejected": [],
                    "ranking_policy": "No ranking without required schedule data.",
                },
                "warnings": ["No market data or schedule projection is available."],
                "warning": "Event, league, or team tables are unavailable.",
            }

        columns = table_columns(connection, "events")
        market_select = ", ".join(
            f'e."{column}"' if column in columns else f"NULL AS {column}"
            for column in (
                "opening_spread",
                "closing_spread",
                "over_under_line",
                "vigorish",
            )
        )
        conditions = [
            "e.event_date_utc >= ?",
            "lower(coalesce(e.status,'')) NOT LIKE '%final%'",
            "lower(coalesce(e.status,'')) NOT LIKE '%cancel%'",
            "lower(coalesce(e.status,'')) NOT LIKE '%postpon%'",
        ]
        parameters: list[object] = [now]
        if league is not None:
            conditions.append("l.league_key = ?")
            parameters.append(league)
        where_clause = " AND ".join(conditions)
        upcoming_total = connection.execute(
            """SELECT COUNT(*) FROM events e
               JOIN leagues l ON l.league_id=e.league_id
               WHERE """ + where_clause,
            parameters,
        ).fetchone()[0]
        rows = connection.execute(
            f"""SELECT e.event_id, e.espn_event_id, l.league_key,
                       e.event_date_utc, e.status,
                       e.home_team_id, h.team_name AS home_team_name,
                       e.away_team_id, a.team_name AS away_team_name,
                       {market_select}
                FROM events e
                JOIN leagues l ON l.league_id=e.league_id
                JOIN teams h ON h.team_id=e.home_team_id
                JOIN teams a ON a.team_id=e.away_team_id
                WHERE {where_clause}
                ORDER BY e.event_date_utc, e.event_id
                LIMIT ?""",
            (*parameters, limit),
        ).fetchall()
        market_line_rows = connection.execute(
            """SELECT COUNT(*) FROM events
               WHERE opening_spread IS NOT NULL
                  OR closing_spread IS NOT NULL
                  OR over_under_line IS NOT NULL"""
        ).fetchone()[0] if {
            "opening_spread", "closing_spread", "over_under_line"
        }.issubset(columns) else 0

    quote_batch = provider.quotes_for_events(
        league,
        [int(row["event_id"]) for row in rows],
    )
    quotes_by_event: dict[int, list[MarketQuote]] = {}
    for quote in quote_batch.quotes:
        quotes_by_event.setdefault(quote.event_id, []).append(quote)
    quote_ages = {
        id(quote): market_quote_age_seconds(quote.retrieved_at, as_of)
        for quote in quote_batch.quotes
    }

    engine = AnalysisEngine(database_path=DB_PATH)
    games: list[dict] = []
    candidate_inputs: list[dict] = []
    for index, row in enumerate(rows):
        event = dict(row)
        event_league = event["league_key"]
        event_quotes = quotes_by_event.get(int(event["event_id"]), [])
        spread_line = (
            event["closing_spread"]
            if event["closing_spread"] is not None
            else event["opening_spread"]
        )
        simulation = None
        projection_warning = None
        try:
            simulation = simulate_game(
                event["event_id"],
                event_league,
                simulations=simulations,
                seed=seed + index if seed is not None else None,
                engine=engine,
            )
        except ValueError as exc:
            projection_warning = str(exc)

        game_candidate_inputs: list[dict] = []
        preferred_quotes: dict[tuple[str, str, str | None], MarketQuote] = {}
        for quote in event_quotes:
            key = (quote.market_type, quote.side, quote.bookmaker)
            current = preferred_quotes.get(key)
            if current is None or (
                quote.market_period == "close"
                and current.market_period != "close"
            ):
                preferred_quotes[key] = quote

        model_probabilities = (
            simulation.get("probabilities", {})
            if simulation and simulation.get("available")
            else {}
        )
        prior_sample_size = (
            min(
                simulation["home_team"]["prior_games"],
                simulation["away_team"]["prior_games"],
            )
            if simulation and simulation.get("available")
            else 0
        )
        covered_market_sides: set[tuple[str, str]] = set()
        for quote in preferred_quotes.values():
            covered_market_sides.add((quote.market_type, quote.side))
            opposing_quote = opposing_market_quote(quote, event_quotes)
            quote_age = quote_ages[id(quote)]
            model_probability = None
            probability_status = "unavailable"
            push_probability = 0.0
            if quote.market_type == "moneyline" and model_probabilities:
                model_probability = model_probabilities[
                    "home_win" if quote.side == "home" else "away_win"
                ]
                probability_status = "experimental"
                push_probability = model_probabilities.get("tie", 0.0)
            game_candidate_inputs.append({
                "market_type": quote.market_type,
                "side": quote.side,
                "market_line": quote.line,
                "requires_line": quote.market_type != "moneyline",
                "offered_odds": quote.american_odds,
                "opposing_odds": (
                    opposing_quote.american_odds if opposing_quote else None
                ),
                "model_probability": model_probability,
                "probability_status": probability_status,
                "push_probability": push_probability,
                "sample_size": prior_sample_size,
                "required_data_complete": bool(model_probabilities),
                "availability_status": "not_applicable",
                "injury_information_required": True,
                "injury_status": "unknown",
                "quote_age_seconds": quote_age,
                "maximum_quote_age_seconds": MARKET_QUOTE_MAX_AGE_SECONDS,
                "quote_source": quote.source,
                "bookmaker": quote.bookmaker,
                "market_period": quote.market_period,
                "quote_timestamp": quote.retrieved_at,
                "candidate_id": (
                    f'{event["event_id"]}:{quote.market_type}:{quote.side}:'
                    f'{quote.bookmaker or "unknown"}:{quote.market_period}'
                ),
            })

        fallback_markets = (
            ("moneyline", "home", None),
            ("moneyline", "away", None),
            ("spread", "home", spread_line),
            ("spread", "away", -spread_line if spread_line is not None else None),
            ("game_total", "over", event["over_under_line"]),
            ("game_total", "under", event["over_under_line"]),
        )
        for market_type, side, line in fallback_markets:
            if (market_type, side) in covered_market_sides:
                continue
            model_probability = None
            probability_status = "unavailable"
            if market_type == "moneyline" and model_probabilities:
                model_probability = model_probabilities[
                    "home_win" if side == "home" else "away_win"
                ]
                probability_status = "experimental"
            game_candidate_inputs.append({
                "market_type": market_type,
                "side": side,
                "market_line": line,
                "requires_line": market_type != "moneyline",
                "model_probability": model_probability,
                "probability_status": probability_status,
                "push_probability": (
                    model_probabilities.get("tie", 0.0)
                    if market_type == "moneyline"
                    else 0.0
                ),
                "sample_size": prior_sample_size,
                "required_data_complete": bool(model_probabilities),
                "availability_status": "not_applicable",
                "injury_information_required": True,
                "injury_status": "unknown",
                "candidate_id": (
                    f'{event["event_id"]}:{market_type}:{side}:no_quote'
                ),
            })
        candidate_inputs.extend(game_candidate_inputs)
        market_assessments = [
            assess_candidate(**candidate) for candidate in game_candidate_inputs
        ]

        game_projection = None
        probabilities = None
        if simulation and simulation.get("available"):
            projection = simulation["game_projection"]
            game_projection = {
                "home_score": projection["home_score"],
                "away_score": projection["away_score"],
                "home_margin": projection["home_margin"],
                "total_points": projection["total_points"],
                "label": "Statistical projection",
            }
            probabilities = {
                **simulation["probabilities"],
                "status": "experimental",
                "label": "Experimental probability",
            }
        games.append({
            "event_id": event["event_id"],
            "league": event_league,
            "event_date_utc": event["event_date_utc"],
            "status": event["status"],
            "home_team": event["home_team_name"],
            "away_team": event["away_team_name"],
            "market_lines": {
                "opening_spread": event["opening_spread"],
                "closing_spread": event["closing_spread"],
                "game_total": event["over_under_line"],
                "vigorish": event["vigorish"],
            },
            "market_quotes": [
                {
                    "market_type": quote.market_type,
                    "side": quote.side,
                    "line": quote.line,
                    "american_odds": quote.american_odds,
                    "source": quote.source,
                    "bookmaker": quote.bookmaker,
                    "market_period": quote.market_period,
                    "retrieved_at": quote.retrieved_at,
                    "age_seconds": quote_ages[id(quote)],
                    "fresh": (
                        quote_ages[id(quote)] is not None
                        and quote_ages[id(quote)] <= MARKET_QUOTE_MAX_AGE_SECONDS
                    ),
                }
                for quote in event_quotes
            ],
            "statistical_projection": game_projection,
            "probabilities": probabilities,
            "markets": market_assessments,
            "warning": projection_warning,
            "limitations": (
                simulation.get("limitations", [])
                if simulation and simulation.get("available")
                else ["Insufficient pre-game team history for a game projection."]
            ),
        })

    ranking = rank_opportunities(candidate_inputs)
    fresh_quote_count = sum(
        age is not None and age <= MARKET_QUOTE_MAX_AGE_SECONDS
        for age in quote_ages.values()
    )
    stale_quote_count = len(quote_batch.quotes) - fresh_quote_count
    player_market_categories = (
        [
            "player_points",
            "player_rebounds",
            "player_assists",
            "player_three_pointers",
        ]
        if league in (None, "nba")
        else []
    ) + (
        [
            "player_passing_yards",
            "player_passing_touchdowns",
            "player_rushing_yards",
            "player_receiving_yards",
            "player_receptions",
            "player_touchdowns",
        ]
        if league in (None, "nfl")
        else []
    )
    return {
        "available": True,
        "league": league,
        "as_of_utc": now,
        "upcoming_event_total": upcoming_total,
        "provider": {
            "enabled": provider.enabled,
            "name": "stored_espn_snapshots",
            "quotes_returned": len(quote_batch.quotes),
            "external_provider_enabled": external_provider.enabled,
            "freshness_limit_seconds": MARKET_QUOTE_MAX_AGE_SECONDS,
        },
        "market_data": {
            "quotes_available": bool(quote_batch.quotes),
            "stored_game_line_rows": market_line_rows,
            "stored_snapshot_events": len(quotes_by_event),
            "fresh_quotes": fresh_quote_count,
            "stale_quotes": stale_quote_count,
            "message": (
                f"{len(quote_batch.quotes)} stored quote entries across "
                f"{len(quotes_by_event)} upcoming events; "
                f"{fresh_quote_count} are within the "
                f"{MARKET_QUOTE_MAX_AGE_SECONDS // 60}-minute freshness limit."
                if quote_batch.quotes
                else (
                    "No stored bookmaker quotes were found for the displayed "
                    "upcoming events. External market acquisition is disabled."
                )
            ),
        },
        "supported_market_categories": [
            "moneyline",
            "spread",
            "game_total",
            *player_market_categories,
        ],
        "player_market_status": [
            {
                "market_type": category,
                "status": "Market edge unavailable",
                "line_available": False,
                "probability_status": "unavailable",
                "reason": (
                    "No player prop quote, market-specific validated probability, "
                    "or confirmed player availability is connected."
                ),
            }
            for category in player_market_categories
        ],
        "games": games,
        "opportunity_ranking": ranking,
        "warnings": [
            *quote_batch.warnings,
            *(
                ["Stored odds outside the freshness limit are displayed only and cannot produce EV."]
                if stale_quote_count
                else []
            ),
            "Game win probabilities are experimental, uncalibrated historical baselines.",
            "No market-specific backtest, confirmed lineup, or injury availability is available.",
            "A projection-to-line difference is not evidence of profitability.",
        ],
    }


@app.get("/api/backtesting/rolling")
def rolling_backtest(
    league: str = Query(...),
    test_games: int = Query(default=300, ge=1, le=10000),
    simulations: int = Query(default=1000, ge=1, le=10000),
    seed: int | None = 42,
) -> dict:
    validate_league(league)
    try:
        return evaluate_recent_games(
            league,
            test_games=test_games,
            simulations=simulations,
            seed=seed,
            engine=AnalysisEngine(database_path=DB_PATH),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/backtesting/player-projections")
def player_projection_backtest(
    league: str = Query(...),
    test_games: int = Query(default=500, ge=1, le=1000),
    min_history: int = Query(default=5, ge=1, le=100),
) -> dict:
    validate_league(league)
    try:
        return evaluate_player_projections(
            league,
            test_games=test_games,
            min_history=min_history,
            engine=AnalysisEngine(database_path=DB_PATH),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/collection/status")
def collection_status() -> dict:
    with database_connection() as connection:
        stats = {}
        for table in ("game_team_stats", "game_player_stats", "player_team_history"):
            stats[table] = connection.execute(
                f'SELECT COUNT(*) FROM "{table}"'
            ).fetchone()[0]
        runs = [
            dict(row)
            for row in connection.execute(
                """SELECT run_id, sport_key, run_type, status,
                          records_processed, records_inserted,
                          records_updated, records_failed, start_utc,
                          end_utc, source_list, notes
                   FROM collection_runs
                   ORDER BY run_id DESC
                   LIMIT 20"""
            ).fetchall()
        ]
    return {
        "stats": stats,
        "runs": runs,
        "real_player_stats_available": (
            stats["game_team_stats"] > 0
            or stats["game_player_stats"] > 0
        ),
        "warning": (
            None
            if stats["game_team_stats"] > 0 or stats["game_player_stats"] > 0
            else "No normalized statistics have been collected."
        ),
    }


@app.get("/api/simulation/normal")
def normal_simulation(
    baseline: float = Query(default=0),
    uncertainty: float = Query(default=0, ge=0),
    simulations: int = Query(default=10000, ge=1, le=1000000),
    seed: int | None = None,
) -> dict:
    summary = monte_carlo_normal(
        baseline=baseline,
        uncertainty=uncertainty,
        simulations=simulations,
        seed=seed,
    )
    return {
        "synthetic_test_only": True,
        "method": "normal_monte_carlo",
        "baseline": baseline,
        "uncertainty": uncertainty,
        "summary": {
            "count": summary.count,
            "mean": summary.mean,
            "median": summary.median,
            "p10": summary.p10,
            "p25": summary.p25,
            "p75": summary.p75,
            "p90": summary.p90,
        },
        "warning": "Synthetic framework output only. No real sports data or betting edge is claimed.",
    }


@app.get("/api/predictions/status")
def predictions_status() -> dict:
    with database_connection() as connection:
        team_count = connection.execute(
            "SELECT COUNT(*) FROM game_team_stats"
        ).fetchone()[0]
        player_count = connection.execute(
            "SELECT COUNT(*) FROM game_player_stats"
        ).fetchone()[0]
    guarded = guarded_probability(
        None,
        team_count + player_count,
    )
    return {
        "available": False,
        "experimental_baseline_available": team_count > 0,
        "calibrated": False,
        "probability": guarded.value,
        "confidence": guarded.confidence,
        "uncertainty": guarded.uncertainty,
        "limitations": guarded.limitations,
        "market_odds_required": True,
        "warning": (
            "Experimental uncalibrated game baselines are available at "
            "/api/predictions/game/{event_id}; no validated prediction model or "
            "market odds are available."
            if team_count > 0
            else "No normalized team statistics are available for game baselines."
        ),
    }


@app.get("/api/live_opportunities")
async def live_opportunities(
    sport: str | None = Query(None, description="Sport filter: NBA, NFL, NHL, CBB, CFB"),
    min_ev: float = Query(2.0, ge=0.0, le=50.0, description="Minimum EV percentage threshold"),
    sims: int = Query(5000, ge=1000, le=50000, description="Monte Carlo simulations count"),
) -> dict:
    """Live +EV betting opportunities powered by PropLine MCP, Groq AI, and Vectorized Monte Carlo."""
    from orchestrator import EngineOrchestrator

    orchestrator = EngineOrchestrator(min_ev=min_ev, simulations=sims)
    target_sports = [sport.upper()] if sport else ["NBA", "NFL", "NHL", "CBB", "CFB"]
    opps = await orchestrator.scan_all_sports(target_sports)

    return {
        "success": True,
        "as_of_utc": datetime.now(timezone.utc).isoformat(),
        "total_opportunities": len(opps),
        "min_ev_threshold": min_ev,
        "sports_scanned": target_sports,
        "opportunities": [
            {
                "sport": o.sport,
                "matchup": o.matchup,
                "commence_time": o.commence_time,
                "market_type": o.market_type,
                "target": o.bet_target,
                "side": o.side,
                "line": o.line,
                "american_odds": o.american_odds,
                "decimal_odds": o.decimal_odds,
                "bookmaker": o.bookmaker,
                "source": o.source,
                "model_prob": o.model_prob,
                "market_prob": o.market_prob,
                "blended_prob": o.blended_prob,
                "edge_pct": o.edge_pct,
                "ev_pct": o.ev_pct,
                "kelly_stake_pct": o.kelly_stake_pct,
                "rating": o.rating,
                "ai_intel": o.notes,
            }
            for o in opps
        ],
    }


@app.get("/api/props/live")
async def live_props(
    sport: str = Query("NBA", description="Sport: NBA, NFL, NHL"),
    min_ev: float = Query(0.5, ge=-10.0, le=50.0, description="Minimum EV%"),
) -> dict:
    """Live projected & simulated player props from PropLine MCP with hit rates and EV%."""
    from dataclasses import asdict
    from prediction.live_props_engine import LivePropsAndParlayEngine

    engine = LivePropsAndParlayEngine(simulations=5000)
    props = await engine.get_analyzed_props(sport=sport, min_ev=min_ev)
    return {
        "success": True,
        "sport": sport.upper(),
        "total_props": len(props),
        "props": [asdict(p) for p in props],
    }


@app.get("/api/parlays/generate")
async def generate_parlays(
    sport: str = Query("NBA", description="Sport"),
    legs: int = Query(3, ge=2, le=8, description="Target number of legs"),
) -> dict:
    """Generate high-probability +EV multi-leg parlay tickets."""
    from dataclasses import asdict
    from prediction.live_props_engine import LivePropsAndParlayEngine

    engine = LivePropsAndParlayEngine(simulations=5000)
    tickets = await engine.generate_top_parlays(sport=sport, target_legs=legs)
    return {
        "success": True,
        "sport": sport.upper(),
        "ticket_count": len(tickets),
        "tickets": [asdict(t) for t in tickets],
    }


@app.post("/api/parlays/calculate")
async def calculate_parlay(payload: dict) -> dict:
    """Calculate joint probability, combined odds, and EV for custom parlay legs."""
    from dataclasses import asdict
    from prediction.live_props_engine import LivePropsAndParlayEngine

    legs = payload.get("legs", [])
    if not legs or len(legs) < 1:
        raise HTTPException(status_code=400, detail="Parlay requires at least 1 leg.")

    engine = LivePropsAndParlayEngine()
    try:
        ticket = engine.calculate_custom_parlay(legs)
        return {
            "success": True,
            "parlay": asdict(ticket),
        }
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


if __name__ == "__main__":
    import uvicorn

    # Run as a script so the project's existing `http` package cannot shadow Python's standard-library package.
    uvicorn.run(app, host="127.0.0.1", port=8000)
