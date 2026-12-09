from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from math import sqrt
import sqlite3
from statistics import mean
from typing import Any

from analysis.engine import AnalysisEngine, PLAYER_METRICS


MIN_PLAYER_HISTORY = 5
MIN_METRIC_EVALUATIONS = 30
PLAYER_TEST_GAME_LIMIT = 1000
SQLITE_ID_CHUNK = 500


def _error_summary(errors: list[float]) -> dict[str, float | int | None]:
    if not errors:
        return {"count": 0, "mae": None, "rmse": None, "bias": None}
    return {
        "count": len(errors),
        "mae": mean(abs(error) for error in errors),
        "rmse": sqrt(mean(error * error for error in errors)),
        "bias": mean(errors),
    }


def _metric_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    weighted = _error_summary([row["weighted_error"] for row in records])
    baseline = _error_summary([row["baseline_error"] for row in records])
    return {
        "evaluated_predictions": len(records),
        "unique_players": len({row["player_id"] for row in records}),
        "recency_weighted": weighted,
        "latest_season_average_baseline": baseline,
        "recency_mae_improvement": (
            baseline["mae"] - weighted["mae"]
            if baseline["mae"] is not None and weighted["mae"] is not None
            else None
        ),
    }


def _chunks(values: list[int], chunk_size: int = SQLITE_ID_CHUNK):
    for start in range(0, len(values), chunk_size):
        yield values[start:start + chunk_size]


def _read_target_games(
    connection: sqlite3.Connection,
    league: str,
    test_games: int,
) -> list[sqlite3.Row]:
    return connection.execute(
        """SELECT DISTINCT e.event_id, e.event_date_utc
           FROM events e
           JOIN leagues l ON l.league_id=e.league_id
           JOIN game_player_stats s ON s.event_id=e.event_id
           WHERE l.league_key=?
             AND lower(coalesce(e.status,'')) LIKE '%final%'
             AND e.score_home IS NOT NULL AND e.score_away IS NOT NULL
           ORDER BY e.event_date_utc DESC, e.event_id DESC
           LIMIT ?""",
        (league, test_games),
    ).fetchall()


def evaluate_player_projections(
    league: str,
    test_games: int = 100,
    min_history: int = MIN_PLAYER_HISTORY,
    engine: AnalysisEngine | None = None,
) -> dict[str, Any]:
    league = league.lower()
    if league not in PLAYER_METRICS:
        raise ValueError("league must be nba or nfl")
    if test_games < 1 or test_games > PLAYER_TEST_GAME_LIMIT:
        raise ValueError(
            f"test_games must be between 1 and {PLAYER_TEST_GAME_LIMIT}"
        )
    if min_history < 1:
        raise ValueError("min_history must be at least one")

    analysis_engine = engine or AnalysisEngine()
    connection = sqlite3.connect(
        analysis_engine.database_path.as_uri() + "?mode=ro", uri=True
    )
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        games = list(reversed(
            _read_target_games(connection, league, test_games)
        ))
        game_ids = [game["event_id"] for game in games]
        target_rows: list[sqlite3.Row] = []
        for game_chunk in _chunks(game_ids):
            placeholders = ",".join("?" for _ in game_chunk)
            target_rows.extend(connection.execute(
                f"""SELECT s.event_id, s.player_id, s.category,
                           s.stat_key, s.stat_value
                    FROM game_player_stats s
                    JOIN players p ON p.player_id=s.player_id
                    WHERE s.event_id IN ({placeholders})
                      AND p.sport_key=?
                      AND lower(trim(p.player_name)) != 'team placeholder'
                    ORDER BY s.event_id, s.player_id, s.category, s.stat_key""",
                (*game_chunk, league),
            ).fetchall())

        target_actuals: dict[
            tuple[int, int], dict[str, dict[str, str]]
        ] = {}
        player_ids: set[int] = set()
        for row in target_rows:
            player_ids.add(row["player_id"])
            categories = target_actuals.setdefault(
                (row["event_id"], row["player_id"]), {}
            )
            categories.setdefault(row["category"], {}).setdefault(
                row["stat_key"], row["stat_value"]
            )

        latest_date = max(
            (game["event_date_utc"] for game in games if game["event_date_utc"]),
            default=None,
        )
        history_rows: list[sqlite3.Row] = []
        ordered_player_ids = sorted(player_ids)
        if latest_date:
            for player_chunk in _chunks(ordered_player_ids):
                placeholders = ",".join("?" for _ in player_chunk)
                history_rows.extend(connection.execute(
                    f"""SELECT s.player_id, s.event_id, s.team_id, s.category,
                               s.stat_key, s.stat_value, e.event_date_utc,
                               e.home_team_id, e.away_team_id,
                               CASE WHEN s.team_id=e.home_team_id THEN 1 ELSE 0 END AS is_home,
                               CASE WHEN s.team_id=e.home_team_id THEN e.away_team_id
                                    ELSE e.home_team_id END AS opponent_team_id,
                               opponent.team_name AS opponent_name
                        FROM game_player_stats s
                        JOIN events e ON e.event_id=s.event_id
                        JOIN leagues l ON l.league_id=e.league_id
                        LEFT JOIN teams opponent ON opponent.team_id=
                          CASE WHEN s.team_id=e.home_team_id THEN e.away_team_id
                               ELSE e.home_team_id END
                        WHERE s.player_id IN ({placeholders})
                          AND l.league_key=?
                          AND lower(coalesce(e.status,'')) LIKE '%final%'
                          AND e.event_date_utc < ?
                        ORDER BY s.player_id, e.event_date_utc DESC, s.event_id DESC""",
                    (*player_chunk, league, latest_date),
                ).fetchall())
    finally:
        connection.close()

    history_categories: dict[
        tuple[int, int], dict[str, Any]
    ] = {}
    for row in history_rows:
        key = (row["player_id"], row["event_id"])
        game = history_categories.setdefault(
            key,
            {
                "event_id": row["event_id"],
                "date": row["event_date_utc"],
                "team_id": row["team_id"],
                "is_home": bool(row["is_home"]),
                "opponent_team_id": row["opponent_team_id"],
                "opponent_name": row["opponent_name"],
                "categories": {},
            },
        )
        game["categories"].setdefault(row["category"], {}).setdefault(
            row["stat_key"], row["stat_value"]
        )
    history_by_player: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for (player_id, _), game in history_categories.items():
        game["metrics"] = AnalysisEngine._metric_values(
            league, game.pop("categories")
        )
        game["season_year"] = AnalysisEngine._season_start_year(
            league, game["date"]
        )
        history_by_player[player_id].append(game)
    for history in history_by_player.values():
        history.sort(key=lambda game: (game["date"], game["event_id"]), reverse=True)

    metric_records: dict[str, list[dict[str, Any]]] = {
        metric: [] for metric in PLAYER_METRICS[league]
    }
    skipped: dict[str, dict[str, int]] = {
        metric: defaultdict(int) for metric in PLAYER_METRICS[league]
    }
    metric_by_season: dict[str, dict[str, list[dict[str, Any]]]] = {
        metric: defaultdict(list) for metric in PLAYER_METRICS[league]
    }
    evaluated_players: set[int] = set()
    analysis_cache: dict[tuple[int, str], dict[str, Any]] = {}

    for game in games:
        if not game["event_date_utc"]:
            for metric in PLAYER_METRICS[league]:
                skipped[metric]["missing_game_date"] += 1
            continue
        as_of_value, as_of_datetime = analysis_engine.normalize_as_of(
            game["event_date_utc"]
        )
        season_year = AnalysisEngine._season_start_year(
            league, game["event_date_utc"]
        )
        season_label = AnalysisEngine._season_label(league, season_year)
        for player_id in player_ids:
            categories = target_actuals.get((game["event_id"], player_id))
            if not categories:
                continue
            actuals = AnalysisEngine._metric_values(league, categories)
            if not actuals:
                continue
            history = [
                prior for prior in history_by_player.get(player_id, [])
                if prior["date"] < game["event_date_utc"]
            ]
            cache_key = (player_id, as_of_value)
            metric_analysis = analysis_cache.get(cache_key)
            if metric_analysis is None:
                current_season = AnalysisEngine._season_start_year(
                    league, as_of_datetime
                )
                metric_analysis = {
                    metric: analysis_engine._metric_analysis(
                        league,
                        metric,
                        history,
                        current_season,
                        as_of_datetime,
                        opponent_team_id=None,
                    )
                    for metric in PLAYER_METRICS[league]
                }
                analysis_cache[cache_key] = metric_analysis

            for metric, actual in actuals.items():
                if metric not in metric_records:
                    continue
                metric_data = metric_analysis[metric]
                sample_size = metric_data["sample_size"]
                if sample_size < min_history:
                    skipped[metric]["insufficient_prior_games"] += 1
                    continue
                weighted_average = metric_data["recency_weighted_average"]
                season_averages = metric_data["season_averages"]
                if weighted_average is None:
                    skipped[metric]["missing_weighted_baseline"] += 1
                    continue
                if not season_averages:
                    skipped[metric]["missing_prior_season_average"] += 1
                    continue
                record = {
                    "player_id": player_id,
                    "event_id": game["event_id"],
                    "event_date_utc": game["event_date_utc"],
                    "season": season_label,
                    "actual": actual,
                    "weighted_prediction": weighted_average,
                    "baseline_prediction": season_averages[0]["average"],
                    "sample_size": sample_size,
                    "recent_form": metric_data["trend"]["direction"],
                    "weighted_error": weighted_average - actual,
                    "baseline_error": season_averages[0]["average"] - actual,
                }
                metric_records[metric].append(record)
                metric_by_season[metric][season_label].append(record)
                evaluated_players.add(player_id)

    metric_results = {}
    for metric in PLAYER_METRICS[league]:
        records = metric_records[metric]
        size_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        form_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            sample_size = record["sample_size"]
            size_bucket = (
                "5-9" if sample_size < 10
                else "10-19" if sample_size < 20
                else "20+"
            )
            size_buckets[size_bucket].append(record)
            form_buckets[record["recent_form"]].append(record)
        per_season = {
            season: _metric_summary(season_records)
            for season, season_records in sorted(metric_by_season[metric].items())
        }
        weighted_errors = [record["weighted_error"] for record in records]
        baseline_errors = [record["baseline_error"] for record in records]
        weighted_summary = _error_summary(weighted_errors)
        baseline_summary = _error_summary(baseline_errors)
        metric_results[metric] = {
            "available": bool(records),
            "status": (
                "measured" if len(records) >= MIN_METRIC_EVALUATIONS
                else "limited_sample" if records
                else "unavailable"
            ),
            "evaluated_predictions": len(records),
            "minimum_prior_games": min_history,
            "recency_weighted": weighted_summary,
            "latest_season_average_baseline": baseline_summary,
            "recency_mae_improvement": (
                baseline_summary["mae"] - weighted_summary["mae"]
                if records else None
            ),
            "by_sample_size": {
                bucket: _metric_summary(bucket_records)
                for bucket, bucket_records in sorted(size_buckets.items())
            },
            "by_recent_form": {
                form: _metric_summary(form_records)
                for form, form_records in sorted(form_buckets.items())
            },
            "per_season": per_season,
            "skipped_by_reason": dict(skipped[metric]),
            "limitations": [
                "Only mapped local player IDs with observed game-stat values are evaluated.",
                "Each prediction excludes the target game and all later games.",
                "The comparison baseline is the most recent prior season average.",
                "A measured status describes sample size only; it does not establish reliability.",
            ],
        }
        if not records:
            metric_results[metric]["reason"] = (
                "No eligible target player-stat rows had sufficient prior history."
            )

    return {
        "available": any(result["available"] for result in metric_results.values()),
        "league": league,
        "method": "rolling-origin player projection evaluation",
        "test_games_requested": test_games,
        "eligible_games_considered": len(games),
        "unique_players_evaluated": len(evaluated_players),
        "minimum_prior_games": min_history,
        "metrics": metric_results,
        "future_data_leakage_prevented": True,
        "limitations": [
            "Only historical player-stat categories available in the database are tested.",
            "No new identities are inferred; placeholders and unmapped player IDs are excluded.",
            "Projection errors are descriptive and are not calibrated betting results.",
        ],
    }
