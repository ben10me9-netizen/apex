from __future__ import annotations

from datetime import datetime
from math import erf, sqrt
import random
import sqlite3
from statistics import mean, pstdev
from typing import Any

from analysis.engine import AnalysisEngine
from analysis.recency import recency_weighted_mean
from simulation.monte_carlo import summarize


MIN_TEAM_GAMES = 3


def _weighted_average(
    engine: AnalysisEngine,
    league: str,
    games: list[dict[str, Any]],
    metric: str,
    as_of: datetime,
    home_only: bool | None = None,
) -> float | None:
    selected = [
        game for game in games
        if home_only is None or bool(game["is_home"]) == home_only
    ]
    if not selected:
        selected = games
    buckets: dict[str, list[float]] = {}
    for game in selected:
        buckets.setdefault(
            engine._bucket(league, game["event_date_utc"], as_of), []
        ).append(float(game[metric]))
    bucket_means = {
        bucket: mean(values) for bucket, values in buckets.items()
    }
    return recency_weighted_mean(bucket_means, engine.weights_for(league))


def _simple_average(
    games: list[dict[str, Any]],
    metric: str,
    home_only: bool | None,
) -> float:
    selected = [
        game for game in games
        if home_only is None or bool(game["is_home"]) == home_only
    ]
    if not selected:
        selected = games
    return mean(float(game[metric]) for game in selected)


def simulate_game(
    event_id: int,
    league: str,
    simulations: int = 10000,
    seed: int | None = None,
    engine: AnalysisEngine | None = None,
) -> dict[str, Any]:
    league = league.lower()
    if league not in ("nba", "nfl"):
        raise ValueError("league must be nba or nfl")
    if simulations < 1 or simulations > 100000:
        raise ValueError("simulations must be between 1 and 100000")

    analysis_engine = engine or AnalysisEngine()
    database_path = analysis_engine.database_path
    connection = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA query_only = ON")
        event = connection.execute(
            """SELECT e.event_id, e.event_date_utc, e.status, e.home_team_id,
                      e.away_team_id, l.league_key,
                      home.team_name AS home_team_name,
                      away.team_name AS away_team_name
               FROM events e
               JOIN leagues l ON l.league_id=e.league_id
               JOIN teams home ON home.team_id=e.home_team_id
               JOIN teams away ON away.team_id=e.away_team_id
               WHERE e.event_id=? AND l.league_key=?""",
            (event_id, league),
        ).fetchone()
    finally:
        connection.close()

    if event is None:
        return {
            "available": False,
            "event_id": event_id,
            "league": league,
            "warning": "The selected game was not found for this league.",
            "limitations": [],
        }
    if not event["event_date_utc"]:
        return {
            "available": False,
            "event_id": event_id,
            "league": league,
            "warning": "The selected game has no date; a historical cutoff cannot be enforced.",
            "limitations": [],
        }

    as_of_value, as_of = analysis_engine.normalize_as_of(event["event_date_utc"])
    home_games = analysis_engine.team_game_history(
        event["home_team_id"], league, as_of_value
    )
    away_games = analysis_engine.team_game_history(
        event["away_team_id"], league, as_of_value
    )
    if len(home_games) < MIN_TEAM_GAMES or len(away_games) < MIN_TEAM_GAMES:
        return {
            "available": False,
            "event_id": event_id,
            "league": league,
            "as_of": as_of_value,
            "home_team": {
                "team_id": event["home_team_id"],
                "team_name": event["home_team_name"],
                "prior_games": len(home_games),
            },
            "away_team": {
                "team_id": event["away_team_id"],
                "team_name": event["away_team_name"],
                "prior_games": len(away_games),
            },
            "warning": "At least three completed pre-game results for each team are required.",
            "limitations": ["No future or same-game scores were used."],
        }

    home_offense = _weighted_average(
        analysis_engine, league, home_games, "points_for", as_of, home_only=True
    )
    away_defense = _weighted_average(
        analysis_engine, league, away_games, "points_against", as_of, home_only=False
    )
    away_offense = _weighted_average(
        analysis_engine, league, away_games, "points_for", as_of, home_only=False
    )
    home_defense = _weighted_average(
        analysis_engine, league, home_games, "points_against", as_of, home_only=True
    )
    if None in (home_offense, away_defense, away_offense, home_defense):
        return {
            "available": False,
            "event_id": event_id,
            "league": league,
            "as_of": as_of_value,
            "warning": "Insufficient historical scoring data for this matchup.",
            "limitations": ["No future or same-game scores were used."],
        }

    home_mean = (home_offense + away_defense) / 2
    away_mean = (away_offense + home_defense) / 2
    baseline_home_mean = (
        _simple_average(home_games, "points_for", True)
        + _simple_average(away_games, "points_against", False)
    ) / 2
    baseline_away_mean = (
        _simple_average(away_games, "points_for", False)
        + _simple_average(home_games, "points_against", True)
    ) / 2
    home_recent_scores = [game["points_for"] for game in home_games[:20]]
    away_recent_scores = [game["points_for"] for game in away_games[:20]]
    home_recent_allowed = [game["points_against"] for game in home_games[:20]]
    away_recent_allowed = [game["points_against"] for game in away_games[:20]]
    volatility_samples = (
        home_recent_scores + home_recent_allowed
        + away_recent_scores + away_recent_allowed
    )
    volatility = pstdev(volatility_samples) if len(volatility_samples) > 1 else 0.0
    if volatility == 0:
        volatility = 1.0
    baseline_z = (
        (baseline_home_mean - baseline_away_mean) / (volatility * sqrt(2))
    )
    baseline_home_probability = 0.5 * (1 + erf(baseline_z / sqrt(2)))

    rng = random.Random(seed)
    home_scores = [
        max(0.0, round(rng.gauss(home_mean, volatility)))
        for _ in range(simulations)
    ]
    away_scores = [
        max(0.0, round(rng.gauss(away_mean, volatility)))
        for _ in range(simulations)
    ]
    margins = [home - away for home, away in zip(home_scores, away_scores)]
    totals = [home + away for home, away in zip(home_scores, away_scores)]
    home_wins = sum(home > away for home, away in zip(home_scores, away_scores))
    away_wins = sum(away > home for home, away in zip(home_scores, away_scores))
    ties = simulations - home_wins - away_wins
    return {
        "available": True,
        "event_id": event_id,
        "league": league,
        "as_of": as_of_value,
        "method": "recency-weighted offense/defense means with empirical historical score volatility",
        "synthetic_test_only": False,
        "uncalibrated": True,
        "seed": seed,
        "simulations": simulations,
        "home_team": {
            "team_id": event["home_team_id"],
            "team_name": event["home_team_name"],
            "prior_games": len(home_games),
            "projected_score": summarize(home_scores).__dict__,
        },
        "away_team": {
            "team_id": event["away_team_id"],
            "team_name": event["away_team_name"],
            "prior_games": len(away_games),
            "projected_score": summarize(away_scores).__dict__,
        },
        "probabilities": {
            "home_win": home_wins / simulations,
            "away_win": away_wins / simulations,
            "tie": ties / simulations,
        },
        "game_projection": {
            "home_score": summarize(home_scores).__dict__,
            "away_score": summarize(away_scores).__dict__,
            "home_margin": summarize(margins).__dict__,
            "total_points": summarize(totals).__dict__,
        },
        "simple_baseline": {
            "method": "unweighted pre-game home/away scoring averages",
            "home_score": baseline_home_mean,
            "away_score": baseline_away_mean,
            "home_win_probability": baseline_home_probability,
            "away_win_probability": 1 - baseline_home_probability,
        },
        "confidence": analysis_engine._confidence(
            min(len(home_games), len(away_games))
        ),
        "recency_weights": analysis_engine.weights_for(league),
        "limitations": [
            "Uncalibrated baseline; probabilities are not validated betting probabilities.",
            "Score distributions use a normal approximation to historical score volatility.",
            "Only completed games strictly before the selected game's timestamp are used.",
            "No injuries, confirmed lineups, market odds, or betting edge are modeled.",
        ],
    }
