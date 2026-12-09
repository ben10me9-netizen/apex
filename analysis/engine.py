from dataclasses import dataclass
from contextlib import closing
from datetime import datetime, timezone
import math
from pathlib import Path
import sqlite3
from statistics import mean, stdev
from typing import Any

from analysis.recency import RECENCY_BUCKETS, recency_weighted_mean
from database.path import get_database_path

DEFAULT_WEIGHTS = {
    "nba": {"current": 0.50, "previous": 0.30, "two_seasons": 0.15, "older": 0.05},
    "nfl": {"current": 0.50, "previous": 0.30, "two_seasons": 0.15, "older": 0.05},
}

PLAYER_METRICS = {
    "nba": {
        "points": "PTS",
        "rebounds": "REB",
        "assists": "AST",
        "steals": "STL",
        "blocks": "BLK",
        "three_pointers": "3PT",
    },
    "nfl": {
        "passing_yards": "passing:YDS",
        "passing_touchdowns": "passing:TD",
        "rushing_yards": "rushing:YDS",
        "receiving_yards": "receiving:YDS",
        "receptions": "receiving:REC",
        "touchdowns": "total:TD",
    },
}

METRIC_ALIASES = {
    "nba": {"pts": "points", "reb": "rebounds", "ast": "assists",
            "stl": "steals", "blk": "blocks", "3pt": "three_pointers"},
    "nfl": {"pass_yards": "passing_yards", "pass_td": "passing_touchdowns",
            "rush_yards": "rushing_yards", "rec_yards": "receiving_yards",
            "rec": "receptions", "td": "touchdowns"},
}


@dataclass(frozen=True)
class AnalysisRequest:
    league: str
    entity_type: str
    entity_id: int
    stat_key: str | None = None
    limit: int = 20
    as_of: str | None = None
    opponent_team_id: int | None = None


class AnalysisEngine:
    def __init__(
        self,
        database_path: str | Path | None = None,
        recency_weights: dict[str, dict[str, float]] | None = None,
    ):
        self.database_path = (
            Path(database_path).resolve()
            if database_path
            else get_database_path()
        )
        self.recency_weights = {
            league: dict(weights)
            for league, weights in (recency_weights or DEFAULT_WEIGHTS).items()
        }

    def _connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self.database_path.as_uri() + "?mode=ro",
            uri=True,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        return connection

    def weights_for(self, league: str) -> dict[str, float]:
        weights = dict(
            self.recency_weights.get(
                league.lower(),
                DEFAULT_WEIGHTS.get(league.lower(), DEFAULT_WEIGHTS["nba"]),
            )
        )
        if any(not math.isfinite(value) or value < 0 for value in weights.values()):
            raise ValueError("Recency weights must be finite and non-negative")
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("Recency weights must sum to a positive value")
        return {key: value / total for key, value in weights.items()}

    def availability(self) -> dict[str, Any]:
        with closing(self._connection()) as connection:
            tables = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            counts = {}
            for table in (
                "events", "players", "teams", "roster_members",
                "game_team_stats", "game_player_stats", "player_team_history",
            ):
                counts[table] = (
                    connection.execute(
                        f'SELECT COUNT(*) FROM "{table}"'
                    ).fetchone()[0]
                    if table in tables
                    else None
                )
            return {
                "tables": sorted(tables),
                "counts": counts,
                "usable": bool(counts["game_player_stats"] or counts["game_team_stats"]),
                "warnings": (
                    ["No normalized team or player statistics are available."]
                    if not counts["game_player_stats"] and not counts["game_team_stats"]
                    else []
                ),
            }

    @staticmethod
    def normalize_as_of(as_of: str | None) -> tuple[str, datetime]:
        value = as_of or datetime.now(timezone.utc).isoformat()
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("as_of must be an ISO-8601 date or timestamp") from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        parsed = parsed.astimezone(timezone.utc)
        return parsed.isoformat(), parsed

    @staticmethod
    def _season_start_year(league: str, date_value: str | datetime) -> int:
        if isinstance(date_value, str):
            date_value = datetime.fromisoformat(date_value.replace("Z", "+00:00"))
        if league == "nba":
            return date_value.year if date_value.month >= 7 else date_value.year - 1
        return date_value.year - 1 if date_value.month <= 2 else date_value.year

    @classmethod
    def _season_label(cls, league: str, year: int) -> str:
        return f"{year}-{(year + 1) % 100:02d}" if league == "nba" else str(year)

    def _bucket(self, league: str, event_date: str, as_of: datetime) -> str:
        season_age = self._season_start_year(league, as_of) - self._season_start_year(
            league, event_date
        )
        return RECENCY_BUCKETS[min(max(season_age, 0), len(RECENCY_BUCKETS) - 1)]

    @staticmethod
    def _as_number(value: str | None) -> float | None:
        if value is None:
            return None
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        return number if math.isfinite(number) else None

    @classmethod
    def _metric_values(
        cls,
        league: str,
        categories: dict[str, dict[str, str]],
    ) -> dict[str, float]:
        values: dict[str, float] = {}
        if league == "nba":
            general = categories.get("general", {})
            for metric, stat_key in PLAYER_METRICS["nba"].items():
                raw = general.get(stat_key)
                if metric == "three_pointers" and raw is not None:
                    raw = raw.split("-", 1)[0].strip()
                number = cls._as_number(raw)
                if number is not None:
                    values[metric] = number
            return values

        for metric, key in PLAYER_METRICS["nfl"].items():
            if metric == "touchdowns":
                total = 0.0
                found = False
                for category in ("passing", "rushing", "receiving"):
                    number = cls._as_number(categories.get(category, {}).get("TD"))
                    if number is not None:
                        total += number
                        found = True
                if found:
                    values[metric] = total
                continue
            category, stat_key = key.split(":", 1)
            number = cls._as_number(categories.get(category, {}).get(stat_key))
            if number is not None:
                values[metric] = number
        return values

    @staticmethod
    def _confidence(sample_size: int) -> str:
        if sample_size < 5:
            return "low" if sample_size else "none"
        if sample_size < 20:
            return "moderate"
        return "higher"

    def _player_rows(
        self,
        connection: sqlite3.Connection,
        player_id: int,
        league: str,
        as_of: str,
    ) -> dict[str, Any] | None:
        player = connection.execute(
            """SELECT p.player_id, p.espn_player_id, p.player_name,
                      p.primary_position, p.status, p.current_team_id,
                      t.team_name AS current_team_name
               FROM players p
               LEFT JOIN teams t ON t.team_id=p.current_team_id
               WHERE p.player_id=? AND p.sport_key=?
                 AND lower(trim(p.player_name)) != 'team placeholder'""",
            (player_id, league),
        ).fetchone()
        if player is None:
            return None

        rows = connection.execute(
            """SELECT s.event_id, s.team_id, s.category, s.stat_key, s.stat_value,
                      e.event_date_utc, e.home_team_id, e.away_team_id,
                      CASE WHEN s.team_id=e.home_team_id THEN 1 ELSE 0 END AS is_home,
                      CASE WHEN s.team_id=e.home_team_id THEN e.away_team_id
                           ELSE e.home_team_id END AS opponent_team_id,
                      opponent.team_name AS opponent_name
               FROM game_player_stats s
               JOIN events e ON e.event_id=s.event_id
               JOIN leagues l ON l.league_id=e.league_id
               LEFT JOIN teams opponent
                 ON opponent.team_id=CASE WHEN s.team_id=e.home_team_id
                                          THEN e.away_team_id ELSE e.home_team_id END
               WHERE s.player_id=? AND l.league_key=?
                 AND lower(coalesce(e.status, '')) LIKE '%final%'
                 AND e.event_date_utc < ?
               ORDER BY e.event_date_utc DESC, s.event_id DESC,
                        CASE WHEN s.category='general' THEN 0 ELSE 1 END""",
            (player_id, league, as_of),
        ).fetchall()
        games: dict[int, dict[str, Any]] = {}
        for row in rows:
            game = games.setdefault(
                row["event_id"],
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
            category = game["categories"].setdefault(row["category"], {})
            category.setdefault(row["stat_key"], row["stat_value"])
        ordered_games = sorted(
            games.values(),
            key=lambda game: (game["date"], game["event_id"]),
            reverse=True,
        )
        for game in ordered_games:
            game["metrics"] = self._metric_values(league, game["categories"])
            game["season_year"] = self._season_start_year(league, game["date"])
        return {"player": dict(player), "games": ordered_games}

    @staticmethod
    def _stat_summary(values: list[float]) -> dict[str, Any]:
        if not values:
            return {"sample_size": 0, "average": None, "minimum": None, "maximum": None}
        return {
            "sample_size": len(values),
            "average": mean(values),
            "minimum": min(values),
            "maximum": max(values),
        }

    def _metric_analysis(
        self,
        league: str,
        metric: str,
        games: list[dict[str, Any]],
        current_season: int,
        as_of: datetime,
        opponent_team_id: int | None,
    ) -> dict[str, Any]:
        metric_games = [
            game for game in games if metric in game["metrics"]
        ]
        values = [game["metrics"][metric] for game in metric_games]
        season_values: dict[int, list[float]] = {}
        for game in metric_games:
            season_values.setdefault(game["season_year"], []).append(
                game["metrics"][metric]
            )
        bucket_values: dict[str, list[float]] = {}
        for game in metric_games:
            bucket = self._bucket(league, game["date"], as_of)
            bucket_values.setdefault(bucket, []).append(game["metrics"][metric])
        bucket_means = {bucket: mean(items) for bucket, items in bucket_values.items()}
        selected = metric_games[:20]
        recent_values = [game["metrics"][metric] for game in selected]
        previous_five = [
            game["metrics"][metric] for game in metric_games[5:10]
        ]
        last_five = [game["metrics"][metric] for game in metric_games[:5]]
        trend_delta = (
            mean(last_five) - mean(previous_five)
            if last_five and previous_five
            else None
        )
        std_dev = stdev(recent_values) if len(recent_values) > 1 else None
        avg_recent = mean(recent_values) if recent_values else None

        home_values = [
            game["metrics"][metric] for game in metric_games if game["is_home"]
        ]
        away_values = [
            game["metrics"][metric] for game in metric_games if not game["is_home"]
        ]
        opponent_games: dict[int, list[dict[str, Any]]] = {}
        for game in metric_games:
            opponent_games.setdefault(game["opponent_team_id"], []).append(game)
        opponent_splits = []
        for team_id, items in opponent_games.items():
            opponent_splits.append(
                {
                    "team_id": team_id,
                    "team_name": items[0]["opponent_name"],
                    "games": len(items),
                    "average": mean(game["metrics"][metric] for game in items),
                    "most_recent": items[0]["date"],
                }
            )
        opponent_splits.sort(key=lambda item: item["most_recent"], reverse=True)
        selected_opponent = next(
            (item for item in opponent_splits if item["team_id"] == opponent_team_id),
            None,
        )
        seasons = []
        for year, items in sorted(season_values.items(), reverse=True):
            seasons.append(
                {
                    "season": self._season_label(league, year),
                    "games": len(items),
                    "average": mean(items),
                    "is_current": year == current_season,
                }
            )
        current_values = season_values.get(current_season, [])
        weighted_average = recency_weighted_mean(
            {bucket: bucket_means.get(bucket) for bucket in RECENCY_BUCKETS},
            self.weights_for(league),
        )
        return {
            "sample_size": len(metric_games),
            "last_5": self._stat_summary(
                [game["metrics"][metric] for game in metric_games[:5]]
            ),
            "last_10": self._stat_summary(
                [game["metrics"][metric] for game in metric_games[:10]]
            ),
            "last_20": self._stat_summary(recent_values),
            "last_20_values": recent_values,
            "recent_form_values": [
                {
                    "date": game["date"],
                    "value": game["metrics"][metric],
                    "opponent_team_id": game["opponent_team_id"],
                    "opponent_name": game["opponent_name"],
                    "is_home": game["is_home"],
                }
                for game in metric_games[:5]
            ],
            "season_averages": seasons,
            "season_trends": {
                bucket: {
                    **self._stat_summary(items),
                    "mean": mean(items),
                }
                for bucket, items in bucket_values.items()
            },
            "current_season": self._stat_summary(current_values),
            "recency_weighted_average": weighted_average,
            "trend": {
                "last_5_average": mean(last_five) if last_five else None,
                "previous_5_average": mean(previous_five) if previous_five else None,
                "change": trend_delta,
                "direction": (
                    "up" if trend_delta is not None and trend_delta > 0.05
                    else "down" if trend_delta is not None and trend_delta < -0.05
                    else "steady" if trend_delta is not None
                    else "insufficient_sample"
                ),
            },
            "consistency": {
                "standard_deviation_last_20": std_dev,
                "coefficient_of_variation": (
                    std_dev / abs(avg_recent)
                    if std_dev is not None and avg_recent not in (None, 0)
                    else None
                ),
            },
            "home_away": {
                "home": self._stat_summary(home_values),
                "away": self._stat_summary(away_values),
            },
            "opponent_context": {
                "selected_opponent": selected_opponent,
                "recent_opponents": opponent_splits[:5],
            },
            "confidence": self._confidence(len(metric_games)),
        }

    def analyze_player(
        self,
        player_id: int,
        league: str,
        as_of: str | None = None,
        opponent_team_id: int | None = None,
    ) -> dict[str, Any]:
        league = league.lower()
        if league not in PLAYER_METRICS:
            raise ValueError("league must be nba or nfl")
        as_of_value, as_of_datetime = self.normalize_as_of(as_of)
        current_season = self._season_start_year(league, as_of_datetime)
        with closing(self._connection()) as connection:
            player_rows = self._player_rows(
                connection, player_id, league, as_of_value
            )
            if player_rows is None:
                return {
                    "available": False,
                    "league": league,
                    "player_id": player_id,
                    "as_of": as_of_value,
                    "warning": "Player record is missing for this league.",
                    "metrics": {},
                }
            games = player_rows["games"]
            metrics = {
                metric: self._metric_analysis(
                    league,
                    metric,
                    games,
                    current_season,
                    as_of_datetime,
                    opponent_team_id,
                )
                for metric in PLAYER_METRICS[league]
            }
            roster = None
            tables = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            if "roster_members" in tables:
                roster_columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(roster_members)")
                }
                required = {"team_id", "player_id", "sport_key"}
                if required.issubset(roster_columns):
                    optional = [
                        column for column in ("status", "position")
                        if column in roster_columns
                    ]
                    select = ["rm.team_id", "t.team_name"] + [
                        f"rm.{column}" for column in optional
                    ]
                    order = (
                        " ORDER BY rm.date_added DESC"
                        if "date_added" in roster_columns
                        else ""
                    )
                    roster = connection.execute(
                        f"""SELECT {', '.join(select)}
                            FROM roster_members rm
                            LEFT JOIN teams t ON t.team_id=rm.team_id
                            WHERE rm.player_id=? AND rm.sport_key=?{order}
                            LIMIT 1""",
                        (player_id, league),
                    ).fetchone()
            tables = {
                row["name"]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            injury = None
            if "injury_reports" in tables:
                injury_columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(injury_reports)")
                }
                if {
                    "player_id", "league_id", "injury_date", "status",
                    "injury_text", "practice_participation",
                    "validation_status",
                }.issubset(injury_columns):
                    injury = connection.execute(
                        """SELECT ir.injury_date, ir.status, ir.injury_text,
                                  ir.practice_participation
                           FROM injury_reports ir
                           JOIN leagues l ON l.league_id=ir.league_id
                           WHERE ir.player_id=? AND l.league_key=?
                             AND ir.injury_date <= ?
                             AND ir.validation_status='validated'
                           ORDER BY ir.injury_date DESC LIMIT 1""",
                        (player_id, league, as_of_value[:10]),
                    ).fetchone()
            eligible_games = connection.execute(
                """SELECT COUNT(*) FROM events e
                   JOIN leagues l ON l.league_id=e.league_id
                   WHERE l.league_key=?
                     AND lower(coalesce(e.status,'')) LIKE '%final%'
                     AND e.event_date_utc < ?""",
                (league, as_of_value),
            ).fetchone()[0]
        mapped_games = len(games)
        metric_game_counts = [value["sample_size"] for value in metrics.values()]
        warnings = []
        if not mapped_games:
            warnings.append("No mapped player game-stat rows are available before this date.")
        if mapped_games < 20:
            warnings.append("Player history is limited; projections have low confidence.")
        if player_rows["player"].get("espn_player_id") is None:
            warnings.append("This player record has no exact ESPN source identifier.")
        return {
            "available": bool(mapped_games),
            "league": league,
            "as_of": as_of_value,
            "player": player_rows["player"],
            "current_roster": dict(roster) if roster else None,
            "availability": dict(injury) if injury else None,
            "coverage": {
                "mapped_games": mapped_games,
                "eligible_league_games_before_date": eligible_games,
                "metric_game_counts": dict(zip(PLAYER_METRICS[league], metric_game_counts)),
                "earliest_game": games[-1]["date"] if games else None,
                "latest_game": games[0]["date"] if games else None,
                "identity_source": "exact ESPN player ID",
            },
            "recency_weights": self.weights_for(league),
            "metrics": metrics,
            "warnings": warnings,
            "limitations": [
                "Only normalized box-score rows linked by exact local player IDs are analyzed.",
                "Unavailable or unmapped players are not inferred from names.",
                "Weighted averages are descriptive baselines, not calibrated forecasts.",
            ],
        }

    def project_player(
        self,
        player_id: int,
        league: str,
        metric: str,
        as_of: str | None = None,
        opponent_team_id: int | None = None,
    ) -> dict[str, Any]:
        league = league.lower()
        normalized_metric = METRIC_ALIASES.get(league, {}).get(metric.lower(), metric.lower())
        if normalized_metric not in PLAYER_METRICS.get(league, {}):
            raise ValueError(
                f"metric must be one of: {', '.join(PLAYER_METRICS.get(league, {}))}"
            )
        analysis = self.analyze_player(
            player_id, league, as_of, opponent_team_id
        )
        if not analysis["available"]:
            return {
                "available": False,
                "league": league,
                "player_id": player_id,
                "metric": normalized_metric,
                "projection": None,
                "sample_size": 0,
                "confidence": "none",
                "limitations": analysis["limitations"] + analysis["warnings"],
            }
        metric_data = analysis["metrics"][normalized_metric]
        recent = metric_data["last_20"]
        projection = metric_data["recency_weighted_average"]
        values = metric_data["last_20_values"]
        if projection is None:
            return {
                "available": False,
                "league": league,
                "player": analysis["player"],
                "metric": normalized_metric,
                "projection": None,
                "uncertainty_range": {"low": None, "high": None},
                "sample_size": metric_data["sample_size"],
                "recent_sample_size": recent["sample_size"],
                "confidence": "none",
                "as_of": analysis["as_of"],
                "limitations": analysis["limitations"]
                + [f"No historical values are available for {normalized_metric}."],
            }
        lower = self._percentile(values[-20:], 0.10)
        upper = self._percentile(values[-20:], 0.90)
        limitations = list(analysis["limitations"])
        if recent["sample_size"] < 5:
            limitations.append("Fewer than five recent games are available.")
        if opponent_team_id is not None:
            opponent = metric_data["opponent_context"]["selected_opponent"]
            if opponent is None or opponent["games"] < 3:
                limitations.append(
                    "Insufficient historical matchups for opponent adjustment; no adjustment was applied."
                )
        limitations.append(
            "The range is the empirical 10th–90th percentile of the latest 20 observed outcomes, not a calibrated forecast interval."
        )
        return {
            "available": projection is not None,
            "league": league,
            "player": analysis["player"],
            "metric": normalized_metric,
            "projection": projection,
            "uncertainty_range": {"low": lower, "high": upper},
            "sample_size": metric_data["sample_size"],
            "recent_sample_size": recent["sample_size"],
            "season_averages": metric_data["season_averages"],
            "opponent_context": metric_data["opponent_context"]["selected_opponent"],
            "confidence": metric_data["confidence"],
            "recency_weights": analysis["recency_weights"],
            "as_of": analysis["as_of"],
            "limitations": limitations,
        }

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        position = (len(ordered) - 1) * percentile
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return ordered[lower] * (1 - fraction) + ordered[upper] * fraction

    def analyze_team(
        self,
        team_id: int,
        league: str,
        as_of: str | None = None,
    ) -> dict[str, Any]:
        league = league.lower()
        if league not in ("nba", "nfl"):
            raise ValueError("league must be nba or nfl")
        as_of_value, as_of_datetime = self.normalize_as_of(as_of)
        with closing(self._connection()) as connection:
            team = connection.execute(
                """SELECT t.team_id, t.team_name, t.team_abbreviation, l.league_key
                   FROM teams t JOIN leagues l ON l.league_id=t.league_id
                   WHERE t.team_id=? AND l.league_key=?""",
                (team_id, league),
            ).fetchone()
            if team is None:
                return {
                    "available": False, "league": league, "team_id": team_id,
                    "as_of": as_of_value, "warning": "Team was not found for this league.",
                }
            rows = connection.execute(
                """SELECT e.event_id, e.event_date_utc,
                          CASE WHEN e.home_team_id=? THEN e.score_home ELSE e.score_away END AS points_for,
                          CASE WHEN e.home_team_id=? THEN e.score_away ELSE e.score_home END AS points_against,
                          CASE WHEN e.home_team_id=? THEN 1 ELSE 0 END AS is_home,
                          opponent.team_id AS opponent_team_id,
                          opponent.team_name AS opponent_name
                   FROM events e JOIN leagues l ON l.league_id=e.league_id
                   JOIN teams opponent ON opponent.team_id=
                     CASE WHEN e.home_team_id=? THEN e.away_team_id ELSE e.home_team_id END
                   WHERE l.league_key=? AND (e.home_team_id=? OR e.away_team_id=?)
                     AND lower(coalesce(e.status,'')) LIKE '%final%'
                     AND e.score_home IS NOT NULL AND e.score_away IS NOT NULL
                     AND e.event_date_utc < ?
                   ORDER BY e.event_date_utc DESC, e.event_id DESC""",
                (
                    team_id, team_id, team_id, team_id, league, team_id, team_id,
                    as_of_value,
                ),
            ).fetchall()
        games = [dict(row) for row in rows]
        for game in games:
            game["season_year"] = self._season_start_year(league, game["event_date_utc"])
        current_year = self._season_start_year(league, as_of_datetime)
        seasons: dict[int, list[dict[str, Any]]] = {}
        for game in games:
            seasons.setdefault(game["season_year"], []).append(game)
        season_averages = {
            self._bucket(league, items[0]["event_date_utc"], as_of_datetime): {
                "points_for": mean(row["points_for"] for row in items),
                "points_against": mean(row["points_against"] for row in items),
                "games": len(items),
            }
            for items in seasons.values()
        }
        score_average = recency_weighted_mean(
            {key: value["points_for"] for key, value in season_averages.items()},
            self.weights_for(league),
        )
        allowed_average = recency_weighted_mean(
            {key: value["points_against"] for key, value in season_averages.items()},
            self.weights_for(league),
        )
        recent = games[:20]
        home = [game["points_for"] for game in games if game["is_home"]]
        away = [game["points_for"] for game in games if not game["is_home"]]
        return {
            "available": bool(games),
            "league": league,
            "team": dict(team),
            "as_of": as_of_value,
            "sample_size": len(games),
            "points_for": {
                "last_5": self._stat_summary([g["points_for"] for g in games[:5]]),
                "last_10": self._stat_summary([g["points_for"] for g in games[:10]]),
                "last_20": self._stat_summary([g["points_for"] for g in recent]),
                "recency_weighted_average": score_average,
                "home": self._stat_summary(home),
                "away": self._stat_summary(away),
            },
            "points_against": {
                "last_20": self._stat_summary([g["points_against"] for g in recent]),
                "recency_weighted_average": allowed_average,
            },
            "season_averages": [
                {
                    "season": self._season_label(league, year),
                    "games": len(items),
                    "points_for": mean(g["points_for"] for g in items),
                    "points_against": mean(g["points_against"] for g in items),
                    "is_current": year == current_year,
                }
                for year, items in sorted(seasons.items(), reverse=True)
            ],
            "recent_games": games[:5],
            "confidence": self._confidence(len(games)),
            "recency_weights": self.weights_for(league),
            "limitations": [
                "Team score baselines use final event scores before the requested date.",
                "No market odds or calibrated model are used.",
            ],
        }

    def analyze(self, request: AnalysisRequest) -> dict[str, Any]:
        if request.entity_type == "team":
            return self.analyze_team(
                request.entity_id, request.league, request.as_of
            )
        if request.entity_type != "player":
            raise ValueError("entity_type must be player or team")
        result = self.analyze_player(
            request.entity_id,
            request.league,
            request.as_of,
            request.opponent_team_id,
        )
        metric_key = request.stat_key
        if metric_key:
            metric_key = METRIC_ALIASES.get(request.league.lower(), {}).get(
                metric_key.lower(), metric_key.lower()
            )
        metric = result.get("metrics", {}).get(metric_key) if metric_key else None
        return {
            **result,
            "entity_type": "player",
            "entity_id": request.entity_id,
            "stat_key": request.stat_key,
            "data_available": result.get("available", False),
            "sample_size": metric["sample_size"] if metric else result.get("coverage", {}).get("mapped_games", 0),
            "confidence": metric["confidence"] if metric else self._confidence(
                result.get("coverage", {}).get("mapped_games", 0)
            ),
            "recency_weights": result.get("recency_weights", self.weights_for(request.league)),
            "recency_weighted_average": metric["recency_weighted_average"] if metric else None,
            "recent_form": metric["recent_form_values"] if metric else None,
            "season_trends": metric["season_trends"] if metric else None,
            "home_away": metric["home_away"] if metric else None,
            "matchup": metric["opponent_context"] if metric else None,
            "roster_context": result.get("current_roster"),
            "warnings": result.get("warnings", [])
            + ([result["warning"]] if result.get("warning") else []),
            "limitations": result.get("limitations", [])
            + (
                ["No normalized historical performance data is available."]
                if not result.get("available")
                else []
            )
            + ["No calibrated betting probability is available."],
        }

    def team_game_history(
        self,
        team_id: int,
        league: str,
        as_of: str,
    ) -> list[dict[str, Any]]:
        as_of_value, as_of_datetime = self.normalize_as_of(as_of)
        with closing(self._connection()) as connection:
            rows = connection.execute(
                """SELECT e.event_id, e.event_date_utc,
                          CASE WHEN e.home_team_id=? THEN e.score_home ELSE e.score_away END AS points_for,
                          CASE WHEN e.home_team_id=? THEN e.score_away ELSE e.score_home END AS points_against,
                          CASE WHEN e.home_team_id=? THEN 1 ELSE 0 END AS is_home
                   FROM events e JOIN leagues l ON l.league_id=e.league_id
                   WHERE l.league_key=? AND (e.home_team_id=? OR e.away_team_id=?)
                     AND lower(coalesce(e.status,'')) LIKE '%final%'
                     AND e.score_home IS NOT NULL AND e.score_away IS NOT NULL
                     AND e.event_date_utc < ?
                   ORDER BY e.event_date_utc DESC, e.event_id DESC""",
                (
                    team_id, team_id, team_id, league, team_id, team_id,
                    as_of_value,
                ),
            ).fetchall()
        games = [dict(row) for row in rows]
        for game in games:
            game["season_bucket"] = self._bucket(
                league, game["event_date_utc"], as_of_datetime
            )
        return games

    @staticmethod
    def metric_names(league: str) -> list[str]:
        league = league.lower()
        if league not in PLAYER_METRICS:
            raise ValueError("league must be nba or nfl")
        return list(PLAYER_METRICS[league])

