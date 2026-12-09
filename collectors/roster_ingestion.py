"""NBA/NFL ESPN roster ingestion with a read-only dry-run default."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any

import requests

from database.path import get_database_path
from sports_data.espn_client import ESPNClient

logger = logging.getLogger(__name__)

EXPECTED_TEAM_COUNTS = {"nba": 30, "nfl": 32}
SPORT_PATHS = {"nba": "basketball", "nfl": "football"}
PLACEHOLDER_NAME = "team placeholder"


class RosterIngestionError(ValueError):
    """Raised when a team or roster response cannot be safely ingested."""


@dataclass(frozen=True)
class Team:
    team_id: int
    league_key: str
    espn_team_id: str
    team_name: str

    @property
    def source_team_id(self) -> str:
        prefix = f"{self.league_key}:"
        if not self.espn_team_id.startswith(prefix):
            raise RosterIngestionError(
                f"Team {self.team_id} has unexpected ESPN ID "
                f"{self.espn_team_id!r}; expected prefix {prefix!r}"
            )
        source_id = self.espn_team_id[len(prefix):].strip()
        if not source_id:
            raise RosterIngestionError(
                f"Team {self.team_id} has an empty ESPN source ID"
            )
        return source_id


@dataclass(frozen=True)
class RosterPlayer:
    league_key: str
    source_player_id: str
    espn_player_id: str
    player_name: str
    team_id: int
    position: str | None
    jersey_number: str | None
    status: str | None


@dataclass(frozen=True)
class TeamRoster:
    team: Team
    players: tuple[RosterPlayer, ...]
    raw_response: dict[str, Any]
    retrieved_at: str


@dataclass
class RosterPlan:
    teams: list[Team]
    snapshots: list[TeamRoster]
    fetch_errors: list[str]
    errors: list[str]
    player_actions: list[dict[str, Any]]
    membership_actions: list[dict[str, Any]]
    summary: dict[str, dict[str, int]]
    placeholders_preserved: int

    @property
    def ready(self) -> bool:
        return not self.errors

    def report(self, database_path: Path, dry_run: bool) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "dry_run": dry_run,
            "database_path": str(database_path),
            "leagues": self.summary,
            "placeholders_preserved": self.placeholders_preserved,
            "errors": self.errors,
        }


def load_teams(connection: sqlite3.Connection) -> list[Team]:
    rows = connection.execute(
        """SELECT t.team_id, l.league_key, t.espn_team_id, t.team_name
           FROM teams AS t
           JOIN leagues AS l ON l.league_id = t.league_id
           WHERE l.league_key IN ('nba', 'nfl')
           ORDER BY l.league_key, t.team_id"""
    ).fetchall()
    teams = [
        Team(
            team_id=row["team_id"],
            league_key=row["league_key"],
            espn_team_id=row["espn_team_id"] or "",
            team_name=row["team_name"] or "",
        )
        for row in rows
    ]

    by_league = {league: [] for league in EXPECTED_TEAM_COUNTS}
    for team in teams:
        if not team.team_name.strip():
            raise RosterIngestionError(
                f"Team {team.team_id} has no local team name"
            )
        source_id = team.source_team_id
        if not source_id.isdigit():
            raise RosterIngestionError(
                f"Team {team.team_id} has nonnumeric ESPN team ID {source_id!r}"
            )
        by_league[team.league_key].append(team)

    for league, expected_count in EXPECTED_TEAM_COUNTS.items():
        league_teams = by_league[league]
        if len(league_teams) != expected_count:
            raise RosterIngestionError(
                f"Expected {expected_count} {league.upper()} teams in the database; "
                f"found {len(league_teams)}"
            )
        source_ids = [team.source_team_id for team in league_teams]
        if len(source_ids) != len(set(source_ids)):
            raise RosterIngestionError(
                f"Duplicate ESPN team IDs found for {league.upper()}"
            )

    return teams


def _flatten_athletes(entries: list[Any]) -> list[dict[str, Any]]:
    flattened = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise RosterIngestionError("Roster contains a non-object athlete entry")
        items = entry.get("items")
        if "items" in entry and "id" not in entry:
            if not isinstance(items, list):
                raise RosterIngestionError(
                    "Grouped roster entry has a non-list 'items' value"
                )
            flattened.extend(_flatten_athletes(items))
        else:
            flattened.append(entry)
    return flattened


def _value_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _position_text(value: Any) -> str | None:
    if isinstance(value, dict):
        return (
            _value_text(value.get("abbreviation"))
            or _value_text(value.get("displayName"))
            or _value_text(value.get("name"))
        )
    return _value_text(value)


def _status_text(value: Any) -> str | None:
    if isinstance(value, dict):
        return (
            _value_text(value.get("name"))
            or _value_text(value.get("displayName"))
            or _value_text(value.get("type"))
            or _value_text(value.get("abbreviation"))
        )
    return _value_text(value)


def parse_roster_response(
    payload: dict[str, Any],
    team: Team,
) -> tuple[RosterPlayer, ...]:
    if not isinstance(payload, dict):
        raise RosterIngestionError("Roster response is not a JSON object")

    response_team = payload.get("team")
    if not isinstance(response_team, dict):
        raise RosterIngestionError(
            f"{team.league_key.upper()} roster for {team.team_name} "
            "has no team object"
        )
    response_team_id = _value_text(response_team.get("id"))
    if response_team_id != team.source_team_id:
        raise RosterIngestionError(
            f"Roster team ID mismatch for {team.team_name}: "
            f"requested {team.source_team_id!r}, received {response_team_id!r}"
        )

    entries = payload.get("athletes")
    if not isinstance(entries, list):
        raise RosterIngestionError(
            f"Roster for {team.team_name} has no athlete list"
        )
    athletes = _flatten_athletes(entries)
    if not athletes:
        raise RosterIngestionError(
            f"Roster for {team.team_name} was unexpectedly empty"
        )

    players = []
    seen_ids = set()
    for athlete in athletes:
        source_id = _value_text(athlete.get("id"))
        if source_id is None:
            raise RosterIngestionError(
                f"Roster for {team.team_name} contains an athlete without an ESPN ID"
            )
        if source_id in seen_ids:
            raise RosterIngestionError(
                f"Roster for {team.team_name} contains duplicate ESPN player ID "
                f"{source_id!r}"
            )
        seen_ids.add(source_id)

        name = (
            _value_text(athlete.get("displayName"))
            or _value_text(athlete.get("fullName"))
            or " ".join(
                value
                for value in (
                    _value_text(athlete.get("firstName")),
                    _value_text(athlete.get("lastName")),
                )
                if value
            )
        )
        if not name.strip():
            raise RosterIngestionError(
                f"ESPN player {source_id!r} in {team.team_name} has no name"
            )
        if name.strip().casefold() == PLACEHOLDER_NAME:
            raise RosterIngestionError(
                f"ESPN returned a placeholder-like name for player {source_id!r}"
            )

        players.append(
            RosterPlayer(
                league_key=team.league_key,
                source_player_id=source_id,
                espn_player_id=f"{team.league_key}:{source_id}",
                player_name=name.strip(),
                team_id=team.team_id,
                position=_position_text(athlete.get("position")),
                jersey_number=_value_text(athlete.get("jersey")),
                status=_status_text(athlete.get("status")),
            )
        )

    return tuple(players)


def fetch_team_roster(client: ESPNClient, team: Team) -> TeamRoster:
    sport_path = SPORT_PATHS.get(team.league_key)
    if sport_path is None:
        raise RosterIngestionError(f"Unsupported league {team.league_key!r}")

    url = (
        "https://site.api.espn.com/apis/site/v2/sports/"
        f"{sport_path}/{team.league_key}/teams/{team.source_team_id}/roster"
    )
    payload = client.get(url)
    players = parse_roster_response(payload, team)
    return TeamRoster(
        team=team,
        players=players,
        raw_response=payload,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
    )


def fetch_all_rosters(
    client: ESPNClient,
    teams: list[Team],
) -> tuple[list[TeamRoster], list[str]]:
    snapshots = []
    errors = []
    for team in teams:
        try:
            snapshots.append(fetch_team_roster(client, team))
        except (requests.exceptions.RequestException, RosterIngestionError, ValueError) as exc:
            message = f"{team.league_key.upper()} {team.team_name}: {exc}"
            logger.error("Roster fetch failed: %s", message)
            errors.append(message)
    return snapshots, errors


def build_plan(
    connection: sqlite3.Connection,
    teams: list[Team],
    snapshots: list[TeamRoster],
    fetch_errors: list[str] | None = None,
) -> RosterPlan:
    errors = list(fetch_errors or [])
    team_counts = {
        league: {
            "teams_expected": count,
            "teams_fetched": 0,
            "players_fetched": 0,
            "players_unique": 0,
            "player_inserts": 0,
            "player_updates": 0,
            "player_unchanged": 0,
            "roster_inserts": 0,
            "roster_updates": 0,
            "roster_unchanged": 0,
            "jersey_numbers_available": 0,
        }
        for league, count in EXPECTED_TEAM_COUNTS.items()
    }

    expected_team_ids = {team.team_id: team for team in teams}
    seen_team_ids = set()
    seen_player_ids = set()
    valid_players = []
    for snapshot in snapshots:
        team = snapshot.team
        if team.team_id not in expected_team_ids or expected_team_ids[team.team_id] != team:
            errors.append(f"Roster snapshot has an unknown team mapping: {team}")
            continue
        if team.team_id in seen_team_ids:
            errors.append(f"Duplicate roster response for team {team.team_id}")
            continue
        seen_team_ids.add(team.team_id)
        team_counts[team.league_key]["teams_fetched"] += 1
        team_counts[team.league_key]["players_fetched"] += len(snapshot.players)

        for player in snapshot.players:
            if player.team_id != team.team_id or player.league_key != team.league_key:
                errors.append(
                    f"Player {player.espn_player_id} has a mismatched team association"
                )
                continue
            if player.espn_player_id in seen_player_ids:
                errors.append(
                    f"Duplicate ESPN player ID across roster responses: "
                    f"{player.espn_player_id}"
                )
                continue
            seen_player_ids.add(player.espn_player_id)
            valid_players.append(player)
            team_counts[team.league_key]["players_unique"] += 1
            if player.jersey_number is not None:
                team_counts[team.league_key]["jersey_numbers_available"] += 1

    for league, counts in team_counts.items():
        if counts["teams_fetched"] != counts["teams_expected"]:
            errors.append(
                f"Expected {counts['teams_expected']} {league.upper()} roster "
                f"responses; received {counts['teams_fetched']}"
            )

    existing_players = {
        row["espn_player_id"]: row
        for row in connection.execute(
            """SELECT player_id, espn_player_id, sport_key, player_name,
                      primary_position, status, current_team_id
               FROM players WHERE espn_player_id IS NOT NULL"""
        ).fetchall()
    }
    existing_memberships = {
        (row["team_id"], row["espn_player_id"], row["sport_key"]): row
        for row in connection.execute(
            """SELECT rm.roster_member_id, rm.team_id, rm.sport_key,
                      rm.position, rm.status, p.espn_player_id
               FROM roster_members AS rm
               JOIN players AS p ON p.player_id = rm.player_id"""
        ).fetchall()
    }
    placeholders_preserved = connection.execute(
        "SELECT COUNT(*) FROM players WHERE lower(trim(player_name)) = ?",
        (PLACEHOLDER_NAME,),
    ).fetchone()[0]

    player_actions = []
    membership_actions = []
    for player in valid_players:
        existing = existing_players.get(player.espn_player_id)
        if existing and (existing["player_name"] or "").strip().casefold() == PLACEHOLDER_NAME:
            errors.append(
                f"ESPN ID {player.espn_player_id} collides with an existing "
                "placeholder; placeholder will not be modified"
            )
            continue
        if existing and existing["sport_key"] != player.league_key:
            errors.append(
                f"ESPN ID {player.espn_player_id} is already assigned to "
                f"{existing['sport_key']!r}, not {player.league_key!r}"
            )
            continue

        desired = {
            "espn_player_id": player.espn_player_id,
            "sport_key": player.league_key,
            "player_name": player.player_name,
            "primary_position": (
                player.position
                if player.position is not None
                else (existing["primary_position"] if existing else None)
            ),
            "status": (
                player.status
                if player.status is not None
                else (existing["status"] if existing else None)
            ),
            "current_team_id": player.team_id,
            "player_id": existing["player_id"] if existing else None,
        }
        if existing is None:
            action = "insert"
        elif any(
            existing[field] != desired[field]
            for field in (
                "sport_key",
                "player_name",
                "primary_position",
                "status",
                "current_team_id",
            )
        ):
            action = "update"
        else:
            action = "unchanged"
        desired["action"] = action
        player_actions.append(desired)
        team_counts[player.league_key][f"player_{action}s" if action != "unchanged" else "player_unchanged"] += 1

        membership_key = (player.team_id, player.espn_player_id, player.league_key)
        existing_membership = existing_memberships.get(membership_key)
        membership_position = (
            player.position
            if player.position is not None
            else (existing_membership["position"] if existing_membership else None)
        )
        membership_status = (
            player.status
            if player.status is not None
            else (existing_membership["status"] if existing_membership else None)
        )
        if existing_membership is None:
            membership_action = "insert"
        elif (
            existing_membership["position"] != membership_position
            or existing_membership["status"] != membership_status
        ):
            membership_action = "update"
        else:
            membership_action = "unchanged"
        membership_actions.append(
            {
                "action": membership_action,
                "team_id": player.team_id,
                "espn_player_id": player.espn_player_id,
                "sport_key": player.league_key,
                "position": membership_position,
                "status": membership_status,
                "roster_member_id": (
                    existing_membership["roster_member_id"]
                    if existing_membership
                    else None
                ),
            }
        )
        key = (
            f"roster_{membership_action}s"
            if membership_action != "unchanged"
            else "roster_unchanged"
        )
        team_counts[player.league_key][key] += 1

    return RosterPlan(
        teams=teams,
        snapshots=snapshots,
        fetch_errors=list(fetch_errors or []),
        errors=errors,
        player_actions=player_actions,
        membership_actions=membership_actions,
        summary=team_counts,
        placeholders_preserved=placeholders_preserved,
    )


def _apply_plan(
    connection: sqlite3.Connection,
    plan: RosterPlan,
) -> dict[str, int]:
    if not plan.ready:
        raise RosterIngestionError(
            "Refusing to write an incomplete or invalid roster plan: "
            + "; ".join(plan.errors)
        )

    started = datetime.now(timezone.utc)
    run_ids = {}
    for league, counts in plan.summary.items():
        cursor = connection.execute(
            """INSERT INTO collection_runs
               (sport_key, run_type, status, records_processed, records_inserted,
                records_updated, records_failed, start_utc, source_list)
               VALUES (?, 'roster_ingestion', 'running', ?, ?, ?, 0, ?, 'espn')""",
            (
                league,
                counts["players_fetched"],
                counts["player_inserts"] + counts["roster_inserts"],
                counts["player_updates"] + counts["roster_updates"],
                started.isoformat(),
            ),
        )
        run_ids[league] = cursor.lastrowid

    for action in plan.player_actions:
        if action["action"] == "insert":
            connection.execute(
                """INSERT INTO players
                   (espn_player_id, sport_key, player_name, primary_position,
                    status, current_team_id, date_added, last_updated)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    action["espn_player_id"],
                    action["sport_key"],
                    action["player_name"],
                    action["primary_position"],
                    action["status"],
                    action["current_team_id"],
                    started.isoformat(),
                    started.isoformat(),
                ),
            )
        elif action["action"] == "update":
            cursor = connection.execute(
                """UPDATE players
                   SET sport_key = ?, player_name = ?, primary_position = ?,
                       status = ?, current_team_id = ?, last_updated = ?
                   WHERE player_id = ? AND espn_player_id = ?
                     AND lower(trim(player_name)) <> ?""",
                (
                    action["sport_key"],
                    action["player_name"],
                    action["primary_position"],
                    action["status"],
                    action["current_team_id"],
                    datetime.now(timezone.utc).isoformat(),
                    action["player_id"],
                    action["espn_player_id"],
                    PLACEHOLDER_NAME,
                ),
            )
            if cursor.rowcount != 1:
                raise RosterIngestionError(
                    f"Player update no longer matches ESPN ID "
                    f"{action['espn_player_id']}"
                )

    for action in plan.membership_actions:
        player_row = connection.execute(
            """SELECT player_id FROM players
               WHERE espn_player_id = ? AND sport_key = ?
                 AND lower(trim(player_name)) <> ?""",
            (
                action["espn_player_id"],
                action["sport_key"],
                PLACEHOLDER_NAME,
            ),
        ).fetchone()
        if player_row is None:
            raise RosterIngestionError(
                f"No real player row found for ESPN ID {action['espn_player_id']}"
            )
        if action["action"] == "insert":
            connection.execute(
                """INSERT INTO roster_members
                   (team_id, player_id, sport_key, position, status, date_added)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    action["team_id"],
                    player_row["player_id"],
                    action["sport_key"],
                    action["position"],
                    action["status"],
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
        elif action["action"] == "update":
            cursor = connection.execute(
                """UPDATE roster_members SET position = ?, status = ?
                   WHERE roster_member_id = ? AND team_id = ? AND player_id = ?""",
                (
                    action["position"],
                    action["status"],
                    action["roster_member_id"],
                    action["team_id"],
                    player_row["player_id"],
                ),
            )
            if cursor.rowcount != 1:
                raise RosterIngestionError(
                    f"Roster membership changed for ESPN ID "
                    f"{action['espn_player_id']}"
                )

    for snapshot in plan.snapshots:
        connection.execute(
            """INSERT INTO raw_responses
               (table_name, record_id, run_id, raw_json, retrieval_timestamp, source)
               VALUES ('roster_members', ?, ?, ?, ?, ?)""",
            (
                snapshot.team.team_id,
                run_ids[snapshot.team.league_key],
                json.dumps(
                    snapshot.raw_response,
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
                snapshot.retrieved_at,
                f"espn_{snapshot.team.league_key}_roster",
            ),
        )

    finished = datetime.now(timezone.utc)
    duration = int((finished - started).total_seconds())
    connection.execute(
        """UPDATE collection_runs
           SET status = 'success', end_utc = ?, duration_seconds = ?
           WHERE run_id IN (?, ?)""",
        (finished.isoformat(), duration, run_ids["nba"], run_ids["nfl"]),
    )
    return run_ids


def _persist_connection(
    connection: sqlite3.Connection,
    plan: RosterPlan,
) -> None:
    if not plan.ready:
        raise RosterIngestionError(
            "Refusing to write an incomplete roster plan: " + "; ".join(plan.errors)
        )
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("BEGIN IMMEDIATE")
        placeholders_before = _placeholder_rows(connection)
        current_plan = build_plan(
            connection,
            plan.teams,
            plan.snapshots,
            plan.fetch_errors,
        )
        run_ids = _apply_plan(connection, current_plan)
        _verify_written_plan(
            connection,
            current_plan,
            run_ids,
            placeholders_before,
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise


def _placeholder_rows(connection: sqlite3.Connection) -> list[tuple[Any, ...]]:
    return [
        tuple(row)
        for row in connection.execute(
            """SELECT player_id, espn_player_id, gsis_player_id, sport_key,
                      player_name, primary_position, status, current_team_id,
                      date_added, last_updated
               FROM players
               WHERE lower(trim(player_name)) = ?
               ORDER BY player_id""",
            (PLACEHOLDER_NAME,),
        ).fetchall()
    ]


def _verify_written_plan(
    connection: sqlite3.Connection,
    plan: RosterPlan,
    run_ids: dict[str, int],
    placeholders_before: list[tuple[Any, ...]],
) -> None:
    if _placeholder_rows(connection) != placeholders_before:
        raise RosterIngestionError("An existing placeholder player was modified")

    foreign_key_errors = connection.execute("PRAGMA foreign_key_check").fetchall()
    if foreign_key_errors:
        raise RosterIngestionError(
            f"Roster import produced foreign-key violations: {foreign_key_errors}"
        )

    for action in plan.player_actions:
        player = connection.execute(
            """SELECT player_id, sport_key, player_name, current_team_id
               FROM players WHERE espn_player_id = ?""",
            (action["espn_player_id"],),
        ).fetchone()
        if (
            player is None
            or player["sport_key"] != action["sport_key"]
            or player["current_team_id"] != action["current_team_id"]
            or (player["player_name"] or "").strip().casefold() == PLACEHOLDER_NAME
        ):
            raise RosterIngestionError(
                f"Imported player mapping failed validation for "
                f"ESPN ID {action['espn_player_id']}"
            )
        membership_count = connection.execute(
            """SELECT COUNT(*)
               FROM roster_members AS rm
               WHERE rm.team_id = ? AND rm.player_id = ? AND rm.sport_key = ?""",
            (
                action["current_team_id"],
                player["player_id"],
                action["sport_key"],
            ),
        ).fetchone()[0]
        if membership_count != 1:
            raise RosterIngestionError(
                f"Expected exactly one roster membership for "
                f"ESPN ID {action['espn_player_id']}; found {membership_count}"
            )

    raw_response_count = connection.execute(
        """SELECT COUNT(*) FROM raw_responses
           WHERE table_name = 'roster_members' AND run_id IN (?, ?)""",
        (run_ids["nba"], run_ids["nfl"]),
    ).fetchone()[0]
    if raw_response_count != len(plan.snapshots):
        raise RosterIngestionError(
            f"Expected {len(plan.snapshots)} raw roster responses; "
            f"stored {raw_response_count}"
        )


def _persist_plan(database_path: Path, plan: RosterPlan) -> None:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    try:
        _persist_connection(connection, plan)
    finally:
        connection.close()


def _open_read_only(database_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(
        database_path.resolve().as_uri() + "?mode=ro",
        uri=True,
    )
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    return connection


def run_roster_ingestion(
    dry_run: bool = True,
    database_path: str | Path | None = None,
    client: ESPNClient | None = None,
) -> dict[str, Any]:
    path = Path(database_path).resolve() if database_path else get_database_path()
    connection = _open_read_only(path)
    try:
        teams = load_teams(connection)
    finally:
        connection.close()

    roster_client = client or ESPNClient(
        timeout=15,
        max_retries=2,
        request_interval=0.2,
    )
    snapshots, fetch_errors = fetch_all_rosters(roster_client, teams)

    connection = _open_read_only(path)
    try:
        plan = build_plan(connection, teams, snapshots, fetch_errors)
    finally:
        connection.close()

    report = plan.report(path, dry_run)
    if not plan.ready:
        return report
    if not dry_run:
        _persist_plan(path, plan)
        report["persisted"] = True
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest current ESPN NBA/NFL rosters.")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Persist a complete validated collection; default is read-only dry-run.",
    )
    args = parser.parse_args()

    report = run_roster_ingestion(dry_run=not args.write)
    print(json.dumps(report, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
