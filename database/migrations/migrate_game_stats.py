"""Migration for normalized NBA/NFL game-statistics and player-team history tables.

This migration only creates new tables and indexes. It does not alter or seed
existing tables.
"""

import argparse
import sqlite3
from pathlib import Path

from database.path import get_database_path

MIGRATION_NAME = "20261123_game_stats"

GAME_TEAM_STATS_SQL = """
CREATE TABLE IF NOT EXISTS game_team_stats (
    game_team_stat_id INTEGER PRIMARY KEY,
    event_id INTEGER NOT NULL,
    team_id INTEGER NOT NULL,
    espn_team_id TEXT NOT NULL,
    category TEXT NOT NULL,
    stat_key TEXT NOT NULL,
    stat_label TEXT,
    stat_value TEXT,
    source TEXT NOT NULL DEFAULT 'espn',
    retrieval_timestamp TEXT NOT NULL,
    raw_response_id INTEGER,
    date_added TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (event_id) REFERENCES events(event_id),
    FOREIGN KEY (team_id) REFERENCES teams(team_id),
    FOREIGN KEY (raw_response_id) REFERENCES raw_responses(response_id),
    UNIQUE (event_id, team_id, espn_team_id, category, stat_key)
)
"""

GAME_PLAYER_STATS_SQL = """
CREATE TABLE IF NOT EXISTS game_player_stats (
    game_player_stat_id INTEGER PRIMARY KEY,
    event_id INTEGER NOT NULL,
    player_id INTEGER,
    team_id INTEGER NOT NULL,
    espn_player_id TEXT NOT NULL,
    espn_team_id TEXT NOT NULL,
    category TEXT NOT NULL,
    stat_key TEXT NOT NULL,
    stat_label TEXT,
    stat_value TEXT,
    source TEXT NOT NULL DEFAULT 'espn',
    retrieval_timestamp TEXT NOT NULL,
    raw_response_id INTEGER,
    date_added TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (event_id) REFERENCES events(event_id),
    FOREIGN KEY (player_id) REFERENCES players(player_id),
    FOREIGN KEY (team_id) REFERENCES teams(team_id),
    FOREIGN KEY (raw_response_id) REFERENCES raw_responses(response_id),
    UNIQUE (event_id, espn_player_id, espn_team_id, category, stat_key)
)
"""

PLAYER_TEAM_HISTORY_SQL = """
CREATE TABLE IF NOT EXISTS player_team_history (
    player_team_history_id INTEGER PRIMARY KEY,
    player_id INTEGER,
    team_id INTEGER,
    sport_key TEXT NOT NULL,
    espn_player_id TEXT NOT NULL,
    espn_team_id TEXT NOT NULL,
    start_event_id INTEGER,
    end_event_id INTEGER,
    start_date TEXT,
    end_date TEXT,
    source TEXT NOT NULL DEFAULT 'espn',
    retrieval_timestamp TEXT NOT NULL,
    raw_response_id INTEGER,
    date_added TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (player_id) REFERENCES players(player_id),
    FOREIGN KEY (team_id) REFERENCES teams(team_id),
    FOREIGN KEY (start_event_id) REFERENCES events(event_id),
    FOREIGN KEY (end_event_id) REFERENCES events(event_id),
    FOREIGN KEY (raw_response_id) REFERENCES raw_responses(response_id),
    UNIQUE (
        espn_player_id,
        espn_team_id,
        sport_key,
        start_event_id,
        end_event_id,
        start_date,
        end_date
    )
)
"""

INDEXES = (
    "CREATE INDEX IF NOT EXISTS idx_game_team_stats_event_team ON game_team_stats(event_id, team_id)",
    "CREATE INDEX IF NOT EXISTS idx_game_team_stats_category ON game_team_stats(category, stat_key)",
    "CREATE INDEX IF NOT EXISTS idx_game_team_stats_source ON game_team_stats(source)",
    "CREATE INDEX IF NOT EXISTS idx_game_player_stats_event_player ON game_player_stats(event_id, player_id)",
    "CREATE INDEX IF NOT EXISTS idx_game_player_stats_espn_player ON game_player_stats(espn_player_id)",
    "CREATE INDEX IF NOT EXISTS idx_game_player_stats_category ON game_player_stats(category, stat_key)",
    "CREATE INDEX IF NOT EXISTS idx_game_player_stats_team ON game_player_stats(team_id)",
    "CREATE INDEX IF NOT EXISTS idx_player_team_history_player ON player_team_history(player_id)",
    "CREATE INDEX IF NOT EXISTS idx_player_team_history_team ON player_team_history(team_id)",
    "CREATE INDEX IF NOT EXISTS idx_player_team_history_source_ids ON player_team_history(espn_player_id, espn_team_id)",
    "CREATE INDEX IF NOT EXISTS idx_player_team_history_sport_dates ON player_team_history(sport_key, start_date, end_date)",
)

NEW_TABLES = (
    "game_team_stats",
    "game_player_stats",
    "player_team_history",
)


def table_exists(connection: sqlite3.Connection, table_name: str) -> bool:
    row = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def migrate(connection: sqlite3.Connection) -> list[str]:
    """Create the three tables and indexes in one transaction."""
    created = []
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("BEGIN IMMEDIATE")
    try:
        for table_name, sql in (
            ("game_team_stats", GAME_TEAM_STATS_SQL),
            ("game_player_stats", GAME_PLAYER_STATS_SQL),
            ("player_team_history", PLAYER_TEAM_HISTORY_SQL),
        ):
            existed = table_exists(connection, table_name)
            connection.execute(sql)
            if not existed:
                created.append(table_name)
        for sql in INDEXES:
            connection.execute(sql)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return created


def rollback(connection: sqlite3.Connection) -> list[str]:
    """Drop only the three migration tables, reversing this migration."""
    dropped = []
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("BEGIN IMMEDIATE")
    try:
        for table_name in reversed(NEW_TABLES):
            if table_exists(connection, table_name):
                connection.execute(f'DROP TABLE "{table_name}"')
                dropped.append(table_name)
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return dropped


def _connect(database_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    return connection


def main() -> int:
    parser = argparse.ArgumentParser(description="Reversible game-statistics migration")
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--database", type=Path)
    args = parser.parse_args()
    path = args.database.resolve() if args.database else get_database_path()

    connection = _connect(path)
    try:
        if args.rollback:
            changed = rollback(connection)
            action = "rolled back"
        else:
            changed = migrate(connection)
            action = "migrated"
        print(
            f"{action}: "
            + (", ".join(changed) if changed else "no tables created")
        )
        return 0
    finally:
        connection.close()


if __name__ == "__main__":
    raise SystemExit(main())
