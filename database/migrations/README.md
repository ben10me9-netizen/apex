# Game-statistics migration

Migration: `20261123_game_stats`

Adds only these tables:

- `game_team_stats`
- `game_player_stats`
- `player_team_history`

It does not alter or seed existing tables. Existing player, roster, event, and
raw-response rows are preserved. The normalized tables preserve ESPN source
IDs and support multiple labeled/stat-keyed categories. Raw ESPN payloads remain
stored in `raw_responses`.

Apply:

```powershell
python -m database.migrations.migrate_game_stats
```

Use an alternate test database:

```powershell
python -m database.migrations.migrate_game_stats --database C:\path\to\test.db
```

Rollback:

```powershell
python -m database.migrations.migrate_game_stats --rollback
```

Rollback drops only the three migration tables. It does not restore deleted or
modified data, so always restore from the pre-migration SQLite backup if a
full database state restoration is required.
