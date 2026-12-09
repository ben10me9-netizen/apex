import json
import logging
from datetime import datetime

from sports_data.espn_client import ESPNClient

logger = logging.getLogger(__name__)

NBA_SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"
)


def fetch_nba_scoreboard(client: ESPNClient) -> dict:
    """Fetch NBA scoreboard data from ESPN.

    Extracts event ID, date, status, home team, away team, and scores.
    Returns a dict ready for database storage.
    """
    try:
        data = client.get(NBA_SCOREBOARD_URL)
    except Exception as exc:
        logger.error("Failed to fetch NBA scoreboard: %s", exc)
        raise

    # ESPN scoreboard structure: games array
    games = data.get("games", [])
    events = []

    for game in games:
        try:
            event_id = game.get("id")
            # Commence time is ISO epoch seconds
            commence = game.get("commence_time", "")
            # Parse date from commence_time if available
            date_str = ""
            if commence:
                try:
                    dt = datetime.fromisoformat(commence.replace("Z", "+00:00"))
                    date_str = dt.strftime("%Y-%m-%d")
                except (ValueError, TypeError):
                    date_str = commence

            # Status
            status = game.get("status", {}).get("type", {}).get("description", "final")

            # Teams
            competitors = game.get("competitors", [])
            home_team = ""
            away_team = ""
            home_score = None
            away_score = None

            for comp in competitors:
                team_name = comp.get("team", {}).get("name", "")
                # home team is typically the first or has "home" flag
                if comp.get("homeAway") == "home":
                    home_team = team_name
                    home_score = comp.get("score")
                elif comp.get("homeAway") == "away":
                    away_team = team_name
                    away_score = comp.get("score")

            events.append(
                {
                    "event_id": event_id,
                    "date": date_str,
                    "status": status,
                    "home_team": home_team,
                    "away_team": away_team,
                    "home_score": home_score,
                    "away_score": away_score,
                    "raw_json": json.dumps(game),
                }
            )
        except Exception as exc:
            logger.warning("Error parsing NBA game: %s", exc)
            continue

    logger.info("Parsed %d NBA games", len(events))
    return {"events": events, "sport": "nba", "fetched_at": datetime.utcnow().isoformat() + "Z"}
def save_nba_to_database(data: dict) -> dict:
    """Save NBA scoreboard data to SQLite database.

    Maps ESPN event IDs to events.espn_event_id.
    Resolves home/away teams to teams.team_id records.
    Uses UPSERT to avoid duplicate events.
    Saves raw responses to raw_responses table.

    Returns dict with: fetched, inserted, updated, skipped, failed counts.
    """
    counts = {"fetched": 0, "inserted": 0, "updated": 0, "skipped": 0, "failed": 0}
    try:
        from database.init_db import _get_db_path, _get_conn
        conn = _get_conn()
        league_row = conn.execute(
            "SELECT league_id FROM leagues WHERE league_key = 'nba'"
        ).fetchone()
        if not league_row:
            conn.close()
            logger.error("NBA league not found in database")
            counts["failed"] = len(data.get("events", []))
            return counts
        league_id = league_row[0]
        sport_row = conn.execute(
            "SELECT sport_id FROM sports WHERE sport_key = 'nba'"
        ).fetchone()
        if not sport_row:
            conn.close()
            logger.error("NBA sport not found in database")
            counts["failed"] = len(data.get("events", []))
            return counts
        sport_id = sport_row[0]
        events = data.get("events", [])
        for event in events:
            counts["fetched"] += 1
            try:
                espn_event_id = event.get("event_id")
                date_str = event.get("date")
                status = event.get("status")
                home_team_name = event.get("home_team", "")
                away_team_name = event.get("away_team", "")
                home_score = event.get("home_score")
                away_score = event.get("away_score")
                raw_json = event.get("raw_json")
                if not espn_event_id:
                    counts["skipped"] += 1
                    continue
                home_team_row = conn.execute(
                    "SELECT team_id, league_id FROM teams WHERE team_name = ?",
                    (home_team_name,)
                ).fetchone()
                if not home_team_row:
                    logger.warning(
                        "Home team '%s' not found in database, skipping event %s",
                        home_team_name, espn_event_id
                    )
                    counts["skipped"] += 1
                    continue
                home_team_id = home_team_row[0]
                home_league_id = home_team_row[1]
                if home_league_id != league_id:
                    logger.warning(
                        "Home team '%s' is in different league, skipping",
                        home_team_name
                    )
                    counts["skipped"] += 1
                    continue
                away_team_row = conn.execute(
                    "SELECT team_id, league_id FROM teams WHERE team_name = ?",
                    (away_team_name,)
                ).fetchone()
                if not away_team_row:
                    logger.warning(
                        "Away team '%s' not found in database, skipping event %s",
                        away_team_name, espn_event_id
                    )
                    counts["skipped"] += 1
                    continue
                away_team_id = away_team_row[0]
                away_league_id = away_team_row[1]
                if away_league_id != league_id:
                    logger.warning(
                        "Away team '%s' is in different league, skipping",
                        away_team_name
                    )
                    counts["skipped"] += 1
                    continue
                cur = conn.execute(
                    """INSERT INTO events 
                       (espn_event_id, league_id, home_team_id, away_team_id, sport_id, 
                        event_date_utc, status, score_home, score_away, date_added, last_updated)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, datetime('now'), datetime('now'))
                       ON CONFLICT(espn_event_id, league_id, event_date_utc)
                       DO UPDATE SET
                         status = excluded.status,
                         score_home = excluded.score_home,
                         score_away = excluded.score_away,
                         last_updated = datetime('now')""",
                    (
                        espn_event_id,
                        league_id,
                        home_team_id,
                        away_team_id,
                        sport_id,
                        date_str,
                        status,
                        home_score,
                        away_score,
                    ),
                )
                if cur.rowcount > 0:
                    counts["inserted"] += 1
                else:
                    counts["updated"] += 1
                run_id = int(datetime.utcnow().timestamp())
                conn.execute(
                    """INSERT INTO raw_responses 
                       (table_name, record_id, run_id, raw_json, retrieval_timestamp, source)
                       VALUES (?, ?, ?, ?, datetime('now'), ?)""",
                    (
                        "events",
                        espn_event_id,
                        run_id,
                        raw_json,
                        datetime.utcnow(),
                        "espn_nba_scoreboard",
                    ),
                )
            except Exception as exc:
                logger.error(
                    "Error saving NBA event %s: %s", espn_event_id, exc, exc_info=True
                )
                counts["failed"] += 1
        conn.commit()
        conn.close()
    except Exception as exc:
        logger.error("Database error saving NBA data: %s", exc, exc_info=True)
        counts["failed"] = counts.get("fetched", 0)
    return counts