"""Live score and player-stat lookup for placed tickets using ESPN's public feed."""
from __future__ import annotations

from datetime import date, datetime, timedelta
import re
import threading
import time
import unicodedata

import requests


SPORT_PATHS = {
    "NBA": "basketball/nba",
    "NFL": "football/nfl",
    "NHL": "hockey/nhl",
    "CBB": "basketball/mens-college-basketball",
    "CFB": "football/college-football",
}
_SCOREBOARD_CACHE = {}
_SCOREBOARD_CACHE_LOCK = threading.Lock()
_SCOREBOARD_CACHE_TTL_SECONDS = 15
_ROSTER_CACHE = {}
_ROSTER_CACHE_LOCK = threading.Lock()
_ROSTER_CACHE_TTL_SECONDS = 3600


def _norm(value):
    value = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def scoreboard_for_date(sport: str, game_date: date) -> list[dict]:
    path = SPORT_PATHS.get(str(sport).upper())
    if not path:
        return []
    cache_key = (str(sport).upper(), game_date.isoformat())
    now = time.monotonic()
    with _SCOREBOARD_CACHE_LOCK:
        cached = _SCOREBOARD_CACHE.get(cache_key)
        if cached and now - cached[0] < _SCOREBOARD_CACHE_TTL_SECONDS:
            return [dict(event) for event in cached[1]]

    url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard"
    params = {"dates": game_date.strftime("%Y%m%d"), "limit": 500}
    if str(sport).upper() == "CBB":
        # ESPN's men's college scoreboard defaults can omit smaller conferences;
        # the main schedule view already requests this Division I group.
        params.update({"groups": 50, "limit": 300})
    response = requests.get(url, params=params, timeout=12)
    response.raise_for_status()
    events = []
    for event in response.json().get("events", []):
        competition = (event.get("competitions") or [{}])[0]
        competitors = competition.get("competitors", [])
        home = next((team for team in competitors if team.get("homeAway") == "home"), None)
        away = next((team for team in competitors if team.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        status = event.get("status", {}).get("type", {})
        events.append({
            "event_id": str(event.get("id", "")),
            "state": str(status.get("state", "pre")).lower(),
            "status": status.get("shortDetail") or status.get("detail") or "Scheduled",
            "period": event.get("status", {}).get("period"),
            "clock": event.get("status", {}).get("displayClock"),
            "date": event.get("date") or competition.get("date"),
            "home": home.get("team", {}).get("displayName", ""),
            "away": away.get("team", {}).get("displayName", ""),
            "home_abbr": home.get("team", {}).get("abbreviation", ""),
            "away_abbr": away.get("team", {}).get("abbreviation", ""),
            "home_team_id": home.get("team", {}).get("id"),
            "away_team_id": away.get("team", {}).get("id"),
            "home_score": _number(home.get("score")),
            "away_score": _number(away.get("score")),
        })
    if str(sport).upper() == "NBA":
        # ESPN remains the primary schedule. Merge the league's public live
        # scoreboard so active NBA scores/statuses can still refresh if ESPN
        # is delayed. This endpoint is keyed to the current NBA slate.
        try:
            nba_url = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
            nba_response = requests.get(nba_url, timeout=12)
            nba_response.raise_for_status()
            nba_games = nba_response.json().get("scoreboard", {}).get("games", [])
            for game in nba_games:
                home = game.get("homeTeam") or {}
                away = game.get("awayTeam") or {}
                raw_date = game.get("gameEt") or game.get("gameTimeUTC")
                try:
                    event_date = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00")).date()
                except (TypeError, ValueError):
                    event_date = game_date
                if event_date != game_date:
                    continue
                home_abbr = home.get("teamTricode", "")
                away_abbr = away.get("teamTricode", "")
                home_name = home.get("teamName", home_abbr)
                away_name = away.get("teamName", away_abbr)
                # Keep ESPN's id for its summary endpoint while refreshing
                # scores and clock from the NBA feed.
                espn_match = next((e for e in events if (
                    e["home_abbr"] == home_abbr and e["away_abbr"] == away_abbr
                )), None)
                events = [e for e in events if not (
                    e["home_abbr"] == home_abbr and e["away_abbr"] == away_abbr
                )]
                status_code = _number(game.get("gameStatus"))
                state = "in" if status_code == 2 else "post" if status_code == 3 else "pre"
                events.append({
                    "event_id": (espn_match or {}).get("event_id") or str(game.get("gameId", "")), "state": state,
                    "status": game.get("gameStatusText") or "Scheduled",
                    "period": game.get("period"), "clock": game.get("gameClock"),
                    "date": raw_date, "home": home_name, "away": away_name,
                    "home_abbr": home_abbr, "away_abbr": away_abbr,
                    "home_team_id": (espn_match or {}).get("home_team_id"),
                    "away_team_id": (espn_match or {}).get("away_team_id"),
                    "home_score": _number(home.get("score")),
                    "away_score": _number(away.get("score")),
                })
        except (requests.RequestException, ValueError, TypeError):
            pass
    with _SCOREBOARD_CACHE_LOCK:
        _SCOREBOARD_CACHE[cache_key] = (time.monotonic(), [dict(event) for event in events])
    return events


def fetch_team_roster(sport: str, team_id: str) -> set[str]:
    path = SPORT_PATHS.get(str(sport).upper())
    if not path or not team_id:
        return set()
    cache_key = (str(sport).upper(), str(team_id))
    now = time.monotonic()
    with _ROSTER_CACHE_LOCK:
        cached = _ROSTER_CACHE.get(cache_key)
        if cached and now - cached[0] < _ROSTER_CACHE_TTL_SECONDS:
            return set(cached[1])

    url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/teams/{team_id}/roster"
    response = requests.get(url, timeout=12)
    response.raise_for_status()
    names = {
        _norm(athlete.get("displayName") or athlete.get("fullName"))
        for athlete in response.json().get("athletes", [])
        if athlete.get("displayName") or athlete.get("fullName")
    }
    with _ROSTER_CACHE_LOCK:
        _ROSTER_CACHE[cache_key] = (time.monotonic(), names)
    return set(names)


def player_is_on_event_roster(sport: str, event: dict, player_name: str) -> bool:
    try:
        event_date = datetime.fromisoformat(
            str(event.get("date", "")).replace("Z", "+00:00")
        ).date()
    except (TypeError, ValueError):
        return False
    if abs((date.today() - event_date).days) > 3:
        return False

    normalized_name = _norm(player_name)
    team_ids = {
        str(event.get("home_team_id") or ""),
        str(event.get("away_team_id") or ""),
    } - {""}
    matches = sum(
        normalized_name in fetch_team_roster(sport, team_id)
        for team_id in team_ids
    )
    return matches == 1


def _number(value):
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def find_matching_event(leg: dict, today: date | None = None) -> dict | None:
    sport = str(leg.get("sport", "")).upper()
    if sport not in SPORT_PATHS:
        return None
    parts = str(leg.get("matchup", "")).split(" @ ", 1)
    if len(parts) != 2:
        return None
    away, home = (_norm(part) for part in parts)
    try:
        placed_date = datetime.fromisoformat(str(leg.get("placed_at", ""))).date()
    except (TypeError, ValueError):
        placed_date = today or date.today()
    today = today or date.today()
    # Tickets are usually placed before the game. Search that ticket's week,
    # covering the common timezone date shift while bounding API requests.
    start = min(placed_date - timedelta(days=1), today - timedelta(days=1))
    end = max(placed_date + timedelta(days=7), today + timedelta(days=1))
    if (end - start).days > 16:
        start, end = today - timedelta(days=1), today + timedelta(days=7)

    priority_dates = [today - timedelta(days=1), today, today + timedelta(days=1)]
    priority_dates.extend(
        placed_date + timedelta(days=offset) for offset in (-1, 0, 1, 2, 3, 4, 5, 6, 7)
    )
    dates = []
    seen_dates = set()
    for candidate in priority_dates:
        if start <= candidate <= end and candidate not in seen_dates:
            dates.append(candidate)
            seen_dates.add(candidate)
    current = start
    while current <= end:
        if current not in seen_dates:
            dates.append(current)
        current += timedelta(days=1)

    candidates = []
    for game_date in dates:
        candidates.extend(scoreboard_for_date(sport, game_date))
        for event in candidates:
            away_ids = {_norm(event["away_abbr"]), _norm(event["away"])}
            home_ids = {_norm(event["home_abbr"]), _norm(event["home"])}
            if away in away_ids and home in home_ids:
                return event
    return None


def fetch_event_summary(sport: str, event_id: str) -> dict:
    path = SPORT_PATHS.get(str(sport).upper())
    if not path or not event_id:
        return {}
    urls = [
        (f"https://site.api.espn.com/apis/site/v2/sports/{path}/summary", {"event": event_id}),
    ]
    # ESPN's public CDN boxscore is an independent response path for NBA games;
    # it sometimes has player totals when the summary endpoint omits its boxscore.
    if str(sport).upper() == "NBA":
        urls.append((f"https://cdn.espn.com/core/nba/boxscore", {"xhr": 1, "gameId": event_id}))
    payload = {}
    errors = []
    for url, params in urls:
        try:
            response = requests.get(url, params=params, timeout=12)
            response.raise_for_status()
            candidate = response.json()
            if candidate:
                payload = candidate
                if candidate.get("boxscore", {}).get("players") or candidate.get("gamepackageJSON", {}).get("boxscore", {}).get("players"):
                    break
        except (requests.RequestException, ValueError) as exc:
            errors.append(exc)
    if not payload and errors:
        raise errors[-1]
    boxscore = payload.get("boxscore") or payload.get("gamepackageJSON", {}).get("boxscore") or {}
    players = {}
    for team_box in boxscore.get("players", []):
        for category in team_box.get("statistics", []):
            keys = category.get("keys", [])
            category_name = str(category.get("name", "")).lower()
            for athlete_row in category.get("athletes", []):
                athlete = athlete_row.get("athlete", {})
                name = athlete.get("displayName") or athlete.get("fullName") or athlete.get("shortName")
                if not name:
                    continue
                entry = players.setdefault(_norm(name), {"name": name, "stats": {}, "categories": {}})
                if athlete_row.get("didNotPlay") is True:
                    entry["did_not_play"] = True
                    entry["did_not_play_reason"] = athlete_row.get("reason", "")
                values = athlete_row.get("stats", [])
                category_stats = entry["categories"].setdefault(category_name, {})
                for key, value in zip(keys, values):
                    key_norm = re.sub(r"[^A-Z0-9]+", "", str(key).upper())
                    # ESPN NBA's current summary uses full words for the
                    # traditional box-score columns; map them to the tracker
                    # vocabulary used by _stat_value.
                    key_norm = {
                        "POINTS": "PTS", "REBOUNDS": "REB", "ASSISTS": "AST",
                        "THREEPOINTFIELDGOALSMADEATTEMPTED": "3PM",
                    }.get(key_norm, key_norm)
                    category_stats[key_norm] = value
                    entry["stats"][key_norm] = value
                    if key_norm in {"CATT", "COMPATT"} and "/" in str(value):
                        made, attempts = str(value).split("/", 1)
                        entry["stats"]["COMP"] = made
                        entry["stats"]["ATT"] = attempts
                        category_stats["COMP"] = made
                        category_stats["ATT"] = attempts
    return players


def fetch_nba_live_players(event: dict) -> dict:
    """Read live NBA player totals from the league's public CDN feed."""
    url = "https://cdn.nba.com/static/json/liveData/scoreboard/todaysScoreboard_00.json"
    response = requests.get(url, timeout=12)
    response.raise_for_status()
    games = response.json().get("scoreboard", {}).get("games", [])
    wanted = {_norm(event.get("home_abbr")), _norm(event.get("away_abbr"))}
    game_id = None
    for game in games:
        matchup = {
            _norm((game.get("homeTeam") or {}).get("teamTricode")),
            _norm((game.get("awayTeam") or {}).get("teamTricode")),
        }
        if wanted == matchup:
            game_id = game.get("gameId")
            break
    if not game_id:
        return {}
    box_url = f"https://cdn.nba.com/static/json/liveData/boxscore/boxscore_{game_id}.json"
    box_response = requests.get(box_url, timeout=12)
    box_response.raise_for_status()
    box = box_response.json().get("game", {}).get("boxScore", {})
    players = {}
    for side in ("homeTeam", "awayTeam"):
        for athlete in (box.get(side) or {}).get("players", []):
            name = athlete.get("nameI") or athlete.get("name")
            if not name:
                continue
            stats = athlete.get("statistics") or {}
            values = {
                "PTS": stats.get("points"), "REB": stats.get("reboundsTotal"),
                "AST": stats.get("assists"), "3PM": stats.get("threePointersMade"),
                "3PT": stats.get("threePointersMade"),
            }
            players[_norm(name)] = {"name": name, "stats": values, "categories": {}}
    return players


def pick_details(leg: dict) -> dict:
    pick = str(leg.get("pick", ""))
    market_text = str(leg.get("market", ""))
    side, line = None, _number(leg.get("line"))
    match = re.search(r"\b(Over|Under)\s+(-?\d+(?:\.\d+)?)\s+(.+)$", pick, re.IGNORECASE)
    if match:
        side = match.group(1).title()
        line = _number(match.group(2))
        market_text = re.sub(r"\s*\([^)]*\)\s*$", "", match.group(3)).strip()
    elif line is not None:
        side_match = re.search(r"\b(Over|Under)\b", market_text, re.IGNORECASE)
        side = side_match.group(1).title() if side_match else "Over"
        market_text = re.sub(r"\b(Over|Under)\b", "", market_text, flags=re.IGNORECASE).strip()
    else:
        milestone = re.search(r"\b(\d+(?:\.\d+)?)\s*\+", pick)
        if milestone:
            side, line = "Over", float(milestone.group(1)) - 0.5
            market_text = pick.split(milestone.group(0), 1)[-1]
        else:
            ml = re.search(r"\bML\b|Moneyline", pick, re.IGNORECASE)
            if ml:
                return {"kind": "moneyline", "side": None, "line": None, "market": "Moneyline"}
    normalized = _norm(market_text)
    if normalized in {"ml", "moneyline"}:
        return {"kind": "moneyline", "side": None, "line": None, "market": "Moneyline"}
    market_aliases = {
        "points": "PTS", "pts": "PTS", "point": "PTS",
        "rebounds": "REB", "rebound": "REB", "reb": "REB",
        "assists": "AST", "assist": "AST", "ast": "AST",
        "pra": "PRA", "pts reb ast": "PRA", "points rebounds assists": "PRA",
        "pr": "PR", "pts reb": "PR", "points rebounds": "PR",
        "pa": "PA", "pts ast": "PA", "points assists": "PA",
        "ra": "RA", "reb ast": "RA", "rebounds assists": "RA",
        "3 pointers made": "3PM", "three pointers made": "3PM", "3pm": "3PM",
        "passing yards": "PASS_YDS", "pass yards": "PASS_YDS",
        "receiving yards": "REC_YDS", "rushing yards": "RUSH_YDS",
        "receptions": "REC", "pass attempts": "PASS_ATT",
        "pass completions": "PASS_COMP", "rush attempts": "RUSH_ATT",
        "pass rush yards": "PASS_RUSH_YDS",
    }
    market_key = market_aliases.get(normalized)
    return {"kind": "prop" if market_key else "unsupported", "side": side or "Over", "line": line, "market": market_key or market_text}


def _stat_value(player_stats: dict, market: str) -> float | None:
    stats = player_stats.get("stats", {})
    categories = player_stats.get("categories", {})
    def get(category, key):
        category_stats = categories.get(category)
        value = category_stats.get(key) if category_stats is not None else stats.get(key)
        text = str(value or "").replace(",", "")
        if "/" in text and key in {"COMP", "ATT"}:
            text = text.split("/", 1)[0 if key == "COMP" else 1]
        match = re.search(r"-?\d+(?:\.\d+)?", text)
        return float(match.group(0)) if match else None
    if market == "PTS": return get("", "PTS")
    if market == "REB": return get("", "REB")
    if market == "AST": return get("", "AST")
    if market == "3PM":
        made = get("", "3PT")
        return made if made is not None else get("", "3PM")
    if market == "PRA":
        vals = [_stat_value(player_stats, key) for key in ("PTS", "REB", "AST")]
        return sum(vals) if all(v is not None for v in vals) else None
    if market == "PR":
        vals = [_stat_value(player_stats, key) for key in ("PTS", "REB")]
        return sum(vals) if all(v is not None for v in vals) else None
    if market == "PA":
        vals = [_stat_value(player_stats, key) for key in ("PTS", "AST")]
        return sum(vals) if all(v is not None for v in vals) else None
    if market == "RA":
        vals = [_stat_value(player_stats, key) for key in ("REB", "AST")]
        return sum(vals) if all(v is not None for v in vals) else None
    category_map = {
        "PASS_YDS": ("passing", "YDS"), "REC_YDS": ("receiving", "YDS"),
        "RUSH_YDS": ("rushing", "YDS"), "REC": ("receiving", "REC"),
        "PASS_ATT": ("passing", "ATT"), "PASS_COMP": ("passing", "COMP"),
        "RUSH_ATT": ("rushing", "CAR"),
    }
    if market == "PASS_RUSH_YDS":
        vals = [_stat_value(player_stats, key) for key in ("PASS_YDS", "RUSH_YDS")]
        return sum(value or 0.0 for value in vals) if any(value is not None for value in vals) else None
    if market in category_map:
        category, key = category_map[market]
        return get(category, key)
    return None


def grade_leg(leg: dict, event: dict, players: dict) -> dict:
    details = pick_details(leg)
    state = event.get("state", "pre")
    score_text = f"{event.get('away_abbr')} {event.get('away_score') or 0:g} · {event.get('home_abbr')} {event.get('home_score') or 0:g}"
    result = {
        "status": "Scheduled" if state == "pre" else event.get("status", "Live"),
        "game_status": event.get("status", ""), "score": score_text,
        "current": None, "line": details.get("line"), "side": details.get("side"),
        "market": details.get("market"), "progress": 0.0, "final": state == "post",
        "result": None, "note": "",
    }
    if details["kind"] == "moneyline":
        selection = _norm(re.sub(r"\s+ml$", "", str(leg.get("pick", "")).split("—", 1)[0], flags=re.IGNORECASE))
        away_name, home_name = _norm(event.get("away")), _norm(event.get("home"))
        away_abbr, home_abbr = _norm(event.get("away_abbr")), _norm(event.get("home_abbr"))
        selected_home = selection in {home_name, home_abbr} or selection in {_norm(event.get("home_abbr"))}
        selected_away = selection in {away_name, away_abbr} or selection in {_norm(event.get("away_abbr"))}
        if not selected_home and not selected_away:
            result["note"] = "Could not match the selected moneyline team to this game."
        elif state == "post":
            home_score, away_score = event.get("home_score"), event.get("away_score")
            if home_score is not None and away_score is not None and home_score == away_score:
                result["result"] = "PUSH"
            else:
                won = (home_score > away_score) if selected_home else (away_score > home_score)
                result["result"] = "WON" if won else "LOST"
            result["status"] = result["result"]
        elif state == "in":
            home_score, away_score = event.get("home_score") or 0, event.get("away_score") or 0
            leading = "home" if home_score > away_score else "away" if away_score > home_score else "tied"
            selected = "home" if selected_home else "away"
            result["status"] = "Leading" if leading == selected else "Trailing" if leading != "tied" else "Tied"
        return result


    player_name = _norm(leg.get("player"))
    player = players.get(player_name)
    if player is None:
        # Accommodate suffixes and punctuation differences (e.g. Jr. or III)
        # while requiring a unique match to avoid assigning another player's line.
        target = player_name.split()
        suffixes = {"jr", "sr", "ii", "iii", "iv"}
        if target and target[-1] in suffixes:
            target = target[:-1]
        matches = []
        for candidate in players.values():
            if not isinstance(candidate, dict):
                continue
            tokens = _norm(candidate.get("name", "")).split()
            if tokens and tokens[-1] in suffixes:
                tokens = tokens[:-1]
            if tokens == target:
                matches.append(candidate)
        if len(matches) == 1:
            player = matches[0]
    if state == "pre":
        return result
    if state == "post" and player and player.get("did_not_play"):
        result.update({
            "result": "VOID",
            "status": "VOID",
            "note": "The official box score confirms the player did not play.",
        })
        return result
    if state == "post" and player_name in players.get("__confirmed_dnp__", set()):
        result.update({
            "result": "VOID",
            "status": "VOID",
            "note": "The player is on a participating team's roster but absent from the final box score.",
        })
        return result
    if not player:
        result["note"] = "Player box score is not available in the feed yet."
        return result
    actual = _stat_value(player, details["market"])
    if actual is None:
        result["note"] = "This player stat is not available in the event box score."
        return result
    result["current"] = actual
    line = details.get("line")
    if line is not None and line > 0:
        result["progress"] = min(1.0, max(0.0, actual / line))
    side = details.get("side", "Over")
    if state == "post":
        if line is None:
            result["note"] = "Could not read the stored prop line; grade the result manually."
        elif actual == line:
            result["result"] = "PUSH"
        else:
            won = actual > line if side == "Over" else actual < line
            result["result"] = "WON" if won else "LOST"
        if result["result"]:
            result["status"] = result["result"]
    else:
        currently_over = actual > line if line is not None else False
        result["status"] = ("Over now" if currently_over else "Under now") if side == "Over" else ("Under now" if not currently_over else "Over now")
    return result


def refresh_pending_tickets(db_path=None) -> dict:
    """Refresh pending tickets and automatically persist fully graded results."""
    from parlay_history import (
        DB_PATH,
        get_parlay_legs,
        get_parlay_tickets,
        settle_parlay_ticket,
    )

    database = db_path or DB_PATH
    tracked_legs = []
    settled_tickets = []
    players_by_event = {}
    nba_checked_events = set()
    events_by_leg = {}

    for ticket in get_parlay_tickets(database):
        if ticket["result"] != "PENDING":
            continue

        legs = get_parlay_legs(ticket["ticket_id"], database)
        ticket_states = []
        for leg in legs:
            entry = {"ticket_id": ticket["ticket_id"], "leg": leg}
            try:
                event_key = (
                    str(leg.get("sport", "")).upper(),
                    str(leg.get("matchup", "")),
                    str(leg.get("placed_at", "")),
                )
                if event_key not in events_by_leg:
                    events_by_leg[event_key] = find_matching_event(leg)
                event = events_by_leg[event_key]
                if not event:
                    entry.update({"event": None, "state": None})
                    ticket_states.append(None)
                    tracked_legs.append(entry)
                    continue

                players = {}
                if event["state"] in {"in", "post"} and pick_details(leg)["kind"] == "prop":
                    event_key = (str(leg["sport"]).upper(), str(event["event_id"]))
                    if event_key not in players_by_event:
                        players_by_event[event_key] = fetch_event_summary(leg["sport"], event["event_id"])
                    players = players_by_event[event_key]
                    if (
                        str(leg.get("sport", "")).upper() == "NBA"
                        and event["state"] == "in"
                        and event_key not in nba_checked_events
                    ):
                        try:
                            players.update(fetch_nba_live_players(event))
                        except Exception as exc:
                            entry["nba_feed_warning"] = str(exc)[:160]
                        nba_checked_events.add(event_key)
                    if (
                        str(leg.get("sport", "")).upper() == "NBA"
                        and event["state"] == "post"
                        and _norm(leg.get("player")) not in players
                        and player_is_on_event_roster(
                            leg["sport"], event, leg.get("player", "")
                        )
                    ):
                        players.setdefault("__confirmed_dnp__", set()).add(
                            _norm(leg.get("player"))
                        )
                state = grade_leg(leg, event, players)
                if state.get("current") is not None:
                    entry.pop("nba_feed_warning", None)
                entry.update({"event": event, "state": state})
                ticket_states.append(state.get("result"))
            except Exception as exc:
                entry.update({"event": None, "state": None, "error": str(exc)[:160]})
                ticket_states.append(None)
            tracked_legs.append(entry)

        if not ticket_states or not all(
            result in {"WON", "LOST", "PUSH", "VOID"} for result in ticket_states
        ):
            continue

        if "LOST" in ticket_states:
            ticket_result = "LOST"
        elif all(result == "VOID" for result in ticket_states):
            ticket_result = "VOID"
        elif all(result in {"PUSH", "VOID"} for result in ticket_states):
            ticket_result = "PUSH"
        else:
            ticket_result = "WON"

        try:
            settle_parlay_ticket(
                ticket["ticket_id"],
                ticket_result,
                None,
                ticket_states,
                db_path=database,
            )
        except ValueError as exc:
            if "already been settled" not in str(exc):
                raise
        settled_tickets.append({"ticket_id": ticket["ticket_id"], "result": ticket_result})

    return {"legs": tracked_legs, "settled": settled_tickets}
