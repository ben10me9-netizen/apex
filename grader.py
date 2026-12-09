"""Historical pick grader for the personal sports analysis project.

Uses ESPN's public scoreboard endpoint (no API key required) and grades
moneyline, spread, and game-total picks from picks_history.csv.
Unsupported/malformed rows are preserved and left ungraded.
"""
from __future__ import annotations

import csv
import math
import os
import re
import shutil
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

try:
    import requests
    SESSION = requests.Session()
    SESSION.headers.update({"User-Agent": "PersonalSportsPickGrader/1.0"})
except ImportError:
    requests = None
    SESSION = None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
CSV_PATH = Path(os.getenv("PICKS_HISTORY_PATH", "picks_history.csv"))

SPORT_PATHS = {
    "NBA": "basketball/nba",
    "NFL": "football/nfl",
    "NHL": "hockey/nhl",
    "CBB": "basketball/mens-college-basketball",
    "CFB": "football/college-football",
}

FIELDNAMES = [
    "Timestamp", "Sport", "Matchup", "Pick", "Odds", "Blended_Prob%",
    "Edge%", "Stake%", "Result", "Profit%", "CLV%",
]


def _clean(value: object) -> str:
    return str(value or "").strip()


def _number(value: object) -> Optional[float]:
    text = _clean(value).replace("%", "").replace(",", "")
    if not text:
        return None
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _team_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.casefold())


def _same_team(pick_team: str, official_team: str) -> bool:
    a, b = _team_key(pick_team), _team_key(official_team)
    if not a or not b:
        return False
    if a == b:
        return True
    aliases = {
        "laclippers": "losangelesclippers",
        "nyknicks": "newyorkknicks",
        "gswarriors": "goldenstatewarriors",
        "okcthunder": "oklahomacitythunder",
        "sa spurs": "sanantoniospurs",
        "utahjazz": "utahjazz",
    }
    return aliases.get(a, a) == aliases.get(b, b)


def american_to_decimal(odds: float) -> float:
    if odds > 0:
        return 1.0 + odds / 100.0
    if odds < 0:
        return 1.0 + 100.0 / abs(odds)
    raise ValueError("American odds cannot be zero")


def fetch_scores_for_date(sport: str, date_yyyymmdd: str) -> Dict[str, dict]:
    """Return completed ESPN events indexed by normalized away/home matchup."""
    path = SPORT_PATHS[sport]
    url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard"
    response = SESSION.get(url, params={"dates": date_yyyymmdd, "limit": 500}, timeout=20)
    response.raise_for_status()
    payload = response.json()
    events = {}
    for event in payload.get("events", []):
        comp = (event.get("competitions") or [{}])[0]
        competitors = comp.get("competitors", [])
        if len(competitors) < 2:
            continue
        home = next((c for c in competitors if c.get("homeAway") == "home"), None)
        away = next((c for c in competitors if c.get("homeAway") == "away"), None)
        if not home or not away:
            continue
        state = (event.get("status", {}).get("type", {}).get("state") or "").lower()
        if state != "post":
            continue
        try:
            h_score = float(home.get("score"))
            a_score = float(away.get("score"))
        except (TypeError, ValueError):
            continue
        h_name = home.get("team", {}).get("displayName", "")
        a_name = away.get("team", {}).get("displayName", "")
        key = (_team_key(a_name), _team_key(h_name))
        events[key] = {
            "home": h_name, "away": a_name,
            "home_score": h_score, "away_score": a_score,
            "total": h_score + a_score,
        }
    return events


def _parse_matchup(matchup: str) -> Optional[Tuple[str, str]]:
    if " @ " in matchup:
        away, home = matchup.split(" @ ", 1)
        return away.strip(), home.strip()
    if " vs " in matchup:
        away, home = matchup.split(" vs ", 1)
        return away.strip(), home.strip()
    return None


def _find_event(row: dict, score_cache: dict) -> Optional[dict]:
    sport = _clean(row.get("Sport")).upper()
    if sport not in SPORT_PATHS:
        return None
    matchup = _parse_matchup(_clean(row.get("Matchup")))
    if not matchup:
        return None
    away, home = matchup
    date_text = _clean(row.get("Timestamp"))[:10]
    try:
        date_obj = datetime.strptime(date_text, "%Y-%m-%d")
    except ValueError:
        return None
    # ESPN date parameter is the event's calendar date. Also check adjacent dates
    # because some events are listed under a neighboring US timezone date.
    from datetime import timedelta
    for offset in (0, -1, 1):
        d = (date_obj + timedelta(days=offset)).strftime("%Y%m%d")
        cache_key = (sport, d)
        if cache_key not in score_cache:
            try:
                score_cache[cache_key] = fetch_scores_for_date(sport, d)
            except requests.RequestException as exc:
                print(f"Warning: ESPN request failed for {sport} {d}: {exc}")
                score_cache[cache_key] = {}
            except (ValueError, KeyError) as exc:
                print(f"Warning: ESPN response could not be read for {sport} {d}: {exc}")
                score_cache[cache_key] = {}
        for event in score_cache[cache_key].values():
            if _same_team(away, event["away"]) and _same_team(home, event["home"]):
                return event
    return None


def grade_pick(pick: str, odds_value: float, stake_pct: float,
               home_name: str, away_name: str,
               home_score: float, away_score: float) -> Tuple[str, float]:
    """Grade supported single-game ML, spread and total picks."""
    text = _clean(pick)
    result = "PENDING"

    total_match = re.match(r"^(OVER|UNDER)\s+(-?\d+(?:\.\d+)?)$", text, re.I)
    if total_match:
        side, line_text = total_match.groups()
        line = float(line_text)
        total = home_score + away_score
        if total == line:
            result = "PUSH"
        elif side.upper() == "OVER":
            result = "WON" if total > line else "LOST"
        else:
            result = "WON" if total < line else "LOST"
    elif text.upper().endswith(" ML"):
        team = text[:-3].strip()
        if _same_team(team, home_name):
            result = "WON" if home_score > away_score else "LOST"
        elif _same_team(team, away_name):
            result = "WON" if away_score > home_score else "LOST"
    else:
        spread_match = re.match(r"^(.+?)\s+([+-]\d+(?:\.\d+)?)$", text)
        if spread_match:
            team, spread_text = spread_match.groups()
            spread = float(spread_text)
            if _same_team(team, home_name):
                margin = home_score + spread - away_score
            elif _same_team(team, away_name):
                margin = away_score + spread - home_score
            else:
                margin = None
            if margin is not None:
                result = "WON" if margin > 0 else ("LOST" if margin < 0 else "PUSH")

    if result == "WON":
        profit = stake_pct * (american_to_decimal(odds_value) - 1.0)
    elif result == "LOST":
        profit = -stake_pct
    else:
        profit = 0.0
    return result, round(profit, 2)


def _is_valid_single_pick(row: dict) -> bool:
    # Reject malformed CSV rows (including the old unquoted parlay row) safely.
    return bool(
        _clean(row.get("Sport")).upper() in SPORT_PATHS
        and _parse_matchup(_clean(row.get("Matchup")))
        and _clean(row.get("Pick"))
        and _number(row.get("Odds")) not in (None, 0)
        and _number(row.get("Stake%")) is not None
    )


def calculate_probability_scores(rows: Iterable[dict]) -> dict:
    scored = []
    for row in rows:
        result = _clean(row.get("Result")).upper()
        if result not in {"WON", "LOST"}:
            continue
        probability_text = _clean(row.get("Blended_Prob%"))
        probability = _number(probability_text)
        if probability is None:
            continue
        if "%" in probability_text or probability > 1.0:
            probability /= 100.0
        if not 0.0 <= probability <= 1.0:
            continue
        scored.append((probability, 1.0 if result == "WON" else 0.0))

    if not scored:
        return {"count": 0, "brier": None, "log_loss": None, "calibration": []}

    epsilon = 1e-15
    brier = sum((probability - outcome) ** 2 for probability, outcome in scored) / len(scored)
    log_loss = sum(
        -(
            outcome * math.log(max(epsilon, probability))
            + (1.0 - outcome) * math.log(max(epsilon, 1.0 - probability))
        )
        for probability, outcome in scored
    ) / len(scored)
    calibration = []
    for lower in range(0, 100, 10):
        upper = lower + 10
        bucket = [
            (probability, outcome)
            for probability, outcome in scored
            if lower / 100.0 <= probability < upper / 100.0
            or (upper == 100 and probability == 1.0)
        ]
        if bucket:
            calibration.append(
                {
                    "range": f"{lower}-{upper}%",
                    "count": len(bucket),
                    "predicted": sum(probability for probability, _ in bucket) / len(bucket),
                    "actual": sum(outcome for _, outcome in bucket) / len(bucket),
                }
            )
    return {
        "count": len(scored),
        "brier": brier,
        "log_loss": log_loss,
        "calibration": calibration,
    }


def _write_csv_safely(rows: list[dict], fieldnames: list[str]) -> Path:
    path = CSV_PATH
    backup = path.with_name(path.stem + ".before_grader_backup" + path.suffix)
    if not backup.exists():
        shutil.copy2(path, backup)
    fd, temp_name = tempfile.mkstemp(prefix=path.stem + "_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: row.get(key, "") for key in fieldnames})
        os.replace(temp_name, path)
    except Exception:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise
    return backup


def run_grader() -> None:
    if not CSV_PATH.exists():
        print(f"No {CSV_PATH} found. Run the pick scanner first.")
        return

    with CSV_PATH.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        original_fields = reader.fieldnames or []
        rows = list(reader)

    if not rows:
        print("Pick history is empty; nothing to grade.")
        return

    # Keep the existing columns and add CLV% only if it is absent. This first
    # reliability pass deliberately does not invent closing-line values.
    fieldnames = list(original_fields)
    for name in FIELDNAMES:
        if name not in fieldnames:
            fieldnames.append(name)

    score_cache: dict = {}
    newly_graded = 0
    skipped = 0
    for row in rows:
        # The old logger wrote one parlay containing commas without CSV quotes.
        # DictReader puts overflow cells under the None key. Preserve that full
        # text in the Pick cell and mark it unsupported instead of silently
        # dropping the overflow or accidentally grading it as a single.
        overflow = row.pop(None, None)
        if overflow:
            pieces = [row.get(name, "") for name in original_fields[3:]] + list(overflow)
            row["Pick"] = "UNSUPPORTED LEGACY PARLAY / RAW ROW: " + ",".join(
                _clean(piece) for piece in pieces if _clean(piece)
            )
            for name in ("Odds", "Blended_Prob%", "Edge%", "Stake%"):
                row[name] = ""
        row.setdefault("Result", "PENDING")
        row.setdefault("Profit%", "0.0")
        row.setdefault("CLV%", "")
        if _clean(row.get("Result")).upper() != "PENDING":
            continue
        if not _is_valid_single_pick(row):
            skipped += 1
            continue
        event = _find_event(row, score_cache)
        if not event:
            continue
        odds_value = _number(row.get("Odds"))
        stake_value = _number(row.get("Stake%"))
        if odds_value is None or stake_value is None:
            skipped += 1
            continue
        result, profit = grade_pick(
            _clean(row.get("Pick")), odds_value, stake_value,
            event["home"], event["away"], event["home_score"], event["away_score"],
        )
        if result != "PENDING":
            row["Result"] = result
            row["Profit%"] = f"{profit:+.2f}%"
            newly_graded += 1

    backup = _write_csv_safely(rows, fieldnames)
    counts = Counter(_clean(r.get("Result")).upper() for r in rows)
    settled = counts["WON"] + counts["LOST"]
    profit_total = sum(_number(r.get("Profit%")) or 0.0 for r in rows
                       if _clean(r.get("Result")).upper() in {"WON", "LOST"})
    win_rate = (counts["WON"] / settled * 100.0) if settled else 0.0
    probability_scores = calculate_probability_scores(rows)
    if probability_scores["count"]:
        probability_summary = (
            f"Probability scores on settled picks: Brier {probability_scores['brier']:.4f}, "
            f"log loss {probability_scores['log_loss']:.4f} "
            f"(n={probability_scores['count']})\n"
        )
        calibration_summary = "Calibration bins (predicted/actual; n): " + "; ".join(
            f"{item['range']} {item['predicted'] * 100:.1f}%/{item['actual'] * 100:.1f}% "
            f"(n={item['count']})"
            for item in probability_scores["calibration"]
        ) + "\n"
    else:
        probability_summary = "Probability scores: unavailable (no settled picks with recorded probabilities)\n"
        calibration_summary = ""
    summary = (
        "SPORTS PICK GRADING REPORT\n"
        f"Newly graded: {newly_graded}\n"
        f"Record: {counts['WON']}W - {counts['LOST']}L - {counts['PUSH']}P\n"
        f"Win rate (excluding pushes): {win_rate:.1f}%\n"
        f"{probability_summary}"
        f"{calibration_summary}"
        f"Net profit (stake units): {profit_total:+.2f}%\n"
        f"Still pending: {counts['PENDING']}\n"
        f"Rows skipped as unsupported/malformed: {skipped}\n"
        f"Backup saved: {backup.name}"
    )
    print(summary)

    if newly_graded and BOT_TOKEN and CHAT_ID:
        try:
            response = SESSION.post(
                f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                json={"chat_id": CHAT_ID, "text": summary}, timeout=15,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            print(f"Telegram notification failed (grading was saved): {exc}")


if __name__ == "__main__":
    run_grader()
