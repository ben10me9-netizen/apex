import csv
import io
try:
    import requests
except ImportError:
    requests = None
from datetime import datetime
from zoneinfo import ZoneInfo

SPORT_ENDPOINTS = {
    "NBA": {
        "scoreboard": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
        "team_stats": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/statistics",
        "roster": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/teams/{team_id}/roster",
        "gamelog": "https://site.web.api.espn.com/apis/common/v3/sports/basketball/nba/athletes/{athlete_id}/gamelog",
        "injuries": "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries",
        "base_total": 225.0,
        "std_dev": 12.5,
        "home_adv": 2.4,
    },
    "NFL": {
        "scoreboard": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
        "team_stats": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team_id}/statistics",
        "roster": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/teams/{team_id}/roster",
        "gamelog": "https://site.web.api.espn.com/apis/common/v3/sports/football/nfl/athletes/{athlete_id}/gamelog",
        "injuries": "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries",
        "base_total": 45.0,
        "std_dev": 13.5,
        "home_adv": 2.0,
    },
    "NHL": {
        "scoreboard": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard",
        "team_stats": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams/{team_id}/statistics",
        "roster": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams/{team_id}/roster",
        "gamelog": "https://site.web.api.espn.com/apis/common/v3/sports/hockey/nhl/athletes/{athlete_id}/gamelog",
        "injuries": "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries",
        "base_total": 6.1,
        "std_dev": 1.65,
        "home_adv": 0.25,
    },
    "CBB": {
        "scoreboard": "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/scoreboard?groups=50&limit=300",
        "team_stats": "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/teams/{team_id}/statistics",
        "roster": "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/teams/{team_id}/roster",
        "gamelog": "https://site.web.api.espn.com/apis/common/v3/sports/basketball/mens-college-basketball/athletes/{athlete_id}/gamelog",
        "injuries": "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball/injuries",
        "base_total": 144.0,
        "std_dev": 11.2,
        "home_adv": 3.4,
    },
    "CFB": {
        "scoreboard": "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard?groups=80&limit=200",
        "team_stats": "https://site.api.espn.com/apis/site/v2/sports/football/college-football/teams/{team_id}/statistics",
        "roster": None,
        "gamelog": None,
        "injuries": "https://site.api.espn.com/apis/site/v2/sports/football/college-football/injuries",
        "base_total": 52.0,
        "std_dev": 14.5,
        "home_adv": 3.0,
    },
}

TEAM_PROFILE_CACHE = {}
TORVIK_CACHE = {"date": None, "data": {}}

CBB_ALIASES = {
    "uconn": "connecticut",
    "ole miss": "mississippi",
    "pitt": "pittsburgh",
    "nc state": "n.c. state",
    "umass": "massachusetts",
    "miami hurricanes": "miami fl",
    "miami (oh)": "miami oh",
    "loyola chicago": "loyola chicago",
    "st. john's": "st. john's",
    "saint mary's": "saint mary's",
    "ucf": "ucf",
    "usc": "usc",
    "ucla": "ucla",
    "lsu": "lsu",
    "tcu": "tcu",
    "smu": "smu",
    "byu": "byu",
    "unlv": "unlv",
    "vcu": "vcu",
}

def parse_american_odds(val):
    """Safely parses American odds (-450, +135, EVEN) into integer American & Decimal odds."""
    if val is None:
        return None, None
    try:
        s = str(val).strip().upper()
        if s == "EVEN":
            am = 100
        else:
            am = int(float(s))
        if am == 0:
            return None, None
        dec = (1.0 + am / 100.0) if am > 0 else (1.0 + 100.0 / abs(am))
        return am, round(dec, 3)
    except Exception:
        return None, None

def load_barttorvik_cbb():
    """Downloads free daily opponent-adjusted efficiency (ADJOE, ADJDE, ADJT, Barthag) for all 360+ CBB teams."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    if TORVIK_CACHE["date"] == today_str and TORVIK_CACHE["data"]:
        return TORVIK_CACHE["data"]

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    season_year = datetime.now().year + 1 if datetime.now().month >= 10 else datetime.now().year
    ratings = {}

    for yr in [season_year, season_year - 1]:
        url = f"https://barttorvik.com/{yr}_team_results.csv"
        try:
            res = requests.get(url, headers=headers, timeout=12)
            if res.status_code == 200 and len(res.text) > 2000:
                reader = csv.reader(io.StringIO(res.text))
                header = next(reader, [])
                for row in reader:
                    if len(row) < 10:
                        continue
                    # Support both header-named and positional Torvik CSV formats
                    team_name = row[1].strip().lower()
                    try:
                        adjoe = float(row[4])
                        adjde = float(row[6])
                        barthag = float(row[8])
                        adjt = float(row[-1]) if 55.0 <= float(row[-1]) <= 85.0 else 68.0
                        ratings[team_name] = {
                            "rank": row[0],
                            "adjoe": adjoe,
                            "adjde": adjde,
                            "barthag": barthag,
                            "adjt": adjt,
                        }
                    except Exception:
                        continue
                if ratings:
                    TORVIK_CACHE["date"] = today_str
                    TORVIK_CACHE["data"] = ratings
                    return ratings
        except Exception:
            continue
    return ratings

def match_torvik_team(espn_display_name, torvik_map):
    """Matches ESPN full school+mascot name (e.g. 'Duke Blue Devils') to BartTorvik school name ('duke')."""
    if not torvik_map:
        return None
    low = espn_display_name.lower().strip()
    for alias_k, alias_v in CBB_ALIASES.items():
        if alias_k in low and alias_v in torvik_map:
            return torvik_map[alias_v]

    words = low.split()
    # Try stripping 1, 2, or 3 mascot words from the end
    for cut in range(1, min(4, len(words))):
        candidate = " ".join(words[:-cut]).replace("state", "st.").strip()
        raw_cand = " ".join(words[:-cut]).strip()
        if raw_cand in torvik_map:
            return torvik_map[raw_cand]
        if candidate in torvik_map:
            return torvik_map[candidate]
    return None

def fetch_all_games(sport):
    """Pulls strictly TODAY's games for daily sports (NBA, NHL, CBB) with exact favorite spread alignment."""
    cfg = SPORT_ENDPOINTS[sport]
    url = cfg["scoreboard"]
    if sport in ["NBA", "NHL", "CBB"]:
        today_str = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d")
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}dates={today_str}"

    try:
        data = requests.get(url, timeout=15).json()
        raw_events = data.get("events", [])

        # For NFL, ESPN's default scoreboard stays on the previous week's finished games
        # until mid-week rollover. Advance to the single upcoming week and exclude Final games.
        if sport == "NFL":
            active_events = [
                ev for ev in raw_events
                if ev.get("status", {}).get("type", {}).get("state", "pre") != "post"
            ]
            if not active_events:
                st = int((data.get("season") or {}).get("type") or 2)
                wk = int((data.get("week") or {}).get("number") or 1)
                candidates = [(st, wk + 1)]
                if st == 1 and wk >= 3:
                    candidates.append((2, 1))
                elif st == 2 and wk >= 18:
                    candidates.append((3, 1))
                for cand_st, cand_wk in candidates:
                    sep = "&" if "?" in url else "?"
                    next_data = requests.get(
                        f"{url}{sep}seasontype={cand_st}&week={cand_wk}",
                        timeout=15,
                    ).json()
                    next_active = [
                        ev for ev in next_data.get("events", [])
                        if ev.get("status", {}).get("type", {}).get("state", "pre") != "post"
                    ]
                    if next_active:
                        active_events = next_active
                        break
            raw_events = active_events

        games = []
        for ev in raw_events:
            comp = ev.get("competitions", [{}])[0]
            competitors = comp.get("competitors", [])
            if len(competitors) < 2:
                continue
            home = next((c for c in competitors if c.get("homeAway") == "home"), competitors[0])
            away = next((c for c in competitors if c.get("homeAway") == "away"), competitors[1])

            odds_list = comp.get("odds", [])
            book = odds_list[0] if odds_list else {}
            h_odds_obj = book.get("homeTeamOdds", {})
            a_odds_obj = book.get("awayTeamOdds", {})

            h_ml_am, h_ml_dec = parse_american_odds(h_odds_obj.get("moneyLine"))
            a_ml_am, a_ml_dec = parse_american_odds(a_odds_obj.get("moneyLine"))
            h_sp_am, _ = parse_american_odds(h_odds_obj.get("spreadOdds"))
            a_sp_am, _ = parse_american_odds(a_odds_obj.get("spreadOdds"))

            # Align spread strictly to the HOME team (negative = home favored, positive = away favored)
            raw_spread = float(book["spread"]) if book.get("spread") is not None else None
            home_spread = None
            if raw_spread is not None:
                abs_sp = abs(raw_spread)
                if a_odds_obj.get("favorite") is True:
                    home_spread = abs_sp
                elif h_odds_obj.get("favorite") is True:
                    home_spread = -abs_sp
                else:
                    home_spread = raw_spread

            games.append({
                "sport": sport,
                "event_id": ev.get("id"),
                "state": ev.get("status", {}).get("type", {}).get("state", "pre"),
                "start_time": ev.get("status", {}).get("type", {}).get("shortDetail", ""),
                "home_id": home["team"]["id"],
                "home_name": home["team"]["displayName"],
                "home_abbr": home["team"].get("abbreviation", ""),
                "home_record": home.get("records", [{}])[0].get("summary", "0-0"),
                "away_id": away["team"]["id"],
                "away_name": away["team"]["displayName"],
                "away_abbr": away["team"].get("abbreviation", ""),
                "away_record": away.get("records", [{}])[0].get("summary", "0-0"),
                "provider": book.get("provider", {}).get("name", "DraftKings"),
                "spread": home_spread,
                "over_under": float(book["overUnder"]) if book.get("overUnder") is not None else None,
                "home_ml": h_ml_am,
                "home_ml_dec": h_ml_dec,
                "away_ml": a_ml_am,
                "away_ml_dec": a_ml_dec,
                "home_spread_odds": h_sp_am,
                "away_spread_odds": a_sp_am,
            })
        return games
    except Exception:
        return []

def get_deep_team_profile(sport, team_id, team_name=""):
    """Extracts shooting %, FT%, turnovers, rebounds, yards/play, PP%/PK% + BartTorvik CBB ratings."""
    cache_key = f"{sport}_{team_id}"
    if cache_key in TEAM_PROFILE_CACHE:
        return TEAM_PROFILE_CACHE[cache_key]

    cfg = SPORT_ENDPOINTS[sport]
    url = cfg["team_stats"].format(team_id=team_id)
    profile = {}

    try:
        data = requests.get(url, timeout=10).json()
        categories = data.get("results", {}).get("stats", {}).get("categories", [])
        for cat in categories:
            for stat in cat.get("stats", []):
                name = stat.get("name")
                val = stat.get("value")
                if name and val is not None:
                    profile[name] = float(val)
    except Exception:
        pass

    base_url = url.replace("/statistics", "")
    try:
        tdata = requests.get(base_url, timeout=8).json()
        items = tdata.get("team", {}).get("record", {}).get("items", [])
        if items:
            for s in items[0].get("stats", []):
                if "name" in s and "value" in s:
                    profile[s["name"]] = float(s["value"])
    except Exception:
        pass

    if sport == "CBB" and team_name:
        torvik = load_barttorvik_cbb()
        t_match = match_torvik_team(team_name, torvik)
        if t_match:
            profile["torvik_rank"] = t_match["rank"]
            profile["adjoe"] = t_match["adjoe"]
            profile["adjde"] = t_match["adjde"]
            profile["barthag"] = t_match["barthag"]
            profile["adjt"] = t_match["adjt"]

    TEAM_PROFILE_CACHE[cache_key] = profile
    return profile

def format_team_factors(sport, team_name, p):
    if not p:
        return f"{team_name}: Standard league baseline"

    if sport in ["NBA", "CBB"]:
        ppg = p.get("avgPointsFor", p.get("avgPoints", 0))
        papg = p.get("avgPointsAgainst", 0)
        fg = p.get("fieldGoalPct", 0)
        tp = p.get("threePointFieldGoalPct", p.get("threePointPct", 0))
        ft = p.get("freeThrowPct", 0)
        reb = p.get("avgRebounds", 0)
        tov = p.get("avgTurnovers", 0)
        torvik_str = ""
        if "adjoe" in p:
            torvik_str = f" | T-Rank #{p['torvik_rank']} (AdjO {p['adjoe']:.1f}, AdjD {p['adjde']:.1f}, Tempo {p['adjt']:.1f})"
        return (
            f"{team_name}: {ppg:.1f} PPG / {papg:.1f} Opp PPG | "
            f"FG {fg:.1f}%, 3P {tp:.1f}%, FT {ft:.1f}% | REB {reb:.1f}, TOV {tov:.1f}{torvik_str}"
        )
    elif sport in ["NFL", "CFB"]:
        ppg = p.get("avgPointsFor", 0)
        papg = p.get("avgPointsAgainst", 0)
        pass_yds = p.get("netPassingYardsPerGame", p.get("passingYardsPerGame", 0))
        rush_yds = p.get("rushingYardsPerGame", 0)
        ypp = p.get("yardsPerPlay", 0)
        third_dn = p.get("thirdDownConvPct", 0)
        tov = p.get("turnovers", 0)
        return (
            f"{team_name}: {ppg:.1f} PPG / {papg:.1f} Opp PPG | "
            f"Pass {pass_yds:.1f} YPG, Rush {rush_yds:.1f} YPG ({ypp:.2f} Yds/Play) | "
            f"3rd Down {third_dn:.1f}%, TOV {tov:.0f}"
        )
    elif sport == "NHL":
        gf = p.get("avgPointsFor", p.get("avgGoals", 0))
        ga = p.get("avgPointsAgainst", 0)
        shots = p.get("avgShots", 0)
        pp = p.get("powerPlayPct", 0)
        pk = p.get("penaltyKillPct", 0)
        sv = p.get("savePct", 0)
        return (
            f"{team_name}: {gf:.2f} GF/G / {ga:.2f} GA/G | "
            f"Shots/G {shots:.1f} | PP {pp:.1f}%, PK {pk:.1f}%, Save% {sv:.3f}"
        )
    return team_name