import requests
import numpy as np
from concurrent.futures import ThreadPoolExecutor

HISTORY_CACHE = {}

SPORT_PATHS = {
    "NBA": "basketball/nba",
    "NFL": "football/nfl",
    "NHL": "hockey/nhl",
    "CBB": "basketball/mens-college-basketball",
    "CFB": "football/college-football",
}

def _fetch_boxscore_stats(sport_path, event_id, team_id):
    """Pulls real box-score shooting (FG%, 3P%, FT%), turnovers, rebounds & opponent defense quality for one past game."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/{sport_path}/summary?event={event_id}"
    try:
        data = requests.get(url, timeout=8).json()
        teams_box = data.get("boxscore", {}).get("teams", [])
        my_stats = {}
        opp_stats = {}
        for tb in teams_box:
            tid = str(tb.get("team", {}).get("id", ""))
            parsed = {}
            for s in tb.get("statistics", []):
                parsed[s.get("name", "")] = s.get("displayValue", "")
            if tid == str(team_id):
                my_stats = parsed
            else:
                opp_stats = parsed
        return my_stats, opp_stats
    except Exception:
        return {}, {}

def _parse_pct(val_str):
    try:
        return float(str(val_str).replace("%", "").strip())
    except Exception:
        return None

def _parse_num(val_str):
    try:
        return float(str(val_str).strip())
    except Exception:
        return None

def analyze_team_recent_games(sport, team_id, team_name):
    """
    Analyzes a team's actual past completed games:
    - Last 5 & Last 10 game averages (Points For/Against, FG%, 3P%, FT%, Turnovers, Rebounds)
    - Performance split vs. Strong Defenses vs. Weak Defenses
    - Filters out non-D1 exhibition blowouts in CBB
    """
    cache_key = f"{sport}_{team_id}"
    if cache_key in HISTORY_CACHE:
        return HISTORY_CACHE[cache_key]

    path = SPORT_PATHS[sport]
    sched_url = f"https://site.api.espn.com/apis/site/v2/sports/{path}/teams/{team_id}/schedule"
    completed_games = []

    try:
        data = requests.get(sched_url, timeout=10).json()
        for ev in data.get("events", []):
            comp = ev.get("competitions", [{}])[0]
            state = comp.get("status", {}).get("type", {}).get("state", "")
            if state != "post":
                continue
            competitors = comp.get("competitors", [])
            if len(competitors) < 2:
                continue

            me = next((c for c in competitors if str(c.get("team", {}).get("id")) == str(team_id)), None)
            opp = next((c for c in competitors if str(c.get("team", {}).get("id")) != str(team_id)), None)
            if not me or not opp:
                continue

            my_score = float(me.get("score", {}).get("value", 0) if isinstance(me.get("score"), dict) else me.get("score", 0))
            opp_score = float(opp.get("score", {}).get("value", 0) if isinstance(opp.get("score"), dict) else opp.get("score", 0))
            opp_name = opp.get("team", {}).get("displayName", "Opponent")

            # Flag non-D1 cupcake games in CBB (usually missing conference/rank or 35+ pt blowout)
            is_cupcake = (sport == "CBB" and (my_score - opp_score) >= 32 and opp_score < 58)

            completed_games.append({
                "event_id": ev.get("id"),
                "opp_name": opp_name,
                "my_score": my_score,
                "opp_score": opp_score,
                "won": my_score > opp_score,
                "is_cupcake": is_cupcake,
            })
    except Exception:
        pass

    recent = completed_games[-8:]  # Last 8 completed games
    if not recent:
        res = {"games_analyzed": 0, "summary": f"{team_name}: Early-season opener (no completed game logs yet)"}
        HISTORY_CACHE[cache_key] = res
        return res

    # Pull box scores for up to last 5 games in parallel
    last5 = recent[-5:]
    with ThreadPoolExecutor(max_workers=5) as pool:
        boxes = list(pool.map(lambda g: _fetch_boxscore_stats(path, g["event_id"], team_id), last5))

    fg_list, tp_list, ft_list, tov_list, reb_list = [], [], [], [], []
    vs_strong_def_pts = []
    vs_weak_def_pts = []

    strong_def_cutoff = 68.0 if sport == "CBB" else (110.0 if sport == "NBA" else (21.0 if sport in ["NFL", "CFB"] else 2.7))

    for g, (my_b, opp_b) in zip(last5, boxes):
        # Discount cupcake stats by 12% so D2/D3 blowouts don't inflate projections
        adj_pts = g["my_score"] * (0.88 if g["is_cupcake"] else 1.0)
        opp_fg = _parse_pct(opp_b.get("fieldGoalPct", ""))

        if (opp_fg is not None and opp_fg < 42.0) or g["opp_score"] <= strong_def_cutoff:
            vs_strong_def_pts.append(adj_pts)
        else:
            vs_weak_def_pts.append(adj_pts)

        fg = _parse_pct(my_b.get("fieldGoalPct", ""))
        tp = _parse_pct(my_b.get("threePointFieldGoalPct", ""))
        ft = _parse_pct(my_b.get("freeThrowPct", ""))
        tov = _parse_num(my_b.get("turnovers", my_b.get("totalTurnovers", "")))
        reb = _parse_num(my_b.get("totalRebounds", ""))

        if fg is not None:
            fg_list.append(fg)
        if tp is not None:
            tp_list.append(tp)
        if ft is not None:
            ft_list.append(ft)
        if tov is not None:
            tov_list.append(tov)
        if reb is not None:
            reb_list.append(reb)

    # Weight real D1 games higher than cupcake blowouts
    d1_games = [g for g in recent if not g["is_cupcake"]] or recent
    adj_pf = float(np.mean([g["my_score"] * (0.88 if g["is_cupcake"] else 1.0) for g in d1_games]))
    adj_pa = float(np.mean([g["opp_score"] for g in d1_games]))
    record_recent = f"{sum(1 for g in recent if g['won'])}-{sum(1 for g in recent if not g['won'])}"

    fg_avg = np.mean(fg_list) if fg_list else 0.0
    tp_avg = np.mean(tp_list) if tp_list else 0.0
    ft_avg = np.mean(ft_list) if ft_list else 0.0
    tov_avg = np.mean(tov_list) if tov_list else 0.0
    reb_avg = np.mean(reb_list) if reb_list else 0.0

    strong_str = f"{np.mean(vs_strong_def_pts):.1f} PPG" if vs_strong_def_pts else "N/A"
    weak_str = f"{np.mean(vs_weak_def_pts):.1f} PPG" if vs_weak_def_pts else "N/A"

    summary = (
        f"{team_name} (L{len(recent)}: {record_recent}, Adj {adj_pf:.1f} PF / {adj_pa:.1f} PA) | "
        f"L5 Splits: FG {fg_avg:.1f}%, 3P {tp_avg:.1f}%, FT {ft_avg:.1f}%, TOV {tov_avg:.1f}, REB {reb_avg:.1f} | "
        f"Vs Top Def: {strong_str} | Vs Weak Def: {weak_str}"
    )

    result = {
        "games_analyzed": len(recent),
        "adj_pf": adj_pf,
        "adj_pa": adj_pa,
        "fg_pct": fg_avg,
        "tp_pct": tp_avg,
        "ft_pct": ft_avg,
        "tov": tov_avg,
        "reb": reb_avg,
        "vs_strong_def": strong_str,
        "vs_weak_def": weak_str,
        "summary": summary,
    }
    HISTORY_CACHE[cache_key] = result
    return result