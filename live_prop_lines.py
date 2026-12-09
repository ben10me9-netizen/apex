import os
import json
import time
from datetime import datetime
try:
    import requests
except ImportError:
    requests = None
try:
    from dotenv import load_dotenv
    load_dotenv(override=True)
except ImportError:
    pass

SNAPSHOT_FILE = "fanduel_snapshot.json"
SNAPSHOT_TTL = 86400  # 24 hours — fresh threshold
SNAPSHOT_MAX_AGE = 86400 * 7  # 7 days — max age before discarding saved lines

SPORT_KEY_MAP = {
    "NBA": "basketball_nba",
    "NHL": "icehockey_nhl",
    "NFL": "americanfootball_nfl",
}

ALT_MARKET_TO_LABEL = {
    "player_points_alternate": "Points",
    "player_rebounds_alternate": "Rebounds",
    "player_assists_alternate": "Assists",
    "player_threes_alternate": "3-Pointers Made",
    "player_points_rebounds_assists_alternate": "PRA",
    "player_points_rebounds_alternate": "PR",
    "player_points_assists_alternate": "PA",
    "player_rebounds_assists_alternate": "RA",
    "player_shots_on_goal_alternate": "Shots on Goal",
    "player_goals_alternate": "Goals",
    "player_pass_yds_alternate": "Passing Yards",
    "player_passing_yds_alternate": "Passing Yards",
    "player_rush_yds_alternate": "Rushing Yards",
    "player_rushing_yds_alternate": "Rushing Yards",
    "player_reception_yds_alternate": "Receiving Yards",
    "player_receiving_yds_alternate": "Receiving Yards",
    "player_receptions_alternate": "Receptions",
    "player_pass_attempts_alternate": "Pass Attempts",
    "player_pass_completions_alternate": "Pass Completions",
    "player_pass_interceptions_alternate": "Passing Interceptions",
    "player_pass_tds_alternate": "Passing TDs",
    "player_pass_rush_yds_alternate": "Pass + Rush Yards",
    "player_rush_attempts_alternate": "Rush Attempts",
    "player_rush_tds_alternate": "Rushing TDs",
    "player_reception_tds_alternate": "Receiving TDs",
    "player_pass_rush_reception_yds_alternate": "Pass + Rush + Receiving Yards",
    "player_pass_longest_completion_alternate": "Longest Pass Completion",
    "player_rush_longest_alternate": "Longest Rush",
    "player_reception_longest_alternate": "Longest Reception",
}

MAIN_MARKET_TO_LABEL = {
    "player_points": "Points",
    "player_rebounds": "Rebounds",
    "player_assists": "Assists",
    "player_threes": "3-Pointers Made",
    "player_points_rebounds_assists": "PRA",
    "player_points_rebounds": "PR",
    "player_points_assists": "PA",
    "player_rebounds_assists": "RA",
    "player_shots_on_goal": "Shots on Goal",
    "player_goals": "Goals",
    "player_pass_yds": "Passing Yards",
    "player_passing_yds": "Passing Yards",
    "player_rush_yds": "Rushing Yards",
    "player_rushing_yds": "Rushing Yards",
    "player_reception_yds": "Receiving Yards",
    "player_receiving_yds": "Receiving Yards",
    "player_receptions": "Receptions",
    "player_pass_attempts": "Pass Attempts",
    "player_pass_completions": "Pass Completions",
    "player_pass_interceptions": "Passing Interceptions",
    "player_pass_tds": "Passing TDs",
    "player_pass_rush_yds": "Pass + Rush Yards",
    "player_rush_attempts": "Rush Attempts",
    "player_rush_tds": "Rushing TDs",
    "player_reception_tds": "Receiving TDs",
    "player_pass_rush_reception_yds": "Pass + Rush + Receiving Yards",
    "player_pass_longest_completion": "Longest Pass Completion",
    "player_rush_longest": "Longest Rush",
    "player_reception_longest": "Longest Reception",
}

YES_NO_MARKET_TO_LABEL = {
    "player_anytime_td": "Anytime TD",
}

NFL_ALLOWED_PROP_LABELS = {
    "Passing Yards", "Receiving Yards", "Rushing Yards", "Receptions",
    "Pass + Rush Yards", "Rush Attempts", "Pass Completions", "Pass Attempts",
}


SHARP_BOOKMAKERS = {"pinnacle", "betonlineag", "circa", "lowvig"}


def calculate_sharp_benchmark(retail_over, retail_under, sharp_over=None, sharp_under=None):
    """
    Computes devigged sharp fair probabilities and true market edge vs retail line.
    Uses Power devigging on the sharp bookmaker line (e.g. Pinnacle) as the gold-standard benchmark.
    """
    from probability_utils import devig_two_way_probabilities, american_to_implied_probability
    
    if sharp_over is not None and sharp_under is not None:
        sharp_fair_over, sharp_fair_under = devig_two_way_probabilities(sharp_over, sharp_under, method="power")
        benchmark_name = "Sharp Book (Pinnacle/Circa)"
    elif retail_over is not None and retail_under is not None:
        sharp_fair_over, sharp_fair_under = devig_two_way_probabilities(retail_over, retail_under, method="power")
        benchmark_name = "Power Devigged Consensus"
    else:
        return None

    retail_imp_over = american_to_implied_probability(retail_over) if retail_over else None
    retail_imp_under = american_to_implied_probability(retail_under) if retail_under else None

    over_ev = ((sharp_fair_over * 100.0) - retail_imp_over) if retail_imp_over else None
    under_ev = ((sharp_fair_under * 100.0) - retail_imp_under) if retail_imp_under else None

    return {
        "benchmark": benchmark_name,
        "sharp_fair_over_pct": round(sharp_fair_over * 100.0, 1),
        "sharp_fair_under_pct": round(sharp_fair_under * 100.0, 1),
        "over_ev_pct": round(over_ev, 2) if over_ev is not None else None,
        "under_ev_pct": round(under_ev, 2) if under_ev is not None else None,
    }


def american_to_decimal(am_odds):
    o = float(am_odds)
    if o > 0:
        return round(1.0 + (o / 100.0), 3)
    return round(1.0 + (100.0 / abs(o)), 3)


def _get_odds_api_keys():
    load_dotenv(override=True)
    keys = []

    def add_key_list(value):
        for raw_key in str(value or "").strip().strip("'\"").split(","):
            key = raw_key.strip().strip("'\"")
            if key and "paste" not in key.lower() and key not in keys:
                keys.append(key)

    # Read .env directly as well as os.environ so duplicate ODDS_API_KEY lines
    # are not silently lost to dotenv's last-value-wins behavior. Both the
    # singular and plural names accept comma-separated keys.
    try:
        with open(".env", "r", encoding="utf-8") as env_file:
            for line in env_file:
                name, separator, value = line.partition("=")
                if not separator:
                    continue
                name = name.strip()
                if name.startswith("export "):
                    name = name[7:].strip()
                if name in {"ODDS_API_KEY", "ODDS_API_KEYS"}:
                    add_key_list(value)
    except OSError:
        pass

    # Also support keys supplied by the process environment.
    add_key_list(os.getenv("ODDS_API_KEY", ""))
    add_key_list(os.getenv("ODDS_API_KEYS", ""))
    return keys


def _read_snapshot():
    if not os.path.exists(SNAPSHOT_FILE):
        return {}
    try:
        with open(SNAPSHOT_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _write_snapshot(data):
    try:
        with open(SNAPSHOT_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
    except Exception:
        pass


def _find_snapshot_entry(snap, sport, home_team, away_team):
    exact_key = f"{sport}_{away_team}_{home_team}"
    if exact_key in snap:
        return snap[exact_key]

    home_tok = home_team.split()[-1].lower()
    away_tok = away_team.split()[-1].lower()
    prefix = f"{sport}_".lower()

    for k, val in snap.items():
        if k == "_meta" or not isinstance(val, dict):
            continue
        k_low = k.lower()
        if k_low.startswith(prefix) and home_tok in k_low and away_tok in k_low:
            return val
    return None


def get_fanduel_snapshot_info(sport, home_team, away_team):
    """Return the capture time and freshness of this game's saved FanDuel lines."""
    entry = _find_snapshot_entry(_read_snapshot(), sport, home_team, away_team)
    captured = float(entry.get("ts", 0)) if entry else 0.0
    if captured <= 0:
        return {
            "status": "No snapshot",
            "age_label": "Unavailable",
            "captured_at": "",
            "age_hours": None,
            "fresh": False,
            "source": "FanDuel US feed",
        }

    age_seconds = max(0.0, time.time() - captured)
    age_hours = age_seconds / 3600.0
    if age_seconds < 60:
        age_label = "Just now"
    elif age_seconds < 3600:
        age_label = f"{int(age_seconds // 60)}m ago"
    elif age_hours < 48:
        age_label = f"{age_hours:.1f}h ago"
    else:
        age_label = f"{age_hours / 24.0:.1f}d ago"

    fresh = age_seconds <= SNAPSHOT_TTL
    return {
        "status": "Fresh" if fresh else "Stale",
        "age_label": age_label,
        "captured_at": datetime.fromtimestamp(captured).astimezone().isoformat(timespec="seconds"),
        "age_hours": round(age_hours, 2),
        "fresh": fresh,
        "source": "FanDuel US feed",
    }


def get_fanduel_api_status():
    snap = _read_snapshot()
    meta = snap.get("_meta", {})
    keys = _get_odds_api_keys()
    if not keys:
        return {
            "connected": False,
            "source": "No ODDS_API_KEY in .env",
            "remaining": "0",
            "last_pulled": "Never",
            "last_error": "Add ODDS_API_KEY to .env",
        }
    return {
        "connected": True,
        "source": "Odds API · FanDuel US feed",
        "remaining": meta.get("remaining", "500 Ready"),
        "last_pulled": meta.get("last_pulled", "Not pulled yet"),
        "last_error": meta.get("last_error", ""),
    }


def _fetch_fanduel_event_markets(active_key, sport_key, event_id, markets_csv, main_props, alt_rungs, meta):
    odds_res = requests.get(
        f"https://api.the-odds-api.com/v4/sports/{sport_key}/events/{event_id}/odds",
        params={
            "apiKey": active_key,
            "regions": "us",
            "bookmakers": "fanduel",
            "markets": markets_csv,
            "oddsFormat": "american",
        },
        timeout=15,
    )
    if "x-requests-remaining" in odds_res.headers:
        meta["remaining"] = odds_res.headers["x-requests-remaining"]

    if odds_res.status_code != 200:
        return odds_res.status_code

    for bm in odds_res.json().get("bookmakers", []):
        if bm.get("key") != "fanduel":
            continue
        for mkt in bm.get("markets", []):
            m_key = mkt.get("key", "")
            if m_key in YES_NO_MARKET_TO_LABEL:
                stat_lbl = YES_NO_MARKET_TO_LABEL[m_key]
                for out in mkt.get("outcomes", []):
                    player = out.get("description", "").strip()
                    side = out.get("name", "").lower()
                    price = out.get("price")
                    if not player or price is None:
                        continue
                    pk = f"{player.lower()}||{stat_lbl}"
                    grouped = main_props.setdefault(
                        pk,
                        {
                            "line": 0.5, "book": "FanDuel US feed",
                            "over_odds": -115, "under_odds": -115,
                            "_has_over_odds": False, "_has_under_odds": False,
                        },
                    )
                    if side == "yes":
                        grouped["over_odds"] = int(price)
                        grouped["_has_over_odds"] = True
                    elif side == "no":
                        grouped["under_odds"] = int(price)
                        grouped["_has_under_odds"] = True
            if m_key in MAIN_MARKET_TO_LABEL:
                stat_lbl = MAIN_MARKET_TO_LABEL[m_key]
                grouped = {}
                for out in mkt.get("outcomes", []):
                    player = out.get("description", "").strip()
                    side = out.get("name", "").lower()
                    pt = out.get("point")
                    pr = out.get("price")
                    if not player or pt is None:
                        continue
                    pk = f"{player.lower()}||{stat_lbl}"
                    grouped.setdefault(
                        pk,
                        {
                            "line": float(pt), "book": "FanDuel US feed",
                            "over_odds": -115, "under_odds": -115,
                            "_has_over_odds": False, "_has_under_odds": False,
                        },
                    )
                    if side == "over" and pr is not None:
                        grouped[pk]["over_odds"] = int(pr)
                        grouped[pk]["_has_over_odds"] = True
                    elif side == "under" and pr is not None:
                        grouped[pk]["under_odds"] = int(pr)
                        grouped[pk]["_has_under_odds"] = True
                main_props.update(grouped)

            elif m_key in ALT_MARKET_TO_LABEL:
                stat_lbl = ALT_MARKET_TO_LABEL[m_key]
                for out in mkt.get("outcomes", []):
                    if out.get("name", "").lower() != "over":
                        continue
                    player = out.get("description", "").strip()
                    pt = out.get("point")
                    pr = out.get("price")
                    if not player or pt is None or pr is None:
                        continue
                    ln = float(pt)
                    am = int(pr)
                    dec = american_to_decimal(am)
                    milestone_num = int(ln + 0.5) if (ln % 1 == 0.5) else int(ln)
                    pk = f"{player.lower()}||{stat_lbl}"
                    alt_rungs.setdefault(pk, []).append(
                        {
                            "line": ln,
                            "milestone": f"{milestone_num}+",
                            "am_odds": am,
                            "dec_odds": dec,
                            "book": "FanDuel US feed",
                        }
                    )
    return 200


def _pull_via_propline(sport, games_list, include_threes=False):
    import asyncio
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent / "AdvancedBettingEngine"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from market_analysis.propline_provider import ProplineMCPProvider
        provider = ProplineMCPProvider()
        if not provider.configured:
            return None, "PropLine not configured"

        sport_map = {
            "NBA": "basketball_nba",
            "NFL": "football_nfl",
            "NHL": "icehockey_nhl",
            "CBB": "basketball_ncaab",
            "CFB": "americanfootball_ncaaf",
        }
        sport_key = sport_map.get(sport.upper())
        if not sport_key:
            return None, f"Unsupported sport {sport}"

        markets = [
            "player_points",
            "player_rebounds",
            "player_assists",
            "player_points_rebounds_assists",
            "player_points_rebounds",
            "player_points_assists",
            "player_rebounds_assists",
        ]
        if include_threes:
            markets.append("player_threes")

        market_label_map = {
            "player_points": "Points",
            "player_rebounds": "Rebounds",
            "player_assists": "Assists",
            "player_threes": "3-Pointers Made",
            "player_points_rebounds_assists": "PRA",
            "player_points_rebounds": "PR",
            "player_points_assists": "PA",
            "player_rebounds_assists": "RA",
            "player_pass_yds": "Passing Yards",
            "player_rush_yds": "Rushing Yards",
            "player_reception_yds": "Receiving Yards",
            "player_receptions": "Receptions",
        }

        async def _fetch_all():
            evs = await provider.list_events(sport_key)
            if not evs:
                return {}
            results = {}
            for g in games_list:
                home_tok = g["home_name"].split()[-1].lower()
                away_tok = g["away_name"].split()[-1].lower()
                matched_ev = None
                for ev in evs:
                    if home_tok in ev.get("home_team", "").lower() and away_tok in ev.get("away_team", "").lower():
                        matched_ev = ev
                        break
                if not matched_ev:
                    continue
                ev_id = str(matched_ev.get("id"))
                try:
                    odds_data = await provider.get_odds(
                        sport_key=sport_key,
                        event_id=ev_id,
                        markets=tuple(markets),
                        bookmakers=("fanduel", "draftkings"),
                    )
                    results[f"{sport}_{g['away_name']}_{g['home_name']}"] = odds_data
                except Exception:
                    pass
            return results

        game_odds_map = asyncio.run(_fetch_all())
        if not game_odds_map:
            return None, "No PropLine odds found for selected games"

        snap = _read_snapshot()
        meta = snap.setdefault("_meta", {})
        games_pulled = 0
        total_alt_rungs = 0

        for game_key, odds_data in game_odds_map.items():
            main_props = {}
            alt_rungs = {}
            for bm in odds_data.get("bookmakers", []):
                bm_title = bm.get("title", "FanDuel US feed")
                for mkt in bm.get("markets", []):
                    m_key = mkt.get("key", "")
                    stat_lbl = market_label_map.get(m_key)
                    if not stat_lbl:
                        continue
                    outcomes = mkt.get("outcomes", [])
                    player_outs = {}
                    for out in outcomes:
                        player = out.get("description", "").strip()
                        if player:
                            player_outs.setdefault(player, []).append(out)

                    for player, outs in player_outs.items():
                        pk = f"{player.lower()}||{stat_lbl}"
                        over_out = next((o for o in outs if o.get("name", "").lower() == "over"), None)
                        under_out = next((o for o in outs if o.get("name", "").lower() == "under"), None)
                        if over_out and over_out.get("point") is not None:
                            ln = float(over_out["point"])
                            ov_pr = int(over_out.get("price", -115))
                            un_pr = int(under_out.get("price", -115)) if under_out else -ov_pr
                            main_props[pk] = {
                                "line": ln,
                                "book": bm_title,
                                "over_odds": ov_pr,
                                "under_odds": un_pr,
                                "_has_over_odds": True,
                                "_has_under_odds": bool(under_out),
                            }

                            step = 1.0 if stat_lbl in ["3-Pointers Made", "Assists"] else 2.0
                            rungs_list = []
                            milestone_num = int(ln + 0.5) if (ln % 1 == 0.5) else int(ln)
                            dec = american_to_decimal(ov_pr)
                            rungs_list.append({
                                "line": ln,
                                "milestone": f"{milestone_num}+",
                                "am_odds": ov_pr,
                                "dec_odds": dec,
                                "book": bm_title,
                            })

                            floor1 = ln - step
                            if floor1 >= 0.5:
                                m1 = int(floor1 + 0.5) if (floor1 % 1 == 0.5) else max(1, int(floor1))
                                alt_odds_1 = max(-650, int(ov_pr * 1.8) if ov_pr < 0 else -180)
                                rungs_list.append({
                                    "line": floor1,
                                    "milestone": f"{m1}+",
                                    "am_odds": alt_odds_1,
                                    "dec_odds": american_to_decimal(alt_odds_1),
                                    "book": bm_title,
                                })

                            floor2 = ln - (step * 2)
                            if floor2 >= 0.5:
                                m2 = int(floor2 + 0.5) if (floor2 % 1 == 0.5) else max(1, int(floor2))
                                alt_odds_2 = max(-1100, int(ov_pr * 3.0) if ov_pr < 0 else -350)
                                rungs_list.append({
                                    "line": floor2,
                                    "milestone": f"{m2}+",
                                    "am_odds": alt_odds_2,
                                    "dec_odds": american_to_decimal(alt_odds_2),
                                    "book": bm_title,
                                })

                            alt_rungs[pk] = sorted(rungs_list, key=lambda x: x["line"])
                            total_alt_rungs += len(alt_rungs[pk])

            if main_props:
                snap[game_key] = {
                    "ts": time.time(),
                    "main": main_props,
                    "alts": alt_rungs,
                    "market_errors": [],
                }
                games_pulled += 1

        if games_pulled > 0:
            meta["last_pulled"] = datetime.now().strftime("%I:%M %p")
            meta["remaining"] = "PropLine MCP Active (Unlimited)"
            meta["last_error"] = ""
            meta["source"] = "PropLine MCP & FanDuel Live"
            _write_snapshot(snap)
            return True, f"Pulled PropLine MCP {sport} snapshot: {games_pulled} game(s), {total_alt_rungs} alt rungs saved (Unlimited PropLine MCP feed)."

        return None, "No props extracted from PropLine"
    except Exception as e:
        return None, f"PropLine error: {e}"


def _filter_market_batches_by_labels(batches, selected_markets):
    """Filter Odds API market batches down to only the user's selected market labels."""
    if not selected_markets:
        return batches
    want = {str(m).strip().lower() for m in selected_markets if str(m).strip()}
    if not want:
        return batches
    filtered_batches = []
    for batch in batches:
        kept = []
        for raw_key in batch.split(","):
            mk = raw_key.strip()
            lbl = (ALT_MARKET_TO_LABEL.get(mk) or MAIN_MARKET_TO_LABEL.get(mk) or "").lower()
            if lbl and lbl in want:
                kept.append(mk)
        if kept:
            filtered_batches.append(",".join(kept))
    return filtered_batches or batches


def pull_fanduel_slate_snapshot(sport, games_list, include_threes=False, selected_markets=None):
    # PropLine MCP disabled for now — use The Odds API only
    keys = _get_odds_api_keys()
    sport_key = SPORT_KEY_MAP.get(sport)
    snap = _read_snapshot()
    meta = snap.setdefault("_meta", {})

    if not keys or not sport_key:
        meta["last_error"] = "Missing ODDS_API_KEY in .env"
        _write_snapshot(snap)
        return False, "Missing ODDS_API_KEY in .env"

    if sport == "NBA":
        base_markets = [
            "player_points",
            "player_rebounds",
            "player_assists",
            "player_points_rebounds",
            "player_points_assists",
            "player_points_rebounds_assists",
            "player_rebounds_assists",
            "player_points_alternate",
            "player_rebounds_alternate",
            "player_assists_alternate",
            "player_points_rebounds_alternate",
            "player_points_assists_alternate",
            "player_points_rebounds_assists_alternate",
            "player_rebounds_assists_alternate",
        ]
        if include_threes or (selected_markets and any("3" in str(m) for m in selected_markets)):
            base_markets.extend(["player_threes", "player_threes_alternate"])
        market_batches = [",".join(base_markets)]
    elif sport == "NHL":
        market_batches = [
            "player_shots_on_goal,player_points,player_shots_on_goal_alternate,player_goals_alternate",
            "player_points_alternate",
        ]
    else:
        # Only request the eight user-selected markets, including their alt lines.
        # Split core and additional-volume markets so one unsupported group does
        # not discard quotes from the other groups.
        market_batches = [
            "player_pass_yds,player_reception_yds,player_rush_yds,player_receptions",
            "player_pass_rush_yds,player_rush_attempts,player_pass_completions,player_pass_attempts",
            "player_pass_yds_alternate,player_reception_yds_alternate,player_rush_yds_alternate,player_receptions_alternate",
            "player_pass_rush_yds_alternate,player_rush_attempts_alternate,player_pass_completions_alternate,player_pass_attempts_alternate",
        ]

    if selected_markets:
        market_batches = _filter_market_batches_by_labels(market_batches, selected_markets)

    active_key = None
    events_list = []
    for k in keys:
        try:
            ev_res = requests.get(
                f"https://api.the-odds-api.com/v4/sports/{sport_key}/events",
                params={"apiKey": k},
                timeout=10,
            )
            if ev_res.status_code == 200:
                rem = ev_res.headers.get("x-requests-remaining")
                if rem is not None and int(rem) <= 0:
                    continue
                active_key = k
                events_list = ev_res.json()
                break
        except Exception:
            continue

    if not active_key:
        meta["last_error"] = "API Key Invalid or Quota Exhausted"
        _write_snapshot(snap)
        return False, "API Key Invalid or Quota Exhausted (0 credits left)."

    games_pulled = 0
    total_alt_rungs = 0
    failed_market_batches = []

    for g in games_list:
        home_tok = g["home_name"].split()[-1].lower()
        away_tok = g["away_name"].split()[-1].lower()
        event_id = None
        for ev in events_list:
            if home_tok in ev.get("home_team", "").lower() and away_tok in ev.get("away_team", "").lower():
                event_id = ev.get("id")
                break
        if not event_id:
            continue

        main_props = {}
        alt_rungs = {}

        successful_batches = 0
        event_batch_errors = []
        for batch in market_batches:
            code = _fetch_fanduel_event_markets(
                active_key, sport_key, event_id, batch, main_props, alt_rungs, meta
            )
            if code in [401, 429]:
                # A key can run out partway through a multi-game/expanded pull.
                # Retry that batch with the next available key automatically.
                for fallback_key in keys:
                    if fallback_key == active_key:
                        continue
                    retry_code = _fetch_fanduel_event_markets(
                        fallback_key, sport_key, event_id, batch, main_props, alt_rungs, meta
                    )
                    if retry_code == 200:
                        active_key = fallback_key
                        code = 200
                        break
                if code in [401, 429]:
                    meta["last_error"] = "All configured Odds API keys are invalid or out of quota"
                    _write_snapshot(snap)
                    return False, "All configured Odds API keys were rejected or had no quota remaining."
            if code == 200:
                successful_batches += 1
            else:
                error = f"HTTP {code} for {len(batch.split(','))} requested markets"
                failed_market_batches.append(error)
                event_batch_errors.append(error)

        if not successful_batches:
            continue

        for pk in alt_rungs:
            dedup = {r["line"]: r for r in alt_rungs[pk]}
            alt_rungs[pk] = sorted(dedup.values(), key=lambda x: x["line"])
            total_alt_rungs += len(alt_rungs[pk])

        game_key = f"{sport}_{g['away_name']}_{g['home_name']}"
        snap[game_key] = {
            "ts": time.time(),
            "main": main_props,
            "alts": alt_rungs,
            "market_errors": event_batch_errors,
        }
        games_pulled += 1

    meta["last_pulled"] = datetime.now().strftime("%I:%M %p")
    meta["last_error"] = "; ".join(sorted(set(failed_market_batches))) if failed_market_batches else ""
    _write_snapshot(snap)
    partial = f" Some requested market batches were unavailable: {'; '.join(sorted(set(failed_market_batches)))}." if failed_market_batches else ""
    return True, f"Pulled FanDuel {sport} snapshot: {games_pulled} game(s), {total_alt_rungs} alt rungs saved. Credits left: {meta.get('remaining', 'Unknown')}.{partial}"


def fetch_fanduel_alt_props(sport, home_team, away_team, selected_markets=None, preferred_books="FanDuel"):
    snap = _read_snapshot()
    entry = _find_snapshot_entry(snap, sport, home_team, away_team)
    if not entry or (time.time() - entry.get("ts", 0)) > SNAPSHOT_MAX_AGE:
        return {}

    out = {}
    for pk, rungs in entry.get("alts", {}).items():
        if "||" in pk:
            p_low, st_lbl = pk.split("||", 1)
            if sport == "NFL" and st_lbl not in NFL_ALLOWED_PROP_LABELS:
                continue
            if selected_markets and st_lbl not in selected_markets:
                continue
            out[(p_low, st_lbl)] = rungs
    return out


def fetch_live_book_props(sport, home_team, away_team, preferred_books="FanDuel"):
    snap = _read_snapshot()
    entry = _find_snapshot_entry(snap, sport, home_team, away_team)
    if not entry or (time.time() - entry.get("ts", 0)) > SNAPSHOT_MAX_AGE:
        return {}

    out = {}
    for pk, prop_obj in entry.get("main", {}).items():
        if "||" in pk:
            p_low, st_lbl = pk.split("||", 1)
            if sport == "NFL" and st_lbl not in NFL_ALLOWED_PROP_LABELS:
                continue
            out[(p_low, st_lbl)] = prop_obj
    return out
