import os
import re
import time
import json
import math
import requests
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from groq import Groq
from dotenv import load_dotenv
from stats_engine import SPORT_ENDPOINTS, fetch_all_games, get_deep_team_profile, format_team_factors
from probability_utils import blend_with_two_way_market, stable_seed
from props_engine import (
    analyze_deep_player_props,
    find_verified_alt_lines_for_slate,
    build_alt_line_parlay,
)
from x_scraper import get_trusted_intel
from ml_trainer import predict_xgb_home_win_prob
from team_history_engine import analyze_team_recent_games

load_dotenv()

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
ALLOWED_CHAT_ID = str(os.getenv("TELEGRAM_CHAT_ID", "")).replace("'", "").strip()
GROQ_KEY = os.getenv("GROQ_API_KEY")
ANTHROPIC_KEY = os.getenv("ANTHROPIC_API_KEY")

def send_telegram(chat_id, text):
    clean_text = text.replace("<br>", "\n").replace("<br/>", "\n")
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    for i in range(0, len(clean_text), 3800):
        chunk = clean_text[i:i + 3800]
        res = requests.post(url, json={"chat_id": chat_id, "text": chunk, "parse_mode": "Markdown"})
        if res.status_code != 200:
            requests.post(url, json={"chat_id": chat_id, "text": chunk})

def ask_big_ai(system_prompt, user_prompt, max_out=3000):
    if ANTHROPIC_KEY and "paste_your" not in ANTHROPIC_KEY:
        try:
            res = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": ANTHROPIC_KEY,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": "claude-3-7-sonnet-latest",
                    "max_tokens": max_out,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
                timeout=50,
            )
            if res.status_code == 200:
                return res.json()["content"][0]["text"]
        except Exception:
            pass

    client = Groq(api_key=GROQ_KEY)
    models = [
        "openai/gpt-oss-120b",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "llama-3.3-70b-versatile",
        "openai/gpt-oss-20b",
    ]
    last_err = "Unknown error"
    for model_id in models:
        try:
            chat = client.chat.completions.create(
                model=model_id,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.15,
                max_tokens=max_out,
            )
            return chat.choices[0].message.content
        except Exception as e:
            last_err = str(e)
            continue
    return f"⚠️ AI Error: {last_err}"

def format_props_compact(prop_list):
    if not prop_list:
        return "None"
    lines = []
    for p in prop_list:
        lines.append(
            f"- {p['player']} ({p['team']}/{p['pos']} vs {p['opp']}): {p['market']} | "
            f"Hit: {p['hit_prob']}% (Real L10: {p.get('real_l10_hit', 'N/A')}) | Proj: {p['proj']} (L10: {p['l10']}, L5: {p['l5']}) | "
            f"{p['splits']} | {p['h2h']} | {p.get('usage_boost', '')}"
        )
    return "\n".join(lines)

def spread_to_win_prob(spread, std_dev):
    if spread is None:
        return None
    z = -float(spread) / max(1.0, std_dev)
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

def prob_to_american(prob):
    p = min(0.96, max(0.04, prob))
    if p >= 0.5:
        return int(round(-100.0 * p / (1.0 - p)))
    return int(round(100.0 * (1.0 - p) / p))

def split_compound_requests(user_text):
    parts = re.split(r"\b(?:and also|also|and i need|and give me|and get me)\b|;", user_text, flags=re.IGNORECASE)
    cleaned = [p.strip(" ,.") for p in parts if len(p.strip(" ,.")) >= 6]
    return cleaned if len(cleaned) > 1 else [user_text.strip()]

def parse_requested_prop_markets(low_text):
    markets = []
    if re.search(r"\b(?:points?|pts|p)\b", low_text):
        markets.append("Points")
    if re.search(r"\b(?:pr|points?\s*\+\s*rebounds?)\b", low_text):
        markets.append("PR")
    if re.search(r"\b(?:pra|points?\s*\+\s*rebounds?\s*\+\s*assists?)\b", low_text):
        markets.append("PRA")
    if re.search(r"\b(?:pa|points?\s*\+\s*assists?)\b", low_text):
        markets.append("PA")
    if re.search(r"\b(?:ra|rebounds?\s*\+\s*assists?)\b", low_text):
        markets.append("RA")
    if re.search(r"\b(?:rebounds?|rebs?)\b", low_text):
        markets.append("Rebounds")
    if re.search(r"\b(?:assists?|asts?)\b", low_text):
        markets.append("Assists")
    if re.search(r"\b(?:3pt|3pm|threes?|3-pointers?)\b", low_text):
        markets.append("3-Pointers Made")
    return list(dict.fromkeys(markets)) if markets else None

def parse_user_intent(user_text):
    low = user_text.lower()
    sports = []
    if "nba" in low:
        sports.append("NBA")
    if "nfl" in low:
        sports.append("NFL")
    if "nhl" in low or "hockey" in low:
        sports.append("NHL")
    if any(k in low for k in ["cbb", "college basketball", "college basket", "ncaab", "ncaa basketball"]):
        sports.append("CBB")
    if any(k in low for k in ["cfb", "college football", "college foot", "ncaaf", "ncaa football"]):
        sports.append("CFB")
    if not sports:
        sports = ["NBA", "NHL", "CBB", "NFL", "CFB"]

    is_parlay = any(w in low for w in ["parlay", "combo slip", "accumulator"])
    prop_markets = parse_requested_prop_markets(low)
    has_props = is_parlay or bool(prop_markets) or any(w in low for w in ["prop", "props", "player", "shots on goal", "yards", "alt line", "alt-line", "low line"])
    per_game = any(w in low for w in ["each", "every"])

    default_count = 3 if (has_props and per_game) else 10
    count = default_count
    m_count = re.search(r"\b(\d{1,2})\s*(?:ml|solid|high|confident|best|top|pick|picks|game|games|player|prop|props|points?|pts|pr|pra|leg|legs)\b", low)
    if not m_count:
        m_count = re.search(r"\b(?:top|give me|need|only)\s+(\d{1,2})\b", low)
    if not m_count:
        m_trailing = re.search(r"(?:prop|props|points?|pr|pra)\s+(\d{1,2})\b", low)
        if m_trailing:
            m_count = m_trailing
    if m_count:
        count = max(1, min(25, int(m_count.group(1))))

    # Target Parlay Odds (+200, +300, or 3.50 decimal)
    target_parlay_dec = 3.00
    m_plus_am = re.search(r"\+(\d{3,4})\b", low)
    if m_plus_am:
        target_parlay_dec = round(1.0 + (int(m_plus_am.group(1)) / 100.0), 2)
    elif is_parlay:
        m_dec_parlay = re.search(r"\b(\d+\.\d{1,2})\b", low)
        if m_dec_parlay:
            target_parlay_dec = max(1.50, float(m_dec_parlay.group(1)))

    min_odds = 1.01
    max_odds = 99.0
    target_odds = None

    if not any(w in low for w in ["over", "above", "around", "between", "underdog", "upset pick"]):
        max_odds = 1.45

    m_between = re.search(r"between\s+(\d+\.\d+)\s+(?:and|to|-)\s+(\d+\.\d+)", low)
    m_around = re.search(r"(?:around|near|close to)\s+(\d+\.\d+)", low)
    m_leave_under = re.search(r"(?:leave|skip|no|exclude|avoid)\s+(\d+\.\d+)\s*(?:and\s*)?(?:under|below|less)", low)
    m_under_leave = re.search(r"(?:leave|skip|no|exclude|avoid)\s+(?:under|below|less than)\s+(\d+\.\d+)", low)
    m_over = re.search(r"(?:over|above|minimum|min|>=|>)\s+(\d+\.\d+)", low)
    m_under_only = re.search(r"(?:under|below|max|maximum|<=|<)\s+(\d+\.\d+)", low)

    if m_between:
        a, b = float(m_between.group(1)), float(m_between.group(2))
        min_odds, max_odds = min(a, b), max(a, b)
    elif m_around:
        t = float(m_around.group(1))
        target_odds = t
        min_odds = round(max(1.02, t - 0.06), 2)
        max_odds = round(t + 0.10, 2)
    elif m_leave_under:
        min_odds = round(float(m_leave_under.group(1)) + 0.01, 2)
    elif m_under_leave:
        min_odds = round(float(m_under_leave.group(1)) + 0.01, 2)
    elif m_over:
        min_odds = float(m_over.group(1))
    elif m_under_only:
        max_odds = float(m_under_only.group(1))

    is_slate_words = any(w in low for w in ["all ", "each ", "every ", "slate", "picks from", "college basketball", "college football", "tonight", "today"])
    has_vs = (" vs " in low) or (" @ " in low) or (" versus " in low)

    if is_parlay:
        mode = "parlay_builder"
    elif has_vs and not is_slate_words:
        mode = "single_game"
    elif has_props:
        mode = "props_slate"
    else:
        mode = "full_slate"

    stop_words = {
        "give", "solid", "pick", "picks", "game", "games", "player", "props", "prop",
        "analyze", "win", "score", "much", "many", "team", "tonight", "today", "college",
        "basketball", "football", "scan", "best", "what", "about", "with", "from", "high",
        "confident", "confidence", "only", "need", "odds", "over", "under", "around", "leave",
        "that", "hittable", "have", "chance", "each", "every", "line", "lines", "between",
        "points", "point", "rebounds", "assists", "parlay", "build", "make", "low", "alt", "amount"
    }
    short_abbrs = {"okc", "lal", "lac", "phx", "sac", "mil", "mia", "bos", "den", "atl", "cle", "mem", "hou", "ind", "phi", "orl", "chi", "bkn", "wsh", "tor", "det", "nop", "gsw", "dal", "uta", "sas", "nyk", "min", "por", "cha"}
    team_tokens = []
    for raw_w in low.split():
        tok = raw_w.strip("?,!.")
        if tok in stop_words or re.match(r"^[+-]?\d+(\.\d+)?$", tok):
            continue
        if len(tok) >= 4 or tok in short_abbrs:
            team_tokens.append(tok)

    is_alt_line = any(w in low for w in ["alt line", "alt-line", "alt lines", "alternate", "low line"])
    m_am_range = re.search(r"(-\d{3,4})\s*(?:to|and|-)\s*(-\d{3,4})", low)
    alt_min_am = int(m_am_range.group(1)) if m_am_range else -600
    alt_max_am = int(m_am_range.group(2)) if m_am_range else -300

    return {
        "mode": mode,
        "team_tokens": team_tokens,
        "sports": sports,
        "count": count,
        "per_game": per_game,
        "prop_markets": prop_markets,
        "is_parlay": is_parlay,
        "target_parlay_dec": target_parlay_dec,
        "min_decimal_odds": min_odds,
        "max_decimal_odds": max_odds,
        "target_decimal_odds": target_odds,
        "is_alt_line": is_alt_line,
        "alt_min_am": alt_min_am,
        "alt_max_am": alt_max_am,
    }

def simulate_matchup_v5(sport, game, deep_history=False, sims=25000):
    cfg = SPORT_ENDPOINTS[sport]
    half = cfg["base_total"] / 2.0
    hp = get_deep_team_profile(sport, game["home_id"], game["home_name"])
    ap = get_deep_team_profile(sport, game["away_id"], game["away_name"])

    h_hist = analyze_team_recent_games(sport, game["home_id"], game["home_name"]) if deep_history else {"games_analyzed": 0, "summary": ""}
    a_hist = analyze_team_recent_games(sport, game["away_id"], game["away_name"]) if deep_history else {"games_analyzed": 0, "summary": ""}

    if sport == "CBB" and "adjoe" in hp and "adjde" in hp and "adjoe" in ap and "adjde" in ap:
        avg_tempo = (hp.get("adjt", 68.0) + ap.get("adjt", 68.0)) / 2.0
        home_eff = (hp["adjoe"] * ap["adjde"]) / 104.0
        away_eff = (ap["adjoe"] * hp["adjde"]) / 104.0
        home_mean = (home_eff * (avg_tempo / 100.0)) + (cfg["home_adv"] / 2.0)
        away_mean = (away_eff * (avg_tempo / 100.0)) - (cfg["home_adv"] / 2.0)
    else:
        home_pf = h_hist.get("adj_pf") or hp.get("avgPointsFor", hp.get("avgPoints", half))
        home_pa = h_hist.get("adj_pa") or hp.get("avgPointsAgainst", half)
        away_pf = a_hist.get("adj_pf") or ap.get("avgPointsFor", ap.get("avgPoints", half))
        away_pa = a_hist.get("adj_pa") or ap.get("avgPointsAgainst", half)
        home_mean = ((home_pf + away_pa) / 2.0) + (cfg["home_adv"] / 2.0)
        away_mean = ((away_pf + home_pa) / 2.0) - (cfg["home_adv"] / 2.0)

    if game["over_under"] is not None:
        raw_total = home_mean + away_mean
        blended_total = (0.50 * raw_total) + (0.50 * float(game["over_under"]))
        scale = blended_total / max(1.0, raw_total)
        home_mean *= scale
        away_mean *= scale

    if game["spread"] is not None:
        raw_home_margin = home_mean - away_mean
        mkt_home_margin = -float(game["spread"])
        blended_margin = (0.50 * raw_home_margin) + (0.50 * mkt_home_margin)
        cur_total = home_mean + away_mean
        home_mean = (cur_total + blended_margin) / 2.0
        away_mean = (cur_total - blended_margin) / 2.0

    rng = np.random.default_rng(
        stable_seed(
            "syndicate-game",
            sport,
            game.get("event_id"),
            game.get("home_name"),
            game.get("away_name"),
            home_mean,
            away_mean,
            cfg["std_dev"],
        )
    )
    if sport == "NHL":
        h_sims = rng.poisson(max(1.2, home_mean), sims)
        a_sims = rng.poisson(max(1.2, away_mean), sims)
        ties = h_sims == a_sims
        mc_home_win = float(np.mean((h_sims > a_sims) | (ties & (rng.random(sims) > 0.5))))
        home_comfort = float(np.mean((h_sims - a_sims) >= 2))
        away_comfort = float(np.mean((a_sims - h_sims) >= 2))
    else:
        h_sims = rng.normal(home_mean, cfg["std_dev"] / np.sqrt(2), sims)
        a_sims = rng.normal(away_mean, cfg["std_dev"] / np.sqrt(2), sims)
        mc_home_win = float(np.mean(h_sims > a_sims))
        cushion = 5.5 if sport in ["NBA", "CBB"] else 6.5
        home_comfort = float(np.mean((h_sims - a_sims) >= cushion))
        away_comfort = float(np.mean((a_sims - h_sims) >= cushion))

    xgb_home_win = predict_xgb_home_win_prob(sport, hp, ap)
    final_home_win = (0.75 * mc_home_win) + (0.25 * xgb_home_win)

    market_blend = blend_with_two_way_market(
        final_home_win, game.get("home_ml"), game.get("away_ml")
    )
    if market_blend is not None:
        final_home_win = market_blend
    else:
        mkt_home_prob = spread_to_win_prob(game["spread"], cfg["std_dev"])
        if mkt_home_prob is not None:
            final_home_win = max(mkt_home_prob - 0.07, min(mkt_home_prob + 0.07, final_home_win))

    final_away_win = 1.0 - final_home_win

    return {
        "home_win_prob": round(final_home_win * 100, 1),
        "away_win_prob": round(final_away_win * 100, 1),
        "home_comfort_pct": round(home_comfort * 100, 1),
        "away_comfort_pct": round(away_comfort * 100, 1),
        "proj_home_score": round(float(np.mean(h_sims)), 1),
        "proj_away_score": round(float(np.mean(a_sims)), 1),
        "fair_spread": round(float(np.mean(a_sims - h_sims)), 1),
        "fair_total": round(float(np.mean(h_sims + a_sims)), 1),
        "home_factors": format_team_factors(sport, game["home_name"], hp),
        "away_factors": format_team_factors(sport, game["away_name"], ap),
        "home_history": h_hist.get("summary", ""),
        "away_history": a_hist.get("summary", ""),
    }

def _match_specific_games(games_list, tokens):
    if not tokens:
        return []
    matched = []
    for g in games_list:
        haystack = f"{g['home_name']} {g['away_name']} {g['home_abbr']} {g['away_abbr']}".lower()
        words = set(re.findall(r"[a-z0-9]+", haystack))
        if any((tok in words) or (len(tok) >= 5 and tok in haystack) for tok in tokens):
            matched.append(g)
    return matched

def execute_single_task(chat_id, clean):
    intent = parse_user_intent(clean)
    print(f"🧭 Executing Sub-Task Intent: {intent}")

    with ThreadPoolExecutor(max_workers=5) as pool:
        sport_lists = list(pool.map(fetch_all_games, intent["sports"]))
    all_games = [g for sub in sport_lists for g in sub]
    pre_games = [g for g in all_games if g["state"] == "pre"]

    if not pre_games:
        send_telegram(chat_id, f"⚠️ No upcoming pre-game matchups found on today's US sports slate for {', '.join(intent['sports'])}.")
        return

    matched_games = _match_specific_games(pre_games, intent["team_tokens"])
    target_games = matched_games if matched_games else pre_games

    # MODE 1: Target-Odds Alt Low-Line Parlay Builder (e.g. +300 or 3.50 odds parlay)
    if intent["is_parlay"]:
        prop_games = [g for g in target_games if g["sport"] in ["NBA", "NHL", "NFL", "CBB"]]
        sport_lbl = prop_games[0]["sport"] if prop_games else "NBA"
        scope_lbl = f"{len(prop_games)} selected game(s)" if matched_games else f"today's {len(prop_games)}-game slate"
        send_telegram(
            chat_id,
            f"🎰 *Building Target-Odds ({intent['target_parlay_dec']:.2f}x) Alt Low-Line Parlay across {scope_lbl}...*"
        )
        parlay = build_alt_line_parlay(
            sport_lbl,
            prop_games,
            target_decimal=intent["target_parlay_dec"],
            min_am=intent["alt_min_am"],
            max_am=intent["alt_max_am"],
            max_legs=max(4, min(10, intent["count"] if intent["count"] != 10 else 8)),
            selected_markets=intent["prop_markets"],
            skip_questionable=True,
        )
        if not parlay or not parlay["legs"]:
            send_telegram(chat_id, "⚠️ Not enough verified 70%+ alt-line locks matched those filters to build that parlay.")
            return

        lines = [
            f"🎰 *VERIFIED {parlay['leg_count']}-LEG ALT LOW-LINE PARLAY*",
            f"• *Est. Parlay Odds:* `{parlay['total_american']}` *(Decimal {parlay['total_decimal']:.2f}x | Target {parlay['target_american']})*",
            f"• *Combined Model Hit Prob:* `{parlay['combined_hit_prob']}%`\n",
        ]
        for idx, leg in enumerate(parlay["legs"], 1):
            lines.append(
                f"*{idx}. {leg['Player']} ({leg['Team']} • {leg['Matchup']})*\n"
                f"   • Pick: *{leg['Alt Line Pick']}* | Est Book: *{leg['Est Book Odds']}*\n"
                f"   • Hit Prob: *{leg['Hit Prob %']}%* | Real L10: *{leg['Real L10 Hit']}* | Proj: *{leg['Proj']}*"
            )
        send_telegram(chat_id, "\n".join(lines))
        return

    # MODE 2: Single-Game Deep Dive (when 1 specific game is named without alt-line slate flags)
    if len(matched_games) == 1 and not intent["is_alt_line"]:
        game = matched_games[0]
        sport = game["sport"]
        req_props = intent["count"] if intent["count"] != 10 else 4
        send_telegram(chat_id, f"🧠 *Deep-diving {game['away_name']} @ {game['home_name']} [{sport}] (Top {req_props} Picks)...*")
        sim = simulate_matchup_v5(sport, game, deep_history=True)
        intel = get_trusted_intel(sport, [game["home_name"], game["away_name"]])
        props = analyze_deep_player_props(sport, game, intel_text=intel)
        if intent["prop_markets"]:
            props = [p for p in props if p.get("stat_type") in intent["prop_markets"]]

        dossier = (
            f"MATCHUP: {game['away_name']} ({game['away_record']}) @ {game['home_name']} ({game['home_record']}) [{sport}] ({game['start_time']})\n"
            f"BOOK ({game['provider']}): Spread {game['spread']} | Total {game['over_under']} | ML {game['away_ml']}/{game['home_ml']}\n"
            f"SIMULATION: {game['away_name']} {sim['proj_away_score']} - {game['home_name']} {sim['proj_home_score']} | "
            f"Win%: {sim['away_win_prob']}% / {sim['home_win_prob']}% | Control%: {sim['away_comfort_pct']}% / {sim['home_comfort_pct']}%\n"
            f"RECENT LOGS & DEF SPLITS:\n- {sim['away_history']}\n- {sim['home_history']}\n"
            f"INJURIES/X:\n{intel[:400]}\n"
            f"TOP SIMULATED PLAYER PROPS:\n{format_props_compact(props[:max(req_props + 2, 6)])}"
        )
        sys_prompt = (
            f"You are an elite quantitative sports betting syndicate analyst writing for Telegram mobile. "
            f"CRITICAL: DO NOT use Markdown pipe tables (|---|) or HTML <br> tags. Use clean mobile bullet cards. "
            f"Provide: 1) Projected Winner, Exact Predicted Score, Win Confidence %, Wire-to-Wire Control %, and Best Bet; "
            f"2) Exactly {req_props} Solid Player Props with L10/L5 form, Real L10 Hit %, shooting splits, injury usage boosts, and Hit %."
        )
        reply = ask_big_ai(sys_prompt, f"User Request: {clean}\n\n{dossier}", max_out=2800)
        send_telegram(chat_id, reply)
        return

    # MODE 3A: Verified Alt-Line Locks (Supports 1 game, 2-3 specific games, OR full slate)
    if intent.get("is_alt_line"):
        prop_games = [g for g in target_games if g["sport"] in ["NBA", "NHL", "NFL", "CBB"]]
        sport_lbl = prop_games[0]["sport"] if prop_games else "NBA"
        mkt_label = ", ".join(intent["prop_markets"]) if intent["prop_markets"] else "All Markets"
        scope_label = f"{len(prop_games)} selected game(s)" if matched_games else f"{len(prop_games)} upcoming games"
        send_telegram(
            chat_id,
            f"🪜 *Scanning {scope_label} for Top {intent['count']} Verified Alt-Line Locks [{mkt_label}] ({intent['alt_min_am']} to {intent['alt_max_am']})...*"
        )
        alts = find_verified_alt_lines_for_slate(
            sport_lbl,
            prop_games,
            min_am=intent["alt_min_am"],
            max_am=intent["alt_max_am"],
            limit=intent["count"],
            selected_markets=intent["prop_markets"],
            skip_questionable=True,
        )
        if not alts:
            send_telegram(chat_id, f"⚠️ No alt-line props passed the 70%+ real hit-rate floor for [{mkt_label}] in those games.")
            return
        lines = [f"🪜 *TOP {len(alts)} VERIFIED ALT-LINE LOCKS ({intent['alt_min_am']} to {intent['alt_max_am']})*\n"]
        for idx, a in enumerate(alts, 1):
            lines.append(
                f"*{idx}. [{a['Sport']}] {a['Player']} ({a['Team']} • {a['Matchup']})*\n"
                f"   • Pick: *{a['Alt Line Pick']}* | Est Book: *{a['Est Book Odds']}* (Fair {a['Fair Odds']})\n"
                f"   • Hit Prob: *{a['Hit Prob %']}%* | Real L10: *{a['Real L10 Hit']}* | Proj: *{a['Proj']}* (L10: {a['L10']}, L5: {a['L5']})\n"
                f"   • Context: {a['Context']}"
            )
        send_telegram(chat_id, "\n".join(lines))
        return

    # MODE 3B: Multi-Game Main-Line Player Props Scan (Specific Games or Full Slate)
    if intent["mode"] == "props_slate":
        games_to_scan = target_games[:12]
        mkt_label = ", ".join(intent["prop_markets"]) if intent["prop_markets"] else "All Markets"
        send_telegram(
            chat_id,
            f"🎯 *Scanning {len(games_to_scan)} game(s) [{mkt_label}] — pulling active rosters, L10/L5/Venue logs & X injury boosts...*"
        )

        def scan_game_props(g):
            intel = get_trusted_intel(g["sport"], [g["home_name"], g["away_name"]])
            raw_props = analyze_deep_player_props(g["sport"], g, intel_text=intel, sims=25000)
            if intent["prop_markets"]:
                raw_props = [p for p in raw_props if p.get("stat_type") in intent["prop_markets"]]
            distinct_props = []
            seen_players = set()
            for p in raw_props:
                if p["player"] not in seen_players:
                    seen_players.add(p["player"])
                    distinct_props.append(p)
            for p in raw_props:
                if p not in distinct_props:
                    distinct_props.append(p)
            return (g, intel, distinct_props[:5])

        with ThreadPoolExecutor(max_workers=6) as pool:
            slate_props = list(pool.map(scan_game_props, games_to_scan))

        sys_prompt = (
            "You are an elite quantitative player-prop betting analyst writing for Telegram mobile. "
            "CRITICAL FORMATTING RULES:\n"
            "- DO NOT use Markdown pipe tables (|---|) or HTML <br> tags. Keep each bullet concise (1-2 lines max).\n"
            "- Deliver the exact requested number of highest-probability hittable player props.\n"
            "- Show: Player (Team/Pos), Exact Prop Line, Hit % & Real L10 Hit %, Projected Stat (L10 & L5), Shooting Splits, and Matchup/Injury Boost."
        )

        batch_size = 4
        for b_start in range(0, len(slate_props), batch_size):
            batch = slate_props[b_start:b_start + batch_size]
            batch_dossier = f"REQUEST: {intent['count']} hittable player props {'FOR EACH GAME' if intent['per_game'] else 'TOTAL TOP PICKS'}:\n\n"
            for idx, (g, intel, p_list) in enumerate(batch, b_start + 1):
                batch_dossier += (
                    f"GAME {idx}: {g['away_name']} @ {g['home_name']} ({g['start_time']}) | Total: {g['over_under']} | Spread: {g['spread']}\n"
                    f"Injuries/X: {intel[:150]}\n"
                    f"Props:\n{format_props_compact(p_list)}\n\n"
                )
            reply = ask_big_ai(sys_prompt, batch_dossier, max_out=3000)
            send_telegram(chat_id, reply)
            if b_start + batch_size < len(slate_props):
                time.sleep(2)
        return

    # MODE 4: Team Dominance Scan (Specific Games or Full Slate)
    odds_label = (
        f"around {intent['target_decimal_odds']} ({intent['min_decimal_odds']}–{intent['max_decimal_odds']})"
        if intent["target_decimal_odds"]
        else (f"{intent['min_decimal_odds']} to {intent['max_decimal_odds']}" if intent["max_decimal_odds"] < 90 else f"over {intent['min_decimal_odds']}")
    )
    send_telegram(chat_id, f"🧠 *Running V9.0 Deep Game-Log & Roster Analysis across {len(target_games)} game(s)...*")

    def eval_slate_game(g):
        sim = simulate_matchup_v5(g["sport"], g, deep_history=False, sims=15000)
        if sim["home_win_prob"] >= sim["away_win_prob"]:
            fav_team = g["home_name"]
            fav_prob = sim["home_win_prob"]
            comfort_pct = sim["home_comfort_pct"]
            am_odds = g["home_ml"]
            dec_odds = g["home_ml_dec"]
            fav_spread = g["spread"]
        else:
            fav_team = g["away_name"]
            fav_prob = sim["away_win_prob"]
            comfort_pct = sim["away_comfort_pct"]
            am_odds = g["away_ml"]
            dec_odds = g["away_ml_dec"]
            fav_spread = -g["spread"] if g["spread"] is not None else None

        odds_source = "Posted ML"
        if dec_odds is None and fav_spread is not None and fav_spread < 0:
            mkt_p = spread_to_win_prob(fav_spread, SPORT_ENDPOINTS[g["sport"]]["std_dev"])
            vig_p = min(0.95, mkt_p * 1.045)
            dec_odds = round(1.0 / vig_p, 2)
            am_odds = prob_to_american(vig_p)
            odds_source = f"Spread-Implied ({fav_spread:+.1f})"

        if dec_odds is None:
            return (-999.0, False, odds_source, fav_team, fav_prob, comfort_pct, None, None, fav_spread, g, sim)

        in_odds_window = True if matched_games else (intent["min_decimal_odds"] <= dec_odds <= intent["max_decimal_odds"])
        proximity_bonus = 0.0
        if in_odds_window and intent["target_decimal_odds"] is not None:
            proximity_bonus = max(0.0, 10.0 - abs(dec_odds - intent["target_decimal_odds"]) * 80.0)

        dominance_score = (fav_prob * 0.65) + (comfort_pct * 0.35) + proximity_bonus
        return (dominance_score, in_odds_window, odds_source, fav_team, fav_prob, comfort_pct, am_odds, dec_odds, fav_spread, g, sim)

    with ThreadPoolExecutor(max_workers=20) as pool:
        evaluated = list(pool.map(eval_slate_game, target_games))

    min_conf_req = 52.0 if matched_games else 72.0
    min_ctrl_req = 30.0 if matched_games else 55.0
    filtered = [x for x in evaluated if x[1] and x[4] >= min_conf_req and x[5] >= min_ctrl_req]
    filtered.sort(key=lambda x: x[0], reverse=True)

    if not filtered:
        send_telegram(chat_id, f"⚠️ No games matched your odds filter ({odds_label}).")
        return

    top_n = filtered[:max(intent["count"] + 2, intent["count"])]
    finalists_games = [x[9] for x in top_n]

    def enrich_finalist(g):
        h_hist = analyze_team_recent_games(g["sport"], g["home_id"], g["home_name"])
        a_hist = analyze_team_recent_games(g["sport"], g["away_id"], g["away_name"])
        intel = get_trusted_intel(g["sport"], [g["home_name"], g["away_name"]])
        return (h_hist.get("summary", ""), a_hist.get("summary", ""), intel)

    with ThreadPoolExecutor(max_workers=10) as pool:
        enriched = list(pool.map(enrich_finalist, finalists_games))

    board_text = f"GAMES ANALYZED: {len(target_games)} | MATCHING: {len(filtered)} | REQUESTED: {intent['count']}\n\n"
    for idx, ((_, _, odds_src, fav_team, fav_prob, comfort_pct, am_odds, dec_odds, fav_spread, g, sim), (h_sum, a_sum, intel)) in enumerate(zip(top_n, enriched), 1):
        sp_disp = f"{fav_spread:+.1f}" if fav_spread is not None else "N/A"
        board_text += (
            f"#{idx} {g['away_name']} @ {g['home_name']} ({g['start_time']})\n"
            f"  Pick: {fav_team} ML | Odds: Dec {dec_odds:.2f} ({am_odds:+d}) [{odds_src}, Fav Spread {sp_disp}]\n"
            f"  Win Conf: {fav_prob}% | Wire-to-Wire Control: {comfort_pct}% | Score: {g['away_name']} {sim['proj_away_score']} - {g['home_name']} {sim['proj_home_score']}\n"
            f"  Logs: {a_sum} || {h_sum}\n"
            f"  Injuries: {intel[:140]}\n\n"
        )

    sys_prompt = (
        f"You are an elite quantitative sports betting syndicate analyst writing for Telegram mobile. "
        f"Deliver up to {intent['count']} picks clearly numbered. "
        f"CRITICAL: DO NOT use Markdown pipe tables (|---|) or HTML <br> tags. Use clean mobile bullet points. "
        f"Show Decimal & American Odds, Win Confidence %, Wire-to-Wire Control %, Exact Predicted Score, and recent shooting/turnover/defense splits."
    )
    reply = ask_big_ai(sys_prompt, f"User Request: {clean}\n\n{board_text}", max_out=2800)
    send_telegram(chat_id, reply)

def handle_user_query(chat_id, user_text):
    clean = user_text.strip()
    text_low = clean.lower()

    if text_low in ["/start", "/help", "hi", "hello", "help"]:
        welcome = (
            "🤖 *V9.0 AI Sports Betting Syndicate Online!*\n\n"
            "• `Build me a +300 parlay with alt low line props`\n"
            "• `Build a 3.50 odds parlay with alt line points and pr from Hawks vs Thunder and Suns vs Kings`\n"
            "• `Give me 6 alt line picks from Lakers vs Jazz and Bucks vs Heat`\n"
            "• `Give me 14 p pr pra only alt line props between -600 to -300`\n"
            "• `/games` to list today's matchups"
        )
        send_telegram(chat_id, welcome)
        return

    if text_low == "/games":
        send_telegram(chat_id, "📋 *Pulling today's US sports schedules...*")
        lines = ["🏟️ *TODAY'S UPCOMING GAMES:*\n"]
        for sp in ["NBA", "NHL", "CBB", "NFL", "CFB"]:
            gs = [g for g in fetch_all_games(sp) if g["state"] == "pre"]
            if gs:
                lines.append(f"*{sp} ({len(gs)} upcoming):*")
                for g in gs[:12]:
                    lines.append(f"• {g['away_name']} @ {g['home_name']} ({g['start_time']})")
                if len(gs) > 12:
                    lines.append(f"  _...and {len(gs) - 12} more {sp} games_")
                lines.append("")
        send_telegram(chat_id, "\n".join(lines))
        return

    tasks = split_compound_requests(clean)
    for task in tasks:
        execute_single_task(chat_id, task)

def start_interactive_bot():
    print("🤖 V9.0 Specific-Game Screener & Target-Odds Parlay Syndicate Bot Online!")
    offset = None
    while True:
        try:
            url = f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates"
            params = {"timeout": 30}
            if offset:
                params["offset"] = offset
            res = requests.get(url, params=params, timeout=35).json()
            for upd in res.get("result", []):
                offset = upd["update_id"] + 1
                msg = upd.get("message", {})
                chat_id = str(msg.get("chat", {}).get("id", ""))
                text = msg.get("text", "")
                if text and (not ALLOWED_CHAT_ID or chat_id == ALLOWED_CHAT_ID):
                    print(f"\n📩 Command from Telegram: {text}")
                    handle_user_query(chat_id, text)
        except Exception as e:
            print(f"⚠️ Polling retry: {e}")
            time.sleep(3)

if __name__ == "__main__":
    start_interactive_bot()