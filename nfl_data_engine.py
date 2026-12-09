"""NFL-only data and simulation layer used by the additive NFL Data Lab tab.

The existing NBA workflow is left untouched. This module uses nflreadpy's
public nflverse loaders to build NFL model-only reference lines before odds,
and can analyze matched book lines when a supported source is available.
"""

from datetime import datetime
import os
import pickle
import time
from pathlib import Path
import numpy as np
import pandas as pd
from probability_utils import (
    blend_with_market,
    devig_two_way_probabilities,
    normalize_two_way_probabilities,
)
from form_utils import (
    DEFAULT_MIN_RATIO,
    form_label,
    form_rejection,
    recent_form_chronological,
)
import context_brain

NFL_MARKET_STATS = {
    "Passing Yards": "passing_yards",
    "Rushing Yards": "rushing_yards",
    "Receiving Yards": "receiving_yards",
    "Receptions": "receptions",
    "Pass Attempts": "attempts",
    "Pass Completions": "completions",
    "Pass + Rush Yards": "pass_rush_yards",
    "Rush Attempts": "carries",
}

NFL_PROP_MARKETS = tuple(NFL_MARKET_STATS)


def _conditional_over_rate(values, line):
    values = np.asarray(values, dtype=float)
    over = int(np.count_nonzero(values > line))
    under = int(np.count_nonzero(values < line))
    decided = over + under
    return over / decided if decided else 0.0


def _season_average(history, stat_col):
    season_col = _find_col(history, "season") if not history.empty else None
    values = pd.to_numeric(history[stat_col], errors="coerce") if stat_col in history else pd.Series(dtype=float)
    if season_col:
        seasons = pd.to_numeric(history[season_col], errors="coerce")
        latest_season = seasons.max()
        if pd.notna(latest_season):
            values = values.loc[seasons == latest_season]
            season_label = int(latest_season)
        else:
            season_label = None
    else:
        season_label = None
    values = values.dropna()
    return (round(float(values.mean()), 1) if len(values) else None, season_label, int(len(values)))


def nfl_seasons(today=None):
    today = today or datetime.now()
    year = today.year
    # NFL seasons cross calendar years; Jan-Jul belongs to the prior season.
    current = year if today.month >= 8 else year - 1
    return [current - 1, current]


def _to_pandas(frame):
    if frame is None:
        return pd.DataFrame()
    if isinstance(frame, pd.DataFrame):
        return frame.copy()
    if hasattr(frame, "to_pandas"):
        return frame.to_pandas()
    try:
        return pd.DataFrame(frame)
    except Exception:
        return pd.DataFrame()


_NFL_CACHE_DIR = Path(__file__).parent / ".cache"
_NFL_CACHE_TTL = 86400.0  # 24 hours


def load_nfl_data(seasons, props_only=False, force_refresh=False):
    """Load NFL data sources, optionally limiting downloads to player-prop inputs."""
    cache_kind = "props" if props_only else "full"
    seasons_key = "_".join(str(s) for s in sorted(seasons))
    cache_file = _NFL_CACHE_DIR / f"nfl_cache_{cache_kind}_{seasons_key}.pkl"

    if not force_refresh and cache_file.is_file():
        try:
            age = time.time() - cache_file.stat().st_mtime
            if age < _NFL_CACHE_TTL:
                with cache_file.open("rb") as f:
                    cached = pickle.load(f)
                if (
                    isinstance(cached, dict)
                    and "data" in cached
                    and "status" in cached
                    and isinstance(cached["data"].get("Weekly player stats"), pd.DataFrame)
                    and len(cached["data"]["Weekly player stats"]) > 0
                ):
                    return cached["data"], cached["status"]
        except Exception:
            pass

    try:
        import nflreadpy as nfl
    except ImportError as exc:
        raise RuntimeError("NFL data package is not installed. Run: python -m pip install -r requirements-nfl.txt") from exc

    pbp_player_longest = {"frame": pd.DataFrame()}

    def pbp_team_game_context():
        raw = _to_pandas(nfl.load_pbp(seasons=seasons))
        game_col = _find_col(raw, "game_id")
        team_col = _find_col(raw, "posteam")
        epa_col = _find_col(raw, "epa")
        success_col = _find_col(raw, "success")
        play_col = _find_col(raw, "play_type")
        if not all([game_col, team_col, epa_col, play_col]):
            return pd.DataFrame()
        keep = [c for c in [game_col, team_col, epa_col, success_col, play_col, _find_col(raw, "season"), _find_col(raw, "week")] if c]
        pbp = raw[keep].copy()
        # Weekly longest play statistics are not consistently present in the
        # box-score feed, so derive these three props from actual play records.
        id_week_cols = [_find_col(raw, "season"), _find_col(raw, "week")]
        yards_col = _find_col(raw, "yards_gained")
        play_type_col = _find_col(raw, "play_type")
        pass_id, recv_id, rush_id = (
            _find_col(raw, "passer_player_id"), _find_col(raw, "receiver_player_id"),
            _find_col(raw, "rusher_player_id"),
        )
        complete_col = _find_col(raw, "complete_pass")
        if yards_col and all(id_week_cols) and pass_id and recv_id and rush_id and complete_col:
            longest_parts = []
            for id_col, target, mask in [
                (pass_id, "longest_pass", (raw[play_type_col] == "pass") & (pd.to_numeric(raw[complete_col], errors="coerce") == 1) & raw[recv_id].notna()),
                (recv_id, "longest_reception", (raw[play_type_col] == "pass") & (pd.to_numeric(raw[complete_col], errors="coerce") == 1) & raw[recv_id].notna()),
                (rush_id, "longest_rush", (raw[play_type_col] == "run") & raw[rush_id].notna()),
            ]:
                part = raw.loc[mask, id_week_cols + [id_col, yards_col]].copy()
                part[yards_col] = pd.to_numeric(part[yards_col], errors="coerce")
                part = part.dropna(subset=[id_col, yards_col]).groupby(id_week_cols + [id_col], as_index=False)[yards_col].max()
                part = part.rename(columns={id_col: "player_id", yards_col: target})
                longest_parts.append(part)
            longest = longest_parts[0]
            for part in longest_parts[1:]:
                longest = longest.merge(part, on=["season", "week", "player_id"], how="outer")
            if not longest.empty:
                pbp_player_longest["frame"] = longest
        pbp[epa_col] = pd.to_numeric(pbp[epa_col], errors="coerce")
        aggregations = {"EPA/Play": (epa_col, "mean"), "Plays": (play_col, "size"), "Pass Rate": (play_col, lambda s: float((s == "pass").mean()))}
        if success_col:
            pbp[success_col] = pd.to_numeric(pbp[success_col], errors="coerce")
            aggregations["Success Rate"] = (success_col, "mean")
        group_keys = [c for c in [_find_col(pbp, "season"), _find_col(pbp, "week"), game_col, team_col] if c]
        return pbp.groupby(group_keys, dropna=True).agg(**aggregations).reset_index()

    loaders = {
        "Weekly player stats": lambda: nfl.load_player_stats(seasons=seasons, summary_level="week"),
        "Snap counts": lambda: nfl.load_snap_counts(seasons=seasons),
        "Injury reports": lambda: nfl.load_injuries(seasons=seasons),
        "Schedules and scores": lambda: nfl.load_schedules(seasons=seasons),
        "Weekly rosters": lambda: nfl.load_rosters_weekly(seasons=seasons),
        "Play-by-play team-game context": pbp_team_game_context,
        "Next Gen passing": lambda: nfl.load_nextgen_stats(seasons=seasons, stat_type="passing"),
        "Next Gen receiving": lambda: nfl.load_nextgen_stats(seasons=seasons, stat_type="receiving"),
        "Next Gen rushing": lambda: nfl.load_nextgen_stats(seasons=seasons, stat_type="rushing"),
        "Depth charts": lambda: nfl.load_depth_charts(seasons=seasons),
    }
    if props_only:
        prop_sources = {
            "Weekly player stats",
            "Snap counts",
            "Injury reports",
            "Weekly rosters",
        }
        loaders = {name: loader for name, loader in loaders.items() if name in prop_sources}

    data, status = {}, {}
    for label, loader in loaders.items():
        try:
            frame = _to_pandas(loader())
            data[label] = frame
            status[label] = {"ok": not frame.empty, "rows": len(frame), "message": "Loaded" if not frame.empty else "No rows returned"}
        except Exception as exc:
            data[label] = pd.DataFrame()
            status[label] = {"ok": False, "rows": 0, "message": str(exc)[:180]}
    player_stats = data.get("Weekly player stats", pd.DataFrame())
    if not player_stats.empty:
        longest = pbp_player_longest.get("frame", pd.DataFrame())
        merge_cols = [c for c in ("player_id", "season", "week") if c in player_stats and c in longest]
        if not longest.empty and len(merge_cols) == 3:
            try:
                player_stats["player_id"] = player_stats["player_id"].astype(str)
                longest["player_id"] = longest["player_id"].astype(str)
                for col in ("season", "week"):
                    player_stats[col] = pd.to_numeric(player_stats[col], errors="coerce")
                    longest[col] = pd.to_numeric(longest[col], errors="coerce")
                player_stats = player_stats.merge(longest, on=merge_cols, how="left", suffixes=("", "_pbp"))
                for target in ("longest_pass", "longest_rush", "longest_reception"):
                    pbp_target = f"{target}_pbp"
                    if pbp_target in player_stats:
                        if target in player_stats:
                            player_stats[target] = player_stats[target].fillna(player_stats[pbp_target])
                        else:
                            player_stats[target] = player_stats[pbp_target]
                        player_stats.drop(columns=[pbp_target], inplace=True)
            except Exception:
                pass
        for target, aliases in {
            "passing_interceptions": ("passing_interceptions", "interceptions"),
            "longest_pass": ("longest_pass", "passing_longest", "longest_completion"),
            "longest_rush": ("longest_rush", "rushing_longest"),
            "longest_reception": ("longest_reception", "receiving_longest"),
        }.items():
            source = next((name for name in aliases if name in player_stats), None)
            if target not in player_stats and source:
                player_stats[target] = player_stats[source]
        for target, parts in {
            "pass_rush_yards": ("passing_yards", "rushing_yards"),
            "pass_rush_receiving_yards": ("passing_yards", "rushing_yards", "receiving_yards"),
        }.items():
            if target not in player_stats and all(p in player_stats for p in parts):
                player_stats[target] = sum(pd.to_numeric(player_stats[p], errors="coerce").fillna(0) for p in parts)
        if "anytime_td" not in player_stats and all(c in player_stats for c in ("rushing_tds", "receiving_tds")):
            player_stats["anytime_td"] = (
                pd.to_numeric(player_stats["rushing_tds"], errors="coerce").fillna(0)
                + pd.to_numeric(player_stats["receiving_tds"], errors="coerce").fillna(0) > 0
            ).astype(int)
        data["Weekly player stats"] = player_stats
        status["Weekly player stats"]["rows"] = len(player_stats)

    has_stats = isinstance(data.get("Weekly player stats"), pd.DataFrame) and len(data["Weekly player stats"]) > 0
    if has_stats:
        try:
            _NFL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with cache_file.open("wb") as f:
                pickle.dump({"data": data, "status": status, "ts": time.time(), "seasons": list(seasons)}, f)
        except Exception:
            pass

    return data, status


def _norm(value):
    if value is None or (not isinstance(value, (list, tuple, dict)) and pd.isna(value)):
        return ""
    return " ".join(str(value).lower().replace(".", "").split())


def _find_col(df, *names):
    cols = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in cols:
            return cols[name.lower()]
    return None


def _market_context(stats, stat_col, opponent, position):
    opp_col, pos_col = _find_col(stats, "opponent_team"), _find_col(stats, "position")
    values = pd.to_numeric(stats[stat_col], errors="coerce")
    league_mean = float(values.mean()) if values.notna().any() else 0.0
    if league_mean <= 0 or not opp_col or not pos_col:
        return 1.0
    subset = stats[(stats[opp_col].astype(str).str.upper() == str(opponent).upper()) & (stats[pos_col].astype(str).str.upper() == str(position).upper())].copy()
    subset["_allowed"] = pd.to_numeric(subset[stat_col], errors="coerce")
    subset = subset.dropna(subset=["_allowed"])
    allowed = subset["_allowed"]
    # Regularized toward league average, avoiding extreme small-sample factors.
    if len(allowed) < 5:
        return 1.0
    season_col, week_col = _find_col(subset, "season"), _find_col(subset, "week")
    if season_col and week_col:
        ordered = subset.assign(_season=pd.to_numeric(subset[season_col], errors="coerce"), _week=pd.to_numeric(subset[week_col], errors="coerce")).sort_values(["_season", "_week"])
        weights = np.power(0.5, np.arange(len(ordered) - 1, -1, -1, dtype=float) / 7.0)
        allowed_mean = float(np.average(ordered["_allowed"].to_numpy(dtype=float), weights=weights))
    else:
        allowed_mean = float(allowed.mean())
    return float(np.clip((allowed_mean * len(allowed) + league_mean * 8) / (len(allowed) + 8) / league_mean, 0.82, 1.18))


def estimate_joint_hit_probability(data, legs, sims=40000):
    """Estimate NFL parlay probability with empirical weekly outcome correlation.

    Marginal probabilities come from the prop model. Pairwise dependence is
    estimated only from games in which both players have observations; sparse
    pairs are shrunk to independence and reported to the caller.
    """
    if len(legs) < 2:
        p = float(legs[0].get("Hit Prob %", 0.0)) / 100.0 if legs else 0.0
        return {"probability": p, "method": "single leg", "paired_comparisons": 0}
    stats = data.get("Weekly player stats", pd.DataFrame())
    name_col = _find_col(stats, "player_display_name", "player_name") if not stats.empty else None
    season_col, week_col = _find_col(stats, "season"), _find_col(stats, "week")
    team_col, opp_col = _find_col(stats, "recent_team", "team"), _find_col(stats, "opponent_team")
    if not all([name_col, season_col, week_col, team_col]):
        p = float(np.prod([max(0.0, min(1.0, float(x.get("Hit Prob %", 0.0)) / 100.0)) for x in legs]))
        return {"probability": p, "method": "independent fallback (game keys unavailable)", "paired_comparisons": 0}

    game_col = _find_col(stats, "game_id")
    key_cols = [season_col, week_col, game_col] if game_col else [season_col, week_col]
    leg_frames = []
    for index, leg in enumerate(legs):
        market = leg.get("Market")
        stat_col = NFL_MARKET_STATS.get(market)
        if not stat_col or stat_col not in stats:
            leg_frames.append(None)
            continue
        matching = stats[stats[name_col].map(_norm) == _norm(leg.get("Player"))]
        if matching.empty:
            leg_frames.append(None)
            continue
        frame = matching[key_cols + [stat_col]].copy()
        frame = frame.rename(columns={stat_col: f"_leg_{index}"})
        frame[f"_leg_{index}"] = pd.to_numeric(frame[f"_leg_{index}"], errors="coerce")
        frame = frame.dropna(subset=[f"_leg_{index}"]).drop_duplicates(subset=key_cols, keep="last")
        leg_frames.append(frame)

    count = len(legs)
    corr = np.eye(count, dtype=float)
    paired = 0
    for i in range(count):
        for j in range(i + 1, count):
            if leg_frames[i] is None or leg_frames[j] is None:
                continue
            pair = leg_frames[i].merge(leg_frames[j], on=key_cols, how="inner")
            if not game_col:
                # Without a stable game key, same-week pairing across players
                # can accidentally match unrelated games, so only align a
                # player's own markets.
                if _norm(legs[i].get("Player")) != _norm(legs[j].get("Player")):
                    continue
            if len(pair) < 6:
                continue
            rho = pair[[f"_leg_{i}", f"_leg_{j}"]].corr(method="spearman").iloc[0, 1]
            if pd.notna(rho):
                # Shrink noisy two-season correlations toward zero.
                rho = float(np.clip(rho * len(pair) / (len(pair) + 8.0), -0.65, 0.65))
                corr[i, j] = corr[j, i] = rho
                paired += 1

    # Repair small-sample matrices to positive semidefinite before sampling.
    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    corr = eigenvectors @ np.diag(np.maximum(eigenvalues, 1e-6)) @ eigenvectors.T
    scale = np.sqrt(np.diag(corr))
    corr = corr / np.outer(scale, scale)
    rng = np.random.default_rng(20261120 + sum(len(str(x.get("Player", ""))) for x in legs))
    z = rng.multivariate_normal(np.zeros(count), corr, size=int(sims), check_valid="ignore")
    from statistics import NormalDist
    thresholds = []
    for leg in legs:
        p = float(np.clip(float(leg.get("Hit Prob %", 0.0)) / 100.0, 0.005, 0.995))
        is_under = str(leg.get("Side", "Over")).lower() == "under"
        thresholds.append(NormalDist().inv_cdf(p if is_under else 1.0 - p))
    hit = z <= np.asarray(thresholds) if all(str(x.get("Side", "Over")).lower() == "under" for x in legs) else z >= np.asarray(thresholds)
    # Mixed sides are uncommon in the alternate-line builder; handle them per leg.
    if not all(str(x.get("Side", "Over")).lower() == "under" for x in legs):
        for i, leg in enumerate(legs):
            if str(leg.get("Side", "Over")).lower() == "under":
                hit[:, i] = z[:, i] <= thresholds[i]
    probability = float(np.mean(np.all(hit, axis=1)))
    possible_pairs = count * (count - 1) // 2
    method = ("paired-game correlation simulation" if paired == possible_pairs else "partial correlation simulation; remaining pairs independent") if paired else "independent fallback (insufficient paired history)"
    return {"probability": probability, "method": method, "paired_comparisons": paired}


def _player_history(stats, player_name, market, player_id=None):
    name_col = _find_col(stats, "player_display_name", "player_name")
    stat_col = NFL_MARKET_STATS[market]
    if not name_col or stat_col not in stats:
        return pd.DataFrame()
    mask = stats[name_col].map(_norm) == _norm(player_name)
    id_col = _find_col(stats, "player_id")
    if player_id and id_col:
        id_match = stats[id_col].astype(str) == str(player_id)
        if id_match.any():
            mask = id_match
    return stats.loc[mask].copy()


def _recent_game_records(history, stat_col, limit=10):
    if history.empty or stat_col not in history:
        return []
    season_col, week_col = _find_col(history, "season"), _find_col(history, "week")
    opponent_col = _find_col(history, "opponent_team")
    date_col = _find_col(history, "gameday", "game_date", "date")
    ordered = history.copy()
    sort_cols = [c for c in [season_col, week_col] if c]
    if sort_cols:
        ordered = ordered.sort_values(sort_cols)
    ordered = ordered.tail(limit)
    records = []
    for _, row in ordered.iterrows():
        value = pd.to_numeric(pd.Series([row.get(stat_col)]), errors="coerce").iloc[0]
        if pd.isna(value):
            continue
        season = int(row[season_col]) if season_col and pd.notna(row.get(season_col)) else None
        week = int(row[week_col]) if week_col and pd.notna(row.get(week_col)) else None
        opponent = str(row[opponent_col]).upper() if opponent_col and pd.notna(row.get(opponent_col)) else ""
        game_label = f"{season} W{week}" if season is not None and week is not None else f"Game {len(records) + 1}"
        if opponent:
            game_label += f" vs {opponent}"
        if date_col and pd.notna(row.get(date_col)):
            parsed_date = pd.to_datetime(row[date_col], errors="coerce")
            if pd.notna(parsed_date):
                game_label = f"{parsed_date.strftime('%b %d')} vs {opponent}" if opponent else parsed_date.strftime("%b %d")
        records.append({"Game": game_label, "Season": season, "Week": week, "Opponent": opponent, "Value": float(value)})
    return records


def _sim_market(history, all_stats, market, opponent, position, line, sims=12000, snap_data=None, player_id=None, team_pass_rate=None, league_pass_rate=None, weather_ctx=None, spread_for_team=None):
    stat_col = NFL_MARKET_STATS[market]
    if stat_col not in history:
        return None
    history = history.copy()
    season_col = _find_col(history, "season")
    week_col = _find_col(history, "week")
    if season_col and week_col:
        history = history.assign(_val=pd.to_numeric(history[stat_col], errors="coerce"), _week=pd.to_numeric(history[week_col], errors="coerce"))
        history = history.dropna(subset=["_val"]).sort_values([season_col, "_week"])
    else:
        history = history.assign(_val=pd.to_numeric(history[stat_col], errors="coerce")).dropna(subset=["_val"])
    history = history[np.isfinite(history["_val"].to_numpy(dtype=float))]
    values = history["_val"].to_numpy(dtype=float)
    if len(values) < 3:
        return None

    # Recent games receive more weight, while previous-season games remain
    # useful when current-season samples are small.
    age = np.arange(len(values) - 1, -1, -1, dtype=float)
    weights = np.power(0.5, age / 7.0)
    weights /= weights.sum()
    recent = values[-min(8, len(values)):]
    weighted_mean = float(np.average(values, weights=weights))
    direct_mean = 0.65 * float(np.mean(recent)) + 0.35 * weighted_mean

    # Model volume through opportunities when the feed has the relevant field.
    opportunity_aliases = {
        "Passing Yards": ("attempts", "pass_attempts"),
        "Pass Completions": ("attempts", "pass_attempts"),
        "Passing TDs": ("attempts", "pass_attempts"),
        "Passing Interceptions": ("attempts", "pass_attempts"),
        "Receiving Yards": ("targets",), "Receptions": ("targets",),
        "Receiving TDs": ("targets",),
        "Rushing Yards": ("carries", "rush_attempts"),
        "Rushing TDs": ("carries", "rush_attempts"),
    }
    opportunity_col = _find_col(history, *opportunity_aliases.get(market, ()))
    usage_projection = None
    if opportunity_col:
        opps = pd.to_numeric(history[opportunity_col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(opps) & (opps >= 0)
        if valid.sum() >= 3:
            obs, opps = values[valid], opps[valid]
            opp_weights = weights[valid]
            opp_weights /= opp_weights.sum()
            expected_opps = float(np.average(opps, weights=opp_weights))
            rates = np.divide(obs, opps, out=np.zeros_like(obs), where=opps > 0)
            recent_rate = float(np.average(rates, weights=opp_weights))
            season_rate = float(np.mean(rates))
            usage_projection = expected_opps * (0.70 * recent_rate + 0.30 * season_rate)
    mean = 0.55 * direct_mean + 0.45 * usage_projection if usage_projection is not None else direct_mean
    snap_factor = 1.0
    if snap_data is not None and not snap_data.empty and player_id is not None:
        snap_id = _find_col(snap_data, "player_id")
        snap_pct = _find_col(snap_data, "offense_pct", "offense_snap_pct", "offense_pct_snap")
        if snap_id and snap_pct:
            player_snaps = snap_data[snap_data[snap_id].astype(str) == str(player_id)].copy()
            snap_season, snap_week = _find_col(player_snaps, "season"), _find_col(player_snaps, "week")
            if snap_season and not player_snaps.empty:
                max_season = pd.to_numeric(player_snaps[snap_season], errors="coerce").max()
                player_snaps = player_snaps[pd.to_numeric(player_snaps[snap_season], errors="coerce") == max_season]
            if snap_week and not player_snaps.empty:
                player_snaps = player_snaps.assign(_snap_week=pd.to_numeric(player_snaps[snap_week], errors="coerce")).sort_values("_snap_week")
            shares = pd.to_numeric(player_snaps[snap_pct], errors="coerce").dropna().to_numpy(dtype=float)
            if len(shares) >= 4:
                if np.nanmax(shares) <= 1.0:
                    shares *= 100.0
                baseline_share = float(np.mean(shares[-8:]))
                recent_share = float(np.mean(shares[-3:]))
                if baseline_share > 0:
                    snap_factor = float(np.clip(recent_share / baseline_share, 0.85, 1.15))
                    mean *= snap_factor
    style_factor = 1.0
    pass_markets = {"Passing Yards", "Pass Attempts", "Pass Completions", "Passing TDs", "Passing Interceptions",
                    "Receiving Yards", "Receptions", "Receiving TDs", "Longest Pass Completion", "Longest Reception"}
    rush_markets = {"Rushing Yards", "Rush Attempts", "Rushing TDs", "Longest Rush"}
    if team_pass_rate is not None and league_pass_rate is not None:
        if market in pass_markets and league_pass_rate > 0:
            style_factor = float(np.clip(team_pass_rate / league_pass_rate, 0.92, 1.08))
        elif market in rush_markets and league_pass_rate < 1:
            style_factor = float(np.clip((1.0 - team_pass_rate) / (1.0 - league_pass_rate), 0.92, 1.08))
        mean *= style_factor
    opp_col = _find_col(all_stats, "opponent_team")
    opp_factor = _market_context(all_stats, stat_col, opponent, position) if opp_col else 1.0
    weather_factor = 1.0
    if weather_ctx:
        if market in pass_markets:
            weather_factor = float(weather_ctx.get("pass_mult", 1.0) or 1.0)
        elif market in rush_markets:
            weather_factor = float(weather_ctx.get("rush_mult", 1.0) or 1.0)
    script_factor = 1.0
    if spread_for_team is not None:
        try:
            sp_val = float(spread_for_team)
            if sp_val >= 5.5:
                # Underdog trailing script boosts pass volume, dampens rush volume
                script_factor = 1.05 if market in pass_markets else (0.95 if market in rush_markets else 1.0)
            elif sp_val <= -5.5:
                # Heavy favorite leading script boosts rush volume
                script_factor = 1.05 if market in rush_markets else (0.97 if market in pass_markets else 1.0)
        except (TypeError, ValueError):
            pass
    adjusted_mean = mean * opp_factor * weather_factor * script_factor
    # Bootstrap actual outcomes with recency weights; simulations do not add
    # evidence beyond the number of real games in the sample.
    seed_key = f"{market}|{opponent}|{position}|{float(line):.2f}|{len(values)}"
    seed = 20261120 + sum((i + 1) * ord(ch) for i, ch in enumerate(seed_key))
    rng = np.random.default_rng(seed % (2**32))
    sampled = rng.choice(values, size=sims, replace=True, p=weights)
    samples = np.maximum(0, sampled + (adjusted_mean - weighted_mean))
    raw_over = float(np.mean(samples > float(line)))
    raw_under = float(np.mean(samples < float(line)))
    raw_push = max(0.0, 1.0 - raw_over - raw_under)
    n_eff = float(1.0 / np.sum(weights**2))
    denom = n_eff + 2.0  # one pseudo-observation on each side
    p_over = (raw_over * n_eff + 1.0) / denom
    p_under = (raw_under * n_eff + 1.0) / denom
    p_push = max(0.0, 1.0 - p_over - p_under)
    result = {
        "projection": round(adjusted_mean, 1), "mean": round(float(np.mean(values)), 1),
        "last5": round(float(np.mean(values[-5:])), 1), "last10": round(float(np.mean(values[-10:])), 1),
        "games": int(len(values)), "effective_games": round(n_eff, 1), "p_over": p_over, "p_under": p_under,
        "over_l10": _conditional_over_rate(values[-10:], float(line)),
        "over_l15": _conditional_over_rate(values[-15:], float(line)),
        "p_push": p_push, "opponent_factor": round(opp_factor, 3), "samples": samples,
        "snap_factor": round(snap_factor, 3),
        "style_factor": round(style_factor, 3),
        "weather_factor": round(weather_factor, 3),
        "script_factor": round(script_factor, 3),
        "projection_method": ("recency-weighted outcomes + opportunity rate" if usage_projection is not None else "recency-weighted outcomes") + (" + snap trend" if snap_factor != 1.0 else "") + (" + team pass/run tendency" if style_factor != 1.0 else "") + (" + stadium weather" if weather_factor != 1.0 else "") + (" + game-script tilt" if script_factor != 1.0 else ""),
    }
    # Snap share and opportunity volume help explain role stability and usage.
    for label, aliases in {
        "Targets/Game": ("targets",), "Carries/Game": ("carries",),
        "Routes/Game": ("routes", "routes_run"),
    }.items():
        col = _find_col(history, *aliases)
        if col:
            nums = pd.to_numeric(history[col], errors="coerce").dropna()
            result[label] = round(float(nums.tail(8).mean()), 1) if len(nums) else None
    result["Snap Share"] = None
    return result


def _id_for_line_player(player_name, stats):
    name_col = _find_col(stats, "player_display_name", "player_name")
    id_col = _find_col(stats, "player_id")
    if not name_col or not id_col:
        return None
    matched = stats[stats[name_col].map(_norm) == _norm(player_name)]
    return matched[id_col].iloc[-1] if not matched.empty else None


_TEAM_ABBR_ALIASES = {
    "WSH": "WAS", "WAS": "WAS",
    "JAC": "JAX", "JAX": "JAX",
    "LA": "LAR", "LAR": "LAR",
}


def _current_roster_team_map(data, teams):
    """Return latest known roster membership for the selected teams, if usable."""
    selected_teams = {_TEAM_ABBR_ALIASES.get(str(t).upper(), str(t).upper()) for t in teams if t}
    target_season = nfl_seasons()[-1]
    # nflverse weekly rosters are preferred; current-season depth charts are a
    # reasonable roster fallback when the weekly roster table is unavailable.
    for source_name in ("Weekly rosters", "Depth charts"):
        source = data.get(source_name, pd.DataFrame())
        if source.empty:
            continue
        id_col = _find_col(source, "player_id")
        if not id_col or source[id_col].isna().all():
            id_col = _find_col(source, "gsis_id")
        if id_col and source[id_col].isna().all():
            id_col = None
        name_col = None
        for alias in ("player_display_name", "player_name", "full_name", "player_name_full"):
            candidate = _find_col(source, alias)
            if candidate and source[candidate].notna().any():
                name_col = candidate
                break
        team_col = _find_col(source, "team", "team_abbr", "recent_team", "team_abbrv")
        if not team_col or not (id_col or name_col):
            continue
        selected = source.copy()
        selected[team_col] = selected[team_col].astype(str).str.upper().map(lambda x: _TEAM_ABBR_ALIASES.get(x, x))
        selected = selected[selected[team_col].isin(selected_teams)]
        if selected.empty:
            continue
        season_col, week_col = _find_col(selected, "season"), _find_col(selected, "week")
        if season_col:
            selected[season_col] = pd.to_numeric(selected[season_col], errors="coerce")
            if (selected[season_col] == target_season).any():
                selected = selected[selected[season_col] == target_season]
            else:
                continue
        if week_col and not selected.empty:
            selected[week_col] = pd.to_numeric(selected[week_col], errors="coerce")
            max_week = selected.groupby(team_col)[week_col].transform("max")
            selected = selected[selected[week_col] == max_week]
        if set(selected[team_col].dropna().unique()) != selected_teams:
            continue
        id_map, name_map = {}, {}
        for _, row in selected.iterrows():
            team = str(row[team_col]).upper()
            if id_col and pd.notna(row.get(id_col)):
                id_map[str(row[id_col]).strip()] = team
            if name_col and pd.notna(row.get(name_col)):
                name_map[_norm(row[name_col])] = team
        if id_map or name_map:
            return id_map, name_map, True
    return {}, {}, False


def _fresh_player_injury_status(data, player_name, game):
    injuries = data.get("Injury reports", pd.DataFrame())
    if injuries.empty:
        return "No current dated report"
    name_col = _find_col(injuries, "full_name", "player_name", "player_display_name")
    date_col = _find_col(injuries, "date_modified", "report_date", "date")
    if not name_col or not date_col:
        return "No current dated report"
    rows = injuries[injuries[name_col].map(_norm) == _norm(player_name)].copy()
    if rows.empty:
        return "No current dated report"
    rows["_report_date"] = pd.to_datetime(rows[date_col], errors="coerce", utc=True)
    kickoff = pd.to_datetime(game.get("start_time"), errors="coerce", utc=True)
    if pd.isna(kickoff):
        kickoff = pd.Timestamp.now(tz="UTC")
    rows = rows[rows["_report_date"].between(kickoff - pd.Timedelta(days=10), kickoff)].sort_values("_report_date")
    if rows.empty:
        return "No current dated report"
    latest = rows.iloc[-1]
    fields = [c for c in rows.columns if any(term in str(c).lower() for term in ("status", "practice", "injury"))]
    detail = " | ".join(f"{c}: {latest[c]}" for c in fields if pd.notna(latest[c])) or "No status detail"
    return f"{detail} (reported {latest['_report_date']:%Y-%m-%d} UTC)"


def game_matchup_insights(data, game, top_n=3):
    """Summarize recent team style, player opportunity leaders, and defense allowed."""
    stats = data.get("Weekly player stats", pd.DataFrame()).copy()
    if stats.empty:
        return {"team_style": [], "leaders": [], "defense": [], "roster_source": "Weekly player stats unavailable"}
    home, away = str(game.get("home_abbr", "")).upper(), str(game.get("away_abbr", "")).upper()
    teams = {home, away}
    season_col, week_col = _find_col(stats, "season"), _find_col(stats, "week")
    team_col = _find_col(stats, "recent_team", "team")
    name_col = _find_col(stats, "player_display_name", "player_name")
    id_col, pos_col = _find_col(stats, "player_id"), _find_col(stats, "position")
    if not all([team_col, name_col]):
        return {"team_style": [], "leaders": [], "defense": [], "roster_source": "Player/team identifiers unavailable"}
    stats[team_col] = stats[team_col].astype(str).str.upper()
    current_data_season = None
    if season_col:
        stats[season_col] = pd.to_numeric(stats[season_col], errors="coerce")
        stats = stats[stats[season_col] == stats[season_col].max()].copy()
        current_data_season = int(stats[season_col].max()) if not stats.empty else None
    if week_col:
        stats[week_col] = pd.to_numeric(stats[week_col], errors="coerce")
    roster_ids, roster_names, roster_available = _current_roster_team_map(data, teams)
    roster_source = "Current-season weekly roster/depth-chart feed" if roster_available else "Current-season player logs (roster feed unavailable)"

    # Recent play-by-play gives the clearest team pass/run and efficiency split.
    style = []
    pbp = data.get("Play-by-play team-game context", pd.DataFrame()).copy()
    pbp_team = _find_col(pbp, "posteam", "recent_team", "team") if not pbp.empty else None
    pbp_season, pbp_week = _find_col(pbp, "season"), _find_col(pbp, "week")
    if pbp_team:
        pbp[pbp_team] = pbp[pbp_team].astype(str).str.upper()
        if pbp_season:
            pbp[pbp_season] = pd.to_numeric(pbp[pbp_season], errors="coerce")
            pbp = pbp[pbp[pbp_season] == pbp[pbp_season].max()]
        for team in (away, home):
            part = pbp[pbp[pbp_team] == team].copy()
            if pbp_week:
                part[pbp_week] = pd.to_numeric(part[pbp_week], errors="coerce")
                part = part.sort_values(pbp_week)
            recent = part.tail(8)
            row = {"Team": team, "Recent Games": len(recent), "Style Source": "Play-by-play, recent 8"}
            for label, aliases in [("Pass Rate", ("Pass Rate",)), ("EPA/Play", ("EPA/Play",)), ("Success Rate", ("Success Rate",)), ("Plays/Game", ("Plays",))]:
                col = _find_col(recent, *aliases)
                vals = pd.to_numeric(recent[col], errors="coerce").dropna() if col else pd.Series(dtype=float)
                row[label] = float(vals.mean()) if len(vals) else None
            row["Run Rate"] = 1.0 - row["Pass Rate"] if row["Pass Rate"] is not None else None
            style.append(row)
    if not style or not any(row.get("Recent Games") for row in style):
        attempts, carries = _find_col(stats, "attempts", "pass_attempts"), _find_col(stats, "carries", "rush_attempts")
        if season_col and week_col and attempts and carries:
            weekly = stats[stats[team_col].isin(teams)].groupby([season_col, week_col, team_col], as_index=False).agg(_pass=(attempts, "sum"), _rush=(carries, "sum"))
            style = []
            for team in (away, home):
                recent = weekly[weekly[team_col] == team].sort_values([season_col, week_col]).tail(8)
                total = recent["_pass"] + recent["_rush"]
                style.append({"Team": team, "Recent Games": len(recent),
                              "Pass Rate": float(recent["_pass"].sum() / total.sum()) if total.sum() else None,
                              "Run Rate": float(recent["_rush"].sum() / total.sum()) if total.sum() else None,
                              "EPA/Play": None, "Success Rate": None,
                              "Plays/Game": float(total.mean()) if len(total) else None,
                              "Style Source": "Player stats, recent 8"})

    if roster_available:
        roster_team = stats[id_col].astype(str).map(roster_ids) if id_col else pd.Series(index=stats.index, dtype=object)
        roster_team = roster_team.fillna(stats[name_col].map(_norm).map(roster_names))
        players = stats[roster_team.notna()].copy()
        players["_match_team"] = roster_team[roster_team.notna()]
    else:
        players = stats[stats[team_col].isin(teams)].copy()
        players["_match_team"] = players[team_col]
    players = players[players["_match_team"].isin(teams)]
    group_key = id_col or name_col
    leaders = []
    for metric, aliases in [
        ("Targets/Game", ("targets",)), ("Receptions/Game", ("receptions",)),
        ("Receiving Yards/Game", ("receiving_yards",)), ("Carries/Game", ("carries", "rush_attempts")),
        ("Rushing Yards/Game", ("rushing_yards",)), ("Pass Attempts/Game", ("attempts", "pass_attempts")),
        ("Passing Yards/Game", ("passing_yards",)),
    ]:
        stat = _find_col(players, *aliases)
        if not stat:
            continue
        records = []
        for (team, _), group in players.groupby(["_match_team", group_key], dropna=True):
            if week_col:
                sort_cols = [c for c in [season_col, week_col] if c]
                if sort_cols:
                    group = group.sort_values(sort_cols)
            recent = group.tail(5)
            vals = pd.to_numeric(recent[stat], errors="coerce").dropna()
            if len(vals) < 2 or float(vals.mean()) <= 0:
                continue
            player = str(recent[name_col].dropna().iloc[-1]) if recent[name_col].notna().any() else "Unknown"
            pos = str(recent[pos_col].dropna().iloc[-1]) if pos_col and recent[pos_col].notna().any() else "?"
            records.append({"Team": team, "Metric": metric, "Player": player, "Position": pos,
                            "Recent Avg/Game": round(float(vals.mean()), 1), "Games": len(vals)})
        for team in (away, home):
            leaders.extend(pd.DataFrame(records).query("Team == @team").nlargest(top_n, "Recent Avg/Game").to_dict("records") if records else [])

    defense = []
    opp_col = _find_col(stats, "opponent_team")
    if opp_col and season_col and week_col and pos_col:
        for metric, aliases, positions in [
            ("Receiving Yards Allowed", ("receiving_yards",), {"WR", "TE", "RB"}),
            ("Targets Allowed", ("targets",), {"WR", "TE", "RB"}),
            ("Rushing Yards Allowed", ("rushing_yards",), {"RB", "QB"}),
            ("Carries Allowed", ("carries", "rush_attempts"), {"RB", "QB"}),
        ]:
            stat = _find_col(stats, *aliases)
            if not stat:
                continue
            work = stats[stats[pos_col].astype(str).str.upper().isin(positions)].copy()
            work[stat] = pd.to_numeric(work[stat], errors="coerce").fillna(0)
            by_game = work.groupby([season_col, week_col, opp_col], as_index=False)[stat].sum()
            for team in (away, home):
                recent = by_game[by_game[opp_col].astype(str).str.upper() == team].sort_values([season_col, week_col]).tail(8)
                if len(recent):
                    defense.append({"Defense": team, "Metric": metric,
                                    "Recent Avg/Game": round(float(recent[stat].mean()), 1), "Games": len(recent)})
    watchlist = []
    for offense, defense_team in ((away, home), (home, away)):
        for role_metric, label, allowed_metric in (
            ("Targets/Game", "Receiving props to review", "Targets Allowed"),
            ("Carries/Game", "Rushing props to review", "Rushing Yards Allowed"),
        ):
            role_rows = [r for r in leaders if r["Team"] == offense and r["Metric"] == role_metric]
            allowed_rows = [r for r in defense if r["Defense"] == defense_team and r["Metric"] == allowed_metric]
            if role_rows:
                leader = max(role_rows, key=lambda r: r["Recent Avg/Game"])
                allowed = allowed_rows[0] if allowed_rows else {}
                watchlist.append({
                    "Offense": offense, "Player": leader["Player"], "Position": leader["Position"],
                    "Role to review": label, "Recent volume/game": leader["Recent Avg/Game"],
                    "Opponent": defense_team, "Opponent allowed/game": allowed.get("Recent Avg/Game", "N/A"),
                    "Allowed metric": allowed_metric,
                    "Current injury report": _fresh_player_injury_status(data, leader["Player"], game),
                })
    weather_ctx = context_brain.get_nfl_weather_context(home)
    return {"team_style": style, "leaders": leaders, "defense": defense,
            "watchlist": watchlist, "roster_source": roster_source, "data_season": current_data_season,
            "weather": weather_ctx["label"]}


def _recent_team_pass_rate(data, stats, team):
    """Recent team pass rate from play-by-play, falling back to weekly box stats."""
    pbp = data.get("Play-by-play team-game context", pd.DataFrame())
    team_col = _find_col(pbp, "posteam", "recent_team", "team") if not pbp.empty else None
    pass_col = _find_col(pbp, "Pass Rate") if team_col else None
    season_col, week_col = _find_col(pbp, "season"), _find_col(pbp, "week")
    if team_col and pass_col:
        frame = pbp[pbp[team_col].astype(str).str.upper() == str(team).upper()].copy()
        if season_col:
            frame[season_col] = pd.to_numeric(frame[season_col], errors="coerce")
            frame = frame[frame[season_col] == frame[season_col].max()]
        if week_col:
            frame[week_col] = pd.to_numeric(frame[week_col], errors="coerce")
            frame = frame.sort_values(week_col)
        values = pd.to_numeric(frame[pass_col], errors="coerce").dropna().tail(8)
        if len(values) >= 3:
            return float(values.mean())
    stats_team = _find_col(stats, "recent_team", "team")
    attempts, carries = _find_col(stats, "attempts", "pass_attempts"), _find_col(stats, "carries", "rush_attempts")
    s_col, w_col = _find_col(stats, "season"), _find_col(stats, "week")
    if all([stats_team, attempts, carries, s_col, w_col]):
        frame = stats[stats[stats_team].astype(str).str.upper() == str(team).upper()].copy()
        frame[s_col] = pd.to_numeric(frame[s_col], errors="coerce")
        frame[w_col] = pd.to_numeric(frame[w_col], errors="coerce")
        frame = frame[frame[s_col] == frame[s_col].max()]
        weekly = frame.groupby([s_col, w_col], as_index=False).agg(_pass=(attempts, "sum"), _rush=(carries, "sum")).sort_values(w_col).tail(8)
        total = weekly["_pass"].sum() + weekly["_rush"].sum()
        if len(weekly) >= 3 and total > 0:
            return float(weekly["_pass"].sum() / total)
    return None


def _league_pass_rate(data, stats):
    pbp = data.get("Play-by-play team-game context", pd.DataFrame())
    rate_col = _find_col(pbp, "Pass Rate") if not pbp.empty else None
    season_col = _find_col(pbp, "season") if rate_col else None
    if rate_col:
        frame = pbp.copy()
        if season_col:
            frame[season_col] = pd.to_numeric(frame[season_col], errors="coerce")
            frame = frame[frame[season_col] == frame[season_col].max()]
        rates = pd.to_numeric(frame[rate_col], errors="coerce").dropna()
        if len(rates):
            return float(rates.mean())
    attempts, carries = _find_col(stats, "attempts", "pass_attempts"), _find_col(stats, "carries", "rush_attempts")
    if attempts and carries:
        total_pass = pd.to_numeric(stats[attempts], errors="coerce").fillna(0).sum()
        total_rush = pd.to_numeric(stats[carries], errors="coerce").fillna(0).sum()
        if total_pass + total_rush > 0:
            return float(total_pass / (total_pass + total_rush))
    return 0.56


def model_projection_rows(data, game, selected_markets=None, sims=12000):
    """Build pre-odds NFL reference lines from real weekly player outcomes."""
    stats = data.get("Weekly player stats", pd.DataFrame()).copy()
    if stats.empty:
        return [], []
    name_col = _find_col(stats, "player_display_name", "player_name")
    id_col = _find_col(stats, "player_id")
    team_col = _find_col(stats, "recent_team", "team")
    pos_col = _find_col(stats, "position")
    season_col = _find_col(stats, "season")
    week_col = _find_col(stats, "week")
    if not all([name_col, id_col, team_col]):
        return [], []
    teams = {str(game.get("home_abbr", "")).upper(), str(game.get("away_abbr", "")).upper()}
    stats[team_col] = stats[team_col].astype(str).str.upper()
    roster_ids, roster_names, roster_available = _current_roster_team_map(data, teams)
    if roster_available:
        roster_team_for_row = stats[id_col].astype(str).map(roster_ids)
        if name_col:
            roster_team_for_row = roster_team_for_row.fillna(stats[name_col].map(_norm).map(roster_names))
        active = stats[roster_team_for_row.notna()].copy()
        if active.empty:
            return [], []
        active["_current_roster_team"] = roster_team_for_row[roster_team_for_row.notna()]
        sort_cols = [c for c in [season_col, week_col] if c]
        current_ids = active.sort_values(sort_cols).groupby(id_col, dropna=True).tail(1)
        roster_team_by_id = dict(zip(active[id_col].astype(str), active["_current_roster_team"]))
        roster_team_by_name = dict(zip(active[name_col].map(_norm), active["_current_roster_team"])) if name_col else {}
    else:
        active = stats[stats[team_col].isin(teams)].copy()
        if active.empty:
            return [], []
        if season_col:
            active[season_col] = pd.to_numeric(active[season_col], errors="coerce")
            active = active[active[season_col] == active[season_col].max()]
        current_ids = active.sort_values([c for c in [season_col, week_col] if c]).groupby(id_col, dropna=True).tail(1)
        roster_team_by_id, roster_team_by_name = {}, {}
    rows, candidates = [], []
    home, away = str(game.get("home_abbr", "")).upper(), str(game.get("away_abbr", "")).upper()
    weather_ctx = context_brain.get_nfl_weather_context(home)
    raw_spread = game.get("spread")
    league_pass_rate = _league_pass_rate(data, stats)
    team_pass_rates = {team: _recent_team_pass_rate(data, stats, team) for team in teams}
    for _, latest in current_ids.iterrows():
        player_id = latest[id_col]
        player = str(latest[name_col])
        team = roster_team_by_id.get(str(player_id), roster_team_by_name.get(_norm(player), str(latest[team_col]).upper()))
        position = str(latest[pos_col]) if pos_col and pd.notna(latest[pos_col]) else "?"
        opponent = away if team == home else home
        team_spread = raw_spread if (raw_spread is not None and team == home) else (-float(raw_spread) if raw_spread is not None else None)
        history = stats[stats[id_col].astype(str) == str(player_id)].copy()
        if season_col and week_col:
            history[season_col] = pd.to_numeric(history[season_col], errors="coerce")
            history[week_col] = pd.to_numeric(history[week_col], errors="coerce")
            history = history.sort_values([season_col, week_col])
        for market, stat_col in NFL_MARKET_STATS.items():
            if selected_markets and market not in selected_markets:
                continue
            if stat_col not in history:
                continue
            values = pd.to_numeric(history[stat_col], errors="coerce").dropna().to_numpy(dtype=float)
            if len(values) < 5 or not np.any(values > 0):
                continue
            snap_data = data.get("Snap counts", pd.DataFrame())
            baseline = _sim_market(history, stats, market, opponent, position, 0.5, sims=sims, snap_data=snap_data, player_id=player_id, team_pass_rate=team_pass_rates.get(team), league_pass_rate=league_pass_rate, weather_ctx=weather_ctx, spread_for_team=team_spread)
            if not baseline:
                continue
            if market == "Anytime TD":
                line = 0.5
            else:
                suggested = float(np.quantile(baseline["samples"], 0.30))
                line = max(0.5, round(suggested * 2.0) / 2.0)
            sim = _sim_market(history, stats, market, opponent, position, line, sims=sims, snap_data=snap_data, player_id=player_id, team_pass_rate=team_pass_rates.get(team), league_pass_rate=league_pass_rate, weather_ctx=weather_ctx, spread_for_team=team_spread)
            if not sim:
                continue
            model_over, model_under = normalize_two_way_probabilities(sim["p_over"], sim["p_under"])
            probability = model_over
            actual_l10 = _conditional_over_rate(values[-10:], line)
            actual_l15 = _conditional_over_rate(values[-15:], line)
            season_avg, season_label, season_games = _season_average(history, stat_col)
            prob_pct = round(probability * 100.0, 1)
            fair_probability = min(0.99, max(0.01, probability))
            fair_am = -round(fair_probability / (1.0 - fair_probability) * 100) if fair_probability >= 0.5 else round((1.0 - fair_probability) / fair_probability * 100)
            decimal = round(1.0 / fair_probability, 3)
            injury_status = _fresh_player_injury_status(data, player, game)
            row = {
                "Player": player, "Position": position, "Team": team, "Opponent": opponent,
                "Market": market, "Line": line, "Side": "Over", "Line Type": "Model estimate",
                "Milestone": "", "Projection": sim["projection"], "Sim. Probability": prob_pct,
                "Over Probability": prob_pct, "Under Probability": round(model_under * 100, 1),
                "Model Fair Odds": fair_am, "Estimated Edge": None, "L5 Avg": sim["last5"],
                "L10 Avg": sim["last10"], "Games": sim["games"], "L10 Hit": round(actual_l10 * 100, 1),
                "Effective Games": sim["effective_games"], "Projection Method": sim["projection_method"],
                "Recent Games": _recent_game_records(history, stat_col, limit=10),
                "Season Avg": season_avg, "Stat Season": season_label, "Season Games": season_games,
                "L15 Hit": round(actual_l15 * 100, 1), "Targets/Game": sim.get("Targets/Game"),
                "Carries/Game": sim.get("Carries/Game"), "Snap Share": None,
                "Injury Status": injury_status, "Opponent Factor": sim["opponent_factor"],
                "Roster Source": "Current-season roster/depth chart" if roster_available else "Latest available team stats",
                "Source": "Model-only: nflverse weekly logs; no sportsbook line",
                "Decimal": decimal, "Snapshot Age": "No sportsbook snapshot used",
                "Std Dev": round(float(np.std(sim["samples"])), 1), "_Samples": sim["samples"],
                "Fair Odds": fair_am,
            }
            rows.append(row)
            injury_blocks_candidate = any(term in injury_status.lower() for term in ("out", "doubtful", "injured reserve", "injury reserve"))
            if sim["games"] >= 5 and actual_l10 >= 0.40 and actual_l15 >= 0.35 and 55.0 <= prob_pct <= 95.0 and not injury_blocks_candidate:
                candidates.append(row)
    rows.sort(key=lambda r: (r["Sim. Probability"], r["Games"]), reverse=True)
    candidates.sort(key=lambda r: (r["Sim. Probability"], r["Games"]), reverse=True)
    return rows, candidates


def model_only_alt_candidates(data, game, min_am=-1200, max_am=800, selected_markets=None,
                              min_form_ratio=DEFAULT_MIN_RATIO, require_recent_clear=True):
    _, picks = model_projection_rows(data, game, selected_markets=selected_markets)
    low_am, high_am = min(min_am, max_am), max(min_am, max_am)
    out = []
    for row in picks:
        fair_am = int(row["Fair Odds"])
        if not (low_am <= fair_am <= high_am):
            continue
        form = _row_recent_form(row)
        if _nfl_form_rejection(
            row,
            row["Line"],
            min_ratio=min_form_ratio,
            require_recent_clear=require_recent_clear,
        ):
            continue
        pick_label = "Anytime TD (model Yes)" if row["Market"] == "Anytime TD" else f"Model Over {row['Line']:.1f} {row['Market']}"
        out.append({
            "Sport": "NFL", "Player": row["Player"], "Position": row["Position"], "Team": row["Team"],
            "Matchup": f"{game['away_abbr']} @ {game['home_abbr']}", "Script": "NFL model projection",
            "Market": row["Market"], "Alt Line Pick": pick_label,
            "Book Odds": f"{fair_am:+d} (model fair, not book odds)",
            "Fair Odds": f"{fair_am:+d}", "Source": "Model Est.", "Decimal": row["Decimal"],
            "Hit Prob %": row["Sim. Probability"], "EV Edge %": 0.0,
            "Star Bonus": _nfl_star_bonus(row),
            "Matchup Bonus": _nfl_matchup_bonus(row),
            "Form": form_label(form), "Form Bonus": (form or {}).get("score", 0.0),
            "Side": row["Side"], "_Line": row["Line"],
            "Real L10 Hit": f"{row['L10 Hit']}%", "Proj": row["Projection"],
            "L10": row["L10 Avg"], "L5": row["L5 Avg"],
            "Season Avg": row.get("Season Avg"), "Stat Season": row.get("Stat Season"),
            "Season Games": row.get("Season Games"), "Recent Games": row.get("Recent Games", []),
            "Context": f"{row['Position']} · {row['Games']} logged games · model-only line",
            "Projection Source": f"nflverse weekly outcomes + {row.get('Projection Method', 'bootstrap')}; no sportsbook odds used",
            "Snapshot Age": "Not used", "Snapshot Status": "Model-only",
        })
    return out


def analyze_game(data, game, lines, alt_lines=None, include_samples=False, selected_markets=None):
    stats = data.get("Weekly player stats", pd.DataFrame()).copy()
    if stats.empty:
        return [], [], {"error": "Weekly player stats are unavailable."}
    player_col = _find_col(stats, "player_display_name", "player_name")
    position_col = _find_col(stats, "position")
    team_col = _find_col(stats, "recent_team", "team")
    player_id_col = _find_col(stats, "player_id")
    player_row_indices = {}
    player_ids = {}
    if player_col:
        stats["_normalized_player"] = stats[player_col].map(_norm)
        player_row_indices = stats.groupby("_normalized_player", sort=False).indices
        if player_id_col:
            named_ids = stats.loc[
                stats[player_id_col].notna(), ["_normalized_player", player_id_col]
            ].drop_duplicates("_normalized_player", keep="last")
            player_ids = dict(zip(named_ids["_normalized_player"], named_ids[player_id_col]))
    game_summary = simulate_game(data, game)
    picks, all_rows = [], []
    home_abbr = str(game.get("home_abbr", "")).upper()
    away_abbr = str(game.get("away_abbr", "")).upper()
    weather_ctx = context_brain.get_nfl_weather_context(home_abbr)
    raw_spread = game.get("spread")
    roster_ids, roster_names, roster_available = _current_roster_team_map(data, {home_abbr, away_abbr})
    team_pass_rates = {team: _recent_team_pass_rate(data, stats, team) for team in (home_abbr, away_abbr)}
    league_pass_rate = _league_pass_rate(data, stats)
    line_items = []
    for key, line_obj in (lines or {}).items():
        if isinstance(key, tuple) and len(key) == 2 and key[1] in NFL_MARKET_STATS:
            if selected_markets and key[1] not in selected_markets:
                continue
            line_items.append((str(key[0]), str(key[1]), line_obj, False, None))
    for key, rungs in (alt_lines or {}).items():
        if not isinstance(key, tuple) or len(key) != 2 or key[1] not in NFL_MARKET_STATS:
            continue
        if selected_markets and key[1] not in selected_markets:
            continue
        for rung in rungs or []:
            line_items.append((str(key[0]), str(key[1]), rung, True, rung.get("milestone")))

    simulation_cache = {}
    for player_name, market, line_obj, is_alt, milestone in line_items:
        try:
            line = float(line_obj.get("line"))
        except (TypeError, ValueError, AttributeError):
            continue
        player_key = _norm(player_name)
        row_indices = player_row_indices.get(player_key)
        if row_indices is None:
            continue
        history = stats.iloc[row_indices]
        player_id = player_ids.get(player_key)
        if player_id is not None and player_id_col:
            history = history[history[player_id_col].astype(str) == str(player_id)]
        if history.empty:
            continue
        history = history.drop(columns=["_normalized_player"], errors="ignore").copy()
        pos = str(history[position_col].dropna().iloc[-1]) if position_col and history[position_col].notna().any() else "?"
        if roster_available:
            team = roster_ids.get(str(player_id), roster_names.get(_norm(player_name), ""))
            if not team:
                continue
        else:
            team = str(history[team_col].dropna().iloc[-1]).upper() if team_col and history[team_col].notna().any() else ""
        if team not in {home_abbr, away_abbr}:
            continue
        opponent = away_abbr if team == home_abbr else home_abbr if team == away_abbr else ""
        cache_key = (str(player_id or _norm(player_name)), market, opponent, pos)
        if cache_key not in simulation_cache:
            team_spread = raw_spread if (raw_spread is not None and team == home_abbr) else (-float(raw_spread) if raw_spread is not None else None)
            simulation_cache[cache_key] = _sim_market(
                history, stats, market, opponent, pos, line,
                snap_data=data.get("Snap counts", pd.DataFrame()),
                player_id=player_id,
                team_pass_rate=team_pass_rates.get(team),
                league_pass_rate=league_pass_rate,
                weather_ctx=weather_ctx,
                spread_for_team=team_spread,
            )
        base_sim = simulation_cache[cache_key]
        if not base_sim:
            continue
        sim = _sim_market_at_line(base_sim, history, market, line)
        try:
            over_odds = int(float(line_obj.get("am_odds") if is_alt else line_obj.get("over_odds")))
        except (TypeError, ValueError, AttributeError):
            over_odds = None
        try:
            under_odds = None if is_alt else int(float(line_obj.get("under_odds")))
        except (TypeError, ValueError, AttributeError):
            under_odds = None
        has_two_sided_price = (
            not is_alt
            and over_odds is not None
            and under_odds is not None
            and line_obj.get("_has_over_odds", True)
            and line_obj.get("_has_under_odds", True)
        )
        model_over, model_under = normalize_two_way_probabilities(sim["p_over"], sim["p_under"])
        market_fair_over = None
        if has_two_sided_price:
            market_fair_over, market_fair_under = devig_two_way_probabilities(over_odds, under_odds)
            over_probability = blend_with_market(model_over, market_fair_over)
            under_probability = blend_with_market(model_under, market_fair_under)
        else:
            over_probability, under_probability = model_over, model_under

        # Alternate props are over-only milestones; main props use the more likely side.
        side = "Over" if is_alt or over_probability >= under_probability else "Under"
        probability = over_probability if side == "Over" else under_probability
        has_selected_price = (
            line_obj.get("_has_over_odds", True) if side == "Over" else line_obj.get("_has_under_odds", True)
        ) if not is_alt else True
        odds_key = "am_odds" if is_alt else ("over_odds" if side == "Over" else "under_odds")
        odds_value = line_obj.get(odds_key) if isinstance(line_obj, dict) and has_selected_price else None
        try:
            odds = int(float(odds_value))
        except (TypeError, ValueError):
            odds = None
        implied = (100 / (odds + 100)) if odds and odds > 0 else (abs(odds) / (abs(odds) + 100) if odds else None)
        edge = (probability - implied) if implied is not None else None
        # Estimate up-to-date snap share and surface injury report without guessing a numeric adjustment.
        snap = data.get("Snap counts", pd.DataFrame())
        snap_id = _find_col(snap, "player_id") if not snap.empty else None
        snap_share_col = _find_col(snap, "offense_pct", "offense_snap_pct", "offense_pct_snap") if not snap.empty else None
        snap_share = None
        if snap_id and snap_share_col and player_id is not None:
            player_snaps = snap[snap[snap_id].astype(str) == str(player_id)]
            snap_season = _find_col(player_snaps, "season")
            if snap_season and not player_snaps.empty:
                last_season = pd.to_numeric(player_snaps[snap_season], errors="coerce").max()
                player_snaps = player_snaps[pd.to_numeric(player_snaps[snap_season], errors="coerce") == last_season]
            snap_week = _find_col(player_snaps, "week")
            if snap_week:
                player_snaps = player_snaps.assign(_week=pd.to_numeric(player_snaps[snap_week], errors="coerce")).sort_values("_week")
            shares = pd.to_numeric(player_snaps[snap_share_col], errors="coerce").dropna()
            snap_share = round(float(shares.tail(8).mean()) * (100 if shares.max() <= 1 else 1), 1) if len(shares) else None
        injuries = data.get("Injury reports", pd.DataFrame())
        injury_name_col = _find_col(injuries, "full_name", "player_name", "player_display_name") if not injuries.empty else None
        injury_status = "No dated current report"
        if injury_name_col:
            injury_rows = injuries[injuries[injury_name_col].map(_norm) == _norm(player_name)]
            report_date = _find_col(injury_rows, "date_modified", "report_date", "date")
            if report_date and not injury_rows.empty:
                injury_rows = injury_rows.assign(_date=pd.to_datetime(injury_rows[report_date], errors="coerce", utc=True))
                kickoff = pd.to_datetime(game.get("start_time"), errors="coerce", utc=True)
                if pd.isna(kickoff):
                    kickoff = pd.Timestamp.now(tz="UTC")
                cutoff = kickoff - pd.Timedelta(days=10)
                injury_rows = injury_rows[injury_rows["_date"].between(cutoff, kickoff)].sort_values("_date")
            elif not report_date:
                injury_rows = injury_rows.iloc[0:0]
            if not injury_rows.empty:
                last_report = injury_rows.iloc[-1]
                fields = [c for c in injury_rows.columns if any(term in str(c).lower() for term in ("status", "practice", "injury"))]
                detail = " | ".join(f"{c}: {last_report[c]}" for c in fields if pd.notna(last_report[c])) or "No status detail"
                report_stamp = last_report.get("_date")
                injury_status = f"{detail} (reported {report_stamp:%Y-%m-%d} UTC)" if pd.notna(report_stamp) else detail
        hit10 = sim["over_l10"] if side == "Over" else 1.0 - sim["over_l10"]
        hit15 = sim["over_l15"] if side == "Over" else 1.0 - sim["over_l15"]
        season_avg, season_label, season_games = _season_average(history, NFL_MARKET_STATS[market])
        row = {
            "Player": player_name, "Position": pos, "Team": team, "Opponent": opponent,
            "Market": market, "Line": line, "Side": side, "Line Type": "Alternate" if is_alt else "Main",
            "Milestone": milestone or "", "Projection": sim["projection"],
            "Sim. Probability": round(probability * 100, 1),
            "Base Model Probability": round((model_over if side == "Over" else model_under) * 100, 1),
            "Market Fair Probability": round(market_fair_over * 100, 1) if market_fair_over is not None else None,
            "Over Probability": round(over_probability * 100, 1),
            "Under Probability": round(under_probability * 100, 1), "Book Odds": odds,
            "Over Odds": over_odds, "Under Odds": under_odds,
            "Estimated Edge": round(edge * 100, 1) if edge is not None else None,
            "L5 Avg": sim["last5"], "L10 Avg": sim["last10"], "Games": sim["games"],
            "Effective Games": sim["effective_games"], "Projection Method": sim["projection_method"],
            "Recent Games": _recent_game_records(history, NFL_MARKET_STATS[market], limit=10),
            "Season Avg": season_avg, "Stat Season": season_label, "Season Games": season_games,
            "Std Dev": round(float(np.std(sim["samples"])), 1),
            "L10 Hit": round(hit10 * 100, 1), "L15 Hit": round(hit15 * 100, 1),
            "Targets/Game": sim.get("Targets/Game"), "Carries/Game": sim.get("Carries/Game"),
            "Snap Share": snap_share, "Injury Status": injury_status,
            "Opponent Factor": sim["opponent_factor"],
            "Source": "nflverse weekly player logs + FanDuel line",
            "Decimal": line_obj.get("dec_odds") if is_alt else (1.0 + odds / 100 if odds and odds > 0 else 1.0 + 100 / abs(odds) if odds else None),
            "Snapshot Age": line_obj.get("snapshot_age", "Saved FanDuel snapshot") if isinstance(line_obj, dict) else "Unavailable",
        }
        if include_samples:
            row["_Samples"] = sim["samples"]
        all_rows.append(row)
        min_hit = 60.0 if is_alt else 56.0
        if side == "Over" and sim["games"] >= 5 and hit10 >= 0.50 and hit15 >= 0.46 and probability >= min_hit / 100 and edge is not None and edge >= 0:
            picks.append(row)
    all_rows.sort(key=lambda r: (r["Estimated Edge"] if r["Estimated Edge"] is not None else -999, r["Sim. Probability"]), reverse=True)
    picks.sort(key=lambda r: (r["Estimated Edge"] if r["Estimated Edge"] is not None else -999, r["Sim. Probability"]), reverse=True)
    return all_rows, picks, game_summary


def _row_recent_form(row):
    """Recent-form summary for a row produced by analyze_game().

    `_recent_game_records` returns oldest-first, so the chronological helper is
    used rather than recent_form directly.
    """
    records = row.get("Recent Games") or []
    values = [
        record.get("Value")
        for record in records
        if isinstance(record, dict) and record.get("Value") is not None
    ]
    return recent_form_chronological(values)


def _nfl_form_rejection(row, line, min_ratio=DEFAULT_MIN_RATIO, require_recent_clear=True):
    """NFL-tailored recent form rejection.

    Unlike NBA (70-80 games/season), NFL seasons are 17 games with high weekly game-script variance.
    If a player cleared the line in at least 2 of their last 3 games (or 2 of 2),
    a single off-game does not disqualify them. Only reject if they cleared fewer than 2.
    """
    form = _row_recent_form(row)
    if not form or not form.get("reliable"):
        return None
    try:
        line_value = float(line)
    except (TypeError, ValueError):
        return None

    records = row.get("Recent Games") or []
    values = [
        float(record["Value"])
        for record in records
        if isinstance(record, dict) and record.get("Value") is not None
    ]
    recent_3 = values[-3:] if len(values) >= 3 else values
    clears_3 = sum(1 for v in recent_3 if v >= line_value)

    if require_recent_clear and len(recent_3) >= 2:
        if clears_3 < 2:
            return (
                f"recent form: cleared only {clears_3} of last {len(recent_3)} games "
                f"(needed at least 2; recent values: {recent_3})"
            )

    from form_utils import CONFIRM_RATIO
    if clears_3 < 2 and form["ratio3"] <= min_ratio and form["ratio5"] <= CONFIRM_RATIO:
        return (
            f"declining form: L3 {form['l3_mean']:g} vs L10 {form['base_mean']:g} "
            f"({form['ratio3'] * 100:.0f}%)"
        )
    return None


def _nfl_star_bonus(row):
    """Ranking bonus for primary focal points (stars/starters) and penalty for depth players."""
    pos = str(row.get("Position", "")).upper()
    targets = float(row.get("Targets/Game") or 0.0)
    carries = float(row.get("Carries/Game") or 0.0)
    snap = row.get("Snap Share")
    snap_pct = float(snap) if snap is not None else None

    # Elite primary focal points (WR1/TE1 7+ targets, RB1 14+ carries, starting QB)
    if pos == "QB":
        return 5.0
    if pos in {"WR", "TE"} and (targets >= 7.0 or (snap_pct is not None and snap_pct >= 80.0 and targets >= 5.5)):
        return 6.0
    if pos == "RB" and (carries >= 14.0 or (snap_pct is not None and snap_pct >= 65.0 and carries >= 10.0)):
        return 6.0

    # Solid starters / co-leads (WR2 with 5+ targets, RB with 9+ carries)
    if pos in {"WR", "TE"} and targets >= 5.0:
        return 3.0
    if pos == "RB" and carries >= 9.0:
        return 3.0

    # Low-volume / rotational depth pieces (WR3/4 <3.5 targets, backup RB <6.0 carries)
    if pos in {"WR", "TE"} and targets < 3.5:
        return -6.0
    if pos == "RB" and carries < 6.0:
        return -6.0

    return 0.0


def _nfl_matchup_bonus(row):
    """Bonus or penalty based on opponent defense tendency against player's position."""
    opp_factor = float(row.get("Opponent Factor") or 1.0)
    return round(float(np.clip((opp_factor - 1.0) * 20.0, -4.0, 5.0)), 2)


def _sim_market_at_line(sim, history, market, line):
    stat_col = NFL_MARKET_STATS[market]
    samples = sim["samples"]
    n_eff = float(sim["effective_games"])
    over = float(np.mean(samples > line))
    under = float(np.mean(samples < line))
    denom = n_eff + 2.0
    result = dict(sim)
    result["p_over"] = (over * n_eff + 1.0) / denom
    result["p_under"] = (under * n_eff + 1.0) / denom
    result["p_push"] = max(0.0, 1.0 - result["p_over"] - result["p_under"])
    ordered = history
    season_col, week_col = _find_col(history, "season"), _find_col(history, "week")
    if season_col and week_col:
        ordered = history.assign(
            _season=pd.to_numeric(history[season_col], errors="coerce"),
            _week=pd.to_numeric(history[week_col], errors="coerce"),
        ).sort_values(["_season", "_week"])
    values = pd.to_numeric(ordered[stat_col], errors="coerce").dropna().to_numpy(dtype=float)
    result["over_l10"] = _conditional_over_rate(values[-10:], line)
    result["over_l15"] = _conditional_over_rate(values[-15:], line)
    return result


def verified_alt_candidates(data, game, main_lines, alt_lines, min_am, max_am, selected_markets=None, skip_questionable=True,
                            min_form_ratio=DEFAULT_MIN_RATIO, require_recent_clear=True):
    rows, _, _ = analyze_game(
        data, game, main_lines, alt_lines, selected_markets=selected_markets
    )
    low_am, high_am = min(min_am, max_am), max(min_am, max_am)
    candidates = []
    for row in rows:
        if selected_markets and row["Market"] not in selected_markets:
            continue
        injury_text = str(row.get("Injury Status", "")).lower()
        if skip_questionable and any(term in injury_text for term in ("questionable", "doubtful", "out", "limited")):
            continue
        if row["Side"] != "Over" or row["Book Odds"] is None or not (low_am <= row["Book Odds"] <= high_am):
            continue
        form = _row_recent_form(row)
        rejection = _nfl_form_rejection(
            row,
            row["Line"],
            min_ratio=min_form_ratio,
            require_recent_clear=require_recent_clear,
        )
        if rejection:
            continue
        is_alt = row["Line Type"] == "Alternate"
        l10_pct, l15_pct = row["L10 Hit"], row["L15 Hit"]
        model_hit = (
            0.55 * row.get("Base Model Probability", row["Sim. Probability"])
            + 0.45 * l10_pct
        )
        market_fair = row.get("Market Fair Probability")
        hit = (
            blend_with_market(model_hit / 100.0, market_fair / 100.0) * 100.0
            if not is_alt and market_fair is not None
            else model_hit
        )
        hit = round(hit, 1)
        if hit < (60 if is_alt else 56):
            continue
        if is_alt and hit < 60:
            continue
        # A finite simulation can report 100% hits. Keep that reported
        # probability, but cap only the fair-odds conversion so it stays finite.
        fair_hit = min(99.0, max(1.0, float(hit)))
        fair_am = round(-100 * fair_hit / (100 - fair_hit)) if fair_hit >= 50 else round(100 * (100 - fair_hit) / fair_hit)
        market_pick = "Anytime TD (Yes)" if row["Market"] == "Anytime TD" else f"Over {row['Line']:.1f} {row['Market']}" + (f" ({row['Milestone']})" if row["Milestone"] else "")
        star_bonus = _nfl_star_bonus(row)
        matchup_bonus = _nfl_matchup_bonus(row)
        candidates.append({
            "Sport": "NFL", "Player": row["Player"], "Position": row["Position"], "Team": row["Team"],
            "Matchup": f"{game['away_abbr']} @ {game['home_abbr']}", "Script": "NFL Data Lab",
            "Market": row["Market"], "Alt Line Pick": market_pick,
            "Book Odds": f"{row['Book Odds']:+d}",
            "Fair Odds": f"{fair_am:+d}",
            "Source": "FanDuel US feed", "Decimal": row["Decimal"] or (1.0 + 100 / abs(row["Book Odds"])),
            "Hit Prob %": hit, "EV Edge %": round(hit - 100 * (abs(row["Book Odds"]) / (abs(row["Book Odds"]) + 100) if row["Book Odds"] < 0 else 100 / (row["Book Odds"] + 100)), 1),
            "Side": row["Side"], "_Line": row["Line"],
            "Star Bonus": star_bonus, "Matchup Bonus": matchup_bonus,
            "Real L10 Hit": f"{l10_pct:.0f}%", "Proj": row["Projection"],
            "Form": form_label(form), "Form Bonus": (form or {}).get("score", 0.0),
            "L10": row["L10 Avg"], "L5": row["L5 Avg"],
            "Season Avg": row.get("Season Avg"), "Stat Season": row.get("Stat Season"),
            "Season Games": row.get("Season Games"), "Recent Games": row.get("Recent Games", []),
            "Context": f"{row['Position']} · {row['Games']} logged games · injury: {row['Injury Status']}",
            "Projection Source": f"nflverse logs + {row.get('Projection Method', 'bootstrap')} · opponent factor {row['Opponent Factor']}",
            "Snapshot Age": row["Snapshot Age"], "Snapshot Status": "Saved snapshot",
        })
    return candidates


def simulate_game(data, game, sims=20000):
    schedules = data.get("Schedules and scores", pd.DataFrame())
    if schedules.empty:
        return {"message": "Schedule score history unavailable."}
    home_col, away_col = _find_col(schedules, "home_team"), _find_col(schedules, "away_team")
    hs_col, as_col = _find_col(schedules, "home_score"), _find_col(schedules, "away_score")
    if not all([home_col, away_col, hs_col, as_col]):
        return {"message": "Historical team score columns unavailable."}
    home, away = str(game.get("home_abbr", "")).upper(), str(game.get("away_abbr", "")).upper()
    df = schedules.copy()
    df[hs_col], df[as_col] = pd.to_numeric(df[hs_col], errors="coerce"), pd.to_numeric(df[as_col], errors="coerce")
    date_col = _find_col(df, "gameday", "game_date", "date")
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.sort_values(date_col)
    h_for = df.loc[df[home_col].astype(str).str.upper() == home, hs_col].dropna().tail(12).to_numpy(dtype=float)
    h_against = df.loc[df[away_col].astype(str).str.upper() == home, as_col].dropna().tail(12).to_numpy(dtype=float)
    a_for = df.loc[df[away_col].astype(str).str.upper() == away, as_col].dropna().tail(12).to_numpy(dtype=float)
    a_against = df.loc[df[home_col].astype(str).str.upper() == away, hs_col].dropna().tail(12).to_numpy(dtype=float)
    if min(map(len, [h_for, h_against, a_for, a_against])) < 3:
        return {"message": "Not enough completed team games to simulate this matchup."}
    weather_ctx = context_brain.get_nfl_weather_context(home)
    h_mu = ((h_for.mean() + a_against.mean()) / 2) + (weather_ctx["total_pts_adj"] * 0.5)
    a_mu = ((a_for.mean() + h_against.mean()) / 2) + (weather_ctx["total_pts_adj"] * 0.5)
    rng = np.random.default_rng(20261120)
    hs = np.maximum(0, rng.normal(h_mu, max(7, np.std(np.r_[h_for, a_against])), sims))
    ass = np.maximum(0, rng.normal(a_mu, max(7, np.std(np.r_[a_for, h_against])), sims))
    result = {
        "home_mean": round(float(h_mu), 1), "away_mean": round(float(a_mu), 1),
        "home_win": round(float(np.mean(hs > ass)) * 100, 1), "expected_total": round(float(h_mu + a_mu), 1),
        "sample_games": min(len(h_for), len(h_against), len(a_for), len(a_against)),
        "weather": weather_ctx["label"],
        "method": "20,000 score simulations from each team's recent offense, opponent defense, and stadium weather",
    }
    spread, total_line = game.get("spread"), game.get("over_under")
    try:
        result["home_spread"] = float(spread)
        result["home_cover"] = round(float(np.mean(hs + float(spread) > ass)) * 100, 1)
    except (TypeError, ValueError):
        result["home_spread"], result["home_cover"] = None, None
    try:
        result["total_line"] = float(total_line)
        result["total_over"] = round(float(np.mean(hs + ass > float(total_line))) * 100, 1)
    except (TypeError, ValueError):
        result["total_line"], result["total_over"] = None, None
    pbp = data.get("Play-by-play team-game context", pd.DataFrame())
    pbp_team = _find_col(pbp, "posteam") if not pbp.empty else None
    if pbp_team:
        for side, team in [("home", home), ("away", away)]:
            recent = pbp[pbp[pbp_team].astype(str).str.upper() == team].tail(12)
            if not recent.empty:
                for label in ["EPA/Play", "Plays", "Pass Rate", "Success Rate"]:
                    col = _find_col(recent, label)
                    if col:
                        value = pd.to_numeric(recent[col], errors="coerce").mean()
                        result[f"{side}_{label.lower().replace('/', '_').replace(' ', '_')}"] = round(float(value), 3) if pd.notna(value) else None
    return result
