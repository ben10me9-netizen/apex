"""AI Matchup and Injury Intelligence Engine for Advanced Betting Engine.

Uses Groq LLMs to analyze injury reports, lineup confirmations, and team context
to produce quantitative score adjustments for Monte Carlo simulation.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
from typing import Any

from groq import Groq
import requests

logger = logging.getLogger(__name__)

_TEAM_DIRECTORY_CACHE: dict[str, dict[str, str]] = {}

SPORT_ADJ_BOUNDS: dict[str, tuple[float, float]] = {
    "NBA": (-8.0, 4.0),
    "CBB": (-8.0, 4.0),
    "NFL": (-7.0, 3.0),
    "CFB": (-8.0, 4.0),
    "NHL": (-1.2, 0.8),
}


def _norm_team_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(name).lower()).strip()


def _load_espn_team_directory(espn_sport_path: str) -> dict[str, str]:
    """Fetch and cache a lookup table mapping normalized team names/abbrs to ESPN numeric IDs."""
    cached = _TEAM_DIRECTORY_CACHE.get(espn_sport_path)
    if cached is not None:
        return cached

    lookup: dict[str, str] = {}
    url = f"https://site.api.espn.com/apis/site/v2/sports/{espn_sport_path}/teams?limit=500"
    try:
        data = requests.get(url, timeout=8).json()
        for sport_block in data.get("sports", []):
            for league_block in sport_block.get("leagues", []):
                for entry in league_block.get("teams", []):
                    team = entry.get("team", entry)
                    team_id = str(team.get("id", "")).strip()
                    if not team_id:
                        continue
                    aliases = [
                        team.get("displayName"),
                        team.get("shortDisplayName"),
                        team.get("name"),
                        team.get("nickname"),
                        team.get("abbreviation"),
                        f"{team.get('location', '')} {team.get('name', '')}",
                    ]
                    for alias in aliases:
                        if alias:
                            key = _norm_team_key(alias)
                            if key and key not in lookup:
                                lookup[key] = team_id
    except Exception as exc:
        logger.warning(
            "Failed fetching ESPN team directory for %s: %s", espn_sport_path, exc
        )

    _TEAM_DIRECTORY_CACHE[espn_sport_path] = lookup
    return lookup


def resolve_espn_team_id(espn_sport_path: str, team_identifier: str | int) -> str:
    """Resolve a team display name, nickname, abbreviation, or numeric ID to an ESPN team ID."""
    raw = str(team_identifier).strip()
    if raw.isdigit():
        return raw

    directory = _load_espn_team_directory(espn_sport_path)
    norm = _norm_team_key(raw)
    if norm in directory:
        return directory[norm]

    # Try last token (e.g., 'Lakers' from 'LA Lakers') as a secondary lookup in the directory
    tokens = norm.split()
    if tokens and tokens[-1] in directory:
        return directory[tokens[-1]]

    return raw.lower()


def clamp_adjustment(sport: str, value: Any) -> float:
    """Validate and clamp an LLM score adjustment to realistic sport-specific bounds."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numeric):
        return 0.0
    low, high = SPORT_ADJ_BOUNDS.get(sport.upper(), (-6.0, 3.0))
    return round(max(low, min(high, numeric)), 2)


def get_live_injuries(espn_sport_path: str) -> dict[str, str]:
    """Fetch live ESPN injury reports for teams."""
    url = f"https://site.api.espn.com/apis/site/v2/sports/{espn_sport_path}/injuries"
    injury_map: dict[str, str] = {}
    try:
        data = requests.get(url, timeout=8).json()
        for team_block in data.get("injuries", []):
            team_name = team_block.get("displayName", "")
            notes = []
            for inj in team_block.get("injuries", [])[:6]:
                athlete = inj.get("athlete", {}).get("displayName", "Player")
                status = inj.get("status", "")
                detail = inj.get("shortComment", "")
                if status in ["Out", "Doubtful", "Questionable", "Day-To-Day"]:
                    notes.append(f"{athlete} ({status}: {detail})")
            if notes:
                injury_map[team_name] = "; ".join(notes)
    except Exception as exc:
        logger.debug("Failed fetching ESPN injuries for %s: %s", espn_sport_path, exc)
    return injury_map


def get_team_stats(
    espn_sport_path: str, team_id: str | int, default_points: float
) -> tuple[float, float]:
    """Fetch average points scored (PF) and allowed (PA) per game."""
    resolved_id = resolve_espn_team_id(espn_sport_path, team_id)
    url = f"https://site.api.espn.com/apis/site/v2/sports/{espn_sport_path}/teams/{resolved_id}"
    try:
        resp = requests.get(url, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        items = data.get("team", {}).get("record", {}).get("items", [])
        if items:
            stats = {
                s["name"]: float(s["value"])
                for s in items[0].get("stats", [])
                if "value" in s
            }
            pf = stats.get("avgPointsFor")
            pa = stats.get("avgPointsAgainst")
            if pf and pa and pf > 0 and pa > 0:
                return float(pf), float(pa)
    except Exception as exc:
        logger.warning(
            "ESPN team stats fallback to default (%.1f) for %s / %s (resolved=%s): %s",
            default_points,
            espn_sport_path,
            team_id,
            resolved_id,
            exc,
        )
    return default_points, default_points


class AIInjuryAdjuster:
    """Quantitative AI injury and lineup analyzer powered by Groq."""

    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.enabled = bool(self.api_key and "your_" not in self.api_key.lower())
        self.client = Groq(api_key=self.api_key) if self.enabled else None

    def analyze_matchup(
        self,
        sport: str,
        home_team: str,
        away_team: str,
        home_injuries: str,
        away_injuries: str,
    ) -> tuple[float, float, str]:
        """Estimate net point adjustment for home and away teams.

        Returns: (home_adjustment, away_adjustment, summary_reason)
        """
        if not self.enabled or not self.client:
            return 0.0, 0.0, "Statistical baseline (AI key not set)"

        if not home_injuries and not away_injuries:
            return 0.0, 0.0, "Full healthy lineups"

        prompt = f"""
You are a sharp quantitative sports bettor analyzing {sport} injuries for {away_team} @ {home_team}.
- {home_team} injuries: {home_injuries or 'None reported'}
- {away_team} injuries: {away_injuries or 'None reported'}

Estimate the net point/goal impact on each team's expected game total.
Negative adjustment if key starters are Out or Doubtful.
Keep adjustments realistic:
- NBA: -1.0 to -4.5 per star player out.
- NFL: -1.0 to -4.0 for QB/star playmaker.
- NHL: -0.2 to -0.6 for starting goalie or top line scorer.
- CBB/CFB: -1.5 to -5.0 for key player.

Return ONLY a valid JSON object with keys:
{{"home_adj": float, "away_adj": float, "summary": "brief max 12 word summary"}}
"""
        models = [
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b",
        ]
        for model in models:
            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    max_tokens=150,
                )
                payload = json.loads(resp.choices[0].message.content)
                h_adj = clamp_adjustment(sport, payload.get("home_adj", 0.0))
                a_adj = clamp_adjustment(sport, payload.get("away_adj", 0.0))
                summary = str(payload.get("summary", "Adjusted for injuries"))[:140]
                return h_adj, a_adj, summary
            except Exception as exc:
                logger.debug("Groq model %s failed: %s", model, exc)
                continue

        return 0.0, 0.0, "AI adjustment fallback"
