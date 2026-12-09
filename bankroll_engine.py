"""Apex Quant v3.0 — Bankroll & Portfolio Kelly Risk Management Engine.

Provides persistent user bankroll configuration, fractional Kelly bet sizing
(Conservative 0.15x, Balanced 0.25x, Aggressive 0.50x, or Flat Units), per-bet
3% caps, same-game correlated exposure discounts, and 10% daily slate exposure
guardrails.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
BANKROLL_CONFIG_FILE = ROOT / "bankroll_config.json"

RISK_PROFILES: dict[str, dict[str, Any]] = {
    "conservative": {
        "label": "Conservative (0.15x Kelly)",
        "kelly_mult": 0.15,
        "max_bet_pct": 0.02,
        "max_daily_exposure_pct": 0.08,
    },
    "balanced": {
        "label": "Balanced (0.25x Kelly · Default)",
        "kelly_mult": 0.25,
        "max_bet_pct": 0.03,
        "max_daily_exposure_pct": 0.10,
    },
    "aggressive": {
        "label": "Aggressive (0.50x Kelly)",
        "kelly_mult": 0.50,
        "max_bet_pct": 0.05,
        "max_daily_exposure_pct": 0.15,
    },
    "flat": {
        "label": "Flat Units (Tier 1: 2u · Tier 2: 1u · Tier 3: 0.5u)",
        "kelly_mult": 0.0,
        "max_bet_pct": 0.03,
        "max_daily_exposure_pct": 0.10,
    },
}

DEFAULT_CONFIG: dict[str, Any] = {
    "bankroll": 1000.0,
    "risk_profile": "balanced",
    "unit_size": 20.0,
    "max_bet_pct": 0.03,
    "max_daily_exposure_pct": 0.10,
}


def _am_to_dec(am_odds: int | float) -> float:
    am = float(am_odds)
    if am >= 100.0:
        return 1.0 + (am / 100.0)
    if am <= -100.0:
        return 1.0 + (100.0 / abs(am))
    return 1.91


def get_bankroll_config(config_path: Path | str = BANKROLL_CONFIG_FILE) -> dict[str, Any]:
    """Load persisted bankroll configuration or return safe defaults."""
    p = Path(config_path)
    cfg = dict(DEFAULT_CONFIG)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cfg.update(raw)
        except Exception:
            pass
    profile = str(cfg.get("risk_profile") or "balanced").lower()
    if profile not in RISK_PROFILES:
        profile = "balanced"
    cfg["risk_profile"] = profile
    cfg["bankroll"] = max(10.0, float(cfg.get("bankroll", 1000.0) or 1000.0))
    cfg["unit_size"] = max(1.0, float(cfg.get("unit_size", round(cfg["bankroll"] * 0.02, 2)) or 20.0))
    cfg["max_bet_pct"] = min(0.10, max(0.005, float(cfg.get("max_bet_pct", RISK_PROFILES[profile]["max_bet_pct"]))))
    cfg["max_daily_exposure_pct"] = min(
        0.30, max(0.02, float(cfg.get("max_daily_exposure_pct", RISK_PROFILES[profile]["max_daily_exposure_pct"])))
    )
    cfg["profile_meta"] = RISK_PROFILES[profile]
    return cfg


def update_bankroll_config(
    updates: dict[str, Any],
    config_path: Path | str = BANKROLL_CONFIG_FILE,
) -> dict[str, Any]:
    """Update and persist user bankroll settings."""
    cfg = get_bankroll_config(config_path)
    if "risk_profile" in updates:
        rp = str(updates["risk_profile"]).lower()
        if rp in RISK_PROFILES:
            cfg["risk_profile"] = rp
            cfg["max_bet_pct"] = RISK_PROFILES[rp]["max_bet_pct"]
            cfg["max_daily_exposure_pct"] = RISK_PROFILES[rp]["max_daily_exposure_pct"]
    if "bankroll" in updates and updates["bankroll"] is not None:
        cfg["bankroll"] = max(10.0, float(updates["bankroll"]))
        if "unit_size" not in updates:
            cfg["unit_size"] = round(cfg["bankroll"] * 0.02, 2)
    if "unit_size" in updates and updates["unit_size"] is not None:
        cfg["unit_size"] = max(1.0, float(updates["unit_size"]))
    if "max_bet_pct" in updates and updates["max_bet_pct"] is not None:
        cfg["max_bet_pct"] = min(0.10, max(0.005, float(updates["max_bet_pct"])))
    if "max_daily_exposure_pct" in updates and updates["max_daily_exposure_pct"] is not None:
        cfg["max_daily_exposure_pct"] = min(0.30, max(0.02, float(updates["max_daily_exposure_pct"])))

    to_save = {k: cfg[k] for k in ("bankroll", "risk_profile", "unit_size", "max_bet_pct", "max_daily_exposure_pct")}
    Path(config_path).write_text(json.dumps(to_save, indent=2), encoding="utf-8")
    return get_bankroll_config(config_path)


def size_single_bet(
    hit_prob_pct: float,
    american_odds: int | float,
    cfg: dict[str, Any] | None = None,
    tier: str | None = None,
    same_game_count: int = 0,
) -> dict[str, Any]:
    """Compute recommended stake, units, Kelly %, and guardrail notes for one bet."""
    c = cfg or get_bankroll_config()
    bankroll = float(c["bankroll"])
    profile = str(c["risk_profile"])
    unit = float(c["unit_size"])
    max_bet_pct = float(c["max_bet_pct"])
    kelly_mult = float(RISK_PROFILES[profile]["kelly_mult"])

    p = max(0.01, min(0.99, float(hit_prob_pct) / 100.0))
    dec = _am_to_dec(american_odds)
    b = max(0.05, dec - 1.0)
    full_kelly = max(0.0, (p * b - (1.0 - p)) / b)

    notes: list[str] = []
    if profile == "flat":
        t_low = str(tier or "").lower()
        units = 2.0 if "tier 1" in t_low else (1.0 if "tier 2" in t_low else 0.5)
        raw_stake = units * unit
        stake_pct = raw_stake / bankroll
        if stake_pct > max_bet_pct:
            raw_stake = bankroll * max_bet_pct
            stake_pct = max_bet_pct
            notes.append(f"Capped at {max_bet_pct*100:.1f}% max bet")
    else:
        stake_pct = full_kelly * kelly_mult
        if same_game_count > 0:
            # Correlated same-game exposure discount
            discount = 1.0 / (1.0 + 0.35 * same_game_count)
            stake_pct *= discount
            notes.append(f"Same-game correlation trim ({discount:.0%})")
        if stake_pct > max_bet_pct:
            stake_pct = max_bet_pct
            notes.append(f"Capped at {max_bet_pct*100:.1f}% guardrail")
        raw_stake = bankroll * stake_pct

    # Minimum actionable floor if positive edge exists
    if full_kelly <= 0.0 and profile != "flat":
        raw_stake = 0.0
        stake_pct = 0.0
        notes.append("No positive Kelly edge (0 stake)")

    stake = round(raw_stake, 2)
    return {
        "recommended_stake": stake,
        "stake_units": round(stake / max(1.0, unit), 2),
        "stake_pct": round(stake_pct * 100.0, 2),
        "full_kelly_pct": round(full_kelly * 100.0, 2),
        "risk_profile": profile,
        "guardrail_note": " · ".join(notes) if notes else f"{RISK_PROFILES[profile]['label']}",
    }


def size_portfolio(
    picks: list[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Attach recommended stakes to a list of picks with daily exposure guardrails."""
    c = cfg or get_bankroll_config()
    bankroll = float(c["bankroll"])
    max_daily_pct = float(c["max_daily_exposure_pct"])
    max_daily_dollars = bankroll * max_daily_pct

    game_counts: dict[str, int] = defaultdict(int)
    sized_picks: list[dict[str, Any]] = []
    total_stake = 0.0

    for pick in picks:
        ev_key = str(pick.get("event_id") or pick.get("matchup") or "")
        s = size_single_bet(
            hit_prob_pct=float(pick.get("hit_prob_pct", 50.0)),
            american_odds=float(pick.get("american_odds", -110)),
            cfg=c,
            tier=pick.get("tier"),
            same_game_count=game_counts[ev_key],
        )
        if ev_key:
            game_counts[ev_key] += 1
        enriched = dict(pick)
        enriched["sizing"] = s
        sized_picks.append(enriched)
        total_stake += s["recommended_stake"]

    scaled = False
    scale_factor = 1.0
    if total_stake > max_daily_dollars and total_stake > 0:
        scaled = True
        scale_factor = max_daily_dollars / total_stake
        unit = float(c["unit_size"])
        for p in sized_picks:
            st = round(p["sizing"]["recommended_stake"] * scale_factor, 2)
            p["sizing"]["recommended_stake"] = st
            p["sizing"]["stake_units"] = round(st / max(1.0, unit), 2)
            p["sizing"]["stake_pct"] = round((st / bankroll) * 100.0, 2)
            p["sizing"]["guardrail_note"] = (
                f"Daily {max_daily_pct*100:.0f}% cap trim ({scale_factor:.0%})"
            )
        total_stake = round(sum(p["sizing"]["recommended_stake"] for p in sized_picks), 2)

    return {
        "bankroll": bankroll,
        "risk_profile": c["risk_profile"],
        "total_recommended_stake": round(total_stake, 2),
        "total_exposure_pct": round((total_stake / bankroll) * 100.0, 2),
        "max_daily_exposure_pct": round(max_daily_pct * 100.0, 1),
        "daily_cap_applied": scaled,
        "picks": sized_picks,
    }
