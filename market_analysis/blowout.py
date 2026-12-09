from __future__ import annotations

from math import isfinite


def evaluate_blowout_risk(
    *,
    league: str,
    spread_line: float | None,
    enabled: bool = True,
) -> dict:
    if league.lower() not in {"nba", "nfl"}:
        raise ValueError("league must be nba or nfl")
    if spread_line is not None:
        if isinstance(spread_line, bool) or not isfinite(float(spread_line)):
            raise ValueError("spread_line must be finite or None")

    if not enabled:
        return {
            "enabled": False,
            "risk": "not_evaluated",
            "threshold": None,
            "action": "No blowout adjustment is applied.",
        }

    threshold = 12.0 if league.lower() == "nba" else 14.0
    if spread_line is None:
        return {
            "enabled": True,
            "risk": "unknown",
            "threshold": threshold,
            "action": "No projection adjustment because a real spread is unavailable.",
        }

    favorite_magnitude = abs(float(spread_line))
    if favorite_magnitude >= threshold:
        return {
            "enabled": True,
            "risk": "high",
            "threshold": threshold,
            "action": (
                "Increase uncertainty and exclude player props only if a supported "
                "usage/minutes adjustment is available."
            ),
        }
    return {
        "enabled": True,
        "risk": "lower",
        "threshold": threshold,
        "action": "No automatic exclusion; retain normal uncertainty.",
    }
