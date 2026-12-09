"""Recent-form analysis for player prop selection.

Why this exists
---------------
The prop engine scores an alternate line with a plain last-10 hit rate:

    hits_in_last_10 / 10

Every game counts the same, so a player who averaged 20 over the season and
has put up 10, 11, 15 in his last three games still shows a 90% hit rate on a
9.5 line. That is how a cooling veteran gets priced as a near-lock while a
player on a hot streak is ignored. Season-to-date counts are also badly
distorted early in a season, when a player's cold first four games weigh the
same as last night.

This module answers a different question: *is the player's recent output still
at the level that made this leg look safe?* It is deliberately dependency-free
so it can be unit-tested without numpy/pandas.

Series are newest-first, matching props_engine.get_player_gamelog_analysis(),
which builds last15 = raw_logs[:15] from the ESPN feed.
"""

FORM_WINDOW = 3          # games treated as "recent"
BASE_WINDOW = 10         # games used as the baseline
MIN_SAMPLE = 5           # below this we do not judge form at all
DEFAULT_MIN_RATIO = 0.80  # L3 must be at least this share of the L10 baseline
CONFIRM_RATIO = 0.95      # ...and the L5 must confirm the drop (no single-game noise)
MAX_BONUS = 8.0           # ranking bonus cap (points of "Hit Prob %")
BONUS_SCALE = 20.0        # bonus = (ratio3 - 1) * BONUS_SCALE, clipped


def _mean(values):
    values = list(values)
    return sum(values) / float(len(values)) if values else 0.0


def recent_form(values, window=FORM_WINDOW, base_window=BASE_WINDOW, min_sample=MIN_SAMPLE):
    """Summarise a newest-first stat series.

    Returns None when there is nothing to look at. Returns a dict whose
    ``reliable`` flag is False when the sample is too small to judge.
    """
    series = []
    for value in values or []:
        try:
            series.append(float(value))
        except (TypeError, ValueError):
            continue
    if not series:
        return None

    base = series[:base_window]
    recent = series[:window]
    five = series[: window + 2]

    base_mean = _mean(base)
    recent_mean = _mean(recent)
    five_mean = _mean(five)
    reliable = len(series) >= min_sample and base_mean > 0.0

    if reliable:
        ratio3 = recent_mean / base_mean
        ratio5 = five_mean / base_mean
    else:
        ratio3 = ratio5 = 1.0

    declining = bool(reliable and ratio3 <= DEFAULT_MIN_RATIO and ratio5 <= CONFIRM_RATIO)

    if not reliable:
        trend = "Unknown"
    elif ratio3 >= 1.10:
        trend = "Rising"
    elif declining or ratio3 <= 0.85:
        trend = "Falling"
    else:
        trend = "Steady"

    bonus = 0.0
    if reliable:
        bonus = max(-MAX_BONUS, min(MAX_BONUS, (ratio3 - 1.0) * BONUS_SCALE))

    return {
        "sample": len(series),
        "reliable": reliable,
        "last": round(series[0], 2),
        "recent": recent,
        "l3_mean": round(recent_mean, 2),
        "l5_mean": round(five_mean, 2),
        "base_mean": round(base_mean, 2),
        "ratio3": round(ratio3, 3),
        "ratio5": round(ratio5, 3),
        "recent_low": min(recent),
        "recent_high": max(recent),
        "declining": declining,
        "trend": trend,
        "score": round(bonus, 2),
    }


def recent_form_chronological(values, window=FORM_WINDOW, base_window=BASE_WINDOW, min_sample=MIN_SAMPLE):
    """Same as :func:`recent_form` for series stored oldest-first.

    The NFL layer's ``_recent_game_records`` sorts by (season, week) and returns
    oldest-to-newest, the opposite of the NBA game-log feed.
    """
    series = list(values or [])
    return recent_form(
        list(reversed(series)),
        window=window,
        base_window=base_window,
        min_sample=min_sample,
    )


def form_rejection(form, line, min_ratio=DEFAULT_MIN_RATIO, require_recent_clear=True):
    """Return a human-readable reason to reject this leg, or None to keep it.

    Two independent checks:

    1. ``require_recent_clear``: the player must have cleared the *same line*
       at least once in his last three games. This is the failure mode that
       matters most for an alternate line -- if the line is genuinely safe, a
       bad night should still clear it. It is skipped when the sample is too
       small to say anything.
    2. Declining form: the last-3 average is at or below ``min_ratio`` of the
       L10 baseline *and* the L5 confirms the slide, so a single off game does
       not disqualify an otherwise steady player.
    """
    if not form or not form.get("reliable"):
        return None
    try:
        line_value = float(line)
    except (TypeError, ValueError):
        return None

    recent_vals = form.get("recent") or []
    if require_recent_clear and recent_vals:
        recent_clears = sum(1 for v in recent_vals if v > line_value)
        min_required_clears = 2 if len(recent_vals) >= 3 else 1
        if recent_clears < min_required_clears:
            return (
                f"recent form: cleared {line_value:g} in only {recent_clears}/{len(recent_vals)} recent games"
            )
    elif require_recent_clear and form.get("recent_high", 0) < line_value:
        return (
            f"recent form: did not clear {line_value:g} in recent games (high {form['recent_high']:g})"
        )
    if form["ratio3"] <= min_ratio and form["ratio5"] <= CONFIRM_RATIO:
        return (
            f"declining form: L3 {form['l3_mean']:g} vs L10 {form['base_mean']:g} "
            f"({form['ratio3'] * 100:.0f}%)"
        )
    return None


def form_label(form):
    """Short display label, e.g. ``Rising L3 28.7 / L10 22.4``."""
    if not form:
        return "Unavailable"
    if not form.get("reliable"):
        return f"Unknown (sample {form.get('sample', 0)})"
    return (
        f"{form['trend']} L3 {form['l3_mean']:g} / L10 {form['base_mean']:g} "
        f"({form['ratio3'] * 100:.0f}%)"
    )
