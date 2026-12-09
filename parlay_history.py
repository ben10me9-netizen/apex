"""Local SQLite ledger for confirmed bets and their individual picks."""
from __future__ import annotations

import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional


DB_PATH = Path("parlay_history.sqlite3")
TICKET_RESULTS = ("WON", "LOST", "PUSH", "VOID")
LEG_RESULTS = ("WON", "LOST", "PUSH", "VOID")


def _connect(db_path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _create_tables(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS parlay_tickets (
            ticket_id TEXT PRIMARY KEY,
            placed_at TEXT NOT NULL,
            bet_type TEXT NOT NULL,
            leg_count INTEGER NOT NULL,
            wager REAL NOT NULL,
            total_american TEXT NOT NULL,
            total_decimal REAL NOT NULL,
            combined_hit_probability REAL NOT NULL,
            potential_payout REAL NOT NULL,
            sportsbook TEXT NOT NULL DEFAULT 'Unknown',
            result TEXT NOT NULL DEFAULT 'PENDING',
            actual_payout REAL,
            settled_at TEXT
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS parlay_legs (
            ticket_id TEXT NOT NULL REFERENCES parlay_tickets(ticket_id),
            leg_number INTEGER NOT NULL,
            placed_at TEXT NOT NULL,
            sport TEXT NOT NULL,
            matchup TEXT NOT NULL,
            player TEXT NOT NULL,
            market TEXT NOT NULL,
            line TEXT NOT NULL,
            pick TEXT NOT NULL,
            odds_american INTEGER NOT NULL,
            odds_decimal REAL NOT NULL,
            hit_probability REAL NOT NULL,
            source TEXT NOT NULL,
            projection_source TEXT NOT NULL DEFAULT 'Unknown',
            snapshot_age TEXT NOT NULL DEFAULT 'Unknown',
            result TEXT NOT NULL DEFAULT 'PENDING',
            PRIMARY KEY (ticket_id, leg_number)
        )
        """
    )
    ticket_columns = {row[1] for row in connection.execute("PRAGMA table_info(parlay_tickets)")}
    if "sportsbook" not in ticket_columns:
        connection.execute("ALTER TABLE parlay_tickets ADD COLUMN sportsbook TEXT NOT NULL DEFAULT 'Unknown'")
    leg_columns = {row[1] for row in connection.execute("PRAGMA table_info(parlay_legs)")}
    if "projection_source" not in leg_columns:
        connection.execute("ALTER TABLE parlay_legs ADD COLUMN projection_source TEXT NOT NULL DEFAULT 'Unknown'")
    if "snapshot_age" not in leg_columns:
        connection.execute("ALTER TABLE parlay_legs ADD COLUMN snapshot_age TEXT NOT NULL DEFAULT 'Unknown'")


def _parse_pick(pick: str) -> tuple[str, str, str]:
    parts = re.split(r"\s+[—–]\s+", pick, maxsplit=1)
    player = parts[0].strip() if len(parts) == 2 else ""
    selection = parts[1].strip() if len(parts) == 2 else pick.strip()
    total_match = re.search(
        r"\b(over|under)\s+(-?\d+(?:\.\d+)?)\s*(.*)$",
        selection,
        re.IGNORECASE,
    )
    if total_match:
        side, line, market = total_match.groups()
        return player, f"{side.title()} {market.strip()}".strip(), line
    if selection.upper().endswith(" ML") or selection.upper() == "MONEYLINE":
        return player, "Moneyline", ""
    spread_match = re.search(r"([+-]\d+(?:\.\d+)?)\s*$", selection)
    if spread_match:
        return player, "Spread", spread_match.group(1)
    return player, selection, ""


def log_bet_ticket(
    slip_legs: list[dict],
    wager: float,
    total_american: str,
    total_decimal: float,
    combined_hit_probability: float,
    bet_type: str = "Parlay",
    sportsbook: str = "Unknown",
    db_path: Path = DB_PATH,
    placed_at: Optional[str] = None,
) -> str:
    if not slip_legs:
        raise ValueError("A bet ticket must contain at least one leg")
    if wager <= 0 or total_decimal <= 0:
        raise ValueError("Wager and decimal odds must be greater than zero")
    if not 0 <= combined_hit_probability <= 100:
        raise ValueError("Combined hit probability must be between 0 and 100")
    if bet_type not in {"Parlay", "Straight"}:
        raise ValueError("Bet type must be Parlay or Straight")
    if bet_type == "Straight" and len(slip_legs) != 1:
        raise ValueError("A straight ticket must contain exactly one pick")
    if not str(sportsbook).strip():
        raise ValueError("Sportsbook is required")

    timestamp = placed_at or datetime.now().astimezone().isoformat(timespec="seconds")
    ticket_id = str(uuid.uuid4())
    connection = _connect(db_path)
    try:
        with connection:
            _create_tables(connection)
            connection.execute(
                """
                INSERT INTO parlay_tickets (
                    ticket_id, placed_at, bet_type, leg_count, wager,
                    total_american, total_decimal, combined_hit_probability,
                    potential_payout, sportsbook
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    timestamp,
                    bet_type,
                    len(slip_legs),
                    float(wager),
                    str(total_american),
                    float(total_decimal),
                    float(combined_hit_probability),
                    round(float(wager) * float(total_decimal), 2),
                    str(sportsbook).strip(),
                ),
            )
            for index, leg in enumerate(slip_legs, start=1):
                pick = str(leg["pick"]).strip()
                player, market, line = _parse_pick(pick)
                connection.execute(
                    """
                    INSERT INTO parlay_legs (
                        ticket_id, leg_number, placed_at, sport, matchup,
                        player, market, line, pick, odds_american, odds_decimal,
                        hit_probability, source, projection_source, snapshot_age
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket_id,
                        index,
                        timestamp,
                        str(leg.get("sport", "")),
                        str(leg.get("matchup", "")),
                        player,
                        market,
                        line,
                        pick,
                        int(leg["am_odds"]),
                        float(leg["dec_odds"]),
                        float(leg.get("hit_prob", 0)),
                        str(leg.get("source", "")),
                        str(leg.get("projection_source", "Unknown")),
                        str(leg.get("snapshot_age", "Unknown")),
                    ),
                )
    finally:
        connection.close()
    return ticket_id


def log_parlay_ticket(
    slip_legs: list[dict],
    wager: float,
    total_american: str,
    total_decimal: float,
    combined_hit_probability: float,
    db_path: Path = DB_PATH,
    placed_at: Optional[str] = None,
    sportsbook: str = "Unknown",
) -> str:
    """Compatibility wrapper for older parlay callers."""
    return log_bet_ticket(
        slip_legs,
        wager,
        total_american,
        total_decimal,
        combined_hit_probability,
        bet_type="Parlay",
        sportsbook=sportsbook,
        db_path=db_path,
        placed_at=placed_at,
    )


def get_parlay_tickets(db_path: Path = DB_PATH) -> list[dict]:
    connection = _connect(db_path)
    try:
        _create_tables(connection)
        connection.commit()
        return [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM parlay_tickets ORDER BY placed_at DESC, ticket_id DESC"
            )
        ]
    finally:
        connection.close()


def get_parlay_legs(ticket_id: str, db_path: Path = DB_PATH) -> list[dict]:
    connection = _connect(db_path)
    try:
        _create_tables(connection)
        connection.commit()
        return [
            dict(row)
            for row in connection.execute(
                """
                SELECT * FROM parlay_legs
                WHERE ticket_id = ?
                ORDER BY leg_number
                """,
                (ticket_id,),
            )
        ]
    finally:
        connection.close()


def settle_parlay_ticket(
    ticket_id: str,
    result: str,
    actual_payout: Optional[float],
    leg_results: list[str],
    db_path: Path = DB_PATH,
) -> None:
    normalized_result = result.strip().upper()
    normalized_leg_results = [value.strip().upper() for value in leg_results]
    if normalized_result not in TICKET_RESULTS:
        raise ValueError(f"Result must be one of: {', '.join(TICKET_RESULTS)}")
    if any(value not in LEG_RESULTS for value in normalized_leg_results):
        raise ValueError(f"Each leg result must be one of: {', '.join(LEG_RESULTS)}")
    if actual_payout is not None and actual_payout < 0:
        raise ValueError("Actual payout cannot be negative")

    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    connection = _connect(db_path)
    try:
        with connection:
            _create_tables(connection)
            ticket = connection.execute(
                "SELECT result FROM parlay_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            if ticket is None:
                raise ValueError("Parlay ticket was not found")
            if ticket["result"] != "PENDING":
                raise ValueError("This parlay ticket has already been settled")

            legs = connection.execute(
                "SELECT leg_number FROM parlay_legs WHERE ticket_id = ? ORDER BY leg_number",
                (ticket_id,),
            ).fetchall()
            if len(legs) != len(normalized_leg_results):
                raise ValueError("Provide a result for every leg")

            connection.execute(
                """
                UPDATE parlay_tickets
                SET result = ?, actual_payout = ?, settled_at = ?
                WHERE ticket_id = ?
                """,
                (normalized_result, float(actual_payout) if actual_payout is not None else None, timestamp, ticket_id),
            )
            connection.executemany(
                """
                UPDATE parlay_legs SET result = ?
                WHERE ticket_id = ? AND leg_number = ?
                """,
                [
                    (leg_result, ticket_id, leg["leg_number"])
                    for leg, leg_result in zip(legs, normalized_leg_results)
                ],
            )
    finally:
        connection.close()


def get_calibration_report(db_path: Path = DB_PATH) -> dict:
    """Compute settled leg calibration buckets, Brier score, and ticket ROI."""
    connection = _connect(db_path)
    try:
        _create_tables(connection)
        tickets = connection.execute(
            "SELECT result, wager, actual_payout FROM parlay_tickets WHERE result IN ('WON', 'LOST', 'PUSH')"
        ).fetchall()
        legs = connection.execute(
            "SELECT hit_probability, result, sport, market FROM parlay_legs WHERE result IN ('WON', 'LOST')"
        ).fetchall()
    finally:
        connection.close()

    total_wagered = sum(float(t["wager"] or 0.0) for t in tickets)
    total_returned = sum(
        float(t["actual_payout"] or 0.0) if t["result"] == "WON"
        else (float(t["wager"] or 0.0) if t["result"] == "PUSH" else 0.0)
        for t in tickets
    )
    net_profit = round(total_returned - total_wagered, 2)
    roi_pct = round((net_profit / total_wagered) * 100.0, 2) if total_wagered > 0 else 0.0

    buckets_def = [
        ("50-60%", 50.0, 60.0),
        ("60-70%", 60.0, 70.0),
        ("70-80%", 70.0, 80.0),
        ("80-90%", 80.0, 90.0),
        ("90%+", 90.0, 101.0),
    ]
    buckets = []
    brier_terms = []
    for leg in legs:
        p = max(0.01, min(0.99, float(leg["hit_probability"] or 50.0) / 100.0))
        y = 1.0 if leg["result"] == "WON" else 0.0
        brier_terms.append((p - y) ** 2)

    for label, lo, hi in buckets_def:
        matched = [
            leg for leg in legs
            if lo <= float(leg["hit_probability"] or 0.0) < hi
        ]
        if matched:
            pred_avg = round(sum(float(m["hit_probability"]) for m in matched) / len(matched), 1)
            actual_pct = round((sum(1 for m in matched if m["result"] == "WON") / len(matched)) * 100.0, 1)
            buckets.append({
                "bucket": label,
                "count": len(matched),
                "predicted_pct": pred_avg,
                "actual_pct": actual_pct,
                "gap_pct": round(actual_pct - pred_avg, 1),
            })
        else:
            buckets.append({
                "bucket": label,
                "count": 0,
                "predicted_pct": None,
                "actual_pct": None,
                "gap_pct": None,
            })

    return {
        "settled_tickets": len(tickets),
        "won_tickets": sum(1 for t in tickets if t["result"] == "WON"),
        "lost_tickets": sum(1 for t in tickets if t["result"] == "LOST"),
        "total_wagered": round(total_wagered, 2),
        "net_profit": net_profit,
        "roi_pct": roi_pct,
        "settled_legs": len(legs),
        "brier_score": round(sum(brier_terms) / len(brier_terms), 4) if brier_terms else None,
        "buckets": buckets,
    }

