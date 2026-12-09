"""Read-only ESPN Core API athlete identity resolution."""

import argparse
from dataclasses import dataclass
import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import requests

from database.path import get_database_path
from sports_data.espn_client import ESPNClient

CORE_ROOT = "https://sports.core.api.espn.com/v2/sports"

NBA_SAMPLE_IDS = (
    "2284101",
    "2326307",
    "2451037",
    "2488826",
    "2489663",
    "2490089",
    "2490620",
    "2527963",
    "2528588",
    "2528693",
)

NFL_SAMPLE_IDS = (
    "10621",
    "11122",
    "11260",
    "11387",
    "12460",
    "12477",
    "13232",
    "13239",
    "13245",
    "13254",
)


class PlayerIdentityResolutionError(ValueError):
    """Raised for unsafe or malformed identity-resolution input."""


@dataclass(frozen=True)
class AthleteIdentity:
    league_key: str
    source_player_id: str
    espn_player_id: str
    guid: str | None
    display_name: str | None
    first_name: str | None
    last_name: str | None
    position: str | None
    birth_date: str | None
    college: str | None
    active_status: str | None
    raw_response: dict[str, Any]
    missing_metadata: tuple[str, ...]

    def proposed_player_record(self) -> dict[str, Any]:
        return {
            "espn_player_id": self.espn_player_id,
            "sport_key": self.league_key,
            "player_name": self.display_name,
            "primary_position": self.position,
            "status": self.active_status,
            "guid": self.guid,
            "birth_date": self.birth_date,
            "college": self.college,
        }


@dataclass(frozen=True)
class IdentityPreview:
    league_key: str
    source_player_id: str
    outcome: str
    identity: AthleteIdentity | None
    raw_response: dict[str, Any] | None
    conflict: str | None
    error: str | None


def validate_source_id(league_key: str, source_player_id: str) -> str:
    if league_key not in ("nba", "nfl"):
        raise PlayerIdentityResolutionError(
            f"Unsupported league {league_key!r}"
        )
    source_id = str(source_player_id).strip()
    if not source_id:
        raise PlayerIdentityResolutionError("Source player ID is empty")
    if not source_id.isdigit():
        return "invalid"
    return source_id


def core_athlete_url(league_key: str, source_player_id: str) -> str:
    validated = validate_source_id(league_key, source_player_id)
    if validated == "invalid":
        raise PlayerIdentityResolutionError(
            f"Invalid ESPN athlete ID {source_player_id!r}"
        )
    sport = "basketball" if league_key == "nba" else "football"
    return (
        f"{CORE_ROOT}/{sport}/leagues/{league_key}/athletes/{validated}"
    )


def _text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def parse_core_athlete(
    league_key: str,
    source_player_id: str,
    payload: dict[str, Any],
) -> AthleteIdentity:
    if not isinstance(payload, dict):
        raise PlayerIdentityResolutionError(
            "ESPN Core API response is not a JSON object"
        )

    athlete = payload.get("athlete") if isinstance(payload.get("athlete"), dict) else payload
    if not isinstance(athlete, dict):
        raise PlayerIdentityResolutionError(
            "ESPN Core API response has no athlete object"
        )

    returned_id = _text(athlete.get("id"))
    if returned_id != str(source_player_id):
        raise PlayerIdentityResolutionError(
            f"ESPN athlete ID mismatch: requested {source_player_id!r}, "
            f"returned {returned_id!r}"
        )

    uid = _text(athlete.get("uid"))
    ref = _text(athlete.get("$ref"))
    type_name = (_text(athlete.get("type")) or "").lower()
    if league_key == "nba":
        league_markers = (
            type_name == "basketball",
            uid is not None and ":l:46:" in uid,
            ref is not None and "/basketball/leagues/nba/" in ref,
        )
    else:
        league_markers = (
            type_name == "football",
            uid is not None and ":l:28:" in uid,
            ref is not None and "/football/leagues/nfl/" in ref,
        )
    if not any(league_markers):
        raise PlayerIdentityResolutionError(
            f"League mismatch: ESPN athlete {source_player_id!r} "
            f"does not validate as {league_key.upper()}"
        )

    position_value = athlete.get("position")
    if isinstance(position_value, dict):
        position = (
            _text(position_value.get("abbreviation"))
            or _text(position_value.get("displayName"))
            or _text(position_value.get("name"))
        )
    else:
        position = _text(position_value)

    college_value = athlete.get("college")
    if isinstance(college_value, dict):
        college = (
            _text(college_value.get("name"))
            or _text(college_value.get("displayName"))
            or _text(college_value.get("shortName"))
        )
    else:
        college = _text(college_value)

    active_status = None
    for key in ("status", "active", "isActive"):
        if key in athlete:
            value = athlete.get(key)
            if isinstance(value, dict):
                active_status = (
                    _text(value.get("name"))
                    or _text(value.get("description"))
                    or _text(value.get("type"))
                )
            elif isinstance(value, bool):
                active_status = "Active" if value else "Inactive"
            else:
                active_status = _text(value)
            if active_status:
                break

    missing = []
    display_name = _text(athlete.get("displayName")) or _text(athlete.get("fullName"))
    guid = _text(athlete.get("guid"))
    birth_date = _text(athlete.get("dateOfBirth"))
    if not display_name:
        missing.append("name")
    if not guid:
        missing.append("guid")
    if not position:
        missing.append("position")
    if not birth_date:
        missing.append("birth_date")
    if not college:
        missing.append("college")
    if not active_status:
        missing.append("active_status")

    return AthleteIdentity(
        league_key=league_key,
        source_player_id=source_player_id,
        espn_player_id=f"{league_key}:{source_player_id}",
        guid=guid,
        display_name=display_name,
        first_name=_text(athlete.get("firstName")),
        last_name=_text(athlete.get("lastName")),
        position=position,
        birth_date=birth_date,
        college=college,
        active_status=active_status,
        raw_response=payload,
        missing_metadata=tuple(missing),
    )


def resolve_identity(
    client: ESPNClient,
    league_key: str,
    source_player_id: str,
) -> tuple[IdentityPreview, dict[str, Any] | None]:
    validation = validate_source_id(league_key, source_player_id)
    if validation == "invalid":
        preview = IdentityPreview(
            league_key=league_key,
            source_player_id=source_player_id,
            outcome="invalid",
            identity=None,
            raw_response=None,
            conflict=None,
            error="Source player ID is not numeric",
        )
        return preview, None

    url = core_athlete_url(league_key, validation)
    try:
        payload = client.get(url)
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status == 404:
            outcome = "404"
            error = "ESPN Core API returned 404"
        elif status == 429:
            outcome = "rate_limited"
            error = "ESPN Core API rate limit"
        else:
            outcome = "http_error"
            error = f"ESPN Core API HTTP {status}"
        return (
            IdentityPreview(
                league_key=league_key,
                source_player_id=validation,
                outcome=outcome,
                identity=None,
                raw_response=None,
                conflict=None,
                error=error,
            ),
            None,
        )
    except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
        return (
            IdentityPreview(
                league_key=league_key,
                source_player_id=validation,
                outcome="transient_error",
                identity=None,
                raw_response=None,
                conflict=None,
                error=f"{type(exc).__name__}: {exc}",
            ),
            None,
        )
    except requests.exceptions.RequestException as exc:
        return (
            IdentityPreview(
                league_key=league_key,
                source_player_id=validation,
                outcome="request_error",
                identity=None,
                raw_response=None,
                conflict=None,
                error=f"{type(exc).__name__}: {exc}",
            ),
            None,
        )

    try:
        identity = parse_core_athlete(
            league_key,
            validation,
            payload,
        )
    except PlayerIdentityResolutionError as exc:
        if "League mismatch" in str(exc):
            outcome = "league_mismatch"
        elif "ID mismatch" in str(exc):
            outcome = "id_mismatch"
        else:
            outcome = "invalid_response"
        return (
            IdentityPreview(
                league_key=league_key,
                source_player_id=validation,
                outcome=outcome,
                identity=None,
                raw_response=payload,
                conflict=None,
                error=str(exc),
            ),
            payload,
        )

    return (
        IdentityPreview(
            league_key=league_key,
            source_player_id=validation,
            outcome="resolved",
            identity=identity,
            raw_response=payload,
            conflict=None,
            error=None,
        ),
        payload,
    )


def load_existing_player_conflicts(
    connection: sqlite3.Connection,
    previews: list[IdentityPreview],
) -> list[IdentityPreview]:
    result = []
    for preview in previews:
        if preview.identity is None:
            result.append(preview)
            continue
        espn_player_id = preview.identity.espn_player_id
        row = connection.execute(
            """SELECT player_id, sport_key, player_name, primary_position,
                      status, current_team_id
               FROM players
               WHERE espn_player_id = ?""",
            (espn_player_id,),
        ).fetchone()
        conflict = None
        if row is not None:
            if (row["player_name"] or "").strip().casefold() == "team placeholder":
                conflict = "conflicts with existing team placeholder"
            else:
                conflict = (
                    "ESPN athlete ID already exists as a real player "
                    f"(player_id={row['player_id']})"
                )
        result.append(
            IdentityPreview(
                league_key=preview.league_key,
                source_player_id=preview.source_player_id,
                outcome=preview.outcome,
                identity=preview.identity,
                raw_response=preview.raw_response,
                conflict=conflict,
                error=preview.error,
            )
        )
    return result


def cache_directory(database_path: str | Path | None = None) -> Path:
    path = Path(database_path).resolve() if database_path else get_database_path()
    return path.parent / "data" / "player_identity_cache"


def cache_file_for(
    league_key: str,
    source_player_id: str,
    database_path: str | Path | None = None,
) -> Path:
    directory = cache_directory(database_path) / league_key
    return directory / f"{source_player_id}.json"


def read_cached_preview(
    league_key: str,
    source_player_id: str,
    database_path: str | Path | None = None,
) -> dict[str, Any] | None:
    cache_file = cache_file_for(
        league_key,
        source_player_id,
        database_path,
    )
    if not cache_file.is_file():
        return None
    try:
        return json.loads(cache_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def write_cached_preview(
    league_key: str,
    source_player_id: str,
    cache_entry: dict[str, Any],
    database_path: str | Path | None = None,
) -> Path:
    cache_file = cache_file_for(
        league_key,
        source_player_id,
        database_path,
    )
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_file.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(cache_entry, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(cache_file)
    return cache_file


def cached_preview_to_identity_preview(
    league_key: str,
    source_player_id: str,
    cached: dict[str, Any],
) -> IdentityPreview:
    identity = None
    raw_response = cached.get("raw_response")
    if cached.get("outcome") == "resolved" and isinstance(raw_response, dict):
        try:
            identity = parse_core_athlete(
                league_key,
                source_player_id,
                raw_response,
            )
        except PlayerIdentityResolutionError as exc:
            return IdentityPreview(
                league_key=league_key,
                source_player_id=source_player_id,
                outcome="invalid_response",
                identity=None,
                raw_response=raw_response,
                conflict=None,
                error=str(exc),
            )
    return IdentityPreview(
        league_key=league_key,
        source_player_id=source_player_id,
        outcome=cached.get("outcome", "unknown"),
        identity=identity,
        raw_response=raw_response,
        conflict=cached.get("conflict"),
        error=cached.get("error"),
    )


def resolve_identity_cached(
    client: ESPNClient,
    league_key: str,
    source_player_id: str,
    database_path: str | Path | None = None,
) -> IdentityPreview:
    cached = read_cached_preview(
        league_key,
        source_player_id,
        database_path,
    )
    if cached is not None:
        return cached_preview_to_identity_preview(
            league_key,
            source_player_id,
            cached,
        )

    preview, raw_payload = resolve_identity(
        client,
        league_key,
        source_player_id,
    )
    cache_entry = {
        "league": league_key,
        "source_player_id": source_player_id,
        "outcome": preview.outcome,
        "error": preview.error,
        "raw_response": preview.raw_response,
    }
    write_cached_preview(
        league_key,
        source_player_id,
        cache_entry,
        database_path,
    )
    return preview


def build_import_preview(
    client: ESPNClient,
    ids_by_league: dict[str, list[str]],
    database_path: str | Path | None = None,
) -> dict[str, Any]:
    path = Path(database_path).resolve() if database_path else get_database_path()
    previews = []
    raw_audit = []
    for league_key in ("nba", "nfl"):
        for source_player_id in ids_by_league.get(league_key, []):
            preview, raw_payload = resolve_identity(
                client,
                league_key,
                source_player_id,
            )
            previews.append(preview)
            if raw_payload is not None:
                raw_audit.append(
                    {
                        "league": league_key,
                        "source_player_id": source_player_id,
                        "raw_json": json.dumps(
                            raw_payload,
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    }
                )

    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        previews = load_existing_player_conflicts(connection, previews)
    finally:
        connection.close()

    result = {"nba": {}, "nfl": {}}
    for league_key in ("nba", "nfl"):
        league_previews = [
            preview for preview in previews
            if preview.league_key == league_key
        ]
        resolved = [preview for preview in league_previews if preview.outcome == "resolved"]
        result[league_key] = {
            "requested": len(league_previews),
            "resolved": len(resolved),
            "404": sum(preview.outcome == "404" for preview in league_previews),
            "invalid": sum(preview.outcome == "invalid" for preview in league_previews),
            "league_mismatch": sum(preview.outcome == "league_mismatch" for preview in league_previews),
            "other_errors": sum(
                preview.outcome not in (
                    "resolved",
                    "404",
                    "invalid",
                    "league_mismatch",
                )
                for preview in league_previews
            ),
            "missing_metadata": sum(
                bool(preview.identity and preview.identity.missing_metadata)
                for preview in league_previews
            ),
            "database_conflicts": sum(
                preview.conflict is not None
                for preview in league_previews
            ),
            "proposed_player_records": [
                preview.identity.proposed_player_record()
                for preview in resolved
                if preview.conflict is None
            ],
            "details": [
                {
                    "source_player_id": preview.source_player_id,
                    "outcome": preview.outcome,
                    "missing_metadata": (
                        list(preview.identity.missing_metadata)
                        if preview.identity
                        else []
                    ),
                    "conflict": preview.conflict,
                    "error": preview.error,
                }
                for preview in league_previews
            ],
        }

    return {
        "dry_run": True,
        "database_path": str(path),
        "database_write_performed": False,
        "by_league": result,
        "raw_audit_preview": raw_audit,
    }


def build_full_import_preview(
    ids_by_league: dict[str, list[str]],
    database_path: str | Path | None = None,
    batch_size: int = 25,
    request_interval: float = 0.5,
    max_retries: int = 2,
) -> dict[str, Any]:
    if batch_size < 1:
        raise PlayerIdentityResolutionError("batch_size must be greater than zero")
    if request_interval < 0:
        raise PlayerIdentityResolutionError(
            "request_interval cannot be negative"
        )

    path = Path(database_path).resolve() if database_path else get_database_path()
    client = ESPNClient(
        timeout=15,
        max_retries=max_retries,
        request_interval=request_interval,
    )
    previews = []
    cache_hits = 0
    for league_key in ("nba", "nfl"):
        league_ids = list(dict.fromkeys(ids_by_league.get(league_key, [])))
        for start in range(0, len(league_ids), batch_size):
            batch = league_ids[start:start + batch_size]
            for source_player_id in batch:
                cached = read_cached_preview(
                    league_key,
                    source_player_id,
                    path,
                )
                if cached is not None:
                    cache_hits += 1
                preview = resolve_identity_cached(
                    client,
                    league_key,
                    source_player_id,
                    path,
                )
                previews.append(preview)
            time.sleep(request_interval)

    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        previews = load_existing_player_conflicts(connection, previews)
    finally:
        connection.close()

    report = {"nba": {}, "nfl": {}}
    proposed_records = []
    for league_key in ("nba", "nfl"):
        league_previews = [
            preview for preview in previews
            if preview.league_key == league_key
        ]
        resolved = [
            preview for preview in league_previews
            if preview.outcome == "resolved"
        ]
        proposed = [
            preview.identity.proposed_player_record()
            for preview in resolved
            if preview.identity is not None and preview.conflict is None
        ]
        proposed_records.extend(proposed)
        report[league_key] = {
            "requested": len(league_previews),
            "resolved": len(resolved),
            "404": sum(preview.outcome == "404" for preview in league_previews),
            "invalid": sum(preview.outcome == "invalid" for preview in league_previews),
            "transient_failure": sum(
                preview.outcome in (
                    "transient_error",
                    "request_error",
                    "rate_limited",
                    "http_error",
                )
                for preview in league_previews
            ),
            "league_mismatch": sum(
                preview.outcome == "league_mismatch"
                for preview in league_previews
            ),
            "id_mismatch": sum(
                preview.outcome == "id_mismatch"
                for preview in league_previews
            ),
            "invalid_response": sum(
                preview.outcome in ("invalid_response", "unknown")
                for preview in league_previews
            ),
            "existing_record_conflicts": sum(
                preview.conflict is not None
                for preview in league_previews
            ),
            "missing_metadata": sum(
                bool(preview.identity and preview.identity.missing_metadata)
                for preview in league_previews
            ),
            "proposed_records": len(proposed),
            "details": [
                {
                    "source_player_id": preview.source_player_id,
                    "espn_player_id": (
                        preview.identity.espn_player_id
                        if preview.identity
                        else f"{league_key}:{preview.source_player_id}"
                    ),
                    "outcome": preview.outcome,
                    "missing_metadata": (
                        list(preview.identity.missing_metadata)
                        if preview.identity
                        else []
                    ),
                    "conflict": preview.conflict,
                    "error": preview.error,
                }
                for preview in league_previews
            ],
        }

    preview_path = path.parent / "data" / "historical_player_identity_import_preview.json"
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_text(
        json.dumps(
            {
                "dry_run": True,
                "database_write_performed": False,
                "database_path": str(path),
                "cache_directory": str(cache_directory(path)),
                "cache_hits": cache_hits,
                "by_league": report,
                "proposed_player_records": proposed_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "dry_run": True,
        "database_write_performed": False,
        "database_path": str(path),
        "cache_directory": str(cache_directory(path)),
        "cache_hits": cache_hits,
        "preview_file": str(preview_path),
        "by_league": report,
        "proposed_player_records": proposed_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only ESPN historical player identity preview."
    )
    parser.add_argument("--nba", action="append", default=[])
    parser.add_argument("--nfl", action="append", default=[])
    args = parser.parse_args()
    nba_ids = args.nba or list(NBA_SAMPLE_IDS)
    nfl_ids = args.nfl or list(NFL_SAMPLE_IDS)
    client = ESPNClient(timeout=15, max_retries=2, request_interval=0.2)
    report = build_import_preview(
        client,
        {"nba": nba_ids, "nfl": nfl_ids},
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
