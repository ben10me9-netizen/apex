import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_FILENAME = "advanced_betting_engine.db"


def get_database_path() -> Path:
    """Resolve the shared SQLite path without creating or opening the file."""
    configured_path = os.environ.get("ABE_DATABASE_PATH")
    if not configured_path:
        return PROJECT_ROOT / DATABASE_FILENAME

    path = Path(configured_path).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()
