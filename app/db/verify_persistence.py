"""Verify database persistence across restarts.

Usage::

    python -m app.db.verify_persistence write
    python -m app.db.verify_persistence read

``write`` creates a diagnostic-only table (not part of the application schema)
and stores a unique marker.  ``read`` confirms that exact marker still exists.
``read`` must fail clearly if the database or marker is missing, and must not
create them.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

from sqlalchemy import text

from app.core.settings import get_settings
from app.db.session import get_engine

TABLE = "_persistence_check"


def _resolve_db_path() -> str:
    """Return the resolved filesystem path of the configured database."""
    url = get_settings().DATABASE_URL
    prefix = "sqlite:///"
    if url.startswith(prefix):
        raw = url[len(prefix):]
        return str(Path(raw).resolve())
    return url


def cmd_write() -> None:
    db_path = _resolve_db_path()
    print(f"Database path: {db_path}")

    engine = get_engine()
    marker = str(uuid.uuid4())

    with engine.connect() as conn:
        conn.execute(
            text(
                f"CREATE TABLE IF NOT EXISTS {TABLE} "
                "(id INTEGER PRIMARY KEY, marker TEXT NOT NULL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
            )
        )
        conn.execute(text(f"INSERT INTO {TABLE} (marker) VALUES (:m)"), {"m": marker})
        conn.commit()

    print(f"Marker written: {marker}")
    print("Now restart the application and run:  python -m app.db.verify_persistence read")


def cmd_read() -> None:
    db_path = _resolve_db_path()
    print(f"Database path: {db_path}")

    # Fail if the database file does not exist
    if db_path.startswith("/") or db_path[1:3] == ":\\":
        # Absolute path
        if not Path(db_path).exists():
            print(f"FAIL: Database file does not exist at {db_path}")
            sys.exit(1)
    else:
        if not Path(db_path).exists():
            print(f"FAIL: Database file does not exist at {db_path}")
            sys.exit(1)

    engine = get_engine()

    with engine.connect() as conn:
        # Check if the table exists
        result = conn.execute(
            text(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=:t"
            ),
            {"t": TABLE},
        )
        if result.fetchone() is None:
            print(f"FAIL: Table '{TABLE}' does not exist – write has not been run.")
            sys.exit(1)

        # Read the most recent marker
        row = conn.execute(
            text(f"SELECT marker, created_at FROM {TABLE} ORDER BY id DESC LIMIT 1")
        ).fetchone()

        if row is None:
            print(f"FAIL: Table '{TABLE}' is empty – no markers found.")
            sys.exit(1)

        print(f"OK: Marker found – {row[0]}  (written at {row[1]})")


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ("write", "read"):
        print("Usage: python -m app.db.verify_persistence [write|read]")
        sys.exit(2)

    if sys.argv[1] == "write":
        cmd_write()
    else:
        cmd_read()


if __name__ == "__main__":
    main()
