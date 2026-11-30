"""SQLAlchemy engine and session infrastructure.

Design decisions
----------------
* WAL mode, foreign keys, and sqlite-specific connect_args are only applied
  when the DATABASE_URL uses the SQLite dialect.
* The database parent directory is created eagerly at engine-creation time so
  the first connection does not fail with a missing-directory error.
* Both relative sqlite URLs (sqlite:///data/app.db) and absolute volume mounts
  (sqlite:////data/app.db) are properly handled.
* ``get_db`` is a FastAPI dependency that yields a session and can be
  overridden in tests.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import event, create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.settings import get_settings

logger = logging.getLogger(__name__)

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def _sqlite_path_from_url(url: str) -> str | None:
    """Extract the filesystem path from a sqlite:/// URL, or None."""
    # sqlite:////data/app.db  -> /data/app.db  (absolute on Linux / Railway)
    # sqlite:///data/app.db   -> data/app.db   (relative local)
    prefix = "sqlite:///"
    if url.startswith(prefix):
        return url[len(prefix):]
    return None


def _ensure_parent_dir(db_path: str | None) -> None:
    if db_path is None:
        return
    parent = Path(db_path).parent
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        logger.warning("Could not create database directory %s", parent)


def _apply_sqlite_pragmas(dbapi_conn, _connection_record) -> None:  # noqa: ANN001
    """Set WAL mode and enable foreign keys on every new raw SQLite connection."""
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.close()


def create_app_engine(database_url: str) -> Engine:
    """Create and configure a SQLAlchemy engine for the given database URL.

    Applies SQLite-specific connect_args, WAL mode, foreign keys, and parent
    directory creation only when using SQLite.
    """
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {}
    if is_sqlite:
        connect_args["check_same_thread"] = False
        db_path = _sqlite_path_from_url(database_url)
        _ensure_parent_dir(db_path)

    engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
    )

    if is_sqlite:
        event.listen(engine, "connect", _apply_sqlite_pragmas)

    return engine


def reset_engine() -> None:
    """Dispose and clear the cached application engine and sessionmaker.

    Allows tests to isolate engines without breaking subsequent calls to
    get_engine() or /health.
    """
    global _engine, _SessionLocal
    if _engine is not None:
        try:
            _engine.dispose()
        except Exception as exc:
            logger.warning("Error disposing engine during reset: %s", exc)
        _engine = None
    _SessionLocal = None


def get_engine() -> Engine:
    """Return the application-wide SQLAlchemy engine (created once)."""
    global _engine
    if _engine is not None:
        return _engine

    settings = get_settings()
    _engine = create_app_engine(settings.DATABASE_URL)
    return _engine


def get_session_local() -> sessionmaker[Session]:
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=get_engine()
        )
    return _SessionLocal


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency – yields a database session, closes on exit."""
    session = get_session_local()()
    try:
        yield session
    finally:
        session.close()
