"""Tests for GET /health.

Tests do not read the real .env or make network calls.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.core import settings as settings_module
from app.core.runner import get_review_runner, reset_review_runner
from app.core.settings import Settings
from app.db.session import create_app_engine, get_db, reset_engine
from app.main import app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch):
    """Ensure tests never load .env and have isolated settings."""
    # Prevent Settings from reading .env file
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})
    # Reset singletons before test
    reset_engine()
    reset_review_runner()
    settings_module._settings = None
    yield
    # Reset singletons after test
    app.dependency_overrides.clear()
    reset_review_runner()
    reset_engine()
    settings_module._settings = None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_health_normal_configuration(tmp_path: Path, monkeypatch):
    """Normal configuration: engine built by app's own setup code gives 200."""
    db_file = tmp_path / "normal_test.db"
    db_url = f"sqlite:///{db_file}"
    engine = create_app_engine(db_url)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _get_test_db() -> Generator[Session, None, None]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _get_test_db

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings_module._settings = Settings(DATABASE_URL=db_url, GEMINI_API_KEY=None)

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["database"]["status"] == "ok"
        assert body["gemini"]["key_configured"] is False

    engine.dispose()


def test_health_failure_and_recovery(tmp_path: Path, monkeypatch):
    """Failure and recovery using real database check against real engine.

    Points an engine built by the app's setup code at a directory path,
    so SQLite cannot open it as a database file, causing SELECT 1 to fail with 503.
    Removing the directory and letting SQLite create the file confirms recovery to 200.
    """
    db_target = tmp_path / "fail_then_recover.db"
    # Create db_target as a directory so SQLite cannot open/write it as a DB file
    db_target.mkdir()

    db_url = f"sqlite:///{db_target}"
    engine = create_app_engine(db_url)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _get_test_db() -> Generator[Session, None, None]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    class _NoopRunner:
        def enqueue(self, run_id: str) -> None:
            return None

        async def recover_on_startup(self) -> tuple[list[str], list[str]]:
            return [], []

        async def shutdown(self) -> None:
            return None

    app.dependency_overrides[get_db] = _get_test_db
    # Isolate runtime /health DB-outage probe from startup recovery fail-closed behaviour
    app.dependency_overrides[get_review_runner] = lambda: _NoopRunner()
    settings_module._settings = Settings(DATABASE_URL=db_url, GEMINI_API_KEY=None)

    with TestClient(app) as client:
        # 1. Probe fails with 503 because target is a directory
        resp_fail = client.get("/health")
        assert resp_fail.status_code == 503
        body_fail = resp_fail.json()
        assert body_fail["status"] == "unhealthy"
        assert body_fail["database"]["status"] == "unavailable"
        assert body_fail["database"]["detail"] == "database check failed"

        # 2. Remove the directory, allowing SQLite on subsequent request to open/create the file
        db_target.rmdir()

        # 3. Same app and engine recover and return 200
        resp_recover = client.get("/health")
        assert resp_recover.status_code == 200
        body_recover = resp_recover.json()
        assert body_recover["status"] == "healthy"
        assert body_recover["database"]["status"] == "ok"

    engine.dispose()


@pytest.mark.parametrize("key_val", ["", "   ", "\t\n  "])
def test_health_gemini_unconfigured(tmp_path: Path, key_val: str):
    """Empty or whitespace-only key reports as unconfigured with 200."""
    db_file = tmp_path / "unconf_test.db"
    db_url = f"sqlite:///{db_file}"
    engine = create_app_engine(db_url)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _get_test_db() -> Generator[Session, None, None]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _get_test_db
    settings_module._settings = Settings(DATABASE_URL=db_url, GEMINI_API_KEY=key_val)

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "healthy"
        assert body["database"]["status"] == "ok"
        assert body["gemini"]["key_configured"] is False

    engine.dispose()
