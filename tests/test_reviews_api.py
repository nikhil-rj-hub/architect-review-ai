"""Tests for Milestone 1.2: POST /v1/reviews endpoint.

All tests use temporary SQLite databases for both request sessions and application
startup/table creation, and never touch the real database or network.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core import settings as settings_module
from app.core.runner import get_review_runner
from app.core.settings import Settings
from app.db.models import Base, ReviewRun, ReviewStatus
from app.db.persistence import get_review
from app.db.session import create_app_engine, get_db, reset_engine
from app.main import app


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolate_test_environment(tmp_path: Path, monkeypatch):
    """Ensure tests run against an isolated temporary SQLite database."""
    # Prevent Settings from loading any .env file
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})
    reset_engine()

    db_file = tmp_path / "reviews_api_test.db"
    db_url = f"sqlite:///{db_file}"

    # Point global settings to the temp db
    settings_module._settings = Settings(DATABASE_URL=db_url, GEMINI_API_KEY=None)

    # Build engine and tables for the test database
    engine = create_app_engine(db_url)
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _override_get_db() -> Generator[Session, None, None]:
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

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_review_runner] = lambda: _NoopRunner()

    yield session_factory, engine

    app.dependency_overrides.clear()
    engine.dispose()
    reset_engine()
    settings_module._settings = None


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_submit_review_brief_only_success(isolate_test_environment):
    """1. Valid brief-only submission returns HTTP 201."""
    session_factory, _ = isolate_test_environment

    payload = {
        "brief": "Design a modern 2-bedroom sustainable home in Seattle."
    }

    with TestClient(app) as client:
        response = client.post("/v1/reviews", json=payload)
        assert response.status_code == 201

        data = response.json()
        assert "run_id" in data
        assert data["status"] == "pending"
        assert "created_at" in data

        # Check created_at includes UTC offset
        assert data["created_at"].endswith("Z") or "+00:00" in data["created_at"]

        # Check record actually persisted in DB
        with session_factory() as session:
            record = get_review(session, data["run_id"])
            assert record is not None
            assert record.status == ReviewStatus.PENDING.value
            assert record.request_json["brief"] == payload["brief"]


def test_submit_review_with_floor_plan_success(isolate_test_environment):
    """2. Valid submission with floor plan returns HTTP 201."""
    session_factory, _ = isolate_test_environment

    payload = {
        "brief": "Residential apartment renovation.",
        "constraints": ["Keep existing load-bearing column"],
        "floor_plan": {
            "rooms": [
                {
                    "id": "living_1",
                    "name": "Living Room",
                    "length_m": 6.0,
                    "width_m": 4.5,
                    "area_sqm": 27.0,
                    "windows": [{"width_m": 2.0, "description": "South bay window"}],
                },
                {
                    "id": "bed_1",
                    "name": "Bedroom 1",
                    "length_m": 4.0,
                    "width_m": 3.5,
                    "area_sqm": 14.0,
                },
            ],
            "total_area_sqm": 41.0,
            "north_direction": 180.0,
            "scale_status": "reliable",
            "doors": [
                {"endpoints": ["living_1", "bed_1"], "width_m": 0.9},
                {"endpoints": ["living_1", "outside"], "width_m": 1.0},
            ],
            "furniture": [
                {"room_id": "living_1", "name": "3-seater sofa", "length_m": 2.2, "width_m": 0.9}
            ],
        },
    }

    with TestClient(app) as client:
        response = client.post("/v1/reviews", json=payload)
        assert response.status_code == 201
        data = response.json()
        assert data["status"] == "pending"
        assert "run_id" in data

        with session_factory() as session:
            record = get_review(session, data["run_id"])
            assert record is not None
            assert len(record.request_json["floor_plan"]["rooms"]) == 2


def test_submit_review_missing_or_blank_brief_rejected():
    """3. Missing or blank brief is rejected with HTTP 422."""
    with TestClient(app) as client:
        # Missing brief
        r1 = client.post("/v1/reviews", json={})
        assert r1.status_code == 422

        # Blank brief
        r2 = client.post("/v1/reviews", json={"brief": ""})
        assert r2.status_code == 422

        # Whitespace-only brief
        r3 = client.post("/v1/reviews", json={"brief": "   \n\t  "})
        assert r3.status_code == 422


def test_submit_review_invalid_nested_floor_plan_rejected():
    """4. Invalid nested floor-plan data is rejected with HTTP 422."""
    with TestClient(app) as client:
        # Invalid room reference in doors
        payload_bad_door = {
            "brief": "Valid brief",
            "floor_plan": {
                "rooms": [{"id": "r1", "name": "Room 1"}],
                "doors": [{"endpoints": ["r1", "unknown_room"]}],
            },
        }
        r1 = client.post("/v1/reviews", json=payload_bad_door)
        assert r1.status_code == 422

        # Reserved room ID 'outside'
        payload_reserved = {
            "brief": "Valid brief",
            "floor_plan": {
                "rooms": [{"id": "outside", "name": "Patio"}],
            },
        }
        r2 = client.post("/v1/reviews", json=payload_reserved)
        assert r2.status_code == 422

        # Negative dimension
        payload_negative = {
            "brief": "Valid brief",
            "floor_plan": {
                "rooms": [{"id": "r1", "name": "Room 1", "length_m": -5.0}],
            },
        }
        r3 = client.post("/v1/reviews", json=payload_negative)
        assert r3.status_code == 422


def test_submit_review_unknown_fields_rejected():
    """5. Unknown request fields are rejected with HTTP 422."""
    with TestClient(app) as client:
        # Unknown field at top level
        r1 = client.post(
            "/v1/reviews",
            json={"brief": "Valid brief", "unexpected_extra_property": "not_allowed"},
        )
        assert r1.status_code == 422

        # Unknown field nested in room
        r2 = client.post(
            "/v1/reviews",
            json={
                "brief": "Valid brief",
                "floor_plan": {
                    "rooms": [{"id": "r1", "name": "Room 1", "color": "blue"}],
                },
            },
        )
        assert r2.status_code == 422


def test_submit_review_persisted_and_retrievable(isolate_test_environment):
    """6 & 7. Created review is persisted with status 'pending' and retrievable by ID."""
    session_factory, _ = isolate_test_environment

    payload = {"brief": "Test brief for persistence and retrieval verification"}

    with TestClient(app) as client:
        resp = client.post("/v1/reviews", json=payload)
        assert resp.status_code == 201
        run_id = resp.json()["run_id"]

        with session_factory() as session:
            run = get_review(session, run_id)
            assert run is not None
            assert run.id == run_id
            assert run.status == "pending"
            assert run.events_json == []
            assert run.decisions_json == []
            assert run.result_json is None


def test_submit_review_database_failure_returns_503(isolate_test_environment):
    """8. Simulated database failure (SQLAlchemyError on commit) produces HTTP 503

    Asserts:
    - HTTP 503 status code
    - Generic error message, no internal details/stack traces exposed
    - No record saved in the database
    """
    session_factory, _ = isolate_test_environment

    payload = {"brief": "Brief during simulated DB failure"}

    # Mock session.commit to raise an OperationalError during create_review() persistence
    original_override = app.dependency_overrides[get_db]

    def _failing_get_db() -> Generator[Session, None, None]:
        session = session_factory()
        # Patch commit on this session to raise OperationalError
        with patch.object(
            session,
            "commit",
            side_effect=OperationalError("INSERT INTO ...", {}, Exception("Disk I/O error")),
        ):
            try:
                yield session
            finally:
                session.close()

    app.dependency_overrides[get_db] = _failing_get_db

    with TestClient(app) as client:
        resp = client.post("/v1/reviews", json=payload)
        assert resp.status_code == 503

        data = resp.json()
        assert data["detail"] == "Database service unavailable"
        # Assert no stack trace or SQL text leaked
        assert "OperationalError" not in resp.text
        assert "Disk I/O" not in resp.text
        assert "INSERT" not in resp.text

    # Restore normal dependency override
    app.dependency_overrides[get_db] = original_override

    # Verify no record was saved
    with session_factory() as session:
        count = session.query(ReviewRun).count()
        assert count == 0


def test_submit_review_enqueue_failure_after_expire_and_rollback_uses_captured_scalars(
    isolate_test_environment,
    monkeypatch: pytest.MonkeyPatch,
):
    """9. Enqueue failure after session expire/rollback never triggers unprotected lazy ORM reads."""
    session_factory, _ = isolate_test_environment

    class _FailingRunner:
        def enqueue(self, run_id: str) -> None:
            raise RuntimeError("scheduler error")

        async def recover_on_startup(self) -> tuple[list[str], list[str]]:
            return [], []

        async def shutdown(self) -> None:
            return None

    def _expire_and_fail_transition(
        db: Session,
        run_id: str,
        *,
        error_code: str,
        message: str,
    ):
        # Simulate mark_pending_failed_if_still_pending expiring/rolling back ORM state,
        # failing to confirm a transition, and subsequent queries failing.
        db.expire_all()
        db.rollback()
        monkeypatch.setattr(
            db,
            "query",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                OperationalError("SELECT ...", {}, Exception("DB unavailable"))
            ),
        )
        return None

    app.dependency_overrides[get_review_runner] = lambda: _FailingRunner()
    monkeypatch.setattr(
        "app.api.reviews.fail_pending_run_if_still_pending",
        _expire_and_fail_transition,
    )

    with TestClient(app) as client:
        resp = client.post("/v1/reviews", json={"brief": "Brief during rollback edge case"})

    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == ReviewStatus.PENDING.value
    assert body["run_id"]
    assert body["created_at"]

    # Confirm the record created before enqueue failure remains persisted as pending
    with session_factory() as session:
        stored = get_review(session, body["run_id"])
        assert stored is not None
        assert stored.status == ReviewStatus.PENDING.value


def test_submit_review_enqueue_failure_with_expired_updated_orm_does_not_crash(
    isolate_test_environment,
    monkeypatch: pytest.MonkeyPatch,
):
    """10. If updated ORM returned by fail_pending_run_if_still_pending is expired and reload fails, 201 is preserved safely."""
    session_factory, _ = isolate_test_environment

    class _FailingRunner:
        def enqueue(self, run_id: str) -> None:
            raise RuntimeError("scheduler error")

        async def recover_on_startup(self) -> tuple[list[str], list[str]]:
            return [], []

        async def shutdown(self) -> None:
            return None

    def _return_expired_run_then_break_db(
        db: Session,
        run_id: str,
        *,
        error_code: str,
        message: str,
    ):
        row = db.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        # Simulate a post-commit append_event rollback expiring `row` and breaking DB refresh
        db.expire_all()
        db.rollback()
        monkeypatch.setattr(
            db,
            "execute",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                OperationalError("SELECT ...", {}, Exception("DB unavailable"))
            ),
        )
        return row

    app.dependency_overrides[get_review_runner] = lambda: _FailingRunner()
    monkeypatch.setattr(
        "app.api.reviews.fail_pending_run_if_still_pending",
        _return_expired_run_then_break_db,
    )

    with TestClient(app) as client:
        resp = client.post("/v1/reviews", json={"brief": "Expired updated ORM test"})

    assert resp.status_code == 201
    body = resp.json()
    assert body["status"] == ReviewStatus.PENDING.value
    assert body["run_id"]
    assert body["created_at"]
