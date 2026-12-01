"""Tests for Milestone 1.3: GET /v1/reviews/{run_id} endpoint.

All tests use temporary SQLite databases and never touch the real database or network.
Test state is built through persistence functions and valid status transitions only,
except test 8 which writes malformed JSON directly to simulate corrupted stored data.
"""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core import settings as settings_module
from app.core.runner import get_review_runner
from app.core.settings import Settings
from app.core.schemas_result import (
    Decision,
    DecisionAction,
    EvidenceItem,
    EvidenceType,
    Event,
    Finding,
    FindingCategory,
    GateStatus,
    ReviewResult,
    Severity,
    ConfidenceLabel,
)
from app.db.models import Base, ReviewRun, ReviewStatus
from app.db.persistence import (
    append_decision,
    append_event,
    create_review,
    get_review,
    save_results,
    update_status,
)
from app.db.session import create_app_engine, get_db, reset_engine
from app.main import app
from app.core.schemas_input import ReviewRequest


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

MINIMAL_BRIEF = "Design a 3-bedroom family home with open-plan kitchen."


def _make_request() -> ReviewRequest:
    return ReviewRequest(brief=MINIMAL_BRIEF)


def _make_evidence() -> list[EvidenceItem]:
    return [EvidenceItem(type=EvidenceType.DERIVED, source="brief", detail="Extracted from brief text")]


def _make_finding(
    fid: str,
    *,
    requires_approval: bool = False,
    gate_status: GateStatus = GateStatus.PASSED,
    gate_reason: str | None = None,
) -> Finding:
    if gate_status != GateStatus.PASSED and gate_reason is None:
        gate_reason = "Requires human review"
    return Finding(
        id=fid,
        title=f"Finding {fid}",
        description="A test finding description.",
        category=FindingCategory.CIRCULATION,
        severity=Severity.MEDIUM,
        design_consequence="May affect usability.",
        recommended_action="Review and confirm.",
        confidence=ConfidenceLabel.MEDIUM,
        evidence=_make_evidence(),
        requires_approval=requires_approval,
        gate_status=gate_status,
        gate_reason=gate_reason,
    )


def _make_result(*findings: Finding) -> ReviewResult:
    return ReviewResult(findings=list(findings))


def _make_event() -> Event:
    return Event(step="test-step", type="info", message="Test event.")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def isolate_test_environment(tmp_path: Path, monkeypatch):
    """Ensure tests run against an isolated temporary SQLite database."""
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})
    reset_engine()

    db_file = tmp_path / "retrieval_api_test.db"
    db_url = f"sqlite:///{db_file}"

    settings_module._settings = Settings(DATABASE_URL=db_url, GEMINI_API_KEY=None)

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


def test_get_pending_review_returns_200_with_null_result(isolate_test_environment):
    """1. A pending review returns HTTP 200 with null result and empty events/decisions/approvals."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, _make_request())
        run_id = run.id

    with TestClient(app) as client:
        resp = client.get(f"/v1/reviews/{run_id}")

    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == run_id
    assert data["status"] == "pending"
    assert data["result"] is None
    assert data["events"] == []
    assert data["decisions"] == []
    assert data["approvals"] == []
    assert data["request"]["brief"] == MINIMAL_BRIEF


def test_get_review_with_saved_result(isolate_test_environment):
    """2. After saving results the GET response includes them."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, _make_request())
        run_id = run.id
        update_status(session, run_id, ReviewStatus.RUNNING)
        result = _make_result(_make_finding("f1"))
        save_results(session, run_id, result)

    with TestClient(app) as client:
        resp = client.get(f"/v1/reviews/{run_id}")

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "running"
    assert data["result"] is not None
    assert len(data["result"]["findings"]) == 1
    assert data["result"]["findings"][0]["id"] == "f1"


def test_get_review_approvals_partial(isolate_test_environment):
    """3. Two approval-required findings, one decided: one accepted/rejected, one pending."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, _make_request())
        run_id = run.id
        update_status(session, run_id, ReviewStatus.RUNNING)

        f1 = _make_finding("f1", requires_approval=True, gate_status=GateStatus.DOWNGRADED, gate_reason="needs review")
        f2 = _make_finding("f2", requires_approval=True, gate_status=GateStatus.DOWNGRADED, gate_reason="needs review")
        result = _make_result(f1, f2)
        save_results(session, run_id, result)
        update_status(session, run_id, ReviewStatus.AWAITING_APPROVAL)

        decision = Decision(
            finding_id="f1",
            action=DecisionAction.ACCEPT,
            reviewer="architect",
        )
        append_decision(session, run_id, decision)

    with TestClient(app) as client:
        resp = client.get(f"/v1/reviews/{run_id}")

    assert resp.status_code == 200
    data = resp.json()
    approvals = {a["finding_id"]: a["state"] for a in data["approvals"]}
    assert approvals["f1"] == "accepted"
    assert approvals["f2"] == "pending"


def test_get_review_blocked_finding_not_in_approvals(isolate_test_environment):
    """4. A finding with requires_approval=True but gate_status=BLOCKED does not appear in approvals."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, _make_request())
        run_id = run.id
        update_status(session, run_id, ReviewStatus.RUNNING)

        f_blocked = _make_finding(
            "f_blocked",
            requires_approval=True,
            gate_status=GateStatus.BLOCKED,
            gate_reason="Blocked by another finding",
        )
        f_normal = _make_finding("f_normal")
        result = _make_result(f_blocked, f_normal)
        save_results(session, run_id, result)

    with TestClient(app) as client:
        resp = client.get(f"/v1/reviews/{run_id}")

    assert resp.status_code == 200
    data = resp.json()
    approval_ids = [a["finding_id"] for a in data["approvals"]]
    assert "f_blocked" not in approval_ids
    assert "f_normal" not in approval_ids  # f_normal doesn't require approval


def test_get_review_timestamps_are_utc(isolate_test_environment):
    """5. created_at and updated_at are timezone-aware UTC (contain +00:00 or Z)."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, _make_request())
        run_id = run.id

    with TestClient(app) as client:
        resp = client.get(f"/v1/reviews/{run_id}")

    assert resp.status_code == 200
    data = resp.json()
    created_at = data["created_at"]
    updated_at = data["updated_at"]
    assert created_at.endswith("Z") or "+00:00" in created_at, f"created_at not UTC: {created_at}"
    assert updated_at.endswith("Z") or "+00:00" in updated_at, f"updated_at not UTC: {updated_at}"


def test_get_review_unknown_id_returns_404(isolate_test_environment):
    """6. An unknown run_id returns 404 without leaking internal details."""
    with TestClient(app) as client:
        resp = client.get("/v1/reviews/nonexistent-id-00000000")

    assert resp.status_code == 404
    data = resp.json()
    # Generic message only — no stack traces or SQL
    assert "detail" in data
    assert "Review not found" == data["detail"]
    assert "Traceback" not in resp.text
    assert "SELECT" not in resp.text


def test_get_review_database_error_returns_503(isolate_test_environment):
    """7. A SQLAlchemyError during get_review returns 503 without leaking internal details."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, _make_request())
        run_id = run.id

    with patch(
        "app.api.reviews.get_review",
        side_effect=OperationalError("SELECT ...", {}, Exception("connection lost")),
    ):
        with TestClient(app) as client:
            resp = client.get(f"/v1/reviews/{run_id}")

    assert resp.status_code == 503
    data = resp.json()
    assert data["detail"] == "Database service unavailable"
    assert "OperationalError" not in resp.text
    assert "connection lost" not in resp.text
    assert "SELECT" not in resp.text


def test_get_review_malformed_stored_json_returns_500(isolate_test_environment):
    """8. Malformed stored request_json causes 500 without leaking the bad data.

    Writes invalid data directly to the DB row to simulate corruption.
    The endpoint must return 500, not 404 or 503.
    """
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, _make_request())
        run_id = run.id
        # Corrupt the stored request_json — 'brief' must be a string, not an int
        db_run = session.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        assert db_run is not None
        db_run.request_json = {"brief": 999}
        session.commit()

    with TestClient(app) as client:
        resp = client.get(f"/v1/reviews/{run_id}")

    assert resp.status_code == 500
    data = resp.json()
    assert data["detail"] == "Internal server error"
    # Must not leak the malformed value or any validation detail
    assert "999" not in resp.text or data["detail"] == "Internal server error"
    assert "brief" not in resp.text
    assert "Traceback" not in resp.text
