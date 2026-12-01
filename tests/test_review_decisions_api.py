"""Tests for Milestone 1.4: POST /v1/reviews/{run_id}/decisions endpoint.

All tests use temporary SQLite databases and never touch the real database or network.
"""

from __future__ import annotations

from collections.abc import Generator
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core import settings as settings_module
from app.core.runner import get_review_runner
from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import (
    ConfidenceLabel,
    Decision,
    DecisionAction,
    EvidenceItem,
    EvidenceType,
    Finding,
    FindingCategory,
    GateStatus,
    ReviewResult,
    Severity,
)
from app.core.settings import Settings
from app.db.models import Base, ReviewRun, ReviewStatus
from app.db.persistence import (
    create_review,
    get_review,
    save_results,
    update_status,
)
from app.db.session import create_app_engine, get_db, reset_engine
from app.main import app


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_evidence() -> list[EvidenceItem]:
    return [EvidenceItem(type=EvidenceType.DERIVED, source="brief", detail="Extracted requirement")]


def _make_finding(
    fid: str,
    *,
    requires_approval: bool = True,
    gate_status: GateStatus = GateStatus.DOWNGRADED,
    gate_reason: str | None = "Requires architect sign-off",
) -> Finding:
    if gate_status != GateStatus.PASSED and gate_reason is None:
        gate_reason = "Requires sign-off"
    return Finding(
        id=fid,
        title=f"Finding {fid}",
        description="A test finding.",
        category=FindingCategory.CIRCULATION,
        severity=Severity.HIGH,
        design_consequence="Impacts layout.",
        recommended_action="Verify clearances.",
        confidence=ConfidenceLabel.MEDIUM,
        evidence=_make_evidence(),
        requires_approval=requires_approval,
        gate_status=gate_status,
        gate_reason=gate_reason if gate_status != GateStatus.PASSED else None,
    )


def _setup_review(session: Session, *findings: Finding, target_status: ReviewStatus = ReviewStatus.AWAITING_APPROVAL) -> str:
    """Helper to set up a review with findings up to target_status."""
    req = ReviewRequest(brief="Design a modern office layout.")
    run = create_review(session, req)
    run_id = run.id

    if target_status == ReviewStatus.PENDING:
        return run_id

    update_status(session, run_id, ReviewStatus.RUNNING)
    if findings:
        res = ReviewResult(findings=list(findings))
        save_results(session, run_id, res)

    if target_status == ReviewStatus.RUNNING:
        return run_id

    if target_status == ReviewStatus.AWAITING_APPROVAL:
        update_status(session, run_id, ReviewStatus.AWAITING_APPROVAL)
        return run_id

    return run_id


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolate_test_environment(tmp_path: Path, monkeypatch):
    """Ensure tests run against an isolated temporary SQLite database."""
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})
    reset_engine()

    db_file = tmp_path / "decisions_api_test.db"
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
# Successful requests
# ---------------------------------------------------------------------------

def test_accept_required_finding(isolate_test_environment):
    """1. Accept a required finding."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    payload = {
        "finding_id": "f1",
        "action": "accept",
        "reviewer": "Architect Alice",
        "note": "Clearance is acceptable.",
    }

    with TestClient(app) as client:
        resp = client.post(f"/v1/reviews/{run_id}/decisions", json=payload)

    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == run_id
    assert data["status"] == "completed"  # Only 1 required finding, so completes
    assert data["decision"]["finding_id"] == "f1"
    assert data["decision"]["action"] == "accept"
    assert data["decision"]["reviewer"] == "Architect Alice"
    assert data["decision"]["note"] == "Clearance is acceptable."
    assert "timestamp" in data["decision"]


def test_reject_required_finding(isolate_test_environment):
    """2. Reject a required finding."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    payload = {
        "finding_id": "f1",
        "action": "reject",
        "reviewer": "Architect Bob",
        "note": "Must redesign corridor.",
    }

    with TestClient(app) as client:
        resp = client.post(f"/v1/reviews/{run_id}/decisions", json=payload)

    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["decision"]["action"] == "reject"
    assert data["decision"]["reviewer"] == "Architect Bob"


def test_record_multiple_decisions_stepwise(isolate_test_environment):
    """3. Record multiple decisions when multiple findings require approval."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"), _make_finding("f2"))

    with TestClient(app) as client:
        # First decision
        r1 = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "Alice"},
        )
        assert r1.status_code == 200
        assert r1.json()["status"] == "awaiting_approval"

        # Second decision
        r2 = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f2", "action": "reject", "reviewer": "Alice"},
        )
        assert r2.status_code == 200
        assert r2.json()["status"] == "completed"

    with session_factory() as session:
        run = get_review(session, run_id)
        assert run is not None
        assert run.status == "completed"
        assert len(run.decisions_json) == 2


def test_accepting_final_finding_completes_review(isolate_test_environment):
    """4. Accepting the final required finding automatically completes the review."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"), _make_finding("f2"))

    with TestClient(app) as client:
        client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "reject", "reviewer": "Alice"},
        )
        r2 = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f2", "action": "accept", "reviewer": "Bob"},
        )
        assert r2.status_code == 200
        assert r2.json()["status"] == "completed"


def test_rejecting_final_finding_completes_review(isolate_test_environment):
    """5. Rejecting the final required finding also automatically completes the review."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"), _make_finding("f2"))

    with TestClient(app) as client:
        client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "Alice"},
        )
        r2 = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f2", "action": "reject", "reviewer": "Bob"},
        )
        assert r2.status_code == 200
        assert r2.json()["status"] == "completed"


def test_decision_contains_server_utc_timestamp(isolate_test_environment):
    """6. Verify the returned decision contains a server-generated UTC timestamp."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    before = datetime.now(timezone.utc)

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "Alice"},
        )

    after = datetime.now(timezone.utc)

    assert resp.status_code == 200
    ts_str = resp.json()["decision"]["timestamp"]
    assert ts_str.endswith("Z") or "+00:00" in ts_str

    parsed_ts = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    assert before <= parsed_ts <= after


def test_get_after_post_reflects_stored_decision_and_status(isolate_test_environment):
    """7. Verify GET after POST reflects the stored decision, approval state and updated status."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"), _make_finding("f2"))

    with TestClient(app) as client:
        # POST decision on f1
        p_resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "Alice", "note": "OK"},
        )
        assert p_resp.status_code == 200

        # GET review
        g_resp = client.get(f"/v1/reviews/{run_id}")
        assert g_resp.status_code == 200
        g_data = g_resp.json()
        assert g_data["status"] == "awaiting_approval"
        assert len(g_data["decisions"]) == 1
        assert g_data["decisions"][0]["finding_id"] == "f1"
        assert g_data["decisions"][0]["action"] == "accept"

        approvals_map = {a["finding_id"]: a["state"] for a in g_data["approvals"]}
        assert approvals_map["f1"] == "accepted"
        assert approvals_map["f2"] == "pending"


# ---------------------------------------------------------------------------
# Invalid requests
# ---------------------------------------------------------------------------

def test_unknown_review_returns_404():
    """8. Unknown review returns 404."""
    with TestClient(app) as client:
        resp = client.post(
            "/v1/reviews/nonexistent-run-id-12345/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "Alice"},
        )
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Review not found"


def test_unknown_finding_returns_404(isolate_test_environment):
    """9. Unknown finding returns 404."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "unknown_finding", "action": "accept", "reviewer": "Alice"},
        )
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Finding not found"


def test_duplicate_decision_returns_409(isolate_test_environment):
    """10. Duplicate decision while the run is still awaiting approval returns 409."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"), _make_finding("f2"))

    with TestClient(app) as client:
        # First decision succeeds
        r1 = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "Alice"},
        )
        assert r1.status_code == 200

        # Duplicate decision on f1 while still awaiting approval (f2 undecided)
        r2 = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "reject", "reviewer": "Bob"},
        )
        assert r2.status_code == 409
        assert "already recorded" in r2.json()["detail"]


def test_review_not_in_awaiting_approval_returns_409(isolate_test_environment):
    """11. Review not in awaiting_approval returns 409."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        # Review in PENDING status
        run_id = _setup_review(session, _make_finding("f1"), target_status=ReviewStatus.PENDING)

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "Alice"},
        )
    assert resp.status_code == 409
    assert resp.json()["detail"] == "Review is not awaiting approval"


def test_blocked_finding_returns_409(isolate_test_environment):
    """12. Blocked finding returns 409."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        f_blocked = _make_finding("f_blocked", requires_approval=True, gate_status=GateStatus.BLOCKED, gate_reason="Blocked")
        f_req = _make_finding("f_req", requires_approval=True)
        run_id = _setup_review(session, f_blocked, f_req)

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f_blocked", "action": "accept", "reviewer": "Alice"},
        )
    assert resp.status_code == 409
    assert resp.json()["detail"] == "Decision not allowed for this finding"


def test_finding_not_requiring_approval_returns_409(isolate_test_environment):
    """13. Finding that does not require approval returns 409."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        f_no_approval = _make_finding("f_no_app", requires_approval=False, gate_status=GateStatus.PASSED)
        f_req = _make_finding("f_req", requires_approval=True)
        run_id = _setup_review(session, f_no_approval, f_req)

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f_no_app", "action": "accept", "reviewer": "Alice"},
        )
    assert resp.status_code == 409
    assert resp.json()["detail"] == "Decision not allowed for this finding"


def test_blank_reviewer_returns_422(isolate_test_environment):
    """14. Blank reviewer returns 422."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    with TestClient(app) as client:
        # Empty string
        r1 = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": ""},
        )
        assert r1.status_code == 422

        # Whitespace-only string
        r2 = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "   \t\n  "},
        )
        assert r2.status_code == 422


def test_invalid_action_returns_422(isolate_test_environment):
    """15. Invalid action returns 422."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "maybe", "reviewer": "Alice"},
        )
    assert resp.status_code == 422


def test_extra_request_field_returns_422(isolate_test_environment):
    """16. Extra request field returns 422."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={
                "finding_id": "f1",
                "action": "accept",
                "reviewer": "Alice",
                "unrecognized_field": "not_allowed",
            },
        )
    assert resp.status_code == 422


def test_client_supplied_timestamp_returns_422(isolate_test_environment):
    """17. Client-supplied timestamp returns 422."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={
                "finding_id": "f1",
                "action": "accept",
                "reviewer": "Alice",
                "timestamp": "2026-11-30T12:00:00Z",
            },
        )
    assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------

def test_sqlalchemy_read_failure_returns_503(isolate_test_environment):
    """18. SQLAlchemy read failure returns 503."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    with patch(
        "app.api.reviews.append_decision",
        side_effect=OperationalError("SELECT ...", {}, Exception("read failure")),
    ):
        with TestClient(app) as client:
            resp = client.post(
                f"/v1/reviews/{run_id}/decisions",
                json={"finding_id": "f1", "action": "accept", "reviewer": "Alice"},
            )

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Database service unavailable"
    assert "OperationalError" not in resp.text
    assert "read failure" not in resp.text


def test_sqlalchemy_commit_failure_returns_503_and_leaves_no_decision(isolate_test_environment):
    """19. SQLAlchemy commit failure returns 503 and leaves no decision persisted."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    original_override = app.dependency_overrides[get_db]

    def _failing_get_db() -> Generator[Session, None, None]:
        session = session_factory()
        with patch.object(
            session,
            "commit",
            side_effect=OperationalError("COMMIT", {}, Exception("disk error")),
        ):
            try:
                yield session
            finally:
                session.close()

    app.dependency_overrides[get_db] = _failing_get_db

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "Alice"},
        )

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Database service unavailable"

    app.dependency_overrides[get_db] = original_override

    # Verify no decision persisted
    with session_factory() as session:
        run = get_review(session, run_id)
        assert run is not None
        assert run.decisions_json == []
        assert run.status == "awaiting_approval"


def test_corrupt_stored_data_returns_500(isolate_test_environment):
    """20. Corrupt stored decision/result data returns a sanitised 500."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))
        # Corrupt stored result_json directly in DB
        db_run = session.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        assert db_run is not None
        db_run.result_json = {"findings": "invalid_not_a_list"}
        session.commit()

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "Alice"},
        )

    assert resp.status_code == 500
    assert resp.json()["detail"] == "Internal server error"
    assert "invalid_not_a_list" not in resp.text
    assert "Traceback" not in resp.text


def test_rejected_requests_do_not_alter_state(isolate_test_environment):
    """21. Verify rejected requests do not alter decisions or review status."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"), _make_finding("f2"))

    with TestClient(app) as client:
        # 404 unknown finding
        client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "nonexistent", "action": "accept", "reviewer": "Alice"},
        )
        # 422 invalid action
        client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "invalid_action", "reviewer": "Alice"},
        )
        # 422 blank reviewer
        client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": ""},
        )
        # 422 extra field
        client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={"finding_id": "f1", "action": "accept", "reviewer": "Alice", "extra": 1},
        )

    # Verify run remains unmodified
    with session_factory() as session:
        run = get_review(session, run_id)
        assert run is not None
        assert run.status == "awaiting_approval"
        assert run.decisions_json == []


def test_whitespace_only_note_accepted_and_persisted_as_null(isolate_test_environment):
    """22. Verify that a whitespace-only note is accepted and persisted as null."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={
                "finding_id": "f1",
                "action": "accept",
                "reviewer": "Alice",
                "note": "   \t\n  ",
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["decision"]["note"] is None

    # Check database persistence
    with session_factory() as session:
        run = get_review(session, run_id)
        assert run is not None
        assert run.decisions_json[-1]["note"] is None


def test_note_with_surrounding_whitespace_is_stripped(isolate_test_environment):
    """23. Verify non-empty note with surrounding whitespace is stripped."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run_id = _setup_review(session, _make_finding("f1"))

    with TestClient(app) as client:
        resp = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json={
                "finding_id": "f1",
                "action": "accept",
                "reviewer": "Alice",
                "note": "  Approved with conditions.  ",
            },
        )

    assert resp.status_code == 200
    data = resp.json()
    assert data["decision"]["note"] == "Approved with conditions."

    # Check database persistence
    with session_factory() as session:
        run = get_review(session, run_id)
        assert run is not None
        assert run.decisions_json[-1]["note"] == "Approved with conditions."
