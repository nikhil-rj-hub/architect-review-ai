"""Tests for Milestone 1.1: Review Data Models and Persistence.

Uses temporary SQLite databases and deterministic fixtures.
Never touches the real database or network.
"""

from __future__ import annotations

from pathlib import Path
import pytest
from pydantic import ValidationError
from sqlalchemy.orm import sessionmaker

from app.core.schemas_input import (
    Door,
    FloorPlan,
    Furniture,
    ReviewRequest,
    Room,
    ScaleStatus,
    Window,
)
from app.core.schemas_result import (
    ConfidenceLabel,
    Decision,
    DecisionAction,
    Disagreement,
    Event,
    EvidenceItem,
    EvidenceType,
    Finding,
    FindingCategory,
    GateStatus,
    Requirement,
    RequirementCategory,
    ReviewResult,
    Severity,
    StageResult,
    StageStatus,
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
from app.db.session import create_app_engine


# ---------------------------------------------------------------------------
# Test Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def db_session_factory(tmp_path: Path):
    """Provide a fresh SQLite engine and session factory with ReviewRun table initialized."""
    db_file = tmp_path / "test_review_persistence.db"
    db_url = f"sqlite:///{db_file}"
    engine = create_app_engine(db_url)
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    yield factory, db_url
    engine.dispose()


# ---------------------------------------------------------------------------
# 1. Brief-only request is valid
# ---------------------------------------------------------------------------

def test_brief_only_request_valid():
    req = ReviewRequest(brief="Modern single family residential home with 3 bedrooms.")
    assert req.brief == "Modern single family residential home with 3 bedrooms."
    assert req.constraints is None
    assert req.floor_plan is None


# ---------------------------------------------------------------------------
# 2. Blank briefs, unknown fields and invalid room references are rejected
# ---------------------------------------------------------------------------

def test_blank_brief_rejected():
    with pytest.raises(ValidationError):
        ReviewRequest(brief="")

    with pytest.raises(ValidationError):
        ReviewRequest(brief="   \t\n  ")


def test_unknown_fields_rejected_at_every_level():
    # Unknown field on ReviewRequest
    with pytest.raises(ValidationError):
        ReviewRequest(brief="Valid brief", unexpected_field="bad")  # type: ignore

    # Unknown field on FloorPlan
    with pytest.raises(ValidationError):
        FloorPlan(
            rooms=[Room(id="r1", name="Living Room")],
            extra_property=123,  # type: ignore
        )

    # Unknown field on Room
    with pytest.raises(ValidationError):
        Room(id="r1", name="Living Room", extra_room_prop="xyz")  # type: ignore

    # Unknown field on Window
    with pytest.raises(ValidationError):
        Window(width_m=1.2, extra_prop=True)  # type: ignore

    # Unknown field on Door
    with pytest.raises(ValidationError):
        Door(endpoints=("r1", "outside"), extra_door=5)  # type: ignore

    # Unknown field on Furniture
    with pytest.raises(ValidationError):
        Furniture(room_id="r1", name="Sofa", extra_furn="none")  # type: ignore


def test_invalid_room_references_rejected():
    # Door references room not in rooms
    with pytest.raises(ValidationError) as exc:
        FloorPlan(
            rooms=[Room(id="r1", name="Living Room")],
            doors=[Door(endpoints=("r1", "r_nonexistent"))],
        )
    assert "unknown endpoint" in str(exc.value)

    # Door connecting same endpoint
    with pytest.raises(ValidationError) as exc:
        FloorPlan(
            rooms=[Room(id="r1", name="Living Room")],
            doors=[Door(endpoints=("r1", "r1"))],
        )
    assert "two different endpoints" in str(exc.value)

    # Furniture references unknown room
    with pytest.raises(ValidationError) as exc:
        FloorPlan(
            rooms=[Room(id="r1", name="Living Room")],
            furniture=[Furniture(room_id="r_bad", name="Chair")],
        )
    assert "unknown room_id" in str(exc.value)

    # Room ID 'outside' is reserved
    with pytest.raises(ValidationError) as exc:
        Room(id="outside", name="Backyard")
    assert "reserved" in str(exc.value)

    # Duplicate room IDs rejected
    with pytest.raises(ValidationError) as exc:
        FloorPlan(
            rooms=[
                Room(id="r1", name="Bedroom 1"),
                Room(id="r1", name="Bedroom 2"),
            ]
        )
    assert "Duplicate room ID" in str(exc.value)


# ---------------------------------------------------------------------------
# 3. A review with results survives closing and recreating the database engine
# ---------------------------------------------------------------------------

def test_review_with_results_survives_engine_restart(tmp_path: Path):
    db_file = tmp_path / "restart_test.db"
    db_url = f"sqlite:///{db_file}"

    # First connection: create engine, table, and write review + results
    engine1 = create_app_engine(db_url)
    Base.metadata.create_all(bind=engine1)
    factory1 = sessionmaker(autocommit=False, autoflush=False, bind=engine1)

    req = ReviewRequest(brief="Test project brief for persistence across engine restart.")
    with factory1() as session1:
        run = create_review(session1, req)
        run_id = run.id
        update_status(session1, run_id, ReviewStatus.RUNNING)

        res = ReviewResult(
            requirements=[
                Requirement(
                    description="Must have 3 bedrooms",
                    category=RequirementCategory.REQUIREMENT,
                )
            ],
            findings=[
                Finding(
                    id="find-1",
                    title="Narrow hallway",
                    description="Corridor width is 800mm",
                    category=FindingCategory.CIRCULATION,
                    severity=Severity.MEDIUM,
                    design_consequence="Restricts accessibility",
                    recommended_action="Widen to 1000mm",
                    confidence=ConfidenceLabel.HIGH,
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.VERIFIED,
                            source="FloorPlan L1",
                            detail="Corridor measured 0.8m",
                        )
                    ],
                )
            ],
            degraded=False,
        )
        save_results(session1, run_id, res)
        update_status(session1, run_id, ReviewStatus.COMPLETED)

    # Close and dispose first engine completely
    engine1.dispose()

    # Second connection: new engine against same file, verify data intact
    engine2 = create_app_engine(db_url)
    factory2 = sessionmaker(autocommit=False, autoflush=False, bind=engine2)

    with factory2() as session2:
        saved_run = get_review(session2, run_id)
        assert saved_run is not None
        assert saved_run.id == run_id
        assert saved_run.status == ReviewStatus.COMPLETED.value

        # Validate through Pydantic
        reconstructed_res = ReviewResult.model_validate(saved_run.result_json)
        assert len(reconstructed_res.requirements) == 1
        assert reconstructed_res.requirements[0].description == "Must have 3 bedrooms"
        assert len(reconstructed_res.findings) == 1
        assert reconstructed_res.findings[0].id == "find-1"
        assert reconstructed_res.findings[0].category == FindingCategory.CIRCULATION

    engine2.dispose()


# ---------------------------------------------------------------------------
# 4. A second event does not erase the first
# ---------------------------------------------------------------------------

def test_second_event_does_not_erase_first(db_session_factory):
    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="Event sequence test"))
        run_id = run.id

        ev1 = Event(step="ingest", type="info", message="Ingest completed")
        append_event(session, run_id, ev1)

        ev2 = Event(step="planner", type="info", message="Plan created", latency_ms=120.5)
        append_event(session, run_id, ev2)

        refreshed = get_review(session, run_id)
        assert refreshed is not None
        assert len(refreshed.events_json) == 2
        assert refreshed.events_json[0]["step"] == "ingest"
        assert refreshed.events_json[0]["message"] == "Ingest completed"
        assert refreshed.events_json[1]["step"] == "planner"
        assert refreshed.events_json[1]["message"] == "Plan created"


# ---------------------------------------------------------------------------
# 5. Invalid transitions, including completion with pending approvals, are rejected
# ---------------------------------------------------------------------------

def test_invalid_transitions_rejected(db_session_factory):
    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="Transition rules test"))
        run_id = run.id

        # pending -> completed is forbidden
        with pytest.raises(ValueError) as exc:
            update_status(session, run_id, ReviewStatus.COMPLETED)
        assert "Invalid status transition" in str(exc.value)

        # pending -> awaiting_approval is forbidden
        with pytest.raises(ValueError):
            update_status(session, run_id, ReviewStatus.AWAITING_APPROVAL)

        # Move to running
        update_status(session, run_id, ReviewStatus.RUNNING)

        # Add a finding that requires approval
        res = ReviewResult(
            findings=[
                Finding(
                    id="crit-1",
                    title="Exit door blocked",
                    description="Blocked fire exit",
                    category=FindingCategory.CIRCULATION,
                    severity=Severity.CRITICAL,
                    design_consequence="Safety risk",
                    recommended_action="Relocate door",
                    confidence=ConfidenceLabel.HIGH,
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.VERIFIED,
                            source="Door table",
                            detail="Door D1 blocked",
                        )
                    ],
                    requires_approval=True,
                    gate_status=GateStatus.PASSED,
                )
            ]
        )
        save_results(session, run_id, res)

        # Attempt to mark completed directly while required approval is pending
        with pytest.raises(ValueError) as exc:
            update_status(session, run_id, ReviewStatus.COMPLETED)
        assert "missing required decisions" in str(exc.value)


def test_awaiting_approval_rejected_if_no_approval_needed(db_session_factory):
    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="No approval needed test"))
        run_id = run.id
        update_status(session, run_id, ReviewStatus.RUNNING)

        # Result with finding that does NOT require approval
        res = ReviewResult(
            findings=[
                Finding(
                    id="info-1",
                    title="Good natural light",
                    description="South facing windows",
                    category=FindingCategory.DAYLIGHT,
                    severity=Severity.LOW,
                    design_consequence="Pleasant space",
                    recommended_action="Keep as is",
                    confidence=ConfidenceLabel.HIGH,
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.VERIFIED,
                            source="Window schedule",
                            detail="2m wide window",
                        )
                    ],
                    requires_approval=False,
                )
            ]
        )
        save_results(session, run_id, res)

        # Should reject transition to awaiting_approval
        with pytest.raises(ValueError) as exc:
            update_status(session, run_id, ReviewStatus.AWAITING_APPROVAL)
        assert "no pending required decisions" in str(exc.value)


# ---------------------------------------------------------------------------
# 6. Unknown and duplicate decisions are rejected
# ---------------------------------------------------------------------------

def test_unknown_and_duplicate_decisions_rejected(db_session_factory):
    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="Decisions test"))
        run_id = run.id
        update_status(session, run_id, ReviewStatus.RUNNING)

        res = ReviewResult(
            findings=[
                Finding(
                    id="f-req-1",
                    title="Low headroom",
                    description="Ceiling 2.0m",
                    category=FindingCategory.CLEARANCE,
                    severity=Severity.HIGH,
                    design_consequence="Non-compliant",
                    recommended_action="Raise beam",
                    confidence=ConfidenceLabel.HIGH,
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.VERIFIED,
                            source="Section A",
                            detail="Height 2.0m",
                        )
                    ],
                    requires_approval=True,
                )
            ]
        )
        save_results(session, run_id, res)
        update_status(session, run_id, ReviewStatus.AWAITING_APPROVAL)

        # 1. Unknown finding decision
        with pytest.raises(ValueError) as exc:
            append_decision(
                session,
                run_id,
                Decision(
                    finding_id="nonexistent-finding",
                    action=DecisionAction.ACCEPT,
                    reviewer="Alice",
                ),
            )
        assert "not found in review run results" in str(exc.value)

        # 2. Accept valid decision
        append_decision(
            session,
            run_id,
            Decision(
                finding_id="f-req-1",
                action=DecisionAction.ACCEPT,
                reviewer="Alice",
                note="Approved variation",
            ),
        )

        # 3. Duplicate decision on same finding
        with pytest.raises(ValueError) as exc:
            append_decision(
                session,
                run_id,
                Decision(
                    finding_id="f-req-1",
                    action=DecisionAction.REJECT,
                    reviewer="Bob",
                ),
            )
        # Because the first decision completed the run, status is now completed, or duplicate check applies
        assert ("already exists" in str(exc.value)) or ("awaiting_approval" in str(exc.value))


# ---------------------------------------------------------------------------
# 7. With two required decisions, the run completes only after the second and keeps both
# ---------------------------------------------------------------------------

def test_two_required_decisions_completion_flow(db_session_factory):
    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="Two decisions test"))
        run_id = run.id
        update_status(session, run_id, ReviewStatus.RUNNING)

        res = ReviewResult(
            findings=[
                Finding(
                    id="find-a",
                    title="First decision finding",
                    description="Issue A",
                    category=FindingCategory.CLEARANCE,
                    severity=Severity.HIGH,
                    design_consequence="Impact A",
                    recommended_action="Action A",
                    confidence=ConfidenceLabel.HIGH,
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.VERIFIED,
                            source="Source A",
                            detail="Detail A",
                        )
                    ],
                    requires_approval=True,
                ),
                Finding(
                    id="find-b",
                    title="Second decision finding",
                    description="Issue B",
                    category=FindingCategory.DAYLIGHT,
                    severity=Severity.HIGH,
                    design_consequence="Impact B",
                    recommended_action="Action B",
                    confidence=ConfidenceLabel.HIGH,
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.VERIFIED,
                            source="Source B",
                            detail="Detail B",
                        )
                    ],
                    requires_approval=True,
                ),
            ]
        )
        save_results(session, run_id, res)
        update_status(session, run_id, ReviewStatus.AWAITING_APPROVAL)

        # Append first decision
        run_after_1 = append_decision(
            session,
            run_id,
            Decision(
                finding_id="find-a",
                action=DecisionAction.ACCEPT,
                reviewer="Architect",
            ),
        )
        # Still awaiting approval because find-b is pending
        assert run_after_1.status == ReviewStatus.AWAITING_APPROVAL.value
        assert len(run_after_1.decisions_json) == 1

        # Append second decision
        run_after_2 = append_decision(
            session,
            run_id,
            Decision(
                finding_id="find-b",
                action=DecisionAction.REJECT,
                reviewer="Client",
                note="Not acceptable",
            ),
        )
        # Now automatically transitions to completed in the same transaction
        assert run_after_2.status == ReviewStatus.COMPLETED.value
        assert len(run_after_2.decisions_json) == 2
        assert run_after_2.decisions_json[0]["finding_id"] == "find-a"
        assert run_after_2.decisions_json[0]["action"] == "accept"
        assert run_after_2.decisions_json[1]["finding_id"] == "find-b"
        assert run_after_2.decisions_json[1]["action"] == "reject"


# ---------------------------------------------------------------------------
# 8. A failed review keeps its partial results and events
# ---------------------------------------------------------------------------

def test_failed_review_keeps_partial_results_and_events(db_session_factory):
    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="Failure preservation test"))
        run_id = run.id
        update_status(session, run_id, ReviewStatus.RUNNING)

        # Record early event
        append_event(session, run_id, Event(step="extract", type="start", message="Extracting"))

        # Save partial results
        partial = ReviewResult(
            requirements=[
                Requirement(
                    description="Open plan kitchen",
                    category=RequirementCategory.PREFERENCE,
                )
            ],
            errors=["Geometry engine timeout on floorplan polygon"],
            degraded=True,
        )
        save_results(session, run_id, partial)

        # Record error event
        append_event(
            session,
            run_id,
            Event(step="geometry", type="error", message="Timeout occurred", error="Timeout"),
        )

        # Mark run failed
        update_status(session, run_id, ReviewStatus.FAILED)

        # Verify preserved
        failed_run = get_review(session, run_id)
        assert failed_run is not None
        assert failed_run.status == ReviewStatus.FAILED.value
        assert failed_run.result_json is not None
        assert failed_run.result_json["degraded"] is True
        assert len(failed_run.result_json["requirements"]) == 1
        assert len(failed_run.result_json["errors"]) == 1
        assert len(failed_run.events_json) == 2
        assert failed_run.events_json[1]["error"] == "Timeout"


# ---------------------------------------------------------------------------
# 9. Gate status 'blocked' findings do not require decision
# ---------------------------------------------------------------------------

def test_blocked_finding_does_not_block_completion(db_session_factory):
    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="Blocked gate test"))
        run_id = run.id
        update_status(session, run_id, ReviewStatus.RUNNING)

        # Finding with requires_approval=True but gate_status=BLOCKED
        res = ReviewResult(
            findings=[
                Finding(
                    id="find-blocked",
                    title="Unverified claim",
                    description="Claim without evidence",
                    category=FindingCategory.UNCERTAINTY,
                    severity=Severity.LOW,
                    design_consequence="None",
                    recommended_action="None",
                    confidence=ConfidenceLabel.NOT_ASSESSABLE,
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.ASSUMPTION,
                            source="Assumed",
                            detail="Unbacked assumption",
                        )
                    ],
                    requires_approval=True,
                    gate_status=GateStatus.BLOCKED,
                    gate_reason="Lacks verified input",
                )
            ]
        )
        save_results(session, run_id, res)

        # Can complete directly because blocked finding does not require human decision
        update_status(session, run_id, ReviewStatus.COMPLETED)
        completed_run = get_review(session, run_id)
        assert completed_run.status == ReviewStatus.COMPLETED.value


# ---------------------------------------------------------------------------
# 10. Database engine isolation and reset
# ---------------------------------------------------------------------------

def test_engine_isolation_and_reset(tmp_path: Path):
    from app.db.session import get_engine, reset_engine
    from app.core import settings as settings_module
    from app.core.settings import Settings

    db_path1 = tmp_path / "iso1.db"
    settings_module._settings = Settings(DATABASE_URL=f"sqlite:///{db_path1}")

    e1 = get_engine()
    assert e1 is get_engine()

    # Reset
    reset_engine()

    db_path2 = tmp_path / "iso2.db"
    settings_module._settings = Settings(DATABASE_URL=f"sqlite:///{db_path2}")
    e2 = get_engine()

    assert e1 is not e2
    reset_engine()


# ---------------------------------------------------------------------------
# 11. Stored JSON validation during retrieval
# ---------------------------------------------------------------------------

def test_get_review_validates_stored_json(db_session_factory):
    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="JSON validation test"))
        run_id = run.id

        # Corrupt request_json directly in DB
        run.request_json = {"brief": 12345}  # should be string
        session.commit()

        with pytest.raises(ValueError) as exc:
            get_review(session, run_id)
        assert "Stored request_json is invalid" in str(exc.value)


# ---------------------------------------------------------------------------
# 12. Existing event validation before appending
# ---------------------------------------------------------------------------

def test_append_event_validates_existing_events(db_session_factory):
    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="Event validation test"))
        run_id = run.id

        # Insert a corrupted event into events_json
        run.events_json = [{"step": "test", "missing_required_type_and_msg": True}]
        session.commit()

        # Attempting to append next event must validate existing events and fail
        with pytest.raises(ValueError) as exc:
            append_event(
                session,
                run_id,
                Event(step="ingest", type="info", message="Second event"),
            )
        assert "Existing stored event at index 0 is invalid" in str(exc.value)


# ---------------------------------------------------------------------------
# 13. Mark run failed despite malformed result JSON
# ---------------------------------------------------------------------------

def test_mark_failed_succeeds_despite_malformed_result_json(db_session_factory):
    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="Malformed fail test"))
        run_id = run.id
        update_status(session, run_id, ReviewStatus.RUNNING)

        # Corrupt result_json directly
        run.result_json = {"invalid_key_not_in_schema": True, "requirements": "not-a-list"}
        session.commit()

        # Marking failed must succeed without validating result_json
        failed_run = update_status(session, run_id, ReviewStatus.FAILED)
        assert failed_run.status == ReviewStatus.FAILED.value
        assert failed_run.result_json["requirements"] == "not-a-list"


# ---------------------------------------------------------------------------
# 14. Whitespace-only room IDs and case-insensitive outside handling
# ---------------------------------------------------------------------------

def test_whitespace_room_id_and_outside_handling():
    # Whitespace-only room ID rejected
    with pytest.raises(ValidationError):
        Room(id="   ", name="Living")

    # Case-insensitive outside rejected as room ID
    with pytest.raises(ValidationError) as exc1:
        Room(id="OUTSIDE", name="Patio")
    assert "reserved" in str(exc1.value)

    with pytest.raises(ValidationError) as exc2:
        Room(id="  OutSide  ", name="Patio")
    assert "reserved" in str(exc2.value)

    # Door normalizes case-insensitive outside
    fp = FloorPlan(
        rooms=[Room(id="r1", name="Room 1")],
        doors=[Door(endpoints=("r1", "OutSide"))],
    )
    assert fp.doors[0].endpoints == ("r1", "outside")


# ---------------------------------------------------------------------------
# 15. Unknown finding IDs in disagreements rejected
# ---------------------------------------------------------------------------

def test_unknown_finding_in_disagreement_rejected():
    with pytest.raises(ValidationError) as exc:
        ReviewResult(
            findings=[
                Finding(
                    id="find-1",
                    title="Finding 1",
                    description="Desc",
                    category=FindingCategory.CIRCULATION,
                    severity=Severity.LOW,
                    design_consequence="None",
                    recommended_action="None",
                    confidence=ConfidenceLabel.HIGH,
                    evidence=[
                        EvidenceItem(
                            type=EvidenceType.VERIFIED,
                            source="Source",
                            detail="Detail",
                        )
                    ],
                )
            ],
            disagreements=[
                Disagreement(
                    finding_ids=["find-1", "non-existent-finding"],
                    description="Contradiction on corridor",
                )
            ],
        )
    assert "references unknown finding ID" in str(exc.value)


# ---------------------------------------------------------------------------
# 16. Database rollback after simulated commit failure
# ---------------------------------------------------------------------------

def test_database_rollback_on_commit_failure(db_session_factory):
    from unittest.mock import patch

    factory, _ = db_session_factory
    with factory() as session:
        run = create_review(session, ReviewRequest(brief="Rollback test"))
        run_id = run.id

        with patch.object(session, "commit", side_effect=RuntimeError("Simulated commit error")):
            with pytest.raises(RuntimeError):
                update_status(session, run_id, ReviewStatus.RUNNING)

        # Session should have rolled back cleanly and still be usable
        run_fresh = session.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        assert run_fresh.status == ReviewStatus.PENDING.value

