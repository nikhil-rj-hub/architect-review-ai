"""Tests for Milestone 2.1: Core Review Orchestrator Foundation.

Tests cover:
- Normal execution, ordering, result merging, event recording, and status selection
- Stage registry ordering, empty rejection, duplicate rejection, and custom injection
- Lifecycle, concurrency protection, and eligibility validation
- Overlapping concurrent executions with separate sessions
- Failure handling: exception halting, explicit failure halting, non-merging of failed outputs, DB rollback
- Safe failure handling on post-claim failures (corrupt request/result JSON, failed failure persistence)
- Synthesis merge protection against empty string overwrites
- Pipeline-level latency recording in completion/failure events
- Security: ensuring secret strings in exceptions are never leaked to DB, events, outcome, or logs
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Generator
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core import settings as settings_module
from app.core.orchestrator import (
    OrchestrationError,
    OrchestrationOutcome,
    ReviewIneligibleError,
    ReviewNotFoundError,
    StageExecutionError,
    _merge_stage_output,
    orchestrate_review,
)
from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import (
    ConfidenceLabel,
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
from app.core.settings import Settings
from app.db.models import Base, ReviewRun, ReviewStatus
from app.db.persistence import create_review, get_review, update_status
from app.db.session import create_app_engine, get_db, reset_engine
from app.stages.base import BaseStage, StageOutput
from app.stages.placeholder import PlaceholderStage
from app.stages.registry import (
    DuplicateStageIdError,
    EmptyRegistryError,
    StageRegistry,
    get_default_registry,
)


# ---------------------------------------------------------------------------
# Test Stage Implementations
# ---------------------------------------------------------------------------

class DummyStage(BaseStage):
    """Configurable test stage."""

    def __init__(
        self,
        stage_id: str,
        name: str = "Test Stage",
        *,
        success: bool = True,
        requirements: list[Requirement] | None = None,
        findings: list[Finding] | None = None,
        synthesis: str | None = None,
        degraded: bool = False,
        raise_exc: Exception | None = None,
        call_tracker: list[str] | None = None,
    ) -> None:
        self._stage_id = stage_id
        self._name = name
        self._success = success
        self._requirements = requirements or []
        self._findings = findings or []
        self._synthesis = synthesis
        self._degraded = degraded
        self._raise_exc = raise_exc
        self._call_tracker = call_tracker

    @property
    def stage_id(self) -> str:
        return self._stage_id

    @property
    def name(self) -> str:
        return self._name

    async def execute(
        self,
        request: ReviewRequest,
        accumulated_result: ReviewResult,
    ) -> StageOutput:
        if self._call_tracker is not None:
            self._call_tracker.append(self.stage_id)

        if self._raise_exc is not None:
            raise self._raise_exc

        return StageOutput(
            stage_id=self.stage_id,
            success=self._success,
            stage_result=StageResult(
                stage_name=self.name,
                status=StageStatus.RUN if self._success else StageStatus.DEGRADED,
                reason="Executed successfully" if self._success else "Execution failed",
            ),
            requirements=self._requirements,
            findings=self._findings,
            synthesis=self._synthesis,
            degraded=self._degraded,
        )


def _make_evidence() -> list[EvidenceItem]:
    return [EvidenceItem(type=EvidenceType.DERIVED, source="brief", detail="Test evidence")]


def _make_finding(
    fid: str,
    *,
    severity: Severity = Severity.MEDIUM,
    requires_approval: bool = False,
    gate_status: GateStatus = GateStatus.PASSED,
) -> Finding:
    return Finding(
        id=fid,
        title=f"Finding {fid}",
        description="Test finding description.",
        category=FindingCategory.CIRCULATION,
        severity=severity,
        design_consequence="Impacts design.",
        recommended_action="Confirm dimensions.",
        confidence=ConfidenceLabel.MEDIUM,
        evidence=_make_evidence(),
        requires_approval=requires_approval,
        gate_status=gate_status,
        gate_reason="Review required" if gate_status != GateStatus.PASSED else None,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def isolate_test_environment(tmp_path: Path, monkeypatch):
    """Ensure tests run against an isolated temporary SQLite database."""
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})
    reset_engine()

    db_file = tmp_path / "orchestrator_test.db"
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

    yield session_factory, engine

    engine.dispose()
    reset_engine()
    settings_module._settings = None


# ---------------------------------------------------------------------------
# Normal Execution Tests
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_successful_orchestration_default_registry(isolate_test_environment):
    """Default registry stages execute in order with injected fake client and complete review."""
    session_factory, _ = isolate_test_environment

    class _EmptyFakeGemini:
        async def generate_json(self, prompt: str) -> dict:
            if '"disagreements"' in prompt:
                return {"disagreements": []}
            if '"requirements"' in prompt and '"missing_information"' not in prompt:
                return {"requirements": []}
            return {
                "missing_information": [],
                "ambiguities": [],
                "contradictions": [],
                "trade_offs": [],
                "clarification_questions": [],
            }

    registry = get_default_registry(gemini_client=_EmptyFakeGemini())  # type: ignore[arg-type]

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Design a modern medical clinic."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry=registry)

        assert outcome.run_id == run_id
        assert outcome.final_status == "completed"
        assert outcome.completed_stage_ids == [
            "requirements_extraction",
            "uncertainty_detection",
            "architectural_analysis",
            "synthesis_and_gating",
        ]
        assert outcome.failed_stage_id is None

        # Verify database record (1 req + 1 unc + 5 arch dimensions + 1 synthesis = 8)
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "completed"
        assert stored.result_json is not None
        assert stored.result_json["degraded"] is False
        assert len(stored.result_json["stage_results"]) == 8
        assert stored.result_json["stage_results"][-1]["stage_name"] == "Synthesis and Gating"
        assert stored.result_json["stage_results"][-1]["status"] == "run"
        assert stored.result_json["synthesis"]
        assert stored.result_json["findings"] == []
        assert stored.result_json["requirements"] == []


@pytest.mark.anyio
async def test_stage_execution_order_and_output_merging(isolate_test_environment):
    """Stages execute strictly in order and outputs merge cumulatively."""
    session_factory, _ = isolate_test_environment
    call_order: list[str] = []

    req1 = Requirement(description="Natural lighting for all patient rooms", category=RequirementCategory.REQUIREMENT)
    req2 = Requirement(description="Acoustic separation for consulting rooms", category=RequirementCategory.REQUIREMENT)
    f1 = _make_finding("F-01")
    f2 = _make_finding("F-02")

    stage_a = DummyStage("stage_a", "Stage A", requirements=[req1], findings=[f1], call_tracker=call_order)
    stage_b = DummyStage("stage_b", "Stage B", requirements=[req2], findings=[f2], synthesis="Consolidated overview.", call_tracker=call_order)

    registry = StageRegistry([stage_a, stage_b])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Design a medical centre."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "completed"
        assert call_order == ["stage_a", "stage_b"]

        stored = get_review(session, run_id)
        assert stored is not None
        assert len(stored.result_json["requirements"]) == 2
        assert len(stored.result_json["findings"]) == 2
        assert stored.result_json["synthesis"] == "Consolidated overview."


@pytest.mark.anyio
async def test_execution_events_recorded_in_order(isolate_test_environment):
    """Audit events are recorded for start, each stage start/completion, and finish with latency."""
    session_factory, _ = isolate_test_environment

    stage_1 = DummyStage("s1", "Stage 1")
    stage_2 = DummyStage("s2", "Stage 2")
    registry = StageRegistry([stage_1, stage_2])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Test brief."))
        run_id = run.id

        await orchestrate_review(session, run_id, registry)

        stored = get_review(session, run_id)
        assert stored is not None
        events = stored.events_json
        assert len(events) == 6

        assert events[0]["step"] == "orchestrator"
        assert events[0]["type"] == "execution_started"

        assert events[1]["step"] == "s1"
        assert events[1]["type"] == "stage_started"

        assert events[2]["step"] == "s1"
        assert events[2]["type"] == "stage_completed"
        assert events[2]["latency_ms"] is not None
        assert events[2]["latency_ms"] >= 0.0

        assert events[3]["step"] == "s2"
        assert events[3]["type"] == "stage_started"

        assert events[4]["step"] == "s2"
        assert events[4]["type"] == "stage_completed"
        assert events[4]["latency_ms"] is not None
        assert events[4]["latency_ms"] >= 0.0

        assert events[5]["step"] == "orchestrator"
        assert events[5]["type"] == "execution_completed"
        assert events[5]["latency_ms"] is not None
        assert events[5]["latency_ms"] >= 0.0


@pytest.mark.anyio
async def test_final_status_awaiting_approval_when_finding_requires_approval(isolate_test_environment):
    """Runs with unblocked approval-required findings transition to 'awaiting_approval'."""
    session_factory, _ = isolate_test_environment

    f_req = _make_finding("F-APPROVAL", requires_approval=True, gate_status=GateStatus.DOWNGRADED)
    stage = DummyStage("stage_approval", findings=[f_req])
    registry = StageRegistry([stage])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Test brief."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "awaiting_approval"
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "awaiting_approval"


# ---------------------------------------------------------------------------
# Registry Validation Tests
# ---------------------------------------------------------------------------

def test_registry_empty_rejected():
    """An empty stage registry is rejected."""
    with pytest.raises(EmptyRegistryError):
        StageRegistry([])

    with pytest.raises(EmptyRegistryError):
        StageRegistry().get_stages()


def test_registry_duplicate_stage_id_rejected():
    """Duplicate stage IDs in registry are rejected."""
    stage1 = DummyStage("stage_x")
    stage2 = DummyStage("stage_x")

    with pytest.raises(DuplicateStageIdError):
        StageRegistry([stage1, stage2])

    reg = StageRegistry([stage1])
    with pytest.raises(DuplicateStageIdError):
        reg.add_stage(stage2)


def test_registry_preserves_order():
    """Registry preserves insertion order."""
    s1 = DummyStage("first")
    s2 = DummyStage("second")
    s3 = DummyStage("third")

    reg = StageRegistry([s1, s2, s3])
    stages = reg.get_stages()
    assert [s.stage_id for s in stages] == ["first", "second", "third"]


# ---------------------------------------------------------------------------
# Lifecycle and Concurrency Tests
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_missing_review_raises_typed_error(isolate_test_environment):
    """Attempting orchestration on non-existent run raises ReviewNotFoundError."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        with pytest.raises(ReviewNotFoundError):
            await orchestrate_review(session, "nonexistent-id-0000")


@pytest.mark.anyio
async def test_ineligible_status_raises_typed_error(isolate_test_environment):
    """Reviews not in 'pending' status cannot be claimed for orchestration."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Clinic brief."))
        run_id = run.id
        update_status(session, run_id, ReviewStatus.RUNNING)

        # Attempt orchestration on running review
        with pytest.raises(ReviewIneligibleError):
            await orchestrate_review(session, run_id)

        # Check DB run status remains unmodified
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "running"
        assert stored.events_json == []


@pytest.mark.anyio
async def test_second_execution_rejected(isolate_test_environment):
    """A run cannot be orchestrated a second time once completed or claimed."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Clinic brief."))
        run_id = run.id

        # First run succeeds
        await orchestrate_review(session, run_id)

        # Second run attempt on now-completed review raises ReviewIneligibleError
        with pytest.raises(ReviewIneligibleError):
            await orchestrate_review(session, run_id)


@pytest.mark.anyio
async def test_overlapping_concurrent_orchestration_rejected(isolate_test_environment):
    """Two overlapping orchestrations on separate sessions: second attempt raises ReviewIneligibleError."""
    session_factory, _ = isolate_test_environment

    stage_entered = asyncio.Event()
    stage_resume = asyncio.Event()
    stages_executed: list[str] = []

    class PausingStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "pause_stage"

        @property
        def name(self) -> str:
            return "Pausing Stage"

        async def execute(self, request: ReviewRequest, accumulated_result: ReviewResult) -> StageOutput:
            stages_executed.append(self.stage_id)
            stage_entered.set()
            # Wait deterministically for test coordination without blocking event loop
            await stage_resume.wait()
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_result=StageResult(stage_name=self.name, status=StageStatus.RUN, reason="OK"),
            )

    registry_1 = StageRegistry([PausingStage()])
    registry_2_executed: list[str] = []
    stage_2 = DummyStage("stage_two", call_tracker=registry_2_executed)
    registry_2 = StageRegistry([stage_2])

    with session_factory() as session_1, session_factory() as session_2:
        run = create_review(session_1, ReviewRequest(brief="Concurrent clinic brief."))
        run_id = run.id

        # Start task 1 on session_1
        task_1 = asyncio.create_task(orchestrate_review(session_1, run_id, registry_1))

        # Wait deterministically until task 1 has claimed the run and entered the stage
        await stage_entered.wait()

        # Attempt orchestration 2 on session_2 while task 1 is running
        with pytest.raises(ReviewIneligibleError):
            await orchestrate_review(session_2, run_id, registry_2)

        # Allow task 1 to finish
        stage_resume.set()
        outcome_1 = await task_1

        assert outcome_1.final_status == "completed"
        # Assert registry_2 stages were never executed
        assert len(registry_2_executed) == 0
        # Assert pausing stage executed exactly once
        assert stages_executed == ["pause_stage"]

        # Assert database has the correct final state
        stored = get_review(session_1, run_id)
        assert stored is not None
        assert stored.status == "completed"


# ---------------------------------------------------------------------------
# Post-Claim & Failure Handling Tests
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_corrupt_request_json_after_claim_fails_safe(isolate_test_environment):
    """Corrupt request_json after claim transitions run to failed without hanging."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Valid brief."))
        run_id = run.id

        # Corrupt request_json directly in DB row
        db_run = session.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        assert db_run is not None
        db_run.request_json = {"brief": 12345}  # Invalid: int instead of str
        session.commit()

        outcome = await orchestrate_review(session, run_id)
        assert outcome.final_status == "failed"

        stored = session.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        assert stored is not None
        assert stored.status == "failed"


@pytest.mark.anyio
async def test_corrupt_result_json_after_claim_fails_safe(isolate_test_environment):
    """Corrupt result_json after claim transitions run to failed without hanging."""
    session_factory, _ = isolate_test_environment

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Valid brief."))
        run_id = run.id

        # Corrupt result_json directly in DB row
        db_run = session.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        assert db_run is not None
        db_run.result_json = {"findings": "not_a_list"}
        session.commit()

        outcome = await orchestrate_review(session, run_id)
        assert outcome.final_status == "failed"

        stored = session.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        assert stored is not None
        assert stored.status == "failed"


@pytest.mark.anyio
async def test_stage_exception_halts_pipeline_and_marks_failed(isolate_test_environment):
    """An unhandled stage exception halts later stages and marks run failed."""
    session_factory, _ = isolate_test_environment
    call_order: list[str] = []

    f1 = _make_finding("F-1")
    stage_1 = DummyStage("s1", "Stage 1", findings=[f1], call_tracker=call_order)
    stage_2 = DummyStage("s2", "Stage 2", raise_exc=RuntimeError("Stage failure"), call_tracker=call_order)
    stage_3 = DummyStage("s3", "Stage 3", call_tracker=call_order)

    registry = StageRegistry([stage_1, stage_2, stage_3])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Clinic brief."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "failed"
        assert outcome.completed_stage_ids == ["s1"]
        assert outcome.failed_stage_id == "s2"

        # Stage 3 was never called
        assert call_order == ["s1", "s2"]

        # Stage 1 results remain persisted
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "failed"
        assert len(stored.result_json["findings"]) == 1
        assert stored.result_json["findings"][0]["id"] == "F-1"
        assert stored.result_json["degraded"] is True
        assert any("Stage 's2' failed" in err for err in stored.result_json["errors"])

        # Pipeline failure event includes latency
        fail_event = [e for e in stored.events_json if e["type"] == "execution_failed"][0]
        assert fail_event["latency_ms"] is not None
        assert fail_event["latency_ms"] >= 0.0


@pytest.mark.anyio
async def test_stage_reported_failure_halts_pipeline(isolate_test_environment):
    """A stage returning success=False halts pipeline and marks review failed."""
    session_factory, _ = isolate_test_environment
    call_order: list[str] = []

    stage_1 = DummyStage("s1", "Stage 1", success=False, call_tracker=call_order)
    stage_2 = DummyStage("s2", "Stage 2", call_tracker=call_order)
    registry = StageRegistry([stage_1, stage_2])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "failed"
        assert outcome.completed_stage_ids == []
        assert outcome.failed_stage_id == "s1"
        assert call_order == ["s1"]

        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "failed"


@pytest.mark.anyio
async def test_failed_stage_output_never_merged(isolate_test_environment):
    """Outputs from a failing stage are not merged into accumulated result."""
    session_factory, _ = isolate_test_environment

    f_bad = _make_finding("F-BAD")
    stage_fail = DummyStage("s_bad", findings=[f_bad], success=False)
    registry = StageRegistry([stage_fail])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        await orchestrate_review(session, run_id, registry)

        stored = get_review(session, run_id)
        assert stored is not None
        # F-BAD was never merged
        assert stored.result_json["findings"] == []


@pytest.mark.anyio
async def test_failed_stage_results_not_appended_to_stage_results(isolate_test_environment):
    """Failed stage's StageResult is NOT appended to result_json['stage_results']."""
    session_factory, _ = isolate_test_environment

    stage_1 = DummyStage("s1", "Stage 1")
    stage_2 = DummyStage("s2", "Stage 2", success=False)
    registry = StageRegistry([stage_1, stage_2])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry)
        assert outcome.final_status == "failed"

        stored = get_review(session, run_id)
        assert stored is not None
        stage_names = [sr["stage_name"] for sr in stored.result_json["stage_results"]]
        assert "Stage 1" in stage_names
        assert "Stage 2" not in stage_names


@pytest.mark.anyio
async def test_duplicate_finding_id_rejected_during_merge(isolate_test_environment):
    """Duplicate finding IDs across stages fail gracefully and mark run failed."""
    session_factory, _ = isolate_test_environment

    f_dup1 = _make_finding("F-DUPLICATE")
    f_dup2 = _make_finding("F-DUPLICATE")

    stage_1 = DummyStage("s1", findings=[f_dup1])
    stage_2 = DummyStage("s2", findings=[f_dup2])
    registry = StageRegistry([stage_1, stage_2])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "failed"
        assert outcome.completed_stage_ids == ["s1"]
        assert outcome.failed_stage_id == "s2"


@pytest.mark.anyio
async def test_earlier_findings_survive_duplicate_finding_failure(isolate_test_environment):
    """Stage 1 finding remains persisted when stage 2 produces a duplicate finding ID."""
    session_factory, _ = isolate_test_environment

    f1 = _make_finding("F-1")
    f1_dup = _make_finding("F-1")
    f2_extra = _make_finding("F-2")
    req2 = Requirement(
        description="Should not be merged from failing stage",
        category=RequirementCategory.REQUIREMENT,
    )

    stage_1 = DummyStage("s1", "Stage 1", findings=[f1])
    stage_2 = DummyStage(
        "s2",
        "Stage 2",
        findings=[f1_dup, f2_extra],
        requirements=[req2],
        synthesis="Should not be merged",
    )
    registry = StageRegistry([stage_1, stage_2])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "failed"
        assert outcome.completed_stage_ids == ["s1"]
        assert outcome.failed_stage_id == "s2"

        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "failed"
        assert [f["id"] for f in stored.result_json["findings"]] == ["F-1"]
        assert stored.result_json["requirements"] == []
        assert stored.result_json["synthesis"] is None
        stage_names = [sr["stage_name"] for sr in stored.result_json["stage_results"]]
        assert stage_names == ["Stage 1"]


@pytest.mark.anyio
async def test_synthesis_preservation_when_later_stage_returns_empty_string(isolate_test_environment):
    """A later stage returning empty string or whitespace synthesis does NOT overwrite existing synthesis."""
    session_factory, _ = isolate_test_environment

    stage_1 = DummyStage("s1", synthesis="Existing high quality synthesis.")
    stage_2 = DummyStage("s2", synthesis="")
    stage_3 = DummyStage("s3", synthesis="   \t  ")
    registry = StageRegistry([stage_1, stage_2, stage_3])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry)
        assert outcome.final_status == "completed"

        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.result_json["synthesis"] == "Existing high quality synthesis."


@pytest.mark.anyio
async def test_database_failure_during_orchestration_recovers_to_failed(isolate_test_environment):
    """A database error triggers rollback and transitions the run to 'failed'."""
    session_factory, _ = isolate_test_environment

    stage = DummyStage("s1")
    registry = StageRegistry([stage])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        # Patch save_results to simulate database failure during stage merge
        with patch("app.core.orchestrator.save_results", side_effect=OperationalError("SAVE", {}, Exception("Disk error"))):
            outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "failed"
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "failed"


@pytest.mark.anyio
async def test_failure_state_update_raising_sqlalchemy_error_raises_orchestration_error(isolate_test_environment):
    """If update_status(..., FAILED) raises SQLAlchemyError, OrchestrationError is raised."""
    session_factory, _ = isolate_test_environment

    stage = DummyStage("s_fail", success=False)
    registry = StageRegistry([stage])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        with patch("app.core.orchestrator.update_status", side_effect=OperationalError("UPDATE", {}, Exception("DB lock"))):
            with pytest.raises(OrchestrationError) as exc_info:
                await orchestrate_review(session, run_id, registry)

        assert "Failed to record failure status" in str(exc_info.value)


@pytest.mark.anyio
async def test_failure_state_update_raising_value_error_raises_orchestration_error(isolate_test_environment):
    """If update_status(..., FAILED) raises ValueError, OrchestrationError is raised."""
    session_factory, _ = isolate_test_environment

    stage = DummyStage("s_fail", success=False)
    registry = StageRegistry([stage])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        with patch("app.core.orchestrator.update_status", side_effect=ValueError("Invalid transition")):
            with pytest.raises(OrchestrationError) as exc_info:
                await orchestrate_review(session, run_id, registry)

        assert "Failed to record failure status" in str(exc_info.value)


@pytest.mark.anyio
async def test_recovery_update_status_called_exactly_once_on_sqlalchemy_error(isolate_test_environment):
    """When recovery update_status(..., FAILED) raises SQLAlchemyError, no second attempt occurs."""
    session_factory, _ = isolate_test_environment

    stage = DummyStage("s_fail", success=False)
    registry = StageRegistry([stage])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        with patch(
            "app.core.orchestrator.update_status",
            side_effect=OperationalError("UPDATE", {}, Exception("DB lock")),
        ) as mock_update:
            with pytest.raises(OrchestrationError):
                await orchestrate_review(session, run_id, registry)

        mock_update.assert_called_once_with(session, run_id, ReviewStatus.FAILED)


@pytest.mark.anyio
async def test_recovery_update_status_called_exactly_once_on_value_error(isolate_test_environment):
    """When recovery update_status(..., FAILED) raises ValueError, no second attempt occurs."""
    session_factory, _ = isolate_test_environment

    stage = DummyStage("s_fail", success=False)
    registry = StageRegistry([stage])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        with patch(
            "app.core.orchestrator.update_status",
            side_effect=ValueError("Invalid transition"),
        ) as mock_update:
            with pytest.raises(OrchestrationError):
                await orchestrate_review(session, run_id, registry)

        mock_update.assert_called_once_with(session, run_id, ReviewStatus.FAILED)


@pytest.mark.anyio
async def test_failure_persistence_errors_handled_cleanly(isolate_test_environment):
    """If save_results fails during failure handling, run is still transitioned to failed."""
    session_factory, _ = isolate_test_environment

    stage = DummyStage("s_fail", success=False)
    registry = StageRegistry([stage])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        # Patch save_results to fail on failure save
        with patch("app.core.orchestrator.save_results", side_effect=OperationalError("SAVE", {}, Exception("Disk error"))):
            outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "failed"
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "failed"


@pytest.mark.anyio
async def test_append_event_raising_value_error_marks_run_failed(isolate_test_environment):
    """If append_event raises ValueError, run does not get stuck in running and is marked failed."""
    session_factory, _ = isolate_test_environment

    stage = DummyStage("s1")
    registry = StageRegistry([stage])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        with patch("app.core.orchestrator.append_event", side_effect=ValueError("Corrupt event")):
            outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "failed"
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "failed"


@pytest.mark.anyio
async def test_failed_stage_cannot_inject_mutations_into_accumulated_result(isolate_test_environment):
    """A failing stage mutating its input accumulated_result cannot persist injected findings."""
    session_factory, _ = isolate_test_environment

    class InjectingFailingStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "s2_injector"

        @property
        def name(self) -> str:
            return "Injecting Failing Stage"

        async def execute(
            self,
            request: ReviewRequest,
            accumulated_result: ReviewResult,
        ) -> StageOutput:
            accumulated_result.findings.append(_make_finding("F-INJECTED"))
            raise RuntimeError("Stage failed after mutating input")

    stage_1 = DummyStage("s1", "Stage 1", findings=[_make_finding("F-1")])
    stage_2 = InjectingFailingStage()
    registry = StageRegistry([stage_1, stage_2])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "failed"
        assert outcome.completed_stage_ids == ["s1"]
        assert outcome.failed_stage_id == "s2_injector"

        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "failed"
        finding_ids = [f["id"] for f in stored.result_json["findings"]]
        assert finding_ids == ["F-1"]
        assert "F-INJECTED" not in finding_ids
        stage_names = [sr["stage_name"] for sr in stored.result_json["stage_results"]]
        assert stage_names == ["Stage 1"]


@pytest.mark.anyio
async def test_successful_stage_cannot_delete_earlier_findings_via_input_mutation(isolate_test_environment):
    """A successful stage clearing its input findings cannot delete earlier persisted findings."""
    session_factory, _ = isolate_test_environment

    class ClearingSuccessStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "s2_clearer"

        @property
        def name(self) -> str:
            return "Clearing Success Stage"

        async def execute(
            self,
            request: ReviewRequest,
            accumulated_result: ReviewResult,
        ) -> StageOutput:
            accumulated_result.findings.clear()
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_result=StageResult(
                    stage_name=self.name,
                    status=StageStatus.RUN,
                    reason="Completed after clearing input copy",
                ),
                findings=[_make_finding("F-2")],
            )

    stage_1 = DummyStage("s1", "Stage 1", findings=[_make_finding("F-1")])
    stage_2 = ClearingSuccessStage()
    registry = StageRegistry([stage_1, stage_2])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Brief."))
        run_id = run.id

        outcome = await orchestrate_review(session, run_id, registry)

        assert outcome.final_status == "completed"
        assert outcome.completed_stage_ids == ["s1", "s2_clearer"]
        assert outcome.failed_stage_id is None

        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == "completed"
        finding_ids = [f["id"] for f in stored.result_json["findings"]]
        assert finding_ids == ["F-1", "F-2"]
        stage_names = [sr["stage_name"] for sr in stored.result_json["stage_results"]]
        assert stage_names == ["Stage 1", "Clearing Success Stage"]


# ---------------------------------------------------------------------------
# Security Tests
# ---------------------------------------------------------------------------

@pytest.mark.anyio
async def test_secret_in_stage_exception_is_never_leaked(isolate_test_environment, caplog):
    """Ensure sensitive data inside exceptions never appears in DB, events, outcome or logs."""
    session_factory, _ = isolate_test_environment

    secret_key = "TOP_SECRET_CREDENTIAL_KEY_XYZ_98765"
    leaking_stage = DummyStage("leaker", raise_exc=RuntimeError(f"Connection failed: {secret_key}"))
    registry = StageRegistry([leaking_stage])

    with caplog.at_level(logging.DEBUG):
        with session_factory() as session:
            run = create_review(session, ReviewRequest(brief="Brief."))
            run_id = run.id

            outcome = await orchestrate_review(session, run_id, registry)

            # 1. Assert not in outcome
            outcome_json = outcome.model_dump_json()
            assert secret_key not in outcome_json

            # 2. Assert not in stored database data
            stored = get_review(session, run_id)
            assert stored is not None
            assert secret_key not in str(stored.result_json)
            assert secret_key not in str(stored.events_json)

            # 3. Assert not in application logs
            assert secret_key not in caplog.text


# ---------------------------------------------------------------------------
# Multi StageResult (StageOutput Option 2) Tests
# ---------------------------------------------------------------------------


def test_stage_output_rejects_empty_stage_results_and_extra_fields():
    """StageOutput rejects missing stage_result+stage_results and preserves extra='forbid'."""
    with pytest.raises(ValidationError):
        StageOutput(stage_id="empty", success=True)

    with pytest.raises(ValidationError):
        StageOutput(stage_id="empty_list", success=True, stage_result=None, stage_results=[])

    with pytest.raises(ValidationError):
        StageOutput(
            stage_id="extra_field",
            success=True,
            stage_result=StageResult(stage_name="S", status=StageStatus.RUN, reason="ok"),
            unexpected_extra="forbidden",  # type: ignore[call-arg]
        )

    # _merge_stage_output also rejects an empty output even if Pydantic validation was bypassed
    unvalidated = StageOutput.model_construct(
        stage_id="bypassed",
        success=True,
        stage_result=None,
        stage_results=[],
        requirements=[],
        findings=[],
        disagreements=[],
        missing_information=[],
        contradictions=[],
        clarification_questions=[],
        errors=[],
        synthesis=None,
        degraded=False,
    )
    with pytest.raises(StageExecutionError):
        _merge_stage_output(ReviewResult(), unvalidated)


def test_merge_stage_output_single_multiple_both_and_no_mutation():
    """Verify single stage_result, multiple stage_results, both combined, ordering, and immutability."""
    initial = ReviewResult(
        stage_results=[StageResult(stage_name="Existing", status=StageStatus.RUN, reason="done")]
    )
    initial_snapshot = initial.model_dump()

    # 1. Single stage_result (existing behaviour)
    out_single = StageOutput(
        stage_id="s1",
        success=True,
        stage_result=StageResult(stage_name="Single", status=StageStatus.RUN, reason="ok"),
    )
    merged_1 = _merge_stage_output(initial, out_single)
    assert [sr.stage_name for sr in merged_1.stage_results] == ["Existing", "Single"]
    assert initial.model_dump() == initial_snapshot

    # 2. Multiple stage_results only (stage_result=None)
    out_multi = StageOutput(
        stage_id="s2",
        success=True,
        stage_results=[
            StageResult(stage_name="circulation", status=StageStatus.RUN, reason="ok"),
            StageResult(stage_name="daylight", status=StageStatus.SKIPPED, reason="no windows"),
            StageResult(stage_name="privacy", status=StageStatus.DEGRADED, reason="partial"),
        ],
    )
    merged_2 = _merge_stage_output(merged_1, out_multi)
    assert [sr.stage_name for sr in merged_2.stage_results] == [
        "Existing",
        "Single",
        "circulation",
        "daylight",
        "privacy",
    ]
    assert [sr.status for sr in merged_2.stage_results[2:]] == [
        StageStatus.RUN,
        StageStatus.SKIPPED,
        StageStatus.DEGRADED,
    ]

    # 3. Both stage_result and stage_results together -> stage_result first, then stage_results in order
    out_both = StageOutput(
        stage_id="s3",
        success=True,
        stage_result=StageResult(stage_name="Overall", status=StageStatus.RUN, reason="summary"),
        stage_results=[
            StageResult(stage_name="clearance", status=StageStatus.RUN, reason="ok"),
            StageResult(stage_name="adjacency", status=StageStatus.RUN, reason="ok"),
        ],
    )
    merged_2_snapshot = merged_2.model_dump()
    merged_3 = _merge_stage_output(merged_2, out_both)
    assert [sr.stage_name for sr in merged_3.stage_results] == [
        "Existing",
        "Single",
        "circulation",
        "daylight",
        "privacy",
        "Overall",
        "clearance",
        "adjacency",
    ]
    assert merged_2.model_dump() == merged_2_snapshot


@pytest.mark.anyio
async def test_orchestrator_persists_multiple_stage_results_in_order(isolate_test_environment):
    """One stage emitting 5 dimension stage_results persists them in exact order between other stages."""
    session_factory, _ = isolate_test_environment

    class FiveDimensionStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "multi_dim"

        @property
        def name(self) -> str:
            return "Multi Dimension"

        async def execute(
            self,
            request: ReviewRequest,
            accumulated_result: ReviewResult,
        ) -> StageOutput:
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_results=[
                    StageResult(stage_name="circulation", status=StageStatus.RUN, reason="ok"),
                    StageResult(stage_name="daylight", status=StageStatus.SKIPPED, reason="no north"),
                    StageResult(stage_name="privacy", status=StageStatus.RUN, reason="ok"),
                    StageResult(stage_name="clearance", status=StageStatus.DEGRADED, reason="scale unknown"),
                    StageResult(stage_name="adjacency", status=StageStatus.RUN, reason="ok"),
                ],
                degraded=True,
            )

    registry = StageRegistry(
        [
            DummyStage("s_before", "Before Stage"),
            FiveDimensionStage(),
            DummyStage("s_after", "After Stage"),
        ]
    )

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Multi-dimension test."))
        outcome = await orchestrate_review(session, run.id, registry)

        assert outcome.final_status == "completed"
        assert outcome.completed_stage_ids == ["s_before", "multi_dim", "s_after"]

        stored = get_review(session, run.id)
        assert stored is not None
        assert [sr["stage_name"] for sr in stored.result_json["stage_results"]] == [
            "Before Stage",
            "circulation",
            "daylight",
            "privacy",
            "clearance",
            "adjacency",
            "After Stage",
        ]


@pytest.mark.anyio
async def test_stage_results_100_item_limit_enforced_and_preserves_prior_results(
    isolate_test_environment,
):
    """Exceeding the 100-item stage_results limit fails merge cleanly and preserves earlier results."""
    session_factory, _ = isolate_test_environment

    class OverflowStageResultsStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "overflow_sr"

        @property
        def name(self) -> str:
            return "Overflow Stage Results"

        async def execute(
            self,
            request: ReviewRequest,
            accumulated_result: ReviewResult,
        ) -> StageOutput:
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_results=[
                    StageResult(stage_name=f"dim_{i}", status=StageStatus.RUN, reason="ok")
                    for i in range(100)
                ],
            )

    # Stage 1 adds 1 stage_result; Stage 2 attempts to add 100 more -> total 101 > 100
    registry = StageRegistry([DummyStage("s1", "First Stage"), OverflowStageResultsStage()])

    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Limit test."))
        outcome = await orchestrate_review(session, run.id, registry)

        assert outcome.final_status == "failed"
        assert outcome.completed_stage_ids == ["s1"]
        assert outcome.failed_stage_id == "overflow_sr"

        stored = get_review(session, run.id)
        assert stored is not None
        assert stored.status == "failed"
        assert [sr["stage_name"] for sr in stored.result_json["stage_results"]] == ["First Stage"]
