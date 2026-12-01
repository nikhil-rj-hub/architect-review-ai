"""Tests for Milestone 2.2.8: Runtime Pipeline Integration.

Covers:
A. End-to-end HTTP execution (POST 201 pending -> background run -> GET completed)
B. Human approval HTTP lifecycle (POST -> awaiting_approval -> 409 on blocked -> decisions -> completed)
C. Gemini degradation through HTTP lifecycle (no secret leakage)
D. Startup recovery (interrupted running -> failed with partial results; orphaned pending -> re-enqueued)
E. Session isolation (background runner succeeds after request DB session closes)
F. Bounded concurrency (Semaphore respected, no duplicate execution or SQLite lock errors)
G. Failure handling and bounded graceful shutdown (no unhandled task exceptions, recoverable state)

All tests use isolated temporary SQLite databases and injected fake Gemini clients.
No test reads a real .env file or makes any live network call.
"""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core import settings as settings_module
from app.core.runner import (
    ReviewRunner,
    StartupRecoveryError,
    fail_pending_run_if_still_pending,
    get_review_runner,
    reset_review_runner,
)
from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import (
    ConfidenceLabel,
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
from app.core.settings import Settings
from app.db.models import Base, ReviewRun, ReviewStatus
from app.db.persistence import (
    append_event,
    create_review,
    get_review,
    save_results,
    update_status,
)
from app.db.session import create_app_engine, get_db, reset_engine
from app.llm.client import GeminiConfigurationError, GeminiTimeoutError
from app.main import app, lifespan
from app.stages import BaseStage, StageOutput, StageRegistry, get_default_registry


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


class FakeGeminiClient:
    """Deterministic fake Gemini client supporting optional asyncio.Event synchronization."""

    def __init__(
        self,
        *,
        router: Any = None,
        exc: Exception | None = None,
        on_call_started: asyncio.Event | None = None,
        release_gate: asyncio.Event | None = None,
    ) -> None:
        self._router = router
        self._exc = exc
        self._on_call_started = on_call_started
        self._release_gate = release_gate
        self.call_count = 0

    async def generate_json(self, prompt: str) -> dict[str, Any]:
        self.call_count += 1
        if self._on_call_started is not None:
            self._on_call_started.set()
        if self._release_gate is not None:
            await self._release_gate.wait()
        if self._exc is not None:
            raise self._exc
        if self._router is not None:
            return self._router(prompt)
        return _default_clean_router(prompt)


def _default_clean_router(prompt: str) -> dict[str, Any]:
    """Minimal valid responses for all 4 default pipeline stages."""
    if '"disagreements"' in prompt:
        return {"disagreements": []}
    if '"dimensions"' in prompt:
        return {
            "dimensions": {
                "circulation": {"findings": []},
                "daylight": {"findings": []},
                "privacy": {"findings": []},
                "clearance": {"findings": []},
                "adjacency": {"findings": []},
            }
        }
    if '"requirements"' in prompt and '"missing_information"' not in prompt:
        return {"requirements": []}
    return {
        "missing_information": [],
        "ambiguities": [],
        "contradictions": [],
        "trade_offs": [],
        "clarification_questions": [],
    }


def _approval_and_blocked_router(prompt: str) -> dict[str, Any]:
    """Produces one BLOCKED orientation claim and one unblocked HIGH privacy finding."""
    if '"disagreements"' in prompt:
        return {"disagreements": []}
    if '"dimensions"' in prompt:
        return {
            "dimensions": {
                "circulation": {"findings": []},
                "daylight": {
                    "findings": [
                        {
                            "title": "South glare risk",
                            "description": "Living Room faces south with strong afternoon sun.",
                            "design_consequence": "Potential glare.",
                            "recommended_action": "Add shading.",
                            "severity": "high",
                            "evidence_ids": ["EV_ROOM:R1"],
                            "layout_change": False,
                        }
                    ]
                },
                "privacy": {
                    "findings": [
                        {
                            "title": "Direct bedroom entry from living room",
                            "description": "Bedroom (R2) opens directly from Living Room (R1) via door[1].",
                            "design_consequence": "Reduced visual and acoustic privacy.",
                            "recommended_action": "Relocate bedroom doorway via a buffered vestibule.",
                            "severity": "high",
                            "evidence_ids": ["EV_ROOM:R1", "EV_ROOM:R2", "EV_DOOR:1"],
                            "layout_change": True,
                        }
                    ]
                },
                "clearance": {"findings": []},
                "adjacency": {"findings": []},
            }
        }
    if '"requirements"' in prompt and '"missing_information"' not in prompt:
        return {
            "requirements": [
                {
                    "description": "Private sleeping zone",
                    "category": "requirement",
                    "priority": "high",
                    "explicit": True,
                    "quote": "private sleeping zone",
                }
            ]
        }
    return {
        "missing_information": [],
        "ambiguities": [],
        "contradictions": [],
        "trade_offs": [],
        "clarification_questions": [],
    }


def _sample_floor_plan_payload() -> dict[str, Any]:
    return {
        "brief": "Design a 1-bedroom apartment with a private sleeping zone.",
        "floor_plan": {
            "scale_status": "reliable",
            "north_direction": None,
            "total_area_sqm": 40.0,
            "rooms": [
                {
                    "id": "R1",
                    "name": "Living Room",
                    "length_m": 5.0,
                    "width_m": 4.0,
                    "area_sqm": 20.0,
                    "windows": [{"description": "W1"}],
                },
                {
                    "id": "R2",
                    "name": "Bedroom",
                    "length_m": 4.0,
                    "width_m": 3.5,
                    "area_sqm": 14.0,
                    "windows": [{"description": "W2"}],
                },
                {
                    "id": "R3",
                    "name": "Bathroom",
                    "length_m": 3.0,
                    "width_m": 2.0,
                    "area_sqm": 6.0,
                    "windows": [],
                },
            ],
            "doors": [
                {"endpoints": ["outside", "R1"], "width_m": 0.9},
                {"endpoints": ["R1", "R2"], "width_m": 0.85},
                {"endpoints": ["R1", "R3"], "width_m": 0.72},
            ],
            "furniture": [
                {"name": "Sofa", "room_id": "R1", "length_m": 2.2, "width_m": 0.9},
            ],
        },
    }


@pytest.fixture
def isolated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated temporary SQLite database and session factory without reading .env."""
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})
    reset_engine()
    reset_review_runner()
    app.dependency_overrides.clear()

    db_file = tmp_path / "runtime_integration_test.db"
    db_url = f"sqlite:///{db_file}"
    settings_module._settings = Settings(DATABASE_URL=db_url, GEMINI_API_KEY=None)

    engine = create_app_engine(db_url)
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _override_get_db() -> Generator[Session, None, None]:
        session = factory()
        try:
            yield session
        finally:
            session.close()

    app.dependency_overrides[get_db] = _override_get_db

    yield factory, engine

    app.dependency_overrides.clear()
    reset_review_runner()
    engine.dispose()
    reset_engine()
    settings_module._settings = None


# ---------------------------------------------------------------------------
# A. End-to-End HTTP Execution (POST 201 pending -> background -> GET completed)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_http_submit_returns_pending_immediately_and_completes_in_background(isolated_db):
    """A: POST returns 201 pending without waiting for Gemini; GET sees running then completed."""
    session_factory, _ = isolated_db
    started = asyncio.Event()
    release = asyncio.Event()
    fake = FakeGeminiClient(on_call_started=started, release_gate=release)

    runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=lambda: get_default_registry(gemini_client=fake),
    )
    app.dependency_overrides[get_review_runner] = lambda: runner

    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            post_resp = await client.post(
                "/v1/reviews",
                json={"brief": "Design a sunlit studio apartment."},
            )
            assert post_resp.status_code == 201
            post_body = post_resp.json()
            run_id = post_body["run_id"]
            assert post_body["status"] == "pending"
            assert "created_at" in post_body

            # Background execution starts independently while HTTP POST has already returned
            await asyncio.wait_for(started.wait(), timeout=5.0)
            mid_resp = await client.get(f"/v1/reviews/{run_id}")
            assert mid_resp.status_code == 200
            assert mid_resp.json()["status"] == "running"
            assert any(e["type"] == "execution_started" for e in mid_resp.json()["events"])

            # Release Gemini calls and wait deterministically for runner idle
            release.set()
            await runner.wait_for_idle(timeout=5.0)

            get_resp = await client.get(f"/v1/reviews/{run_id}")
            assert get_resp.status_code == 200
            body = get_resp.json()
            assert body["status"] == "completed"
            assert body["result"] is not None
            assert len(body["result"]["stage_results"]) == 8
            assert body["result"]["synthesis"]
            assert "## 6. Architect Approval Queue" in body["result"]["synthesis"]
            assert any(e["type"] == "execution_completed" for e in body["events"])


# ---------------------------------------------------------------------------
# B. Human Approval HTTP Lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_http_human_approval_lifecycle_end_to_end(isolated_db):
    """B: POST -> awaiting_approval -> 409 on blocked -> accept/reject eligible -> completed -> GET."""
    session_factory, _ = isolated_db
    fake = FakeGeminiClient(router=_approval_and_blocked_router)

    runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=lambda: get_default_registry(gemini_client=fake),
    )
    app.dependency_overrides[get_review_runner] = lambda: runner

    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            post_resp = await client.post("/v1/reviews", json=_sample_floor_plan_payload())
            assert post_resp.status_code == 201
            assert post_resp.json()["status"] == "pending"
            run_id = post_resp.json()["run_id"]

            await runner.wait_for_idle(timeout=5.0)

            get_resp = await client.get(f"/v1/reviews/{run_id}")
            assert get_resp.status_code == 200
            body = get_resp.json()
            assert body["status"] == "awaiting_approval"
            assert body["result"]["synthesis"]

            findings = body["result"]["findings"]
            blocked_ids = [f["id"] for f in findings if f["gate_status"] == "blocked"]
            approval_ids = [a["finding_id"] for a in body["approvals"]]
            assert len(blocked_ids) >= 1
            assert len(approval_ids) >= 1
            for bid in blocked_ids:
                assert bid not in approval_ids

            # Blocked finding rejected with 409
            blk_resp = await client.post(
                f"/v1/reviews/{run_id}/decisions",
                json={
                    "finding_id": blocked_ids[0],
                    "action": "accept",
                    "reviewer": "Lead Architect",
                },
            )
            assert blk_resp.status_code == 409

            # Decide all eligible findings (mix accept and reject)
            last_status = None
            for idx, fid in enumerate(approval_ids):
                action = "reject" if idx == 0 else "accept"
                dec_resp = await client.post(
                    f"/v1/reviews/{run_id}/decisions",
                    json={
                        "finding_id": fid,
                        "action": action,
                        "reviewer": "Lead Architect",
                        "note": f"Decision on {fid}",
                    },
                )
                assert dec_resp.status_code == 200
                last_status = dec_resp.json()["status"]

            assert last_status == "completed"

            # Verify persistence via GET
            final_get = await client.get(f"/v1/reviews/{run_id}")
            assert final_get.status_code == 200
            final_body = final_get.json()
            assert final_body["status"] == "completed"
            assert len(final_body["decisions"]) == len(approval_ids)
            states = {a["finding_id"]: a["state"] for a in final_body["approvals"]}
            assert states[approval_ids[0]] == "rejected"
            # Rejected finding remains visible in persisted findings
            assert any(f["id"] == approval_ids[0] for f in final_body["result"]["findings"])


# ---------------------------------------------------------------------------
# C. Gemini Degradation Through HTTP Flow
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_http_gemini_degradation_preserves_deterministic_results_without_leaking_secrets(
    isolated_db,
):
    """C: Failing Gemini client degrades gracefully, keeps deterministic findings, leaks no secrets."""
    session_factory, _ = isolated_db
    secret = "AIzaSyFakeSecretNeverLeak98765"
    fake = FakeGeminiClient(exc=GeminiConfigurationError(f"Auth failed with key {secret}"))

    runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=lambda: get_default_registry(gemini_client=fake),
    )
    app.dependency_overrides[get_review_runner] = lambda: runner

    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            post_resp = await client.post("/v1/reviews", json=_sample_floor_plan_payload())
            assert post_resp.status_code == 201
            run_id = post_resp.json()["run_id"]

            await runner.wait_for_idle(timeout=5.0)

            get_resp = await client.get(f"/v1/reviews/{run_id}")
            assert get_resp.status_code == 200
            body = get_resp.json()
            assert body["status"] == "completed"
            assert body["result"]["degraded"] is True
            assert body["result"]["synthesis"]
            # Deterministic geometry & windowless findings still preserved
            finding_ids = {f["id"] for f in body["result"]["findings"]}
            assert "geometry_narrow_door:2" in finding_ids
            assert "arch_daylight_no_windows:R3" in finding_ids
            assert secret not in get_resp.text


# ---------------------------------------------------------------------------
# D. Startup Recovery (Interrupted Running + Orphaned Pending)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_startup_recovery_fails_interrupted_running_and_reenqueues_pending(isolated_db):
    """D: Lifespan startup marks running runs failed (keeping partial results) and processes pending runs."""
    session_factory, _ = isolated_db

    # Seed DB BEFORE app startup to simulate a previous process crash
    with session_factory() as session:
        running_run = create_review(session, ReviewRequest(brief="Interrupted review brief."))
        running_id = running_run.id
        update_status(session, running_id, ReviewStatus.RUNNING)
        append_event(
            session,
            running_id,
            Event(step="orchestrator", type="execution_started", message="Started before crash."),
        )
        save_results(
            session,
            running_id,
            ReviewResult(
                requirements=[
                    Requirement(
                        description="Natural daylight in studio",
                        category=RequirementCategory.REQUIREMENT,
                    )
                ],
                stage_results=[
                    StageResult(
                        stage_name="Requirements Extraction",
                        status=StageStatus.RUN,
                        reason="Completed before crash.",
                    )
                ],
            ),
        )

        pending_run = create_review(session, ReviewRequest(brief="Queued before restart."))
        pending_id = pending_run.id

    exec_counts: dict[str, int] = {}

    class _CountingStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "counting_stage"

        @property
        def name(self) -> str:
            return "Counting Stage"

        async def execute(self, request: ReviewRequest, accumulated_result: ReviewResult) -> StageOutput:
            exec_counts[request.brief] = exec_counts.get(request.brief, 0) + 1
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_result=StageResult(
                    stage_name=self.name,
                    status=StageStatus.RUN,
                    reason="Executed cleanly after restart.",
                ),
                synthesis="Recovered synthesis.",
            )

    runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=lambda: StageRegistry([_CountingStage()]),
    )
    app.dependency_overrides[get_review_runner] = lambda: runner

    async with lifespan(app):
        await runner.wait_for_idle(timeout=5.0)

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            # 1. Interrupted running review -> marked failed, partial results & events preserved
            r_failed = await client.get(f"/v1/reviews/{running_id}")
            assert r_failed.status_code == 200
            failed_body = r_failed.json()
            assert failed_body["status"] == "failed"
            assert len(failed_body["result"]["requirements"]) == 1
            assert failed_body["result"]["requirements"][0]["description"] == "Natural daylight in studio"
            event_types = [e["type"] for e in failed_body["events"]]
            assert "execution_started" in event_types
            assert "execution_failed" in event_types
            restart_events = [e for e in failed_body["events"] if e.get("error") == "ServerRestart"]
            assert len(restart_events) == 1

            # 2. Orphaned pending review -> re-enqueued and executed exactly once
            r_pending = await client.get(f"/v1/reviews/{pending_id}")
            assert r_pending.status_code == 200
            pending_body = r_pending.json()
            assert pending_body["status"] == "completed"
            assert pending_body["result"]["synthesis"] == "Recovered synthesis."
            assert exec_counts.get("Queued before restart.") == 1
            assert "Interrupted review brief." not in exec_counts


# ---------------------------------------------------------------------------
# E. Session Isolation
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_background_runner_uses_fresh_session_after_request_session_closes(isolated_db):
    """E: Background runner works reliably after the HTTP request session closes."""
    session_factory, _ = isolated_db
    request_session_closed = asyncio.Event()
    release_bg = asyncio.Event()
    runner_sessions_closed: list[bool] = []

    def _tracked_request_db() -> Generator[Session, None, None]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()
            request_session_closed.set()

    def _tracked_runner_session() -> Session:
        session = session_factory()
        original_close = session.close

        def _wrapped_close() -> None:
            runner_sessions_closed.append(True)
            original_close()

        session.close = _wrapped_close  # type: ignore[method-assign]
        return session

    class _WaitForRequestCloseStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "session_check"

        @property
        def name(self) -> str:
            return "Session Check"

        async def execute(self, request: ReviewRequest, accumulated_result: ReviewResult) -> StageOutput:
            # Wait until POST /v1/reviews request session has explicitly closed
            await asyncio.wait_for(request_session_closed.wait(), timeout=5.0)
            await asyncio.wait_for(release_bg.wait(), timeout=5.0)
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_result=StageResult(stage_name=self.name, status=StageStatus.RUN, reason="OK"),
                synthesis="Completed with independent session.",
            )

    runner = ReviewRunner(
        session_factory=_tracked_runner_session,
        registry_factory=lambda: StageRegistry([_WaitForRequestCloseStage()]),
    )
    app.dependency_overrides[get_db] = _tracked_request_db
    app.dependency_overrides[get_review_runner] = lambda: runner

    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            post_resp = await client.post("/v1/reviews", json={"brief": "Session isolation test."})
            assert post_resp.status_code == 201
            run_id = post_resp.json()["run_id"]

            # Request session must now be closed
            assert request_session_closed.is_set()
            release_bg.set()
            await runner.wait_for_idle(timeout=5.0)

            get_resp = await client.get(f"/v1/reviews/{run_id}")
            assert get_resp.status_code == 200
            assert get_resp.json()["status"] == "completed"
            assert get_resp.json()["result"]["synthesis"] == "Completed with independent session."
            # Runner's own session(s) closed reliably in finally
            assert len(runner_sessions_closed) >= 1


# ---------------------------------------------------------------------------
# F. Concurrency Bound & Deduplication
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_runner_respects_concurrency_bound_without_duplicate_or_db_errors(isolated_db):
    """F: Semaphore(1) serialises concurrent submissions with zero duplicate runs or SQLite errors."""
    session_factory, _ = isolated_db
    in_flight = 0
    peak_in_flight = 0
    executed_briefs: list[str] = []

    class _ConcurrencyProbeStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "concurrency_probe"

        @property
        def name(self) -> str:
            return "Concurrency Probe"

        async def execute(self, request: ReviewRequest, accumulated_result: ReviewResult) -> StageOutput:
            nonlocal in_flight, peak_in_flight
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            try:
                # Yield control across loop turns so any unguarded concurrency would overlap
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                executed_briefs.append(request.brief)
            finally:
                in_flight -= 1
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_result=StageResult(stage_name=self.name, status=StageStatus.RUN, reason="OK"),
                synthesis=f"Done: {request.brief}",
            )

    runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=lambda: StageRegistry([_ConcurrencyProbeStage()]),
        max_concurrency=1,
    )
    app.dependency_overrides[get_review_runner] = lambda: runner

    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            responses = await asyncio.gather(
                client.post("/v1/reviews", json={"brief": "Concurrent brief 1"}),
                client.post("/v1/reviews", json={"brief": "Concurrent brief 2"}),
                client.post("/v1/reviews", json={"brief": "Concurrent brief 3"}),
            )
            run_ids = [r.json()["run_id"] for r in responses]
            assert all(r.status_code == 201 for r in responses)

            # Duplicate manual enqueue of an already-scheduled/completed run is ignored safely
            runner.enqueue(run_ids[0])
            await runner.wait_for_idle(timeout=5.0)

            assert peak_in_flight == 1
            assert sorted(executed_briefs) == [
                "Concurrent brief 1",
                "Concurrent brief 2",
                "Concurrent brief 3",
            ]
            for rid in run_ids:
                g = await client.get(f"/v1/reviews/{rid}")
                assert g.status_code == 200
                assert g.json()["status"] == "completed"


# ---------------------------------------------------------------------------
# G. Failure Handling & Graceful Shutdown
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_runner_unexpected_exception_leaves_no_unhandled_task_exception(isolated_db):
    """G1: Unexpected runner factory exception is contained without unhandled task exceptions."""
    session_factory, _ = isolated_db
    with session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Factory crash test."))
        run_id = run.id

    def _broken_registry_factory() -> StageRegistry:
        raise RuntimeError("Simulated unexpected runner setup failure")

    runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=_broken_registry_factory,
    )
    task = runner.enqueue(run_id)
    assert task is not None
    await runner.wait_for_idle(timeout=5.0)

    assert runner.active_task_count == 0
    assert task.done()
    assert not task.cancelled()
    assert task.exception() is None


@pytest.mark.anyio
async def test_shutdown_cancels_hung_run_cleanly_and_marks_failed_without_hanging(isolated_db):
    """G2: Shutdown stops accepting new work, cancels hung run within timeout, and marks it failed."""
    session_factory, _ = isolated_db
    stage_entered = asyncio.Event()
    never_set = asyncio.Event()

    class _HangingStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "hanging_stage"

        @property
        def name(self) -> str:
            return "Hanging Stage"

        async def execute(self, request: ReviewRequest, accumulated_result: ReviewResult) -> StageOutput:
            stage_entered.set()
            await never_set.wait()
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_result=StageResult(stage_name=self.name, status=StageStatus.RUN, reason="Never"),
            )

    runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=lambda: StageRegistry([_HangingStage()]),
        shutdown_timeout_s=0.05,
    )
    app.dependency_overrides[get_review_runner] = lambda: runner

    run_id: str | None = None
    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post("/v1/reviews", json={"brief": "Hung review test."})
            assert resp.status_code == 201
            run_id = resp.json()["run_id"]
            await asyncio.wait_for(stage_entered.wait(), timeout=5.0)
        # Exiting `async with lifespan(app):` triggers runner.shutdown()!

    assert run_id is not None
    assert runner.is_accepting is False
    assert runner.active_task_count == 0
    # After shutdown, runner refuses new tasks safely
    assert runner.enqueue("late-run-id") is None

    # Interrupted running review was cleanly transitioned to failed with ServerShutdown event
    with session_factory() as session:
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == ReviewStatus.FAILED.value
        assert any(e.get("error") == "ServerShutdown" for e in (stored.events_json or []))


# ---------------------------------------------------------------------------
# H. Milestone 2.2.8 Runtime Reliability Corrections (12 Targeted Tests)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_1_enqueue_failure_after_commit_marks_pending_failed_and_returns_201(isolated_db):
    """1. runner.enqueue() raising after commit transitions pending->failed without creating a 2nd run."""
    session_factory, _ = isolated_db

    class _FailingEnqueueRunner:
        def enqueue(self, run_id: str) -> None:
            raise RuntimeError("enqueue failure with secret AIzaDoNotLeak")

        async def recover_on_startup(self) -> tuple[list[str], list[str]]:
            return [], []

        async def shutdown(self) -> None:
            return None

    app.dependency_overrides[get_review_runner] = lambda: _FailingEnqueueRunner()

    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post("/v1/reviews", json={"brief": "Enqueue failure test."})
            assert resp.status_code == 201
            body = resp.json()
            run_id = body["run_id"]
            assert body["status"] == "failed"
            assert "AIzaDoNotLeak" not in resp.text

            get_resp = await client.get(f"/v1/reviews/{run_id}")
            assert get_resp.status_code == 200
            get_body = get_resp.json()
            assert get_body["status"] == "failed"
            assert len(get_body["events"]) == 1
            assert get_body["events"][0]["type"] == "execution_failed"
            assert get_body["events"][0]["error"] == "RuntimeError"
            assert "AIzaDoNotLeak" not in get_resp.text

    with session_factory() as session:
        assert session.query(ReviewRun).count() == 1


@pytest.mark.anyio
async def test_2_registry_factory_failure_before_claim_marks_pending_failed_and_closes_session(
    isolated_db,
):
    """2. registry_factory() failing before orchestrator claim marks pending->failed and closes session."""
    session_factory, _ = isolated_db
    closed_flags: list[bool] = []

    def _tracked_sf() -> Session:
        session = session_factory()
        orig_close = session.close

        def _close() -> None:
            closed_flags.append(True)
            orig_close()

        session.close = _close  # type: ignore[method-assign]
        return session

    with session_factory() as session:
        run_id = create_review(session, ReviewRequest(brief="Registry factory error test.")).id

    def _broken_registry() -> StageRegistry:
        raise RuntimeError("broken registry setup")

    runner = ReviewRunner(session_factory=_tracked_sf, registry_factory=_broken_registry)
    task = runner.enqueue(run_id)
    assert task is not None
    await runner.wait_for_idle(timeout=5.0)

    assert task.done() and not task.cancelled() and task.exception() is None
    assert len(closed_flags) >= 1

    with session_factory() as session:
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == ReviewStatus.FAILED.value
        assert len(stored.events_json) == 1
        assert stored.events_json[0]["type"] == "execution_failed"
        assert stored.events_json[0]["error"] == "RuntimeError"


@pytest.mark.anyio
async def test_3_late_scheduling_or_registry_error_never_overwrites_already_running_run(
    isolated_db,
):
    """3. Late scheduling/registry failure never overwrites an already-claimed/running run or appends event."""
    session_factory, _ = isolated_db

    # Part A: Late scheduling exception in submit_review after run has already become 'running'
    class _LateFailRunner:
        def enqueue(self, run_id: str) -> None:
            with session_factory() as s:
                update_status(s, run_id, ReviewStatus.RUNNING)
            raise RuntimeError("late post-claim error")

        async def recover_on_startup(self) -> tuple[list[str], list[str]]:
            return [], []

        async def shutdown(self) -> None:
            return None

    app.dependency_overrides[get_review_runner] = lambda: _LateFailRunner()

    async with lifespan(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            resp = await client.post("/v1/reviews", json={"brief": "Already claimed test."})
            assert resp.status_code == 201
            body = resp.json()
            run_id = body["run_id"]
            assert body["status"] == "running"

    with session_factory() as session:
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == ReviewStatus.RUNNING.value
        assert stored.events_json == []

        # Part B: Direct pre-claim helper also refuses to overwrite a 'running' run
        updated = fail_pending_run_if_still_pending(
            session,
            run_id,
            error_code="LateError",
            message="Should not apply.",
        )
        assert updated is None
        stored2 = get_review(session, run_id)
        assert stored2 is not None
        assert stored2.status == ReviewStatus.RUNNING.value
        assert stored2.events_json == []


@pytest.mark.anyio
async def test_4_and_5_scheduling_during_shutdown_leaves_pending_and_next_startup_runs_once(
    isolated_db,
):
    """4 & 5. Scheduling during shutdown leaves run pending; next startup executes it exactly once."""
    session_factory, _ = isolated_db
    exec_count = 0

    class _SingleRunStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "single_stage"

        @property
        def name(self) -> str:
            return "Single Stage"

        async def execute(self, request: ReviewRequest, accumulated_result: ReviewResult) -> StageOutput:
            nonlocal exec_count
            exec_count += 1
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_result=StageResult(stage_name=self.name, status=StageStatus.RUN, reason="OK"),
                synthesis="Completed on next startup.",
            )

    # Shutdown runner refuses new work -> POST leaves run pending (NOT failed)
    shutting_down_runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=lambda: StageRegistry([_SingleRunStage()]),
    )
    await shutting_down_runner.shutdown()
    assert shutting_down_runner.is_accepting is False
    app.dependency_overrides[get_review_runner] = lambda: shutting_down_runner

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post("/v1/reviews", json={"brief": "Submitted during shutdown."})
        assert resp.status_code == 201
        run_id = resp.json()["run_id"]
        assert resp.json()["status"] == "pending"

    with session_factory() as session:
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == ReviewStatus.PENDING.value
        assert stored.events_json == []
        assert exec_count == 0

    # Next startup recovers and schedules that pending run exactly once
    fresh_runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=lambda: StageRegistry([_SingleRunStage()]),
        recovery_retry_delay_s=0.0,
    )
    app.dependency_overrides[get_review_runner] = lambda: fresh_runner

    async with lifespan(app):
        await fresh_runner.wait_for_idle(timeout=5.0)
        # Re-calling recover_on_startup on already completed run must not re-run
        failed_ids, pending_ids = await fresh_runner.recover_on_startup()
        assert failed_ids == []
        assert pending_ids == []

    assert exec_count == 1
    with session_factory() as session:
        done_run = get_review(session, run_id)
        assert done_run is not None
        assert done_run.status == ReviewStatus.COMPLETED.value
        assert done_run.result_json["synthesis"] == "Completed on next startup."


@pytest.mark.anyio
async def test_6_startup_recovery_retries_db_outage_and_fails_cleanly_after_max_attempts(
    isolated_db,
):
    """6. Startup recovery retries transient DB outage up to 3 times with idempotency, then fails closed."""
    session_factory, _ = isolated_db
    with session_factory() as session:
        r_run_id = create_review(session, ReviewRequest(brief="Interrupted run.")).id
        update_status(session, r_run_id, ReviewStatus.RUNNING)
        r_pend_id = create_review(session, ReviewRequest(brief="Pending run.")).id

    # Part A: Fail first 2 attempts, succeed on 3rd attempt (zero delay)
    attempts = 0
    executed_ids: list[str] = []

    def _flaky_sf() -> Session:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise OperationalError("SELECT", {}, Exception("transient db outage"))
        return session_factory()

    class _RecordStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "record_stage"

        @property
        def name(self) -> str:
            return "Record Stage"

        async def execute(self, request: ReviewRequest, accumulated_result: ReviewResult) -> StageOutput:
            executed_ids.append(request.brief)
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_result=StageResult(stage_name=self.name, status=StageStatus.RUN, reason="OK"),
                synthesis="OK",
            )

    runner_retry = ReviewRunner(
        session_factory=_flaky_sf,
        registry_factory=lambda: StageRegistry([_RecordStage()]),
        recovery_max_attempts=3,
        recovery_retry_delay_s=0.0,
    )
    failed_ids, pending_ids = await runner_retry.recover_on_startup()
    await runner_retry.wait_for_idle(timeout=5.0)

    assert failed_ids == [r_run_id]
    assert pending_ids == [r_pend_id]
    assert executed_ids == ["Pending run."]
    with session_factory() as session:
        recovered = get_review(session, r_run_id)
        assert recovered is not None
        assert recovered.status == ReviewStatus.FAILED.value
        restart_events = [e for e in recovered.events_json if e.get("error") == "ServerRestart"]
        assert len(restart_events) == 1

    # Part B: Permanent DB outage fails startup after 3 attempts with sanitised StartupRecoveryError
    def _always_down_sf() -> Session:
        raise OperationalError("SELECT", {}, Exception("secret_db_path_details"))

    runner_down = ReviewRunner(
        session_factory=_always_down_sf,
        recovery_max_attempts=3,
        recovery_retry_delay_s=0.0,
    )
    with pytest.raises(StartupRecoveryError) as exc_info:
        await runner_down.recover_on_startup()
    assert "3 attempt(s)" in str(exc_info.value)
    assert "OperationalError" in str(exc_info.value)
    assert "secret_db_path_details" not in str(exc_info.value)


@pytest.mark.anyio
async def test_7_recovery_failure_after_partial_scheduling_cleans_up_without_duplicates(
    isolated_db,
):
    """7. Scheduling failure mid-Phase-2 cleans up already-scheduled tasks with no duplicates on retry."""
    session_factory, _ = isolated_db
    with session_factory() as session:
        r1_id = create_review(session, ReviewRequest(brief="Pending A")).id
        r2_id = create_review(session, ReviewRequest(brief="Pending B")).id

    executed: list[str] = []

    class _TrackStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "track"

        @property
        def name(self) -> str:
            return "Track"

        async def execute(self, request: ReviewRequest, accumulated_result: ReviewResult) -> StageOutput:
            executed.append(request.brief)
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_result=StageResult(stage_name=self.name, status=StageStatus.RUN, reason="OK"),
                synthesis="OK",
            )

    runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=lambda: StageRegistry([_TrackStage()]),
        recovery_retry_delay_s=0.0,
    )

    real_enqueue = runner.enqueue
    call_num = 0

    def _fail_on_second_enqueue(run_id: str):
        nonlocal call_num
        call_num += 1
        if call_num == 2:
            raise RuntimeError("loop enqueue failed on 2nd run")
        return real_enqueue(run_id)

    with patch.object(runner, "enqueue", side_effect=_fail_on_second_enqueue):
        with pytest.raises(StartupRecoveryError):
            await runner.recover_on_startup()

    # Already-scheduled task #1 was cancelled and cleaned up cleanly
    assert runner.active_task_count == 0
    assert executed == []

    # Subsequent clean startup schedules both pending runs exactly once
    failed_ids, pending_ids = await runner.recover_on_startup()
    await runner.wait_for_idle(timeout=5.0)
    assert failed_ids == []
    assert pending_ids == [r1_id, r2_id]
    assert sorted(executed) == ["Pending A", "Pending B"]


@pytest.mark.anyio
async def test_8_append_event_failure_during_interrupted_recovery_still_marks_failed(isolated_db):
    """8. append_event() failing while marking an interrupted run failed still transitions to failed."""
    session_factory, _ = isolated_db
    with session_factory() as session:
        run_id = create_review(session, ReviewRequest(brief="Event failure recovery.")).id
        update_status(session, run_id, ReviewStatus.RUNNING)

    runner = ReviewRunner(session_factory=session_factory, recovery_retry_delay_s=0.0)
    with patch(
        "app.core.runner.append_event",
        side_effect=OperationalError("UPDATE", {}, Exception("event write error")),
    ):
        failed_ids, _ = await runner.recover_on_startup()

    assert failed_ids == [run_id]
    with session_factory() as session:
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == ReviewStatus.FAILED.value


@pytest.mark.anyio
async def test_9_cancellation_of_task_waiting_on_semaphore_keeps_it_pending(isolated_db):
    """9. Shutting down with 1 active task and 1 task waiting on Semaphore marks active failed and keeps queued pending."""
    session_factory, _ = isolated_db
    entered = asyncio.Event()
    never = asyncio.Event()

    class _BlockStage(BaseStage):
        @property
        def stage_id(self) -> str:
            return "block"

        @property
        def name(self) -> str:
            return "Block"

        async def execute(self, request: ReviewRequest, accumulated_result: ReviewResult) -> StageOutput:
            entered.set()
            await never.wait()
            return StageOutput(
                stage_id=self.stage_id,
                success=True,
                stage_result=StageResult(stage_name=self.name, status=StageStatus.RUN, reason="OK"),
            )

    with session_factory() as session:
        active_id = create_review(session, ReviewRequest(brief="Active run.")).id
        queued_id = create_review(session, ReviewRequest(brief="Queued behind semaphore.")).id

    runner = ReviewRunner(
        session_factory=session_factory,
        registry_factory=lambda: StageRegistry([_BlockStage()]),
        max_concurrency=1,
        shutdown_timeout_s=0.02,
    )
    runner.enqueue(active_id)
    await asyncio.wait_for(entered.wait(), timeout=5.0)
    runner.enqueue(queued_id)
    await asyncio.sleep(0)

    await runner.shutdown()
    assert runner.active_task_count == 0

    with session_factory() as session:
        active_run = get_review(session, active_id)
        queued_run = get_review(session, queued_id)
        assert active_run is not None and active_run.status == ReviewStatus.FAILED.value
        assert any(e.get("error") == "ServerShutdown" for e in active_run.events_json)
        assert queued_run is not None and queued_run.status == ReviewStatus.PENDING.value


@pytest.mark.anyio
async def test_10_partial_lifespan_startup_failure_still_calls_runner_shutdown(isolated_db):
    """10. Lifespan guarantees runner.shutdown() runs even when startup recovery raises."""
    shutdown_called = False

    class _FailingStartupRunner:
        async def recover_on_startup(self) -> tuple[list[str], list[str]]:
            raise StartupRecoveryError("Simulated startup recovery failure")

        async def shutdown(self) -> None:
            nonlocal shutdown_called
            shutdown_called = True

    app.dependency_overrides[get_review_runner] = lambda: _FailingStartupRunner()

    with pytest.raises(StartupRecoveryError):
        async with lifespan(app):
            pass

    assert shutdown_called is True


@pytest.mark.anyio
async def test_11_interrupted_partial_result_marked_degraded_and_preserves_findings_and_stages(
    isolated_db,
):
    """11. Interrupted partial result gets degraded=True while preserving findings, stage results, missing info, events."""
    session_factory, _ = isolated_db
    sample_finding = Finding(
        id="F-PARTIAL-1",
        title="Existing partial finding",
        description="Observed before restart.",
        category=FindingCategory.CIRCULATION,
        severity=Severity.MEDIUM,
        design_consequence="Affects corridor width.",
        recommended_action="Confirm corridor width.",
        confidence=ConfidenceLabel.HIGH,
        evidence=[EvidenceItem(type=EvidenceType.VERIFIED, source="floor_plan.doors[0]", detail="width_m=0.75")],
        requires_approval=False,
        gate_status=GateStatus.PASSED,
    )

    with session_factory() as session:
        run_id = create_review(session, ReviewRequest(brief="Partial result preservation test.")).id
        update_status(session, run_id, ReviewStatus.RUNNING)
        append_event(
            session,
            run_id,
            Event(step="requirements_extraction", type="stage_completed", message="Stage 1 done."),
        )
        save_results(
            session,
            run_id,
            ReviewResult(
                findings=[sample_finding],
                missing_information=["North direction not supplied."],
                stage_results=[
                    StageResult(
                        stage_name="Requirements Extraction",
                        status=StageStatus.RUN,
                        reason="Completed before interruption.",
                    )
                ],
                degraded=False,
            ),
        )

    runner = ReviewRunner(session_factory=session_factory, recovery_retry_delay_s=0.0)
    failed_ids, _ = await runner.recover_on_startup()
    assert failed_ids == [run_id]

    with session_factory() as session:
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == ReviewStatus.FAILED.value
        assert stored.result_json["degraded"] is True
        assert len(stored.result_json["findings"]) == 1
        assert stored.result_json["findings"][0]["id"] == "F-PARTIAL-1"
        assert len(stored.result_json["stage_results"]) == 1
        assert stored.result_json["missing_information"] == ["North direction not supplied."]
        assert [e["type"] for e in stored.events_json] == ["stage_completed", "execution_failed"]
        assert stored.events_json[-1]["error"] == "ServerRestart"


@pytest.mark.anyio
async def test_12_session_rollback_and_closure_after_persistence_failures(isolated_db):
    """12. Session rolls back between persistence failures and closes reliably in finally."""
    session_factory, _ = isolated_db
    rollbacks = 0
    closes = 0

    def _instrumented_sf() -> Session:
        session = session_factory()
        orig_rollback = session.rollback
        orig_close = session.close

        def _rb() -> None:
            nonlocal rollbacks
            rollbacks += 1
            orig_rollback()

        def _cl() -> None:
            nonlocal closes
            closes += 1
            orig_close()

        session.rollback = _rb  # type: ignore[method-assign]
        session.close = _cl  # type: ignore[method-assign]
        return session

    with session_factory() as session:
        run_id = create_review(session, ReviewRequest(brief="Rollback and close test.")).id
        update_status(session, run_id, ReviewStatus.RUNNING)
        save_results(session, run_id, ReviewResult(degraded=False))

    runner = ReviewRunner(session_factory=_instrumented_sf, recovery_retry_delay_s=0.0)

    # Both save_results (degraded=True) and append_event fail, yet update_status still marks failed!
    with (
        patch(
            "app.core.runner.save_results",
            side_effect=OperationalError("UPDATE", {}, Exception("save_results failed")),
        ),
        patch(
            "app.core.runner.append_event",
            side_effect=OperationalError("UPDATE", {}, Exception("append_event failed")),
        ),
    ):
        ok = runner._mark_interrupted_run_failed(
            run_id,
            error_code="ServerRestart",
            message="Restarted",
        )

    assert ok is True
    assert rollbacks >= 2  # Rolled back after save_results failure AND after append_event failure
    assert closes >= 1  # Session closed reliably in finally

    with session_factory() as session:
        stored = get_review(session, run_id)
        assert stored is not None
        assert stored.status == ReviewStatus.FAILED.value
