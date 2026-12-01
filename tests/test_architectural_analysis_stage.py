"""Tests for Milestone 2.2.5: Architectural Analysis Stage.

All tests use injected fake Gemini clients and temporary SQLite databases.
No test reads a real .env file or makes any live network call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import sessionmaker

from app.core import settings as settings_module
from app.core.orchestrator import orchestrate_review
from app.core.schemas_input import Door, FloorPlan, Furniture, ReviewRequest, Room, ScaleStatus, Window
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
    StageStatus,
)
from app.core.settings import Settings
from app.db.models import Base
from app.db.persistence import create_review, get_review
from app.db.session import create_app_engine, reset_engine
from app.llm.client import (
    GeminiClientError,
    GeminiConfigurationError,
    GeminiConnectionError,
    GeminiHTTPStatusError,
    GeminiInvalidResponseError,
    GeminiRateLimitError,
    GeminiTimeoutError,
)
from app.stages.architectural_analysis import DIMENSIONS, ArchitecturalAnalysisStage
from app.stages.registry import StageRegistry, get_default_registry


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


class FakeGeminiClient:
    """Deterministic fake matching GeminiClient.generate_json()."""

    def __init__(
        self,
        response: dict[str, Any] | None = None,
        *,
        exc: Exception | None = None,
    ) -> None:
        self._response = response
        self._exc = exc
        self.prompts: list[str] = []

    async def generate_json(self, prompt: str) -> dict[str, Any]:
        self.prompts.append(prompt)
        if self._exc is not None:
            raise self._exc
        assert self._response is not None
        return self._response


def _empty_dimensions_response() -> dict[str, Any]:
    return {"dimensions": {dim: {"findings": []} for dim in DIMENSIONS}}


def _full_floor_plan(*, scale_status: ScaleStatus = ScaleStatus.RELIABLE, north: float | None = 180.0) -> FloorPlan:
    return FloorPlan(
        rooms=[
            Room(
                id="living",
                name="Living Room",
                length_m=6.0,
                width_m=4.0,
                area_sqm=24.0,
                windows=[Window(width_m=2.0, description="Large picture window")],
            ),
            Room(
                id="bed_1",
                name="Bedroom 1",
                length_m=4.0,
                width_m=3.5,
                area_sqm=14.0,
                windows=[Window(width_m=1.2)],
            ),
            Room(
                id="store",
                name="Store Room",
                length_m=2.0,
                width_m=2.0,
                area_sqm=4.0,
                windows=[],
            ),
        ],
        total_area_sqm=42.0,
        north_direction=north,
        scale_status=scale_status,
        doors=[
            Door(endpoints=("living", "outside"), width_m=0.9),
            Door(endpoints=("living", "bed_1"), width_m=0.85),
            Door(endpoints=("living", "store"), width_m=0.7),  # narrow door
        ],
        furniture=[
            Furniture(room_id="bed_1", name="Oversized Wardrobe", length_m=4.5, width_m=1.0),
        ],
    )


@pytest.fixture(autouse=True)
def prevent_env_file_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent Settings from reading any real .env file."""
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})


@pytest.fixture
def temp_db_session_factory(tmp_path: Path):
    """Isolated temporary SQLite database for orchestrator integration tests."""
    reset_engine()
    db_file = tmp_path / "arch_analysis_test.db"
    db_url = f"sqlite:///{db_file}"
    settings_module._settings = Settings(DATABASE_URL=db_url, GEMINI_API_KEY=None)

    engine = create_app_engine(db_url)
    Base.metadata.create_all(bind=engine)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    yield factory

    engine.dispose()
    reset_engine()
    settings_module._settings = None


# ---------------------------------------------------------------------------
# 1–5. Registry Placement, 5 Dimension Results, No Floor Plan, Partial Inputs
# ---------------------------------------------------------------------------


def test_registry_placement_and_constructible_without_credentials(monkeypatch: pytest.MonkeyPatch):
    """1. ArchitecturalAnalysisStage replaces specialist_analysis at index 2 and builds without key."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings_module._settings = None

    registry = get_default_registry()
    stages = registry.get_stages()
    assert [s.stage_id for s in stages] == [
        "requirements_extraction",
        "uncertainty_detection",
        "architectural_analysis",
        "synthesis_and_gating",
    ]
    assert isinstance(stages[2], ArchitecturalAnalysisStage)


@pytest.mark.anyio
async def test_no_floor_plan_skips_all_five_dimensions_without_gemini_call():
    """2, 3, 4. No floor plan skips all five dimensions via stage_results and makes zero Gemini calls."""
    fake = FakeGeminiClient(response=_empty_dimensions_response())
    stage = ArchitecturalAnalysisStage(gemini_client=fake)

    output = await stage.execute(ReviewRequest(brief="Brief without floor plan."), ReviewResult())

    assert output.success is True
    assert output.stage_result is None
    assert len(output.stage_results) == 5
    assert [sr.stage_name for sr in output.stage_results] == list(DIMENSIONS)
    assert all(sr.status == StageStatus.SKIPPED for sr in output.stage_results)
    assert all("no floor plan" in sr.reason.lower() for sr in output.stage_results)
    assert fake.prompts == []  # NO Gemini call made


@pytest.mark.anyio
async def test_partial_inputs_allow_independent_dimension_execution():
    """5. Missing windows/doors skip affected dimensions without skipping clearance."""
    # Only furniture + room dimensions; NO doors, NO windows (None), NO north_direction
    plan = FloorPlan(
        rooms=[
            Room(id="r1", name="Studio", length_m=3.0, width_m=3.0, area_sqm=9.0, windows=None),
        ],
        north_direction=None,
        doors=None,
        furniture=[Furniture(room_id="r1", name="Long Sofa", length_m=3.5, width_m=1.0)],
        scale_status=ScaleStatus.RELIABLE,
    )
    fake = FakeGeminiClient(response=_empty_dimensions_response())
    stage = ArchitecturalAnalysisStage(gemini_client=fake)

    output = await stage.execute(
        ReviewRequest(brief="Small studio.", floor_plan=plan),
        ReviewResult(),
    )

    status_by_dim = {sr.stage_name: sr.status for sr in output.stage_results}
    assert status_by_dim["clearance"] == StageStatus.RUN
    assert status_by_dim["circulation"] == StageStatus.RUN  # room dims supplied
    assert status_by_dim["daylight"] == StageStatus.SKIPPED
    assert status_by_dim["privacy"] == StageStatus.SKIPPED
    assert status_by_dim["adjacency"] == StageStatus.SKIPPED
    # Deterministic furniture-fit finding still emitted
    assert any(f.id == "geometry_furniture_fit:0:r1" for f in output.findings)
    # Exactly one Gemini call made because at least one dimension was assessable
    assert len(fake.prompts) == 1


# ---------------------------------------------------------------------------
# 7–12. Deterministic Checks (Furniture, Windows, Connectivity, Deduplication)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_deterministic_checks_furniture_windows_narrow_door_and_connectivity():
    """7, 8, 10. Reuses geometry.py furniture-fit & narrow door, flags windows=[], reports connection to confirm."""
    plan = FloorPlan(
        rooms=[
            Room(id="living", name="Living", length_m=5.0, width_m=4.0, area_sqm=20.0, windows=[Window(width_m=2.0)]),
            Room(id="pantry", name="Pantry", length_m=2.0, width_m=2.0, area_sqm=4.0, windows=[]),
            Room(id="loft", name="Loft", length_m=3.0, width_m=3.0, area_sqm=9.0, windows=None),
        ],
        total_area_sqm=33.0,
        north_direction=90.0,
        scale_status=ScaleStatus.RELIABLE,
        doors=[
            Door(endpoints=("living", "outside"), width_m=0.9),
            Door(endpoints=("living", "pantry"), width_m=0.7),  # narrow; loft has no listed door
        ],
        furniture=[
            Furniture(room_id="pantry", name="Shelf", length_m=2.5, width_m=0.5),
        ],
    )
    fake = FakeGeminiClient(response=_empty_dimensions_response())
    stage = ArchitecturalAnalysisStage(gemini_client=fake)

    output = await stage.execute(
        ReviewRequest(brief="Residential layout.", floor_plan=plan),
        ReviewResult(),
    )

    findings_by_id = {f.id: f for f in output.findings}
    # Narrow door reused from geometry.py
    assert "geometry_narrow_door:1" in findings_by_id
    # Furniture fit reused from geometry.py
    assert "geometry_furniture_fit:0:pantry" in findings_by_id
    # windows=[] produces deterministic daylight finding; windows=None does NOT
    assert "arch_daylight_no_windows:pantry" in findings_by_id
    assert "arch_daylight_no_windows:loft" not in findings_by_id
    assert any("loft" in m.lower() and "window" in m.lower() for m in output.missing_information)
    # Unreachable room framed as "connection to confirm", not proven isolation
    assert "arch_circulation_connectivity:loft" in findings_by_id
    conn_desc = findings_by_id["arch_circulation_connectivity:loft"].description.lower()
    assert "connection to confirm" in conn_desc
    assert "not proven isolation" in conn_desc


@pytest.mark.anyio
async def test_no_duplicated_findings_or_missing_information_from_accumulated():
    """12 & 28. Existing findings and missing information in accumulated_result are not repeated."""
    plan = _full_floor_plan(north=None)
    pre_existing_finding = Finding(
        id="geometry_narrow_door:2",
        title="Existing narrow door",
        description="Already reported narrow door.",
        category=FindingCategory.CIRCULATION,
        severity=Severity.MEDIUM,
        design_consequence="Narrow door.",
        recommended_action="Check width.",
        confidence=ConfidenceLabel.MEDIUM,
        evidence=[EvidenceItem(type=EvidenceType.VERIFIED, source="floor_plan.doors[2]", detail="0.7m")],
    )
    accumulated = ReviewResult(
        findings=[pre_existing_finding],
        missing_information=["Floor plan is missing north_direction; orientation is unknown."],
    )
    fake = FakeGeminiClient(response=_empty_dimensions_response())
    stage = ArchitecturalAnalysisStage(gemini_client=fake)

    output = await stage.execute(ReviewRequest(brief="Home layout.", floor_plan=plan), accumulated)

    assert all(f.id != "geometry_narrow_door:2" for f in output.findings)
    assert not any("north_direction" in m for m in output.missing_information)


# ---------------------------------------------------------------------------
# 13–19. Evidence Grounding & Unsupported Claim Blocking
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_valid_evidence_ids_build_python_evidence_and_model_interpretation_assumption():
    """13 & 19. Valid evidence IDs map to Python-owned EvidenceItems plus 'Model interpretation' assumption."""
    plan = _full_floor_plan(north=180.0)
    accumulated = ReviewResult(
        requirements=[
            Requirement(
                description="Keep Bedroom 1 private from main living space",
                category=RequirementCategory.REQUIREMENT,
                priority="high",
                source="brief:explicit",
            )
        ]
    )
    fake = FakeGeminiClient(
        response={
            "dimensions": {
                "circulation": {"findings": []},
                "daylight": {"findings": []},
                "privacy": {
                    "findings": [
                        {
                            "title": "Direct door between Living Room and Bedroom 1",
                            "description": "Bedroom 1 opens directly off the Living Room, which may reduce acoustic and visual privacy.",
                            "design_consequence": "Living room noise and sightlines enter Bedroom 1 directly.",
                            "recommended_action": "Consider adding an acoustic lobby or door seal.",
                            "severity": "medium",
                            "evidence_ids": ["EV_DOOR:1", "EV_REQ:0"],
                            "layout_change": False,
                            "room_use_change": False,
                            "requires_approval": False,
                        }
                    ]
                },
                "clearance": {"findings": []},
                "adjacency": {
                    "findings": [
                        {
                            "title": "Living-to-Bedroom adjacency conflicts with privacy requirement",
                            "description": "Direct adjacency via door[1] conflicts with the explicit requirement for Bedroom 1 privacy.",
                            "design_consequence": "Client privacy expectation may not be met.",
                            "recommended_action": "Confirm with client whether a buffer hallway is needed.",
                            "severity": "medium",
                            "evidence_ids": ["EV_DOOR:1", "EV_REQ:0"],
                            "layout_change": False,
                            "room_use_change": False,
                            "requires_approval": False,
                        }
                    ]
                },
            }
        }
    )

    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief="Private bedroom.", floor_plan=plan), accumulated)

    privacy_findings = [f for f in output.findings if f.category == FindingCategory.PRIVACY]
    assert len(privacy_findings) == 1
    pf = privacy_findings[0]
    assert pf.id == "arch_privacy:0"
    assert pf.confidence == ConfidenceLabel.MEDIUM
    assert pf.gate_status == GateStatus.PASSED
    # Conservative Python safety rule: every unblocked Gemini architectural finding requires approval
    assert pf.requires_approval is True

    # Python constructed evidence from catalogue + separate 'Model interpretation' assumption
    sources = [ev.source for ev in pf.evidence]
    assert "floor_plan.doors[1]" in sources
    assert "requirements[0]" in sources
    assert any(
        ev.type == EvidenceType.ASSUMPTION and "model interpretation" in ev.detail.lower()
        for ev in pf.evidence
    )


@pytest.mark.anyio
async def test_blocking_rules_unknown_id_measurement_orientation_obstruction_and_coordinates():
    """9, 11, 14–18. Unsupported model claims are replaced with fixed safe blocked findings."""
    plan = _full_floor_plan(north=None)  # north_direction is None!
    sentinel_unknown = "SECRET_INVENTED_EVIDENCE_CLAIM"
    sentinel_meas = "MEASUREMENT_HALLUCINATION_99_METERS"
    sentinel_orient = "SOUTH_FACING_SOLAR_GAIN_HALLUCINATION"
    sentinel_obstruct = "SOFA_BLOCKS_CORRIDOR_HALLUCINATION"
    sentinel_coord = "COORDINATES_X_EQUALS_5_HALLUCINATION"

    fake = FakeGeminiClient(
        response={
            "dimensions": {
                "circulation": {
                    "findings": [
                        # 1. Unknown evidence ID
                        {
                            "title": "Bad ID",
                            "description": sentinel_unknown,
                            "design_consequence": "None",
                            "recommended_action": "None",
                            "severity": "high",
                            "evidence_ids": ["EV_INVENTED_999"],
                            "layout_change": True,
                        },
                        # 2. Unsupported measurement (99 m not in EV_DOOR:0)
                        {
                            "title": "Hallucinated distance",
                            "description": f"{sentinel_meas} requires a 99 m corridor.",
                            "design_consequence": "Long walk.",
                            "recommended_action": "Shorten path.",
                            "severity": "medium",
                            "evidence_ids": ["EV_DOOR:0"],
                            "layout_change": False,
                        },
                    ]
                },
                "daylight": {
                    "findings": [
                        # 3. Orientation claim without north_direction
                        {
                            "title": "South sun claim",
                            "description": f"{sentinel_orient} Living Room gets strong afternoon sun from south-facing glazing.",
                            "design_consequence": "Overheating.",
                            "recommended_action": "Add shading.",
                            "severity": "medium",
                            "evidence_ids": ["EV_WIN:living"],
                            "layout_change": False,
                        }
                    ]
                },
                "privacy": {
                    "findings": [
                        # 4. Inferred coordinate claim
                        {
                            "title": "Coordinate claim",
                            "description": f"{sentinel_coord} Bedroom is located at x=5 in the top-left corner.",
                            "design_consequence": "Exposed.",
                            "recommended_action": "Move room.",
                            "severity": "low",
                            "evidence_ids": ["EV_ROOM:bed_1"],
                            "layout_change": False,
                        }
                    ]
                },
                "clearance": {
                    "findings": [
                        # 5. Furniture obstruction claim without coordinates
                        {
                            "title": "Obstruction claim",
                            "description": f"{sentinel_obstruct} The wardrobe blocks the doorway and obstructs circulation.",
                            "design_consequence": "Blocked path.",
                            "recommended_action": "Move wardrobe.",
                            "severity": "high",
                            "evidence_ids": ["EV_FURN:0", "EV_ROOM:bed_1"],
                            "layout_change": False,
                        }
                    ]
                },
                "adjacency": {"findings": []},
            }
        }
    )

    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief="Home.", floor_plan=plan), ReviewResult())

    blocked = [f for f in output.findings if f.gate_status == GateStatus.BLOCKED]
    assert len(blocked) == 5

    all_blocked_text = " ".join(
        f"{f.title} {f.description} {f.design_consequence} {f.recommended_action} {f.gate_reason}"
        for f in blocked
    )
    for sentinel in (
        sentinel_unknown,
        sentinel_meas,
        sentinel_orient,
        sentinel_obstruct,
        sentinel_coord,
    ):
        assert sentinel not in all_blocked_text

    for bf in blocked:
        assert bf.confidence == ConfidenceLabel.NOT_ASSESSABLE
        assert bf.requires_approval is False
        assert bf.gate_reason is not None and bf.gate_reason.startswith("Blocked:")

    # Unrelated dimension (adjacency) was NOT blocked/degraded by missing north
    status_by_dim = {sr.stage_name: sr.status for sr in output.stage_results}
    assert status_by_dim["adjacency"] == StageStatus.RUN


# ---------------------------------------------------------------------------
# 20–24. Confidence, Scale Downgrading, & Mandatory Approval
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_confidence_scale_downgrading_and_mandatory_approval_rules(temp_db_session_factory):
    """20–24. Model findings <= MEDIUM, unreliable scale downgrades, high/critical/layout require approval."""
    plan = _full_floor_plan(scale_status=ScaleStatus.UNRELIABLE, north=180.0)
    fake = FakeGeminiClient(
        response={
            "dimensions": {
                "circulation": {
                    "findings": [
                        # High severity with model trying to set requires_approval=False -> Python enforces True!
                        {
                            "title": "Primary route constriction",
                            "description": "Door[2] width of 0.7 m is narrow for primary access.",
                            "design_consequence": "Constricted passage.",
                            "recommended_action": "Widen door.",
                            "severity": "high",
                            "evidence_ids": ["EV_DOOR:2"],
                            "layout_change": False,
                            "requires_approval": False,
                        }
                    ]
                },
                "daylight": {"findings": []},
                "privacy": {
                    "findings": [
                        # Low severity with layout_change=True -> mandatory approval=True!
                        {
                            "title": "Add privacy partition",
                            "description": "Consider adding a lobby partition between Living Room and Bedroom 1.",
                            "design_consequence": "Improves bedroom privacy.",
                            "recommended_action": "Confirm partition layout with client.",
                            "severity": "low",
                            "evidence_ids": ["EV_DOOR:1", "EV_ROOM:bed_1"],
                            "layout_change": True,
                            "requires_approval": False,
                        },
                        # Low severity with model requesting extra approval -> requires_approval=True!
                        {
                            "title": "Optional acoustic door upgrade",
                            "description": "Solid-core door between Living Room and Bedroom 1 may improve sound isolation.",
                            "design_consequence": "Better acoustic comfort.",
                            "recommended_action": "Discuss door spec with client.",
                            "severity": "low",
                            "evidence_ids": ["EV_DOOR:1"],
                            "layout_change": False,
                            "requires_approval": True,
                        },
                    ]
                },
                "clearance": {"findings": []},
                "adjacency": {"findings": []},
            }
        }
    )

    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    registry = StageRegistry([stage])

    with temp_db_session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Residential plan.", floor_plan=plan))
        outcome = await orchestrate_review(session, run.id, registry=registry)

        # Mandatory approvals present -> orchestrator transitions run to awaiting_approval!
        assert outcome.final_status == "awaiting_approval"

        stored = get_review(session, run.id)
        assert stored is not None
        by_id = {f["id"]: f for f in stored.result_json["findings"]}

        # High-severity circulation model finding: downgraded by UNRELIABLE scale, approval mandatory
        circ_f = by_id["arch_circulation:0"]
        assert circ_f["confidence"] == "low"
        assert circ_f["gate_status"] == "downgraded"
        assert "unreliable" in circ_f["gate_reason"].lower()
        assert circ_f["requires_approval"] is True

        # Layout-change privacy finding: approval mandatory even for low severity
        priv_layout = by_id["arch_privacy:0"]
        assert priv_layout["requires_approval"] is True
        assert priv_layout["confidence"] in ("low", "medium")

        # Model-requested approval preserved
        priv_opt = by_id["arch_privacy:1"]
        assert priv_opt["requires_approval"] is True


# ---------------------------------------------------------------------------
# 25–32. Failure Handling, Programming Errors, 100-Item Limits & Immutability
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    "client_exc",
    [
        GeminiConfigurationError("Missing key."),
        GeminiTimeoutError("Timed out."),
        GeminiConnectionError("Connection failed."),
        GeminiRateLimitError(),
        GeminiHTTPStatusError("HTTP 503", status_code=503),
        GeminiInvalidResponseError("Invalid JSON."),
    ],
)
async def test_gemini_api_failure_preserves_deterministic_results(client_exc: GeminiClientError):
    """25. GeminiClientError preserves deterministic findings, keeps clearance RUN, marks others DEGRADED."""
    plan = _full_floor_plan(north=180.0)
    fake = FakeGeminiClient(exc=client_exc)
    stage = ArchitecturalAnalysisStage(gemini_client=fake)

    output = await stage.execute(ReviewRequest(brief="Home.", floor_plan=plan), ReviewResult())

    assert output.success is True
    assert output.degraded is True
    assert output.stage_result is None
    assert len(output.stage_results) == 5

    status_by_dim = {sr.stage_name: sr.status for sr in output.stage_results}
    assert status_by_dim["clearance"] == StageStatus.RUN
    assert status_by_dim["circulation"] == StageStatus.DEGRADED
    assert status_by_dim["daylight"] == StageStatus.DEGRADED
    assert status_by_dim["privacy"] == StageStatus.DEGRADED
    assert status_by_dim["adjacency"] == StageStatus.DEGRADED

    # Deterministic findings preserved
    ids = {f.id for f in output.findings}
    assert "geometry_furniture_fit:0:bed_1" in ids
    assert "geometry_narrow_door:2" in ids
    assert "arch_daylight_no_windows:store" in ids
    assert any(type(client_exc).__name__ in err for err in output.errors)


@pytest.mark.anyio
async def test_malformed_response_preserves_valid_findings():
    """26. Malformed dimension section / invalid individual finding preserves other valid findings."""
    plan = _full_floor_plan(north=180.0)
    fake = FakeGeminiClient(
        response={
            "dimensions": {
                "circulation": "not-a-dict",  # malformed section
                "daylight": {"findings": []},
                "privacy": {
                    "findings": [
                        {"description": "missing required fields"},  # invalid item
                        {
                            "title": "Valid privacy note",
                            "description": "Bedroom 1 connects directly to Living Room via door[1].",
                            "design_consequence": "Potential noise transfer.",
                            "recommended_action": "Confirm acoustic door rating.",
                            "severity": "low",
                            "evidence_ids": ["EV_DOOR:1"],
                            "layout_change": False,
                        },
                    ]
                },
                "clearance": {"findings": []},
                "adjacency": {"findings": []},
            }
        }
    )

    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief="Home.", floor_plan=plan), ReviewResult())

    assert output.success is True
    assert output.degraded is True
    assert any(f.id == "arch_privacy:0" for f in output.findings)
    assert any(f.id == "geometry_furniture_fit:0:bed_1" for f in output.findings)

    status_by_dim = {sr.stage_name: sr.status for sr in output.stage_results}
    assert status_by_dim["circulation"] == StageStatus.DEGRADED
    assert status_by_dim["privacy"] == StageStatus.DEGRADED
    assert status_by_dim["adjacency"] == StageStatus.RUN


@pytest.mark.anyio
async def test_unexpected_programming_error_propagates_to_orchestrator(temp_db_session_factory):
    """27. Unexpected programming errors are not swallowed and fail the orchestrated run."""
    plan = _full_floor_plan(north=180.0)
    fake = FakeGeminiClient(exc=TypeError("unexpected bug"))
    stage = ArchitecturalAnalysisStage(gemini_client=fake)

    with pytest.raises(TypeError):
        await stage.execute(ReviewRequest(brief="Home.", floor_plan=plan), ReviewResult())

    registry = StageRegistry([stage])
    with temp_db_session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Home.", floor_plan=plan))
        outcome = await orchestrate_review(session, run.id, registry=registry)
        assert outcome.final_status == "failed"
        assert outcome.failed_stage_id == "architectural_analysis"


@pytest.mark.anyio
async def test_100_item_limit_preserves_deterministic_then_higher_severity_and_reports_truncation():
    """29, 30, 31. 100-item findings cap retains accumulated -> deterministic -> critical/high before low."""
    plan = _full_floor_plan(north=180.0)
    # Pre-populate 95 accumulated findings -> remaining capacity = 5!
    # Deterministic findings on _full_floor_plan = 3 (narrow door, windowless store, oversized wardrobe)
    # Remaining model slots = 2 -> must keep critical and high, dropping low!
    pre_existing = [
        Finding(
            id=f"pre_{i}",
            title=f"Pre {i}",
            description=f"Pre-existing finding {i}.",
            category=FindingCategory.UNCERTAINTY,
            severity=Severity.LOW,
            design_consequence="Pre.",
            recommended_action="Pre.",
            confidence=ConfidenceLabel.MEDIUM,
            evidence=[EvidenceItem(type=EvidenceType.VERIFIED, source="brief", detail="pre")],
        )
        for i in range(95)
    ]
    accumulated = ReviewResult(findings=pre_existing)

    fake = FakeGeminiClient(
        response={
            "dimensions": {
                "circulation": {"findings": []},
                "daylight": {"findings": []},
                "privacy": {
                    "findings": [
                        {
                            "title": "Low priority note",
                            "description": "Minor privacy note on living room.",
                            "design_consequence": "Minor.",
                            "recommended_action": "Review.",
                            "severity": "low",
                            "evidence_ids": ["EV_ROOM:living"],
                            "layout_change": False,
                        },
                        {
                            "title": "Critical privacy issue",
                            "description": "Critical direct exposure of Bedroom 1 via Living Room.",
                            "design_consequence": "Major privacy impact.",
                            "recommended_action": "Add buffer.",
                            "severity": "critical",
                            "evidence_ids": ["EV_DOOR:1"],
                            "layout_change": False,
                        },
                        {
                            "title": "High privacy issue",
                            "description": "High acoustic transfer through door[1] to Bedroom 1.",
                            "design_consequence": "Significant noise.",
                            "recommended_action": "Upgrade door.",
                            "severity": "high",
                            "evidence_ids": ["EV_DOOR:1"],
                            "layout_change": False,
                        },
                    ]
                },
                "clearance": {"findings": []},
                "adjacency": {"findings": []},
            }
        }
    )

    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief="Home.", floor_plan=plan), accumulated)

    assert output.success is True
    assert output.degraded is True
    assert len(output.findings) == 5  # 3 deterministic + 2 highest-severity model findings

    kept_ids = [f.id for f in output.findings]
    # All 3 deterministic findings retained first
    assert "geometry_narrow_door:2" in kept_ids
    assert "arch_daylight_no_windows:store" in kept_ids
    assert "geometry_furniture_fit:0:bed_1" in kept_ids

    # Model findings kept are critical and high (low truncated!)
    model_kept = [f for f in output.findings if f.id.startswith("arch_privacy:")]
    assert len(model_kept) == 2
    assert {f.severity for f in model_kept} == {Severity.CRITICAL, Severity.HIGH}

    # Explicit truncation error reported and privacy marked degraded
    assert any("truncated" in err.lower() and "1" in err for err in output.errors)
    status_by_dim = {sr.stage_name: sr.status for sr in output.stage_results}
    assert status_by_dim["privacy"] == StageStatus.DEGRADED


@pytest.mark.anyio
async def test_no_mutation_of_request_or_accumulated_result():
    """32. Stage never mutates ReviewRequest or accumulated ReviewResult."""
    req = ReviewRequest(brief="Home.", floor_plan=_full_floor_plan(north=180.0))
    accumulated = ReviewResult(
        requirements=[
            Requirement(
                description="Keep bedroom quiet",
                category=RequirementCategory.REQUIREMENT,
                priority="high",
                source="brief:explicit",
            )
        ],
        missing_information=["Existing gap"],
    )

    req_snap = req.model_dump()
    acc_snap = accumulated.model_dump()

    fake = FakeGeminiClient(response=_empty_dimensions_response())
    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    output = await stage.execute(req, accumulated)

    assert req.model_dump() == req_snap
    assert accumulated.model_dump() == acc_snap
    assert output.requirements == []
    assert "Existing gap" not in output.missing_information


# ---------------------------------------------------------------------------
# 33–37. Evidence-Gate Regression Tests (Audit Gaps)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_blocking_mixed_valid_and_unknown_evidence_ids():
    """33. Mixed valid and unknown evidence IDs must block the entire finding cleanly."""
    plan = _full_floor_plan(north=180.0)
    sentinel = "MIXED_ID_HALLUCINATION_SENTINEL"
    fake = FakeGeminiClient(
        response={
            "dimensions": {
                "circulation": {
                    "findings": [
                        {
                            "title": f"Mixed IDs {sentinel}",
                            "description": f"{sentinel} claims door[0] has an issue.",
                            "design_consequence": f"Consequence {sentinel}",
                            "recommended_action": f"Action {sentinel}",
                            "severity": "high",
                            "evidence_ids": ["EV_DOOR:0", "EV_INVENTED_999"],
                            "layout_change": True,
                        }
                    ]
                },
                "daylight": {"findings": []},
                "privacy": {"findings": []},
                "clearance": {"findings": []},
                "adjacency": {"findings": []},
            }
        }
    )

    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief="Home.", floor_plan=plan), ReviewResult())

    blocked = [f for f in output.findings if f.gate_status == GateStatus.BLOCKED]
    assert len(blocked) == 1
    bf = blocked[0]
    assert bf.confidence == ConfidenceLabel.NOT_ASSESSABLE
    assert bf.requires_approval is False
    assert bf.gate_reason is not None and "unknown evidence id" in bf.gate_reason.lower()
    assert sentinel not in f"{bf.title} {bf.description} {bf.design_consequence} {bf.recommended_action}"
    assert [f for f in output.findings if f.id.startswith("arch_circulation:")] == []
    assert output.degraded is True
    status_by_dim = {sr.stage_name: sr.status for sr in output.stage_results}
    assert status_by_dim["circulation"] == StageStatus.DEGRADED


@pytest.mark.anyio
async def test_blocking_uncited_measurement_from_other_room():
    """34. Real measurement from EV_ROOM:living (6.0 m) used while citing only EV_DOOR:0 must block."""
    plan = _full_floor_plan(north=180.0)
    sentinel = "UNCITED_LIVING_MEASUREMENT_SENTINEL"
    fake = FakeGeminiClient(
        response={
            "dimensions": {
                "circulation": {
                    "findings": [
                        {
                            "title": "Cross-referenced room span",
                            "description": f"{sentinel} Entry door approach spans 6.0 m without landing.",
                            "design_consequence": "Long travel path.",
                            "recommended_action": "Confirm entry span.",
                            "severity": "medium",
                            "evidence_ids": ["EV_DOOR:0"],  # EV_DOOR:0 has 0.9 m only, NOT 6.0 m
                            "layout_change": False,
                        }
                    ]
                },
                "daylight": {"findings": []},
                "privacy": {"findings": []},
                "clearance": {"findings": []},
                "adjacency": {"findings": []},
            }
        }
    )

    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief="Home.", floor_plan=plan), ReviewResult())

    blocked = [f for f in output.findings if f.gate_status == GateStatus.BLOCKED]
    assert len(blocked) == 1
    bf = blocked[0]
    assert bf.confidence == ConfidenceLabel.NOT_ASSESSABLE
    assert bf.requires_approval is False
    assert bf.gate_reason is not None and "measurement absent" in bf.gate_reason.lower()
    assert sentinel not in f"{bf.title} {bf.description} {bf.design_consequence} {bf.recommended_action}"
    assert "6.0" not in bf.description


@pytest.mark.anyio
@pytest.mark.parametrize(
    "claim_text",
    [
        "Living Room receives only 300 lux near the window.",
        "Living Room has an inadequate daylight factor across the floor plate.",
        "Living Room receives weak foot-candles away from the facade.",
        "Adjacent wall produces a steep overshadowing angle at the window.",
    ],
)
async def test_blocking_unsupported_daylight_metrics(claim_text: str):
    """35. Claims asserting lux, daylight factor, foot-candles, or overshadowing angle are blocked."""
    plan = _full_floor_plan(north=180.0)
    sentinel = "DAYLIGHT_METRIC_HALLUCINATION_SENTINEL"
    fake = FakeGeminiClient(
        response={
            "dimensions": {
                "circulation": {"findings": []},
                "daylight": {
                    "findings": [
                        {
                            "title": "Unsupported daylight metric",
                            "description": f"{sentinel} {claim_text}",
                            "design_consequence": "Low illuminance.",
                            "recommended_action": "Increase glazing.",
                            "severity": "medium",
                            "evidence_ids": ["EV_WIN:living"],
                            "layout_change": False,
                        }
                    ]
                },
                "privacy": {"findings": []},
                "clearance": {"findings": []},
                "adjacency": {"findings": []},
            }
        }
    )

    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief="Home.", floor_plan=plan), ReviewResult())

    blocked = [f for f in output.findings if f.gate_status == GateStatus.BLOCKED]
    assert len(blocked) == 1
    bf = blocked[0]
    assert bf.confidence == ConfidenceLabel.NOT_ASSESSABLE
    assert bf.requires_approval is False
    assert bf.gate_reason is not None and "daylight metrics" in bf.gate_reason.lower()
    assert sentinel not in f"{bf.title} {bf.description} {bf.design_consequence} {bf.recommended_action}"


@pytest.mark.anyio
async def test_orientation_claim_allowed_when_north_direction_supplied():
    """36. Contrast: orientation claim grounded in supplied EV_NORTH is not blocked."""
    plan = _full_floor_plan(north=180.0)
    fake = FakeGeminiClient(
        response={
            "dimensions": {
                "circulation": {"findings": []},
                "daylight": {
                    "findings": [
                        {
                            "title": "Afternoon solar exposure on Living Room glazing",
                            "description": (
                                "With north_direction=180.0 degrees, the Living Room window may "
                                "receive direct afternoon sun depending on facade orientation."
                            ),
                            "design_consequence": "Potential late-day glare and solar heat gain.",
                            "recommended_action": "Confirm external shading strategy with client.",
                            "severity": "low",
                            "evidence_ids": ["EV_NORTH", "EV_WIN:living"],
                            "layout_change": False,
                        }
                    ]
                },
                "privacy": {"findings": []},
                "clearance": {"findings": []},
                "adjacency": {"findings": []},
            }
        }
    )

    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief="Home.", floor_plan=plan), ReviewResult())

    assert [f for f in output.findings if f.gate_status == GateStatus.BLOCKED] == []
    daylight_findings = [f for f in output.findings if f.id.startswith("arch_daylight:")]
    assert len(daylight_findings) == 1
    df = daylight_findings[0]
    assert df.gate_status == GateStatus.PASSED
    assert df.confidence == ConfidenceLabel.MEDIUM
    assert df.requires_approval is True
    assert any(ev.source == "floor_plan.north_direction" for ev in df.evidence)
    status_by_dim = {sr.stage_name: sr.status for sr in output.stage_results}
    assert status_by_dim["daylight"] == StageStatus.RUN


@pytest.mark.anyio
async def test_unitless_number_boundary_is_not_blocked_by_measurement_regex():
    """37. Documents current boundary: unitless numbers without measurement units are not blocked,
    but remain capped at MEDIUM confidence with 'Model interpretation' assumption and requires_approval=True."""
    plan = _full_floor_plan(north=180.0)
    fake = FakeGeminiClient(
        response={
            "dimensions": {
                "circulation": {
                    "findings": [
                        {
                            "title": "Central Living Room hub",
                            "description": "The Living Room connects 3 adjacent zones along one primary path.",
                            "design_consequence": "Cross-traffic crosses the main seating space.",
                            "recommended_action": "Confirm whether seating zone separation is desired.",
                            "severity": "low",
                            "evidence_ids": ["EV_ROOM:living"],
                            "layout_change": False,
                        }
                    ]
                },
                "daylight": {"findings": []},
                "privacy": {"findings": []},
                "clearance": {"findings": []},
                "adjacency": {"findings": []},
            }
        }
    )

    stage = ArchitecturalAnalysisStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief="Home.", floor_plan=plan), ReviewResult())

    model_circ = [f for f in output.findings if f.id.startswith("arch_circulation:")]
    assert len(model_circ) == 1
    cf = model_circ[0]
    assert cf.gate_status == GateStatus.PASSED
    assert cf.confidence == ConfidenceLabel.MEDIUM
    assert cf.requires_approval is True
    assert any(
        ev.type == EvidenceType.ASSUMPTION and "model interpretation" in ev.detail.lower()
        for ev in cf.evidence
    )
