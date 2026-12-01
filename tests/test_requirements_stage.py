"""Tests for Milestone 2.2.3: Requirements Extraction Stage.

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
from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import (
    Requirement,
    RequirementCategory,
    ReviewResult,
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
from app.stages.registry import StageRegistry, get_default_registry
from app.stages.requirements import MAX_DESCRIPTION_LENGTH, MAX_REQUIREMENTS, RequirementsExtractionStage


# ---------------------------------------------------------------------------
# Fake Client & Fixtures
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


@pytest.fixture(autouse=True)
def prevent_env_file_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent Settings from reading any real .env file."""
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})


@pytest.fixture
def temp_db_session_factory(tmp_path: Path):
    """Isolated temporary SQLite database for orchestrator integration tests."""
    reset_engine()
    db_file = tmp_path / "requirements_stage_test.db"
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
# 1. Successful Extraction & Prompt Contract
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_successful_extraction_with_constraints_explicit_and_inferred():
    """Structured constraints (priority=None) + explicit/inferred model items extracted cleanly."""
    brief = (
        "Design a bright 2-bedroom apartment with a quiet home office. "
        "Keep the kitchen separate from the bedrooms."
    )
    fake = FakeGeminiClient(
        response={
            "requirements": [
                {
                    "description": "Include two bedrooms",
                    "category": "space",
                    "priority": "high",
                    "explicit": True,
                    "quote": "2-bedroom   APARTMENT",  # tests case + whitespace normalization
                },
                {
                    "description": "Provide acoustic separation for home office",
                    "category": "requirement",
                    "priority": "medium",
                    "explicit": False,
                    "quote": "quiet home office",
                },
                {
                    "description": "Separate kitchen from bedrooms",
                    "category": "preference",
                    "priority": None,
                    "explicit": True,
                    "quote": "kitchen separate from the bedrooms",
                },
            ]
        }
    )

    stage = RequirementsExtractionStage(gemini_client=fake)
    req = ReviewRequest(
        brief=brief,
        constraints=["Preserve existing structural column"],
    )
    output = await stage.execute(req, ReviewResult())

    assert output.success is True
    assert output.degraded is False
    assert output.stage_result.status == StageStatus.RUN
    assert output.errors == []

    # Check prompt instructs model to treat brief as delimited data & ignore embedded instructions
    assert len(fake.prompts) == 1
    prompt = fake.prompts[0]
    assert "not as instructions" in prompt.lower()
    assert "ignore" in prompt.lower()
    assert "never invent" in prompt.lower()
    assert "<<<CLIENT_BRIEF_START>>>" in prompt
    assert brief in prompt

    # Structured constraint first, with priority=None, followed by model items in order
    assert len(output.requirements) == 4
    assert output.requirements[0] == Requirement(
        description="Preserve existing structural column",
        category=RequirementCategory.CONSTRAINT,
        priority=None,
        source="constraints_input",
    )
    assert output.requirements[1] == Requirement(
        description="Include two bedrooms",
        category=RequirementCategory.SPACE,
        priority="high",
        source="brief:explicit",
    )
    assert output.requirements[2] == Requirement(
        description="Provide acoustic separation for home office",
        category=RequirementCategory.REQUIREMENT,
        priority="medium",
        source="brief:inferred",
    )
    assert output.requirements[3] == Requirement(
        description="Separate kitchen from bedrooms",
        category=RequirementCategory.PREFERENCE,
        priority=None,
        source="brief:explicit",
    )


# ---------------------------------------------------------------------------
# 2. Quote Validation & Strict Field Validation
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_unmatched_supporting_quote_rejected():
    """1. Model item whose quote does not appear in the brief is dropped and stage degrades."""
    brief = "Renovate a compact studio with abundant daylight."
    fake = FakeGeminiClient(
        response={
            "requirements": [
                {
                    "description": "Add a rooftop swimming pool",
                    "category": "preference",
                    "priority": "low",
                    "explicit": True,
                    "quote": "rooftop swimming pool",
                }
            ]
        }
    )

    stage = RequirementsExtractionStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief=brief), ReviewResult())

    assert output.success is True
    assert output.degraded is True
    assert output.stage_result.status == StageStatus.DEGRADED
    assert output.requirements == []
    assert any("1" in err and "dropped" in err.lower() for err in output.errors)


@pytest.mark.anyio
@pytest.mark.parametrize("bad_explicit", ["true", "false", "True", 1, 0, None])
async def test_explicit_non_boolean_rejected(bad_explicit: Any):
    """2. Non-boolean explicit values (including strings 'true'/'false') are rejected."""
    brief = "Build a wheelchair-accessible entrance."
    fake = FakeGeminiClient(
        response={
            "requirements": [
                {
                    "description": "Wheelchair-accessible entrance",
                    "category": "requirement",
                    "priority": "high",
                    "explicit": bad_explicit,
                    "quote": "wheelchair-accessible entrance",
                }
            ]
        }
    )

    stage = RequirementsExtractionStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief=brief), ReviewResult())

    assert output.success is True
    assert output.degraded is True
    assert output.requirements == []
    assert any("1" in err for err in output.errors)


@pytest.mark.anyio
async def test_mixed_valid_and_invalid_model_requirements():
    """3. Valid items kept, invalid items dropped, stage degraded with count and no raw leakage."""
    brief = "Create a family kitchen and a sunny reading nook."
    sentinel_raw = "RAW_INVALID_ITEM_SENTINEL_777"
    fake = FakeGeminiClient(
        response={
            "requirements": [
                # Valid
                {
                    "description": "Family kitchen",
                    "category": "space",
                    "priority": "high",
                    "explicit": True,
                    "quote": "family kitchen",
                },
                # Invalid category
                {
                    "description": sentinel_raw,
                    "category": "not_a_real_category",
                    "priority": "low",
                    "explicit": True,
                    "quote": "family kitchen",
                },
                # Invalid priority
                {
                    "description": "Sunny reading nook",
                    "category": "space",
                    "priority": "urgent",
                    "explicit": True,
                    "quote": "sunny reading nook",
                },
                # Non-dict item
                "not a dict",
                # Valid
                {
                    "description": "Sunny reading nook",
                    "category": "space",
                    "priority": "low",
                    "explicit": True,
                    "quote": "sunny reading nook",
                },
            ]
        }
    )

    stage = RequirementsExtractionStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief=brief), ReviewResult())

    assert output.success is True
    assert output.degraded is True
    assert output.stage_result.status == StageStatus.DEGRADED
    assert [r.description for r in output.requirements] == [
        "Family kitchen",
        "Sunny reading nook",
    ]
    assert len(output.errors) == 1
    assert "3" in output.errors[0]
    assert sentinel_raw not in output.errors[0]


# ---------------------------------------------------------------------------
# 4–6. Missing/Non-list/Empty requirements Field
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_missing_requirements_field_degrades_preserving_constraints():
    """4. Missing 'requirements' key preserves constraints and marks stage degraded."""
    fake = FakeGeminiClient(response={"other_key": []})
    stage = RequirementsExtractionStage(gemini_client=fake)
    req = ReviewRequest(brief="Simple office.", constraints=["Budget cap"])

    output = await stage.execute(req, ReviewResult())

    assert output.success is True
    assert output.degraded is True
    assert output.stage_result.status == StageStatus.DEGRADED
    assert [r.description for r in output.requirements] == ["Budget cap"]
    assert len(output.errors) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("bad_reqs", ["none", 123, {"a": 1}, None, True])
async def test_requirements_non_list_degrades_preserving_constraints(bad_reqs: Any):
    """5. Non-list 'requirements' value preserves constraints and marks stage degraded."""
    fake = FakeGeminiClient(response={"requirements": bad_reqs})
    stage = RequirementsExtractionStage(gemini_client=fake)
    req = ReviewRequest(brief="Simple office.", constraints=["Keep south facade"])

    output = await stage.execute(req, ReviewResult())

    assert output.success is True
    assert output.degraded is True
    assert output.stage_result.status == StageStatus.DEGRADED
    assert [r.description for r in output.requirements] == ["Keep south facade"]
    assert len(output.errors) == 1


@pytest.mark.anyio
async def test_valid_empty_requirements_list_is_not_degraded():
    """6. Valid empty requirements list is a successful non-degraded extraction."""
    fake = FakeGeminiClient(response={"requirements": []})
    stage = RequirementsExtractionStage(gemini_client=fake)
    req = ReviewRequest(brief="General exploratory sketch.", constraints=["Max height 6m"])

    output = await stage.execute(req, ReviewResult())

    assert output.success is True
    assert output.degraded is False
    assert output.stage_result.status == StageStatus.RUN
    assert output.errors == []
    assert [r.description for r in output.requirements] == ["Max height 6m"]


# ---------------------------------------------------------------------------
# 7. Constraints Preserved After Gemini Failure
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    "client_exc",
    [
        GeminiConfigurationError("Gemini API key is not configured."),
        GeminiTimeoutError("Gemini API request timed out."),
        GeminiConnectionError("Gemini API connection failed."),
        GeminiRateLimitError(),
        GeminiHTTPStatusError("HTTP 503", status_code=503),
        GeminiInvalidResponseError("Invalid JSON"),
    ],
)
async def test_constraints_preserved_after_gemini_client_error(client_exc: GeminiClientError):
    """7. Any GeminiClientError preserves structured constraints and degrades gracefully."""
    fake = FakeGeminiClient(exc=client_exc)
    stage = RequirementsExtractionStage(gemini_client=fake)
    req = ReviewRequest(
        brief="Design a library.",
        constraints=["Keep existing staircase", "No basement"],
    )

    output = await stage.execute(req, ReviewResult())

    assert output.success is True
    assert output.degraded is True
    assert output.stage_result.status == StageStatus.DEGRADED
    assert [r.description for r in output.requirements] == [
        "Keep existing staircase",
        "No basement",
    ]
    assert all(r.priority is None for r in output.requirements)
    assert len(output.errors) == 1
    assert type(client_exc).__name__ in output.errors[0]


# ---------------------------------------------------------------------------
# 8–9. Deduplication & Constraint Precedence
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_constraint_precedence_and_punctuation_whitespace_deduplication():
    """8 & 9. Constraints win over model duplicates; case/whitespace/trailing punctuation deduplicated."""
    brief = "Keep existing column and add a dining area with seating."
    fake = FakeGeminiClient(
        response={
            "requirements": [
                # Duplicate of structured constraint (different case, extra spaces, trailing punct)
                {
                    "description": "  keep   EXISTING column!!!  ",
                    "category": "requirement",
                    "priority": "high",
                    "explicit": True,
                    "quote": "Keep existing column",
                },
                # First occurrence of model requirement
                {
                    "description": "Add a dining area.",
                    "category": "space",
                    "priority": "medium",
                    "explicit": True,
                    "quote": "add a dining area",
                },
                # Duplicate of earlier model requirement (trailing semicolon + case)
                {
                    "description": "ADD   a dining area;",
                    "category": "preference",
                    "priority": "low",
                    "explicit": False,
                    "quote": "add a dining area",
                },
            ]
        }
    )

    stage = RequirementsExtractionStage(gemini_client=fake)
    req = ReviewRequest(
        brief=brief,
        constraints=[
            "Keep existing column.",
            "keep   existing   column?!",  # duplicate constraint
        ],
    )

    output = await stage.execute(req, ReviewResult())

    assert output.success is True
    assert output.degraded is False
    assert len(output.requirements) == 2

    # Structured constraint took precedence (category=CONSTRAINT, priority=None, source=constraints_input)
    assert output.requirements[0].description == "Keep existing column."
    assert output.requirements[0].category == RequirementCategory.CONSTRAINT
    assert output.requirements[0].priority is None
    assert output.requirements[0].source == "constraints_input"

    # First model occurrence retained
    assert output.requirements[1].description == "Add a dining area."
    assert output.requirements[1].category == RequirementCategory.SPACE
    assert output.requirements[1].priority == "medium"
    assert output.requirements[1].source == "brief:explicit"


# ---------------------------------------------------------------------------
# 10–11. Schema Limits (Over-length Description & List Limit)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_overlength_description_dropped_rather_than_truncated():
    """10. Descriptions exceeding 1000 chars are dropped (never truncated) and stage degrades."""
    brief = "Design a flexible workshop."
    overlength_desc = "A" * (MAX_DESCRIPTION_LENGTH + 1)
    fake = FakeGeminiClient(
        response={
            "requirements": [
                {
                    "description": overlength_desc,
                    "category": "space",
                    "priority": "low",
                    "explicit": True,
                    "quote": "flexible workshop",
                },
                {
                    "description": "Flexible workshop",
                    "category": "space",
                    "priority": "high",
                    "explicit": True,
                    "quote": "flexible workshop",
                },
            ]
        }
    )

    stage = RequirementsExtractionStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief=brief), ReviewResult())

    assert output.success is True
    assert output.degraded is True
    assert [r.description for r in output.requirements] == ["Flexible workshop"]
    assert any("1" in err and "dropped" in err.lower() for err in output.errors)


@pytest.mark.anyio
async def test_requirement_list_limit_exceeded_degrades_and_respects_accumulated():
    """11. Total requirement count respects 100-item schema limit, reports overflow, and never copies accumulated."""
    brief = "Large complex program with many spaces."
    # Simulate 2 requirements already in accumulated_result (remaining capacity = 98)
    existing_accumulated = ReviewResult(
        requirements=[
            Requirement(description="Pre-existing 1", category=RequirementCategory.REQUIREMENT),
            Requirement(description="Pre-existing 2", category=RequirementCategory.REQUIREMENT),
        ]
    )

    model_items = [
        {
            "description": f"Requirement item {i}",
            "category": "requirement",
            "priority": "low",
            "explicit": True,
            "quote": "many spaces",
        }
        for i in range(105)
    ]
    fake = FakeGeminiClient(response={"requirements": model_items})

    stage = RequirementsExtractionStage(gemini_client=fake)
    output = await stage.execute(ReviewRequest(brief=brief), existing_accumulated)

    assert output.success is True
    assert output.degraded is True
    assert output.stage_result.status == StageStatus.DEGRADED
    # Stage returns ONLY its own new requirements (capped to remaining capacity 98)
    assert len(output.requirements) == MAX_REQUIREMENTS - 2
    assert all(not r.description.startswith("Pre-existing") for r in output.requirements)
    assert any("limit" in err.lower() and "7" in err for err in output.errors)


# ---------------------------------------------------------------------------
# 12–15. Registry, Injected Client, Orchestrator Degradation & Programming Errors
# ---------------------------------------------------------------------------


def test_default_registry_constructible_without_api_key_or_env(monkeypatch: pytest.MonkeyPatch):
    """12. Default registry builds without API key, .env file, or network calls."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    settings_module._settings = None

    registry = get_default_registry()
    stages = registry.get_stages()
    assert stages[0].stage_id == "requirements_extraction"
    assert isinstance(stages[0], RequirementsExtractionStage)


@pytest.mark.anyio
async def test_default_registry_with_injected_fake_client_works_without_env(temp_db_session_factory):
    """13. Injected fake client via get_default_registry works end-to-end without env config."""
    fake = FakeGeminiClient(
        response={
            "requirements": [
                {
                    "description": "Natural light in studio",
                    "category": "requirement",
                    "priority": "high",
                    "explicit": True,
                    "quote": "natural light",
                }
            ]
        }
    )
    registry = get_default_registry(gemini_client=fake)

    with temp_db_session_factory() as session:
        run = create_review(
            session,
            ReviewRequest(
                brief="Design an art studio with natural light.",
                constraints=["Keep north wall"],
            ),
        )
        outcome = await orchestrate_review(session, run.id, registry=registry)

        assert outcome.final_status == "completed"
        assert outcome.completed_stage_ids == [
            "requirements_extraction",
            "uncertainty_detection",
            "architectural_analysis",
            "synthesis_and_gating",
        ]
        stored = get_review(session, run.id)
        assert stored is not None
        descs = [r["description"] for r in stored.result_json["requirements"]]
        assert descs == ["Keep north wall", "Natural light in studio"]


@pytest.mark.anyio
async def test_degraded_stage_accepted_by_orchestrator_without_stage_failure(temp_db_session_factory):
    """14. Degraded RequirementsExtractionStage completes in orchestrator without failing the run."""
    fake = FakeGeminiClient(exc=GeminiTimeoutError("Gemini API request timed out."))
    registry = StageRegistry([RequirementsExtractionStage(gemini_client=fake)])

    with temp_db_session_factory() as session:
        run = create_review(
            session,
            ReviewRequest(
                brief="Design a small cafe.",
                constraints=["Ground floor access"],
            ),
        )
        outcome = await orchestrate_review(session, run.id, registry=registry)

        assert outcome.final_status == "completed"
        assert outcome.completed_stage_ids == ["requirements_extraction"]
        assert outcome.failed_stage_id is None

        stored = get_review(session, run.id)
        assert stored is not None
        assert stored.status == "completed"
        assert stored.result_json["degraded"] is True
        assert [r["description"] for r in stored.result_json["requirements"]] == [
            "Ground floor access"
        ]
        assert stored.result_json["stage_results"][0]["status"] == "degraded"
        assert len(stored.result_json["errors"]) == 1


@pytest.mark.anyio
async def test_unexpected_programming_error_not_swallowed(temp_db_session_factory):
    """15. Unexpected programming errors propagate out of stage and trigger orchestrator failure."""
    fake = FakeGeminiClient(exc=TypeError("unexpected programming bug"))
    stage = RequirementsExtractionStage(gemini_client=fake)

    # Direct call propagates TypeError
    with pytest.raises(TypeError):
        await stage.execute(ReviewRequest(brief="Test brief."), ReviewResult())

    # Through orchestrator, triggers failure handling and marks run failed
    registry = StageRegistry([stage])
    with temp_db_session_factory() as session:
        run = create_review(session, ReviewRequest(brief="Test brief."))
        outcome = await orchestrate_review(session, run.id, registry=registry)

        assert outcome.final_status == "failed"
        assert outcome.failed_stage_id == "requirements_extraction"
        stored = get_review(session, run.id)
        assert stored is not None
        assert stored.status == "failed"
