"""Base interface and data models for review stages."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import (
    Disagreement,
    Finding,
    Requirement,
    ReviewResult,
    StageResult,
)


class StageOutput(BaseModel):
    """Output produced by an analysis stage.

    Represents explicit success or failure and contains partial contributions
    to be merged into the accumulated ReviewResult by the orchestrator.
    """

    model_config = ConfigDict(extra="forbid")

    stage_id: str
    success: bool
    stage_result: StageResult | None = None
    stage_results: list[StageResult] = Field(default_factory=list)
    requirements: list[Requirement] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    disagreements: list[Disagreement] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    clarification_questions: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    synthesis: str | None = None
    degraded: bool = False

    @model_validator(mode="after")
    def validate_has_stage_result(self) -> StageOutput:
        if self.stage_result is None and not self.stage_results:
            raise ValueError(
                "StageOutput must provide stage_result or at least one entry in stage_results."
            )
        return self


class BaseStage(ABC):
    """Abstract base class for all review stages.

    Stages receive the validated review request and current accumulated result.
    Stages must NEVER receive a database session or directly persist data.
    """

    @property
    @abstractmethod
    def stage_id(self) -> str:
        """Unique identifier for this stage."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Descriptive human-readable name of this stage."""

    @abstractmethod
    async def execute(
        self,
        request: ReviewRequest,
        accumulated_result: ReviewResult,
    ) -> StageOutput:
        """Asynchronously execute this stage.

        Must return a structured StageOutput representing success or failure.
        """
