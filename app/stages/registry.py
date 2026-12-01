"""Stage registry for ordered execution of review stages."""

from __future__ import annotations

from app.llm.client import GeminiClient
from app.stages.architectural_analysis import ArchitecturalAnalysisStage
from app.stages.base import BaseStage
from app.stages.placeholder import PlaceholderStage
from app.stages.requirements import RequirementsExtractionStage
from app.stages.uncertainty import UncertaintyDetectionStage


class StageRegistryError(ValueError):
    """Base error for stage registry operations."""


class EmptyRegistryError(StageRegistryError):
    """Raised when stage registry is empty."""


class DuplicateStageIdError(StageRegistryError):
    """Raised when duplicate stage IDs are registered."""


class StageRegistry:
    """Ordered registry of review analysis stages.

    Guarantees:
    - Preserves execution order.
    - Rejects duplicate stage IDs.
    - Rejects an empty registry.
    - Allows custom registry injection.
    """

    def __init__(self, stages: list[BaseStage] | None = None) -> None:
        self._stages: list[BaseStage] = []
        if stages is not None:
            if not stages:
                raise EmptyRegistryError("Stage registry cannot be empty.")
            for stage in stages:
                self.add_stage(stage)

    def add_stage(self, stage: BaseStage) -> None:
        """Append a stage to the registry in order, rejecting duplicate IDs."""
        sid = stage.stage_id.strip()
        if any(s.stage_id.strip() == sid for s in self._stages):
            raise DuplicateStageIdError(f"Stage with ID '{sid}' already registered.")
        self._stages.append(stage)

    def remove_stage(self, stage_id: str) -> None:
        """Remove a stage by ID."""
        target_id = stage_id.strip()
        self._stages = [s for s in self._stages if s.stage_id.strip() != target_id]

    def get_stages(self) -> list[BaseStage]:
        """Return the ordered list of registered stages."""
        if not self._stages:
            raise EmptyRegistryError("Stage registry cannot be empty.")
        return list(self._stages)

    def __len__(self) -> int:
        return len(self._stages)


def get_default_registry(gemini_client: GeminiClient | None = None) -> StageRegistry:
    """Create and return default registry with requirements, uncertainty, architectural analysis, and synthesis placeholder.

    Construction performs no network calls, reads no .env file, and validates no
    credentials eagerly.
    """
    return StageRegistry(
        stages=[
            RequirementsExtractionStage(gemini_client=gemini_client),
            UncertaintyDetectionStage(gemini_client=gemini_client),
            ArchitecturalAnalysisStage(gemini_client=gemini_client),
            PlaceholderStage(
                stage_id="synthesis_and_gating",
                name="Synthesis and Gating",
            ),
        ]
    )
