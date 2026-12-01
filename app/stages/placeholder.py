"""Placeholder stages for Milestone 2.1."""

from __future__ import annotations

from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import ReviewResult, StageResult, StageStatus
from app.stages.base import BaseStage, StageOutput


class PlaceholderStage(BaseStage):
    """Placeholder stage that records a skipped outcome without reasoning.

    Rules enforced:
    - Produces no findings.
    - Produces no requirements.
    - Produces no synthesis.
    - Returns structured StageStatus.SKIPPED.
    - Includes reason 'not implemented'.
    - Sets degraded = True.
    """

    def __init__(self, stage_id: str, name: str) -> None:
        self._stage_id = stage_id.strip()
        self._name = name.strip()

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
        return StageOutput(
            stage_id=self.stage_id,
            success=True,
            stage_result=StageResult(
                stage_name=self.name,
                status=StageStatus.SKIPPED,
                reason="not implemented",
            ),
            requirements=[],
            findings=[],
            disagreements=[],
            missing_information=[],
            contradictions=[],
            clarification_questions=[],
            errors=[],
            synthesis=None,
            degraded=True,
        )
