"""Result data schemas for architectural design reviews.

Contains schemas for:
- ReviewResult (requirements, stage results, findings, disagreements, synthesis)
- Events
- Decisions
- Enums (ConfidenceLabel, EvidenceType, FindingCategory, Severity, etc.)
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


class StrictBaseModel(BaseModel):
    """Base model that forbids unexpected fields."""

    model_config = ConfigDict(extra="forbid")


# Common text types
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=1000)]
LongText = Annotated[str, StringConstraints(min_length=1, max_length=10000)]


class RequirementCategory(str, Enum):
    SPACE = "space"
    REQUIREMENT = "requirement"
    PREFERENCE = "preference"
    CONSTRAINT = "constraint"
    SUCCESS_CRITERION = "success_criterion"


class Requirement(StrictBaseModel):
    """Extracted requirement or constraint from the brief/input."""

    description: ShortText
    category: RequirementCategory
    priority: ShortText | None = None
    source: ShortText | None = None


class StageStatus(str, Enum):
    RUN = "run"
    DEGRADED = "degraded"
    SKIPPED = "skipped"


class StageResult(StrictBaseModel):
    """Execution status and rationale for an analysis stage."""

    stage_name: ShortText
    status: StageStatus
    reason: ShortText


class FindingCategory(str, Enum):
    CIRCULATION = "circulation"
    DAYLIGHT = "daylight"
    PRIVACY = "privacy"
    CLEARANCE = "clearance"
    ADJACENCY = "adjacency"
    UNCERTAINTY = "uncertainty"
    OTHER = "other"


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class ConfidenceLabel(str, Enum):
    """Confidence labels directly corresponding to docs/confidence_rubric.md."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NOT_ASSESSABLE = "not_assessable"


class EvidenceType(str, Enum):
    """Evidence types from docs/confidence_rubric.md."""

    VERIFIED = "verified"
    DERIVED = "derived"
    ASSUMPTION = "assumption"


class EvidenceItem(StrictBaseModel):
    """A supporting piece of evidence or named assumption."""

    type: EvidenceType
    source: ShortText
    detail: ShortText


class GateStatus(str, Enum):
    PASSED = "passed"
    DOWNGRADED = "downgraded"
    BLOCKED = "blocked"


class Finding(StrictBaseModel):
    """A specific architectural finding or recommendation."""

    id: ShortText
    title: ShortText
    description: ShortText
    category: FindingCategory
    severity: Severity
    design_consequence: ShortText
    recommended_action: ShortText
    confidence: ConfidenceLabel
    evidence: Annotated[list[EvidenceItem], Field(min_length=1, max_length=100)]
    assumptions: Annotated[list[ShortText], Field(max_length=100)] = Field(default_factory=list)
    requires_approval: bool = False
    gate_status: GateStatus = GateStatus.PASSED
    gate_reason: ShortText | None = None

    @model_validator(mode="after")
    def validate_gate_reason(self) -> Finding:
        if self.gate_status != GateStatus.PASSED and not (self.gate_reason and self.gate_reason.strip()):
            raise ValueError(
                f"gate_reason is required when gate_status is '{self.gate_status.value}'"
            )
        return self


class Disagreement(StrictBaseModel):
    """Contradiction or disagreement between specialist findings or inputs."""

    finding_ids: Annotated[list[ShortText], Field(min_length=1, max_length=100)]
    description: ShortText
    resolution: ShortText | None = None
    escalated: bool = False


class ReviewResult(StrictBaseModel):
    """Overall review result. All sections have default empty structures for partial saving."""

    requirements: Annotated[list[Requirement], Field(max_length=100)] = Field(default_factory=list)
    missing_information: Annotated[list[ShortText], Field(max_length=100)] = Field(default_factory=list)
    contradictions: Annotated[list[ShortText], Field(max_length=100)] = Field(default_factory=list)
    clarification_questions: Annotated[list[ShortText], Field(max_length=100)] = Field(default_factory=list)
    errors: Annotated[list[ShortText], Field(max_length=100)] = Field(default_factory=list)
    stage_results: Annotated[list[StageResult], Field(max_length=100)] = Field(default_factory=list)
    findings: Annotated[list[Finding], Field(max_length=100)] = Field(default_factory=list)
    disagreements: Annotated[list[Disagreement], Field(max_length=100)] = Field(default_factory=list)
    synthesis: LongText | None = None
    degraded: bool = False

    @model_validator(mode="after")
    def validate_unique_finding_ids(self) -> ReviewResult:
        finding_ids: set[str] = set()
        for f in self.findings:
            fid = f.id.strip()
            if fid in finding_ids:
                raise ValueError(f"Duplicate finding ID: '{fid}'")
            finding_ids.add(fid)

        # Validate that each disagreement references existing findings
        for idx, dis in enumerate(self.disagreements):
            for fid in dis.finding_ids:
                cleaned_fid = fid.strip()
                if cleaned_fid not in finding_ids:
                    raise ValueError(
                        f"Disagreement at index {idx} references unknown finding ID: '{fid}'"
                    )

        return self


class Event(StrictBaseModel):
    """Pipeline audit trail event."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    step: ShortText
    type: ShortText
    message: ShortText
    tool: ShortText | None = None
    latency_ms: Annotated[float, Field(ge=0)] | None = None
    error: ShortText | None = None


class DecisionAction(str, Enum):
    ACCEPT = "accept"
    REJECT = "reject"


class Decision(StrictBaseModel):
    """Human decision on a high-impact finding."""

    finding_id: ShortText
    action: DecisionAction
    reviewer: ShortText
    note: ShortText | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
