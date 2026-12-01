"""Centralised deterministic evidence, confidence, and approval gate.

Enforces the confidence rubric in ``docs/confidence_rubric.md`` and mandatory
human-approval invariants for every ``Finding`` across all review stages.

All functions in this module are pure and deterministic:
- No LLM calls, no network I/O, no database access.
- Input ``Finding`` instances and lists are never mutated.
- Original evidence, assumptions, descriptions, and recommended actions are
  always preserved; no evidence is ever invented.
"""

from __future__ import annotations

import re

from app.core.schemas_result import (
    ConfidenceLabel,
    EvidenceType,
    Finding,
    GateStatus,
    Severity,
)

MAX_GATE_REASON_LENGTH = 1000

# Python-assigned provenance source attached to unblocked Gemini-generated
# architectural findings in ArchitecturalAnalysisStage._evaluate_and_build_model_finding.
MODEL_ARCHITECTURAL_FINDING_SOURCE = "app.stages.architectural_analysis"

SEVERITY_RANK: dict[Severity, int] = {
    Severity.CRITICAL: 0,
    Severity.HIGH: 1,
    Severity.MEDIUM: 2,
    Severity.LOW: 3,
}

GATE_STATUS_RANK: dict[GateStatus, int] = {
    GateStatus.PASSED: 0,
    GateStatus.DOWNGRADED: 1,
    GateStatus.BLOCKED: 2,
}

CONFIDENCE_RANK: dict[ConfidenceLabel, int] = {
    ConfidenceLabel.HIGH: 0,
    ConfidenceLabel.MEDIUM: 1,
    ConfidenceLabel.LOW: 2,
    ConfidenceLabel.NOT_ASSESSABLE: 3,
}

# Patterns identifying visual/image/PDF-only interpretation (Rubric Rule 3)
_VISUAL_INTERPRETATION_RE = re.compile(
    r"\b(image|pdf|screenshot|scan(?:ned)?\s+(?:plan|drawing)|visual\s+interpretation)\b",
    re.IGNORECASE,
)

_STRUCTURED_GEOMETRY_SOURCE_RE = re.compile(
    r"(floor_plan\.|app\.tools\.geometry|brief|constraints|requirements)",
    re.IGNORECASE,
)

# Patterns identifying recommendations involving major layout or room-use changes
_MAJOR_CHANGE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(relocat\w*|mov\w*|remov\w*|demolish\w*|shift\w*|reposition\w*)\s+"
        r"(?:the\s+)?(?:\w+\s+)?"
        r"(walls?|partitions?|doorways?|entrances?|plumbing|wet\s+wall|stairs?|staircase|"
        r"kitchen|bathroom|bedroom)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(convert\w*|repurpos\w*)\s+(?:the\s+)?"
        r"(rooms?|spaces?|bedrooms?|bathrooms?|kitchen|living\s+room|dining\s+room|"
        r"office|study|storage|utility|hallway|corridor)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(room[- ]use\s+change|change\s+(?:the\s+)?(?:room|space)\s+(?:use|function)|"
        r"change\s+(?:in\s+)?room\s+use)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(swap\w*|exchang\w*|combine|merge|split|subdivide|enlarge|expand|shrink)\s+"
        r"(?:the\s+)?"
        r"(rooms?|spaces?|bedrooms?|bathrooms?|kitchen|living\s+room|dining\s+room|"
        r"office|study|corridor|hallway)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(reconfigur\w*|redesign\w*|re-?layout|major\s+layout\s+change|"
        r"layout\s+change|layout\s+modification|layout\s+alteration|"
        r"structural\s+change|structural\s+modification|structural\s+alteration|"
        r"re-?zon\w*)\b",
        re.IGNORECASE,
    ),
)

_NEGATION_PREFIX_RE = re.compile(
    r"\b(?:no|without|not(?:\s+a)?|avoid(?:ing)?)\s+$",
    re.IGNORECASE,
)


def _normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _merge_gate_reason(existing: str | None, addition: str) -> str:
    """Combine an existing gate reason with a new reason within ShortText bounds."""
    clean_add = addition.strip()
    if existing and existing.strip():
        clean_existing = existing.strip()
        if _normalize_text(clean_add) in _normalize_text(clean_existing):
            combined = clean_existing
        else:
            combined = f"{clean_existing} {clean_add}"
    else:
        combined = clean_add
    if len(combined) > MAX_GATE_REASON_LENGTH:
        combined = combined[: MAX_GATE_REASON_LENGTH - 3].rstrip() + "..."
    return combined


def _is_model_generated_architectural_finding(finding: Finding) -> bool:
    """Return True when Python marked this finding as a Gemini-generated architectural finding.

    Checks only the Python-assigned provenance evidence item emitted by
    ``ArchitecturalAnalysisStage._evaluate_and_build_model_finding`` — never
    model-supplied IDs, text labels, or safety flags.
    """
    return any(
        ev.type == EvidenceType.ASSUMPTION
        and ev.source.strip() == MODEL_ARCHITECTURAL_FINDING_SOURCE
        for ev in finding.evidence
    )


def _involves_major_layout_or_room_use_change(finding: Finding) -> bool:
    """Return True if the finding recommends a major layout or room-use change."""
    texts = (
        finding.recommended_action,
        finding.title,
        finding.description,
    )
    for text in texts:
        for pattern in _MAJOR_CHANGE_PATTERNS:
            for match in pattern.finditer(text):
                prefix = text[max(0, match.start() - 20) : match.start()]
                if _NEGATION_PREFIX_RE.search(prefix):
                    continue
                return True
    return False


def _depends_on_visual_interpretation_only(finding: Finding) -> bool:
    """Check Rubric Rule 3: image/PDF interpretation without geometric confirmation."""
    non_assumptions = [e for e in finding.evidence if e.type != EvidenceType.ASSUMPTION]
    if not non_assumptions:
        return False
    has_visual = any(
        _VISUAL_INTERPRETATION_RE.search(f"{e.source} {e.detail}")
        for e in non_assumptions
    )
    if not has_visual:
        return False
    has_structured_confirmation = any(
        _STRUCTURED_GEOMETRY_SOURCE_RE.search(e.source)
        and not _VISUAL_INTERPRETATION_RE.search(f"{e.source} {e.detail}")
        for e in non_assumptions
    )
    return not has_structured_confirmation


def _max_allowed_confidence(finding: Finding) -> tuple[ConfidenceLabel, str | None]:
    """Compute the most restrictive confidence label allowed by docs/confidence_rubric.md.

    Returns ``(max_confidence, reason_if_restricted)``.
    """
    verified = [e for e in finding.evidence if e.type == EvidenceType.VERIFIED]
    derived = [e for e in finding.evidence if e.type == EvidenceType.DERIVED]
    assumption_evidence = [
        e for e in finding.evidence if e.type == EvidenceType.ASSUMPTION
    ]
    unique_assumptions = {
        _normalize_text(a) for a in finding.assumptions if a and a.strip()
    }

    # 1. Assumption-only: no verified or derived evidence -> LOW at most
    if not verified and not derived:
        return (
            ConfidenceLabel.LOW,
            "Downgraded by evidence gate: finding relies solely on assumptions with no "
            "verified or derived evidence.",
        )

    # 2. Image/PDF visual interpretation without geometric confirmation -> LOW at most
    if _depends_on_visual_interpretation_only(finding):
        return (
            ConfidenceLabel.LOW,
            "Downgraded by evidence gate: finding depends on image/PDF visual "
            "interpretation without structured geometric confirmation.",
        )

    # 3. Multiple material assumptions -> LOW at most
    # Note: deterministic tools may pair one consolidated ASSUMPTION evidence item
    # with explanatory scope notes in `assumptions`; only treat as multiple material
    # assumptions when >= 2 ASSUMPTION evidence items exist OR >= 2 assumptions are
    # listed without a consolidated ASSUMPTION evidence item.
    if len(assumption_evidence) >= 2 or (
        len(assumption_evidence) == 0 and len(unique_assumptions) >= 2
    ):
        return (
            ConfidenceLabel.LOW,
            "Downgraded by evidence gate: finding depends on multiple material assumptions.",
        )

    # 4. Single material assumption -> MEDIUM at most (Rubric: HIGH requires no material assumption)
    if len(assumption_evidence) == 1 or len(unique_assumptions) >= 1:
        return (
            ConfidenceLabel.MEDIUM,
            "Downgraded by evidence gate: finding depends on a named material assumption "
            "and cannot retain high confidence.",
        )

    # 5. Derived-only without any direct verified input citation -> MEDIUM at most
    if not verified and derived:
        return (
            ConfidenceLabel.MEDIUM,
            "Downgraded by evidence gate: derived evidence lacks a direct verified "
            "input reference and cannot retain high confidence.",
        )

    # 6. Verified (or verified + derived) with no material assumptions -> HIGH permitted
    return ConfidenceLabel.HIGH, None


def gate_finding(finding: Finding) -> Finding:
    """Apply deterministic evidence, confidence, and approval gating to one Finding.

    Returns a new validated ``Finding`` without mutating the input.
    """
    confidence = finding.confidence
    gate_status = finding.gate_status
    gate_reason = finding.gate_reason
    requires_approval = finding.requires_approval

    # Rule A: NOT_ASSESSABLE must be BLOCKED with a meaningful gate_reason and no approval
    if confidence == ConfidenceLabel.NOT_ASSESSABLE:
        gate_status = GateStatus.BLOCKED
        if not (gate_reason and gate_reason.strip()):
            gate_reason = (
                "Blocked by evidence gate: finding is not assessable due to missing "
                "or contradictory inputs."
            )
        requires_approval = False
    elif gate_status == GateStatus.BLOCKED:
        # Rule B: BLOCKED findings must never require approval
        requires_approval = False
        if not (gate_reason and gate_reason.strip()):
            gate_reason = "Blocked by evidence gate."
    else:
        # Rule C: Enforce confidence rubric ceiling without unnecessary downgrades
        max_conf, cap_reason = _max_allowed_confidence(finding)
        if CONFIDENCE_RANK[confidence] < CONFIDENCE_RANK[max_conf]:
            confidence = max_conf
            gate_status = GateStatus.DOWNGRADED
            gate_reason = _merge_gate_reason(
                gate_reason,
                cap_reason or "Downgraded by evidence gate per confidence rubric.",
            )

        # Ensure DOWNGRADED findings always carry a meaningful gate_reason
        if gate_status == GateStatus.DOWNGRADED and not (
            gate_reason and gate_reason.strip()
        ):
            gate_reason = "Downgraded by evidence gate per confidence rubric."

        # Rule D: Unblocked HIGH/CRITICAL, Gemini-generated architectural findings
        # (conservative safety rule), or major layout/room-use changes require approval
        if finding.severity in (Severity.HIGH, Severity.CRITICAL):
            requires_approval = True
        elif _is_model_generated_architectural_finding(finding):
            requires_approval = True
        elif _involves_major_layout_or_room_use_change(finding):
            requires_approval = True

    return Finding(
        id=finding.id,
        title=finding.title,
        description=finding.description,
        category=finding.category,
        severity=finding.severity,
        design_consequence=finding.design_consequence,
        recommended_action=finding.recommended_action,
        confidence=confidence,
        evidence=[item.model_copy(deep=True) for item in finding.evidence],
        assumptions=list(finding.assumptions),
        requires_approval=requires_approval,
        gate_status=gate_status,
        gate_reason=gate_reason,
    )


def gate_findings(findings: list[Finding]) -> list[Finding]:
    """Apply ``gate_finding`` to each finding in order, returning a new list."""
    return [gate_finding(f) for f in findings]


def prioritise_findings(findings: list[Finding]) -> list[Finding]:
    """Deterministically prioritise findings by severity, gate status, confidence, and ID.

    Order:
    1. Severity: critical -> high -> medium -> low
    2. Gate status: passed -> downgraded -> blocked
    3. Confidence: high -> medium -> low -> not_assessable
    4. Stable ID: case-insensitive then exact ID string
    """
    return sorted(
        findings,
        key=lambda f: (
            SEVERITY_RANK[f.severity],
            GATE_STATUS_RANK[f.gate_status],
            CONFIDENCE_RANK[f.confidence],
            f.id.strip().casefold(),
            f.id.strip(),
        ),
    )
