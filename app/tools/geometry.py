"""Deterministic geometry validation tools for structured floor-plan data.

Pure Python checks operating strictly on validated ``FloorPlan`` models.
No LLM calls, external libraries, coordinates, or database access.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.core.schemas_input import FloorPlan, ScaleStatus
from app.core.schemas_result import (
    ConfidenceLabel,
    EvidenceItem,
    EvidenceType,
    Finding,
    FindingCategory,
    GateStatus,
    Severity,
)

AREA_MISMATCH_TOLERANCE: float = 0.05
MIN_DOOR_WIDTH_M: float = 0.8
FLOAT_EPSILON: float = 1e-9


@dataclass(frozen=True)
class GeometryCheckResult:
    """Combined deterministic geometry check output."""

    findings: list[Finding] = field(default_factory=list)
    missing_information: list[str] = field(default_factory=list)


def _scale_metadata(
    scale_status: ScaleStatus,
    base_confidence: ConfidenceLabel,
) -> tuple[ConfidenceLabel, GateStatus, str | None, str]:
    """Return (confidence, gate_status, gate_reason, conditional_prefix).

    Follows docs/confidence_rubric.md:
    - When scale_status is unreliable or unknown, metric findings use LOW
      confidence, DOWNGRADED gate status, an explicit gate_reason, and
      conditional wording.
    """
    if scale_status == ScaleStatus.RELIABLE:
        return base_confidence, GateStatus.PASSED, None, ""
    reason = (
        f"Floor plan scale_status is '{scale_status.value}'; metric measurements "
        "require scale verification."
    )
    prefix = (
        f"If the supplied dimensions are accurate (scale_status is '{scale_status.value}'), "
    )
    return ConfidenceLabel.LOW, GateStatus.DOWNGRADED, reason, prefix


def _scale_evidence_if_downgraded(scale_status: ScaleStatus) -> list[EvidenceItem]:
    if scale_status == ScaleStatus.RELIABLE:
        return []
    return [
        EvidenceItem(
            type=EvidenceType.VERIFIED,
            source="floor_plan.scale_status",
            detail=f"scale_status='{scale_status.value}'",
        )
    ]


def check_room_areas(floor_plan: FloorPlan) -> GeometryCheckResult:
    """Check each room's supplied area_sqm against rectangular length_m * width_m."""
    findings: list[Finding] = []
    missing_information: list[str] = []

    for room in floor_plan.rooms:
        rid = room.id.strip()
        rname = room.name.strip()

        missing_dims: list[str] = []
        if room.length_m is None:
            missing_dims.append("length_m")
        if room.width_m is None:
            missing_dims.append("width_m")

        if missing_dims:
            missing_information.append(
                f"Room '{rid}' ({rname}) is missing {' and '.join(missing_dims)}."
            )

        if room.area_sqm is None:
            missing_information.append(
                f"Room '{rid}' ({rname}) is missing area_sqm."
            )

        if (
            room.length_m is None
            or room.width_m is None
            or room.area_sqm is None
            or room.length_m <= 0
            or room.width_m <= 0
            or room.area_sqm <= 0
        ):
            continue

        calculated = room.length_m * room.width_m
        rel_diff = abs(calculated - room.area_sqm) / room.area_sqm

        if rel_diff > AREA_MISMATCH_TOLERANCE + FLOAT_EPSILON:
            confidence, gate_status, gate_reason, prefix = _scale_metadata(
                floor_plan.scale_status,
                ConfidenceLabel.MEDIUM,
            )
            pct = rel_diff * 100.0
            evidence = [
                EvidenceItem(
                    type=EvidenceType.VERIFIED,
                    source=f"floor_plan.rooms[{rid}]",
                    detail=(
                        f"length_m={room.length_m}, width_m={room.width_m}, "
                        f"area_sqm={room.area_sqm}"
                    ),
                ),
                EvidenceItem(
                    type=EvidenceType.DERIVED,
                    source="app.tools.geometry.check_room_areas",
                    detail=(
                        f"length_m * width_m = {calculated:.4g} sqm vs supplied "
                        f"area_sqm = {room.area_sqm:.4g} sqm "
                        f"(relative difference {pct:.2f}% > 5% tolerance)"
                    ),
                ),
                EvidenceItem(
                    type=EvidenceType.ASSUMPTION,
                    source="app.tools.geometry.check_room_areas",
                    detail=(
                        "Assumes rectangular room geometry (area = length_m * width_m) "
                        "with a 5% relative discrepancy tolerance."
                    ),
                ),
                *_scale_evidence_if_downgraded(floor_plan.scale_status),
            ]
            assumptions = [
                "Assumes rectangular room geometry (area = length_m * width_m).",
                "Uses a 5% relative tolerance to flag area discrepancies.",
            ]
            findings.append(
                Finding(
                    id=f"geometry_room_area_mismatch:{rid}",
                    title=f"Room area discrepancy in '{rname}' ({rid})",
                    description=(
                        f"{prefix}rectangular area calculated from length_m * width_m "
                        f"({calculated:.4g} sqm) differs from supplied area_sqm "
                        f"({room.area_sqm:.4g} sqm) by {pct:.2f}% in room '{rid}' ({rname}). "
                        "This is a discrepancy to confirm (for example, non-rectangular room "
                        "geometry or a measurement transcription issue), not proof of an error."
                    ),
                    category=FindingCategory.UNCERTAINTY,
                    severity=Severity.LOW,
                    design_consequence=(
                        f"{prefix}downstream area and furniture capacity checks for room "
                        f"'{rid}' may be inconsistent until the room shape or area is confirmed."
                    ),
                    recommended_action=(
                        f"Confirm the actual geometry and area of room '{rid}' ({rname}) "
                        "to reconcile supplied dimensions with area_sqm."
                    ),
                    confidence=confidence,
                    evidence=evidence,
                    assumptions=assumptions,
                    requires_approval=False,
                    gate_status=gate_status,
                    gate_reason=gate_reason,
                )
            )

    return GeometryCheckResult(
        findings=findings,
        missing_information=missing_information,
    )


def check_total_floor_area(floor_plan: FloorPlan) -> GeometryCheckResult:
    """Compare sum of room areas against floor_plan.total_area_sqm."""
    findings: list[Finding] = []
    missing_information: list[str] = []

    if floor_plan.total_area_sqm is None or floor_plan.total_area_sqm <= 0:
        missing_information.append(
            "Floor plan is missing total_area_sqm; total floor area check skipped."
        )
        return GeometryCheckResult(
            findings=findings,
            missing_information=missing_information,
        )

    total = floor_plan.total_area_sqm
    known_sum = 0.0
    supplied_room_sources: list[str] = []
    derived_room_sources: list[str] = []
    missing_area_rooms: list[str] = []

    for room in floor_plan.rooms:
        rid = room.id.strip()
        if room.area_sqm is not None and room.area_sqm > 0:
            known_sum += room.area_sqm
            supplied_room_sources.append(f"{rid}={room.area_sqm:.4g}")
        elif (
            room.length_m is not None
            and room.width_m is not None
            and room.length_m > 0
            and room.width_m > 0
        ):
            calc = room.length_m * room.width_m
            known_sum += calc
            derived_room_sources.append(
                f"{rid}={room.length_m}*{room.width_m}={calc:.4g}"
            )
        else:
            missing_area_rooms.append(rid)

    incomplete = bool(missing_area_rooms)
    if incomplete:
        missing_information.append(
            "Room areas are incomplete for total floor area comparison; "
            f"missing area_sqm and full dimensions for room(s): {', '.join(missing_area_rooms)}."
        )

    rel_diff = abs(known_sum - total) / total
    exceeds_tolerance = rel_diff > AREA_MISMATCH_TOLERANCE + FLOAT_EPSILON

    if incomplete:
        should_flag = known_sum > total and exceeds_tolerance
    else:
        should_flag = exceeds_tolerance

    if should_flag:
        used_rectangular = bool(derived_room_sources)
        sum_above_total = known_sum > total
        if used_rectangular or incomplete or not sum_above_total:
            base_confidence = ConfidenceLabel.MEDIUM
        else:
            base_confidence = ConfidenceLabel.HIGH

        confidence, gate_status, gate_reason, prefix = _scale_metadata(
            floor_plan.scale_status,
            base_confidence,
        )
        pct = rel_diff * 100.0

        room_parts: list[str] = []
        if supplied_room_sources:
            room_parts.append(f"supplied area_sqm ({', '.join(supplied_room_sources)})")
        if derived_room_sources:
            room_parts.append(
                f"calculated rectangular area ({', '.join(derived_room_sources)})"
            )

        evidence = [
            EvidenceItem(
                type=EvidenceType.VERIFIED,
                source="floor_plan.total_area_sqm",
                detail=f"total_area_sqm={total:.4g} sqm",
            ),
            EvidenceItem(
                type=EvidenceType.DERIVED,
                source="app.tools.geometry.check_total_floor_area",
                detail=(
                    f"Sum of available room areas ({'; '.join(room_parts)}) = "
                    f"{known_sum:.4g} sqm vs total_area_sqm = {total:.4g} sqm "
                    f"(relative difference {pct:.2f}% > 5% tolerance)"
                ),
            ),
            *_scale_evidence_if_downgraded(floor_plan.scale_status),
        ]

        assumptions: list[str] = []
        if used_rectangular:
            evidence.append(
                EvidenceItem(
                    type=EvidenceType.ASSUMPTION,
                    source="app.tools.geometry.check_total_floor_area",
                    detail=(
                        "Assumes rectangular geometry (length_m * width_m) for rooms "
                        "without a supplied area_sqm."
                    ),
                )
            )
            assumptions.append(
                "Assumes rectangular room geometry (length_m * width_m) where area_sqm is omitted."
            )
        if not sum_above_total:
            assumptions.append(
                "Wall thickness, unmodeled circulation, and unlisted spaces are not itemized in the floor plan."
            )

        if sum_above_total:
            scope_note = (
                "known room areas (even with some rooms missing areas)"
                if incomplete
                else "all listed rooms"
            )
            description = (
                f"{prefix}the sum of {scope_note} ({known_sum:.4g} sqm) exceeds "
                f"supplied total_area_sqm ({total:.4g} sqm) by {pct:.2f}%. "
                "This is a discrepancy to confirm, not proof of an error."
            )
            severity = Severity.MEDIUM
            design_consequence = (
                f"{prefix}total floor area and individual room areas are inconsistent, "
                "which may affect spatial budgeting or space-allocation checks."
            )
            recommended_action = (
                "Confirm total_area_sqm and individual room areas to resolve whether "
                "areas overlap, are misstated, or use different measurement boundaries."
            )
        else:
            description = (
                f"{prefix}the sum of all listed room areas ({known_sum:.4g} sqm) is "
                f"{pct:.2f}% below supplied total_area_sqm ({total:.4g} sqm). "
                "A room sum below total floor area may reflect walls, circulation, "
                "or unlisted spaces; this is a discrepancy to confirm rather than an error."
            )
            severity = Severity.LOW
            design_consequence = (
                f"{prefix}unaccounted floor area ({total - known_sum:.4g} sqm) may "
                "correspond to unmodeled walls, corridors, or unlisted rooms."
            )
            recommended_action = (
                "Confirm whether the difference between total_area_sqm and summed room "
                "areas is explained by wall thickness, circulation, or unlisted spaces."
            )

        findings.append(
            Finding(
                id="geometry_total_area_mismatch",
                title="Total floor area discrepancy",
                description=description,
                category=FindingCategory.UNCERTAINTY,
                severity=severity,
                design_consequence=design_consequence,
                recommended_action=recommended_action,
                confidence=confidence,
                evidence=evidence,
                assumptions=assumptions,
                requires_approval=False,
                gate_status=gate_status,
                gate_reason=gate_reason,
            )
        )

    return GeometryCheckResult(
        findings=findings,
        missing_information=missing_information,
    )


def check_furniture_fit(floor_plan: FloorPlan) -> GeometryCheckResult:
    """Check each furniture item's dimensions and footprint area against its assigned room."""
    findings: list[Finding] = []
    missing_information: list[str] = []

    if not floor_plan.furniture:
        return GeometryCheckResult(
            findings=findings,
            missing_information=missing_information,
        )

    rooms_by_id = {room.id.strip(): room for room in floor_plan.rooms}

    for idx, item in enumerate(floor_plan.furniture):
        rid = item.room_id.strip()
        fname = item.name.strip()
        room = rooms_by_id.get(rid)
        if room is None:
            continue
        rname = room.name.strip()

        if item.length_m is None and item.width_m is None:
            missing_information.append(
                f"Furniture[{idx}] '{fname}' in room '{rid}' is missing length_m and width_m."
            )
            continue

        if item.length_m is None or item.width_m is None:
            missing_dim = "length_m" if item.length_m is None else "width_m"
            missing_information.append(
                f"Furniture[{idx}] '{fname}' in room '{rid}' is missing {missing_dim}."
            )

        has_room_dims = (
            room.length_m is not None
            and room.width_m is not None
            and room.length_m > 0
            and room.width_m > 0
        )
        if not has_room_dims:
            missing_information.append(
                f"Room '{rid}' ({rname}) lacks both length_m and width_m for "
                f"furniture[{idx}] '{fname}' dimension fit check."
            )

        room_area: float | None = None
        room_area_from_dims = False
        if room.area_sqm is not None and room.area_sqm > 0:
            room_area = room.area_sqm
        elif has_room_dims:
            assert room.length_m is not None and room.width_m is not None
            room_area = room.length_m * room.width_m
            room_area_from_dims = True

        dim_exceeded = False
        dim_detail = ""
        if has_room_dims:
            assert room.length_m is not None and room.width_m is not None
            room_long = max(room.length_m, room.width_m)
            room_short = min(room.length_m, room.width_m)

            if (
                item.length_m is not None
                and item.width_m is not None
                and item.length_m > 0
                and item.width_m > 0
            ):
                furn_long = max(item.length_m, item.width_m)
                furn_short = min(item.length_m, item.width_m)
                if (
                    furn_long > room_long + FLOAT_EPSILON
                    or furn_short > room_short + FLOAT_EPSILON
                ):
                    dim_exceeded = True
                    dim_detail = (
                        f"Allowing 90-degree rotation, furniture sides "
                        f"({furn_long:.4g} m x {furn_short:.4g} m) exceed room sides "
                        f"({room_long:.4g} m x {room_short:.4g} m)."
                    )
            else:
                single_dim = (
                    item.length_m if item.length_m is not None else item.width_m
                )
                if single_dim is not None and single_dim > room_long + FLOAT_EPSILON:
                    dim_exceeded = True
                    dim_detail = (
                        f"Supplied furniture dimension ({single_dim:.4g} m) exceeds "
                        f"longer room side ({room_long:.4g} m)."
                    )

        area_exceeded = False
        area_detail = ""
        if (
            item.length_m is not None
            and item.width_m is not None
            and item.length_m > 0
            and item.width_m > 0
            and room_area is not None
        ):
            furn_area = item.length_m * item.width_m
            if furn_area > room_area + FLOAT_EPSILON:
                area_exceeded = True
                area_source_label = (
                    "calculated rectangular room area"
                    if room_area_from_dims
                    else "supplied room area_sqm"
                )
                area_detail = (
                    f"Furniture rectangular footprint ({item.length_m} * {item.width_m} = "
                    f"{furn_area:.4g} sqm) exceeds {area_source_label} ({room_area:.4g} sqm)."
                )

        if not (dim_exceeded or area_exceeded):
            continue

        confidence, gate_status, gate_reason, prefix = _scale_metadata(
            floor_plan.scale_status,
            ConfidenceLabel.MEDIUM,
        )

        evidence: list[EvidenceItem] = [
            EvidenceItem(
                type=EvidenceType.VERIFIED,
                source=f"floor_plan.furniture[{idx}]",
                detail=(
                    f"name='{fname}', room_id='{rid}', "
                    f"length_m={item.length_m}, width_m={item.width_m}"
                ),
            ),
            EvidenceItem(
                type=EvidenceType.VERIFIED,
                source=f"floor_plan.rooms[{rid}]",
                detail=(
                    f"name='{rname}', length_m={room.length_m}, "
                    f"width_m={room.width_m}, area_sqm={room.area_sqm}"
                ),
            ),
        ]

        issue_notes: list[str] = []
        if dim_exceeded:
            evidence.append(
                EvidenceItem(
                    type=EvidenceType.DERIVED,
                    source="app.tools.geometry.check_furniture_fit",
                    detail=dim_detail,
                )
            )
            issue_notes.append(dim_detail)
        if area_exceeded:
            evidence.append(
                EvidenceItem(
                    type=EvidenceType.DERIVED,
                    source="app.tools.geometry.check_furniture_fit",
                    detail=area_detail,
                )
            )
            issue_notes.append(area_detail)

        assumptions = [
            "Diagonal placement and non-rectangular room shape are not considered.",
            "Assumes rectangular furniture footprint.",
        ]
        if room_area_from_dims:
            assumptions.append(
                "Assumes rectangular room geometry (area = length_m * width_m)."
            )

        evidence.append(
            EvidenceItem(
                type=EvidenceType.ASSUMPTION,
                source="app.tools.geometry.check_furniture_fit",
                detail=" ".join(assumptions),
            )
        )
        evidence.extend(_scale_evidence_if_downgraded(floor_plan.scale_status))

        findings.append(
            Finding(
                id=f"geometry_furniture_fit:{idx}:{rid}",
                title=f"Furniture '{fname}' may not fit in room '{rname}' ({rid})",
                description=(
                    f"{prefix}furniture item '{fname}' (index {idx}) assigned to room "
                    f"'{rid}' ({rname}) exceeds available room geometry: "
                    f"{' '.join(issue_notes)} "
                    "Diagonal placement and irregular room shapes are not considered, "
                    "and physical circulation obstruction cannot be assessed without "
                    "placement coordinates."
                ),
                category=FindingCategory.CLEARANCE,
                severity=Severity.MEDIUM,
                design_consequence=(
                    f"{prefix}furniture item '{fname}' may not physically fit inside "
                    f"room '{rid}' as dimensioned."
                ),
                recommended_action=(
                    f"Verify the dimensions of '{fname}' and room '{rid}' ({rname}), "
                    "or select a smaller furniture item / reassign it to a larger room."
                ),
                confidence=confidence,
                evidence=evidence,
                assumptions=assumptions,
                requires_approval=False,
                gate_status=gate_status,
                gate_reason=gate_reason,
            )
        )

    return GeometryCheckResult(
        findings=findings,
        missing_information=missing_information,
    )


def check_door_widths(floor_plan: FloorPlan) -> GeometryCheckResult:
    """Flag doors narrower than the assumed 0.8 m reference threshold."""
    findings: list[Finding] = []
    missing_information: list[str] = []

    if not floor_plan.doors:
        return GeometryCheckResult(
            findings=findings,
            missing_information=missing_information,
        )

    for idx, door in enumerate(floor_plan.doors):
        ep1, ep2 = door.endpoints
        ep_label = f"{ep1} <-> {ep2}"

        if door.width_m is None:
            missing_information.append(
                f"Door[{idx}] ({ep_label}) is missing width_m."
            )
            continue

        if door.width_m <= 0:
            continue

        if door.width_m < MIN_DOOR_WIDTH_M - FLOAT_EPSILON:
            confidence, gate_status, gate_reason, prefix = _scale_metadata(
                floor_plan.scale_status,
                ConfidenceLabel.MEDIUM,
            )
            assumptions = [
                "Uses an assumed minimum reference door width of 0.8 m "
                "(project default assumption, not a building-code citation).",
                "Door swing direction and physical clearance are not inferred.",
            ]
            evidence = [
                EvidenceItem(
                    type=EvidenceType.VERIFIED,
                    source=f"floor_plan.doors[{idx}]",
                    detail=f"endpoints=({ep1}, {ep2}), width_m={door.width_m}",
                ),
                EvidenceItem(
                    type=EvidenceType.ASSUMPTION,
                    source="app.tools.geometry.check_door_widths",
                    detail=(
                        f"Door width ({door.width_m:.4g} m) compared against assumed "
                        f"reference minimum of {MIN_DOOR_WIDTH_M} m "
                        "(not a building-code citation)."
                    ),
                ),
                *_scale_evidence_if_downgraded(floor_plan.scale_status),
            ]
            findings.append(
                Finding(
                    id=f"geometry_narrow_door:{idx}",
                    title=f"Narrow door ({door.width_m:.4g} m) between {ep1} and {ep2}",
                    description=(
                        f"{prefix}door[{idx}] connecting '{ep1}' and '{ep2}' has a "
                        f"supplied width of {door.width_m:.4g} m, which is below the "
                        f"assumed reference threshold of {MIN_DOOR_WIDTH_M} m. "
                        "This threshold is a project assumption rather than a verified "
                        "building-code requirement, and door swing or physical clearance "
                        "is not inferred."
                    ),
                    category=FindingCategory.CIRCULATION,
                    severity=Severity.MEDIUM,
                    design_consequence=(
                        f"{prefix}a door narrower than {MIN_DOOR_WIDTH_M} m may restrict "
                        "passage or furniture movement depending on project accessibility "
                        "requirements."
                    ),
                    recommended_action=(
                        f"Confirm required door width between '{ep1}' and '{ep2}' against "
                        "project brief and applicable local accessibility standards."
                    ),
                    confidence=confidence,
                    evidence=evidence,
                    assumptions=assumptions,
                    requires_approval=False,
                    gate_status=gate_status,
                    gate_reason=gate_reason,
                )
            )

    return GeometryCheckResult(
        findings=findings,
        missing_information=missing_information,
    )


def check_missing_floor_plan_metadata(floor_plan: FloorPlan) -> GeometryCheckResult:
    """Report missing non-metric floor plan metadata (north_direction and unknown windows).

    Preserves the distinction between:
    - windows=None: window information is unknown (reported as missing).
    - windows=[]: explicitly no windows (NOT reported as missing).
    - populated list: window information provided (NOT reported as missing).
    """
    missing_information: list[str] = []

    if floor_plan.north_direction is None:
        missing_information.append(
            "Floor plan is missing north_direction; orientation is unknown."
        )

    for room in floor_plan.rooms:
        if room.windows is None:
            rid = room.id.strip()
            rname = room.name.strip()
            missing_information.append(
                f"Room '{rid}' ({rname}) has unknown window information (windows is None)."
            )

    return GeometryCheckResult(
        findings=[],
        missing_information=missing_information,
    )


def validate_floor_plan_geometry(floor_plan: FloorPlan | None) -> GeometryCheckResult:
    """Run all deterministic geometry checks in a fixed, reproducible order.

    When floor_plan is None, returns zero findings and one missing-information entry.
    """
    if floor_plan is None:
        return GeometryCheckResult(
            findings=[],
            missing_information=[
                "No floor plan provided; deterministic geometry checks were not run."
            ],
        )

    results = [
        check_room_areas(floor_plan),
        check_total_floor_area(floor_plan),
        check_furniture_fit(floor_plan),
        check_door_widths(floor_plan),
        check_missing_floor_plan_metadata(floor_plan),
    ]

    findings: list[Finding] = []
    missing_information: list[str] = []
    seen_missing: set[str] = set()

    for res in results:
        findings.extend(res.findings)
        for item in res.missing_information:
            if item not in seen_missing:
                seen_missing.add(item)
                missing_information.append(item)

    return GeometryCheckResult(
        findings=findings,
        missing_information=missing_information,
    )
