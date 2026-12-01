"""Tests for Milestone 2.2.1: Deterministic Geometry Tools (app/tools/geometry.py)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.schemas_input import Door, FloorPlan, Furniture, Room, ScaleStatus, Window
from app.core.schemas_result import (
    ConfidenceLabel,
    EvidenceType,
    FindingCategory,
    GateStatus,
    ReviewResult,
    Severity,
)
from app.tools.geometry import (
    check_door_widths,
    check_furniture_fit,
    check_missing_floor_plan_metadata,
    check_room_areas,
    check_total_floor_area,
    validate_floor_plan_geometry,
)


# ---------------------------------------------------------------------------
# 1. Room area consistency
# ---------------------------------------------------------------------------


def test_correct_room_area_passes():
    """Consistent room dimensions and area within 5% emit zero findings."""
    plan = FloorPlan(
        rooms=[
            Room(
                id="living",
                name="Living Room",
                length_m=5.0,
                width_m=4.0,
                area_sqm=20.0,
                windows=[Window(width_m=2.0)],
            ),
            Room(
                id="study",
                name="Study",
                length_m=3.0,
                width_m=3.0,
                area_sqm=9.3,  # ~3.23% difference, within 5%
                windows=[Window(width_m=1.2)],
            ),
        ],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_room_areas(plan)
    assert res.findings == []
    assert res.missing_information == []


def test_exact_5_percent_room_area_mismatch_passes():
    """Exactly 5% relative difference passes, including IEEE-754 float boundaries."""
    plan = FloorPlan(
        rooms=[
            # Exact 5% above: abs(10.5 - 10.0) / 10.0 == 0.05
            Room(id="r1", name="Room 1", length_m=3.5, width_m=3.0, area_sqm=10.0),
            # Floating-point boundary: abs(0.7 * 0.45 - 0.3) / 0.3 == 0.050000000000000044
            Room(id="r2", name="Room 2", length_m=0.7, width_m=0.45, area_sqm=0.3),
            # Exact 5% below: abs(0.95 - 1.0) / 1.0 == 0.050000000000000044
            Room(id="r3", name="Room 3", length_m=0.95, width_m=1.0, area_sqm=1.0),
        ],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_room_areas(plan)
    assert res.findings == []


def test_room_area_mismatch_emits_uncertainty_finding():
    """Room area differing by > 5% emits an uncertainty finding with rectangular assumption."""
    plan = FloorPlan(
        rooms=[
            Room(id="bed_1", name="Bedroom 1", length_m=5.0, width_m=4.0, area_sqm=16.0),
        ],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_room_areas(plan)
    assert len(res.findings) == 1
    f = res.findings[0]
    assert f.id == "geometry_room_area_mismatch:bed_1"
    assert f.category == FindingCategory.UNCERTAINTY
    assert f.severity in (Severity.LOW, Severity.MEDIUM)
    assert f.requires_approval is False
    assert f.confidence == ConfidenceLabel.MEDIUM
    assert f.gate_status == GateStatus.PASSED
    assert f.gate_reason is None
    assert any(ev.type == EvidenceType.VERIFIED for ev in f.evidence)
    assert any(ev.type == EvidenceType.DERIVED for ev in f.evidence)
    assert any(ev.type == EvidenceType.ASSUMPTION for ev in f.evidence)
    assert any("rectangular" in a.lower() for a in f.assumptions)
    assert "discrepancy to confirm" in f.description.lower()


def test_missing_room_dimensions_and_area_reported():
    """Missing room dimensions or area emit missing_information and no findings."""
    plan = FloorPlan(
        rooms=[
            Room(id="r1", name="Hall", length_m=4.0),  # missing width_m and area_sqm
            Room(id="r2", name="Closet", area_sqm=3.0),  # missing length_m and width_m
            Room(id="r3", name="Bath", length_m=2.0, width_m=2.0),  # missing area_sqm
        ],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_room_areas(plan)
    assert res.findings == []
    assert any("r1" in msg and "width_m" in msg for msg in res.missing_information)
    assert any("r1" in msg and "area_sqm" in msg for msg in res.missing_information)
    assert any("r2" in msg and "length_m" in msg and "width_m" in msg for msg in res.missing_information)
    assert any("r3" in msg and "area_sqm" in msg for msg in res.missing_information)


def test_zero_dimensions_rejected_by_existing_schemas_and_incomplete_safe():
    """Zero dimensions are rejected by Pydantic schemas; incomplete inputs do not raise."""
    with pytest.raises(ValidationError):
        Room(id="r0", name="Bad Room", length_m=0.0, width_m=3.0)
    with pytest.raises(ValidationError):
        Room(id="r0", name="Bad Room", area_sqm=0.0)
    with pytest.raises(ValidationError):
        FloorPlan(rooms=[Room(id="r1", name="R1")], total_area_sqm=0.0)
    with pytest.raises(ValidationError):
        Door(endpoints=("r1", "outside"), width_m=0.0)
    with pytest.raises(ValidationError):
        Furniture(room_id="r1", name="Desk", length_m=0.0, width_m=1.0)

    # Incomplete dimensions across all objects run without exception
    plan = FloorPlan(
        rooms=[Room(id="r1", name="R1")],
        doors=[Door(endpoints=("r1", "outside"))],
        furniture=[Furniture(room_id="r1", name="Table")],
    )
    res = validate_floor_plan_geometry(plan)
    assert res.findings == []
    assert len(res.missing_information) > 0


# ---------------------------------------------------------------------------
# 2. Total floor area consistency
# ---------------------------------------------------------------------------


def test_correct_total_floor_area_and_exact_5_percent_pass():
    """Total floor area within 5% or exactly at 5% passes without findings."""
    plan = FloorPlan(
        rooms=[
            Room(id="r1", name="Living", area_sqm=21.0),
            Room(id="r2", name="Bedroom", length_m=5.0, width_m=4.2),  # 21.0 calc
        ],
        total_area_sqm=40.0,  # sum=42.0, abs(42-40)/40 == 0.05 -> passes
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_total_floor_area(plan)
    assert res.findings == []
    assert res.missing_information == []


def test_total_floor_area_mismatch_both_directions_when_complete():
    """When all rooms have areas, flag >5% above and >5% below with nuanced wording."""
    # Above total using directly supplied area_sqm
    plan_above = FloorPlan(
        rooms=[
            Room(id="r1", name="Living", area_sqm=30.0),
            Room(id="r2", name="Bedroom", area_sqm=25.0),
        ],
        total_area_sqm=50.0,  # sum=55.0 (+10%)
        scale_status=ScaleStatus.RELIABLE,
    )
    res_above = check_total_floor_area(plan_above)
    assert len(res_above.findings) == 1
    f_above = res_above.findings[0]
    assert f_above.id == "geometry_total_area_mismatch"
    assert f_above.category == FindingCategory.UNCERTAINTY
    assert f_above.severity == Severity.MEDIUM
    assert f_above.requires_approval is False
    assert f_above.confidence == ConfidenceLabel.HIGH

    # Below total: should note walls/unlisted spaces rather than calling it an automatic error
    plan_below = FloorPlan(
        rooms=[
            Room(id="r1", name="Living", area_sqm=20.0),
            Room(id="r2", name="Bedroom", length_m=4.0, width_m=5.0),  # 20.0 calc -> rectangular assumption
        ],
        total_area_sqm=50.0,  # sum=40.0 (-20%)
        scale_status=ScaleStatus.RELIABLE,
    )
    res_below = check_total_floor_area(plan_below)
    assert len(res_below.findings) == 1
    f_below = res_below.findings[0]
    assert f_below.id == "geometry_total_area_mismatch"
    assert f_below.category == FindingCategory.UNCERTAINTY
    assert f_below.severity == Severity.LOW
    assert f_below.confidence == ConfidenceLabel.MEDIUM
    assert "walls" in f_below.description.lower() or "unlisted" in f_below.description.lower()
    assert any("rectangular" in a.lower() for a in f_below.assumptions)


def test_missing_total_floor_area_reported():
    """Missing total_area_sqm produces missing_information and no finding."""
    plan = FloorPlan(
        rooms=[Room(id="r1", name="Living", area_sqm=25.0)],
        total_area_sqm=None,
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_total_floor_area(plan)
    assert res.findings == []
    assert len(res.missing_information) == 1
    assert "total_area_sqm" in res.missing_information[0]


def test_incomplete_room_areas_only_flags_when_known_sum_exceeds_total_by_over_5_percent():
    """Incomplete room areas report missing info and only flag if known sum > 1.05 * total."""
    # Known sum below total -> missing info only, NO finding
    plan_under = FloorPlan(
        rooms=[
            Room(id="r1", name="Living", area_sqm=20.0),
            Room(id="r2", name="Bedroom"),  # no area or dimensions
        ],
        total_area_sqm=50.0,
        scale_status=ScaleStatus.RELIABLE,
    )
    res_under = check_total_floor_area(plan_under)
    assert res_under.findings == []
    assert any("r2" in msg for msg in res_under.missing_information)

    # Known sum already > 5% above total -> BOTH missing info AND finding
    plan_over = FloorPlan(
        rooms=[
            Room(id="r1", name="Living", area_sqm=60.0),
            Room(id="r2", name="Bedroom"),  # missing
        ],
        total_area_sqm=50.0,  # known sum 60 > 52.5
        scale_status=ScaleStatus.RELIABLE,
    )
    res_over = check_total_floor_area(plan_over)
    assert len(res_over.findings) == 1
    assert res_over.findings[0].id == "geometry_total_area_mismatch"
    assert res_over.findings[0].confidence == ConfidenceLabel.MEDIUM
    assert any("r2" in msg for msg in res_over.missing_information)


# ---------------------------------------------------------------------------
# 3. Furniture dimension and area checks
# ---------------------------------------------------------------------------


def test_rotated_furniture_that_fits_and_equal_dimensions_pass():
    """Rotated furniture fitting within room sides and equal dimensions produce no findings."""
    plan = FloorPlan(
        rooms=[
            Room(id="living", name="Living", length_m=3.0, width_m=5.0, area_sqm=15.0),
        ],
        furniture=[
            # Rotated relative to room length/width: 4.5 x 2.5 fits in 5.0 x 3.0
            Furniture(room_id="living", name="Dining Table", length_m=4.5, width_m=2.5),
            # Exact equal dimensions: 5.0 x 3.0 does not exceed 5.0 x 3.0
            Furniture(room_id="living", name="Rug", length_m=5.0, width_m=3.0),
        ],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_furniture_fit(plan)
    assert res.findings == []
    assert res.missing_information == []


def test_furniture_larger_than_room_dimensions_and_single_dim_rule():
    """Furniture exceeding rotated sides or single dim exceeding longer room side is flagged."""
    plan = FloorPlan(
        rooms=[
            Room(id="r1", name="Office", length_m=3.0, width_m=4.0, area_sqm=12.0),
        ],
        furniture=[
            # Exceeds short side even when rotated (3.5 x 3.5 > 4.0 x 3.0) AND area 12.25 > 12.0
            # Must emit AT MOST ONE finding combining both dimension and area evidence.
            Furniture(room_id="r1", name="Conference Table", length_m=3.5, width_m=3.5),
            # Single dimension <= longer room side (3.5 <= 4.0) -> NOT flagged, reports missing width_m
            Furniture(room_id="r1", name="Bookshelf", length_m=3.5, width_m=None),
            # Single dimension > longer room side (4.5 > 4.0) -> FLAGGED + reports missing length_m
            Furniture(room_id="r1", name="Long Counter", length_m=None, width_m=4.5),
        ],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_furniture_fit(plan)
    assert len(res.findings) == 2

    f0 = res.findings[0]
    assert f0.id == "geometry_furniture_fit:0:r1"
    assert f0.category == FindingCategory.CLEARANCE
    assert f0.requires_approval is False
    assert f0.confidence == ConfidenceLabel.MEDIUM
    derived_details = " ".join(ev.detail for ev in f0.evidence if ev.type == EvidenceType.DERIVED)
    assert "rotation" in derived_details.lower()
    assert "footprint" in derived_details.lower()
    assert any("diagonal" in a.lower() for a in f0.assumptions)

    f2 = res.findings[1]
    assert f2.id == "geometry_furniture_fit:2:r1"
    assert f2.category == FindingCategory.CLEARANCE

    # Missing dimensions reported for items 1 and 2
    assert any("Bookshelf" in m and "width_m" in m for m in res.missing_information)
    assert any("Long Counter" in m and "length_m" in m for m in res.missing_information)


def test_furniture_exceeding_room_area_when_room_dims_missing():
    """When room lacks length/width, report missing info and still flag if furniture area > area_sqm."""
    plan = FloorPlan(
        rooms=[
            Room(id="nook", name="Nook", area_sqm=4.0),  # no length_m / width_m
        ],
        furniture=[
            Furniture(room_id="nook", name="Oversized Bed", length_m=2.5, width_m=2.0),  # 5.0 > 4.0
        ],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_furniture_fit(plan)
    assert len(res.findings) == 1
    assert res.findings[0].id == "geometry_furniture_fit:0:nook"
    assert res.findings[0].category == FindingCategory.CLEARANCE
    assert any("lacks both length_m and width_m" in m for m in res.missing_information)


def test_missing_furniture_dimensions_reported():
    """Furniture with no dimensions reports missing info and emits no finding."""
    plan = FloorPlan(
        rooms=[Room(id="r1", name="Living", length_m=5.0, width_m=4.0)],
        furniture=[Furniture(room_id="r1", name="Armchair")],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_furniture_fit(plan)
    assert res.findings == []
    assert any("Armchair" in m and "length_m and width_m" in m for m in res.missing_information)


def test_unique_ids_for_identically_named_furniture():
    """Two identically named oversized items in the same room receive distinct deterministic IDs."""
    plan = FloorPlan(
        rooms=[Room(id="r1", name="Studio", length_m=3.0, width_m=3.0, area_sqm=9.0)],
        furniture=[
            Furniture(room_id="r1", name="Wardrobe", length_m=3.5, width_m=1.0),
            Furniture(room_id="r1", name="Wardrobe", length_m=3.5, width_m=1.0),
        ],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_furniture_fit(plan)
    assert len(res.findings) == 2
    assert res.findings[0].id == "geometry_furniture_fit:0:r1"
    assert res.findings[1].id == "geometry_furniture_fit:1:r1"
    assert res.findings[0].id != res.findings[1].id


# ---------------------------------------------------------------------------
# 4. Door-width checks
# ---------------------------------------------------------------------------


def test_narrow_door_threshold_and_exact_0_8m_boundary():
    """Door < 0.8 m is flagged as circulation with assumption; exactly 0.8 m passes."""
    plan = FloorPlan(
        rooms=[
            Room(id="r1", name="Hall"),
            Room(id="r2", name="Bath"),
        ],
        doors=[
            Door(endpoints=("r1", "outside"), width_m=0.8),   # exact boundary -> passes
            Door(endpoints=("r1", "r2"), width_m=0.75),       # narrow -> flagged
            Door(endpoints=("r2", "outside"), width_m=0.9),   # wider -> passes
        ],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_door_widths(plan)
    assert len(res.findings) == 1
    f = res.findings[0]
    assert f.id == "geometry_narrow_door:1"
    assert f.category == FindingCategory.CIRCULATION
    assert f.severity in (Severity.LOW, Severity.MEDIUM)
    assert f.requires_approval is False
    assert f.confidence == ConfidenceLabel.MEDIUM
    assert f.gate_status == GateStatus.PASSED
    assert any(ev.type == EvidenceType.ASSUMPTION for ev in f.evidence)
    assert any("0.8" in a for a in f.assumptions)


def test_missing_door_width_reported():
    """Door with width_m=None reports missing info and emits no finding."""
    plan = FloorPlan(
        rooms=[Room(id="r1", name="Entry")],
        doors=[Door(endpoints=("r1", "outside"), width_m=None)],
        scale_status=ScaleStatus.RELIABLE,
    )

    res = check_door_widths(plan)
    assert res.findings == []
    assert len(res.missing_information) == 1
    assert "width_m" in res.missing_information[0]


# ---------------------------------------------------------------------------
# 5. Missing metadata: north_direction, windows=None vs windows=[], no floor plan
# ---------------------------------------------------------------------------


def test_missing_north_direction_and_windows_distinction():
    """north_direction=None and windows=None are reported; windows=[] and populated are not."""
    plan = FloorPlan(
        rooms=[
            Room(id="r_unknown", name="Unknown Win", windows=None),
            Room(id="r_none", name="Windowless", windows=[]),
            Room(id="r_has", name="Bright Room", windows=[Window(width_m=1.5)]),
        ],
        north_direction=None,
    )

    res = check_missing_floor_plan_metadata(plan)
    assert res.findings == []
    assert any("north_direction" in m for m in res.missing_information)
    assert any("r_unknown" in m for m in res.missing_information)
    assert not any("r_none" in m for m in res.missing_information)
    assert not any("r_has" in m for m in res.missing_information)

    # When north_direction is provided, it is not reported as missing
    plan_with_north = FloorPlan(
        rooms=[Room(id="r_none", name="Windowless", windows=[])],
        north_direction=0.0,
    )
    res_with_north = check_missing_floor_plan_metadata(plan_with_north)
    assert res_with_north.missing_information == []


def test_no_floor_plan_returns_zero_findings_and_one_missing_entry():
    """validate_floor_plan_geometry(None) returns zero findings and exactly one missing entry."""
    res = validate_floor_plan_geometry(None)
    assert res.findings == []
    assert len(res.missing_information) == 1
    assert "floor plan" in res.missing_information[0].lower()


# ---------------------------------------------------------------------------
# 6. Scale reliability & confidence handling + stability / schema validity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale_status", [ScaleStatus.UNRELIABLE, ScaleStatus.UNKNOWN])
def test_unreliable_or_unknown_scale_downgrades_all_metric_findings(scale_status: ScaleStatus):
    """Metric findings under unreliable/unknown scale use LOW confidence, DOWNGRADED gate, reason, and conditional wording."""
    plan = FloorPlan(
        rooms=[
            Room(id="r1", name="Living", length_m=5.0, width_m=4.0, area_sqm=15.0, windows=[]),
            Room(id="r2", name="Bedroom", length_m=3.0, width_m=3.0, area_sqm=9.0, windows=[]),
        ],
        total_area_sqm=20.0,  # sum=24.0 > 20.0 by 20%
        north_direction=90.0,
        scale_status=scale_status,
        doors=[Door(endpoints=("r1", "r2"), width_m=0.7)],
        furniture=[Furniture(room_id="r2", name="King Bed", length_m=3.5, width_m=2.0)],
    )

    res = validate_floor_plan_geometry(plan)
    assert len(res.findings) == 4  # room area, total area, furniture, narrow door

    for finding in res.findings:
        assert finding.confidence == ConfidenceLabel.LOW
        assert finding.gate_status == GateStatus.DOWNGRADED
        assert finding.gate_reason is not None and scale_status.value in finding.gate_reason
        assert finding.requires_approval is False
        assert finding.description.lower().startswith("if the supplied dimensions are accurate")


def test_stable_deterministic_output_order_and_review_result_compatibility():
    """Running validation twice yields identical outputs and valid ReviewResult findings."""
    plan = FloorPlan(
        rooms=[
            Room(id="r_a", name="Room A", length_m=5.0, width_m=4.0, area_sqm=15.0, windows=None),
            Room(id="r_b", name="Room B", length_m=4.0, width_m=4.0, area_sqm=10.0, windows=[]),
        ],
        total_area_sqm=18.0,
        scale_status=ScaleStatus.RELIABLE,
        doors=[
            Door(endpoints=("r_a", "outside"), width_m=0.7),
            Door(endpoints=("r_a", "r_b"), width_m=0.65),
        ],
        furniture=[
            Furniture(room_id="r_a", name="Sofa", length_m=6.0, width_m=1.0),
            Furniture(room_id="r_b", name="Table", length_m=5.0, width_m=1.0),
        ],
    )

    res1 = validate_floor_plan_geometry(plan)
    res2 = validate_floor_plan_geometry(plan)

    assert [f.model_dump() for f in res1.findings] == [f.model_dump() for f in res2.findings]
    assert res1.missing_information == res2.missing_information

    # Preserves input order within each check and produces unique IDs
    expected_ids = [
        "geometry_room_area_mismatch:r_a",
        "geometry_room_area_mismatch:r_b",
        "geometry_total_area_mismatch",
        "geometry_furniture_fit:0:r_a",
        "geometry_furniture_fit:1:r_b",
        "geometry_narrow_door:0",
        "geometry_narrow_door:1",
    ]
    assert [f.id for f in res1.findings] == expected_ids

    # Compatible with existing ReviewResult Pydantic schema (including unique finding ID check)
    review_result = ReviewResult(
        findings=res1.findings,
        missing_information=res1.missing_information,
    )
    assert len(review_result.findings) == len(expected_ids)
