# Sample Fixtures

## `rkitect_92sqm_challenge.json`

This file is an **original synthetic test fixture** created specifically for the RKITECT.AI Agentic Design Review Challenge demonstration scenario. It is **not** derived from a real architectural drawing or client project.

### 1. Facts Supplied by the Assignment
- Exact client brief requiring a compact two-bedroom apartment for a couple who work from home and occasionally host parents, an open-feeling living room, a kitchen that is visually connected but not fully exposed, a private primary bedroom, maximised storage, and non-narrow circulation.
- Approximate apartment area of **92 sq m** (`total_area_sqm: 92.0`).
- **North direction** is not supplied.
- One room is ambiguously labelled **`Bedroom 2 / Study`**.
- Requests for both an **eight-seat dining table** and an **open-feeling living room**.
- Drawing scale may be missing or unreliable (`scale_status: "unreliable"`).
- No information is supplied about window sill heights or neighbouring buildings.

### 2. Synthetic Layout Assumptions (Not Client-Provided Facts)
The following elements were introduced solely to construct a valid, non-trivial sample room connectivity graph matching `FloorPlan` schema rules:
- **Hallway (`entry_hall`):** Added as a central circulation spine connecting the entry (`outside`) to the living zone, bedrooms, main bathroom, and storage.
- **Primary ensuite (`ensuite_bath`) and storage closet (`storage_utility`):** Added as discrete rooms representing the private primary-suite bath and storage zones implied by the brief.
- **Room door connections (`doors`):** Synthetic adjacency edges (`outside -> entry_hall`, `entry_hall -> living_dining/primary_bedroom/bedroom_2_study/bathroom_main/storage_utility`, `living_dining -> kitchen`, `primary_bedroom -> ensuite_bath`) without door widths.
- **Furniture items (`furniture`):** Qualitative placeholder items (`Eight-seat dining table`, `Living room sofa seating`, `Work-from-home dual desk setup`, `Guest bed / fold-out sleeping furniture`, `Primary bed`) without dimensions or coordinates.

### 3. Information Deliberately Left Unknown
- **Window presence, locations, counts, dimensions, and sill heights:** `windows` is omitted (`null`) on every room because the assignment does not establish window locations or presence.
- **`north_direction`:** Omitted (`null`).
- **All room, door, and furniture dimensions:** `length_m`, `width_m`, and individual room `area_sqm` are omitted because `scale_status` is `"unreliable"`.
- **Spatial coordinates and site context:** Room geometry coordinates, furniture placement positions, wall/facade orientations, and neighbouring-building/overshadowing details are omitted.
- **Resolved primary use of `Bedroom 2 / Study`:** Preserved as an unresolved dual-use ambiguity.
