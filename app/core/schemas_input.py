"""Input data schemas for architectural design reviews.

All models enforce strict validation:
- Unknown fields are forbidden at every level (`extra='forbid'`).
- Text lengths are capped (brief <= 10,000, others <= 1,000 chars).
- Lists are capped at 100 items.
- Measurements must be positive numbers.
- Room references must exist and 'outside' is a reserved ID.
"""

from __future__ import annotations

from enum import Enum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


class StrictBaseModel(BaseModel):
    """Base model that forbids unexpected fields across all inputs."""

    model_config = ConfigDict(extra="forbid")


# Common text field types with bounds
BriefText = Annotated[str, StringConstraints(min_length=1, max_length=10000)]
ShortText = Annotated[str, StringConstraints(min_length=1, max_length=1000)]
OptionalShortText = Annotated[str, StringConstraints(max_length=1000)]


class ScaleStatus(str, Enum):
    RELIABLE = "reliable"
    UNRELIABLE = "unreliable"
    UNKNOWN = "unknown"


class Window(StrictBaseModel):
    """Window specification."""

    width_m: Annotated[float, Field(gt=0)] | None = None
    description: OptionalShortText | None = None


class Room(StrictBaseModel):
    """Room specification in a floor plan."""

    id: ShortText
    name: ShortText
    length_m: Annotated[float, Field(gt=0)] | None = None
    width_m: Annotated[float, Field(gt=0)] | None = None
    area_sqm: Annotated[float, Field(gt=0)] | None = None
    description: OptionalShortText | None = None
    # null means unknown; [] means explicitly no windows; list of windows otherwise
    windows: Annotated[list[Window], Field(max_length=100)] | None = None

    @model_validator(mode="after")
    def validate_id_and_name(self) -> Room:
        cleaned_id = self.id.strip()
        if not cleaned_id:
            raise ValueError("Room ID cannot be blank or whitespace-only.")
        if cleaned_id.lower() == "outside":
            raise ValueError("The room ID 'outside' is reserved.")
        if not self.name.strip():
            raise ValueError("Room name cannot be blank or whitespace-only.")
        return self


class Door(StrictBaseModel):
    """Door connecting exactly two endpoints (room IDs or 'outside')."""

    endpoints: tuple[ShortText, ShortText]
    width_m: Annotated[float, Field(gt=0)] | None = None

    @model_validator(mode="after")
    def validate_endpoints(self) -> Door:
        ep1 = self.endpoints[0].strip()
        ep2 = self.endpoints[1].strip()
        if not ep1 or not ep2:
            raise ValueError("Door endpoints cannot be empty or whitespace-only.")

        # Normalize endpoints case-insensitively if 'outside'
        norm1 = "outside" if ep1.lower() == "outside" else ep1
        norm2 = "outside" if ep2.lower() == "outside" else ep2

        if norm1 == norm2:
            raise ValueError("Door must connect two different endpoints.")
        self.endpoints = (norm1, norm2)
        return self


class Furniture(StrictBaseModel):
    """Furniture item in a room."""

    room_id: ShortText
    name: ShortText
    length_m: Annotated[float, Field(gt=0)] | None = None
    width_m: Annotated[float, Field(gt=0)] | None = None

    @model_validator(mode="after")
    def validate_name(self) -> Furniture:
        if not self.name.strip():
            raise ValueError("Furniture name cannot be blank or whitespace-only.")
        return self


class FloorPlan(StrictBaseModel):
    """Floor plan with rooms, doors, and furniture."""

    rooms: Annotated[list[Room], Field(min_length=1, max_length=100)]
    total_area_sqm: Annotated[float, Field(gt=0)] | None = None
    north_direction: Annotated[float, Field(ge=0, lt=360)] | None = None
    scale_status: ScaleStatus = ScaleStatus.UNKNOWN
    doors: Annotated[list[Door], Field(max_length=100)] | None = None
    furniture: Annotated[list[Furniture], Field(max_length=100)] | None = None

    @model_validator(mode="after")
    def validate_room_references_and_uniqueness(self) -> FloorPlan:
        room_ids: set[str] = set()
        for r in self.rooms:
            rid = r.id.strip()
            if rid in room_ids:
                raise ValueError(f"Duplicate room ID: '{rid}'")
            room_ids.add(rid)

        valid_endpoints = room_ids | {"outside"}

        if self.doors:
            for i, door in enumerate(self.doors):
                for ep in door.endpoints:
                    norm_ep = "outside" if ep.strip().lower() == "outside" else ep.strip()
                    if norm_ep not in valid_endpoints:
                        raise ValueError(
                            f"Door {i} references unknown endpoint '{ep}'."
                        )

        if self.furniture:
            for i, item in enumerate(self.furniture):
                if item.room_id.strip() not in room_ids:
                    raise ValueError(
                        f"Furniture {i} references unknown room_id '{item.room_id}'."
                    )

        return self


class ReviewRequest(StrictBaseModel):
    """Architectural review submission request."""

    brief: BriefText
    constraints: Annotated[list[ShortText], Field(max_length=100)] | None = None
    floor_plan: FloorPlan | None = None

    @model_validator(mode="after")
    def validate_brief_not_blank(self) -> ReviewRequest:
        if not self.brief.strip():
            raise ValueError("Brief cannot be blank or whitespace-only.")
        return self
