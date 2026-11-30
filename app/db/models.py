"""SQLAlchemy database model for review runs.

Single table: ReviewRun
- id: UUID string (primary key)
- status: string (pending, running, awaiting_approval, completed, failed)
- request_json: JSON dictionary
- result_json: JSON dictionary, nullable
- events_json: JSON list
- decisions_json: JSON list
- created_at: UTC timestamp
- updated_at: UTC timestamp
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum

from sqlalchemy import Column, DateTime, JSON, String
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class ReviewStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ReviewRun(Base):
    """Database table representing an architectural design review run."""

    __tablename__ = "review_runs"

    id = Column(String(36), primary_key=True)
    status = Column(String(32), nullable=False, default=ReviewStatus.PENDING.value)
    request_json = Column(JSON, nullable=False)
    result_json = Column(JSON, nullable=True)
    events_json = Column(JSON, nullable=False, default=list)
    decisions_json = Column(JSON, nullable=False, default=list)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at = Column(
        DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now
    )
