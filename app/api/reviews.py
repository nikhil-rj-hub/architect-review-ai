"""Review API endpoints."""

from __future__ import annotations

import logging
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.schemas_input import ReviewRequest
from app.db.persistence import create_review
from app.db.session import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/reviews", tags=["reviews"])


class ReviewCreateResponse(BaseModel):
    """Response schema for created architectural review."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: str
    created_at: datetime


@router.post(
    "",
    response_model=ReviewCreateResponse,
    status_code=status.HTTP_201_CREATED,
)
def submit_review(
    request: ReviewRequest,
    db: Session = Depends(get_db),
) -> ReviewCreateResponse:
    """Submit an architectural design review request.

    - Validates request using ``ReviewRequest``.
    - Creates review run record in ``pending`` status via ``create_review()``.
    - Returns HTTP 201 with run ID, status and UTC timestamp.
    """
    try:
        run = create_review(db, request)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database error creating review run: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service unavailable",
        ) from None
    except Exception as exc:
        db.rollback()
        logger.error("Unexpected error creating review run: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        ) from None

    # Ensure created_at is timezone-aware UTC (SQLite may store/return naive datetimes)
    created_at = run.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    else:
        created_at = created_at.astimezone(timezone.utc)

    return ReviewCreateResponse(
        run_id=run.id,
        status=run.status,
        created_at=created_at,
    )
