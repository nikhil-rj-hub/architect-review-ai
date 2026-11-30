"""Review API endpoints."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from enum import Enum

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import Decision, DecisionAction, GateStatus, ReviewResult
from app.db.persistence import create_review, get_review
from app.db.session import get_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/reviews", tags=["reviews"])


class ReviewCreateResponse(BaseModel):
    """Response schema for created architectural review."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: str
    created_at: datetime


class ApprovalState(str, Enum):
    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class ApprovalStatus(BaseModel):
    """Approval state derived from decisions for a finding requiring human review."""

    model_config = ConfigDict(extra="forbid")

    finding_id: str
    state: ApprovalState


class ReviewGetResponse(BaseModel):
    """Response schema for retrieving an architectural review."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: str
    request: dict
    result: dict | None
    events: list[dict]
    decisions: list[dict]
    approvals: list[ApprovalStatus]
    created_at: datetime
    updated_at: datetime


def _derive_approvals(result_json: dict | None, decisions_json: list[dict] | None) -> list[ApprovalStatus]:
    """Derive approval states from result findings and stored decisions.

    Returns one ApprovalStatus per finding that:
    - has requires_approval=True
    - has gate_status != BLOCKED

    State is determined by existing decisions; findings with no decision are PENDING.
    Returns empty list when result_json is None.
    """
    if not result_json:
        return []
    result = ReviewResult.model_validate(result_json)
    decisions = [Decision.model_validate(d) for d in (decisions_json or [])]
    decided: dict[str, DecisionAction] = {d.finding_id.strip(): d.action for d in decisions}
    approvals: list[ApprovalStatus] = []
    for f in result.findings:
        if f.requires_approval and f.gate_status != GateStatus.BLOCKED:
            fid = f.id.strip()
            if fid in decided:
                state = (
                    ApprovalState.ACCEPTED
                    if decided[fid] == DecisionAction.ACCEPT
                    else ApprovalState.REJECTED
                )
            else:
                state = ApprovalState.PENDING
            approvals.append(ApprovalStatus(finding_id=fid, state=state))
    return approvals


def _ensure_utc(dt: datetime) -> datetime:
    """Return timezone-aware UTC datetime; attach UTC if naive (SQLite behaviour)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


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

    return ReviewCreateResponse(
        run_id=run.id,
        status=run.status,
        created_at=_ensure_utc(run.created_at),
    )


@router.get(
    "/{run_id}",
    response_model=ReviewGetResponse,
    status_code=status.HTTP_200_OK,
)
def get_review_endpoint(
    run_id: str,
    db: Session = Depends(get_db),
) -> ReviewGetResponse:
    """Retrieve an architectural design review by ID.

    - Returns 200 with full review data when found.
    - Returns 404 when run_id is unknown.
    - Returns 503 on database connectivity failure.
    - Returns 500 on stored data validation failure (malformed JSON).
    """
    try:
        run = get_review(db, run_id)
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database error retrieving review run: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service unavailable",
        ) from None
    except ValueError as exc:
        logger.error("Stored data validation error for review run: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        ) from None
    except Exception as exc:
        logger.error("Unexpected error retrieving review run: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        ) from None

    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Review not found")

    approvals = _derive_approvals(run.result_json, run.decisions_json)

    return ReviewGetResponse(
        run_id=run.id,
        status=run.status,
        request=run.request_json,
        result=run.result_json,
        events=run.events_json or [],
        decisions=run.decisions_json or [],
        approvals=approvals,
        created_at=_ensure_utc(run.created_at),
        updated_at=_ensure_utc(run.updated_at),
    )
