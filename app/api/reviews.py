"""Review API endpoints."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from enum import Enum

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.auth import require_api_key
from app.core.runner import (
    ReviewRunner,
    fail_pending_run_if_still_pending,
    get_review_runner,
)
from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import Decision, DecisionAction, GateStatus, ReviewResult, ShortText
from app.db.models import ReviewRun
from app.db.persistence import (
    DecisionNotAllowed,
    DuplicateDecision,
    FindingNotFound,
    InvalidReviewState,
    ReviewNotFound,
    append_decision,
    create_review,
    get_review,
)
from app.db.session import get_db

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/v1/reviews",
    tags=["reviews"],
    dependencies=[Depends(require_api_key)],
)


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


class DecisionCreateRequest(BaseModel):
    """Request schema for recording a human decision on a finding."""

    model_config = ConfigDict(extra="forbid")

    finding_id: ShortText
    action: DecisionAction
    reviewer: ShortText
    note: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def validate_and_normalize(self) -> DecisionCreateRequest:
        if not self.finding_id.strip():
            raise ValueError("finding_id cannot be blank or whitespace-only.")
        if not self.reviewer.strip():
            raise ValueError("reviewer cannot be blank or whitespace-only.")
        if self.note is not None:
            stripped = self.note.strip()
            self.note = stripped if stripped else None
        return self


class ReviewDecisionResponse(BaseModel):
    """Response schema for a recorded human decision."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: str
    decision: Decision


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
async def submit_review(
    request: ReviewRequest,
    db: Session = Depends(get_db),
    runner: ReviewRunner = Depends(get_review_runner),
) -> ReviewCreateResponse:
    """Submit an architectural design review request.

    - Validates request using ``ReviewRequest``.
    - Creates review run record in ``pending`` status via ``create_review()``.
    - Schedules asynchronous pipeline execution via the in-process runner.
    - Returns HTTP 201 immediately with run ID, ``pending`` status, and UTC timestamp.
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

    # Capture scalar attributes immediately after creation so later db.expire_all()
    # or db.rollback() calls cannot trigger unprotected lazy ORM reads.
    run_id = run.id
    created_at = _ensure_utc(run.created_at)
    latest_status = run.status
    try:
        runner.enqueue(run_id)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        err_type = type(exc).__name__
        logger.error(
            "Failed to enqueue review run '%s': %s",
            run_id,
            err_type,
        )
        updated = fail_pending_run_if_still_pending(
            db,
            run_id,
            error_code=err_type,
            message="Failed to schedule review execution.",
        )
        if updated is not None:
            try:
                latest_status = updated.status
            except Exception:
                try:
                    db.rollback()
                except Exception:
                    pass
        else:
            try:
                refreshed = db.query(ReviewRun).filter(ReviewRun.id == run_id).first()
                if refreshed is not None:
                    latest_status = refreshed.status
            except Exception:
                try:
                    db.rollback()
                except Exception:
                    pass

    return ReviewCreateResponse(
        run_id=run_id,
        status=latest_status,
        created_at=created_at,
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


@router.post(
    "/{run_id}/decisions",
    response_model=ReviewDecisionResponse,
    status_code=status.HTTP_200_OK,
)
def record_decision_endpoint(
    run_id: str,
    request: DecisionCreateRequest,
    db: Session = Depends(get_db),
) -> ReviewDecisionResponse:
    """Record a human decision on a finding requiring approval.

    - Validates request using ``DecisionCreateRequest`` (extra fields forbidden).
    - Constructs internal ``Decision`` model with server-generated UTC timestamp.
    - Persists decision and auto-completes run if all required decisions are satisfied.
    - Returns updated review status and recorded decision.
    """
    decision = Decision(
        finding_id=request.finding_id.strip(),
        action=request.action,
        reviewer=request.reviewer.strip(),
        note=request.note,
        timestamp=datetime.now(timezone.utc),
    )

    try:
        run = append_decision(db, run_id, decision)
    except ReviewNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Review not found",
        )
    except FindingNotFound:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Finding not found",
        )
    except InvalidReviewState:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Review is not awaiting approval",
        )
    except DecisionNotAllowed:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Decision not allowed for this finding",
        )
    except DuplicateDecision:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Decision already recorded for this finding",
        )
    except SQLAlchemyError as exc:
        db.rollback()
        logger.error("Database error recording decision: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service unavailable",
        ) from None
    except Exception as exc:
        db.rollback()
        logger.error("Unexpected error recording decision: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        ) from None

    recorded_decision = Decision.model_validate(run.decisions_json[-1])
    recorded_decision.timestamp = _ensure_utc(recorded_decision.timestamp)

    return ReviewDecisionResponse(
        run_id=run.id,
        status=run.status,
        decision=recorded_decision,
    )
