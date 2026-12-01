"""Persistence functions and business rules for ReviewRun.

Rules enforced:
- Shared threading.Lock around every read-modify-write, held through commit.
- Records are read fresh inside the lock.
- New reviews start as 'pending'.
- Allowed status transitions:
    pending -> running or failed
    running -> awaiting_approval, completed, or failed
    awaiting_approval -> completed or failed
- A decision is required for each finding that has requires_approval=True and gate_status != 'blocked'.
- 'completed' is rejected while any required decision is missing.
- 'awaiting_approval' is rejected if no required decision is pending.
- Transition to 'failed' is always permitted from pending, running, or awaiting_approval
  even if stored result/decision JSON is malformed, preserving existing data.
- Results can only be saved while status is 'running'.
- Appending never erases earlier events or decisions.
- Marking a run 'failed' preserves its results and events.
- Decisions are accepted only if the run is awaiting_approval, the finding exists,
  requires approval, and has no existing decision.
- Saving the last required decision automatically marks the run 'completed' in the same transaction.
- get_review validates stored JSON through Pydantic schemas.
- append_event validates existing events through Pydantic before appending.
- Database commit failures are handled with session.rollback().
"""

from __future__ import annotations

import logging
import threading
import uuid
from typing import Any
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import Decision, Event, GateStatus, ReviewResult
from app.db.models import ReviewRun, ReviewStatus, utc_now

logger = logging.getLogger(__name__)


# Specific exception subclasses for decision recording
class ReviewNotFound(ValueError):
    """Raised when a review run cannot be found."""


class FindingNotFound(ValueError):
    """Raised when a finding is not found in the review result."""


class InvalidReviewState(ValueError):
    """Raised when a review is not in an allowed state for the operation."""


class DecisionNotAllowed(ValueError):
    """Raised when a decision is not permitted for the target finding."""


class DuplicateDecision(ValueError):
    """Raised when a decision already exists for the target finding."""


# Single process-wide lock for all read-modify-write transitions
_rw_lock = threading.Lock()

ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    ReviewStatus.PENDING.value: {ReviewStatus.RUNNING.value, ReviewStatus.FAILED.value},
    ReviewStatus.RUNNING.value: {
        ReviewStatus.AWAITING_APPROVAL.value,
        ReviewStatus.COMPLETED.value,
        ReviewStatus.FAILED.value,
    },
    ReviewStatus.AWAITING_APPROVAL.value: {
        ReviewStatus.COMPLETED.value,
        ReviewStatus.FAILED.value,
    },
    ReviewStatus.COMPLETED.value: set(),
    ReviewStatus.FAILED.value: set(),
}


def _validate_stored_run(run: ReviewRun) -> None:
    """Validate all stored JSON fields of a ReviewRun through their Pydantic schemas."""
    try:
        ReviewRequest.model_validate(run.request_json)
    except Exception as exc:
        raise ValueError(f"Stored request_json is invalid: {exc}") from exc

    if run.result_json is not None:
        try:
            ReviewResult.model_validate(run.result_json)
        except Exception as exc:
            raise ValueError(f"Stored result_json is invalid: {exc}") from exc

    if run.events_json is not None:
        if not isinstance(run.events_json, list):
            raise ValueError("Stored events_json must be a list.")
        for idx, ev in enumerate(run.events_json):
            try:
                Event.model_validate(ev)
            except Exception as exc:
                raise ValueError(f"Stored event at index {idx} is invalid: {exc}") from exc

    if run.decisions_json is not None:
        if not isinstance(run.decisions_json, list):
            raise ValueError("Stored decisions_json must be a list.")
        for idx, dec in enumerate(run.decisions_json):
            try:
                Decision.model_validate(dec)
            except Exception as exc:
                raise ValueError(f"Stored decision at index {idx} is invalid: {exc}") from exc


def _get_required_decision_finding_ids(result: ReviewResult | None) -> set[str]:
    """Return finding IDs that require human decision and are not blocked by gate."""
    if not result:
        return set()
    return {
        f.id.strip()
        for f in result.findings
        if f.requires_approval and f.gate_status != GateStatus.BLOCKED
    }


def _get_decided_finding_ids(decisions: list[Decision]) -> set[str]:
    """Return finding IDs that already have a decision."""
    return {d.finding_id.strip() for d in decisions}


def create_review(db: Session, request: ReviewRequest) -> ReviewRun:
    """Create and persist a new review in 'pending' status."""
    run_id = str(uuid.uuid4())
    run = ReviewRun(
        id=run_id,
        status=ReviewStatus.PENDING.value,
        request_json=request.model_dump(mode="json"),
        result_json=None,
        events_json=[],
        decisions_json=[],
    )
    with _rw_lock:
        try:
            db.add(run)
            db.commit()
            db.refresh(run)
        except Exception:
            db.rollback()
            raise
    return run


def get_review(db: Session, run_id: str) -> ReviewRun | None:
    """Retrieve a review by ID, validating stored JSON fields."""
    with _rw_lock:
        run = db.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        if run is not None:
            _validate_stored_run(run)
        return run


def update_status(db: Session, run_id: str, new_status: str | ReviewStatus) -> ReviewRun:
    """Transition review status adhering strictly to transition rules."""
    target_status = new_status.value if isinstance(new_status, ReviewStatus) else new_status

    with _rw_lock:
        run = db.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        if not run:
            raise ValueError(f"Review run '{run_id}' not found.")

        current = run.status
        allowed = ALLOWED_TRANSITIONS.get(current, set())
        if target_status not in allowed:
            raise ValueError(
                f"Invalid status transition from '{current}' to '{target_status}'."
            )

        # Transitioning to 'failed' does NOT require validating stored result or decisions
        if target_status != ReviewStatus.FAILED.value:
            result = ReviewResult.model_validate(run.result_json) if run.result_json else None
            decisions = [Decision.model_validate(d) for d in (run.decisions_json or [])]
            required_ids = _get_required_decision_finding_ids(result)
            decided_ids = _get_decided_finding_ids(decisions)
            missing_ids = required_ids - decided_ids

            if target_status == ReviewStatus.COMPLETED.value:
                if missing_ids:
                    raise ValueError(
                        f"Cannot complete review: missing required decisions for findings: {sorted(missing_ids)}"
                    )

            if target_status == ReviewStatus.AWAITING_APPROVAL.value:
                if not missing_ids:
                    raise ValueError(
                        "Cannot transition to 'awaiting_approval': no pending required decisions."
                    )

        try:
            run.status = target_status
            run.updated_at = utc_now()
            db.commit()
            db.refresh(run)
            return run
        except Exception:
            db.rollback()
            raise


def mark_pending_failed_if_still_pending(db: Session, run_id: str) -> ReviewRun | None:
    """Atomically transition a run from 'pending' to 'failed' only if still 'pending'.

    Performs a fresh database read inside ``_rw_lock``. Never overwrites a run
    that has already transitioned to 'running' or another status.

    Returns the updated ``ReviewRun`` when the transition occurred, or ``None``
    when the run does not exist or is no longer in 'pending' status.
    """
    with _rw_lock:
        db.expire_all()
        run = (
            db.query(ReviewRun)
            .execution_options(populate_existing=True)
            .filter(ReviewRun.id == run_id)
            .first()
        )
        if run is None or run.status != ReviewStatus.PENDING.value:
            return None
        try:
            run.status = ReviewStatus.FAILED.value
            run.updated_at = utc_now()
            db.commit()
            db.refresh(run)
            return run
        except Exception:
            db.rollback()
            raise


def save_results(db: Session, run_id: str, result: ReviewResult) -> ReviewRun:
    """Save partial or full review results. Only permitted while 'running'."""
    with _rw_lock:
        run = db.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        if not run:
            raise ValueError(f"Review run '{run_id}' not found.")

        if run.status != ReviewStatus.RUNNING.value:
            raise ValueError(
                f"Results can only be saved while status is 'running' (current: '{run.status}')."
            )

        try:
            # Assign new dictionary value to JSON column to avoid in-place mutation
            run.result_json = result.model_dump(mode="json")
            run.updated_at = utc_now()
            db.commit()
            db.refresh(run)
            return run
        except Exception:
            db.rollback()
            raise


def append_event(db: Session, run_id: str, event: Event) -> ReviewRun:
    """Append an event to the audit trail. Validates existing stored events first."""
    with _rw_lock:
        run = db.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        if not run:
            raise ValueError(f"Review run '{run_id}' not found.")

        raw_events = run.events_json or []
        if not isinstance(raw_events, list):
            raise ValueError("Stored events_json is invalid: not a list.")

        # Validate existing events
        for idx, ev in enumerate(raw_events):
            try:
                Event.model_validate(ev)
            except Exception as exc:
                raise ValueError(f"Existing stored event at index {idx} is invalid: {exc}") from exc

        try:
            existing = list(raw_events)
            existing.append(event.model_dump(mode="json"))
            run.events_json = existing
            run.updated_at = utc_now()
            db.commit()
            db.refresh(run)
            return run
        except Exception:
            db.rollback()
            raise


def append_decision(db: Session, run_id: str, decision: Decision) -> ReviewRun:
    """Append a human decision on a finding.

    Rules:
    - Run must be in 'awaiting_approval' status.
    - Finding must exist in result.
    - Finding must require approval and not be blocked.
    - No duplicate decision for this finding.
    - If this decision satisfies all pending required decisions, marks run 'completed' in the same transaction.
    """
    with _rw_lock:
        run = db.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        if not run:
            raise ReviewNotFound(f"Review run '{run_id}' not found.")

        if run.status != ReviewStatus.AWAITING_APPROVAL.value:
            raise InvalidReviewState(
                f"Decisions can only be accepted while 'awaiting_approval' (current: '{run.status}')."
            )

        if not run.result_json:
            raise DecisionNotAllowed("No results found for review run.")

        result = ReviewResult.model_validate(run.result_json)
        finding_map = {f.id.strip(): f for f in result.findings}
        fid = decision.finding_id.strip()

        if fid not in finding_map:
            raise FindingNotFound(f"Finding '{fid}' not found in review run results.")

        target_finding = finding_map[fid]
        if not target_finding.requires_approval or target_finding.gate_status == GateStatus.BLOCKED:
            raise DecisionNotAllowed(f"Finding '{fid}' does not require human approval.")

        existing_decisions = [Decision.model_validate(d) for d in (run.decisions_json or [])]
        if any(d.finding_id.strip() == fid for d in existing_decisions):
            raise DuplicateDecision(f"Decision already exists for finding '{fid}'.")

        try:
            # Append new decision
            updated_decisions = list(run.decisions_json or [])
            updated_decisions.append(decision.model_dump(mode="json"))
            run.decisions_json = updated_decisions

            # Check if all required decisions are now satisfied
            all_required = _get_required_decision_finding_ids(result)
            all_decided = _get_decided_finding_ids(existing_decisions) | {fid}

            if all_required.issubset(all_decided):
                run.status = ReviewStatus.COMPLETED.value

            run.updated_at = utc_now()
            db.commit()
            db.refresh(run)
            return run
        except Exception:
            db.rollback()
            raise
