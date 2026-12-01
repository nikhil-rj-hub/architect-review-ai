"""Core review orchestration engine.

Coordinates:
- Run claiming and lifecycle transitions under shared process lock.
- Ordered stage execution via StageRegistry.
- Result merging and Pydantic validation after each stage.
- Audit trail event recording for pipeline and stages.
- Sanitised error and database failure handling without sensitive information leakage.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import Event, ReviewResult, StageResult
from app.db.models import ReviewRun, ReviewStatus, utc_now
from app.db.persistence import (
    _get_required_decision_finding_ids,
    _rw_lock,
    append_event,
    save_results,
    update_status,
)
from app.guard.evidence_gate import gate_findings
from app.stages.base import StageOutput
from app.stages.registry import StageRegistry, get_default_registry

if TYPE_CHECKING:
    from app.stages.base import BaseStage

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class OrchestrationError(Exception):
    """Base exception for all orchestration errors."""


class ReviewNotFoundError(OrchestrationError):
    """Raised when the specified review run does not exist."""


class ReviewIneligibleError(OrchestrationError):
    """Raised when the review run is not in 'pending' status."""


class StageExecutionError(OrchestrationError):
    """Raised when a stage fails or produces invalid merged data."""


# ---------------------------------------------------------------------------
# Orchestration Outcome
# ---------------------------------------------------------------------------

class OrchestrationOutcome(BaseModel):
    """Structured result returned by the orchestrator upon execution completion.

    Guarantees no raw exception messages or sensitive details are included.
    """

    model_config = ConfigDict(extra="forbid")

    run_id: str
    final_status: str
    completed_stage_ids: list[str]
    failed_stage_id: str | None = None


# ---------------------------------------------------------------------------
# Result merging helper
# ---------------------------------------------------------------------------

def _merge_stage_output(accumulated: ReviewResult, output: StageOutput) -> ReviewResult:
    """Merge a successful stage's output into the accumulated ReviewResult.

    Rules enforced:
    - Never overwrite earlier findings, requirements, or synthesis.
    - Reject duplicate finding IDs during merging.
    - Protect synthesis against overwrite, including empty strings or whitespace.
    - Validate the combined accumulated result against Pydantic schemas.
    """
    # 1. Check for duplicate finding IDs before modifying
    existing_finding_ids = {f.id.strip() for f in accumulated.findings}
    for finding in output.findings:
        fid = finding.id.strip()
        if fid in existing_finding_ids:
            raise StageExecutionError(f"Duplicate finding ID '{fid}' during stage merge.")
        existing_finding_ids.add(fid)

    # 2. Check synthesis overwrite protection (consistent None / whitespace-only handling)
    stage_synthesis = output.synthesis.strip() if output.synthesis and output.synthesis.strip() else None
    if stage_synthesis is not None:
        if accumulated.synthesis is not None and accumulated.synthesis != stage_synthesis:
            raise StageExecutionError("Cannot overwrite existing synthesis.")
        new_synthesis = stage_synthesis
    else:
        new_synthesis = accumulated.synthesis

    # 3. Collect and validate stage results (stage_result first when present, then stage_results)
    incoming_stage_results: list[StageResult] = []
    if output.stage_result is not None:
        incoming_stage_results.append(output.stage_result)
    incoming_stage_results.extend(output.stage_results)
    if not incoming_stage_results:
        raise StageExecutionError(
            "Stage output must provide stage_result or at least one entry in stage_results."
        )

    # 4. Apply centralised deterministic evidence gate to incoming findings and merge
    gated_incoming_findings = gate_findings(list(output.findings))
    new_findings = list(accumulated.findings) + gated_incoming_findings
    new_requirements = list(accumulated.requirements) + list(output.requirements)
    new_disagreements = list(accumulated.disagreements) + list(output.disagreements)
    new_stage_results = list(accumulated.stage_results) + incoming_stage_results
    new_missing = list(accumulated.missing_information) + list(output.missing_information)
    new_contradictions = list(accumulated.contradictions) + list(output.contradictions)
    new_questions = list(accumulated.clarification_questions) + list(output.clarification_questions)
    new_errors = list(accumulated.errors) + list(output.errors)
    new_degraded = accumulated.degraded or output.degraded

    merged = ReviewResult(
        requirements=new_requirements,
        missing_information=new_missing,
        contradictions=new_contradictions,
        clarification_questions=new_questions,
        errors=new_errors,
        stage_results=new_stage_results,
        findings=new_findings,
        disagreements=new_disagreements,
        synthesis=new_synthesis,
        degraded=new_degraded,
    )

    # Validate complete merged result
    return ReviewResult.model_validate(merged.model_dump(mode="json"))


# ---------------------------------------------------------------------------
# Core Orchestration Engine
# ---------------------------------------------------------------------------

async def orchestrate_review(
    db: Session,
    run_id: str,
    registry: StageRegistry | None = None,
) -> OrchestrationOutcome:
    """Execute review orchestration for a given review run.

    Lifecycle:
    1. Loads review via fresh DB read and validates 'pending' eligibility inside shared lock.
    2. Claims run by transitioning to 'running' under lock.
    3. Wraps all post-claim operations in a safe failure-handling boundary.
    4. Records pipeline start event.
    5. Iterates through registered stages in order.
    6. Merges and persists intermediate results after each stage, recording completion events.
    7. On stage failure, halts execution, sets degraded=True, sanitises errors, records failure event,
       persists partial results, and marks run 'failed'.
    8. On successful completion of all stages, transitions to 'awaiting_approval' if required
       decisions are pending, else 'completed'.
    """
    pipeline_t0 = time.monotonic()

    if registry is None:
        active_registry = get_default_registry()
    else:
        active_registry = registry

    # Validate registry (rejects empty or duplicate IDs)
    stages = active_registry.get_stages()

    # Step 1 & 2: Eligibility check and atomic claim under process lock
    with _rw_lock:
        run = db.query(ReviewRun).filter(ReviewRun.id == run_id).first()
        if not run:
            raise ReviewNotFoundError(f"Review run '{run_id}' not found.")
        if run.status != ReviewStatus.PENDING.value:
            raise ReviewIneligibleError(
                f"Review run '{run_id}' is not in 'pending' status (current: '{run.status}')."
            )

        run.status = ReviewStatus.RUNNING.value
        run.updated_at = utc_now()
        try:
            db.commit()
            db.refresh(run)
        except SQLAlchemyError:
            db.rollback()
            raise OrchestrationError("Failed to claim review run due to database error.") from None

    # Step 3: Post-claim operations with strict failure handling
    completed_stage_ids: list[str] = []
    current_stage_id: str | None = None
    accumulated_result: ReviewResult = ReviewResult()

    try:
        # Parse request and initial result
        request = ReviewRequest.model_validate(run.request_json)
        if run.result_json:
            accumulated_result = ReviewResult.model_validate(run.result_json)

        # Record pipeline start event
        try:
            append_event(
                db,
                run_id,
                Event(
                    step="orchestrator",
                    type="execution_started",
                    message="Review execution started.",
                ),
            )
        except Exception as exc:
            db.rollback()
            _mark_failed_or_raise(db, run_id, type(exc).__name__)
            return OrchestrationOutcome(
                run_id=run_id,
                final_status=ReviewStatus.FAILED.value,
                completed_stage_ids=[],
                failed_stage_id=None,
            )

        # Iterate through stages in order
        for stage in stages:
            current_stage_id = stage.stage_id

            # Record stage started event
            try:
                append_event(
                    db,
                    run_id,
                    Event(
                        step=stage.stage_id,
                        type="stage_started",
                        message=f"Stage '{stage.name}' started.",
                    ),
                )
            except Exception as exc:
                db.rollback()
                _mark_failed_or_raise(db, run_id, type(exc).__name__)
                return OrchestrationOutcome(
                    run_id=run_id,
                    final_status=ReviewStatus.FAILED.value,
                    completed_stage_ids=completed_stage_ids,
                    failed_stage_id=stage.stage_id,
                )

            # Execute stage
            t0 = time.monotonic()
            stage_failed = False
            error_type: str | None = None
            output: StageOutput | None = None

            try:
                output = await stage.execute(request, accumulated_result.model_copy(deep=True))
                if not output.success:
                    stage_failed = True
                    error_type = "StageReportedFailure"
            except Exception as exc:
                stage_failed = True
                error_type = type(exc).__name__
                logger.error("Stage '%s' failed with error: %s", stage.stage_id, error_type)

            latency_ms = max(0.0, (time.monotonic() - t0) * 1000.0)
            pipeline_latency_ms = max(0.0, (time.monotonic() - pipeline_t0) * 1000.0)

            # Stage failure handling
            if stage_failed or output is None:
                return _handle_stage_failure(
                    db=db,
                    run_id=run_id,
                    stage=stage,
                    accumulated_result=accumulated_result,
                    completed_stage_ids=completed_stage_ids,
                    latency_ms=latency_ms,
                    error_type=error_type or "UnknownError",
                    pipeline_latency_ms=pipeline_latency_ms,
                )

            # Stage succeeded: merge output
            try:
                accumulated_result = _merge_stage_output(accumulated_result, output)
            except Exception as merge_exc:
                error_type = type(merge_exc).__name__
                logger.error("Failed merging stage '%s' output: %s", stage.stage_id, error_type)
                return _handle_stage_failure(
                    db=db,
                    run_id=run_id,
                    stage=stage,
                    accumulated_result=accumulated_result,
                    completed_stage_ids=completed_stage_ids,
                    latency_ms=latency_ms,
                    error_type=error_type,
                    pipeline_latency_ms=pipeline_latency_ms,
                )

            # Persist updated results while still running
            try:
                save_results(db, run_id, accumulated_result)
            except Exception as exc:
                db.rollback()
                _mark_failed_or_raise(db, run_id, type(exc).__name__)
                return OrchestrationOutcome(
                    run_id=run_id,
                    final_status=ReviewStatus.FAILED.value,
                    completed_stage_ids=completed_stage_ids,
                    failed_stage_id=stage.stage_id,
                )

            # Record stage completion event
            try:
                append_event(
                    db,
                    run_id,
                    Event(
                        step=stage.stage_id,
                        type="stage_completed",
                        message=f"Stage '{stage.name}' completed.",
                        latency_ms=latency_ms,
                    ),
                )
            except Exception as exc:
                db.rollback()
                _mark_failed_or_raise(db, run_id, type(exc).__name__)
                return OrchestrationOutcome(
                    run_id=run_id,
                    final_status=ReviewStatus.FAILED.value,
                    completed_stage_ids=completed_stage_ids,
                    failed_stage_id=stage.stage_id,
                )

            completed_stage_ids.append(stage.stage_id)

        # Step 4: Completion - evaluate pending decisions
        required_ids = _get_required_decision_finding_ids(accumulated_result)
        final_status = (
            ReviewStatus.AWAITING_APPROVAL.value if required_ids else ReviewStatus.COMPLETED.value
        )

        try:
            update_status(db, run_id, final_status)
        except Exception as exc:
            db.rollback()
            _mark_failed_or_raise(db, run_id, type(exc).__name__)
            return OrchestrationOutcome(
                run_id=run_id,
                final_status=ReviewStatus.FAILED.value,
                completed_stage_ids=completed_stage_ids,
                failed_stage_id=None,
            )

        pipeline_latency_ms = max(0.0, (time.monotonic() - pipeline_t0) * 1000.0)

        # Record pipeline completion event
        try:
            append_event(
                db,
                run_id,
                Event(
                    step="orchestrator",
                    type="execution_completed",
                    message="Review execution completed.",
                    latency_ms=pipeline_latency_ms,
                ),
            )
        except Exception:
            db.rollback()

        return OrchestrationOutcome(
            run_id=run_id,
            final_status=final_status,
            completed_stage_ids=completed_stage_ids,
            failed_stage_id=None,
        )

    except OrchestrationError:
        # Pre-claim and recovery errors must escape untouched without retrying recovery
        raise
    except Exception as unexpected_exc:
        # Catch any unexpected post-claim error (e.g. ValidationError on request_json/result_json)
        db.rollback()
        err_type = type(unexpected_exc).__name__
        logger.error(
            "Unexpected post-claim orchestration error for run '%s': %s",
            run_id,
            err_type,
        )
        pipeline_latency_ms = max(0.0, (time.monotonic() - pipeline_t0) * 1000.0)
        _mark_failed_or_raise(db, run_id, err_type)
        return OrchestrationOutcome(
            run_id=run_id,
            final_status=ReviewStatus.FAILED.value,
            completed_stage_ids=completed_stage_ids,
            failed_stage_id=current_stage_id,
        )


# ---------------------------------------------------------------------------
# Stage and DB Failure Handlers
# ---------------------------------------------------------------------------

def _mark_failed_or_raise(db: Session, run_id: str, original_err_type: str) -> None:
    """Attempt exactly once to transition the review to 'failed'.

    Rolls back any active transaction.
    If the transition to 'failed' also fails (via SQLAlchemyError, ValueError, or any other error),
    rolls back again and raises a sanitised OrchestrationError.
    Never swallows failure-state persistence errors.
    """
    db.rollback()
    try:
        update_status(db, run_id, ReviewStatus.FAILED)
    except Exception as recovery_exc:
        db.rollback()
        rec_type = type(recovery_exc).__name__
        logger.error(
            "Failed to transition run '%s' to 'failed' status during failure handling: %s",
            run_id,
            rec_type,
        )
        raise OrchestrationError(
            f"Failed to record failure status for run '{run_id}': {original_err_type}"
        ) from None


def _handle_stage_failure(
    db: Session,
    run_id: str,
    stage: BaseStage,
    accumulated_result: ReviewResult,
    completed_stage_ids: list[str],
    latency_ms: float,
    error_type: str,
    pipeline_latency_ms: float | None = None,
) -> OrchestrationOutcome:
    """Handle stage failure preserving earlier results and sanitising error details.

    Ordering:
    1. Update accumulated_result with degraded=True and sanitised error.
    2. Try to persist this result. If persisting fails, roll back and mark run failed.
    3. Try to record stage_failed event. If recording fails, roll back and mark run failed.
    4. Mark review failed (via _mark_failed_or_raise; raises OrchestrationError on failure).
    5. Try to record execution_failed event with pipeline latency.
    """
    accumulated_result.degraded = True
    sanitised_msg = f"Stage '{stage.stage_id}' failed: {error_type}"
    accumulated_result.errors.append(sanitised_msg)

    # 1. Try to persist partial results with degraded=True and sanitised error
    try:
        save_results(db, run_id, accumulated_result)
    except Exception as exc:
        _mark_failed_or_raise(db, run_id, type(exc).__name__)
        return OrchestrationOutcome(
            run_id=run_id,
            final_status=ReviewStatus.FAILED.value,
            completed_stage_ids=completed_stage_ids,
            failed_stage_id=stage.stage_id,
        )

    # 2. Try to record stage failure event
    try:
        append_event(
            db,
            run_id,
            Event(
                step=stage.stage_id,
                type="stage_failed",
                message=f"Stage '{stage.name}' failed.",
                latency_ms=latency_ms,
                error=error_type,
            ),
        )
    except Exception as exc:
        _mark_failed_or_raise(db, run_id, type(exc).__name__)
        return OrchestrationOutcome(
            run_id=run_id,
            final_status=ReviewStatus.FAILED.value,
            completed_stage_ids=completed_stage_ids,
            failed_stage_id=stage.stage_id,
        )

    # 3. Mark review failed (raises OrchestrationError if update_status fails)
    _mark_failed_or_raise(db, run_id, error_type)

    # 4. Try to record pipeline execution failed event with pipeline latency
    try:
        append_event(
            db,
            run_id,
            Event(
                step="orchestrator",
                type="execution_failed",
                message="Review execution failed.",
                latency_ms=pipeline_latency_ms,
                error=error_type,
            ),
        )
    except Exception:
        db.rollback()

    return OrchestrationOutcome(
        run_id=run_id,
        final_status=ReviewStatus.FAILED.value,
        completed_stage_ids=completed_stage_ids,
        failed_stage_id=stage.stage_id,
    )
