"""In-process asynchronous background runner for review orchestration.

Design:
- Uses Python asyncio tasks inside the single Uvicorn worker process (no external
  queues, Redis, or Celery).
- Bounds concurrent review executions with an ``asyncio.Semaphore`` (default: 1).
- Opens a fresh SQLAlchemy ``Session`` per background run via the configured
  session factory and always closes it in ``finally``.
- Tracks active tasks and handles exceptions without leaking secrets or leaving
  unretrieved task exceptions.
- Provides bounded, idempotent startup recovery (DB phase first, then task
  enqueue) for interrupted ``running`` runs and orphaned ``pending`` runs, plus
  bounded graceful shutdown.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from sqlalchemy.orm import Session

from app.core.orchestrator import (
    ReviewIneligibleError,
    ReviewNotFoundError,
    orchestrate_review,
)
from app.core.schemas_result import Event, ReviewResult
from app.db.models import ReviewRun, ReviewStatus
from app.db.persistence import (
    append_event,
    mark_pending_failed_if_still_pending,
    save_results,
    update_status,
)
from app.db.session import get_session_local
from app.stages.registry import StageRegistry, get_default_registry

logger = logging.getLogger(__name__)

DEFAULT_MAX_CONCURRENCY = 1
DEFAULT_SHUTDOWN_TIMEOUT_S = 5.0
DEFAULT_RECOVERY_MAX_ATTEMPTS = 3
DEFAULT_RECOVERY_RETRY_DELAY_S = 0.5


class StartupRecoveryError(RuntimeError):
    """Sanitised error raised when startup recovery fails after all attempts."""


def fail_pending_run_if_still_pending(
    session: Session,
    run_id: str,
    *,
    error_code: str,
    message: str,
) -> ReviewRun | None:
    """Conditionally transition a ``pending`` run to ``failed`` and record a failure event.

    - Transitions only if a fresh read inside ``_rw_lock`` still shows ``pending``.
    - Appends the failure event ONLY when the conditional transition succeeds.
    - Rolls back the session between persistence attempts on failure.
    - Never overwrites an already-claimed or ``running`` run.
    - Returns the updated ``ReviewRun`` if transitioned, or ``None`` otherwise.
    """
    try:
        updated = mark_pending_failed_if_still_pending(session, run_id)
    except Exception as exc:
        try:
            session.rollback()
        except Exception:
            pass
        logger.error(
            "Failed to conditionally mark pending run '%s' as failed: %s",
            run_id,
            type(exc).__name__,
        )
        return None

    if updated is None:
        return None

    try:
        append_event(
            session,
            run_id,
            Event(
                step="orchestrator",
                type="execution_failed",
                message=message,
                error=error_code,
            ),
        )
    except Exception as ev_exc:
        try:
            session.rollback()
        except Exception:
            pass
        logger.warning(
            "Could not append failure event for run '%s': %s",
            run_id,
            type(ev_exc).__name__,
        )

    return updated


class ReviewRunner:
    """In-process background runner coordinating ``orchestrate_review()`` tasks."""

    def __init__(
        self,
        *,
        session_factory: Callable[[], Session] | None = None,
        registry_factory: Callable[[], StageRegistry] | None = None,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        shutdown_timeout_s: float = DEFAULT_SHUTDOWN_TIMEOUT_S,
        recovery_max_attempts: int = DEFAULT_RECOVERY_MAX_ATTEMPTS,
        recovery_retry_delay_s: float = DEFAULT_RECOVERY_RETRY_DELAY_S,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1.")
        if shutdown_timeout_s < 0:
            raise ValueError("shutdown_timeout_s must be non-negative.")
        if recovery_max_attempts < 1:
            raise ValueError("recovery_max_attempts must be at least 1.")
        if recovery_retry_delay_s < 0:
            raise ValueError("recovery_retry_delay_s must be non-negative.")

        self._session_factory = session_factory
        self._registry_factory = registry_factory
        self._max_concurrency = max_concurrency
        self._shutdown_timeout_s = shutdown_timeout_s
        self._recovery_max_attempts = recovery_max_attempts
        self._recovery_retry_delay_s = recovery_retry_delay_s

        self._active_tasks: set[asyncio.Task[None]] = set()
        self._scheduled_run_ids: set[str] = set()
        self._accepting: bool = True
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    @property
    def max_concurrency(self) -> int:
        return self._max_concurrency

    @property
    def is_accepting(self) -> bool:
        return self._accepting

    @property
    def active_task_count(self) -> int:
        return len(self._active_tasks)

    def _get_session_factory(self) -> Callable[[], Session]:
        if self._session_factory is not None:
            return self._session_factory
        return get_session_local()

    def _get_registry(self) -> StageRegistry:
        if self._registry_factory is not None:
            return self._registry_factory()
        return get_default_registry()

    def _get_semaphore(self) -> asyncio.Semaphore:
        """Bind semaphore to the active event loop so repeated test lifecycles stay safe."""
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self._max_concurrency)
            self._semaphore_loop = loop
        return self._semaphore

    def enqueue(self, run_id: str) -> asyncio.Task[None] | None:
        """Schedule asynchronous execution of ``run_id`` on the running event loop.

        Returns the created ``asyncio.Task``, or ``None`` if the runner is shutting
        down or ``run_id`` is already scheduled.
        """
        if not self._accepting:
            logger.warning(
                "Review runner is shutting down; leaving run '%s' pending for next startup.",
                run_id,
            )
            return None

        if run_id in self._scheduled_run_ids:
            logger.debug("Run '%s' is already scheduled; skipping duplicate enqueue.", run_id)
            return None

        self._scheduled_run_ids.add(run_id)
        try:
            task = asyncio.create_task(
                self._execute_run(run_id),
                name=f"review-run-{run_id}",
            )
        except BaseException:
            self._scheduled_run_ids.discard(run_id)
            raise
        self._active_tasks.add(task)
        task.add_done_callback(lambda t, rid=run_id: self._on_task_done(rid, t))
        return task

    def _on_task_done(self, run_id: str, task: asyncio.Task[None]) -> None:
        """Clean up task tracking and consume any unexpected exception safely."""
        self._active_tasks.discard(task)
        self._scheduled_run_ids.discard(run_id)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.error(
                "Unhandled background task failure for run '%s': %s",
                run_id,
                type(exc).__name__,
            )

    def _mark_interrupted_run_failed(
        self,
        run_id: str,
        *,
        error_code: str,
        message: str,
        raise_on_status_error: bool = False,
    ) -> bool:
        """Mark a single ``running`` review as ``failed`` preserving partial results/events.

        Ordering:
        1. If partial ``result_json`` exists while still ``running``, save ``degraded=True``
           preserving all existing findings, stage results, missing information, and events.
           On failure, roll back and still attempt to mark the run ``failed``.
        2. Transition ``running -> failed`` via ``update_status()``.
        3. Best-effort append a sanitised interruption event via ``append_event()``;
           if event persistence fails, roll back while keeping ``status='failed'``.
        """
        session = self._get_session_factory()()
        try:
            run = session.query(ReviewRun).filter(ReviewRun.id == run_id).first()
            if run is None or run.status != ReviewStatus.RUNNING.value:
                return False

            # Step 1: Persist degraded=True on partial results while status is still 'running'
            if run.result_json is not None:
                try:
                    partial = ReviewResult.model_validate(run.result_json)
                    if not partial.degraded:
                        partial.degraded = True
                        save_results(session, run_id, partial)
                except Exception as res_exc:
                    try:
                        session.rollback()
                    except Exception:
                        pass
                    logger.warning(
                        "Could not mark partial result degraded for interrupted run '%s': %s",
                        run_id,
                        type(res_exc).__name__,
                    )

            # Step 2: Transition running -> failed (always attempted even if Step 1 failed)
            try:
                update_status(session, run_id, ReviewStatus.FAILED)
            except Exception as status_exc:
                try:
                    session.rollback()
                except Exception:
                    pass
                logger.error(
                    "Failed to transition interrupted run '%s' to failed: %s",
                    run_id,
                    type(status_exc).__name__,
                )
                if raise_on_status_error:
                    raise
                return False

            # Step 3: Append sanitised interruption event (failure must not undo status='failed')
            try:
                append_event(
                    session,
                    run_id,
                    Event(
                        step="orchestrator",
                        type="execution_failed",
                        message=message,
                        error=error_code,
                    ),
                )
            except Exception as ev_exc:
                try:
                    session.rollback()
                except Exception:
                    pass
                logger.warning(
                    "Could not append interruption event for run '%s': %s",
                    run_id,
                    type(ev_exc).__name__,
                )

            return True
        except Exception as exc:
            try:
                session.rollback()
            except Exception:
                pass
            if raise_on_status_error:
                raise
            logger.error(
                "Failed to recover interrupted run '%s': %s",
                run_id,
                type(exc).__name__,
            )
            return False
        finally:
            session.close()

    async def _execute_run(self, run_id: str) -> None:
        """Execute one review run inside the concurrency semaphore with a fresh DB session."""
        async with self._get_semaphore():
            session: Session | None = None
            try:
                session = self._get_session_factory()()
                registry = self._get_registry()
                await orchestrate_review(session, run_id, registry=registry)
            except (ReviewIneligibleError, ReviewNotFoundError) as exc:
                logger.info(
                    "Skipping background execution for run '%s': %s",
                    run_id,
                    type(exc).__name__,
                )
            except asyncio.CancelledError:
                if session is not None:
                    try:
                        session.rollback()
                    except Exception:
                        pass
                self._mark_interrupted_run_failed(
                    run_id,
                    error_code="ServerShutdown",
                    message="Review execution interrupted by server shutdown.",
                )
                raise
            except Exception as exc:
                err_type = type(exc).__name__
                if session is not None:
                    try:
                        session.rollback()
                    except Exception:
                        pass
                logger.error(
                    "Background review execution error for run '%s': %s",
                    run_id,
                    err_type,
                )
                # For pre-claim failures (e.g. registry_factory raising), mark the run
                # failed ONLY if a fresh read inside _rw_lock still shows 'pending'.
                if session is not None:
                    fail_pending_run_if_still_pending(
                        session,
                        run_id,
                        error_code=err_type,
                        message="Review execution failed before starting.",
                    )
            finally:
                if session is not None:
                    session.close()

    async def recover_on_startup(self) -> tuple[list[str], list[str]]:
        """Recover interrupted ``running`` runs and re-enqueue orphaned ``pending`` runs.

        Phase 1 (DB recovery — retried up to ``recovery_max_attempts`` times):
        - Queries ``running`` runs and marks each ``failed`` (preserving partial results
          with ``degraded=True`` and appending a sanitised ``ServerRestart`` event).
        - Queries ``pending`` runs after all interrupted ``running`` runs are handled.
        - Idempotent across retries: already-failed runs are never marked twice.
        - Raises sanitised ``StartupRecoveryError`` after the final failed attempt.

        Phase 2 (Task scheduling — executed once after Phase 1 succeeds):
        - Schedules each orphaned ``pending`` run through ``enqueue()``.
        - Cleans up any tasks already scheduled if a scheduling failure occurs before
          propagating ``StartupRecoveryError``.
        """
        self._accepting = True
        failed_running_ids: list[str] = []
        failed_seen: set[str] = set()
        pending_ids: list[str] = []

        # Phase 1: Complete all database recovery before scheduling any tasks
        for attempt in range(1, self._recovery_max_attempts + 1):
            session: Session | None = None
            try:
                session = self._get_session_factory()()
                running_ids = [
                    row[0]
                    for row in session.query(ReviewRun.id)
                    .filter(ReviewRun.status == ReviewStatus.RUNNING.value)
                    .order_by(ReviewRun.created_at.asc())
                    .all()
                ]
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if session is not None:
                    try:
                        session.rollback()
                    except Exception:
                        pass
                err_type = type(exc).__name__
                logger.warning(
                    "Startup recovery attempt %d/%d failed during DB scan: %s",
                    attempt,
                    self._recovery_max_attempts,
                    err_type,
                )
                if attempt < self._recovery_max_attempts:
                    if self._recovery_retry_delay_s > 0:
                        await asyncio.sleep(self._recovery_retry_delay_s)
                    continue
                raise StartupRecoveryError(
                    f"Startup recovery failed after {self._recovery_max_attempts} "
                    f"attempt(s): {err_type}"
                ) from None
            finally:
                if session is not None:
                    session.close()

            try:
                for rid in running_ids:
                    if self._mark_interrupted_run_failed(
                        rid,
                        error_code="ServerRestart",
                        message="Review execution interrupted by server restart.",
                        raise_on_status_error=True,
                    ):
                        if rid not in failed_seen:
                            failed_seen.add(rid)
                            failed_running_ids.append(rid)

                pending_session: Session | None = None
                try:
                    pending_session = self._get_session_factory()()
                    pending_ids = [
                        row[0]
                        for row in pending_session.query(ReviewRun.id)
                        .filter(ReviewRun.status == ReviewStatus.PENDING.value)
                        .order_by(ReviewRun.created_at.asc())
                        .all()
                    ]
                finally:
                    if pending_session is not None:
                        pending_session.close()
                break
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                err_type = type(exc).__name__
                logger.warning(
                    "Startup recovery attempt %d/%d failed while recovering runs: %s",
                    attempt,
                    self._recovery_max_attempts,
                    err_type,
                )
                if attempt < self._recovery_max_attempts:
                    if self._recovery_retry_delay_s > 0:
                        await asyncio.sleep(self._recovery_retry_delay_s)
                    continue
                raise StartupRecoveryError(
                    f"Startup recovery failed after {self._recovery_max_attempts} "
                    f"attempt(s): {err_type}"
                ) from None

        # Phase 2: Schedule pending runs once (never retried as a DB operation)
        reenqueued_pending_ids: list[str] = []
        scheduled_tasks: list[asyncio.Task[None]] = []
        try:
            for rid in pending_ids:
                task = self.enqueue(rid)
                if task is not None:
                    reenqueued_pending_ids.append(rid)
                    scheduled_tasks.append(task)
        except asyncio.CancelledError:
            for t in scheduled_tasks:
                t.cancel()
            if scheduled_tasks:
                await asyncio.gather(*scheduled_tasks, return_exceptions=True)
            await self.shutdown()
            raise
        except Exception as exc:
            err_type = type(exc).__name__
            logger.error(
                "Startup recovery failed while scheduling pending runs: %s",
                err_type,
            )
            for t in scheduled_tasks:
                t.cancel()
            if scheduled_tasks:
                await asyncio.gather(*scheduled_tasks, return_exceptions=True)
            await self.shutdown()
            raise StartupRecoveryError(
                f"Startup recovery failed while scheduling pending runs: {err_type}"
            ) from None

        if failed_running_ids or reenqueued_pending_ids:
            logger.info(
                "Startup recovery completed: marked %d interrupted running review(s) failed, "
                "re-enqueued %d pending review(s).",
                len(failed_running_ids),
                len(reenqueued_pending_ids),
            )

        return failed_running_ids, reenqueued_pending_ids

    async def wait_for_idle(self, timeout: float | None = None) -> None:
        """Deterministically await completion of all currently scheduled tasks (useful in tests)."""

        async def _drain() -> None:
            while self._active_tasks:
                snapshot = list(self._active_tasks)
                await asyncio.gather(*snapshot, return_exceptions=True)

        if timeout is not None:
            await asyncio.wait_for(_drain(), timeout=timeout)
        else:
            await _drain()

    async def shutdown(self) -> None:
        """Stop accepting new work and cleanly finish or cancel active tasks within timeout."""
        self._accepting = False
        tasks = list(self._active_tasks)
        if not tasks:
            return

        done, pending = await asyncio.wait(tasks, timeout=self._shutdown_timeout_s)
        for task in done:
            if not task.cancelled():
                # Ensure any exception has been observed
                task.exception()

        if pending:
            logger.warning(
                "Cancelling %d in-flight review task(s) after %.1fs shutdown timeout.",
                len(pending),
                self._shutdown_timeout_s,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)


# ---------------------------------------------------------------------------
# Default Application Runner Dependency
# ---------------------------------------------------------------------------

_default_runner: ReviewRunner | None = None


def get_review_runner() -> ReviewRunner:
    """Return the application-wide ``ReviewRunner`` singleton (FastAPI dependency)."""
    global _default_runner
    if _default_runner is None:
        _default_runner = ReviewRunner()
    return _default_runner


def reset_review_runner() -> None:
    """Reset the cached default ``ReviewRunner`` singleton (for test isolation)."""
    global _default_runner
    _default_runner = None
