"""FastAPI application entry point.

Startup succeeds without a Gemini key and without database connectivity.
The ``/health`` endpoint probes the database and reports Gemini configuration
status without calling the Gemini API.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.runner import get_review_runner
from app.core.settings import Settings, get_settings
from app.db.session import get_db

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):  # noqa: ANN201
    settings = get_settings()
    logging.basicConfig(level=settings.LOG_LEVEL)
    logger.info(
        "architect-review-ai starting  env=%s  log_level=%s",
        settings.APP_ENV,
        settings.LOG_LEVEL,
    )

    # Safely create application tables at startup without crashing if DB is unavailable
    try:
        from app.db.models import Base
        from app.db.session import get_engine
        engine = get_engine()
        Base.metadata.create_all(bind=engine)
        logger.info("Database schema initialized successfully")
    except Exception as exc:
        logger.warning("Database schema initialization deferred/failed: %s", type(exc).__name__)

    runner_provider = app.dependency_overrides.get(get_review_runner, get_review_runner)
    runner = runner_provider()
    app.state.review_runner = runner

    try:
        await runner.recover_on_startup()
        yield
    finally:
        await runner.shutdown()


app = FastAPI(
    title="architect-review-ai",
    description="RKITECT.AI Agentic Design Review – API skeleton",
    version="0.1.0",
    lifespan=lifespan,
)

from app.api.reviews import router as reviews_router  # noqa: E402

app.include_router(reviews_router)


def _check_database(db: Session) -> dict[str, Any]:
    """Run ``SELECT 1`` and return a status dict."""
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ok"}
    except SQLAlchemyError:
        logger.warning("Database health-check probe failed")
        return {"status": "unavailable", "detail": "database check failed"}


def _gemini_status(settings: Settings) -> dict[str, Any]:
    """Report whether a Gemini key and model are configured.

    Does **not** call the Gemini API or claim the integration works.
    Empty string is treated as unconfigured.
    """
    key_configured = bool(
        settings.GEMINI_API_KEY
        and settings.GEMINI_API_KEY.get_secret_value().strip()
    )
    return {
        "key_configured": key_configured,
        "model": settings.GEMINI_MODEL,
    }


@app.get("/health", response_model=None)
def health(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> JSONResponse | dict[str, Any]:
    """Public health endpoint.

    * Returns **200** when the database probe succeeds.
    * Returns **503** with a safe message when database connectivity fails.
    * Reports Gemini configuration without calling the API.
    """
    db_info = _check_database(db)
    gemini_info = _gemini_status(settings)

    body = {
        "status": "healthy" if db_info["status"] == "ok" else "unhealthy",
        "database": db_info,
        "gemini": gemini_info,
    }

    if db_info["status"] != "ok":
        return JSONResponse(content=body, status_code=503)

    return body
