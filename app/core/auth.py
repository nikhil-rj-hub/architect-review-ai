"""Application-level API key authentication dependency for protected HTTP routes.

Design:
- Reuses existing ``Settings.APP_ENV`` and ``Settings.APP_API_KEY``.
- Accepts credentials via ``X-API-Key: <key>`` or ``Authorization: Bearer <key>``.
- Uses ``hmac.compare_digest()`` for constant-time comparison.
- Rejects conflicting credentials when multiple headers are supplied.
- Fails closed (HTTP 503) in production and any non-development/unknown environment
  when ``APP_API_KEY`` is unset or blank.
- Permits unauthenticated access ONLY when ``APP_ENV`` explicitly equals
  ``development`` and ``APP_API_KEY`` is unset/blank, logging a development-only
  warning.
- Never logs or returns expected or supplied credentials.
"""

from __future__ import annotations

import hmac
import logging

from fastapi import Depends, Header, HTTPException, Request, status

from app.core.settings import Settings, get_settings

logger = logging.getLogger(__name__)

DEVELOPMENT_ENV = "development"
_WWW_AUTH_HEADERS = {"WWW-Authenticate": "Bearer"}


def _parse_x_api_key(raw_value: str) -> str | None:
    """Extract a non-empty API key from an ``X-API-Key`` header value."""
    token = raw_value.strip()
    if not token or any(ch.isspace() for ch in token):
        return None
    return token


def _parse_bearer_token(raw_value: str) -> str | None:
    """Extract a non-empty Bearer token from an ``Authorization`` header value."""
    stripped = raw_value.strip()
    if not stripped:
        return None
    parts = stripped.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    if not token or any(ch.isspace() for ch in token):
        return None
    return token


def require_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
    settings: Settings = Depends(get_settings),
) -> None:
    """FastAPI dependency enforcing application API key authentication.

    Raises:
    - HTTP 503 if ``APP_API_KEY`` is unset/blank outside explicit ``development`` mode.
    - HTTP 401 if credentials are missing, empty, malformed, conflicting, or invalid.
    """
    # Parameters x_api_key and authorization expose the supported headers in OpenAPI;
    # inspect full header lists from request to catch duplicate or conflicting headers.
    _ = (x_api_key, authorization)

    app_env = (settings.APP_ENV or "").strip().lower()
    configured_key = (
        settings.APP_API_KEY.get_secret_value().strip()
        if settings.APP_API_KEY is not None
        else ""
    )

    if not configured_key:
        if app_env == DEVELOPMENT_ENV:
            logger.warning(
                "APP_API_KEY is not configured; allowing unauthenticated access "
                "in development mode only."
            )
            return

        logger.error(
            "Authentication configuration error: APP_API_KEY is missing or blank "
            "for non-development APP_ENV='%s'.",
            app_env or "<unset>",
        )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is not configured",
        )

    raw_x_keys = request.headers.getlist("x-api-key")
    raw_auths = request.headers.getlist("authorization")

    if not raw_x_keys and not raw_auths:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers=_WWW_AUTH_HEADERS,
        )

    supplied_tokens: list[str] = []

    for raw in raw_x_keys:
        parsed = _parse_x_api_key(raw)
        if parsed is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials",
                headers=_WWW_AUTH_HEADERS,
            )
        supplied_tokens.append(parsed)

    for raw in raw_auths:
        parsed = _parse_bearer_token(raw)
        if parsed is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials",
                headers=_WWW_AUTH_HEADERS,
            )
        supplied_tokens.append(parsed)

    # Deterministic handling when multiple/both headers are supplied:
    # reject conflicting credentials rather than silently choosing one.
    first_bytes = supplied_tokens[0].encode("utf-8")
    for token in supplied_tokens[1:]:
        if not hmac.compare_digest(first_bytes, token.encode("utf-8")):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Conflicting authentication credentials",
                headers=_WWW_AUTH_HEADERS,
            )

    expected_bytes = configured_key.encode("utf-8")
    if not hmac.compare_digest(first_bytes, expected_bytes):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers=_WWW_AUTH_HEADERS,
        )
