"""Reusable asynchronous Gemini REST API client.

Uses ``httpx.AsyncClient`` to match the asynchronous orchestrator and stage
execution model. Creates and closes an HTTP client per request, enforces
explicit timeouts and bounded retries with exponential backoff/jitter and an
overall retry budget, parses JSON object outputs, and raises sanitised typed
exceptions without retaining or logging sensitive data.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import random
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from app.core.settings import Settings, get_settings

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

DEFAULT_CONNECT_TIMEOUT_S = 10.0
DEFAULT_READ_TIMEOUT_S = 30.0
DEFAULT_WRITE_TIMEOUT_S = 10.0
DEFAULT_POOL_TIMEOUT_S = 10.0

DEFAULT_TIMEOUT = httpx.Timeout(
    connect=DEFAULT_CONNECT_TIMEOUT_S,
    read=DEFAULT_READ_TIMEOUT_S,
    write=DEFAULT_WRITE_TIMEOUT_S,
    pool=DEFAULT_POOL_TIMEOUT_S,
)

# Bounded retry defaults
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_BASE_DELAY_S = 1.0
DEFAULT_MAX_DELAY_S = 10.0
DEFAULT_RETRY_BUDGET_S = 60.0
RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


def _parse_retry_after(
    header_value: str | None,
    *,
    now_utc: datetime,
) -> float | None:
    """Parse an HTTP ``Retry-After`` header (delay-seconds or HTTP-date).

    Returns a non-negative finite delay in seconds when valid, or ``None`` if
    the header is missing, blank, negative, non-finite, or unparseable.
    """
    if header_value is None:
        return None
    stripped = header_value.strip()
    if not stripped:
        return None

    # 1. Numeric delay-seconds form
    try:
        seconds = float(stripped)
    except ValueError:
        seconds = None
    if seconds is not None:
        if not math.isfinite(seconds) or seconds < 0:
            return None
        return seconds

    # 2. HTTP-date form (RFC 9110)
    try:
        dt = parsedate_to_datetime(stripped)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (dt.astimezone(timezone.utc) - now_utc.astimezone(timezone.utc)).total_seconds()
    if not math.isfinite(delta):
        return None
    return max(0.0, delta)


def _clamp_timeout(timeout: httpx.Timeout, remaining_s: float) -> httpx.Timeout:
    """Clamp all phases of an ``httpx.Timeout`` to ``remaining_s``."""
    return httpx.Timeout(
        connect=min(timeout.connect, remaining_s) if timeout.connect is not None else remaining_s,
        read=min(timeout.read, remaining_s) if timeout.read is not None else remaining_s,
        write=min(timeout.write, remaining_s) if timeout.write is not None else remaining_s,
        pool=min(timeout.pool, remaining_s) if timeout.pool is not None else remaining_s,
    )


# ---------------------------------------------------------------------------
# Typed Exceptions
# ---------------------------------------------------------------------------


class GeminiClientError(Exception):
    """Base exception for all Gemini client failures."""


class GeminiConfigurationError(GeminiClientError):
    """Raised when Gemini API configuration is missing or invalid."""


class GeminiTimeoutError(GeminiClientError):
    """Raised when a Gemini API request times out."""


class GeminiConnectionError(GeminiClientError):
    """Raised when a network or connection error occurs."""


class GeminiRateLimitError(GeminiClientError):
    """Raised when the Gemini API returns HTTP 429."""

    def __init__(
        self,
        message: str = "Gemini API rate limit exceeded (HTTP 429).",
    ) -> None:
        super().__init__(message)
        self.status_code: int = 429


class GeminiHTTPStatusError(GeminiClientError):
    """Raised when the Gemini API returns an unsuccessful non-429 HTTP status."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code: int = status_code


class GeminiInvalidResponseError(GeminiClientError):
    """Raised when the Gemini response is malformed, incomplete, or not a JSON object."""


# ---------------------------------------------------------------------------
# Client Implementation
# ---------------------------------------------------------------------------


class GeminiClient:
    """Minimal async Gemini REST API client returning parsed JSON objects.

    Retry policy:
    - Up to ``max_attempts`` total attempts (default: 3, i.e., 1 initial + 2 retries).
    - Retries only transient failures: HTTP 429/500/502/503/504, timeouts, and
      connection/network ``httpx.RequestError`` failures.
    - Never retries permanent 4xx errors (400/401/403/404), configuration errors,
      invalid JSON/response structures, or programming errors.
    - Uses exponential backoff with equal jitter capped by ``max_delay_s`` (default: 10s),
      respecting valid ``Retry-After`` headers (capped by ``max_delay_s``).
    - Enforces an overall wall-clock ``retry_budget_s`` (default: 60s) across all
      attempts and sleeps, clamping retry request timeouts to remaining budget so
      repeated 30s read timeouts cannot stall a stage indefinitely.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        timeout: httpx.Timeout | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        max_attempts: int = DEFAULT_MAX_ATTEMPTS,
        base_delay_s: float = DEFAULT_BASE_DELAY_S,
        max_delay_s: float = DEFAULT_MAX_DELAY_S,
        retry_budget_s: float = DEFAULT_RETRY_BUDGET_S,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        clock: Callable[[], float] | None = None,
        jitter: Callable[[], float] | None = None,
        utc_now: Callable[[], datetime] | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        if base_delay_s < 0:
            raise ValueError("base_delay_s must be non-negative.")
        if max_delay_s < 0:
            raise ValueError("max_delay_s must be non-negative.")
        if retry_budget_s <= 0:
            raise ValueError("retry_budget_s must be positive.")

        self._settings = settings
        self._timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
        self._transport = transport
        self._max_attempts = max_attempts
        self._base_delay_s = base_delay_s
        self._max_delay_s = max_delay_s
        self._retry_budget_s = retry_budget_s
        self._sleep = sleep
        self._clock = clock if clock is not None else time.monotonic
        self._jitter = jitter if jitter is not None else random.random
        self._utc_now = utc_now if utc_now is not None else (lambda: datetime.now(timezone.utc))

    def _compute_backoff_delay(self, attempt: int) -> float:
        """Compute bounded exponential backoff with equal jitter for a failed attempt."""
        exp_delay = min(self._max_delay_s, self._base_delay_s * (2 ** (attempt - 1)))
        sample = max(0.0, min(1.0, float(self._jitter())))
        return exp_delay * (0.5 + 0.5 * sample)

    def _compute_retry_decision(
        self,
        *,
        attempt: int,
        deadline: float,
        retry_after_header: str | None,
    ) -> tuple[bool, float, str | None]:
        """Determine whether another attempt should be scheduled within budget.

        Returns ``(should_retry, delay_s, exhaust_reason)``.
        """
        if attempt >= self._max_attempts:
            return False, 0.0, "max_attempts"

        remaining = deadline - self._clock()
        if remaining <= 0:
            return False, 0.0, "retry_budget_exceeded"

        parsed_retry_after = _parse_retry_after(
            retry_after_header,
            now_utc=self._utc_now(),
        )
        if parsed_retry_after is not None:
            delay = min(parsed_retry_after, self._max_delay_s)
        else:
            delay = self._compute_backoff_delay(attempt)

        if delay >= remaining:
            return False, 0.0, "retry_budget_exceeded"

        return True, delay, None

    async def generate_json(self, prompt: str) -> dict[str, Any]:
        """Send a prompt to Gemini and return a parsed JSON object (``dict``).

        - Rejects missing or whitespace-only API keys without making a network request.
        - Authenticates exclusively via the ``x-goog-api-key`` header.
        - Creates and closes an ``httpx.AsyncClient`` per call.
        - Retries bounded transient failures (HTTP 429/500/502/503/504, timeouts,
          and connection/network errors) within ``max_attempts`` and ``retry_budget_s``.
        - Rejects non-200 HTTP statuses, incomplete/blocked ``finishReason`` values,
          thought-only outputs, malformed JSON, JSON arrays, and JSON scalars.
        - Raises sanitised typed exceptions with no chained provider exceptions.
        """
        settings = self._settings if self._settings is not None else get_settings()

        if (
            not settings.GEMINI_API_KEY
            or not settings.GEMINI_API_KEY.get_secret_value().strip()
        ):
            raise GeminiConfigurationError(
                "Gemini API key is not configured."
            ) from None

        model = (settings.GEMINI_MODEL or "").strip()
        if not model:
            raise GeminiConfigurationError(
                "Gemini model is not configured."
            ) from None

        api_key = settings.GEMINI_API_KEY.get_secret_value().strip()
        url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
            },
        }

        client_kwargs: dict[str, Any] = {"timeout": self._timeout}
        if self._transport is not None:
            client_kwargs["transport"] = self._transport

        sleep_fn = self._sleep if self._sleep is not None else asyncio.sleep
        deadline = self._clock() + self._retry_budget_s
        response: httpx.Response | None = None

        async with httpx.AsyncClient(**client_kwargs) as client:
            for attempt in range(1, self._max_attempts + 1):
                post_kwargs: dict[str, Any] = {}
                if attempt > 1:
                    remaining_for_call = deadline - self._clock()
                    post_kwargs["timeout"] = _clamp_timeout(self._timeout, remaining_for_call)

                # Catch transport errors and handle/raise outside the except block so Python
                # does not attach the raw httpx exception (and its request/headers) to
                # __context__.
                attempt_response: httpx.Response | None = None
                transport_error: GeminiClientError | None = None
                try:
                    attempt_response = await client.post(
                        url,
                        json=payload,
                        headers=headers,
                        **post_kwargs,
                    )
                except httpx.TimeoutException:
                    transport_error = GeminiTimeoutError("Gemini API request timed out.")
                except httpx.RequestError:
                    transport_error = GeminiConnectionError("Gemini API connection failed.")

                if transport_error is not None:
                    should_retry, delay, exhaust_reason = self._compute_retry_decision(
                        attempt=attempt,
                        deadline=deadline,
                        retry_after_header=None,
                    )
                    if not should_retry:
                        logger.warning(
                            "Gemini API attempt %d/%d failed with %s; retries exhausted (reason=%s).",
                            attempt,
                            self._max_attempts,
                            type(transport_error).__name__,
                            exhaust_reason,
                        )
                        raise transport_error from None

                    logger.warning(
                        "Gemini API attempt %d/%d failed with %s; scheduling retry %d/%d in %.2fs.",
                        attempt,
                        self._max_attempts,
                        type(transport_error).__name__,
                        attempt + 1,
                        self._max_attempts,
                        delay,
                    )
                    await sleep_fn(delay)
                    if deadline - self._clock() <= 0:
                        logger.warning(
                            "Gemini API attempt %d/%d failed with %s; retries exhausted (reason=retry_budget_exceeded).",
                            attempt,
                            self._max_attempts,
                            type(transport_error).__name__,
                        )
                        raise transport_error from None
                    continue

                assert attempt_response is not None
                status_code = attempt_response.status_code

                if status_code == 200:
                    response = attempt_response
                    break

                if status_code == 429:
                    status_error: GeminiClientError = GeminiRateLimitError()
                else:
                    status_error = GeminiHTTPStatusError(
                        f"Gemini API request failed with HTTP status {status_code}.",
                        status_code=status_code,
                    )

                if status_code not in RETRYABLE_STATUS_CODES:
                    logger.warning(
                        "Gemini API attempt %d/%d failed with non-retryable HTTP %d; not retrying.",
                        attempt,
                        self._max_attempts,
                        status_code,
                    )
                    raise status_error from None

                should_retry, delay, exhaust_reason = self._compute_retry_decision(
                    attempt=attempt,
                    deadline=deadline,
                    retry_after_header=attempt_response.headers.get("retry-after"),
                )
                if not should_retry:
                    logger.warning(
                        "Gemini API attempt %d/%d failed with HTTP %d; retries exhausted (reason=%s).",
                        attempt,
                        self._max_attempts,
                        status_code,
                        exhaust_reason,
                    )
                    raise status_error from None

                logger.warning(
                    "Gemini API attempt %d/%d failed with HTTP %d; scheduling retry %d/%d in %.2fs.",
                    attempt,
                    self._max_attempts,
                    status_code,
                    attempt + 1,
                    self._max_attempts,
                    delay,
                )
                await sleep_fn(delay)
                if deadline - self._clock() <= 0:
                    logger.warning(
                        "Gemini API attempt %d/%d failed with HTTP %d; retries exhausted (reason=retry_budget_exceeded).",
                        attempt,
                        self._max_attempts,
                        status_code,
                    )
                    raise status_error from None

        assert response is not None

        # Parse HTTP body safely without retaining JSONDecodeError.__context__
        body: Any = None
        body_decode_failed = False
        try:
            body = response.json()
        except Exception:
            body_decode_failed = True

        if body_decode_failed or not isinstance(body, dict):
            logger.warning("Gemini API returned a malformed HTTP response body.")
            raise GeminiInvalidResponseError(
                "Gemini API returned a malformed response body."
            ) from None

        candidates = body.get("candidates")
        if (
            not isinstance(candidates, list)
            or not candidates
            or not isinstance(candidates[0], dict)
        ):
            logger.warning("Gemini API response contained no usable candidates.")
            raise GeminiInvalidResponseError(
                "Gemini API response contained no usable candidates."
            ) from None

        candidate = candidates[0]

        if "finishReason" in candidate and candidate["finishReason"] != "STOP":
            logger.warning("Gemini API response was incomplete or blocked.")
            raise GeminiInvalidResponseError(
                "Gemini API response was incomplete or blocked."
            ) from None

        content = candidate.get("content")
        if not isinstance(content, dict):
            logger.warning("Gemini API candidate content is missing or invalid.")
            raise GeminiInvalidResponseError(
                "Gemini API candidate content is missing or invalid."
            ) from None

        parts = content.get("parts")
        if not isinstance(parts, list) or not parts:
            logger.warning("Gemini API candidate parts are missing or empty.")
            raise GeminiInvalidResponseError(
                "Gemini API candidate parts are missing or empty."
            ) from None

        text_chunks: list[str] = []
        for part in parts:
            if not isinstance(part, dict):
                logger.warning("Gemini API candidate part is malformed.")
                raise GeminiInvalidResponseError(
                    "Gemini API candidate part is malformed."
                ) from None
            if part.get("thought") is True:
                continue
            text_val = part.get("text")
            if isinstance(text_val, str):
                text_chunks.append(text_val)

        joined_text = "".join(text_chunks)
        if not joined_text.strip():
            logger.warning("Gemini API response contained no usable text.")
            raise GeminiInvalidResponseError(
                "Gemini API response contained no usable text."
            ) from None

        # Parse joined model text as JSON without retaining JSONDecodeError.__context__
        parsed: Any = None
        json_decode_failed = False
        try:
            parsed = json.loads(joined_text)
        except (ValueError, TypeError):
            json_decode_failed = True

        if json_decode_failed:
            logger.warning("Gemini API model output was not valid JSON.")
            raise GeminiInvalidResponseError(
                "Gemini API returned invalid JSON content."
            ) from None

        if not isinstance(parsed, dict):
            logger.warning("Gemini API model JSON was not a JSON object.")
            raise GeminiInvalidResponseError(
                "Gemini API returned non-object JSON content."
            ) from None

        return parsed
