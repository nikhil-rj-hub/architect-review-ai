"""Reusable asynchronous Gemini REST API client.

Uses ``httpx.AsyncClient`` to match the asynchronous orchestrator and stage
execution model. Creates and closes an HTTP client per request, enforces
explicit timeouts, parses JSON object outputs, and raises sanitised typed
exceptions without retaining or logging sensitive data.
"""

from __future__ import annotations

import json
import logging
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
    """Minimal async Gemini REST API client returning parsed JSON objects."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        timeout: httpx.Timeout | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._settings = settings
        self._timeout = timeout if timeout is not None else DEFAULT_TIMEOUT
        self._transport = transport

    async def generate_json(self, prompt: str) -> dict[str, Any]:
        """Send a prompt to Gemini and return a parsed JSON object (``dict``).

        - Rejects missing or whitespace-only API keys without making a network request.
        - Authenticates exclusively via the ``x-goog-api-key`` header.
        - Creates and closes an ``httpx.AsyncClient`` per call.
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

        # Catch transport errors and raise outside the except block so Python
        # does not attach the raw httpx exception (and its request/headers) to
        # __context__.
        response: httpx.Response | None = None
        transport_error: GeminiClientError | None = None
        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException:
            logger.warning("Gemini API request timed out.")
            transport_error = GeminiTimeoutError("Gemini API request timed out.")
        except httpx.RequestError:
            logger.warning("Gemini API connection failed.")
            transport_error = GeminiConnectionError("Gemini API connection failed.")

        if transport_error is not None:
            raise transport_error from None

        assert response is not None
        status_code = response.status_code

        if status_code == 429:
            logger.warning("Gemini API rate limit exceeded (HTTP 429).")
            raise GeminiRateLimitError() from None

        if status_code != 200:
            logger.warning(
                "Gemini API returned unsuccessful HTTP status %d.",
                status_code,
            )
            raise GeminiHTTPStatusError(
                f"Gemini API request failed with HTTP status {status_code}.",
                status_code=status_code,
            ) from None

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
