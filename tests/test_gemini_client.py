"""Tests for Milestone 2.2.2: Reusable Async Gemini Client (app/llm/client.py).

All tests use httpx.MockTransport and injected Settings — no real .env file,
no live network requests, and no real Gemini API calls.
"""

from __future__ import annotations

import asyncio
import json
import logging
import traceback
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from app.core.settings import Settings
from app.llm.client import (
    DEFAULT_BASE_DELAY_S,
    DEFAULT_CONNECT_TIMEOUT_S,
    DEFAULT_MAX_ATTEMPTS,
    DEFAULT_MAX_DELAY_S,
    DEFAULT_POOL_TIMEOUT_S,
    DEFAULT_READ_TIMEOUT_S,
    DEFAULT_RETRY_BUDGET_S,
    DEFAULT_WRITE_TIMEOUT_S,
    GEMINI_API_BASE,
    GeminiClient,
    GeminiClientError,
    GeminiConfigurationError,
    GeminiConnectionError,
    GeminiHTTPStatusError,
    GeminiInvalidResponseError,
    GeminiRateLimitError,
    GeminiTimeoutError,
)


# ---------------------------------------------------------------------------
# Helpers & Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def prevent_env_file_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure Settings never reads any real .env file and existing tests never sleep."""
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})

    async def _instant_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr("app.llm.client.asyncio.sleep", _instant_sleep)


def _make_settings(
    api_key: str | None = "test-dummy-key-123",
    model: str = "gemini-3.1-flash-lite",
) -> Settings:
    return Settings(GEMINI_API_KEY=api_key, GEMINI_MODEL=model)


def _ok_gemini_body(
    parts: list[dict[str, Any]],
    *,
    finish_reason: str | None = "STOP",
    include_finish_reason: bool = True,
) -> dict[str, Any]:
    candidate: dict[str, Any] = {
        "content": {
            "role": "model",
            "parts": parts,
        }
    }
    if include_finish_reason:
        candidate["finishReason"] = finish_reason
    return {"candidates": [candidate]}


class TrackingMockTransport(httpx.MockTransport):
    """MockTransport subclass that records lifecycle close calls."""

    def __init__(self, handler: Any) -> None:
        super().__init__(handler)
        self.aclose_count = 0

    async def aclose(self) -> None:
        self.aclose_count += 1
        await super().aclose()


# ---------------------------------------------------------------------------
# 1. Success & Request Contract
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_successful_json_object_and_request_contract():
    """1 & 5. Returns parsed JSON dict and sends correct URL, header, and JSON config."""
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["query"] = request.url.query
        captured["headers"] = dict(request.headers)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json=_ok_gemini_body([{"text": '{"requirements": ["natural light"], "count": 1}'}]),
        )

    settings = _make_settings(api_key="dummy-key-abc", model="gemini-test-model")
    client = GeminiClient(settings=settings, transport=httpx.MockTransport(handler))

    result = await client.generate_json("Extract requirements from this brief.")

    assert result == {"requirements": ["natural light"], "count": 1}
    assert captured["method"] == "POST"
    assert captured["url"] == f"{GEMINI_API_BASE}/models/gemini-test-model:generateContent"
    assert "dummy-key-abc" not in captured["url"]
    assert captured["query"] == b""
    assert captured["headers"]["x-goog-api-key"] == "dummy-key-abc"
    assert captured["headers"]["content-type"] == "application/json"
    assert captured["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert captured["body"]["contents"] == [
        {"parts": [{"text": "Extract requirements from this brief."}]}
    ]
    assert "dummy-key-abc" not in json.dumps(captured["body"])


# ---------------------------------------------------------------------------
# 2–4. Configuration & Missing Key
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize("bad_key", [None, "", "   ", "\t\n  "])
async def test_missing_or_whitespace_api_key_rejected_without_request(bad_key: str | None):
    """2, 3, 4. Missing or whitespace-only API key raises GeminiConfigurationError and sends no request."""
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json=_ok_gemini_body([{"text": "{}"}]))

    settings = _make_settings(api_key=bad_key)
    client = GeminiClient(settings=settings, transport=httpx.MockTransport(handler))

    with pytest.raises(GeminiConfigurationError) as exc_info:
        await client.generate_json("Hello")

    assert called is False
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


# ---------------------------------------------------------------------------
# 6–8. Multi-part joining, thought filtering, and finishReason enforcement
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_multiple_text_parts_joined_correctly():
    """6. Multiple non-thought text parts in candidate 0 are concatenated before JSON parsing."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ok_gemini_body(
                [
                    {"text": '{"status": '},
                    {"text": '"ok", '},
                    {"text": '"items": [1, 2]}'},
                ]
            ),
        )

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    result = await client.generate_json("Split response test")
    assert result == {"status": "ok", "items": [1, 2]}


@pytest.mark.anyio
async def test_thought_parts_ignored():
    """7. Parts marked thought=True are ignored; thought-only responses are rejected."""
    def handler_mixed(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ok_gemini_body(
                [
                    {"thought": True, "text": "Let me think... not valid JSON {"},
                    {"text": '{"answer": 42}'},
                ]
            ),
        )

    client_mixed = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler_mixed),
    )
    assert await client_mixed.generate_json("Think first") == {"answer": 42}

    # Thought-only candidate must be rejected
    def handler_thought_only(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ok_gemini_body([{"thought": True, "text": '{"answer": 42}'}]),
        )

    client_thought_only = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler_thought_only),
    )
    with pytest.raises(GeminiInvalidResponseError):
        await client_thought_only.generate_json("Only thoughts")


@pytest.mark.anyio
@pytest.mark.parametrize("finish_reason", ["MAX_TOKENS", "SAFETY", "RECITATION", "OTHER", "", None])
async def test_non_stop_finish_reason_rejected_even_if_valid_json(finish_reason: str | None):
    """8. Non-STOP finishReason is rejected even when candidate text is valid JSON."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ok_gemini_body([{"text": '{"ok": true}'}], finish_reason=finish_reason),
        )

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiInvalidResponseError):
        await client.generate_json("Truncated or blocked")


@pytest.mark.anyio
async def test_absent_finish_reason_allowed_when_json_valid():
    """When finishReason key is absent, valid candidate JSON object is accepted."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ok_gemini_body([{"text": '{"ok": true}'}], include_finish_reason=False),
        )

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    assert await client.generate_json("No finish reason") == {"ok": True}


# ---------------------------------------------------------------------------
# 9–14. Invalid Response Shapes & Malformed Payloads
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize("non_object_json", ["[1, 2, 3]", '"just a string"', "123", "true", "null"])
async def test_non_object_json_rejected(non_object_json: str):
    """9. Valid JSON arrays and scalars are rejected with GeminiInvalidResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ok_gemini_body([{"text": non_object_json}]),
        )

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiInvalidResponseError):
        await client.generate_json("Return non-object")


@pytest.mark.anyio
async def test_malformed_model_json_rejected():
    """10. Malformed JSON in model text raises GeminiInvalidResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_ok_gemini_body([{"text": '{"unclosed": [1, 2'}]),
        )

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiInvalidResponseError):
        await client.generate_json("Malformed JSON")


@pytest.mark.anyio
@pytest.mark.parametrize("raw_content", [b"<html>not json</html>", b"[1, 2, 3]", b""])
async def test_malformed_or_empty_http_body_rejected(raw_content: bytes):
    """11 & 14. Malformed HTTP body, non-dict body, or empty body raises GeminiInvalidResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=raw_content)

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiInvalidResponseError):
        await client.generate_json("Bad HTTP body")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"candidates": []},
        {"candidates": "not-a-list"},
        {"candidates": ["not-a-dict"]},
    ],
)
async def test_missing_or_invalid_candidates_rejected(payload: dict[str, Any]):
    """12. Missing or unusable candidates raise GeminiInvalidResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiInvalidResponseError):
        await client.generate_json("Missing candidates")


@pytest.mark.anyio
@pytest.mark.parametrize(
    "payload",
    [
        {"candidates": [{"finishReason": "STOP"}]},
        {"candidates": [{"finishReason": "STOP", "content": {}}]},
        {"candidates": [{"finishReason": "STOP", "content": {"parts": []}}]},
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"inlineData": {}}]}}]},
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": ""}]}}]},
        {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": "   \n\t "}]}}]},
    ],
)
async def test_missing_or_empty_text_rejected(payload: dict[str, Any]):
    """13 & 14. Missing content/parts/text or whitespace-only text raises GeminiInvalidResponseError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiInvalidResponseError):
        await client.generate_json("Missing text")


# ---------------------------------------------------------------------------
# 15–17. HTTP Status Mapping
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_http_429_raises_rate_limit_error():
    """15. HTTP 429 maps to GeminiRateLimitError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Quota exceeded"}})

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiRateLimitError) as exc_info:
        await client.generate_json("Rate limited")

    assert isinstance(exc_info.value, GeminiClientError)
    assert exc_info.value.status_code == 429


@pytest.mark.anyio
async def test_http_500_raises_http_status_error():
    """16. HTTP 500 maps to GeminiHTTPStatusError with status_code=500."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "Internal error"}})

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiHTTPStatusError) as exc_info:
        await client.generate_json("Server error")

    assert exc_info.value.status_code == 500
    assert "500" in str(exc_info.value)


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [204, 400, 401, 403, 404, 502, 503])
async def test_other_non_200_statuses_raise_http_status_error(status_code: int):
    """17. Non-200, non-429 statuses map to GeminiHTTPStatusError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, content=b"error")

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiHTTPStatusError) as exc_info:
        await client.generate_json("Non-200 status")

    assert exc_info.value.status_code == status_code
    assert str(status_code) in str(exc_info.value)


# ---------------------------------------------------------------------------
# 18–20. Timeouts & Connection Errors
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc_cls",
    [
        httpx.ConnectTimeout,
        httpx.ReadTimeout,
        httpx.WriteTimeout,
        httpx.PoolTimeout,
    ],
)
async def test_all_httpx_timeouts_map_to_gemini_timeout_error(exc_cls: type[httpx.TimeoutException]):
    """18 & 19. Connect, read, write, and pool timeouts all map to GeminiTimeoutError."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_cls("timed out", request=request)

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiTimeoutError) as exc_info:
        await client.generate_json("Timeout test")

    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc_cls",
    [
        httpx.ConnectError,
        httpx.NetworkError,
        httpx.RemoteProtocolError,
    ],
)
async def test_other_request_errors_map_to_gemini_connection_error(exc_cls: type[httpx.RequestError]):
    """20. Non-timeout httpx.RequestError instances map to GeminiConnectionError."""
    def handler(request: httpx.Request) -> httpx.Response:
        raise exc_cls("connection failed", request=request)

    client = GeminiClient(settings=_make_settings(), transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiConnectionError) as exc_info:
        await client.generate_json("Connection error test")

    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None


# ---------------------------------------------------------------------------
# 21. Client Lifecycle & Timeout Configuration
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_client_lifecycle_and_explicit_timeout_configuration():
    """21. AsyncClient is created/closed per call and applies explicit connect/read/write/pool timeouts."""
    seen_timeouts: list[dict[str, Any]] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(dict(request.extensions.get("timeout", {})))
        return httpx.Response(200, json=_ok_gemini_body([{"text": '{"ok": true}'}]))

    ok_transport = TrackingMockTransport(ok_handler)
    client = GeminiClient(settings=_make_settings(), transport=ok_transport)

    assert await client.generate_json("Call 1") == {"ok": True}
    assert ok_transport.aclose_count == 1
    assert seen_timeouts[0] == {
        "connect": DEFAULT_CONNECT_TIMEOUT_S,
        "read": DEFAULT_READ_TIMEOUT_S,
        "write": DEFAULT_WRITE_TIMEOUT_S,
        "pool": DEFAULT_POOL_TIMEOUT_S,
    }

    # Verify client is also closed on error
    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("read timed out", request=request)

    fail_transport = TrackingMockTransport(fail_handler)
    custom_timeout = httpx.Timeout(connect=2.0, read=5.0, write=3.0, pool=4.0)
    failing_client = GeminiClient(
        settings=_make_settings(),
        timeout=custom_timeout,
        transport=fail_transport,
    )
    with pytest.raises(GeminiTimeoutError):
        await failing_client.generate_json("Call 2")

    assert fail_transport.aclose_count == 1


# ---------------------------------------------------------------------------
# 22. Security & Secret Leakage Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    "scenario,expected_exc",
    [
        ("http_500", GeminiHTTPStatusError),
        ("http_429", GeminiRateLimitError),
        ("invalid_http_body", GeminiInvalidResponseError),
        ("invalid_model_json", GeminiInvalidResponseError),
        ("timeout", GeminiTimeoutError),
        ("connection", GeminiConnectionError),
    ],
)
async def test_secrets_never_leaked_in_exceptions_tracebacks_attributes_or_logs(
    scenario: str,
    expected_exc: type[GeminiClientError],
    caplog: pytest.LogCaptureFixture,
):
    """22. API key, prompt, and raw provider response never leak via str/repr/traceback/attrs/logs."""
    secret_api_key = "SUPER_SECRET_GEMINI_KEY_999888777"
    secret_prompt = "CONFIDENTIAL_CLIENT_BRIEF_SENTINEL_112233"
    secret_raw_body = "RAW_PROVIDER_RESPONSE_SECRET_445566"

    def handler(request: httpx.Request) -> httpx.Response:
        if scenario == "http_500":
            return httpx.Response(500, text=f"upstream failure: {secret_raw_body} key={secret_api_key}")
        if scenario == "http_429":
            return httpx.Response(429, text=f"quota exceeded: {secret_raw_body} key={secret_api_key}")
        if scenario == "invalid_http_body":
            return httpx.Response(200, content=f"not-json {secret_raw_body}".encode("utf-8"))
        if scenario == "invalid_model_json":
            return httpx.Response(
                200,
                json=_ok_gemini_body([{"text": f"broken json {{{secret_raw_body}"}]),
            )
        if scenario == "timeout":
            raise httpx.ConnectTimeout(
                f"timeout with {secret_api_key} and {secret_raw_body}",
                request=request,
            )
        raise httpx.ConnectError(
            f"conn error with {secret_api_key} and {secret_raw_body}",
            request=request,
        )

    settings = _make_settings(api_key=secret_api_key)
    client = GeminiClient(settings=settings, transport=httpx.MockTransport(handler))

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(expected_exc) as exc_info:
            await client.generate_json(secret_prompt)

    exc = exc_info.value
    formatted_tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    exc_attrs_repr = repr(vars(exc))

    # No chained original exceptions retained on raised error
    assert exc.__cause__ is None
    assert exc.__context__ is None

    for secret in (secret_api_key, secret_prompt, secret_raw_body):
        assert secret not in str(exc)
        assert secret not in repr(exc)
        assert secret not in exc_attrs_repr
        assert secret not in formatted_tb
        assert secret not in caplog.text


# ---------------------------------------------------------------------------
# 23. Milestone 2.3.5 — Bounded Retries, Backoff, Retry-After, and Budget
# ---------------------------------------------------------------------------


class _FakeClock:
    """Deterministic monotonic clock advancing explicitly on simulated waits."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    async def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay


@pytest.mark.anyio
async def test_retry_1_first_503_then_second_succeeds(caplog: pytest.LogCaptureFixture):
    """Retry 1: First attempt returns 503, second attempt returns 200 and succeeds."""
    attempts = 0
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(200, json=_ok_gemini_body([{"text": '{"ok": true}'}]))

    client = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
        jitter=lambda: 0.5,
    )

    with caplog.at_level(logging.WARNING, logger="app.llm.client"):
        result = await client.generate_json("Transient 503 test")

    assert result == {"ok": True}
    assert attempts == 2
    assert clock.sleeps == [pytest.approx(DEFAULT_BASE_DELAY_S * 0.75)]
    assert "attempt 1/3" in caplog.text
    assert "503" in caplog.text
    assert "scheduling retry 2/3" in caplog.text


@pytest.mark.anyio
async def test_retry_2_two_503s_then_third_succeeds():
    """Retry 2: First two attempts return 503, third succeeds with exponential backoff."""
    attempts = 0
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(200, json=_ok_gemini_body([{"text": '{"recovered": 3}'}]))

    client = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
        jitter=lambda: 1.0,
    )

    result = await client.generate_json("Two 503s then success")

    assert result == {"recovered": 3}
    assert attempts == 3
    assert clock.sleeps == [
        pytest.approx(DEFAULT_BASE_DELAY_S),
        pytest.approx(DEFAULT_BASE_DELAY_S * 2.0),
    ]


@pytest.mark.anyio
async def test_retry_3_all_three_503s_exhaust_and_raise_http_status_error(
    caplog: pytest.LogCaptureFixture,
):
    """Retry 3: All 3 attempts return 503 -> stops at max_attempts and raises GeminiHTTPStatusError(503)."""
    attempts = 0
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="Service Unavailable")

    client = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
        jitter=lambda: 0.0,
    )

    with caplog.at_level(logging.WARNING, logger="app.llm.client"):
        with pytest.raises(GeminiHTTPStatusError) as exc_info:
            await client.generate_json("Persistent 503")

    assert attempts == DEFAULT_MAX_ATTEMPTS == 3
    assert len(clock.sleeps) == 2
    assert exc_info.value.status_code == 503
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert "attempt 3/3" in caplog.text
    assert "retries exhausted" in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("transient_status", [429, 500, 502, 504])
async def test_retry_4_http_429_and_5xx_retry_and_succeed(transient_status: int):
    """Retry 4: HTTP 429 (and 500/502/504) retries and succeeds."""
    attempts = 0
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(transient_status, text="Transient error")
        return httpx.Response(200, json=_ok_gemini_body([{"text": '{"status": "recovered"}'}]))

    client = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
        jitter=lambda: 0.5,
    )

    result = await client.generate_json("Transient status test")

    assert result == {"status": "recovered"}
    assert attempts == 2
    assert len(clock.sleeps) == 1


@pytest.mark.anyio
async def test_retry_5_http_400_does_not_retry(caplog: pytest.LogCaptureFixture):
    """Retry 5: HTTP 400 fails immediately without retrying."""
    attempts = 0
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, text="Bad Request")

    client = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
    )

    with caplog.at_level(logging.WARNING, logger="app.llm.client"):
        with pytest.raises(GeminiHTTPStatusError) as exc_info:
            await client.generate_json("Bad request")

    assert attempts == 1
    assert clock.sleeps == []
    assert exc_info.value.status_code == 400
    assert "not retrying" in caplog.text


@pytest.mark.anyio
@pytest.mark.parametrize("status_code", [401, 403, 404])
async def test_retry_6_http_401_403_404_do_not_retry(status_code: int):
    """Retry 6: Permanent 4xx statuses (401/403/404) do not retry."""
    attempts = 0
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(status_code, text="Permanent client error")

    client = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
    )

    with pytest.raises(GeminiHTTPStatusError) as exc_info:
        await client.generate_json("Auth/client error")

    assert attempts == 1
    assert clock.sleeps == []
    assert exc_info.value.status_code == status_code


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response_factory",
    [
        lambda: httpx.Response(200, content=b"not-valid-http-json"),
        lambda: httpx.Response(200, json=_ok_gemini_body([{"text": "{broken-model-json"}])),
        lambda: httpx.Response(200, json={"candidates": []}),
        lambda: httpx.Response(200, json=_ok_gemini_body([{"text": "[1, 2, 3]"}])),
    ],
)
async def test_retry_7_invalid_json_and_structure_do_not_retry(response_factory: Any):
    """Retry 7: Invalid JSON and malformed Gemini response structures never retry."""
    attempts = 0
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return response_factory()

    client = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
    )

    with pytest.raises(GeminiInvalidResponseError):
        await client.generate_json("Invalid JSON test")

    assert attempts == 1
    assert clock.sleeps == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "exc_cls",
    [httpx.ConnectError, httpx.NetworkError, httpx.RemoteProtocolError],
)
async def test_retry_8_connection_error_retries_and_succeeds(exc_cls: type[httpx.RequestError]):
    """Retry 8: Connection/network errors retry and succeed on recovery."""
    attempts = 0
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise exc_cls("temporary network failure", request=request)
        return httpx.Response(200, json=_ok_gemini_body([{"text": '{"connected": true}'}]))

    client = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
        jitter=lambda: 0.5,
    )

    result = await client.generate_json("Connection retry test")

    assert result == {"connected": True}
    assert attempts == 2
    assert len(clock.sleeps) == 1


@pytest.mark.anyio
async def test_retry_9_timeout_retries_within_budget_and_stops_when_budget_exhausted(
    caplog: pytest.LogCaptureFixture,
):
    """Retry 9: Timeouts retry within budget, clamp retry timeout, and stop once retry_budget_s is exhausted."""
    # Part A: Fast timeout recovers on attempt 2
    attempts_a = 0
    clock_a = _FakeClock()

    def fast_timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_a
        attempts_a += 1
        clock_a.advance(5.0)
        if attempts_a == 1:
            raise httpx.ConnectTimeout("connect timed out", request=request)
        return httpx.Response(200, json=_ok_gemini_body([{"text": '{"ok": true}'}]))

    client_a = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(fast_timeout_handler),
        sleep=clock_a.sleep,
        clock=clock_a,
        jitter=lambda: 1.0,
    )
    assert await client_a.generate_json("Fast timeout") == {"ok": True}
    assert attempts_a == 2

    # Part B: Slow 30s ReadTimeouts exhaust the 60s retry budget after 2 attempts (never waits for 3rd 30s call)
    attempts_b = 0
    seen_read_timeouts: list[float | None] = []
    clock_b = _FakeClock(start=0.0)

    def slow_timeout_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_b
        attempts_b += 1
        req_timeout = request.extensions.get("timeout", {})
        read_t = req_timeout.get("read")
        seen_read_timeouts.append(read_t)
        # Simulate the request consuming its full read timeout
        clock_b.advance(read_t if read_t is not None else DEFAULT_READ_TIMEOUT_S)
        raise httpx.ReadTimeout("read timed out", request=request)

    client_b = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(slow_timeout_handler),
        retry_budget_s=DEFAULT_RETRY_BUDGET_S,
        sleep=clock_b.sleep,
        clock=clock_b,
        jitter=lambda: 1.0,
    )

    with caplog.at_level(logging.WARNING, logger="app.llm.client"):
        with pytest.raises(GeminiTimeoutError) as exc_info:
            await client_b.generate_json("Slow timeout budget test")

    assert attempts_b == 2
    assert clock_b.sleeps == [pytest.approx(1.0)]
    # Attempt 1 used full 30s read timeout; attempt 2 was clamped to remaining 29.0s budget
    assert seen_read_timeouts == [pytest.approx(30.0), pytest.approx(29.0)]
    assert clock_b.now == pytest.approx(DEFAULT_RETRY_BUDGET_S)
    assert exc_info.value.__cause__ is None
    assert exc_info.value.__context__ is None
    assert "retry_budget_exceeded" in caplog.text


@pytest.mark.anyio
async def test_retry_10_retry_after_header_numeric_and_http_date_respected():
    """Retry 10: Valid Retry-After headers (delay-seconds and HTTP-date) control retry delay."""
    # Numeric Retry-After
    attempts_num = 0
    clock_num = _FakeClock()

    def numeric_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_num
        attempts_num += 1
        if attempts_num == 1:
            return httpx.Response(429, headers={"Retry-After": "4"}, text="Rate limited")
        return httpx.Response(200, json=_ok_gemini_body([{"text": '{"ok": "numeric"}'}]))

    client_num = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(numeric_handler),
        sleep=clock_num.sleep,
        clock=clock_num,
        jitter=lambda: 0.0,
    )
    assert await client_num.generate_json("Numeric Retry-After") == {"ok": "numeric"}
    assert clock_num.sleeps == [pytest.approx(4.0)]

    # HTTP-date Retry-After
    fixed_now = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    retry_date = format_datetime(fixed_now + timedelta(seconds=6), usegmt=True)
    attempts_date = 0
    clock_date = _FakeClock()

    def date_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_date
        attempts_date += 1
        if attempts_date == 1:
            return httpx.Response(503, headers={"Retry-After": retry_date}, text="Overloaded")
        return httpx.Response(200, json=_ok_gemini_body([{"text": '{"ok": "date"}'}]))

    client_date = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(date_handler),
        sleep=clock_date.sleep,
        clock=clock_date,
        utc_now=lambda: fixed_now,
    )
    assert await client_date.generate_json("HTTP-date Retry-After") == {"ok": "date"}
    assert clock_date.sleeps == [pytest.approx(6.0)]


@pytest.mark.anyio
@pytest.mark.parametrize("invalid_retry_after", ["", "   ", "-5", "abc", "NaN", "inf", "-inf"])
async def test_retry_11a_invalid_retry_after_falls_back_safely_to_backoff(
    invalid_retry_after: str,
):
    """Retry 11a: Invalid Retry-After values fall back safely to bounded exponential backoff."""
    attempts = 0
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                503,
                headers={"Retry-After": invalid_retry_after},
                text="Unavailable",
            )
        return httpx.Response(200, json=_ok_gemini_body([{"text": '{"ok": true}'}]))

    client = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
        jitter=lambda: 0.5,
    )
    assert await client.generate_json("Invalid Retry-After") == {"ok": True}
    assert attempts == 2
    assert clock.sleeps == [pytest.approx(DEFAULT_BASE_DELAY_S * 0.75)]


@pytest.mark.anyio
async def test_retry_11b_excessive_retry_after_is_capped_and_respects_budget():
    """Retry 11b: Excessive Retry-After is capped to max_delay_s and never exceeds retry_budget_s."""
    # Part A: Excessive Retry-After capped to max_delay_s when within budget
    attempts_a = 0
    clock_a = _FakeClock()

    def excessive_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_a
        attempts_a += 1
        if attempts_a == 1:
            return httpx.Response(429, headers={"Retry-After": "3600"}, text="Rate limited")
        return httpx.Response(200, json=_ok_gemini_body([{"text": '{"ok": "capped"}'}]))

    client_a = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(excessive_handler),
        max_delay_s=DEFAULT_MAX_DELAY_S,
        sleep=clock_a.sleep,
        clock=clock_a,
    )
    assert await client_a.generate_json("Excessive Retry-After") == {"ok": "capped"}
    assert clock_a.sleeps == [pytest.approx(DEFAULT_MAX_DELAY_S)]

    # Part B: When Retry-After delay exceeds remaining budget, exhaust immediately without sleeping
    attempts_b = 0
    clock_b = _FakeClock()

    def budget_too_small_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_b
        attempts_b += 1
        return httpx.Response(429, headers={"Retry-After": "8"}, text="Rate limited")

    client_b = GeminiClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(budget_too_small_handler),
        retry_budget_s=5.0,
        sleep=clock_b.sleep,
        clock=clock_b,
    )
    with pytest.raises(GeminiRateLimitError):
        await client_b.generate_json("Budget smaller than Retry-After")

    assert attempts_b == 1
    assert clock_b.sleeps == []


@pytest.mark.anyio
async def test_retry_12_no_secrets_prompts_or_bodies_in_retry_logs(
    caplog: pytest.LogCaptureFixture,
):
    """Retry 12: Retry and exhaustion logs never contain API keys, prompts, or raw response bodies."""
    secret_key = "GEMINI_RETRY_SECRET_KEY_123456"
    secret_prompt = "CONFIDENTIAL_RETRY_PROMPT_CLIENT_BRIEF_7890"
    secret_body = "RAW_GEMINI_503_BODY_SENSITIVE_XYZ"
    clock = _FakeClock()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            headers={"Retry-After": "1"},
            text=f"upstream error: {secret_body} key={secret_key}",
        )

    client = GeminiClient(
        settings=_make_settings(api_key=secret_key),
        transport=httpx.MockTransport(handler),
        sleep=clock.sleep,
        clock=clock,
    )

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(GeminiHTTPStatusError) as exc_info:
            await client.generate_json(secret_prompt)

    assert exc_info.value.status_code == 503
    assert "attempt 1/3" in caplog.text
    assert "attempt 2/3" in caplog.text
    assert "attempt 3/3" in caplog.text
    assert "retries exhausted" in caplog.text
    for secret in (secret_key, secret_prompt, secret_body):
        assert secret not in caplog.text
        assert secret not in str(exc_info.value)


@pytest.mark.anyio
async def test_retry_cancellation_propagates_and_closes_client():
    """CancelledError during retry backoff propagates immediately and closes transport."""
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503, text="Service Unavailable")

    async def cancelling_sleep(_delay: float) -> None:
        raise asyncio.CancelledError()

    transport = TrackingMockTransport(handler)
    client = GeminiClient(
        settings=_make_settings(),
        transport=transport,
        sleep=cancelling_sleep,
    )

    with pytest.raises(asyncio.CancelledError):
        await client.generate_json("Cancel during backoff")

    assert attempts == 1
    assert transport.aclose_count == 1
