"""Tests for Milestone 2.2.2: Reusable Async Gemini Client (app/llm/client.py).

All tests use httpx.MockTransport and injected Settings — no real .env file,
no live network requests, and no real Gemini API calls.
"""

from __future__ import annotations

import json
import logging
import traceback
from typing import Any

import httpx
import pytest

from app.core.settings import Settings
from app.llm.client import (
    DEFAULT_CONNECT_TIMEOUT_S,
    DEFAULT_POOL_TIMEOUT_S,
    DEFAULT_READ_TIMEOUT_S,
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
    """Ensure Settings never reads any real .env file during tests."""
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})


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
