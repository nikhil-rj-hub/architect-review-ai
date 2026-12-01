"""Tests for Milestone 2.2.9: Application-level API authentication (require_api_key).

Covers all 14 required scenarios:
1. Missing key in production -> 401 (configured) or 503 (unconfigured)
2. Incorrect X-API-Key -> 401
3. Correct X-API-Key -> request proceeds
4. Correct Bearer token -> request proceeds
5. Empty and malformed credentials -> 401
6. Conflicting credentials across both headers -> 401 (identical valid key -> proceeds)
7. Explicit development with no configured key -> allowed with warning
8. Development with configured key -> authentication required
9. Production with unset/blank key -> fail closed with 503
10. Unknown environment -> fail closed (503 when unset, 401 when missing/wrong)
11. All three review endpoints protected (POST /v1/reviews, GET /v1/reviews/{id}, POST /decisions)
12. GET /health remains public without credentials
13. Authentication failures never enqueue background reviews or invoke Gemini
14. No secret or supplied credential appears in logs, HTTP responses, or DB events

All tests use isolated temporary SQLite databases, explicit Settings, and fakes.
No test reads a real .env file or makes any live Gemini API call.
"""

from __future__ import annotations

import logging
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.core import settings as settings_module
from app.core.runner import get_review_runner, reset_review_runner
from app.core.schemas_input import ReviewRequest
from app.core.schemas_result import (
    ConfidenceLabel,
    EvidenceItem,
    EvidenceType,
    Finding,
    FindingCategory,
    GateStatus,
    ReviewResult,
    Severity,
)
from app.core.settings import Settings, get_settings
from app.db.models import Base, ReviewRun, ReviewStatus
from app.db.persistence import create_review, save_results, update_status
from app.db.session import create_app_engine, get_db, reset_engine
from app.main import app

TEST_APP_KEY = "test-app-api-key-9f8e7d6c5b4a"
WRONG_SUPPLIED_KEY = "wrong-supplied-secret-xyz123"
FAKE_GEMINI_KEY = "AIzaSyFakeGeminiKeyNeverLeak0001"


class _RecordingRunner:
    """In-memory runner recording any enqueue() calls without executing Gemini."""

    def __init__(self) -> None:
        self.enqueued_ids: list[str] = []

    def enqueue(self, run_id: str) -> None:
        self.enqueued_ids.append(run_id)

    async def recover_on_startup(self) -> tuple[list[str], list[str]]:
        return [], []

    async def shutdown(self) -> None:
        return None


def _seed_awaiting_approval_run(session: Session) -> str:
    """Seed one ReviewRun in awaiting_approval status with one eligible finding."""
    run = create_review(session, ReviewRequest(brief="Seeded brief for auth testing."))
    run_id = run.id
    update_status(session, run_id, ReviewStatus.RUNNING)
    finding = Finding(
        id="F-AUTH-1",
        title="Approval test finding",
        description="High-severity finding requiring approval.",
        category=FindingCategory.CIRCULATION,
        severity=Severity.HIGH,
        design_consequence="Affects circulation.",
        recommended_action="Confirm layout.",
        confidence=ConfidenceLabel.HIGH,
        evidence=[
            EvidenceItem(
                type=EvidenceType.VERIFIED,
                source="floor_plan.doors[0]",
                detail="width_m=0.72",
            )
        ],
        requires_approval=True,
        gate_status=GateStatus.PASSED,
    )
    save_results(session, run_id, ReviewResult(findings=[finding]))
    update_status(session, run_id, ReviewStatus.AWAITING_APPROVAL)
    return run_id


@pytest.fixture
def auth_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated temporary SQLite DB, recording runner, and helper to configure Settings."""
    monkeypatch.setattr(Settings, "model_config", {"env_file": None, "extra": "ignore"})
    monkeypatch.delenv("APP_ENV", raising=False)
    monkeypatch.delenv("APP_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    reset_engine()
    reset_review_runner()
    app.dependency_overrides.clear()

    db_file = tmp_path / "auth_test.db"
    db_url = f"sqlite:///{db_file}"
    engine = create_app_engine(db_url)
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    runner = _RecordingRunner()

    def _override_get_db() -> Generator[Session, None, None]:
        session = session_factory()
        try:
            yield session
        finally:
            session.close()

    def _configure(
        *,
        app_env: str = "production",
        app_api_key: str | None = TEST_APP_KEY,
        gemini_api_key: str | None = FAKE_GEMINI_KEY,
    ) -> Settings:
        s = Settings(
            APP_ENV=app_env,
            APP_API_KEY=app_api_key,
            DATABASE_URL=db_url,
            GEMINI_API_KEY=gemini_api_key,
        )
        settings_module._settings = s
        app.dependency_overrides[get_settings] = lambda: s
        return s

    _configure()
    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_review_runner] = lambda: runner

    yield session_factory, runner, _configure

    app.dependency_overrides.clear()
    reset_review_runner()
    engine.dispose()
    reset_engine()
    settings_module._settings = None


# ---------------------------------------------------------------------------
# 1–4. Missing, incorrect, valid X-API-Key, and valid Bearer token
# ---------------------------------------------------------------------------


def test_1_missing_key_in_production_returns_401_when_configured(auth_env):
    """1a. Missing credentials in production with configured key -> 401."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    with TestClient(app) as client:
        resp = client.post("/v1/reviews", json={"brief": "Modern residential home."})

    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"
    assert runner.enqueued_ids == []


def test_2_incorrect_x_api_key_returns_401(auth_env):
    """2. Incorrect X-API-Key -> 401."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/reviews",
            json={"brief": "Modern residential home."},
            headers={"X-API-Key": WRONG_SUPPLIED_KEY},
        )

    assert resp.status_code == 401
    assert runner.enqueued_ids == []


def test_3_correct_x_api_key_allows_request(auth_env):
    """3. Correct X-API-Key -> request proceeds."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/reviews",
            json={"brief": "Modern residential home."},
            headers={"X-API-Key": TEST_APP_KEY},
        )

    assert resp.status_code == 201
    run_id = resp.json()["run_id"]
    assert runner.enqueued_ids == [run_id]


def test_4_correct_bearer_token_allows_request(auth_env):
    """4. Correct Authorization: Bearer <key> -> request proceeds."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/reviews",
            json={"brief": "Modern residential home."},
            headers={"Authorization": f"Bearer {TEST_APP_KEY}"},
        )

    assert resp.status_code == 201
    assert runner.enqueued_ids == [resp.json()["run_id"]]


# ---------------------------------------------------------------------------
# 5–6. Empty, malformed, and conflicting credentials
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": ""},
        {"X-API-Key": "   \t  "},
        {"X-API-Key": f"{TEST_APP_KEY} extra"},
        {"Authorization": ""},
        {"Authorization": "   "},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer   "},
        {"Authorization": f"Basic {TEST_APP_KEY}"},
        {"Authorization": f"Token {TEST_APP_KEY}"},
        {"Authorization": f"Bearer {TEST_APP_KEY} extra"},
    ],
)
def test_5_empty_and_malformed_credentials_rejected_with_401(auth_env, headers: dict[str, str]):
    """5. Empty and malformed X-API-Key / Authorization values -> 401."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/reviews",
            json={"brief": "Malformed header test."},
            headers=headers,
        )

    assert resp.status_code == 401
    assert runner.enqueued_ids == []


@pytest.mark.parametrize(
    "headers",
    [
        {"X-API-Key": TEST_APP_KEY, "Authorization": f"Bearer {WRONG_SUPPLIED_KEY}"},
        {"X-API-Key": WRONG_SUPPLIED_KEY, "Authorization": f"Bearer {TEST_APP_KEY}"},
        {"X-API-Key": TEST_APP_KEY, "Authorization": "Basic malformed"},
        {"X-API-Key": "", "Authorization": f"Bearer {TEST_APP_KEY}"},
    ],
)
def test_6_conflicting_dual_headers_rejected_with_401(auth_env, headers: dict[str, str]):
    """6a. Both headers supplied with conflicting or invalid values -> 401."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/reviews",
            json={"brief": "Conflicting headers test."},
            headers=headers,
        )

    assert resp.status_code == 401
    assert runner.enqueued_ids == []


def test_6b_both_headers_with_identical_valid_key_succeeds(auth_env):
    """6b. Both headers supplied with the exact same valid key -> deterministic 201."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/reviews",
            json={"brief": "Matching dual headers test."},
            headers={
                "X-API-Key": TEST_APP_KEY,
                "Authorization": f"Bearer {TEST_APP_KEY}",
            },
        )

    assert resp.status_code == 201
    assert len(runner.enqueued_ids) == 1


async def _send_raw_asgi_post(
    path: str,
    raw_headers: list[tuple[bytes, bytes]],
    body: bytes = b'{"brief": "Duplicate raw ASGI header test."}',
) -> tuple[int, bytes]:
    """Invoke the ASGI app directly with raw header tuples to preserve duplicates."""
    headers: list[tuple[bytes, bytes]] = [
        (b"host", b"testserver"),
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
        *raw_headers,
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    sent_body = False

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    status_code = 0
    chunks: list[bytes] = []

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    return status_code, b"".join(chunks)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "raw_headers",
    [
        [
            (b"x-api-key", TEST_APP_KEY.encode("utf-8")),
            (b"x-api-key", WRONG_SUPPLIED_KEY.encode("utf-8")),
        ],
        [
            (b"x-api-key", WRONG_SUPPLIED_KEY.encode("utf-8")),
            (b"x-api-key", TEST_APP_KEY.encode("utf-8")),
        ],
        [
            (b"x-api-key", TEST_APP_KEY.encode("utf-8")),
            (b"x-api-key", b""),
        ],
    ],
)
async def test_6c_duplicate_x_api_key_headers_with_different_values_rejected_with_401(
    auth_env,
    raw_headers: list[tuple[bytes, bytes]],
):
    """6c. Two X-API-Key headers with different values (via raw ASGI) -> 401."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    status_code, _ = await _send_raw_asgi_post("/v1/reviews", raw_headers)

    assert status_code == 401
    assert runner.enqueued_ids == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    "raw_headers",
    [
        [
            (b"authorization", f"Bearer {TEST_APP_KEY}".encode("utf-8")),
            (b"authorization", f"Bearer {WRONG_SUPPLIED_KEY}".encode("utf-8")),
        ],
        [
            (b"authorization", f"Bearer {WRONG_SUPPLIED_KEY}".encode("utf-8")),
            (b"authorization", f"Bearer {TEST_APP_KEY}".encode("utf-8")),
        ],
        [
            (b"authorization", f"Bearer {TEST_APP_KEY}".encode("utf-8")),
            (b"authorization", b"Basic invalid"),
        ],
    ],
)
async def test_6d_duplicate_authorization_headers_with_different_tokens_rejected_with_401(
    auth_env,
    raw_headers: list[tuple[bytes, bytes]],
):
    """6d. Two Authorization headers with different tokens (via raw ASGI) -> 401."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    status_code, _ = await _send_raw_asgi_post("/v1/reviews", raw_headers)

    assert status_code == 401
    assert runner.enqueued_ids == []


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("raw_headers", "expected_status", "expected_enqueued"),
    [
        (
            [
                (b"x-api-key", TEST_APP_KEY.encode("utf-8")),
                (b"x-api-key", TEST_APP_KEY.encode("utf-8")),
            ],
            201,
            1,
        ),
        (
            [
                (b"authorization", f"Bearer {TEST_APP_KEY}".encode("utf-8")),
                (b"authorization", f"Bearer {TEST_APP_KEY}".encode("utf-8")),
            ],
            201,
            1,
        ),
        (
            [
                (b"x-api-key", WRONG_SUPPLIED_KEY.encode("utf-8")),
                (b"x-api-key", WRONG_SUPPLIED_KEY.encode("utf-8")),
            ],
            401,
            0,
        ),
        (
            [
                (b"authorization", f"Bearer {WRONG_SUPPLIED_KEY}".encode("utf-8")),
                (b"authorization", f"Bearer {WRONG_SUPPLIED_KEY}".encode("utf-8")),
            ],
            401,
            0,
        ),
    ],
)
async def test_6e_duplicate_identical_headers_are_deterministic_and_secure(
    auth_env,
    raw_headers: list[tuple[bytes, bytes]],
    expected_status: int,
    expected_enqueued: int,
):
    """6e. Duplicate identical valid headers deterministically succeed; identical invalid ones return 401."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    status_code, _ = await _send_raw_asgi_post("/v1/reviews", raw_headers)

    assert status_code == expected_status
    assert len(runner.enqueued_ids) == expected_enqueued


# ---------------------------------------------------------------------------
# 7–10. Environment fail-closed rules (development, production, unknown)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("blank_key", [None, "", "   \t "])
def test_7_development_without_key_permits_access_with_warning(
    auth_env,
    blank_key: str | None,
    caplog: pytest.LogCaptureFixture,
):
    """7. Explicit APP_ENV=development with unset/blank APP_API_KEY allows access and logs dev-only warning."""
    _, runner, configure = auth_env
    configure(app_env="development", app_api_key=blank_key)

    with caplog.at_level(logging.WARNING, logger="app.core.auth"):
        with TestClient(app) as client:
            resp = client.post("/v1/reviews", json={"brief": "Local dev brief."})

    assert resp.status_code == 201
    assert len(runner.enqueued_ids) == 1
    assert any("development mode only" in rec.message.lower() for rec in caplog.records)


def test_8_development_with_configured_key_requires_authentication(auth_env):
    """8. APP_ENV=development with configured APP_API_KEY enforces authentication."""
    _, runner, configure = auth_env
    configure(app_env="development", app_api_key=TEST_APP_KEY)

    with TestClient(app) as client:
        r_missing = client.post("/v1/reviews", json={"brief": "Dev with key."})
        r_wrong = client.post(
            "/v1/reviews",
            json={"brief": "Dev with key."},
            headers={"X-API-Key": WRONG_SUPPLIED_KEY},
        )
        r_valid = client.post(
            "/v1/reviews",
            json={"brief": "Dev with key."},
            headers={"X-API-Key": TEST_APP_KEY},
        )

    assert r_missing.status_code == 401
    assert r_wrong.status_code == 401
    assert r_valid.status_code == 201
    assert len(runner.enqueued_ids) == 1


@pytest.mark.parametrize("blank_key", [None, "", "   \n "])
def test_9_production_without_key_fails_closed_with_503(auth_env, blank_key: str | None):
    """9 & 1b. APP_ENV=production with unset/blank APP_API_KEY fails closed with 503."""
    _, runner, configure = auth_env
    configure(app_env="production", app_api_key=blank_key)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/reviews",
            json={"brief": "Prod without key."},
            headers={"X-API-Key": TEST_APP_KEY},
        )

    assert resp.status_code == 503
    assert resp.json()["detail"] == "Authentication service is not configured"
    assert runner.enqueued_ids == []


@pytest.mark.parametrize("unknown_env", ["staging", "qa", "dev", "prod", "unknown", "", "   "])
def test_10_unknown_environment_fails_closed(auth_env, unknown_env: str):
    """10. Any non-'development' or blank APP_ENV fails closed (503 when unset; 401 when missing/wrong)."""
    _, runner, configure = auth_env

    # Without configured key -> 503
    configure(app_env=unknown_env, app_api_key=None)
    with TestClient(app) as client:
        r_503 = client.post("/v1/reviews", json={"brief": "Unknown env unconfigured."})
    assert r_503.status_code == 503
    assert runner.enqueued_ids == []

    # With configured key -> missing key returns 401, valid key succeeds
    configure(app_env=unknown_env, app_api_key=TEST_APP_KEY)
    with TestClient(app) as client:
        r_401 = client.post("/v1/reviews", json={"brief": "Unknown env missing key."})
        r_201 = client.post(
            "/v1/reviews",
            json={"brief": "Unknown env valid key."},
            headers={"Authorization": f"Bearer {TEST_APP_KEY}"},
        )
    assert r_401.status_code == 401
    assert r_201.status_code == 201


# ---------------------------------------------------------------------------
# 11–12. All three review endpoints protected; /health remains public
# ---------------------------------------------------------------------------


def test_11_all_three_review_endpoints_are_protected(auth_env):
    """11. POST /v1/reviews, GET /v1/reviews/{id}, and POST /v1/reviews/{id}/decisions all require auth."""
    session_factory, _, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY)

    with session_factory() as session:
        run_id = _seed_awaiting_approval_run(session)

    decision_payload = {
        "finding_id": "F-AUTH-1",
        "action": "accept",
        "reviewer": "Lead Architect",
    }

    with TestClient(app) as client:
        # Unauthenticated -> 401 on all 3 endpoints
        assert client.post("/v1/reviews", json={"brief": "No key."}).status_code == 401
        assert client.get(f"/v1/reviews/{run_id}").status_code == 401
        assert client.post(f"/v1/reviews/{run_id}/decisions", json=decision_payload).status_code == 401

        # Authenticated -> all 3 endpoints succeed with unchanged response schemas
        auth_headers = {"X-API-Key": TEST_APP_KEY}
        r_post = client.post("/v1/reviews", json={"brief": "With key."}, headers=auth_headers)
        assert r_post.status_code == 201
        assert set(r_post.json().keys()) == {"run_id", "status", "created_at"}

        r_get = client.get(f"/v1/reviews/{run_id}", headers=auth_headers)
        assert r_get.status_code == 200
        assert r_get.json()["run_id"] == run_id

        r_dec = client.post(
            f"/v1/reviews/{run_id}/decisions",
            json=decision_payload,
            headers={"Authorization": f"Bearer {TEST_APP_KEY}"},
        )
        assert r_dec.status_code == 200
        assert r_dec.json()["status"] == "completed"


@pytest.mark.parametrize("app_key", [TEST_APP_KEY, None])
def test_12_health_remains_public_in_production_without_credentials(auth_env, app_key: str | None):
    """12. GET /health stays public without API key even in production and exposes no secrets."""
    _, _, configure = auth_env
    configure(app_env="production", app_api_key=app_key, gemini_api_key=FAKE_GEMINI_KEY)

    with TestClient(app) as client:
        resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["database"]["status"] == "ok"
    assert body["gemini"]["key_configured"] is True
    assert TEST_APP_KEY not in resp.text
    assert FAKE_GEMINI_KEY not in resp.text


# ---------------------------------------------------------------------------
# 13–14. Failed auth never enqueues/invokes Gemini and never leaks secrets
# ---------------------------------------------------------------------------


def test_13_and_14_auth_failures_never_enqueue_call_gemini_or_leak_secrets(
    auth_env,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    """13 & 14. Failed auth creates no DB row, enqueues nothing, calls no Gemini, and leaks no secrets."""
    session_factory, runner, configure = auth_env
    configure(app_env="production", app_api_key=TEST_APP_KEY, gemini_api_key=FAKE_GEMINI_KEY)

    gemini_called = False

    async def _forbid_gemini(self: Any, prompt: str) -> dict[str, Any]:
        nonlocal gemini_called
        gemini_called = True
        raise AssertionError("GeminiClient.generate_json must never be called on auth failure")

    monkeypatch.setattr("app.llm.client.GeminiClient.generate_json", _forbid_gemini)

    with caplog.at_level(logging.DEBUG):
        with TestClient(app) as client:
            r1 = client.post("/v1/reviews", json={"brief": "No key."})
            r2 = client.post(
                "/v1/reviews",
                json={"brief": "Wrong key."},
                headers={"X-API-Key": WRONG_SUPPLIED_KEY},
            )
            r3 = client.post(
                "/v1/reviews",
                json={"brief": "Conflicting key."},
                headers={
                    "X-API-Key": TEST_APP_KEY,
                    "Authorization": f"Bearer {WRONG_SUPPLIED_KEY}",
                },
            )

            configure(app_env="production", app_api_key=None, gemini_api_key=FAKE_GEMINI_KEY)
            r4 = client.post(
                "/v1/reviews",
                json={"brief": "Unconfigured prod."},
                headers={"X-API-Key": WRONG_SUPPLIED_KEY},
            )

    assert r1.status_code == 401
    assert r2.status_code == 401
    assert r3.status_code == 401
    assert r4.status_code == 503

    # No background review enqueued, no DB rows persisted, Gemini never invoked
    assert runner.enqueued_ids == []
    assert gemini_called is False
    with session_factory() as session:
        assert session.query(ReviewRun).count() == 0

    # No expected key, supplied credential, or Gemini key leaked in responses or logs
    all_output = "\n".join(
        [r1.text, r2.text, r3.text, r4.text] + [rec.getMessage() for rec in caplog.records]
    )
    assert TEST_APP_KEY not in all_output
    assert WRONG_SUPPLIED_KEY not in all_output
    assert FAKE_GEMINI_KEY not in all_output
