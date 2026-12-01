# Development Log

> Decisions, corrections, rejected suggestions, and verification results.
> Log only what actually happened.

---

## 2026-11-27 — Milestone 0: Repository Foundation

### Prompt
Set up the repository skeleton, deployable with FastAPI, SQLite, Gemini
verification, and persistence checking. Target deployment on Railway with
a mounted volume.

### Decisions
- **Python 3.11** as the target runtime (Docker and `.python-version`).
  Local development on 3.10 is compatible; the venv was created with 3.10
  because 3.11 is not installed on the development machine.
- **`gemini-3.1-flash-lite`** as the initial candidate default model.
- **Direct `httpx` calls** for Gemini verification instead of the
  `google-genai` SDK, as specified. Keeps dependencies minimal and the
  verification script transparent.
- **Custom Python orchestrator** — no LangGraph, LangChain, or similar.
  Explicit control flow over framework abstractions.
- **SQLite with WAL** mode and foreign keys enabled via connection event
  listeners for SQLite dialects only.
- **Pydantic `SecretStr`** for all API keys. Never logged, never serialised.
- **Health endpoint** probes the database with `SELECT 1` and reports Gemini
  config status without calling the API. Returns 503 only on `SQLAlchemyError`;
  no global catch-all converting generic errors to 503.
- **Split requirements**: core production dependencies in `requirements.txt`,
  test tools in `requirements-dev.txt` (which installs `-r requirements.txt`).

### Code Review Corrections
- Removed global catch-all exception handler in `app/main.py`.
- Scoped 503 responses strictly to `SQLAlchemyError` during `SELECT 1` probe.
- Ensured `.env.example` has exactly `GEMINI_API_KEY=`.
- Confirmed `fixtures/.gitkeep` exists for `COPY fixtures/ ./fixtures/` in Dockerfile.
- Extracted `create_app_engine(database_url: str)` in `app/db/session.py` to allow
  tests to use the application's engine setup code directly without new abstractions.
- Updated Gemini verification script: missing/empty/whitespace-only keys exit non-zero
  without network calls, error messages are sanitized without printing keys or headers,
  and HTTP 200 responses require non-empty text parts.
- Rewrote `tests/test_health.py` to isolate settings from `.env`, test normal SQLite
  engine setup, test real failure and recovery via directory paths without mocks, and
  verify unconfigured Gemini behavior with empty/whitespace keys.

### Checks Actually Run
- [x] Fresh install of `requirements-dev.txt` (`pip check` passes, no broken requirements)
- [x] Full pytest test suite passes (5/5 passed in `tests/test_health.py`)
- [x] Local persistence check (`write` and `read` verified)
- [x] Local server startup and `/health` probe with empty key (returns 200, `key_configured: false`)
- [x] Local server startup and `/health` probe with dummy key (returns 200, `key_configured: true`)
- [x] Gemini verify script tested on unconfigured keys (missing, empty, whitespace-only)
- [x] Gemini verify script error paths tested via stubbed responses (400, 403, 404, 429, malformed JSON, empty text, timeout, network error)
- [ ] Real Gemini API request (to be run by user)
- [ ] Free-tier quota confirmed (pending user check in Google AI Studio)
- [ ] Docker build (Docker daemon not running locally)
- [ ] Container persistence (Docker daemon not running locally)
- [ ] Railway deployment (pending user deployment)
- [ ] Railway volume persistence (pending user deployment)
- [ ] 72-hour availability (requires monitoring over time)

---

## 2026-11-30 to 2026-12-01 — Milestones 1.x–2.2: Core Pipeline, Evidence Gate, and Approval APIs

### Summary of Work
- **Schemas & SQLite Persistence (`app/core/schemas_input.py`, `app/core/schemas_result.py`, `app/db/models.py`, `app/db/persistence.py`):** Strict Pydantic v2 validation (`extra="forbid"`, bounded strings/lists), single `review_runs` SQLite table, process-wide `_rw_lock`, enforced status transitions, immutable event/decision logs, and auto-completion when all required findings receive decisions.
- **HTTP Review Lifecycle (`app/api/reviews.py`):** Implemented `POST /v1/reviews`, `GET /v1/reviews/{run_id}`, and `POST /v1/reviews/{run_id}/decisions` with derived approval states and `409` conflict protection on blocked/ineligible/duplicate decisions.
- **Orchestrator, Geometry & Gemini Client (`app/core/orchestrator.py`, `app/tools/geometry.py`, `app/llm/client.py`):** Implemented sequential stage execution with per-stage persistence checkpoints; pure-Python room/total area mismatch, furniture fit, narrow-door, and missing-metadata checks; and an async `httpx` Gemini client stripping `thought=True` parts and sanitising all exceptions.
- **Four Sequential Stages (`app/stages/`):** Implemented `RequirementsExtractionStage`, `UncertaintyDetectionStage`, `ArchitecturalAnalysisStage` (5 dimensions, Python-owned `EV_*` evidence catalogue, deterministic unsupported-claim blocking), and `SynthesisAndGatingStage` (deterministic 7-section report + disagreement validation).
- **Centralised Evidence Gate (`app/guard/evidence_gate.py`):** Enforced `docs/confidence_rubric.md` confidence ceilings, `NOT_ASSESSABLE` → `BLOCKED` conversion, approval suppression on blocked items, and mandatory approval for high/critical/major-change/model-architectural findings.

### Decisions & Rejected Alternatives
- **Rejected LangChain/LangGraph/CrewAI:** Kept explicit plain-Python orchestration (`orchestrate_review()` + `StageRegistry`) for debuggability and deterministic error handling.
- **Rejected Redis/Celery/external task queues:** Deferred background execution to an in-process `asyncio` runner sized for single-worker SQLite deployment.
- **Rejected model-controlled approval & confidence labels:** Kept confidence assignment, evidence-ID resolution, and `requires_approval` enforcement strictly in Python.

### Weaknesses Caught & Corrected via Independent Reviews
1. **Approval classification, synthesis narrative, and truncation bugs (Milestone 2.2.6 review):**
   - *Caught:* Model-proposed room-use changes could bypass approval when model flags were `False`; synthesis narrative risked model override; 100-item truncation could drop required approval entries.
   - *Corrected:* Attached a Python-owned provenance marker (`app.stages.architectural_analysis`) so all unblocked Gemini architectural findings require architect approval, built the executive summary deterministically in Python, and prioritised approval entries when bounding summary sections.

---

## 2026-12-01 — Milestones 2.2.8–2.3.5+: Runtime Integration, Security, Resilience, Fixture & Docs

### Summary of Work
- **Runtime Pipeline Integration (`app/core/runner.py`, `app/main.py`):** Added in-process `ReviewRunner` (`asyncio.Semaphore(1)`, fresh session per run, 3-attempt startup recovery marking interrupted `running` runs `failed` while preserving partial results with `degraded=True` and re-enqueuing orphaned `pending` runs, plus bounded graceful shutdown) and conditional `pending -> failed` transition under `_rw_lock`.
- **API Authentication & Cleanup (`app/core/auth.py`, `app/api/reviews.py`):** Added router-level `require_api_key` on `/v1/reviews` (`X-API-Key` and `Authorization: Bearer`, `hmac.compare_digest()`, conflict rejection, fail-closed `503` outside explicit `development` mode), raw-ASGI duplicate-header tests, and scalar capture (`run_id`, `created_at`, `latest_status`) in `submit_review()` to avoid post-rollback lazy ORM reads.
- **Dockerfile Production Hardening (`Dockerfile`):** Added `ENV APP_ENV=production`, `ENV PYTHONUNBUFFERED=1`, and `exec` in `CMD` while keeping `--workers 1` and `DATABASE_URL=sqlite:////data/app.db`.
- **Gemini Client Bounded Retries (`app/llm/client.py`):** Added max 3 attempts for transient errors (`429`/`500`/`502`/`503`/`504`, `httpx.TimeoutException`, `httpx.RequestError`), exponential backoff + equal jitter, numeric/HTTP-date `Retry-After` capped at `10s`, a `60s` monotonic retry budget, and clamped retry timeouts (`attempt > 1`).
- **Evidence-Gate Regression Tests & 92 sq m Fixture (`tests/`, `fixtures/`, `AGENTS.md`, `README.md`, `docs/architecture.md`, `AUTHORSHIP.md`):** Added regression tests for mixed unknown IDs, uncited measurements, daylight metrics, derived-only gating, and orientation contrast; created `fixtures/rkitect_92sqm_challenge.json` + `fixtures/README.md`; updated documentation to reflect the implemented codebase.

### Weaknesses Caught & Corrected via Independent Reviews
1. **Missing runtime orchestration wiring (Milestone 2.2.8 inspection):** `POST /v1/reviews` initially persisted `pending` rows without invoking `orchestrate_review()`; resolved by integrating `ReviewRunner` in `app/api/reviews.py` and FastAPI `lifespan`, followed by reliability hardening (`mark_pending_failed_if_still_pending` fresh read under lock, two-phase startup recovery).
2. **Post-rollback ORM lazy-read edge case (pre-deployment cleanup):** `submit_review()` originally accessed `run.id` / `run.created_at` after `fail_pending_run_if_still_pending()` (`db.expire_all()` / `db.rollback()`); fixed by capturing scalars immediately after `create_review()` and guarding `updated.status`.
3. **Unverified window assumptions in initial challenge fixture:** Initial `fixtures/rkitect_92sqm_challenge.json` included assumed exterior window entries on three rooms even though the assignment did not establish window presence; removed those window records and updated `fixtures/README.md` to clearly separate facts, synthetic layout assumptions, and unknown fields.

### Verification Status (Local vs. Production)
- **Verified locally:**
  - `pytest tests/ -v`: **382 passed, 0 failed** (using isolated temporary SQLite databases, injected `Settings`, stubbed `GeminiClient` / `httpx.MockTransport`, and injectable clocks/sleeps — no live Gemini network calls).
  - `pip check`: **No broken requirements found.**
  - Clean-environment Uvicorn smoke test confirmed `/health -> 200`, `APP_ENV=production` without `APP_API_KEY` fails closed (`503` on `/v1/reviews`), and `APP_ENV=development` permits unauthenticated local testing.
  - `fixtures/rkitect_92sqm_challenge.json` validated cleanly with `ReviewRequest.model_validate(...)` (8 rooms, all `windows=None`, `north_direction=None`, `scale_status="unreliable"`, `total_area_sqm=92.0`).
- **Pending production / environment verification (requires user execution):**
  - Local `docker build` / container run (Docker Desktop daemon was not running on the development host).
  - Live Railway deployment, `/data` persistent volume survival across restarts, live Gemini quota/response verification, and 72-hour production monitoring.
