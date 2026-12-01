# AGENTS.md — architect-review-ai

> Concise engineering guide for coding agents working in `architect-review-ai`. Documents only what is currently implemented.

---

## 1. Project Purpose

`architect-review-ai` is a production-minded FastAPI backend for automated residential architectural design review. Clients submit a natural-language brief, optional constraints, and an optional structured JSON floor plan (`POST /v1/reviews`). The service executes a sequential review pipeline combining deterministic geometry validation, bounded Gemini LLM analysis, centralised evidence/confidence gating, structured synthesis, SQLite persistence, and a human-in-the-loop architect approval workflow.

---

## 2. Architecture

Plain Python architecture with no external agent frameworks or task brokers:

| Path | Implemented Responsibility |
|---|---|
| `app/main.py` | FastAPI application entrypoint, `lifespan` (SQLite schema creation via `Base.metadata.create_all`, startup recovery, graceful runner shutdown), and public `GET /health`. |
| `app/api/reviews.py` | HTTP endpoints under `/v1/reviews` (`POST ""`, `GET "/{run_id}"`, `POST "/{run_id}/decisions"`), protected at router level by `require_api_key`. |
| `app/core/settings.py` | Pydantic `BaseSettings` (`APP_ENV`, `APP_API_KEY`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `DATABASE_URL`, `LOG_LEVEL`) with `SecretStr` and cached `get_settings()`. |
| `app/core/auth.py` | `require_api_key` FastAPI dependency using `hmac.compare_digest()`, supporting `X-API-Key` and `Authorization: Bearer`, rejecting conflicting/duplicate headers, and failing closed outside explicit `development` mode. |
| `app/core/schemas_input.py` | Strict Pydantic v2 input models (`extra="forbid"`): `ReviewRequest`, `FloorPlan`, `Room`, `Door`, `Window`, `Furniture`, `ScaleStatus`. |
| `app/core/schemas_result.py` | Strict Pydantic v2 output models: `ReviewResult`, `Finding`, `EvidenceItem`, `Requirement`, `Disagreement`, `Decision`, `Event`, `StageResult`, enums (`ConfidenceLabel`, `EvidenceType`, `GateStatus`, `Severity`). |
| `app/core/orchestrator.py` | Sequential pipeline engine (`orchestrate_review()`): claims `pending` run under `_rw_lock`, executes registered stages in order, applies `gate_findings()`, merges validated outputs, records audit events, and sets final run status (`awaiting_approval`, `completed`, or `failed`). |
| `app/core/runner.py` | In-process `ReviewRunner`: schedules `orchestrate_review()` via `asyncio.create_task` bounded by `asyncio.Semaphore(1)`, opens/closes a fresh SQLAlchemy `Session` per task, runs 3-attempt startup recovery (marks interrupted `running` runs `failed` preserving partial results with `degraded=True`; re-enqueues orphaned `pending` runs), and performs bounded shutdown. |
| `app/stages/` | `BaseStage`, `StageRegistry` (`get_default_registry()`), 4 production stages (`requirements.py`, `uncertainty.py`, `architectural_analysis.py`, `synthesis.py`), and `placeholder.py` for tests. |
| `app/tools/geometry.py` | Pure-Python deterministic floor-plan checks (`validate_floor_plan_geometry`): room area vs `length_m * width_m`, total area mismatch, furniture fit, narrow doors (`< 0.8 m`), and missing metadata (`north_direction`, `scale_status`, dimensions, windows). No LLM calls. |
| `app/guard/evidence_gate.py` | Centralised deterministic gate (`gate_finding()`, `gate_findings()`, `prioritise_findings()`) enforcing `docs/confidence_rubric.md` confidence ceilings, blocking rules, and mandatory human approval invariants. |
| `app/llm/client.py` | Async `GeminiClient` using `httpx.AsyncClient` against Google Gemini REST API (`generateContent`), with explicit timeouts (`10s` connect/write/pool, `30s` read), bounded retries only for HTTP `429`/`500`/`502`/`503`/`504`, `httpx.TimeoutException`, and `httpx.RequestError` (max 3 attempts, exponential backoff + equal jitter, both backoff and `Retry-After` delays capped at `10s`, `60s` monotonic retry budget, timeout clamping on retry attempts only, not the initial attempt), and sanitised exceptions (`__cause__` and `__context__` cleared). Standalone CLI check in `app/llm/verify.py`. |
| `app/db/` | `models.py` (single `review_runs` table / `ReviewRun`), `session.py` (SQLite WAL mode, `PRAGMA foreign_keys=ON`, `pool_pre_ping=True`, parent directory creation), `persistence.py` (process-wide `_rw_lock`, strict status transitions, conditional `pending -> failed`, immutable event/decision appending, auto-completion when all required decisions are recorded), and `verify_persistence.py`. |
| `fixtures/` | Synthetic sample payloads (including `fixtures/rkitect_92sqm_challenge.json` and `fixtures/README.md`). |
| `tests/` | `pytest` suite covering schemas, persistence, geometry tools, Gemini client retries, all 4 stages, evidence gate, orchestrator, runner lifecycle, HTTP APIs, and authentication. |

**Single-worker constraint:** Always run Uvicorn with `--workers 1`. Process-local `_rw_lock`, in-process `ReviewRunner`, and SQLite WAL concurrency rely on a single worker process.

---

## 3. Stage Flow

`get_default_registry()` (`app/stages/registry.py`) executes four sequential stages via `orchestrate_review()`:

1. **`requirements_extraction` (`RequirementsExtractionStage`)**
   - Converts `request.constraints` deterministically into verified requirements and calls Gemini to extract explicit/inferred requirements grounded by supporting quotes from `request.brief`. Deduplicates and degrades gracefully on Gemini failure.
2. **`uncertainty_detection` (`UncertaintyDetectionStage`)**
   - Runs deterministic `validate_floor_plan_geometry()` missing-information checks and calls Gemini for qualitative ambiguities, contradictions, design trade-offs, additional missing information, and prioritised clarification questions.
3. **`architectural_analysis` (`ArchitecturalAnalysisStage`)**
   - Skips all 5 dimensions with no Gemini call if `floor_plan` is omitted.
   - Runs deterministic checks: `validate_floor_plan_geometry()` collects missing metadata; door-width and `"outside"` reachability findings are emitted when `circulation` is assessable; rooms with `windows=[]` are flagged when `daylight` is assessable (`windows=None` means missing metadata); furniture-fit findings are emitted when `clearance` is assessable; and deterministic/geometry findings are included in the Python-owned `EV_DET:*` evidence catalogue alongside supplied inputs and accumulated outputs.
   - Calls Gemini once across five independent dimensions (`circulation`, `daylight`, `privacy`, `clearance`, `adjacency`).
   - Deterministically blocks unsupported model claims (unknown `evidence_ids`, unit-bearing measurements absent from cited evidence, orientation claims without `north_direction`, furniture obstruction claims, coordinate assertions, unsupported daylight metrics) by replacing them with safe fixed-text `BLOCKED` / `NOT_ASSESSABLE` findings.
   - Caps unblocked Gemini architectural findings at `MEDIUM` (downgrading metric-sensitive items to `LOW` when `scale_status != reliable`) and conservatively enforces `requires_approval=True`.
4. **`synthesis_and_gating` (`SynthesisAndGatingStage`)**
   - Consolidates gated, prioritised findings and builds a deterministic 7-section executive synthesis (`<= 10,000` chars) including the architect approval queue.
   - Calls Gemini only for cross-finding `disagreements`, rejecting unknown/blocked `finding_ids`, ungrounded measurements, and any unsolicited summary override.

**Orchestrator & human approval flow:**
- After each stage, `orchestrate_review()` runs `gate_findings()` on incoming findings before merging and persisting `result_json`.
- If any unblocked finding has `requires_approval=True`, the run finishes in `awaiting_approval`; otherwise `completed`.
- An architect submits `accept` or `reject` decisions via `POST /v1/reviews/{run_id}/decisions` (blocked findings return `409`; duplicates return `409`). When all required findings have decisions, `append_decision()` atomically transitions the run to `completed`.

---

## 4. Architecture Boundaries and Safety Rules

- **No fabrication:** Never invent dimensions, coordinates, cardinal orientation, windows, room labels, neighbouring buildings, or client requirements absent from structured input or brief.
- **Evidence separation:** Keep `VERIFIED`, `DERIVED`, and `ASSUMPTION` evidence and unknown/missing information explicitly separated per `docs/confidence_rubric.md`. Never present assumptions or model interpretations as verified measurements.
- **Never bypass the evidence gate:** All stage findings pass through `app/guard/evidence_gate.py` (`gate_findings()`). Never allow `NOT_ASSESSABLE` or `BLOCKED` findings into the approval queue, and never let model-controlled text/flags suppress gating.
- **Mandatory architect approval:** Unblocked `HIGH`/`CRITICAL` findings, major layout or room-use change recommendations, and all unblocked Gemini-generated architectural findings must retain `requires_approval=True`.
- **No secret or reasoning leakage:** Never log, return, or commit `APP_API_KEY`, `GEMINI_API_KEY`, raw request headers, raw provider bodies, system prompts, or Gemini thought parts (`thought=True` parts are stripped in `GeminiClient`). Never open, print, or edit `.env`.
- **Deterministic geometry in Python:** Keep all measurements, area checks, furniture fit, narrow-door checks, connectivity, and blocking rules in Python (`app/tools/geometry.py`, `app/guard/evidence_gate.py`, stage validators). Confine all Gemini calls to `app/llm/`.
- **Minimal infrastructure:** Do not introduce LangChain/LangGraph/CrewAI, Redis, Celery, external queues, vector DBs/RAG, OCR/CAD parsers, user account systems, or a frontend.

---

## 5. API and Configuration

### Endpoints

| Method & Path | Auth | Behavior |
|---|---|---|
| `GET /health` | Public | Probes SQLite (`SELECT 1`) and reports boolean Gemini key config + model name. Returns `200` or `503`. Never invokes Gemini or exposes secrets. |
| `POST /v1/reviews` | Required* | Validates `ReviewRequest`, persists `pending` `ReviewRun`, enqueues background run on `ReviewRunner`, and returns `201` (`run_id`, `status`, `created_at`). If enqueue fails, it still returns HTTP `201` with the database-confirmed `status`: `fail_pending_run_if_still_pending()` conditionally transitions `pending -> failed`, whereas shutdown-related enqueue skips leave the run `pending` for startup recovery. |
| `GET /v1/reviews/{run_id}` | Required* | Returns full persisted run (`request`, `result`, `events`, `decisions`, derived `approvals`). Returns `404` if unknown. |
| `POST /v1/reviews/{run_id}/decisions` | Required* | Records architect decision (`accept`/`reject`) on an eligible `requires_approval=True` unblocked finding while `awaiting_approval`; auto-completes run on final required decision. |

*Authentication (`app/core/auth.py`):
- Accepts `X-API-Key: <key>` or `Authorization: Bearer <key>` (conflicting or malformed headers return `401`).
- `APP_ENV=development` with unset/blank `APP_API_KEY`: allows unauthenticated access with a development-only warning log. Once `APP_API_KEY` is set, auth is enforced even in development.
- `APP_ENV=production` or **any unknown/non-development** `APP_ENV`: fails closed with HTTP `503` when `APP_API_KEY` is unset/blank; enforces `401` on invalid credentials when configured.
- `APP_API_KEY` (client-facing API auth) and `GEMINI_API_KEY` (server-side-only Gemini credential) are strictly separate; never expose `GEMINI_API_KEY` to browsers or clients.

### Environment Variables & Database

| Variable | Default | Notes |
|---|---|---|
| `APP_ENV` | `"development"` (`settings.py`); `"production"` (`Dockerfile`) | Set to `production` in deployed environments. |
| `APP_API_KEY` | `None` (`settings.py`) | Required in production; protects all `/v1/reviews` routes. |
| `GEMINI_API_KEY` | `None` (`settings.py`) | Optional for startup; required for live Gemini calls (server-side only). |
| `GEMINI_MODEL` | `"gemini-3.1-flash-lite"` (`settings.py`) | Gemini model identifier. |
| `DATABASE_URL` | `"sqlite:///data/app.db"` (`settings.py`); `"sqlite:////data/app.db"` (`Dockerfile`) | SQLite with WAL mode; mount Railway persistent volume at `/data`. |
| `LOG_LEVEL` | `"INFO"` (`settings.py`) | Python logging level. |
| `PORT` | `8000` (`Dockerfile` / runtime only; not a Pydantic setting in `settings.py`) | Expanded at runtime via `exec uvicorn ... --port ${PORT} --workers 1`. |

`Dockerfile` uses `python:3.11-slim`, sets `ENV APP_ENV=production`, `ENV PYTHONUNBUFFERED=1`, `ENV PORT=8000`, `ENV DATABASE_URL=sqlite:////data/app.db`, and runs single-worker Uvicorn via `exec` for clean `SIGTERM` handling.

---

## 6. Development Commands

Run all commands from the repository root (`architect-review-ai/`).

### Windows PowerShell

```powershell
# 1. Create virtual environment and install dependencies (no activation required)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt

# (Optional) Activate virtual environment if PowerShell execution policy permits:
# .\.venv\Scripts\Activate.ps1

# 2. Run local development server (single worker)
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000 --workers 1

# 3. Run full test suite and dependency check
.\.venv\Scripts\python.exe -m pytest tests/ -v
.\.venv\Scripts\python.exe -m pip check

# 4. Optional diagnostics
.\.venv\Scripts\python.exe -m app.llm.verify                 # Live single-probe Gemini check (requires GEMINI_API_KEY)
.\.venv\Scripts\python.exe -m app.db.verify_persistence write
.\.venv\Scripts\python.exe -m app.db.verify_persistence read

# 5. Docker build & run (single worker, persistent /data volume; Docker daemon required)
docker build -t architect-review-ai .
docker run --rm -p 8000:8000 -v app-data:/data -e "APP_API_KEY=your-app-api-key" -e "GEMINI_API_KEY=your-gemini-api-key" architect-review-ai
```

### Linux / macOS

```bash
# 1. Create and activate virtual environment, then install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# 2. Run local development server (single worker)
uvicorn app.main:app --reload --port 8000 --workers 1

# 3. Run full test suite (isolated temp SQLite DBs, no real network calls) and dependency check
pytest tests/ -v
pip check

# 4. Optional diagnostics
python -m app.llm.verify                 # Live single-probe Gemini check (requires GEMINI_API_KEY)
python -m app.db.verify_persistence write
python -m app.db.verify_persistence read

# 5. Docker build & run (single worker, persistent /data volume; Docker daemon required)
docker build -t architect-review-ai .
docker run --rm -p 8000:8000 -v app-data:/data -e APP_API_KEY="your-app-api-key" -e GEMINI_API_KEY="your-gemini-api-key" architect-review-ai
```

---

## 7. Coding-Agent Workflow

1. **Inspect first:** Read target modules, schemas, and relevant tests before proposing or editing code.
2. **Keep changes minimal and scoped:** Do not refactor unrelated code, alter API/DB schemas, or introduce new dependencies unless explicitly requested.
3. **Add deterministic regression tests:** Use isolated temporary SQLite databases, injected `Settings`, `FakeGeminiClient` / `httpx.MockTransport`, and injectable clocks/sleeps. Never make live Gemini calls or read `.env` in tests.
4. **Verify thoroughly:** Run targeted tests, then the full `pytest tests/ -v` suite and `pip check`.
5. **Review your diff:** Check `git status` and `git diff` to confirm changes are minimal, clean, and contain no secrets.
6. **Git discipline:** Never commit, amend, tag, or push without the user's explicit instruction.
