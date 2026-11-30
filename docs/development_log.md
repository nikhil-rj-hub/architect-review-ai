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
