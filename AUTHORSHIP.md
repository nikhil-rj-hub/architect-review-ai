# Authorship

> Clear separation of human decisions, AI-assisted implementation, and third-party libraries/services.

## Human Decisions & Contributions
- Defined project scope, challenge requirements, and milestone specifications.
- Made architectural and safety decisions, including rejecting LangChain/LangGraph, Redis/Celery, and model-controlled approval/confidence flags in favor of plain Python orchestration and deterministic safeguards.
- Directed independent read-only security, reliability, evidence-gate, and documentation audits at each milestone.
- Identified and required corrections for review-caught gaps (missing runtime orchestration wiring, room-use approval classification and truncation fixes, post-rollback ORM scalar capture, and removal of assumed window records from the 92 sq m fixture).
- Defined synthetic fixture assumptions vs. unknown fields for `fixtures/rkitect_92sqm_challenge.json`.
- Owned local environment secrets (`.env`), Railway deployment configuration, live verification decisions, and all manual Git commit/push actions.

## AI-Assisted Implementation
Coding-agent sessions proposed and iteratively updated code, tests, fixtures, and documentation under human specification, review, and correction across:
- **API & Auth (`app/main.py`, `app/api/reviews.py`, `app/core/auth.py`, `app/core/settings.py`):** FastAPI app, `lifespan`, `/health`, `/v1/reviews` endpoints, and `require_api_key` dependency.
- **Core Pipeline & Runtime (`app/core/schemas_input.py`, `app/core/schemas_result.py`, `app/core/orchestrator.py`, `app/core/runner.py`):** Strict Pydantic contracts, sequential stage orchestration, and in-process background runner with startup recovery and shutdown handling.
- **Stages, Geometry, Guard & LLM (`app/stages/*`, `app/tools/geometry.py`, `app/guard/evidence_gate.py`, `app/llm/client.py`, `app/llm/verify.py`):** Four sequential analysis stages, deterministic floor-plan checks, centralised evidence/confidence gate, and async Gemini REST client with bounded retries.
- **Database (`app/db/models.py`, `app/db/session.py`, `app/db/persistence.py`, `app/db/verify_persistence.py`):** SQLite WAL setup, `ReviewRun` ORM model, and locked persistence helpers.
- **Tests, Fixtures & Documentation (`tests/*`, `fixtures/*`, `Dockerfile`, `.env.example`, `README.md`, `AGENTS.md`, `docs/architecture.md`, `docs/confidence_rubric.md`, `DEVELOPMENT_LOG.md`, `AUTHORSHIP.md`):** Automated test suite (382 tests), synthetic 92 sq m challenge fixture, container configuration, and repository documentation.

All AI-assisted outputs were inspected and verified through test suites and independent review prompts prior to acceptance.

## Third-Party Libraries & External Services

### Python Dependencies (`requirements.txt` & `requirements-dev.txt`)
| Component | Version | License | Purpose |
|---|---|---|---|
| FastAPI | 0.115.6 | MIT | HTTP API framework and dependency injection |
| Uvicorn | 0.34.0 | BSD-3 | ASGI server (`--workers 1`) |
| Pydantic | 2.10.4 | MIT | Strict schema validation (`extra="forbid"`) |
| pydantic-settings | 2.7.1 | MIT | Typed environment/settings management |
| python-dotenv | 1.0.1 | BSD-3 | `.env` file loading |
| SQLAlchemy | 2.0.36 | MIT | Database ORM and session management (SQLite WAL) |
| httpx | 0.28.1 | BSD-3 | Async HTTP client for Gemini REST API |
| pytest | 8.3.4 | MIT | Test runner (`requirements-dev.txt` only) |

### External Services & Base Runtime
- **Google Gemini REST API** (`generativelanguage.googleapis.com`): Server-side LLM reasoning called exclusively from `app/llm/`.
- **`python:3.11-slim`**: Official Python Docker base image used in `Dockerfile`.
