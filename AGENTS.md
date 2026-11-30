# AGENTS.md — architect-review-ai

> Guidance for AI coding assistants working on this codebase.

## Module Boundaries

| Module | Responsibility | Rules |
|---|---|---|
| `app/api/` | HTTP layer only | Routes, request/response models, authentication. No business logic. |
| `app/core/` | Settings, orchestrator, planner, run state | Central configuration. Orchestrator drives the review pipeline. Planner decides what runs. |
| `app/stages/` | Specialist analyses | Each stage is a self-contained analysis (e.g. spatial, structural, environmental). Receives structured input, returns structured findings. |
| `app/tools/` | File loading and geometry | Deterministic utilities for parsing files and computing measurements. No LLM calls. |
| `app/guard/` | Evidence gate and approval rules | Validates that findings have evidence. Enforces approval rules for high-impact recommendations. |
| `app/llm/` | The only code that calls a model | All Gemini API interaction is here. No other module makes LLM calls. |
| `app/db/` | Persistence | SQLAlchemy models, sessions, migrations. Database access only through this module. |

## Planned Review Flow

1. **Ingest** — receive and validate uploaded design files
2. **Brief extraction** — parse project brief and requirements from input
3. **Uncertainty checks** — identify missing or ambiguous information
4. **Planner** — decide which analyses to run, with what priority
5. **Specialist stages** (five planned):
   - Spatial analysis
   - Structural assessment
   - Environmental / orientation analysis
   - Compliance check
   - Accessibility review
6. **Evidence gate** — verify every finding has supporting evidence
7. **Conflict resolution** — reconcile contradictions between stages
8. **Synthesis** — combine findings into a coherent review
9. **Approval** — high-impact recommendations stay pending until human decision

## Design Decisions

### Custom orchestrator, no agent framework
We use a plain Python orchestrator — no LangGraph, LangChain, CrewAI, or similar framework. This keeps the control flow explicit, debuggable, and free of framework-specific abstractions. Every decision point is visible in the code.

### Deterministic geometry for measurements
All spatial measurements, areas, and clearances are computed with deterministic geometry code in `app/tools/`. The LLM handles language understanding and optional wording only. Measurements never come from model output.

### Planner marks each analysis
The planner assigns each analysis one of three statuses with a reason:
- **`run`** — all required inputs are available
- **`degraded`** — some inputs are missing; the analysis will run with reduced scope
- **`skipped`** — critical inputs are missing; running would be unreliable

### Structured JSON is the primary format
All inter-stage communication uses structured JSON. Image or PDF interpretation is never treated as verified measurement.

### Evidence-backed findings
Every finding requires:
- **Evidence** — what was observed and where (source reference)
- **Assumptions** — named values or interpretations not established by input
- Verified evidence, derived measurements, and assumptions stay in distinguishable fields

### Code-assigned confidence
Confidence is assigned programmatically using `docs/confidence_rubric.md`. No arbitrary numerical scores. No model self-rating. The rubric defines evidence types (verified, derived, assumption) and confidence labels (high, medium, low, not assessable).

### No fabrication
The system must **never** invent:
- Dimensions or measurements not in the input
- Room orientations without a supplied north direction
- Room labels, window details, or neighbouring buildings
- Client requirements not stated in the brief

### Conservative claims
- Orientation claims require a supplied north direction
- Metric claims require a reliable scale in the input
- Clearance thresholds are labelled "project assumptions", never cited as building-code rules

### Human-in-the-loop for high impact
High-impact recommendations stay in a **pending** state until a human explicitly accepts or rejects them via `POST /v1/reviews/{run_id}/decisions`.

### Partial results on failure
Failures preserve whatever results were gathered up to the failure point. All failures are logged with context.

## API (Planned)

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Health check (implemented) |
| `POST` | `/v1/reviews` | Submit a design for review |
| `GET` | `/v1/reviews/{run_id}` | Get review status and results |
| `POST` | `/v1/reviews/{run_id}/decisions` | Accept or reject pending recommendations |

## Out of Scope

The following are explicitly **not** part of this project:
- Redis, Celery, or other task queues
- Vector databases or RAG pipelines
- OCR or CAD file parsing
- Frontend / web UI
- User accounts or authentication (beyond API key)
- Automatic redesign or generative design
- Multiple model providers (Gemini only)

## Technical Stack

- **Python 3.11**
- **FastAPI** for the HTTP layer
- **Pydantic** for data validation and settings
- **SQLAlchemy** for database access (SQLite)
- **httpx** for HTTP clients (Gemini API)
- **pytest** for testing

## Coding Conventions

- Type hints on all function signatures
- Docstrings on all public functions and classes
- `from __future__ import annotations` in every module
- No star imports
- Logging via `logging` module, not print (except CLI scripts)
- Format: Black-compatible style
- Line length: 88 characters

## Security Rules

- **No secrets in code, logs, responses, or Git.** API keys use `SecretStr`.
- **Never return system prompts** or private reasoning in API responses.
- **Never log secret values.** Use `SecretStr.get_secret_value()` only at the point of use.
- **`.env` is gitignored.** Use `.env.example` for documentation.

## Testing

Install test dependencies first:
```bash
pip install -r requirements-dev.txt
```

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ -v --tb=short
```

Tests use temporary databases and make no network calls.

## Run Commands

```bash
# Development server
uvicorn app.main:app --reload --port 8000

# Production (single worker)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1

# Verify Gemini integration
python -m app.llm.verify

# Verify database persistence
python -m app.db.verify_persistence write
python -m app.db.verify_persistence read

# Docker build and run
docker build -t architect-review-ai .
docker run -p 8000:8000 -v app-data:/data architect-review-ai
```

## Working in This Codebase

- **Preserve existing working functionality.** Run tests after every change.
- Keep modules within their boundaries — don't add LLM calls outside `app/llm/`.
- Every new finding type must specify its evidence and assumptions.
- When in doubt, ask — don't guess about requirements.
