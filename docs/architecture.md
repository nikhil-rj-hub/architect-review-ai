# Architecture — architect-review-ai

> Current implemented system architecture for `architect-review-ai`.

## System Overview

```mermaid
flowchart TD
    subgraph API["API Layer (app/main.py, app/api/reviews.py)"]
        Health["GET /health (Public)"]
        Submit["POST /v1/reviews"]
        Status["GET /v1/reviews/{run_id}"]
        Decide["POST /v1/reviews/{run_id}/decisions"]
    end

    subgraph Auth["Security & Validation (app/core/)"]
        ApiKey["require_api_key (X-API-Key / Bearer)"]
        Schemas["Pydantic Schemas (ReviewRequest, DecisionCreateRequest)"]
        Settings["Settings (APP_ENV, APP_API_KEY, GEMINI_API_KEY)"]
    end

    subgraph Runtime["Execution & Orchestration (app/core/)"]
        Lifespan["FastAPI Lifespan (Startup Recovery & Shutdown)"]
        Runner["ReviewRunner (In-Process Asyncio, Semaphore(1))"]
        Orchestrator["ReviewOrchestrator (orchestrate_review)"]
    end

    subgraph Stages["4 Sequential Stages (app/stages/)"]
        S1["1. RequirementsExtractionStage"]
        S2["2. UncertaintyDetectionStage"]
        S3["3. ArchitecturalAnalysisStage"]
        S4["4. SynthesisAndGatingStage"]
    end

    subgraph Deterministic["Deterministic Logic & Guard"]
        Geometry["Geometry Checks (app/tools/geometry.py)"]
        Gate["Centralised Evidence Gate (gate_findings)"]
    end

    subgraph LLM["LLM Client (app/llm/client.py)"]
        Gemini["GeminiClient (httpx, Max 3 Attempts, 60s Budget)"]
    end

    subgraph DB["Database (app/db/)"]
        Persist["Sessions & Locked Persistence (_rw_lock)"]
        SQLite[("SQLite WAL (review_runs table)")]
    end

    Health --> Persist
    Health --> Settings

    Submit & Status & Decide --> ApiKey
    ApiKey --> Settings
    Submit & Decide --> Schemas

    Submit -->|"1. create_review (pending)"| Persist
    Submit -->|"2. enqueue(run_id)"| Runner
    Status -->|"get_review"| Persist
    Decide -->|"append_decision"| Persist

    Lifespan -->|"recover_on_startup / shutdown"| Runner
    Runner -->|"fresh Session per task"| Orchestrator

    Orchestrator --> S1 --> S2 --> S3 --> S4
    S1 --> Gemini
    S2 --> Geometry
    S2 --> Gemini
    S3 --> Geometry
    S3 --> Gemini
    S4 --> Gate
    S4 --> Gemini

    Orchestrator -->|"gate_findings() after each stage"| Gate
    Orchestrator -->|"save_results / append_event / update_status"| Persist
    Persist --> SQLite
```

## Review Pipeline & Human Approval Lifecycle

```mermaid
flowchart LR
    Req["POST /v1/reviews"] --> Auth["require_api_key + ReviewRequest Validation"]
    Auth -->|"201 Created"| Pending["SQLite: pending (create_review)"]
    Pending --> Queue["ReviewRunner.enqueue (In-Process Semaphore(1))"]
    Queue --> Claim["Orchestrator claims running"]

    Claim --> Stage1["Stage 1: RequirementsExtractionStage (Constraints + Brief Quotes)"]
    Stage1 --> CP1["gate_findings() + SQLite Checkpoint"]
    CP1 --> Stage2["Stage 2: UncertaintyDetectionStage (Missing Info + Ambiguities)"]
    Stage2 --> CP2["gate_findings() + SQLite Checkpoint"]
    CP2 --> Stage3["Stage 3: ArchitecturalAnalysisStage (Geometry + EV_* Catalogue + Claim Blocking)"]
    Stage3 --> CP3["gate_findings() + SQLite Checkpoint"]
    CP3 --> Stage4["Stage 4: SynthesisAndGatingStage (7-Section Summary + Disagreements)"]
    Stage4 --> CP4["gate_findings() + Final SQLite Save"]

    CP4 --> CheckApp{"Any unblocked requires_approval=True?"}
    CheckApp -->|"No"| Done["SQLite: completed"]
    CheckApp -->|"Yes"| Wait["SQLite: awaiting_approval"]
    Wait --> Human["POST /v1/reviews/{run_id}/decisions (accept / reject)"]
    Human --> AllResolved{"All required decisions recorded?"}
    AllResolved -->|"No"| Wait
    AllResolved -->|"Yes"| Done
```

## Implemented Architectural Constraints

- **Single-worker process model:** Runs with `uvicorn --workers 1`. Process-local `_rw_lock`, in-process `ReviewRunner` (`asyncio.Semaphore(1)`), and SQLite WAL checkpoints assume one worker process.
- **No external orchestration/queue infrastructure:** Plain Python `orchestrate_review()` and `ReviewRunner` — no LangChain, LangGraph, Redis, or Celery.
- **Public vs. protected endpoints:** `GET /health` is public (`SELECT 1` + boolean Gemini config); all `/v1/reviews` endpoints enforce `require_api_key` and fail closed (`503`) outside explicit `development` mode when `APP_API_KEY` is missing.
- **Deterministic geometry & grounded evidence:** All measurements, furniture fit, narrow-door checks, connectivity, missing-information checks, and unsupported-claim blocking live in Python (`app/tools/geometry.py`, `app/guard/evidence_gate.py`, stage validators); Gemini calls are isolated to `app/llm/client.py` with bounded retries (max 3 attempts, 60s budget).
- **Startup recovery & graceful shutdown:** FastAPI `lifespan` marks interrupted `running` runs as `failed` (preserving partial results with `degraded=True`), re-enqueues orphaned `pending` runs, and drains active tasks on shutdown.
