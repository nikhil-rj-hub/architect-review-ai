# Architecture — architect-review-ai

> Planned system architecture. **This diagram shows the target design, not what
> is currently implemented.** Milestone 0 delivers only the skeleton (settings,
> database, health endpoint).

## System Overview

```mermaid
flowchart TD
    subgraph API["API Layer (app/api)"]
        Health["GET /health"]
        Submit["POST /v1/reviews"]
        Status["GET /v1/reviews/{run_id}"]
        Decide["POST /v1/reviews/{run_id}/decisions"]
    end

    subgraph Core["Core (app/core)"]
        Settings["Settings"]
        Orchestrator["Orchestrator"]
        Planner["Planner"]
        RunState["Run State"]
    end

    subgraph Stages["Specialist Stages (app/stages)"]
        S1["Spatial Analysis"]
        S2["Structural Assessment"]
        S3["Environmental / Orientation"]
        S4["Compliance Check"]
        S5["Accessibility Review"]
    end

    subgraph Tools["Tools (app/tools)"]
        FileLoader["File Loader"]
        Geometry["Geometry Engine"]
    end

    subgraph Guard["Guard (app/guard)"]
        EvidenceGate["Evidence Gate"]
        ApprovalRules["Approval Rules"]
    end

    subgraph LLM["LLM (app/llm)"]
        GeminiClient["Gemini Client"]
    end

    subgraph DB["Database (app/db)"]
        Sessions["Session Infrastructure"]
        Models["Schema / Models"]
    end

    Submit --> Orchestrator
    Status --> RunState
    Decide --> ApprovalRules

    Orchestrator --> Planner
    Planner --> S1 & S2 & S3 & S4 & S5

    S1 & S2 & S3 & S4 & S5 --> Tools
    S1 & S2 & S3 & S4 & S5 --> GeminiClient

    S1 & S2 & S3 & S4 & S5 --> EvidenceGate
    EvidenceGate --> Orchestrator

    Orchestrator --> DB
    RunState --> DB

    Health --> Sessions
```

## Data Flow (Planned)

```mermaid
flowchart LR
    Upload["Design Files"] --> Ingest
    Ingest --> Brief["Brief Extraction"]
    Brief --> Uncertainty["Uncertainty Checks"]
    Uncertainty --> Plan["Planner"]
    Plan --> Stages["5 Specialist Stages"]
    Stages --> Gate["Evidence Gate"]
    Gate --> Conflicts["Conflict Resolution"]
    Conflicts --> Synthesis["Synthesis"]
    Synthesis --> Approval["Human Approval"]
    Approval --> Report["Final Report"]
```

## Key Constraints

- **LLM calls only in `app/llm/`** — all other modules use deterministic logic
- **Measurements from geometry, not from the model**
- **Every finding carries evidence type and confidence label**
- **High-impact items require human approval**
- **Partial results preserved on failure**
