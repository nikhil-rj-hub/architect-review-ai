# Authorship

> Tracking who or what produced each part of this codebase.

## Code Written by Me (Human)
- Project requirements and milestone specifications
- Design decisions and architectural direction
- Review and approval of all generated code

## Code Proposed by AI Coding Tools
- **Antigravity (Claude Opus 4.6 Thinking)** — Milestone 0:
  - Repository structure and all initial files
  - FastAPI application skeleton (`app/main.py`)
  - Pydantic settings (`app/core/settings.py`)
  - SQLAlchemy session infrastructure (`app/db/session.py`)
  - Gemini verification script (`app/llm/verify.py`)
  - Persistence verification script (`app/db/verify_persistence.py`)
  - Pytest test suite (`tests/test_health.py`)
  - Dockerfile and deployment configuration
  - All documentation (README, AGENTS.md, architecture, confidence rubric)

All AI-generated code was reviewed and approved before commit.

## Third-Party Components
| Component | Version | License | Purpose |
|---|---|---|---|
| FastAPI | 0.115.6 | MIT | HTTP framework |
| Uvicorn | 0.34.0 | BSD-3 | ASGI server |
| Pydantic | 2.10.4 | MIT | Data validation |
| pydantic-settings | 2.7.1 | MIT | Settings management |
| python-dotenv | 1.0.1 | BSD-3 | .env file loading |
| SQLAlchemy | 2.0.36 | MIT | Database ORM/toolkit |
| httpx | 0.28.1 | BSD-3 | HTTP client |
| pytest | 8.3.4 | MIT | Testing framework |
