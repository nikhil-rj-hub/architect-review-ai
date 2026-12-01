# architect-review-ai

> RKITECT.AI Agentic Design Review Challenge — production-minded prototype.

Automated architectural design review powered by Gemini, with deterministic geometry, structured evidence, and human-in-the-loop approval.

## Quick Start

### Prerequisites

- Python 3.11 (3.10 works for local development)
- A Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) (optional for startup)

### Setup

```bash
# Clone and enter the project
cd architect-review-ai

# Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# (If PowerShell script execution is disabled, run commands directly via .\.venv\Scripts\python.exe -m ...)
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements-dev.txt

# Configure environment
cp .env.example .env
# Edit .env with your settings
```

### Run the Server

```bash
uvicorn app.main:app --reload --port 8000 --workers 1
# Windows PowerShell without venv activation:
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000 --workers 1
```

> **Single-worker constraint:** Multiple Uvicorn workers (`--workers > 1`) are **unsupported** with the current SQLite and process-local locking/runner architecture (`_rw_lock` and in-process `asyncio.Semaphore`). Always run with `--workers 1`.

The API will be available at `http://localhost:8000`:
- Health check (always public): `http://localhost:8000/health`
- Interactive Swagger UI: `http://localhost:8000/docs`

### Run with Docker

```bash
# Build image (from architect-review-ai/)
docker build -t architect-review-ai .

# Run with persistent /data volume (Dockerfile sets APP_ENV=production and DATABASE_URL=sqlite:////data/app.db)
docker run --rm -p 8000:8000 -v app-data:/data -e "APP_API_KEY=your-app-api-key" -e "GEMINI_API_KEY=your-gemini-api-key" architect-review-ai
```

### API Authentication (`APP_API_KEY` vs. `GEMINI_API_KEY`)

The service uses **two distinct keys** with separate purposes:

- **`APP_API_KEY` (Application API Key):** Protects all `/v1/reviews` endpoints (`POST /v1/reviews`, `GET /v1/reviews/{run_id}`, `POST /v1/reviews/{run_id}/decisions`). Clients supply it in either header:
  - `X-API-Key: <your-app-api-key>`
  - `Authorization: Bearer <your-app-api-key>`
  - *(Do not send conflicting credentials across both headers — conflicting headers are rejected with HTTP `401`.)*
- **`GEMINI_API_KEY` (Google Gemini Provider Key):** Server-side credential used solely by `app/llm/client.py` to call Google's Gemini API.
  - **Security Warning:** **NEVER** expose `GEMINI_API_KEY` to a browser, frontend bundle, mobile client, or API response.

#### Environment Rules (`APP_ENV`)

- **`APP_ENV=development`** (local default):
  - If `APP_API_KEY` is unset or blank, unauthenticated access to `/v1/reviews` is permitted with a development-only warning log.
  - To test authentication locally, set `APP_API_KEY` in `.env` (for example, generated via `python -c "import secrets; print(secrets.token_urlsafe(32))"`): once configured, all `/v1/reviews` calls require that key even in development.
- **`APP_ENV=production`** (or **any unknown / non-development** `APP_ENV` value):
  - **Fails closed:** if `APP_API_KEY` is unset or blank, `/v1/reviews` returns HTTP `503`.
  - If `APP_API_KEY` is configured, missing, malformed, conflicting, or invalid credentials return HTTP `401`.
- **`GET /health`** remains public in all environments and never triggers Gemini calls or exposes secrets.

Example authenticated requests (use `curl.exe` in Windows PowerShell):

```bash
# 1. Brief-only review submission (X-API-Key)
curl -X POST http://localhost:8000/v1/reviews \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-app-api-key" \
  -d '{"brief": "Design a 2-bedroom apartment."}'

# 2. Fixture-backed structured floor-plan submission (92 sq m challenge fixture)
curl -X POST http://localhost:8000/v1/reviews \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-app-api-key" \
  --data-binary @fixtures/rkitect_92sqm_challenge.json

# 3. Poll review status, findings, and pending approvals (Bearer auth)
curl http://localhost:8000/v1/reviews/<run_id> \
  -H "Authorization: Bearer your-app-api-key"

# 4. Record an architect decision ("accept" or "reject") for an awaiting_approval finding
curl -X POST http://localhost:8000/v1/reviews/<run_id>/decisions \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-app-api-key" \
  -d '{"finding_id": "<finding_id>", "action": "accept", "reviewer": "Lead Architect", "note": "Approved after checking circulation impact."}'
```

### Run Tests

```bash
pytest tests/ -v
```

### Verify Gemini Integration

Requires `GEMINI_API_KEY` in `.env`:

```bash
python -m app.llm.verify
```

This makes one real API call. It does **not** verify your free-tier quota — check that in [Google AI Studio](https://aistudio.google.com/apikey).

### Verify Database Persistence

```bash
# Write a marker
python -m app.db.verify_persistence write

# Restart the app, then read it back
python -m app.db.verify_persistence read
```

## Deployment (Railway)

### Environment Variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `DATABASE_URL` | Yes | `sqlite:///data/app.db` (`settings.py`); `sqlite:////data/app.db` (`Dockerfile`) | On Railway, mount `/data` and keep `sqlite:////data/app.db` (four slashes for absolute path) |
| `APP_ENV` | Yes (prod) | `development` (`settings.py`); `production` (`Dockerfile`) | Set to `production` on deployed servers (enforces fail-closed auth) |
| `APP_API_KEY` | Yes (prod) | — | Application key protecting `/v1/reviews` endpoints (distinct from `GEMINI_API_KEY`) |
| `GEMINI_API_KEY` | No* | — | Server-side Gemini API key from Google AI Studio (never expose to browsers/frontends) |
| `GEMINI_MODEL` | No | `gemini-3.1-flash-lite` | Gemini model identifier |
| `LOG_LEVEL` | No | `INFO` | Python log level |
| `PORT` | Auto | `8000` (`Dockerfile` / runtime only) | Set by Railway automatically; not a Pydantic app setting |

*Required for live LLM review analysis, not for startup.

### Railway Setup

1. Create a new project on [Railway](https://railway.app)
2. Connect this repository or deploy from the Dockerfile
3. Add a **Volume** mounted at `/data`
4. Set environment variables:
   - `APP_ENV=production`
   - `APP_API_KEY=<strong-random-secret>`
   - `DATABASE_URL=sqlite:////data/app.db`
   - `GEMINI_API_KEY=<your-gemini-key>`
5. **Disable sleep** (Settings → Networking → disable "Sleep after inactivity") for availability
6. Deploy

### Verify Railway Persistence

```bash
# Inside Railway shell or via railway run:
python -m app.db.verify_persistence write
# Restart the service
python -m app.db.verify_persistence read
# Redeploy, then read again
python -m app.db.verify_persistence read
```

## Project Structure

```
app/
  main.py              # FastAPI app, lifespan recovery/shutdown, and public /health endpoint
  api/reviews.py       # Protected /v1/reviews endpoints (submit, retrieve, decisions)
  core/                # Settings, auth, input/result schemas, orchestrator, ReviewRunner
  stages/              # 4 sequential stages (requirements, uncertainty, analysis, synthesis)
  tools/geometry.py    # Deterministic floor-plan geometry checks (no LLM calls)
  guard/               # Centralised evidence gate, confidence rubric, and approval rules
  llm/                 # Reusable Gemini REST client (bounded retries) and CLI verify script
  db/                  # SQLite WAL engine, ReviewRun model, locked persistence, verify script
tests/                 # Pytest test suite (isolated temp DBs, no live network calls)
fixtures/              # Synthetic sample payloads (rkitect_92sqm_challenge.json, README.md)
docs/                  # Architecture diagrams and confidence rubric
DEVELOPMENT_LOG.md     # Chronological engineering log, decisions, and corrections
AUTHORSHIP.md          # Human, AI-assisted, and third-party attribution
AGENTS.md              # Engineering guide and safety rules for coding agents
```

## License

Proprietary — RKITECT.AI Agentic Design Review Challenge submission.
