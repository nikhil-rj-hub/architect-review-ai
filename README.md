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
# Windows:
.venv\Scripts\activate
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
```

> **Single-worker constraint:** Multiple Uvicorn workers (`--workers > 1`) are **unsupported** with the current SQLite and process-local locking/runner architecture (`_rw_lock` and in-process `asyncio.Semaphore`). Always run with `--workers 1`.

The API will be available at `http://localhost:8000`. Check health at `http://localhost:8000/health`.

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
| `DATABASE_URL` | Yes | — | `sqlite:////data/app.db` (note four slashes for absolute path) |
| `GEMINI_API_KEY` | No* | — | Gemini API key from Google AI Studio |
| `GEMINI_MODEL` | No | `gemini-3.1-flash-lite` | Gemini model identifier |
| `APP_ENV` | No | `development` | Environment name |
| `LOG_LEVEL` | No | `INFO` | Python log level |
| `PORT` | Auto | `8000` | Set by Railway automatically |

*Required for review analysis, not for startup.

### Railway Setup

1. Create a new project on [Railway](https://railway.app)
2. Connect this repository or deploy from the Dockerfile
3. Add a **Volume** mounted at `/data`
4. Set environment variables:
   - `DATABASE_URL=sqlite:////data/app.db`
   - `GEMINI_API_KEY=<your-key>`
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
  main.py          # FastAPI app and /health endpoint
  api/             # HTTP route handlers (later milestones)
  core/            # Settings, orchestrator, planner, run state
  stages/          # Specialist analysis stages
  tools/           # File loading and geometry utilities
  guard/           # Evidence gate and approval rules
  llm/             # All model interaction (Gemini)
  db/              # Database persistence
tests/             # Pytest test suite
fixtures/          # Test input files
docs/              # Architecture, development log, rubric
```

## License

Proprietary — RKITECT.AI Agentic Design Review Challenge submission.
