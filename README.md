# Local AI Agent Monitor

Self-hosted dashboard and timing proxy for local **Ollama** inference calls on `127.0.0.1`.

## Status: Phase 2 (Live Dashboard + SSE `/stream`)

- FastAPI timing proxy for:
  - `POST /v1/chat/completions` (OpenAI-compatible SSE & non-streaming)
  - `POST /api/chat` (native Ollama NDJSON & non-streaming)
- Monitoring & dashboard endpoints:
  - `GET /health`
  - `GET /calls` (filterable by `agent_name`, `model`, `task_type`, `status`)
  - `GET /calls/{id}`
  - `GET /metrics` (aggregated TPS/TTFT by task type, model, and agent; excludes errors, cancellations, unreliable TPS, and cold starts from warm TTFT averages)
  - `GET /system/hardware` (Ollama online status, version, loaded models & VRAM share; GPU poller arrives in Phase 3)
  - `GET /stream` (Server-Sent Events: `snapshot`, `call_started`, `call_progress`, `call_completed`, `system_status`)
- Dark mission-control React + TypeScript UI (`frontend/`):
  - KPI tiles (`TPS`, `TTFT`, `Model VRAM`, `GPU / Temp` slot) with sparklines & eased tabular numbers
  - Shared-axis TPS & Model VRAM timeline chart with hover tooltips
  - Speed by task type horizontal bar chart
  - Live streaming call feed with pulsing active calls, slide-in completed rows, and `Pause feed` buffering
  - Searchable/filterable `Calls` view and slide-over call detail drawer
  - `Benchmarks` tab placeholder (Phase 4)
- SQLite in **WAL mode** with a single-writer async queue and schema prepared for all V1 tables (`inference_calls`, `hardware_samples`, `benchmark_runs`, `benchmark_prompts`).
- Strict localhost defaults (`127.0.0.1:8787` proxying to `http://127.0.0.1:11434`).
- Prompt/response text capture disabled by default (`STORE_PROMPTS=false`).

## Setup (Windows PowerShell)

```powershell
# Backend
uv venv backend\.venv
uv pip install --python backend\.venv\Scripts\python.exe -r backend\requirements.txt

# Frontend (use npm.cmd if PowerShell blocks npm.ps1)
cd frontend
npm.cmd install
npm.cmd run build
cd ..
```

## Run

### Option A: Single server (built dashboard served by FastAPI)
Once `frontend/dist/` is built, FastAPI serves both the dashboard UI and proxy on `127.0.0.1:8787`:

```powershell
backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8787
```

Open **http://127.0.0.1:8787**.

### Option B: Dev mode (Vite HMR)
Run the backend on `127.0.0.1:8787` and in another terminal:

```powershell
cd frontend
npm.cmd run dev
```

Open **http://127.0.0.1:5173** (proxies API/SSE/Ollama routes to `127.0.0.1:8787`).

Environment variables:

| Variable | Default | Description |
|---|---|---|
| `MONITOR_HOST` | `127.0.0.1` | Bind host for the proxy |
| `MONITOR_PORT` | `8787` | Bind port for the proxy |
| `OLLAMA_BASE_URL` | `http://127.0.0.1:11434` | Upstream Ollama URL |
| `MONITOR_DB_PATH` | `backend/data/monitor.db` | SQLite database file path |
| `STORE_PROMPTS` | `false` | Store raw prompt/response text when `true`/`1`/`yes` |
| `COLD_START_THRESHOLD_MS` | `500` | Cold-start threshold for `/api/chat` `load_ms` |
| `UPSTREAM_TIMEOUT_S` | `300` | Timeout for upstream inference requests |
| `METADATA_TIMEOUT_S` | `1.5` | Timeout for `/api/ps` and `/api/show` lookups |

Agent metadata headers (optional):

- `X-Agent-Name`
- `X-Task-Type`
- `X-Trace-ID`
- `X-Benchmark-Run-ID`
- `X-Benchmark-Prompt-ID`

## Test & Lint (CI)

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request with no GPU or Ollama required:

```powershell
# Backend lint
backend\.venv\Scripts\python.exe -m ruff check backend

# Backend tests
Set-Location backend
.\.venv\Scripts\python.exe -m pytest tests -v
Set-Location ..

# Frontend typecheck + production build
Set-Location frontend
npm.cmd run build
Set-Location ..
```

SQLite schema version is tracked with `PRAGMA user_version` (`SCHEMA_VERSION = 1` in `backend/app/db.py`).
