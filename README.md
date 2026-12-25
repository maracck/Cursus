# Local AI Agent Monitor

Self-hosted dashboard and timing proxy for local **Ollama** inference calls on `127.0.0.1`.

## Status: V1.0 Release (Phases 1–5 Complete)

- FastAPI timing proxy for:
  - `POST /v1/chat/completions` (OpenAI-compatible SSE & non-streaming)
  - `POST /api/chat` (native Ollama NDJSON & non-streaming)
- Background hardware poller (`nvidia-ml-py` + `psutil`):
  - Samples NVIDIA GPU utilization, VRAM used/total, GPU temperature, and host RAM every 500 ms during active calls (and wakes immediately when a call starts).
  - Polls every 2 s while idle without persisting idle DB rows.
  - Persists active-call samples to SQLite `hardware_samples` via the single-writer queue and matches them to calls with `sampled_at BETWEEN started_at AND completed_at`.
  - Gracefully falls back to `psutil-only` (RAM only, GPU fields `n/a`) when NVML or an NVIDIA GPU is unavailable (including CI runners).
- Monitoring & dashboard endpoints:
  - `GET /health` (includes `version: "1.0.0"`)
  - `GET /calls` (full-text `q` search, facet dropdowns, filters for `agent_name`, `model`, `quantization`, `task_type`, `status`, `api_type`, `reliable_only`, `cold_start`, `benchmark_run_id`, `exclude_benchmarks`, `since_ms`/`until_ms`, sorting, pagination; includes `hardware_summary` and `facets`)
  - `GET /calls/export` (export filtered/sorted calls as CSV or JSON; accepts `format=csv|json`, `include_prompts=false`, `limit`, and all `/calls` filter params)
  - `GET /calls/{id}` (includes matched `hardware_samples`, `hardware_summary`, and `benchmark_prompt` context)
  - `GET /metrics` (aggregated TPS/TTFT by task type, model, and agent; enriched `timeline` points and recent `hardware_samples`)
  - `GET /benchmarks/presets` (built-in fixed prompt sets: `quick`, `standard`, `coding`)
  - `GET /benchmarks/models` (installed Ollama models from `/api/tags` plus previously seen models)
  - `GET /benchmarks` (run history with per-model median TPS/TTFT/load summaries)
  - `POST /benchmarks` (start repeated fixed-prompt trials across models via native `/api/chat`)
  - `GET /benchmarks/{id}` (side-by-side median TPS, warm TTFT, load time, VRAM %, matched hardware, per-prompt matrix, and individual trials)
  - `GET /benchmarks/{id}/export` (export benchmark baselines as JSON or CSV with `scope=summary|prompts|trials`)
  - `POST /benchmarks/{id}/cancel` (cancel an active benchmark run and close upstream cleanly)
  - `GET /system/hardware` (Ollama online status, version, loaded models & VRAM share, live hardware reading, `poller_active`, `alert_defaults`)
  - `GET /stream` (Server-Sent Events: `snapshot`, `call_started`, `call_progress`, `call_completed`, `hardware_sample`, `system_status`, `benchmark_started`, `benchmark_progress`, `benchmark_completed`)
- Dark mission-control React + TypeScript UI (`frontend/`):
  - Configurable threshold alerts (High TTFT / Low TPS) with server defaults (`ALERT_*` env vars), localStorage overrides dialog in the top bar, live alert banner, KPI tile warnings, horizontal min-TPS line & highlighted markers on the timeline, and icon + text badges across Live, Calls, and Call Detail Drawer
  - CSV/JSON export controls in `Calls` (filtered history) and `Benchmarks` (baseline JSON, summary CSV, per-prompt CSV, trials CSV)
  - Accessibility & reduced-motion polish: skip link, high-contrast muted labels, global `:focus-visible` outlines, keyboard-accessible table rows & chart points, `aria-current`/`aria-pressed`/`aria-sort`/`aria-expanded` states, progress bar value text, icon + text labels on every warning/error state, and full `prefers-reduced-motion` support
  - KPI tiles (`TPS`, `TTFT`, `VRAM`, `GPU / Temp`) with sparklines, live NVML gauges, RAM spill badge, and eased tabular numbers
  - Shared-axis TPS, GPU VRAM %, and GPU Util % timeline chart with time-window filters (`5m`, `15m`, `All`) and hover tooltips
  - Speed by task type horizontal bar chart
  - Live streaming call feed showing model VRAM share and matched hardware load (`GPU %` / `Peak VRAM` or `n/a`), pulsing active calls, slide-in completed rows, and `Pause feed` buffering
  - Enhanced `Calls` inspector with debounced search, dynamic facet filters, reliability/cold-start/benchmark chips, sortable columns, pagination, timing breakdown bar, reliability notes, benchmark trial context, and matched hardware sample chart & table
  - `Benchmarks` tab to compare Ollama models and quantizations side by side on fixed or custom prompt sets with live SSE progress, cancellation, median TPS/TTFT bars, per-prompt matrix, and drill-down into individual trials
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
| `HARDWARE_POLLING_ENABLED` | `true` | Enable background GPU/VRAM/RAM/temperature poller |
| `HARDWARE_POLL_INTERVAL_MS` | `500` | Sampling & persistence interval while calls are active |
| `HARDWARE_IDLE_POLL_INTERVAL_MS` | `2000` | Live-only polling interval while no calls are active |
| `HARDWARE_GPU_INDEX` | `0` | NVIDIA GPU index queried via NVML |
| `ALERT_MAX_TTFT_MS` | `1500` | Default High TTFT alert threshold (ms) served to the UI |
| `ALERT_MIN_TPS` | `15` | Default Low TPS alert threshold (tok/s) served to the UI |
| `ALERT_IGNORE_COLD_STARTS` | `true` | Exclude cold-start calls from default High TTFT alerts |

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

## V1.0 Release Packaging

Pushing a `v*` tag (such as `v1.0.0`) triggers `.github/workflows/release.yml`, which runs backend lint/tests, builds `frontend/dist/`, and publishes release archives (`.tar.gz`, `.zip`, and standalone `frontend-dist-*.tar.gz`) to GitHub Releases.

```powershell
git push origin main
git push origin v1.0.0
```
