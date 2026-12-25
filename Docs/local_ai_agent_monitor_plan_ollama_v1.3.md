# Local AI Agent Monitor: Plan v1.3 (Build First)

## 1. Overview

A self-hosted dashboard that shows how local AI models perform, targeting **Ollama** as the primary inference engine for V1. Local agents send their requests through a lightweight FastAPI proxy, which records exact speed, tokens, and hardware utilization without altering or slowing down responses. Everything stays on `127.0.0.1`, with no cloud API keys.

## 2. Goals

- Measure tokens per second (TPS), time-to-first-token (TTFT), and model load time for every local Ollama call.
- Group results by agent, model, quantization, and task type.
- Show GPU and memory use alongside generation speed on a shared time axis.
- Compare models and quantizations fairly using fixed, repeated benchmark prompts.

**Not in V1:** user accounts, LAN access, multi-AI chat orchestrator, browser extension, cloud APIs.

## 3. Features

| Priority | Feature |
|---|---|
| Must have | Ollama proxy for `/v1/chat/completions` and native `/api/chat`, task tagging headers, SQLite (WAL) storage, live TPS/TTFT/load metrics |
| Should have | Hardware poller, shared-axis history charts, call detail view, fixed-prompt benchmark runner |
| Could have | Threshold alerts, CSV/JSON export, tool-call latency timing |

## 4. UI Direction

**Look:** Dark "mission control" interface—near-black background, thin panel borders, single cyan accent, amber for warnings, red for failures. All live numeric readouts use a monospace font (`tabular-nums`) to prevent layout jitter.

```
+-------------------------------------------------------------+
| AGENT MONITOR          ollama: online       [Pause feed]    |
+---------------+---------------+---------------+-------------+
| TPS (live)    | TTFT          | VRAM          | GPU         |
| big number    | big number    | gauge         | gauge       |
| sparkline     | sparkline     |               | temperature |
+---------------+---------------+---------------+-------------+
| TPS and VRAM over time (shared time axis)                   |
+------------------------------+------------------------------+
| Speed by task type           | Live call feed               |
| (bar or box chart)           | agent, model, task, status   |
+------------------------------+------------------------------+
```

| Screen | Contents |
|---|---|
| **Live** | Metric tiles, shared-axis TPS/VRAM timeline, streaming call feed |
| **Calls** | Searchable history; click a row for timings, reliability badge, and matched hardware samples |
| **Benchmarks** | Select Ollama models + prompt set, run repeated trials, compare median TPS/TTFT side by side |

**Motion & Accessibility:** Numbers ease to new values, new feed rows slide in, and active calls pulse (respecting `prefers-reduced-motion`). Pair all warning/error colors with an icon or text label.

## 5. Architecture

```
Local agents --> Proxy (FastAPI: /v1 and /api/chat) --> Ollama (127.0.0.1:11434)
                   |
Hardware poller --> SQLite (WAL, single-writer queue)
                   |
              FastAPI --SSE--> React + TypeScript Dashboard
```

**Stack:** Python, FastAPI, `httpx` (async streaming), SQLite (WAL mode), React, TypeScript, Vite.

### Ollama Integration Details
- Default upstream URL: `http://127.0.0.1:11434` (configurable via `OLLAMA_BASE_URL`).
- On `/v1/chat/completions` streams, the proxy adds `stream_options: {"include_usage": true}` if omitted. If the agent did not ask for it, the proxy records the extra usage chunk and does not forward it.
- Native `/api/chat` streams newline-delimited JSON. Its final chunk supplies `load_duration`, `eval_count` and `eval_duration` (durations in nanoseconds).
- Calls through `/v1` show `load_ms` as `n/a`. Benchmarks always use `/api/chat`.
- Before forwarding a `/v1` call, check `/api/ps`. If the model is not loaded, set `is_cold_start = true`. Start the TTFT timer after this check.
- `/v1/responses` is not proxied in V1, so agents must use Chat Completions or `/api/chat`.
- Look up quantization with `/api/show` and cache it per model.
- Calculate `model_vram_pct` as `size_vram / size * 100` from `/api/ps`. Below 100% means part of the model is outside VRAM.

## 6. Data Model (SQLite with WAL Mode)

| Table | Fields |
|---|---|
| `inference_calls` | `id`, `trace_id`, `agent_name`, `task_type`, `model`, `quantization`, `engine` (`ollama`), `api_type` (`openai` \| `native`), `status` (`ok` \| `error` \| `cancelled`), `error_message` (optional), `input_tokens`, `output_tokens`, `load_ms`, `is_cold_start`, `ttft_ms`, `generation_ms`, `tps`, `tps_source` (`engine` \| `proxy`), `is_reliable_tps`, `model_vram_pct`, `prompt_text` (optional), `response_text` (optional), `benchmark_run_id`, `benchmark_prompt_id`, `started_at`, `completed_at` |
| `hardware_samples` | `id`, `gpu_util_pct`, `vram_used_mb`, `ram_used_mb`, `temperature_c`, `sampled_at` |
| `benchmark_runs` | `id`, `prompt_set`, `repetitions`, `settings`, `created_at` |
| `benchmark_prompts` | `id`, `prompt_set`, `task_type`, `prompt_text` |

*Samples are taken every 500 ms during active calls and matched with `sampled_at BETWEEN started_at AND completed_at`. All three are UTC epoch milliseconds. Measure durations with a monotonic clock. A call with no reading shows `n/a`. When calls overlap, samples represent total machine load.*

## 7. API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/chat/completions` | OpenAI-compatible timing proxy to Ollama |
| `POST` | `/api/chat` | Native Ollama timing proxy |
| `GET` | `/calls` | Searchable, filterable call history |
| `GET` | `/calls/{id}` | Detailed timings, token counts, and matched hardware samples |
| `GET` | `/metrics` | Aggregated TPS/TTFT by agent, model, quantization, and task type |
| `POST` | `/benchmarks` | Start a fixed-prompt benchmark run |
| `GET` | `/benchmarks/{id}` | Benchmark results (median TPS, TTFT, load time) |
| `GET` | `/stream` | Server-Sent Events (SSE) for live dashboard updates |
| `GET` | `/system/hardware` | Latest hardware reading + Ollama status |

**Agent metadata headers:** `X-Agent-Name`, `X-Task-Type`, `X-Trace-ID`.

## 8. Development Process (SDLC and CI/CD)

*Adopted during Phase 2.*

- **SDLC model:** Incremental. Each phase goes through design, build, test and review.
- **Tests:** `pytest` against a fake Ollama that replays recorded streams. Start with one streamed call per route, one cancelled call and one Ollama error, then add tests with each feature.
- **CI:** GitHub Actions on every push and pull request: `ruff`, `pytest` and the frontend build with type check. No GPU or model needed.
- **CD:** No automatic deployment, since the app runs on `127.0.0.1`. Tag a release with the built dashboard at Phase 5.
- **Maintenance:** Pin dependency versions, version the SQLite schema, and re-record test streams after an Ollama upgrade.

## 9. Build Phases

| Phase | Work | Done When |
|---|---|---|
| **1. Proxy & DB** | Both proxy routes + usage chunk handling + SQLite WAL writer queue | Streamed requests on both routes keep the expected format, with timings, token counts and status saved, including a cancelled and a failed request |
| **2. Live Dashboard** | React mission-control UI + SSE stream + Phase 1 proxy tests and CI workflow | Live TPS, TTFT, and call feed update in real time as Ollama generates, the SSE stream has a test, and CI passes |
| **3. Hardware Poller** | Background GPU/VRAM/RAM sampler + shared-axis timeline | Each call shows its hardware readings (or `n/a`) and model VRAM share |
| **4. History & Benchmarks** | Searchable call inspector + repeated benchmark runner | Two Ollama quantizations (e.g., `Q4_K_M` vs. `Q8_0`) can be compared on identical prompts |
| **5. Polish** | Reduced-motion animations, threshold alerts, CSV/JSON export | Alerts flag high TTFT/low TPS and baselines export cleanly |

## 10. Measurement Rules

- **Use engine-reported tokens:** Count tokens from `usage` (`/v1`) or `eval_count` (`/api/chat`), never from stream chunks.
- **First token:** Set `t_first_token` on the first non-empty output, ignoring role-only and empty chunks:
  - `/api/chat`: `message.thinking`, `message.content` or `message.tool_calls`
  - `/v1`: `delta.reasoning`, `delta.reasoning_content`, `delta.content` or `delta.tool_calls`
- **Non-streaming calls:** The proxy cannot measure TTFT, so show `n/a`. On `/v1`, store `tps = NULL`, since there is no `eval_duration`.
- **TPS on `/api/chat`:** Use `eval_count / eval_duration` (converted from nanoseconds), streaming or not.
- **TPS on streamed `/v1`:**
  $$\text{TPS} = \frac{\text{output\_tokens}}{t_{\text{end}} - t_{\text{first\_token}}}$$
- **Tool-call replies on `/v1`:** If the reply is only tool calls, set `is_reliable_tps = false`, because they can arrive in one burst.
- **Short-reply filter:** Set `is_reliable_tps = false` (and exclude from chart averages by default) if `output_tokens < 15` or `generation_ms < 150`.
- **Separate cold starts:** On `/api/chat`, record `load_ms` and set `is_cold_start = load_ms >= 500` (configurable), since warm calls can report a small non-zero load time. On `/v1`, use the `/api/ps` check. Keep cold calls out of warm TTFT averages.
- **Failures:** A client disconnect is `cancelled`. An HTTP 4xx/5xx, an `error` object inside a stream, or a stream that ends early is `error`. Save the row in all cases, close the upstream request on cancel, and exclude both from TPS/TTFT averages.
- **Median benchmarks:** Run each benchmark prompt multiple times under identical settings and report the median.

## 11. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Proxy slows or alters replies | Forward SSE chunks immediately; enqueue SQLite writes in a background task |
| Missing token counts in streams | Request usage on `/v1`; read the final chunk on `/api/chat` |
| Engine differences later | Keep Ollama-specific parsing behind a single adapter interface; show missing fields as `n/a` |
| SQLite write locks | Enable WAL mode, set `busy_timeout`, and route all inserts through a single async writer queue |
| Local prompt privacy | Bind strictly to `127.0.0.1`; store raw prompt/completion text only when explicitly enabled |

## 12. Open Decision to Confirm

- **GPU & OS:** Which GPU/OS is running Ollama? Needed before Phase 3 to choose the hardware reader.