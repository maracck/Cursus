from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import httpx
from pydantic import BaseModel, Field, field_validator

from app.adapters.ollama import (
    OllamaAdapter,
    OllamaNativeStreamParser,
    serialize_messages_for_storage,
)
from app.config import Settings
from app.db import DatabaseManager
from app.events import LiveEventHub
from app.models import (
    BenchmarkPromptRecord,
    BenchmarkRunRecord,
    CallStatus,
    InferenceCallRecord,
    new_benchmark_run_id,
    utc_now_ms,
)

logger = logging.getLogger(__name__)


BUILTIN_PROMPT_SETS: dict[str, dict[str, Any]] = {
    "quick": {
        "id": "quick",
        "name": "Quick (3 prompts)",
        "description": "Fast smoke comparison across coding, summarization, and reasoning.",
        "prompts": [
            {
                "id": "quick:coding:1",
                "task_type": "coding",
                "prompt_text": (
                    "Write a Python function `lru_cache_ttl(max_size: int, ttl_s: float)` sketch "
                    "or class that evicts least-recently-used and expired entries. Include brief "
                    "docstrings and type annotations."
                ),
            },
            {
                "id": "quick:summarization:1",
                "task_type": "summarization",
                "prompt_text": (
                    "Summarize in 3 concise bullet points why SQLite WAL mode helps concurrent "
                    "readers and a single writer in a local telemetry dashboard."
                ),
            },
            {
                "id": "quick:reasoning:1",
                "task_type": "reasoning",
                "prompt_text": (
                    "A local model runs at 40 tok/s with 120 ms warm TTFT and 1800 ms cold load. "
                    "Compare total latency for a 200-token reply on a warm start versus a cold start. "
                    "Show the arithmetic."
                ),
            },
        ],
    },
    "standard": {
        "id": "standard",
        "name": "Standard (5 prompts)",
        "description": (
            "Balanced comparison across coding, summarization, reasoning, extraction, and instruction."
        ),
        "prompts": [
            {
                "id": "standard:coding:1",
                "task_type": "coding",
                "prompt_text": (
                    "Write a TypeScript helper `median(values: number[]): number | null` that "
                    "handles empty arrays, ignores NaN values, and does not mutate the input array. "
                    "Explain the time complexity."
                ),
            },
            {
                "id": "standard:summarization:1",
                "task_type": "summarization",
                "prompt_text": (
                    "Explain the trade-off between Q4_K_M and Q8_0 model quantization in 4 short "
                    "bullet points covering VRAM footprint, generation speed, and output quality."
                ),
            },
            {
                "id": "standard:reasoning:1",
                "task_type": "reasoning",
                "prompt_text": (
                    "You have 4 GB of VRAM. A 4B model uses 3.1 GB weights and 1.4 GB KV cache at "
                    "the chosen context length. Explain what happens during inference and give two "
                    "concrete adjustments to keep 100% of layers in VRAM."
                ),
            },
            {
                "id": "standard:extraction:1",
                "task_type": "extraction",
                "prompt_text": (
                    "Extract a JSON object with keys `model`, `quant`, `tps`, and `ttft_ms` from: "
                    "'Benchmark ran on llama3.2:3b (Q4_K_M), reaching 52.4 tokens/sec with 185 ms "
                    "warm time-to-first-token.' Add one sentence confirming the types."
                ),
            },
            {
                "id": "standard:instruction:1",
                "task_type": "instruction",
                "prompt_text": (
                    "Write a 4-step checklist for validating a local LLM latency regression before "
                    "merging a proxy change. Keep each step under 20 words."
                ),
            },
        ],
    },
    "coding": {
        "id": "coding",
        "name": "Coding (3 prompts)",
        "description": "Focused code generation and debugging workload.",
        "prompts": [
            {
                "id": "coding:algorithm:1",
                "task_type": "coding",
                "prompt_text": (
                    "Implement a Python function `merge_intervals(intervals: list[tuple[int, int]])` "
                    "that merges overlapping integer intervals and returns them sorted. Include "
                    "edge-case handling and a quick example."
                ),
            },
            {
                "id": "coding:sql:1",
                "task_type": "coding",
                "prompt_text": (
                    "Write an SQLite query to compute call count, average TPS, and error count per "
                    "model over the last 24 hours from table `inference_calls(model, status, tps, "
                    "is_reliable_tps, started_at)` where `started_at` is epoch milliseconds."
                ),
            },
            {
                "id": "coding:debugging:1",
                "task_type": "debugging",
                "prompt_text": (
                    "Explain three common causes of a FastAPI SSE endpoint leaking resources or "
                    "hanging on client disconnect, and how to fix each one cleanly in asyncio."
                ),
            },
        ],
    },
}


class BenchmarkConflictError(Exception):
    """Raised when attempting to start a benchmark while another run is active."""


class BenchmarkValidationError(Exception):
    """Raised when a benchmark request references invalid prompt sets or inputs."""


class CustomPromptInput(BaseModel):
    task_type: str = Field(default="general", max_length=80)
    prompt_text: str = Field(..., min_length=1, max_length=8000)

    @field_validator("task_type")
    @classmethod
    def _clean_task_type(cls, value: str) -> str:
        cleaned = value.strip()
        return cleaned or "general"

    @field_validator("prompt_text")
    @classmethod
    def _clean_prompt_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("prompt_text must not be empty")
        return cleaned


class BenchmarkCreateRequest(BaseModel):
    models: list[str] = Field(..., min_length=1, max_length=10)
    prompt_set: str = Field(default="quick", min_length=1, max_length=80)
    repetitions: int = Field(default=3, ge=1, le=20)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    num_predict: int | None = Field(default=256, ge=1, le=4096)
    seed: int | None = 42
    keep_alive: str | None = Field(default="5m", max_length=40)
    warmup: bool = False
    prompts: list[CustomPromptInput] | None = Field(default=None, max_length=25)

    @field_validator("models")
    @classmethod
    def _clean_models(cls, values: list[str]) -> list[str]:
        deduped: list[str] = []
        seen: set[str] = set()
        for raw in values:
            model = raw.strip()
            if not model:
                continue
            if model not in seen:
                seen.add(model)
                deduped.append(model)
        if not deduped:
            raise ValueError("At least one non-empty model name is required")
        return deduped

    @field_validator("prompt_set")
    @classmethod
    def _clean_prompt_set(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("prompt_set must not be empty")
        return cleaned


def _error_preview(body: bytes, max_chars: int = 300) -> str:
    text = body.decode("utf-8", errors="replace").strip()
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text


class BenchmarkRunner:
    def __init__(
        self,
        *,
        settings: Settings,
        http_client: httpx.AsyncClient,
        adapter: OllamaAdapter,
        db: DatabaseManager,
        events: LiveEventHub,
    ) -> None:
        self._settings = settings
        self._client = http_client
        self._adapter = adapter
        self._db = db
        self._events = events
        self._lock = asyncio.Lock()
        self._active_run_id: str | None = None
        self._active_task: asyncio.Task[None] | None = None
        self._live_progress: dict[str, Any] | None = None

    @property
    def active_run_id(self) -> str | None:
        if self._active_task is not None and not self._active_task.done():
            return self._active_run_id
        return None

    def get_live_progress(self, run_id: str) -> dict[str, Any] | None:
        if self.active_run_id == run_id and self._live_progress is not None:
            return dict(self._live_progress)
        return None

    def list_presets(self) -> list[dict[str, Any]]:
        return [
            {
                "id": preset["id"],
                "name": preset["name"],
                "description": preset["description"],
                "prompts": [
                    {
                        "id": p["id"],
                        "prompt_set": preset["id"],
                        "task_type": p["task_type"],
                        "prompt_text": p["prompt_text"],
                    }
                    for p in preset["prompts"]
                ],
            }
            for preset in BUILTIN_PROMPT_SETS.values()
        ]

    async def start_run(self, req: BenchmarkCreateRequest) -> dict[str, Any]:
        async with self._lock:
            if self._active_task is not None and not self._active_task.done():
                raise BenchmarkConflictError(
                    f"Benchmark run {self._active_run_id} is already in progress"
                )

            run_id = new_benchmark_run_id()
            prompt_records: list[BenchmarkPromptRecord] = []
            prompt_set = req.prompt_set

            if req.prompts is not None and len(req.prompts) > 0:
                prompt_set = req.prompt_set or "custom"
                for idx, item in enumerate(req.prompts, start=1):
                    prompt_records.append(
                        BenchmarkPromptRecord(
                            id=f"custom:{run_id}:{idx}",
                            prompt_set=prompt_set,
                            task_type=item.task_type,
                            prompt_text=item.prompt_text,
                        )
                    )
            else:
                builtin = BUILTIN_PROMPT_SETS.get(prompt_set)
                if builtin is not None:
                    for item in builtin["prompts"]:
                        prompt_records.append(
                            BenchmarkPromptRecord(
                                id=str(item["id"]),
                                prompt_set=prompt_set,
                                task_type=str(item["task_type"]),
                                prompt_text=str(item["prompt_text"]),
                            )
                        )
                else:
                    existing = await self._db.get_benchmark_prompts_by_set(prompt_set)
                    if not existing:
                        available = ", ".join(BUILTIN_PROMPT_SETS.keys())
                        raise BenchmarkValidationError(
                            f"Unknown prompt_set '{prompt_set}'. Available presets: {available}"
                        )
                    for item in existing:
                        prompt_records.append(
                            BenchmarkPromptRecord(
                                id=str(item["id"]),
                                prompt_set=str(item["prompt_set"]),
                                task_type=item.get("task_type"),
                                prompt_text=str(item["prompt_text"]),
                            )
                        )

            settings_dict: dict[str, Any] = {
                "models": req.models,
                "prompt_ids": [p.id for p in prompt_records],
                "temperature": req.temperature,
                "num_predict": req.num_predict,
                "seed": req.seed,
                "keep_alive": req.keep_alive,
                "warmup": req.warmup,
                "status": "running",
                "completed_at": None,
                "error_message": None,
            }
            run_record = BenchmarkRunRecord(
                id=run_id,
                prompt_set=prompt_set,
                repetitions=req.repetitions,
                settings=json.dumps(settings_dict, ensure_ascii=False),
                created_at=utc_now_ms(),
            )
            # Commit run + prompts BEFORE launching background task so FKs always succeed.
            await self._db.create_benchmark_run(run_record, prompt_records)

            total_trials = len(req.models) * len(prompt_records) * req.repetitions
            self._active_run_id = run_id
            self._live_progress = {
                "status": "running",
                "total_trials": total_trials,
                "completed_trials": 0,
                "failed_trials": 0,
                "current_model": req.models[0],
                "current_prompt_id": prompt_records[0].id,
                "current_repetition": 1,
            }
            self._events.publish(
                "benchmark_started",
                {
                    "run_id": run_id,
                    "prompt_set": prompt_set,
                    "models": req.models,
                    "repetitions": req.repetitions,
                    **self._live_progress,
                },
            )
            self._active_task = asyncio.create_task(
                self._execute_run(
                    run_id=run_id,
                    models=req.models,
                    prompts=prompt_records,
                    repetitions=req.repetitions,
                    settings_dict=settings_dict,
                ),
                name=f"benchmark-{run_id[:8]}",
            )

        detail = await self._db.get_benchmark_run(run_id)
        if detail is not None:
            live = self.get_live_progress(run_id)
            if live is not None:
                detail["progress"] = live
            return detail
        return {
            "id": run_id,
            "prompt_set": prompt_set,
            "repetitions": req.repetitions,
            "status": "running",
            "settings": settings_dict,
            "progress": dict(self._live_progress or {}),
            "prompts": [p.to_dict() for p in prompt_records],
            "by_model": [],
            "by_prompt": [],
            "trials": [],
        }

    async def _run_warmup(self, model: str, keep_alive: str | None) -> None:
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "messages": [{"role": "user", "content": "Hi"}],
            "options": {"num_predict": 1},
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        try:
            resp = await self._client.post(
                f"{self._settings.ollama_base_url}/api/chat",
                json=payload,
                timeout=self._settings.upstream_timeout_s,
            )
            await resp.aclose()
        except asyncio.CancelledError:
            raise
        except httpx.HTTPError as exc:
            logger.debug("Benchmark warmup failed for %s: %s", model, exc)

    async def _run_single_trial(
        self,
        *,
        run_id: str,
        model: str,
        prompt: BenchmarkPromptRecord,
        settings_dict: dict[str, Any],
    ) -> CallStatus:
        options: dict[str, Any] = {}
        if settings_dict.get("temperature") is not None:
            options["temperature"] = settings_dict["temperature"]
        if settings_dict.get("num_predict") is not None:
            options["num_predict"] = settings_dict["num_predict"]
        if settings_dict.get("seed") is not None:
            options["seed"] = settings_dict["seed"]

        payload: dict[str, Any] = {
            "model": model,
            "stream": True,
            "messages": [{"role": "user", "content": prompt.prompt_text}],
            "options": options,
        }
        if settings_dict.get("keep_alive") is not None:
            payload["keep_alive"] = settings_dict["keep_alive"]

        prompt_text = (
            serialize_messages_for_storage(payload) if self._settings.store_prompts else None
        )
        started_at = utc_now_ms()
        t_start = time.perf_counter()
        record = InferenceCallRecord(
            trace_id=f"bench-{run_id}",
            agent_name="benchmark-runner",
            task_type=prompt.task_type,
            model=model,
            engine="ollama",
            api_type="native",
            prompt_text=prompt_text,
            benchmark_run_id=run_id,
            benchmark_prompt_id=prompt.id,
            started_at=started_at,
            completed_at=started_at,
        )
        self._events.mark_call_started(
            {
                "id": record.id,
                "model": record.model,
                "api_type": record.api_type,
                "agent_name": record.agent_name,
                "task_type": record.task_type,
                "trace_id": record.trace_id,
                "is_cold_start": record.is_cold_start,
                "model_vram_pct": record.model_vram_pct,
                "started_at": record.started_at,
            }
        )

        upstream_resp: httpx.Response | None = None
        parser = OllamaNativeStreamParser(capture_response=self._settings.store_prompts)
        status: CallStatus = "ok"
        error_message: str | None = None
        try:
            upstream_req = self._client.build_request(
                "POST",
                f"{self._settings.ollama_base_url}/api/chat",
                headers={"content-type": "application/json"},
                content=json.dumps(payload).encode("utf-8"),
                timeout=self._settings.upstream_timeout_s,
            )
            upstream_resp = await self._client.send(upstream_req, stream=True)
            if upstream_resp.status_code >= 400:
                err_body = await upstream_resp.aread()
                status = "error"
                error_message = f"HTTP {upstream_resp.status_code}: {_error_preview(err_body)}"
                return status

            chunks_seen = 0
            emitted_ttft = False
            last_progress_emit = 0.0
            async for chunk in upstream_resp.aiter_bytes():
                for _out_chunk in parser.feed(chunk):
                    chunks_seen += 1
                    now = time.perf_counter()
                    first_token_just_arrived = (
                        parser.t_first_token is not None and not emitted_ttft
                    )
                    if first_token_just_arrived or (now - last_progress_emit) >= 0.25:
                        if parser.t_first_token is not None:
                            emitted_ttft = True
                        last_progress_emit = now
                        self._events.mark_call_progress(
                            record.id,
                            ttft_ms=(
                                (parser.t_first_token - t_start) * 1000.0
                                if parser.t_first_token is not None
                                else None
                            ),
                            elapsed_ms=(now - t_start) * 1000.0,
                            output_chunks=chunks_seen,
                        )
            for _out_chunk in parser.finish():
                chunks_seen += 1

            metrics = parser.finalize_metrics(
                t_start=t_start,
                cold_start_threshold_ms=self._settings.cold_start_threshold_ms,
                status=status,
                error_message=error_message,
            )
            for key, value in metrics.items():
                setattr(record, key, value)
            status = record.status
            error_message = record.error_message
            return status
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except httpx.HTTPError as exc:
            status = "error"
            error_message = str(exc)
            return status
        finally:
            if upstream_resp is not None:
                try:
                    await upstream_resp.aclose()
                except Exception:
                    pass
            if record.status != status or (
                error_message is not None and record.error_message is None
            ):
                record.status = status
                record.error_message = error_message
            record.completed_at = utc_now_ms()
            self._events.mark_call_finished(record.id)
            self._db.enqueue_inference_call(record)

    async def _execute_run(
        self,
        *,
        run_id: str,
        models: list[str],
        prompts: list[BenchmarkPromptRecord],
        repetitions: int,
        settings_dict: dict[str, Any],
    ) -> None:
        total_trials = len(models) * len(prompts) * repetitions
        completed_trials = 0
        failed_trials = 0
        final_status = "completed"
        final_error: str | None = None

        try:
            for model in models:
                if settings_dict.get("warmup"):
                    await self._run_warmup(model, settings_dict.get("keep_alive"))
                for prompt in prompts:
                    for rep in range(1, repetitions + 1):
                        self._live_progress = {
                            "status": "running",
                            "total_trials": total_trials,
                            "completed_trials": completed_trials,
                            "failed_trials": failed_trials,
                            "current_model": model,
                            "current_prompt_id": prompt.id,
                            "current_repetition": rep,
                        }
                        self._events.publish(
                            "benchmark_progress",
                            {"run_id": run_id, **self._live_progress},
                        )

                        trial_status = await self._run_single_trial(
                            run_id=run_id,
                            model=model,
                            prompt=prompt,
                            settings_dict=settings_dict,
                        )
                        completed_trials += 1
                        if trial_status != "ok":
                            failed_trials += 1

                        self._live_progress = {
                            "status": "running",
                            "total_trials": total_trials,
                            "completed_trials": completed_trials,
                            "failed_trials": failed_trials,
                            "current_model": model,
                            "current_prompt_id": prompt.id,
                            "current_repetition": rep,
                        }
                        self._events.publish(
                            "benchmark_progress",
                            {"run_id": run_id, **self._live_progress},
                        )
        except asyncio.CancelledError:
            final_status = "cancelled"
            raise
        except Exception as exc:
            logger.exception("Benchmark run %s failed unexpectedly", run_id)
            final_status = "failed"
            final_error = str(exc)
        finally:
            try:
                await self._db.flush()
            except Exception:
                logger.exception("Failed flushing DB after benchmark run %s", run_id)

            updated_settings = {
                **settings_dict,
                "status": final_status,
                "completed_at": utc_now_ms(),
                "error_message": final_error,
            }
            try:
                await self._db.update_benchmark_run_settings(run_id, updated_settings)
            except Exception:
                logger.exception("Failed updating benchmark run %s status", run_id)

            final_progress = {
                "status": final_status,
                "total_trials": total_trials,
                "completed_trials": completed_trials,
                "failed_trials": failed_trials,
                "current_model": None,
                "current_prompt_id": None,
                "current_repetition": None,
            }
            self._active_run_id = None
            self._live_progress = None
            self._events.publish(
                "benchmark_completed",
                {
                    "run_id": run_id,
                    "error_message": final_error,
                    **final_progress,
                },
            )

    async def cancel_run(self, run_id: str) -> bool:
        task = self._active_task
        if self._active_run_id != run_id or task is None or task.done():
            return False
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        return True

    async def stop(self) -> None:
        task = self._active_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._active_task = None
        self._active_run_id = None
        self._live_progress = None
