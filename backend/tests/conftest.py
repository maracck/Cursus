from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import Settings
from app.hardware import HardwareReader
from app.main import create_app
from app.models import HardwareReading, utc_now_ms


class FakeHardwareReader(HardwareReader):
    def __init__(
        self,
        *,
        gpu_util_pct: float | None = 62.5,
        vram_used_mb: float | None = 2450.0,
        vram_total_mb: float | None = 4096.0,
        ram_used_mb: float | None = 10240.0,
        ram_total_mb: float | None = 16384.0,
        temperature_c: float | None = 61.0,
        gpu_name: str | None = "Fake RTX 2050",
        backend: str = "nvml",
    ) -> None:
        self.gpu_util_pct = gpu_util_pct
        self.vram_used_mb = vram_used_mb
        self.vram_total_mb = vram_total_mb
        self.ram_used_mb = ram_used_mb
        self.ram_total_mb = ram_total_mb
        self.temperature_c = temperature_c
        self.gpu_name = gpu_name
        self.backend = backend
        self.read_count = 0
        self.closed = False

    def read(self) -> HardwareReading:
        self.read_count += 1
        return HardwareReading(
            gpu_util_pct=self.gpu_util_pct,
            vram_used_mb=self.vram_used_mb,
            vram_total_mb=self.vram_total_mb,
            ram_used_mb=self.ram_used_mb,
            ram_total_mb=self.ram_total_mb,
            temperature_c=self.temperature_c,
            gpu_name=self.gpu_name,
            backend=self.backend,
            sampled_at=utc_now_ms(),
        )

    def close(self) -> None:
        self.closed = True


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _ThreadedUvicorn:
    def __init__(self, app: FastAPI) -> None:
        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        config = uvicorn.Config(
            app,
            host="127.0.0.1",
            port=self.port,
            log_level="error",
            access_log=False,
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def start(self) -> None:
        self.thread.start()
        deadline = time.monotonic() + 5.0
        while not self.server.started:
            if time.monotonic() > deadline:
                raise RuntimeError("Timed out waiting for uvicorn test server to start")
            time.sleep(0.02)

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5.0)


@dataclass
class MockOllamaState:
    ps_models: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {
                "name": "llama3.2:3b",
                "model": "llama3.2:3b",
                "size": 4_000_000_000,
                "size_vram": 3_000_000_000,
            }
        ]
    )
    ps_status: int = 200
    show_quantizations: dict[str, str] = field(
        default_factory=lambda: {
            "llama3.2:3b": "Q4_K_M",
            "llama3.2:8b": "Q8_0",
            "deepseek-r1:1.5b": "Q4_K_M",
        }
    )
    tags_models: list[dict[str, Any]] = field(
        default_factory=lambda: [
            {
                "name": "llama3.2:3b",
                "model": "llama3.2:3b",
                "size": 2_000_000_000,
                "details": {
                    "quantization_level": "Q4_K_M",
                    "parameter_size": "3B",
                    "family": "llama",
                },
            },
            {
                "name": "llama3.2:8b",
                "model": "llama3.2:8b",
                "size": 8_500_000_000,
                "details": {
                    "quantization_level": "Q8_0",
                    "parameter_size": "8B",
                    "family": "llama",
                },
            },
            {
                "name": "deepseek-r1:1.5b",
                "model": "deepseek-r1:1.5b",
                "size": 1_100_000_000,
                "details": {
                    "quantization_level": "Q4_K_M",
                    "parameter_size": "1.5B",
                    "family": "qwen2",
                },
            },
        ]
    )
    show_call_counts: dict[str, int] = field(default_factory=dict)
    received_openai_bodies: list[dict[str, Any]] = field(default_factory=list)
    received_openai_headers: list[dict[str, str]] = field(default_factory=list)
    received_native_bodies: list[dict[str, Any]] = field(default_factory=list)
    received_native_headers: list[dict[str, str]] = field(default_factory=list)

    openai_mode: str = "normal"
    native_mode: str = "normal"
    native_load_duration_ns: int = 120_000_000
    native_eval_count: int = 30
    native_eval_duration_ns: int = 600_000_000
    native_model_profiles: dict[str, dict[str, Any]] = field(default_factory=dict)
    native_model_call_counts: dict[str, int] = field(default_factory=dict)

    upstream_closed_event: threading.Event = field(default_factory=threading.Event)
    upstream_started_event: threading.Event = field(default_factory=threading.Event)

    def reset_events(self) -> None:
        self.upstream_closed_event.clear()
        self.upstream_started_event.clear()


def _sse(obj: dict[str, Any] | str) -> bytes:
    if isinstance(obj, str):
        return f"data: {obj}\n\n".encode("utf-8")
    return f"data: {json.dumps(obj)}\n\n".encode("utf-8")


def _ndjson(obj: dict[str, Any]) -> bytes:
    return (json.dumps(obj) + "\n").encode("utf-8")


def build_mock_ollama_app(state: MockOllamaState) -> FastAPI:
    app = FastAPI()

    @app.get("/api/ps")
    async def api_ps():
        if state.ps_status != 200:
            return JSONResponse(status_code=state.ps_status, content={"error": "ps unavailable"})
        return {"models": state.ps_models}

    @app.get("/api/tags")
    async def api_tags():
        return {"models": state.tags_models}

    @app.post("/api/show")
    async def api_show(request: Request):
        body = await request.json()
        model = str(body.get("model") or "")
        state.show_call_counts[model] = state.show_call_counts.get(model, 0) + 1
        quant = state.show_quantizations.get(model)
        if not quant:
            return JSONResponse(status_code=404, content={"error": "model not found"})
        return {"details": {"quantization_level": quant}}

    @app.post("/v1/chat/completions")
    async def v1_chat(request: Request):
        body = await request.json()
        state.received_openai_bodies.append(body)
        state.received_openai_headers.append({k.lower(): v for k, v in request.headers.items()})
        mode = state.openai_mode
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        if mode == "http_500":
            return JSONResponse(status_code=500, content={"error": "boom"})

        if not body.get("stream"):
            return {
                "id": "chatcmpl-nonstream",
                "model": body.get("model", ""),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello world!"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 20, "total_tokens": 32},
            }

        async def gen():
            state.upstream_started_event.set()
            try:
                if mode == "stream_error":
                    yield _sse({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
                    yield _sse({"error": {"message": "model crashed"}})
                    return

                if mode == "truncated":
                    yield _sse({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
                    yield _sse({"choices": [{"index": 0, "delta": {"content": "hi"}}]})
                    return

                if mode == "slow_hang":
                    yield _sse({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
                    yield _sse({"choices": [{"index": 0, "delta": {"content": "first"}}]})
                    for i in range(200):
                        await asyncio.sleep(0.05)
                        yield _sse({"choices": [{"index": 0, "delta": {"content": f" t{i}"}}]})
                    yield _sse("[DONE]")
                    return

                if mode == "tool_calls_only":
                    yield _sse({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
                    yield _sse(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_1",
                                                "type": "function",
                                                "function": {"name": "get_weather", "arguments": "{}"},
                                            }
                                        ]
                                    },
                                }
                            ]
                        }
                    )
                    await asyncio.sleep(0.2)
                    yield _sse(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "function": {"arguments": '{"city":"NY"}'},
                                            }
                                        ]
                                    },
                                    "finish_reason": "tool_calls",
                                }
                            ]
                        }
                    )
                    if include_usage:
                        yield _sse(
                            {
                                "choices": [],
                                "usage": {"prompt_tokens": 10, "completion_tokens": 25, "total_tokens": 35},
                            }
                        )
                    yield _sse("[DONE]")
                    return

                if mode == "short_reply":
                    yield _sse({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
                    yield _sse({"choices": [{"index": 0, "delta": {"content": "ok"}}]})
                    await asyncio.sleep(0.02)
                    yield _sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                    if include_usage:
                        yield _sse(
                            {
                                "choices": [],
                                "usage": {"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
                            }
                        )
                    yield _sse("[DONE]")
                    return

                if mode == "reasoning_first":
                    yield _sse({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
                    yield _sse({"choices": [{"index": 0, "delta": {"content": ""}}]})
                    await asyncio.sleep(0.05)
                    yield _sse({"choices": [{"index": 0, "delta": {"reasoning_content": "Let me think"}}]})
                    await asyncio.sleep(0.18)
                    yield _sse({"choices": [{"index": 0, "delta": {"content": "Answer."}}]})
                    yield _sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                    if include_usage:
                        yield _sse(
                            {
                                "choices": [],
                                "usage": {"prompt_tokens": 9, "completion_tokens": 20, "total_tokens": 29},
                            }
                        )
                    yield _sse("[DONE]")
                    return

                # mode == "normal"
                yield _sse({"choices": [{"index": 0, "delta": {"role": "assistant"}}]})
                yield _sse({"choices": [{"index": 0, "delta": {"content": ""}}]})
                await asyncio.sleep(0.06)
                yield _sse({"choices": [{"index": 0, "delta": {"content": "Hello "}}]})
                await asyncio.sleep(0.10)
                yield _sse({"choices": [{"index": 0, "delta": {"content": "local "}}]})
                await asyncio.sleep(0.10)
                yield _sse({"choices": [{"index": 0, "delta": {"content": "world!"}}]})
                yield _sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                if include_usage:
                    yield _sse(
                        {
                            "choices": [],
                            "usage": {"prompt_tokens": 11, "completion_tokens": 24, "total_tokens": 35},
                        }
                    )
                yield _sse("[DONE]")
            finally:
                state.upstream_closed_event.set()

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/api/chat")
    async def api_chat(request: Request):
        body = await request.json()
        state.received_native_bodies.append(body)
        state.received_native_headers.append({k.lower(): v for k, v in request.headers.items()})
        model_name = str(body.get("model") or "")
        call_idx = state.native_model_call_counts.get(model_name, 0)
        state.native_model_call_counts[model_name] = call_idx + 1

        profile = state.native_model_profiles.get(model_name) or {}

        def _pick(key: str, default: Any) -> Any:
            seq_key = f"{key}_seq"
            if seq_key in profile and isinstance(profile[seq_key], list) and profile[seq_key]:
                seq = profile[seq_key]
                return seq[min(call_idx, len(seq) - 1)]
            return profile.get(key, default)

        mode = str(_pick("mode", state.native_mode))
        load_duration_ns = int(_pick("load_duration_ns", state.native_load_duration_ns))
        eval_count = int(_pick("eval_count", state.native_eval_count))
        eval_duration_ns = int(_pick("eval_duration_ns", state.native_eval_duration_ns))
        first_token_delay_s = float(_pick("first_token_delay_s", 0.05))
        is_stream = bool(body.get("stream", True))

        if mode == "http_404":
            return JSONResponse(status_code=404, content={"error": "model not found"})

        if not is_stream:
            return {
                "model": model_name,
                "message": {"role": "assistant", "content": "Non-streaming native reply"},
                "done": True,
                "load_duration": load_duration_ns,
                "prompt_eval_count": 14,
                "eval_count": eval_count,
                "eval_duration": eval_duration_ns,
            }

        async def gen():
            state.upstream_started_event.set()
            try:
                if mode == "stream_error":
                    yield _ndjson(
                        {
                            "model": model_name,
                            "message": {"role": "assistant", "content": ""},
                            "done": False,
                        }
                    )
                    yield _ndjson({"error": "out of memory"})
                    return

                if mode == "truncated":
                    yield _ndjson(
                        {
                            "model": model_name,
                            "message": {"role": "assistant", "content": "part"},
                            "done": False,
                        }
                    )
                    return

                if mode == "slow_hang":
                    yield _ndjson(
                        {
                            "model": model_name,
                            "message": {"role": "assistant", "content": "first"},
                            "done": False,
                        }
                    )
                    for i in range(200):
                        await asyncio.sleep(0.05)
                        yield _ndjson(
                            {
                                "model": model_name,
                                "message": {"role": "assistant", "content": f" t{i}"},
                                "done": False,
                            }
                        )
                    yield _ndjson(
                        {
                            "model": model_name,
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "load_duration": load_duration_ns,
                            "prompt_eval_count": 10,
                            "eval_count": eval_count,
                            "eval_duration": eval_duration_ns,
                        }
                    )
                    return

                if mode == "thinking_first":
                    yield _ndjson(
                        {
                            "model": model_name,
                            "message": {"role": "assistant", "content": ""},
                            "done": False,
                        }
                    )
                    await asyncio.sleep(first_token_delay_s)
                    yield _ndjson(
                        {
                            "model": model_name,
                            "message": {"role": "assistant", "thinking": "hmm..."},
                            "done": False,
                        }
                    )
                    await asyncio.sleep(0.05)
                    yield _ndjson(
                        {
                            "model": model_name,
                            "message": {"role": "assistant", "content": "42"},
                            "done": False,
                        }
                    )
                    yield _ndjson(
                        {
                            "model": model_name,
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "load_duration": load_duration_ns,
                            "prompt_eval_count": 12,
                            "eval_count": eval_count,
                            "eval_duration": eval_duration_ns,
                        }
                    )
                    return

                # normal
                yield _ndjson(
                    {
                        "model": model_name,
                        "message": {"role": "assistant", "content": ""},
                        "done": False,
                    }
                )
                await asyncio.sleep(first_token_delay_s)
                yield _ndjson(
                    {
                        "model": model_name,
                        "message": {"role": "assistant", "content": "Hello "},
                        "done": False,
                    }
                )
                await asyncio.sleep(0.05)
                yield _ndjson(
                    {
                        "model": model_name,
                        "message": {"role": "assistant", "content": "Ollama!"},
                        "done": False,
                    }
                )
                yield _ndjson(
                    {
                        "model": model_name,
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "load_duration": load_duration_ns,
                        "prompt_eval_count": 15,
                        "eval_count": eval_count,
                        "eval_duration": eval_duration_ns,
                    }
                )
            finally:
                state.upstream_closed_event.set()

        return StreamingResponse(gen(), media_type="application/x-ndjson")

    return app


@dataclass
class ProxyTestEnv:
    ollama_state: MockOllamaState
    proxy_url: str
    proxy_app: FastAPI
    db_path: Path
    hardware_reader: FakeHardwareReader | HardwareReader

    async def flush_db(self) -> None:
        # Wait for the queue owned by the uvicorn server's event loop to drain.
        db = self.proxy_app.state.db
        deadline = time.monotonic() + 3.0
        while db._queue._unfinished_tasks > 0:
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for background DB writer queue to drain")
            await asyncio.sleep(0.02)


@pytest.fixture
def mock_env_factory(tmp_path: Path):
    servers: list[_ThreadedUvicorn] = []

    def _create(
        *,
        store_prompts: bool = False,
        cold_start_threshold_ms: float = 500.0,
        hardware_reader: HardwareReader | None = None,
        hardware_polling_enabled: bool = True,
        hardware_poll_interval_ms: int = 60,
        hardware_idle_poll_interval_ms: int = 2000,
    ) -> ProxyTestEnv:
        state = MockOllamaState()
        ollama_server = _ThreadedUvicorn(build_mock_ollama_app(state))
        ollama_server.start()
        servers.append(ollama_server)

        reader = hardware_reader if hardware_reader is not None else FakeHardwareReader()
        db_path = tmp_path / f"monitor_{len(servers)}.db"
        settings = Settings(
            ollama_base_url=ollama_server.base_url,
            db_path=db_path,
            store_prompts=store_prompts,
            cold_start_threshold_ms=cold_start_threshold_ms,
            upstream_timeout_s=10.0,
            metadata_timeout_s=1.0,
            hardware_polling_enabled=hardware_polling_enabled,
            hardware_poll_interval_ms=hardware_poll_interval_ms,
            hardware_idle_poll_interval_ms=hardware_idle_poll_interval_ms,
        )
        proxy_app = create_app(settings=settings, hardware_reader=reader)
        proxy_server = _ThreadedUvicorn(proxy_app)
        proxy_server.start()
        servers.append(proxy_server)

        return ProxyTestEnv(
            ollama_state=state,
            proxy_url=proxy_server.base_url,
            proxy_app=proxy_app,
            db_path=db_path,
            hardware_reader=reader,
        )

    yield _create

    for server in reversed(servers):
        server.stop()
