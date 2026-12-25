from __future__ import annotations

import asyncio
import json
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import uvicorn

BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from app.config import load_settings
from app.main import create_app


def _pick_port(preferred: int = 8787) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


async def run_smoke_test() -> None:
    settings = load_settings()
    settings.port = _pick_port(settings.port)
    app = create_app(settings=settings)

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=settings.port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.monotonic() + 10.0
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("Proxy server failed to start within 10s")
        time.sleep(0.05)

    base_url = f"http://127.0.0.1:{settings.port}"
    print(f"Proxy running temporarily at {base_url} -> {settings.ollama_base_url}")
    print(f"DB path: {settings.db_path}")

    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            # 1) Streamed native /api/chat -> qwen3:1.7b
            print("\n[1/2] POST /api/chat (qwen3:1.7b, streamed)...", flush=True)
            t1 = time.perf_counter()
            native_chunks: list[dict] = []
            async with client.stream(
                "POST",
                f"{base_url}/api/chat",
                headers={
                    "X-Agent-Name": "smoke-test",
                    "X-Task-Type": "quick-check",
                },
                json={
                    "model": "qwen3:1.7b",
                    "stream": True,
                    "options": {"num_predict": 200},
                    "messages": [
                        {
                            "role": "user",
                            "content": "Explain what a reverse proxy does in 3 concise sentences.",
                        }
                    ],
                },
            ) as resp:
                assert resp.status_code == 200, f"/api/chat HTTP {resp.status_code}"
                async for line in resp.aiter_lines():
                    if line.strip():
                        native_chunks.append(json.loads(line))
            native_text = "".join(c.get("message", {}).get("content", "") for c in native_chunks)
            native_thinking = "".join(c.get("message", {}).get("thinking", "") for c in native_chunks)
            print(
                f"  Completed in {time.perf_counter() - t1:.1f}s | "
                f"{len(native_chunks)} NDJSON chunks; done={native_chunks[-1].get('done')}",
                flush=True,
            )
            if native_thinking:
                print(f"  Thinking chars: {len(native_thinking)}", flush=True)
            print(f"  Response preview: {native_text[:160].replace(chr(10), ' ')}...", flush=True)

            # 2) Streamed OpenAI /v1/chat/completions -> qwen3:4b (WITHOUT stream_options)
            print("\n[2/2] POST /v1/chat/completions (qwen3:4b, streamed, no stream_options)...", flush=True)
            t2 = time.perf_counter()
            openai_raw_parts: list[str] = []
            async with client.stream(
                "POST",
                f"{base_url}/v1/chat/completions",
                headers={
                    "X-Agent-Name": "smoke-test",
                    "X-Task-Type": "reasoning",
                },
                json={
                    "model": "qwen3:4b",
                    "stream": True,
                    "max_tokens": 200,
                    "messages": [
                        {
                            "role": "user",
                            "content": "List 3 benefits of SQLite WAL mode in concise bullet points.",
                        }
                    ],
                },
            ) as resp:
                assert resp.status_code == 200, f"/v1/chat/completions HTTP {resp.status_code}"
                async for chunk in resp.aiter_text():
                    openai_raw_parts.append(chunk)
            openai_raw = "".join(openai_raw_parts)
            has_usage_key = '"usage"' in openai_raw
            ends_with_done = "data: [DONE]" in openai_raw
            print(
                f"  Completed in {time.perf_counter() - t2:.1f}s | "
                f"has_injected_usage_in_client_stream={has_usage_key}, has_DONE={ends_with_done}",
                flush=True,
            )
            assert not has_usage_key, "Injected usage chunk leaked to client!"
            assert ends_with_done, "OpenAI stream did not end with data: [DONE]!"

            # Wait for background DB writer queue (and enrichment) to finish
            db = app.state.db
            wait_deadline = time.monotonic() + 10.0
            while db._queue._unfinished_tasks > 0:
                if time.monotonic() > wait_deadline:
                    raise TimeoutError("Timed out waiting for DB queue to drain")
                await asyncio.sleep(0.05)

            sys_resp = await client.get(f"{base_url}/system/hardware")
            assert sys_resp.status_code == 200
            sys_data = sys_resp.json()
            print("\n=== Live /system/hardware ===")
            print(json.dumps(sys_data, indent=2))
            assert sys_data["poller_active"] is True, "Hardware poller is not active!"
            hw_live = sys_data["hardware"]
            assert hw_live is not None, "Expected live hardware reading!"
            assert hw_live["ram_used_mb"] is not None, "Expected live RAM reading!"
            assert hw_live["backend"] == "nvml", f"Expected nvml backend, got {hw_live['backend']}"
            assert hw_live["gpu_util_pct"] is not None, "Expected live GPU util reading!"
            assert hw_live["vram_used_mb"] is not None, "Expected live VRAM reading!"

            calls_resp = await client.get(f"{base_url}/calls", params={"agent_name": "smoke-test"})
            assert calls_resp.status_code == 200
            calls = calls_resp.json()["calls"]
            print(f"\n=== Recorded smoke-test calls ({len(calls)}) ===")
            smoke_calls = sorted(calls, key=lambda c: c["started_at"])[-2:]
            for c in smoke_calls:
                detail_resp = await client.get(f"{base_url}/calls/{c['id']}")
                assert detail_resp.status_code == 200
                detail = detail_resp.json()
                print(
                    json.dumps(
                        {
                            "id": c["id"],
                            "model": c["model"],
                            "api_type": c["api_type"],
                            "task_type": c["task_type"],
                            "status": c["status"],
                            "error_message": c["error_message"],
                            "quantization": c["quantization"],
                            "model_vram_pct": c["model_vram_pct"],
                            "is_cold_start": c["is_cold_start"],
                            "load_ms": c["load_ms"],
                            "input_tokens": c["input_tokens"],
                            "output_tokens": c["output_tokens"],
                            "ttft_ms": round(c["ttft_ms"], 1) if c["ttft_ms"] is not None else None,
                            "generation_ms": (
                                round(c["generation_ms"], 1) if c["generation_ms"] is not None else None
                            ),
                            "tps": round(c["tps"], 2) if c["tps"] is not None else None,
                            "tps_source": c["tps_source"],
                            "is_reliable_tps": c["is_reliable_tps"],
                            "hardware_summary": detail["hardware_summary"],
                            "hardware_samples_count": len(detail["hardware_samples"]),
                            "prompt_text": c["prompt_text"],
                            "response_text": c["response_text"],
                        },
                        indent=2,
                    )
                )
                assert len(detail["hardware_samples"]) >= 1, (
                    f"Call {c['model']} had no matched hardware samples!"
                )
                assert detail["hardware_summary"]["sample_count"] == len(detail["hardware_samples"])

            metrics_resp = await client.get(f"{base_url}/metrics")
            assert metrics_resp.status_code == 200
            metrics_data = metrics_resp.json()
            assert len(metrics_data["hardware_samples"]) >= 1, "Expected /metrics hardware_samples!"

            assert len(smoke_calls) == 2, f"Expected 2 smoke calls, found {len(smoke_calls)}"
            for c in smoke_calls:
                assert c["status"] == "ok", f"Call {c['model']} status={c['status']} err={c['error_message']}"
                for field in (
                    "input_tokens",
                    "output_tokens",
                    "ttft_ms",
                    "tps",
                    "quantization",
                    "model_vram_pct",
                ):
                    assert c[field] is not None, f"Call {c['model']} missing {field}"
                assert c["prompt_text"] is None and c["response_text"] is None
            print("\nALL SMOKE CHECKS PASSED")
    finally:
        server.should_exit = True
        thread.join(timeout=10.0)


if __name__ == "__main__":
    asyncio.run(run_smoke_test())
