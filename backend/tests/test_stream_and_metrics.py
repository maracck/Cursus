from __future__ import annotations

import asyncio
import json

import httpx

from app.models import InferenceCallRecord, utc_now_ms


async def _parse_sse_events(
    resp: httpx.Response, stop_after_event: str, count: int = 1
) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    current_event: str | None = None
    data_lines: list[str] = []
    matched = 0

    async for line in resp.aiter_lines():
        if line == "":
            if current_event is not None and data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append((current_event, payload))
                if current_event == stop_after_event:
                    matched += 1
                    if matched >= count:
                        break
            current_event = None
            data_lines = []
        elif line.startswith("event:"):
            current_event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
    return events


async def test_metrics_filtering_and_groupings(mock_env_factory) -> None:
    env = mock_env_factory()
    db = env.proxy_app.state.db
    now = utc_now_ms()

    records = [
        # Reliable warm coding call
        InferenceCallRecord(
            agent_name="coder",
            task_type="coding",
            model="qwen3:1.7b",
            quantization="Q4_K_M",
            api_type="native",
            status="ok",
            output_tokens=100,
            load_ms=10.0,
            is_cold_start=False,
            ttft_ms=100.0,
            generation_ms=2000.0,
            tps=50.0,
            tps_source="engine",
            is_reliable_tps=True,
            model_vram_pct=100.0,
            started_at=now,
            completed_at=now + 2100,
        ),
        # Reliable cold coding call (excluded from warm TTFT avg, included in TPS avg)
        InferenceCallRecord(
            agent_name="coder",
            task_type="coding",
            model="qwen3:1.7b",
            quantization="Q4_K_M",
            api_type="native",
            status="ok",
            output_tokens=140,
            load_ms=1500.0,
            is_cold_start=True,
            ttft_ms=2000.0,
            generation_ms=2000.0,
            tps=70.0,
            tps_source="engine",
            is_reliable_tps=True,
            model_vram_pct=100.0,
            started_at=now + 3000,
            completed_at=now + 5000,
        ),
        # Unreliable short call (excluded from TPS avg by default)
        InferenceCallRecord(
            agent_name="helper",
            task_type="chat",
            model="qwen3:4b",
            quantization="Q4_K_M",
            api_type="openai",
            status="ok",
            output_tokens=5,
            is_cold_start=False,
            ttft_ms=200.0,
            generation_ms=100.0,
            tps=500.0,
            tps_source="proxy",
            is_reliable_tps=False,
            model_vram_pct=66.2,
            started_at=now + 6000,
            completed_at=now + 6300,
        ),
        # Error call (excluded from TPS & TTFT averages)
        InferenceCallRecord(
            agent_name="coder",
            task_type="coding",
            model="qwen3:1.7b",
            api_type="native",
            status="error",
            error_message="boom",
            tps=999.0,
            ttft_ms=9999.0,
            started_at=now + 7000,
            completed_at=now + 7100,
        ),
        # Cancelled call (excluded from TPS & TTFT averages)
        InferenceCallRecord(
            agent_name="coder",
            task_type="coding",
            model="qwen3:1.7b",
            api_type="native",
            status="cancelled",
            tps=888.0,
            ttft_ms=8888.0,
            started_at=now + 8000,
            completed_at=now + 8100,
        ),
    ]

    for rec in records:
        db.enqueue_inference_call(rec)
    await env.flush_db()

    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(f"{env.proxy_url}/metrics")
        assert resp.status_code == 200
        data = resp.json()

        summary = data["summary"]
        assert summary["total_calls"] == 5
        assert summary["ok_calls"] == 3
        assert summary["error_calls"] == 1
        assert summary["cancelled_calls"] == 1
        assert summary["reliable_calls"] == 2
        assert summary["cold_start_count"] == 1
        # avg of 50.0 and 70.0 only
        assert summary["avg_tps"] == 60.0
        assert summary["median_tps"] == 60.0
        # warm TTFT avg of 100.0 and 200.0 (cold 2000.0 excluded)
        assert summary["warm_avg_ttft_ms"] == 150.0
        assert summary["cold_avg_ttft_ms"] == 2000.0
        assert summary["avg_load_ms"] == 755.0

        by_task = {item["task_type"]: item for item in data["by_task_type"]}
        assert by_task["coding"]["avg_tps"] == 60.0
        assert by_task["coding"]["warm_avg_ttft_ms"] == 100.0
        assert by_task["chat"]["avg_tps"] is None
        assert len(data["timeline"]) == 3

        # include_unreliable=true includes the 500 TPS short call
        resp_all = await client.get(f"{env.proxy_url}/metrics", params={"include_unreliable": "true"})
        assert resp_all.status_code == 200
        assert resp_all.json()["summary"]["avg_tps"] == round((50.0 + 70.0 + 500.0) / 3, 2)


async def test_system_hardware_endpoint(mock_env_factory) -> None:
    env = mock_env_factory()
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.get(f"{env.proxy_url}/system/hardware")
        assert resp.status_code == 200
        data = resp.json()
        assert data["ollama_online"] is True
        assert data["poller_active"] is True
        hw = data["hardware"]
        assert hw is not None
        assert hw["gpu_util_pct"] == 62.5
        assert hw["vram_used_mb"] == 2450.0
        assert hw["vram_total_mb"] == 4096.0
        assert hw["ram_used_mb"] == 10240.0
        assert hw["ram_total_mb"] == 16384.0
        assert hw["temperature_c"] == 61.0
        assert hw["gpu_name"] == "Fake RTX 2050"
        assert hw["backend"] == "nvml"
        assert len(data["loaded_models"]) == 1
        assert data["loaded_models"][0]["name"] == "llama3.2:3b"
        assert data["loaded_models"][0]["model_vram_pct"] == 75.0


async def test_sse_stream_emits_snapshot_and_lifecycle_events(mock_env_factory) -> None:
    env = mock_env_factory()
    collected: list[tuple[str, dict]] = []
    ready = asyncio.Event()

    async def listen_sse() -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            async with client.stream("GET", f"{env.proxy_url}/stream") as resp:
                assert resp.status_code == 200
                current_event: str | None = None
                data_lines: list[str] = []
                completed_seen = 0
                async for line in resp.aiter_lines():
                    if line == "":
                        if current_event is not None and data_lines:
                            payload = json.loads("\n".join(data_lines))
                            collected.append((current_event, payload))
                            if current_event == "snapshot":
                                ready.set()
                            elif current_event == "call_completed":
                                completed_seen += 1
                                if completed_seen >= 2:
                                    return
                        current_event = None
                        data_lines = []
                    elif line.startswith("event:"):
                        current_event = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))

    sse_task = asyncio.create_task(listen_sse())
    await asyncio.wait_for(ready.wait(), timeout=3.0)

    async with httpx.AsyncClient(timeout=5.0) as client:
        r1 = await client.post(
            f"{env.proxy_url}/api/chat",
            headers={"X-Agent-Name": "sse-test", "X-Task-Type": "native-sse"},
            json={"model": "llama3.2:3b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r1.status_code == 200

        r2 = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            headers={"X-Agent-Name": "sse-test", "X-Task-Type": "openai-sse"},
            json={"model": "llama3.2:3b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r2.status_code == 200

    await asyncio.wait_for(sse_task, timeout=5.0)

    event_names = [name for name, _ in collected]
    assert event_names[0] == "snapshot"
    assert event_names.count("call_started") == 2
    assert event_names.count("call_progress") >= 2
    assert event_names.count("call_completed") == 2

    completed_payloads = [payload for name, payload in collected if name == "call_completed"]
    api_types = {p["api_type"] for p in completed_payloads}
    assert api_types == {"native", "openai"}
    assert all(p["status"] == "ok" for p in completed_payloads)
    assert all(p["quantization"] == "Q4_K_M" for p in completed_payloads)
