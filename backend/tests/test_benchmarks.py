from __future__ import annotations

import asyncio
import json

import httpx


async def _wait_for_run(
    client: httpx.AsyncClient,
    proxy_url: str,
    run_id: str,
    timeout_s: float = 8.0,
) -> dict:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while True:
        resp = await client.get(f"{proxy_url}/benchmarks/{run_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] != "running":
            return data
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError(f"Timed out waiting for benchmark run {run_id}")
        await asyncio.sleep(0.05)


async def test_presets_and_models_endpoints(mock_env_factory) -> None:
    env = mock_env_factory()
    async with httpx.AsyncClient(timeout=5.0) as client:
        presets_resp = await client.get(f"{env.proxy_url}/benchmarks/presets")
        assert presets_resp.status_code == 200
        preset_ids = [p["id"] for p in presets_resp.json()["presets"]]
        assert preset_ids == ["quick", "standard", "coding"]

        models_resp = await client.get(f"{env.proxy_url}/benchmarks/models")
        assert models_resp.status_code == 200
        models = models_resp.json()["models"]
        by_name = {m["name"]: m for m in models}
        assert by_name["llama3.2:3b"]["quantization"] == "Q4_K_M"
        assert by_name["llama3.2:8b"]["quantization"] == "Q8_0"


async def test_benchmark_compares_two_quantizations_with_medians_and_hardware(
    mock_env_factory,
) -> None:
    env = mock_env_factory(hardware_poll_interval_ms=40)
    # Q4_K_M: 1 cold start (1200 ms load, 200ms TTFT delay), then warm (20ms load, 30ms TTFT delay).
    # TPS across 3 reps: 60 / 1.0 = 60, 60 / 1.2 = 50, 60 / 1.5 = 40 -> median = 50.0 tok/s.
    env.ollama_state.native_model_profiles["llama3.2:3b"] = {
        "eval_count": 60,
        "eval_duration_ns_seq": [1_000_000_000, 1_200_000_000, 1_500_000_000],
        "load_duration_ns_seq": [1_200_000_000, 20_000_000, 15_000_000],
        "first_token_delay_s_seq": [0.15, 0.03, 0.03],
    }
    # Q8_0: slower TPS: 60 / 2.0 = 30, 60 / 2.4 = 25, 60 / 3.0 = 20 -> median = 25.0 tok/s.
    env.ollama_state.native_model_profiles["llama3.2:8b"] = {
        "eval_count": 60,
        "eval_duration_ns_seq": [2_000_000_000, 2_400_000_000, 3_000_000_000],
        "load_duration_ns_seq": [1_500_000_000, 40_000_000, 30_000_000],
        "first_token_delay_s_seq": [0.18, 0.06, 0.06],
    }

    async with httpx.AsyncClient(timeout=5.0) as client:
        start_resp = await client.post(
            f"{env.proxy_url}/benchmarks",
            json={
                "models": ["llama3.2:3b", "llama3.2:8b"],
                "prompt_set": "custom-compare",
                "repetitions": 3,
                "temperature": 0.0,
                "num_predict": 128,
                "seed": 7,
                "warmup": False,
                "prompts": [
                    {
                        "task_type": "coding",
                        "prompt_text": "Write a merge intervals helper in Python.",
                    }
                ],
            },
        )
        assert start_resp.status_code == 202
        run_id = start_resp.json()["id"]

        result = await _wait_for_run(client, env.proxy_url, run_id)
        assert result["status"] == "completed"
        assert result["progress"]["completed_trials"] == 6
        assert result["progress"]["failed_trials"] == 0
        assert len(result["trials"]) == 6

        # Every trial must use native /api/chat with identical settings and stream=True
        assert len(env.ollama_state.received_native_bodies) == 6
        for body in env.ollama_state.received_native_bodies:
            assert body["stream"] is True
            assert body["options"]["temperature"] == 0.0
            assert body["options"]["num_predict"] == 128
            assert body["options"]["seed"] == 7
            assert body["messages"][0]["content"] == "Write a merge intervals helper in Python."

        by_model = {m["model"]: m for m in result["by_model"]}
        q4 = by_model["llama3.2:3b"]
        q8 = by_model["llama3.2:8b"]

        assert q4["quantization"] == "Q4_K_M"
        assert q4["median_tps"] == 50.0
        assert q4["min_tps"] == 40.0
        assert q4["max_tps"] == 60.0
        assert q4["cold_start_count"] == 1
        assert q4["median_load_ms"] == 20.0
        assert q4["max_load_ms"] == 1200.0
        assert q4["tps_delta_pct"] is None  # baseline
        assert q4["avg_model_vram_pct"] == 75.0
        assert q4["avg_gpu_util_pct"] == 62.5
        # Cold first trial must be excluded from warm median TTFT
        assert q4["warm_median_ttft_ms"] is not None
        assert q4["warm_median_ttft_ms"] < 140.0

        assert q8["quantization"] == "Q8_0"
        assert q8["median_tps"] == 25.0
        assert q8["median_load_ms"] == 40.0
        assert q8["tps_delta_pct"] == -50.0
        assert q8["ttft_delta_pct"] is not None

        # Per-prompt matrix matches
        assert len(result["by_prompt"]) == 1
        prompt_row = result["by_prompt"][0]
        assert prompt_row["task_type"] == "coding"
        pm = {m["model"]: m for m in prompt_row["models"]}
        assert pm["llama3.2:3b"]["median_tps"] == 50.0
        assert pm["llama3.2:8b"]["median_tps"] == 25.0

        # Hardware samples attached to trials
        assert all(t["hardware_summary"]["sample_count"] >= 1 for t in result["trials"])

        # Listed in GET /benchmarks
        list_resp = await client.get(f"{env.proxy_url}/benchmarks")
        assert list_resp.status_code == 200
        runs = list_resp.json()["runs"]
        assert len(runs) == 1
        assert runs[0]["id"] == run_id
        assert runs[0]["status"] == "completed"


async def test_benchmark_validation_and_error_trial_excluded(mock_env_factory) -> None:
    env = mock_env_factory()
    env.ollama_state.native_model_profiles["llama3.2:3b"] = {
        "mode_seq": ["normal", "stream_error", "normal"],
        "eval_count": 30,
        "eval_duration_ns_seq": [1_000_000_000, 1_000_000_000, 1_500_000_000],
        "load_duration_ns": 20_000_000,
        "first_token_delay_s": 0.02,
    }

    async with httpx.AsyncClient(timeout=5.0) as client:
        bad_set = await client.post(
            f"{env.proxy_url}/benchmarks",
            json={"models": ["llama3.2:3b"], "prompt_set": "does-not-exist", "repetitions": 1},
        )
        assert bad_set.status_code == 400

        empty_models = await client.post(
            f"{env.proxy_url}/benchmarks",
            json={"models": ["   "], "prompt_set": "quick", "repetitions": 1},
        )
        assert empty_models.status_code == 422

        start_resp = await client.post(
            f"{env.proxy_url}/benchmarks",
            json={
                "models": ["llama3.2:3b"],
                "prompt_set": "err-check",
                "repetitions": 3,
                "prompts": [{"task_type": "chat", "prompt_text": "Say hello cleanly."}],
            },
        )
        assert start_resp.status_code == 202
        result = await _wait_for_run(client, env.proxy_url, start_resp.json()["id"])
        assert result["status"] == "completed"

        q4 = result["by_model"][0]
        assert q4["total_trials"] == 3
        assert q4["ok_trials"] == 2
        assert q4["error_trials"] == 1
        # OK trials are 30/1.0=30.0 and 30/1.5=20.0 -> median 25.0
        assert q4["median_tps"] == 25.0


async def test_benchmark_conflict_and_cancel_and_sse_events(mock_env_factory) -> None:
    env = mock_env_factory()
    env.ollama_state.native_model_profiles["llama3.2:3b"] = {"mode": "slow_hang"}

    sse_events: list[tuple[str, dict]] = []
    ready = asyncio.Event()

    async def listen_sse() -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            async with client.stream("GET", f"{env.proxy_url}/stream") as resp:
                assert resp.status_code == 200
                cur_event: str | None = None
                data_lines: list[str] = []
                async for line in resp.aiter_lines():
                    if line == "":
                        if cur_event and data_lines:
                            data = json.loads("\n".join(data_lines))
                            sse_events.append((cur_event, data))
                            if cur_event == "snapshot":
                                ready.set()
                            elif cur_event == "benchmark_completed":
                                return
                        cur_event = None
                        data_lines = []
                    elif line.startswith("event:"):
                        cur_event = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))

    sse_task = asyncio.create_task(listen_sse())
    await asyncio.wait_for(ready.wait(), timeout=3.0)

    async with httpx.AsyncClient(timeout=5.0) as client:
        start_resp = await client.post(
            f"{env.proxy_url}/benchmarks",
            json={
                "models": ["llama3.2:3b"],
                "prompt_set": "cancel-test",
                "repetitions": 2,
                "prompts": [{"task_type": "chat", "prompt_text": "Long output"}],
            },
        )
        assert start_resp.status_code == 202
        run_id = start_resp.json()["id"]

        # Wait until upstream stream actually starts
        started = await asyncio.to_thread(env.ollama_state.upstream_started_event.wait, 3.0)
        assert started is True

        # Starting a second run concurrently must return 409
        conflict_resp = await client.post(
            f"{env.proxy_url}/benchmarks",
            json={"models": ["llama3.2:3b"], "prompt_set": "quick", "repetitions": 1},
        )
        assert conflict_resp.status_code == 409

        # Cancel active run
        cancel_resp = await client.post(f"{env.proxy_url}/benchmarks/{run_id}/cancel")
        assert cancel_resp.status_code == 200
        cancelled_data = cancel_resp.json()
        assert cancelled_data["status"] == "cancelled"

        closed = await asyncio.to_thread(env.ollama_state.upstream_closed_event.wait, 3.0)
        assert closed is True

        # Cancelling again must return 409
        second_cancel = await client.post(f"{env.proxy_url}/benchmarks/{run_id}/cancel")
        assert second_cancel.status_code == 409

    await asyncio.wait_for(sse_task, timeout=4.0)
    names = [n for n, _ in sse_events]
    assert "benchmark_started" in names
    assert "benchmark_progress" in names
    assert "benchmark_completed" in names
    completed = next(d for n, d in sse_events if n == "benchmark_completed")
    assert completed["run_id"] == run_id
    assert completed["status"] == "cancelled"
