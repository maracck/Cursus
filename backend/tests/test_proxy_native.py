from __future__ import annotations

import asyncio

import httpx


async def _wait_for_calls(proxy_url: str, expected_count: int, timeout_s: float = 3.0) -> list[dict]:
    async with httpx.AsyncClient() as client:
        deadline = asyncio.get_running_loop().time() + timeout_s
        while True:
            resp = await client.get(f"{proxy_url}/calls")
            calls = resp.json()["calls"]
            if len(calls) >= expected_count:
                return calls
            if asyncio.get_running_loop().time() > deadline:
                raise AssertionError(f"Expected {expected_count} calls, got {len(calls)}")
            await asyncio.sleep(0.05)


async def test_native_stream_default_and_quant_cache(mock_env_factory) -> None:
    env = mock_env_factory(cold_start_threshold_ms=500.0)
    env.ollama_state.native_load_duration_ns = 750_000_000  # 750 ms -> cold start
    env.ollama_state.native_eval_count = 40
    env.ollama_state.native_eval_duration_ns = 800_000_000  # 800 ms -> 50.0 TPS

    async with httpx.AsyncClient(timeout=5.0) as client:
        # Omit `stream` — native Ollama defaults to streaming
        r1 = await client.post(
            f"{env.proxy_url}/api/chat",
            headers={"X-Agent-Name": "coder", "X-Task-Type": "refactor"},
            json={"model": "llama3.2:3b", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r1.status_code == 200
        assert "Hello " in r1.text and "Ollama!" in r1.text

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    call1 = calls[0]
    assert call1["api_type"] == "native"
    assert call1["status"] == "ok"
    assert call1["agent_name"] == "coder"
    assert call1["task_type"] == "refactor"
    assert call1["load_ms"] == 750.0
    assert call1["is_cold_start"] is True
    assert call1["input_tokens"] == 15
    assert call1["output_tokens"] == 40
    assert call1["generation_ms"] == 800.0
    assert call1["tps"] == 50.0
    assert call1["tps_source"] == "engine"
    assert call1["is_reliable_tps"] is True
    assert call1["ttft_ms"] is not None and call1["ttft_ms"] >= 35.0
    assert call1["quantization"] == "Q4_K_M"
    assert call1["model_vram_pct"] == 75.0

    # Second call with warm load time should reuse cached /api/show result
    env.ollama_state.native_load_duration_ns = 100_000_000  # 100 ms -> warm
    async with httpx.AsyncClient(timeout=5.0) as client:
        r2 = await client.post(
            f"{env.proxy_url}/api/chat",
            json={"model": "llama3.2:3b", "stream": True, "messages": [{"role": "user", "content": "again"}]},
        )
        assert r2.status_code == 200

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 2)
    call2 = next(c for c in calls if c["id"] != call1["id"])
    assert call2["is_cold_start"] is False
    assert call2["load_ms"] == 100.0
    assert call2["quantization"] == "Q4_K_M"
    assert env.ollama_state.show_call_counts["llama3.2:3b"] == 1

    # Verify single-call detail endpoint
    async with httpx.AsyncClient(timeout=5.0) as client:
        detail = await client.get(f"{env.proxy_url}/calls/{call1['id']}")
        assert detail.status_code == 200
        assert detail.json()["id"] == call1["id"]
        missing = await client.get(f"{env.proxy_url}/calls/does-not-exist")
        assert missing.status_code == 404


async def test_native_thinking_first_token(mock_env_factory) -> None:
    env = mock_env_factory()
    env.ollama_state.native_mode = "thinking_first"
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/api/chat",
            json={"model": "deepseek-r1:1.5b", "messages": [{"role": "user", "content": "puzzle"}]},
        )
        assert resp.status_code == 200
        assert "hmm..." in resp.text

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    assert calls[0]["ttft_ms"] is not None and calls[0]["ttft_ms"] >= 35.0
    assert calls[0]["tps_source"] == "engine"


async def test_native_non_streaming(mock_env_factory) -> None:
    env = mock_env_factory()
    env.ollama_state.native_eval_count = 25
    env.ollama_state.native_eval_duration_ns = 500_000_000  # 50 TPS
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/api/chat",
            json={"model": "llama3.2:3b", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        assert resp.json()["done"] is True

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    call = calls[0]
    assert call["status"] == "ok"
    assert call["ttft_ms"] is None
    assert call["tps"] == 50.0
    assert call["tps_source"] == "engine"
    assert call["is_reliable_tps"] is True


async def test_native_errors_and_truncated_stream(mock_env_factory) -> None:
    env = mock_env_factory()
    async with httpx.AsyncClient(timeout=5.0) as client:
        env.ollama_state.native_mode = "http_404"
        r1 = await client.post(
            f"{env.proxy_url}/api/chat",
            json={"model": "missing", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r1.status_code == 404

        env.ollama_state.native_mode = "stream_error"
        r2 = await client.post(
            f"{env.proxy_url}/api/chat",
            json={"model": "llama3.2:3b", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r2.status_code == 200
        assert "out of memory" in r2.text

        env.ollama_state.native_mode = "truncated"
        r3 = await client.post(
            f"{env.proxy_url}/api/chat",
            json={"model": "llama3.2:3b", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r3.status_code == 200

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 3)
    assert all(c["status"] == "error" for c in calls)
    assert all(c["error_message"] for c in calls)


async def test_native_client_disconnect_cancels_upstream_and_saves_row(mock_env_factory) -> None:
    env = mock_env_factory()
    env.ollama_state.native_mode = "slow_hang"
    env.ollama_state.reset_events()

    async with httpx.AsyncClient(timeout=5.0) as client:
        async with client.stream(
            "POST",
            f"{env.proxy_url}/api/chat",
            json={"model": "llama3.2:3b", "messages": [{"role": "user", "content": "long"}]},
        ) as resp:
            assert resp.status_code == 200
            saw_first = False
            async for chunk in resp.aiter_bytes():
                if b"first" in chunk:
                    saw_first = True
                    break
            assert saw_first is True

    closed = await asyncio.to_thread(env.ollama_state.upstream_closed_event.wait, 2.0)
    assert closed is True

    calls = await _wait_for_calls(env.proxy_url, 1)
    assert calls[0]["status"] == "cancelled"
    assert calls[0]["is_reliable_tps"] is False
