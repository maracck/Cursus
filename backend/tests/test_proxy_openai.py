from __future__ import annotations

import asyncio
import json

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


async def test_stream_injects_and_strips_usage_chunk(mock_env_factory) -> None:
    env = mock_env_factory()
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            headers={
                "X-Agent-Name": "planner",
                "X-Task-Type": "coding",
                "X-Trace-ID": "trace-123",
            },
            json={
                "model": "llama3.2:3b",
                "stream": True,
                "messages": [{"role": "user", "content": "Say hi"}],
            },
        )
        assert resp.status_code == 200
        raw_text = resp.text

    # Upstream must have received stream_options.include_usage=True
    assert len(env.ollama_state.received_openai_bodies) == 1
    upstream_body = env.ollama_state.received_openai_bodies[0]
    assert upstream_body["stream_options"]["include_usage"] is True
    # Metadata headers must not leak upstream
    upstream_headers = env.ollama_state.received_openai_headers[0]
    assert "x-agent-name" not in upstream_headers
    assert "x-task-type" not in upstream_headers
    assert "x-trace-id" not in upstream_headers

    # Client must NOT receive the injected usage chunk
    assert '"usage"' not in raw_text
    assert "data: [DONE]" in raw_text
    assert "Hello " in raw_text and "world!" in raw_text

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    call = calls[0]
    assert call["api_type"] == "openai"
    assert call["status"] == "ok"
    assert call["agent_name"] == "planner"
    assert call["task_type"] == "coding"
    assert call["trace_id"] == "trace-123"
    assert call["model"] == "llama3.2:3b"
    assert call["quantization"] == "Q4_K_M"
    assert call["model_vram_pct"] == 75.0
    assert call["is_cold_start"] is False
    assert call["load_ms"] is None
    assert call["input_tokens"] == 11
    assert call["output_tokens"] == 24
    assert call["ttft_ms"] is not None and call["ttft_ms"] >= 40.0
    assert call["generation_ms"] is not None and call["generation_ms"] >= 150.0
    assert call["tps"] is not None and call["tps"] > 0
    assert call["tps_source"] == "proxy"
    assert call["is_reliable_tps"] is True
    # Privacy default
    assert call["prompt_text"] is None
    assert call["response_text"] is None


async def test_stream_preserves_usage_chunk_when_requested(mock_env_factory) -> None:
    env = mock_env_factory()
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            json={
                "model": "llama3.2:3b",
                "stream": True,
                "stream_options": {"include_usage": True},
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert resp.status_code == 200
        raw_text = resp.text

    assert '"usage"' in raw_text
    assert '"completion_tokens": 24' in raw_text
    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    assert calls[0]["output_tokens"] == 24
    assert calls[0]["status"] == "ok"


async def test_cold_start_detection_when_model_not_in_ps(mock_env_factory) -> None:
    env = mock_env_factory()
    env.ollama_state.ps_models = []
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            json={"model": "llama3.2:8b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    assert calls[0]["is_cold_start"] is True
    assert calls[0]["quantization"] == "Q8_0"


async def test_reasoning_first_token_timing(mock_env_factory) -> None:
    env = mock_env_factory()
    env.ollama_state.openai_mode = "reasoning_first"
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            json={
                "model": "deepseek-r1:1.5b",
                "stream": True,
                "messages": [{"role": "user", "content": "think"}],
            },
        )
        assert resp.status_code == 200
        assert "Let me think" in resp.text

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    call = calls[0]
    assert call["ttft_ms"] is not None and call["ttft_ms"] >= 40.0
    assert call["generation_ms"] is not None and call["generation_ms"] >= 150.0
    assert call["is_reliable_tps"] is True


async def test_tool_calls_only_marks_unreliable_tps(mock_env_factory) -> None:
    env = mock_env_factory()
    env.ollama_state.openai_mode = "tool_calls_only"
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            json={
                "model": "llama3.2:3b",
                "stream": True,
                "messages": [{"role": "user", "content": "weather"}],
            },
        )
        assert resp.status_code == 200

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    call = calls[0]
    assert call["status"] == "ok"
    assert call["output_tokens"] == 25
    assert call["is_reliable_tps"] is False


async def test_short_reply_marks_unreliable_tps(mock_env_factory) -> None:
    env = mock_env_factory()
    env.ollama_state.openai_mode = "short_reply"
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            json={"model": "llama3.2:3b", "stream": True, "messages": [{"role": "user", "content": "ok"}]},
        )
        assert resp.status_code == 200

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    assert calls[0]["output_tokens"] == 4
    assert calls[0]["is_reliable_tps"] is False


async def test_non_streaming_openai(mock_env_factory) -> None:
    env = mock_env_factory()
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            json={"model": "llama3.2:3b", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        assert resp.json()["usage"]["completion_tokens"] == 20

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    call = calls[0]
    assert call["status"] == "ok"
    assert call["input_tokens"] == 12
    assert call["output_tokens"] == 20
    assert call["ttft_ms"] is None
    assert call["tps"] is None
    assert call["tps_source"] is None
    assert call["is_reliable_tps"] is False


async def test_upstream_errors_and_truncated_stream(mock_env_factory) -> None:
    env = mock_env_factory()
    async with httpx.AsyncClient(timeout=5.0) as client:
        env.ollama_state.openai_mode = "http_500"
        r1 = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            json={"model": "llama3.2:3b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r1.status_code == 500

        env.ollama_state.openai_mode = "stream_error"
        r2 = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            json={"model": "llama3.2:3b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r2.status_code == 200
        assert "model crashed" in r2.text

        env.ollama_state.openai_mode = "truncated"
        r3 = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            json={"model": "llama3.2:3b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r3.status_code == 200

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 3)
    assert all(c["status"] == "error" for c in calls)
    assert all(c["error_message"] for c in calls)


async def test_client_disconnect_cancels_upstream_and_saves_row(mock_env_factory) -> None:
    env = mock_env_factory()
    env.ollama_state.openai_mode = "slow_hang"
    env.ollama_state.reset_events()

    async with httpx.AsyncClient(timeout=5.0) as client:
        async with client.stream(
            "POST",
            f"{env.proxy_url}/v1/chat/completions",
            json={"model": "llama3.2:3b", "stream": True, "messages": [{"role": "user", "content": "long"}]},
        ) as resp:
            assert resp.status_code == 200
            chunks_seen = 0
            async for chunk in resp.aiter_bytes():
                if b"first" in chunk:
                    chunks_seen += 1
                    break
            assert chunks_seen == 1

    # Upstream stream must terminate promptly instead of running all 200 ticks (10s).
    closed = await asyncio.to_thread(env.ollama_state.upstream_closed_event.wait, 2.0)
    assert closed is True

    calls = await _wait_for_calls(env.proxy_url, 1)
    assert calls[0]["status"] == "cancelled"
    assert calls[0]["is_reliable_tps"] is False


async def test_store_prompts_opt_in(mock_env_factory) -> None:
    env = mock_env_factory(store_prompts=True)
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            json={
                "model": "llama3.2:3b",
                "stream": True,
                "messages": [{"role": "user", "content": "secret prompt"}],
            },
        )
        assert resp.status_code == 200

    await env.flush_db()
    calls = await _wait_for_calls(env.proxy_url, 1)
    call = calls[0]
    assert json.loads(call["prompt_text"])[0]["content"] == "secret prompt"
    assert call["response_text"] == "Hello local world!"
