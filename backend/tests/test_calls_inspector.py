from __future__ import annotations

import json
import sqlite3

import httpx

from app.db import (
    INSERT_BENCHMARK_PROMPT_SQL,
    INSERT_BENCHMARK_RUN_SQL,
    INSERT_CALL_SQL,
    INSERT_HARDWARE_SAMPLE_SQL,
)
from app.models import (
    BenchmarkPromptRecord,
    BenchmarkRunRecord,
    HardwareSampleRecord,
    InferenceCallRecord,
    utc_now_ms,
)


async def test_calls_search_filters_facets_and_like_escaping(mock_env_factory) -> None:
    env = mock_env_factory()
    now = utc_now_ms()

    run_id = "bench-run-1"
    prompt_id = "bench-prompt-1"
    run_record = BenchmarkRunRecord(
        id=run_id,
        prompt_set="quick",
        repetitions=1,
        settings=json.dumps({"models": ["llama3.2:8b"], "status": "completed"}),
        created_at=now,
    )
    prompt_record = BenchmarkPromptRecord(
        id=prompt_id,
        prompt_set="quick",
        task_type="reasoning",
        prompt_text="Compare latency for warm vs cold starts.",
    )

    records = [
        InferenceCallRecord(
            id="c-fast",
            trace_id="trace-alpha-100%_match",
            agent_name="coder",
            task_type="coding",
            model="llama3.2:3b",
            quantization="Q4_K_M",
            api_type="native",
            status="ok",
            input_tokens=10,
            output_tokens=60,
            load_ms=50.0,
            is_cold_start=False,
            ttft_ms=110.0,
            generation_ms=1000.0,
            tps=60.0,
            tps_source="engine",
            is_reliable_tps=True,
            model_vram_pct=100.0,
            started_at=now + 1000,
            completed_at=now + 2200,
        ),
        InferenceCallRecord(
            id="c-bench",
            trace_id="trace-beta",
            agent_name="benchmark-runner",
            task_type="reasoning",
            model="llama3.2:8b",
            quantization="Q8_0",
            api_type="native",
            status="ok",
            input_tokens=12,
            output_tokens=80,
            load_ms=1200.0,
            is_cold_start=True,
            ttft_ms=1450.0,
            generation_ms=2500.0,
            tps=32.0,
            tps_source="engine",
            is_reliable_tps=True,
            model_vram_pct=68.5,
            benchmark_run_id=run_id,
            benchmark_prompt_id=prompt_id,
            started_at=now + 3000,
            completed_at=now + 6000,
        ),
        InferenceCallRecord(
            id="c-short-openai",
            trace_id="trace-gamma",
            agent_name="helper",
            task_type="chat",
            model="deepseek-r1:1.5b",
            quantization="Q4_K_M",
            api_type="openai",
            status="ok",
            input_tokens=5,
            output_tokens=6,
            ttft_ms=240.0,
            generation_ms=80.0,
            tps=75.0,
            tps_source="proxy",
            is_reliable_tps=False,
            started_at=now + 7000,
            completed_at=now + 7400,
        ),
        InferenceCallRecord(
            id="c-error",
            trace_id="trace-err",
            agent_name="helper",
            task_type="chat",
            model="llama3.2:3b",
            quantization="Q4_K_M",
            api_type="openai",
            status="error",
            error_message="CUDA out of memory",
            tps=None,
            ttft_ms=None,
            load_ms=None,
            is_reliable_tps=False,
            started_at=now + 8000,
            completed_at=now + 8100,
        ),
    ]
    sample = HardwareSampleRecord(
        gpu_util_pct=88.0,
        vram_used_mb=3100.0,
        ram_used_mb=9500.0,
        temperature_c=69.0,
        sampled_at=now + 4500,
    )
    conn = sqlite3.connect(str(env.db_path), timeout=5.0)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(INSERT_BENCHMARK_RUN_SQL, run_record.to_db_tuple())
        conn.execute(INSERT_BENCHMARK_PROMPT_SQL, prompt_record.to_db_tuple())
        for rec in records:
            conn.execute(INSERT_CALL_SQL, rec.to_db_tuple())
        conn.execute(INSERT_HARDWARE_SAMPLE_SQL, sample.to_db_tuple())
        conn.commit()
    finally:
        conn.close()

    async with httpx.AsyncClient(timeout=5.0) as client:
        # Free-text search + facets
        resp = await client.get(f"{env.proxy_url}/calls", params={"q": "out of memory"})
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["total"] == 1
        assert [c["id"] for c in payload["calls"]] == ["c-error"]
        assert payload["facets"]["quantizations"] == ["Q4_K_M", "Q8_0"]
        assert payload["facets"]["models"] == [
            "deepseek-r1:1.5b",
            "llama3.2:3b",
            "llama3.2:8b",
        ]

        # Literal % and _ must be escaped, not treated as SQL wildcards
        resp_pct = await client.get(f"{env.proxy_url}/calls", params={"q": "100%_match"})
        assert resp_pct.status_code == 200
        assert [c["id"] for c in resp_pct.json()["calls"]] == ["c-fast"]

        # Facet & flag filters
        resp_q8 = await client.get(
            f"{env.proxy_url}/calls",
            params={"quantization": "Q8_0", "cold_start": "true"},
        )
        assert resp_q8.status_code == 200
        assert [c["id"] for c in resp_q8.json()["calls"]] == ["c-bench"]

        resp_api = await client.get(
            f"{env.proxy_url}/calls",
            params={"api_type": "openai", "reliable_only": "false"},
        )
        assert resp_api.status_code == 200
        assert {c["id"] for c in resp_api.json()["calls"]} == {"c-short-openai", "c-error"}

        resp_no_bench = await client.get(
            f"{env.proxy_url}/calls",
            params={"exclude_benchmarks": "true"},
        )
        assert resp_no_bench.status_code == 200
        assert "c-bench" not in {c["id"] for c in resp_no_bench.json()["calls"]}

        resp_bench_only = await client.get(
            f"{env.proxy_url}/calls",
            params={"benchmark_run_id": run_id},
        )
        assert resp_bench_only.status_code == 200
        assert [c["id"] for c in resp_bench_only.json()["calls"]] == ["c-bench"]

        # Time range filter
        resp_window = await client.get(
            f"{env.proxy_url}/calls",
            params={"since_ms": now + 2000, "until_ms": now + 7500},
        )
        assert resp_window.status_code == 200
        assert {c["id"] for c in resp_window.json()["calls"]} == {"c-bench", "c-short-openai"}

        # Sorting with nulls last
        resp_sort = await client.get(
            f"{env.proxy_url}/calls",
            params={"sort_by": "tps", "sort_dir": "desc"},
        )
        assert resp_sort.status_code == 200
        assert [c["id"] for c in resp_sort.json()["calls"]] == [
            "c-short-openai",
            "c-fast",
            "c-bench",
            "c-error",
        ]

        # Pagination
        resp_page = await client.get(
            f"{env.proxy_url}/calls",
            params={"limit": 2, "offset": 1, "sort_by": "started_at", "sort_dir": "asc"},
        )
        assert resp_page.status_code == 200
        page_data = resp_page.json()
        assert page_data["total"] == 4
        assert page_data["limit"] == 2
        assert page_data["offset"] == 1
        assert [c["id"] for c in page_data["calls"]] == ["c-bench", "c-short-openai"]

        # Call detail includes matched hardware samples and benchmark prompt context
        detail = (await client.get(f"{env.proxy_url}/calls/c-bench")).json()
        assert detail["hardware_summary"]["sample_count"] == 1
        assert detail["hardware_samples"][0]["gpu_util_pct"] == 88.0
        assert detail["benchmark_prompt"]["id"] == prompt_id
        assert detail["benchmark_prompt"]["task_type"] == "reasoning"
        assert "warm vs cold" in detail["benchmark_prompt"]["prompt_text"]
