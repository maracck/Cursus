from __future__ import annotations

import asyncio
import csv
import io
import json
import sqlite3
from pathlib import Path

import httpx

import app.main as app_main
from app.config import Settings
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
from tests.conftest import MockOllamaState, _ThreadedUvicorn, build_mock_ollama_app


def _seed_sample_db(db_path: Path, now: int) -> tuple[str, str]:
    run_id = "bench-export-run-123456"
    prompt_id = "bench-export-prompt-1"
    run_record = BenchmarkRunRecord(
        id=run_id,
        prompt_set="quant_check",
        repetitions=2,
        settings=json.dumps(
            {
                "models": ["llama3.2:3b", "llama3.2:8b"],
                "prompt_ids": [prompt_id],
                "temperature": 0.0,
                "num_predict": 128,
                "seed": 42,
                "warmup": False,
                "status": "completed",
            }
        ),
        created_at=now,
    )
    prompt_record = BenchmarkPromptRecord(
        id=prompt_id,
        prompt_set="quant_check",
        task_type="coding",
        prompt_text="Implement binary search in Python.",
    )
    calls = [
        InferenceCallRecord(
            id="exp-c1",
            trace_id="trace-exp-1",
            agent_name="coder",
            task_type="coding",
            model="llama3.2:3b",
            quantization="Q4_K_M",
            api_type="native",
            status="ok",
            input_tokens=16,
            output_tokens=64,
            load_ms=40.0,
            is_cold_start=False,
            ttft_ms=120.0,
            generation_ms=1000.0,
            tps=64.0,
            tps_source="engine",
            is_reliable_tps=True,
            model_vram_pct=100.0,
            prompt_text="secret prompt text",
            response_text="secret response text",
            benchmark_run_id=run_id,
            benchmark_prompt_id=prompt_id,
            started_at=now + 1000,
            completed_at=now + 2200,
        ),
        InferenceCallRecord(
            id="exp-c2",
            trace_id="trace-exp-2",
            agent_name="coder",
            task_type="coding",
            model="llama3.2:8b",
            quantization="Q8_0",
            api_type="native",
            status="ok",
            input_tokens=16,
            output_tokens=64,
            load_ms=800.0,
            is_cold_start=True,
            ttft_ms=1800.0,
            generation_ms=2000.0,
            tps=32.0,
            tps_source="engine",
            is_reliable_tps=True,
            model_vram_pct=72.5,
            prompt_text="second secret prompt",
            response_text="second secret response",
            benchmark_run_id=run_id,
            benchmark_prompt_id=prompt_id,
            started_at=now + 3000,
            completed_at=now + 5500,
        ),
    ]
    sample = HardwareSampleRecord(
        gpu_util_pct=78.5,
        vram_used_mb=2800.0,
        ram_used_mb=10000.0,
        temperature_c=65.0,
        sampled_at=now + 1500,
    )

    conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(INSERT_BENCHMARK_RUN_SQL, run_record.to_db_tuple())
        conn.execute(INSERT_BENCHMARK_PROMPT_SQL, prompt_record.to_db_tuple())
        for call in calls:
            conn.execute(INSERT_CALL_SQL, call.to_db_tuple())
        conn.execute(INSERT_HARDWARE_SAMPLE_SQL, sample.to_db_tuple())
        conn.commit()
    finally:
        conn.close()
    return run_id, prompt_id


async def test_calls_export_csv_and_json_filters_and_privacy(mock_env_factory) -> None:
    env = mock_env_factory()
    now = utc_now_ms()
    _seed_sample_db(env.db_path, now)

    async with httpx.AsyncClient(timeout=5.0) as client:
        # Filtered CSV export without prompts
        csv_resp = await client.get(
            f"{env.proxy_url}/calls/export",
            params={"format": "csv", "quantization": "Q4_K_M", "sort_by": "tps", "sort_dir": "desc"},
        )
        assert csv_resp.status_code == 200
        assert "text/csv" in csv_resp.headers["content-type"]
        assert "attachment; filename=\"agent-monitor-calls-" in csv_resp.headers["content-disposition"]
        assert csv_resp.headers["content-disposition"].endswith('.csv"')

        reader = csv.DictReader(io.StringIO(csv_resp.text))
        rows = list(reader)
        assert reader.fieldnames is not None
        assert "prompt_text" not in reader.fieldnames
        assert "response_text" not in reader.fieldnames
        assert len(rows) == 1
        row = rows[0]
        assert row["id"] == "exp-c1"
        assert row["started_at_iso"].endswith("Z")
        assert row["completed_at_iso"].endswith("Z")
        assert row["wall_ms"] == "1200"
        assert row["is_reliable_tps"] == "true"
        assert row["is_cold_start"] == "false"
        assert row["hw_sample_count"] == "1"
        assert row["hw_avg_gpu_util_pct"] == "78.5"
        assert row["hw_max_vram_used_mb"] == "2800.0"

        # CSV export with include_prompts=true
        csv_prompts = await client.get(
            f"{env.proxy_url}/calls/export",
            params={"format": "csv", "q": "exp-c1", "include_prompts": "true"},
        )
        assert csv_prompts.status_code == 200
        p_rows = list(csv.DictReader(io.StringIO(csv_prompts.text)))
        assert len(p_rows) == 1
        assert p_rows[0]["prompt_text"] == "secret prompt text"
        assert p_rows[0]["response_text"] == "secret response text"

        # JSON export strips prompt/response text by default
        json_resp = await client.get(
            f"{env.proxy_url}/calls/export",
            params={"format": "json", "model": "llama3.2:8b", "sort_by": "started_at", "sort_dir": "asc"},
        )
        assert json_resp.status_code == 200
        assert "application/json" in json_resp.headers["content-type"]
        assert json_resp.headers["content-disposition"].endswith('.json"')
        data = json_resp.json()
        assert data["export_version"] == "1.0"
        assert data["export_type"] == "calls"
        assert data["total_matching"] == 1
        assert data["exported_count"] == 1
        assert data["filters"]["model"] == "llama3.2:8b"
        assert data["calls"][0]["id"] == "exp-c2"
        assert "prompt_text" not in data["calls"][0]
        assert "response_text" not in data["calls"][0]

        # JSON export with include_prompts=true keeps prompt/response text
        json_prompts = await client.get(
            f"{env.proxy_url}/calls/export",
            params={"format": "json", "q": "exp-c2", "include_prompts": "true"},
        )
        assert json_prompts.status_code == 200
        assert json_prompts.json()["calls"][0]["prompt_text"] == "second secret prompt"

        # Empty result exports cleanly
        empty_csv = await client.get(
            f"{env.proxy_url}/calls/export",
            params={"format": "csv", "model": "nonexistent-model"},
        )
        assert empty_csv.status_code == 200
        empty_reader = csv.DictReader(io.StringIO(empty_csv.text))
        assert empty_reader.fieldnames is not None
        assert "id" in empty_reader.fieldnames
        assert list(empty_reader) == []

        empty_json = await client.get(
            f"{env.proxy_url}/calls/export",
            params={"format": "json", "model": "nonexistent-model"},
        )
        assert empty_json.status_code == 200
        empty_data = empty_json.json()
        assert empty_data["total_matching"] == 0
        assert empty_data["exported_count"] == 0
        assert empty_data["calls"] == []


async def test_benchmark_export_json_and_csv_scopes(mock_env_factory) -> None:
    env = mock_env_factory()
    now = utc_now_ms()
    run_id, prompt_id = _seed_sample_db(env.db_path, now)

    async with httpx.AsyncClient(timeout=5.0) as client:
        # 404 for unknown run
        missing = await client.get(f"{env.proxy_url}/benchmarks/does-not-exist/export")
        assert missing.status_code == 404

        # Full JSON baseline export
        json_resp = await client.get(
            f"{env.proxy_url}/benchmarks/{run_id}/export",
            params={"format": "json"},
        )
        assert json_resp.status_code == 200
        assert "benchmark-quant_check-" in json_resp.headers["content-disposition"]
        assert json_resp.headers["content-disposition"].endswith('.json"')
        payload = json_resp.json()
        assert payload["export_version"] == "1.0"
        assert payload["export_type"] == "benchmark_baseline"
        assert payload["run"]["id"] == run_id
        assert len(payload["run"]["by_model"]) == 2

        # Summary CSV
        sum_resp = await client.get(
            f"{env.proxy_url}/benchmarks/{run_id}/export",
            params={"format": "csv", "scope": "summary"},
        )
        assert sum_resp.status_code == 200
        assert "text/csv" in sum_resp.headers["content-type"]
        sum_rows = list(csv.DictReader(io.StringIO(sum_resp.text)))
        assert len(sum_rows) == 2
        assert sum_rows[0]["model"] == "llama3.2:3b"
        assert sum_rows[0]["is_baseline"] == "true"
        assert sum_rows[0]["median_tps"] == "64.0"
        assert sum_rows[1]["model"] == "llama3.2:8b"
        assert sum_rows[1]["is_baseline"] == "false"
        assert sum_rows[1]["tps_delta_pct"] == "-50.0"

        # Prompts CSV
        pr_resp = await client.get(
            f"{env.proxy_url}/benchmarks/{run_id}/export",
            params={"format": "csv", "scope": "prompts"},
        )
        assert pr_resp.status_code == 200
        assert "-prompts.csv" in pr_resp.headers["content-disposition"]
        pr_rows = list(csv.DictReader(io.StringIO(pr_resp.text)))
        assert len(pr_rows) == 2
        assert {r["prompt_id"] for r in pr_rows} == {prompt_id}
        assert pr_rows[0]["prompt_text"] == "Implement binary search in Python."

        # Trials CSV
        tr_resp = await client.get(
            f"{env.proxy_url}/benchmarks/{run_id}/export",
            params={"format": "csv", "scope": "trials"},
        )
        assert tr_resp.status_code == 200
        assert "-trials.csv" in tr_resp.headers["content-disposition"]
        tr_rows = list(csv.DictReader(io.StringIO(tr_resp.text)))
        assert len(tr_rows) == 2
        assert {r["id"] for r in tr_rows} == {"exp-c1", "exp-c2"}
        assert all(r["benchmark_prompt_text"] == "Implement binary search in Python." for r in tr_rows)


async def test_alert_defaults_in_system_hardware_and_sse_snapshot(tmp_path: Path) -> None:
    ollama_server = _ThreadedUvicorn(build_mock_ollama_app(MockOllamaState()))
    ollama_server.start()
    settings = Settings(
        ollama_base_url=ollama_server.base_url,
        db_path=tmp_path / "alerts.db",
        hardware_polling_enabled=False,
        metadata_timeout_s=1.0,
        alert_max_ttft_ms=800.0,
        alert_min_tps=25.0,
        alert_ignore_cold_starts=False,
    )
    proxy_server = _ThreadedUvicorn(app_main.create_app(settings=settings))
    proxy_server.start()
    try:
        async with httpx.AsyncClient(base_url=proxy_server.base_url, timeout=5.0) as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["version"] == "1.0.0"

            sys_resp = await client.get("/system/hardware")
            assert sys_resp.status_code == 200
            defaults = sys_resp.json()["alert_defaults"]
            assert defaults == {
                "max_ttft_ms": 800.0,
                "min_tps": 25.0,
                "ignore_cold_starts": False,
            }

            async def read_snapshot() -> dict:
                async with client.stream("GET", "/stream") as resp:
                    assert resp.status_code == 200
                    cur_event: str | None = None
                    data_lines: list[str] = []
                    async for line in resp.aiter_lines():
                        if line == "":
                            if cur_event == "snapshot" and data_lines:
                                return json.loads("\n".join(data_lines))
                            cur_event = None
                            data_lines = []
                        elif line.startswith("event:"):
                            cur_event = line[6:].strip()
                        elif line.startswith("data:"):
                            data_lines.append(line[5:].lstrip(" "))
                raise AssertionError("No snapshot event received")

            snap = await asyncio.wait_for(read_snapshot(), timeout=3.0)
            assert snap["system"]["alert_defaults"] == {
                "max_ttft_ms": 800.0,
                "min_tps": 25.0,
                "ignore_cold_starts": False,
            }
    finally:
        proxy_server.stop()
        ollama_server.stop()


async def test_static_dashboard_serving(tmp_path: Path, monkeypatch) -> None:
    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>Agent Monitor Test</body></html>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    monkeypatch.setattr(app_main, "FRONTEND_DIST", dist_dir)
    settings = Settings(db_path=tmp_path / "static.db", hardware_polling_enabled=False)
    app = app_main.create_app(settings=settings)
    transport = httpx.ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            index_resp = await client.get("/")
            assert index_resp.status_code == 200
            assert "Agent Monitor Test" in index_resp.text

            asset_resp = await client.get("/assets/app.js")
            assert asset_resp.status_code == 200
            assert "console.log('ok');" in asset_resp.text
