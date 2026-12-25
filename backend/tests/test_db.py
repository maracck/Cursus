from __future__ import annotations

import asyncio
from pathlib import Path

from app.db import DatabaseManager
from app.models import InferenceCallRecord, utc_now_ms


async def test_wal_mode_and_schema_tables(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "wal_test.db")
    await db.start()
    try:
        journal_mode = await db.get_journal_mode()
        assert journal_mode == "wal"

        schema_version = await db.get_schema_version()
        assert schema_version == 1

        tables = await db.list_tables()
        assert set(tables) == {
            "benchmark_prompts",
            "benchmark_runs",
            "hardware_samples",
            "inference_calls",
        }
    finally:
        await db.stop()


async def test_concurrent_single_writer_queue_no_locks(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "concurrent.db")
    await db.start()
    try:
        total = 50
        now = utc_now_ms()

        def enqueue_one(i: int) -> None:
            db.enqueue_inference_call(
                InferenceCallRecord(
                    agent_name=f"agent-{i % 3}",
                    task_type="coding" if i % 2 == 0 else "chat",
                    model="llama3.2:3b",
                    api_type="openai" if i % 2 == 0 else "native",
                    status="ok",
                    input_tokens=10 + i,
                    output_tokens=20 + i,
                    tps=40.0 + i,
                    tps_source="engine" if i % 2 else "proxy",
                    is_reliable_tps=True,
                    started_at=now + i,
                    completed_at=now + i + 100,
                )
            )

        await asyncio.gather(*(asyncio.to_thread(enqueue_one, i) for i in range(total)))
        await db.flush()

        rows = await db.list_calls(limit=100)
        assert len(rows) == total
    finally:
        await db.stop()
