from __future__ import annotations

import asyncio
import logging
import sqlite3
import statistics
from collections import defaultdict
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from app.models import InferenceCallRecord

logger = logging.getLogger(__name__)

Enricher = Callable[[InferenceCallRecord], Awaitable[InferenceCallRecord]]
OnPersisted = Callable[[dict[str, Any]], None]

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS benchmark_runs (
    id TEXT PRIMARY KEY,
    prompt_set TEXT NOT NULL,
    repetitions INTEGER NOT NULL,
    settings TEXT,
    created_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS benchmark_prompts (
    id TEXT PRIMARY KEY,
    prompt_set TEXT NOT NULL,
    task_type TEXT,
    prompt_text TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS inference_calls (
    id TEXT PRIMARY KEY,
    trace_id TEXT,
    agent_name TEXT,
    task_type TEXT,
    model TEXT NOT NULL,
    quantization TEXT,
    engine TEXT NOT NULL,
    api_type TEXT NOT NULL CHECK (api_type IN ('openai', 'native')),
    status TEXT NOT NULL CHECK (status IN ('ok', 'error', 'cancelled')),
    error_message TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    load_ms REAL,
    is_cold_start INTEGER,
    ttft_ms REAL,
    generation_ms REAL,
    tps REAL,
    tps_source TEXT CHECK (tps_source IN ('engine', 'proxy') OR tps_source IS NULL),
    is_reliable_tps INTEGER NOT NULL DEFAULT 0,
    model_vram_pct REAL,
    prompt_text TEXT,
    response_text TEXT,
    benchmark_run_id TEXT REFERENCES benchmark_runs(id),
    benchmark_prompt_id TEXT REFERENCES benchmark_prompts(id),
    started_at INTEGER NOT NULL,
    completed_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS hardware_samples (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    gpu_util_pct REAL,
    vram_used_mb REAL,
    ram_used_mb REAL,
    temperature_c REAL,
    sampled_at INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_inference_calls_started_at
    ON inference_calls(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_inference_calls_model
    ON inference_calls(model);
CREATE INDEX IF NOT EXISTS idx_inference_calls_agent_name
    ON inference_calls(agent_name);
CREATE INDEX IF NOT EXISTS idx_inference_calls_task_type
    ON inference_calls(task_type);
CREATE INDEX IF NOT EXISTS idx_inference_calls_benchmark_run_id
    ON inference_calls(benchmark_run_id);
CREATE INDEX IF NOT EXISTS idx_hardware_samples_sampled_at
    ON hardware_samples(sampled_at);
"""

INSERT_CALL_SQL = """
INSERT INTO inference_calls (
    id,
    trace_id,
    agent_name,
    task_type,
    model,
    quantization,
    engine,
    api_type,
    status,
    error_message,
    input_tokens,
    output_tokens,
    load_ms,
    is_cold_start,
    ttft_ms,
    generation_ms,
    tps,
    tps_source,
    is_reliable_tps,
    model_vram_pct,
    prompt_text,
    response_text,
    benchmark_run_id,
    benchmark_prompt_id,
    started_at,
    completed_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""


def _configure_connection(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA synchronous = NORMAL;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    conn.execute("PRAGMA foreign_keys = ON;")


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    if data.get("is_cold_start") is not None:
        data["is_cold_start"] = bool(data["is_cold_start"])
    if data.get("is_reliable_tps") is not None:
        data["is_reliable_tps"] = bool(data["is_reliable_tps"])
    return data


def _avg_or_none(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def _median_or_none(values: list[float]) -> float | None:
    return round(float(statistics.median(values)), 2) if values else None


class DatabaseManager:
    def __init__(
        self,
        db_path: Path,
        enricher: Enricher | None = None,
        on_persisted: OnPersisted | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._enricher = enricher
        self._on_persisted = on_persisted
        self._queue: asyncio.Queue[InferenceCallRecord | None] = asyncio.Queue()
        self._writer_executor: ThreadPoolExecutor | None = None
        self._writer_conn: sqlite3.Connection | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._started = False

    def _init_writer_sync(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        _configure_connection(conn)
        conn.executescript(SCHEMA_SQL)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
        conn.commit()
        self._writer_conn = conn

    def _insert_call_sync(self, record: InferenceCallRecord) -> None:
        assert self._writer_conn is not None
        self._writer_conn.execute(INSERT_CALL_SQL, record.to_db_tuple())
        self._writer_conn.commit()

    def _close_writer_sync(self) -> None:
        if self._writer_conn is not None:
            self._writer_conn.close()
            self._writer_conn = None

    async def start(self) -> None:
        if self._started:
            return
        self._writer_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="sqlite-writer",
        )
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._writer_executor, self._init_writer_sync)
        self._writer_task = asyncio.create_task(self._writer_loop(), name="db-writer-loop")
        self._started = True

    def enqueue_inference_call(self, record: InferenceCallRecord) -> None:
        """Synchronously enqueue a record for background persistence.

        Safe to call from finally, CancelledError, and GeneratorExit handlers.
        """
        self._queue.put_nowait(record)

    async def _writer_loop(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._writer_executor is not None
        while True:
            item = await self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            try:
                if self._enricher is not None:
                    try:
                        item = await self._enricher(item)
                    except Exception:
                        logger.exception("Failed to enrich inference call %s", item.id)
                await loop.run_in_executor(
                    self._writer_executor,
                    self._insert_call_sync,
                    item,
                )
                if self._on_persisted is not None:
                    try:
                        self._on_persisted(item.to_dict())
                    except Exception:
                        logger.exception("on_persisted callback failed for call %s", item.id)
            except Exception:
                logger.exception("Failed to persist inference call %s", item.id)
            finally:
                self._queue.task_done()

    async def flush(self) -> None:
        await self._queue.join()

    async def stop(self) -> None:
        if not self._started:
            return
        await self.flush()
        self._queue.put_nowait(None)
        if self._writer_task is not None:
            await self._writer_task
            self._writer_task = None
        if self._writer_executor is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(self._writer_executor, self._close_writer_sync)
            self._writer_executor.shutdown(wait=True)
            self._writer_executor = None
        self._started = False

    def _open_read_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        _configure_connection(conn)
        return conn

    def _get_journal_mode_sync(self) -> str:
        conn = self._open_read_conn()
        try:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""
        finally:
            conn.close()

    async def get_journal_mode(self) -> str:
        return await asyncio.to_thread(self._get_journal_mode_sync)

    def _get_schema_version_sync(self) -> int:
        conn = self._open_read_conn()
        try:
            row = conn.execute("PRAGMA user_version;").fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()

    async def get_schema_version(self) -> int:
        return await asyncio.to_thread(self._get_schema_version_sync)

    def _list_tables_sync(self) -> list[str]:
        conn = self._open_read_conn()
        try:
            rows = conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            return [str(r["name"]) for r in rows]
        finally:
            conn.close()

    async def list_tables(self) -> list[str]:
        return await asyncio.to_thread(self._list_tables_sync)

    def _get_call_sync(self, call_id: str) -> dict[str, Any] | None:
        conn = self._open_read_conn()
        try:
            row = conn.execute(
                "SELECT * FROM inference_calls WHERE id = ?",
                (call_id,),
            ).fetchone()
            return _row_to_dict(row) if row else None
        finally:
            conn.close()

    async def get_call(self, call_id: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._get_call_sync, call_id)

    def _list_calls_sync(
        self,
        limit: int,
        offset: int,
        agent_name: str | None,
        model: str | None,
        task_type: str | None,
        status: str | None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if agent_name is not None:
            clauses.append("agent_name = ?")
            params.append(agent_name)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if task_type is not None:
            clauses.append("task_type = ?")
            params.append(task_type)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)

        sql = "SELECT * FROM inference_calls"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY started_at DESC, rowid DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        conn = self._open_read_conn()
        try:
            rows = conn.execute(sql, params).fetchall()
            return [_row_to_dict(r) for r in rows]
        finally:
            conn.close()

    async def list_calls(
        self,
        limit: int = 50,
        offset: int = 0,
        agent_name: str | None = None,
        model: str | None = None,
        task_type: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(
            self._list_calls_sync,
            limit,
            offset,
            agent_name,
            model,
            task_type,
            status,
        )

    def _get_metrics_sync(
        self,
        include_unreliable: bool,
        timeline_limit: int,
    ) -> dict[str, Any]:
        conn = self._open_read_conn()
        try:
            rows = conn.execute(
                """
                SELECT
                    id, started_at, completed_at, model, quantization, task_type, agent_name,
                    status, output_tokens, load_ms, is_cold_start, ttft_ms, tps,
                    is_reliable_tps, model_vram_pct
                FROM inference_calls
                ORDER BY started_at ASC, rowid ASC
                """
            ).fetchall()
        finally:
            conn.close()

        total_calls = len(rows)
        ok_calls = 0
        error_calls = 0
        cancelled_calls = 0
        reliable_calls = 0
        cold_start_count = 0

        tps_values: list[float] = []
        warm_ttft_values: list[float] = []
        cold_ttft_values: list[float] = []
        load_ms_values: list[float] = []
        latest_tps: float | None = None
        latest_ttft_ms: float | None = None

        task_buckets: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"call_count": 0, "reliable_count": 0, "tps": [], "warm_ttft": []}
        )
        model_buckets: dict[tuple[str, str | None], dict[str, Any]] = defaultdict(
            lambda: {"call_count": 0, "reliable_count": 0, "tps": [], "warm_ttft": [], "vram_pct": []}
        )
        agent_buckets: dict[str, dict[str, Any]] = defaultdict(
            lambda: {"call_count": 0, "reliable_count": 0, "tps": [], "warm_ttft": []}
        )
        timeline_candidates: list[dict[str, Any]] = []

        for row in rows:
            status = str(row["status"])
            if status == "ok":
                ok_calls += 1
            elif status == "error":
                error_calls += 1
            elif status == "cancelled":
                cancelled_calls += 1

            is_cold = None if row["is_cold_start"] is None else bool(row["is_cold_start"])
            is_reliable = bool(row["is_reliable_tps"])
            if is_cold:
                cold_start_count += 1

            task_key = row["task_type"] or "untagged"
            agent_key = row["agent_name"] or "untagged"
            model_key = (str(row["model"]), row["quantization"])

            tb = task_buckets[task_key]
            mb = model_buckets[model_key]
            ab = agent_buckets[agent_key]
            tb["call_count"] += 1
            mb["call_count"] += 1
            ab["call_count"] += 1

            if status != "ok":
                continue

            tps = float(row["tps"]) if row["tps"] is not None else None
            ttft_ms = float(row["ttft_ms"]) if row["ttft_ms"] is not None else None
            load_ms = float(row["load_ms"]) if row["load_ms"] is not None else None
            vram_pct = float(row["model_vram_pct"]) if row["model_vram_pct"] is not None else None

            if load_ms is not None:
                load_ms_values.append(load_ms)

            if vram_pct is not None:
                mb["vram_pct"].append(vram_pct)

            if is_reliable:
                reliable_calls += 1
                tb["reliable_count"] += 1
                mb["reliable_count"] += 1
                ab["reliable_count"] += 1

            if tps is not None and (include_unreliable or is_reliable):
                tps_values.append(tps)
                tb["tps"].append(tps)
                mb["tps"].append(tps)
                ab["tps"].append(tps)
                latest_tps = round(tps, 2)

            if ttft_ms is not None:
                if is_cold:
                    cold_ttft_values.append(ttft_ms)
                else:
                    warm_ttft_values.append(ttft_ms)
                    tb["warm_ttft"].append(ttft_ms)
                    mb["warm_ttft"].append(ttft_ms)
                    ab["warm_ttft"].append(ttft_ms)
                    latest_ttft_ms = round(ttft_ms, 2)

            timeline_candidates.append(
                {
                    "id": row["id"],
                    "started_at": row["started_at"],
                    "completed_at": row["completed_at"],
                    "model": row["model"],
                    "quantization": row["quantization"],
                    "task_type": row["task_type"],
                    "agent_name": row["agent_name"],
                    "tps": round(tps, 2) if tps is not None else None,
                    "ttft_ms": round(ttft_ms, 2) if ttft_ms is not None else None,
                    "model_vram_pct": round(vram_pct, 2) if vram_pct is not None else None,
                    "is_cold_start": is_cold,
                    "is_reliable_tps": is_reliable,
                    "output_tokens": row["output_tokens"],
                }
            )

        by_task_type = sorted(
            (
                {
                    "task_type": task_type,
                    "call_count": bucket["call_count"],
                    "reliable_count": bucket["reliable_count"],
                    "avg_tps": _avg_or_none(bucket["tps"]),
                    "median_tps": _median_or_none(bucket["tps"]),
                    "warm_avg_ttft_ms": _avg_or_none(bucket["warm_ttft"]),
                }
                for task_type, bucket in task_buckets.items()
            ),
            key=lambda item: (item["avg_tps"] is not None, item["avg_tps"] or 0.0, item["call_count"]),
            reverse=True,
        )

        by_model = sorted(
            (
                {
                    "model": model,
                    "quantization": quant,
                    "call_count": bucket["call_count"],
                    "reliable_count": bucket["reliable_count"],
                    "avg_tps": _avg_or_none(bucket["tps"]),
                    "median_tps": _median_or_none(bucket["tps"]),
                    "warm_avg_ttft_ms": _avg_or_none(bucket["warm_ttft"]),
                    "avg_model_vram_pct": _avg_or_none(bucket["vram_pct"]),
                }
                for (model, quant), bucket in model_buckets.items()
            ),
            key=lambda item: (item["avg_tps"] is not None, item["avg_tps"] or 0.0, item["call_count"]),
            reverse=True,
        )

        by_agent = sorted(
            (
                {
                    "agent_name": agent_name,
                    "call_count": bucket["call_count"],
                    "reliable_count": bucket["reliable_count"],
                    "avg_tps": _avg_or_none(bucket["tps"]),
                    "warm_avg_ttft_ms": _avg_or_none(bucket["warm_ttft"]),
                }
                for agent_name, bucket in agent_buckets.items()
            ),
            key=lambda item: (item["avg_tps"] is not None, item["avg_tps"] or 0.0, item["call_count"]),
            reverse=True,
        )

        return {
            "summary": {
                "total_calls": total_calls,
                "ok_calls": ok_calls,
                "error_calls": error_calls,
                "cancelled_calls": cancelled_calls,
                "reliable_calls": reliable_calls,
                "avg_tps": _avg_or_none(tps_values),
                "median_tps": _median_or_none(tps_values),
                "latest_tps": latest_tps,
                "warm_avg_ttft_ms": _avg_or_none(warm_ttft_values),
                "cold_avg_ttft_ms": _avg_or_none(cold_ttft_values),
                "cold_start_count": cold_start_count,
                "latest_ttft_ms": latest_ttft_ms,
                "avg_load_ms": _avg_or_none(load_ms_values),
            },
            "by_task_type": by_task_type,
            "by_model": by_model,
            "by_agent": by_agent,
            "timeline": timeline_candidates[-timeline_limit:],
        }

    async def get_metrics(
        self,
        include_unreliable: bool = False,
        timeline_limit: int = 60,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._get_metrics_sync,
            include_unreliable,
            timeline_limit,
        )
