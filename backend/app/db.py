from __future__ import annotations

import asyncio
import bisect
import json
import logging
import sqlite3
import statistics
from collections import defaultdict
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.models import (
    BenchmarkPromptRecord,
    BenchmarkRunRecord,
    HardwareSampleRecord,
    InferenceCallRecord,
)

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
CREATE INDEX IF NOT EXISTS idx_benchmark_prompts_prompt_set
    ON benchmark_prompts(prompt_set);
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

INSERT_HARDWARE_SAMPLE_SQL = """
INSERT INTO hardware_samples (
    gpu_util_pct,
    vram_used_mb,
    ram_used_mb,
    temperature_c,
    sampled_at
) VALUES (?, ?, ?, ?, ?)
"""

INSERT_BENCHMARK_RUN_SQL = """
INSERT INTO benchmark_runs (
    id,
    prompt_set,
    repetitions,
    settings,
    created_at
) VALUES (?, ?, ?, ?, ?)
"""

INSERT_BENCHMARK_PROMPT_SQL = """
INSERT OR IGNORE INTO benchmark_prompts (
    id,
    prompt_set,
    task_type,
    prompt_text
) VALUES (?, ?, ?, ?)
"""

_CALL_SORT_COLUMNS: dict[str, str] = {
    "started_at": "started_at",
    "tps": "tps",
    "ttft_ms": "ttft_ms",
    "load_ms": "load_ms",
    "output_tokens": "output_tokens",
    "generation_ms": "generation_ms",
}


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _parse_run_settings(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}


def _compute_delta_pct(value: float | None, baseline: float | None) -> float | None:
    if value is None or baseline is None or baseline <= 0:
        return None
    return round(((value - baseline) / baseline) * 100.0, 2)


def _min_or_none(values: list[float]) -> float | None:
    return round(min(values), 2) if values else None


@dataclass(slots=True)
class _WriteCommand:
    fn: Callable[[sqlite3.Connection], Any]
    future: asyncio.Future[Any]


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


def _max_or_none(values: list[float]) -> float | None:
    return round(max(values), 2) if values else None


def summarize_hardware_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    gpu_utils = [float(s["gpu_util_pct"]) for s in samples if s.get("gpu_util_pct") is not None]
    vram_used = [float(s["vram_used_mb"]) for s in samples if s.get("vram_used_mb") is not None]
    ram_used = [float(s["ram_used_mb"]) for s in samples if s.get("ram_used_mb") is not None]
    temps = [float(s["temperature_c"]) for s in samples if s.get("temperature_c") is not None]
    return {
        "sample_count": len(samples),
        "avg_gpu_util_pct": _avg_or_none(gpu_utils),
        "max_gpu_util_pct": _max_or_none(gpu_utils),
        "avg_vram_used_mb": _avg_or_none(vram_used),
        "max_vram_used_mb": _max_or_none(vram_used),
        "avg_ram_used_mb": _avg_or_none(ram_used),
        "max_ram_used_mb": _max_or_none(ram_used),
        "avg_temperature_c": _avg_or_none(temps),
        "max_temperature_c": _max_or_none(temps),
    }


def _match_samples_to_intervals(
    calls: list[dict[str, Any]],
    samples: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Match sorted hardware samples (by sampled_at ASC) to each call's [started_at, completed_at]."""
    if not calls or not samples:
        return [[] for _ in calls]
    timestamps = [int(s["sampled_at"]) for s in samples]
    matched: list[list[dict[str, Any]]] = []
    for call in calls:
        start = int(call["started_at"])
        end = int(call["completed_at"])
        if end < start:
            matched.append([])
            continue
        lo = bisect.bisect_left(timestamps, start)
        hi = bisect.bisect_right(timestamps, end)
        matched.append(samples[lo:hi])
    return matched


def _query_samples_in_range_on_conn(
    conn: sqlite3.Connection,
    started_at: int,
    completed_at: int,
) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT id, gpu_util_pct, vram_used_mb, ram_used_mb, temperature_c, sampled_at
        FROM hardware_samples
        WHERE sampled_at BETWEEN ? AND ?
        ORDER BY sampled_at ASC, id ASC
        """,
        (started_at, completed_at),
    ).fetchall()
    return [dict(r) for r in rows]


def _query_call_hardware_summary_on_conn(
    conn: sqlite3.Connection,
    started_at: int,
    completed_at: int,
) -> dict[str, Any]:
    samples = _query_samples_in_range_on_conn(conn, started_at, completed_at)
    return summarize_hardware_samples(samples)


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
        self._queue: asyncio.Queue[
            InferenceCallRecord | HardwareSampleRecord | _WriteCommand | None
        ] = asyncio.Queue()
        self._writer_executor: ThreadPoolExecutor | None = None
        self._writer_conn: sqlite3.Connection | None = None
        self._writer_task: asyncio.Task[None] | None = None
        self._started = False

    def _init_writer_sync(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        _configure_connection(conn)
        conn.executescript(SCHEMA_SQL)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
        conn.commit()
        self._writer_conn = conn

    def _insert_call_and_summarize_sync(self, record: InferenceCallRecord) -> dict[str, Any]:
        assert self._writer_conn is not None
        self._writer_conn.execute(INSERT_CALL_SQL, record.to_db_tuple())
        self._writer_conn.commit()
        call_dict = record.to_dict()
        call_dict["hardware_summary"] = _query_call_hardware_summary_on_conn(
            self._writer_conn,
            record.started_at,
            record.completed_at,
        )
        return call_dict

    def _insert_hardware_sample_sync(self, sample: HardwareSampleRecord) -> None:
        assert self._writer_conn is not None
        self._writer_conn.execute(INSERT_HARDWARE_SAMPLE_SQL, sample.to_db_tuple())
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

    def enqueue_hardware_sample(self, sample: HardwareSampleRecord) -> None:
        """Synchronously enqueue a hardware sample for background persistence."""
        self._queue.put_nowait(sample)

    async def _run_write(self, fn: Callable[[sqlite3.Connection], Any]) -> Any:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._queue.put_nowait(_WriteCommand(fn=fn, future=future))
        return await future

    async def _writer_loop(self) -> None:
        loop = asyncio.get_running_loop()
        assert self._writer_executor is not None
        while True:
            item = await self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            try:
                if isinstance(item, _WriteCommand):
                    assert self._writer_conn is not None
                    try:
                        result = await loop.run_in_executor(
                            self._writer_executor,
                            item.fn,
                            self._writer_conn,
                        )
                    except Exception as exc:
                        if not item.future.done():
                            item.future.set_exception(exc)
                    else:
                        if not item.future.done():
                            item.future.set_result(result)
                    continue

                if isinstance(item, HardwareSampleRecord):
                    await loop.run_in_executor(
                        self._writer_executor,
                        self._insert_hardware_sample_sync,
                        item,
                    )
                    continue

                if self._enricher is not None:
                    try:
                        item = await self._enricher(item)
                    except Exception:
                        logger.exception("Failed to enrich inference call %s", item.id)
                call_dict = await loop.run_in_executor(
                    self._writer_executor,
                    self._insert_call_and_summarize_sync,
                    item,
                )
                if self._on_persisted is not None:
                    try:
                        self._on_persisted(call_dict)
                    except Exception:
                        logger.exception("on_persisted callback failed for call %s", item.id)
            except Exception:
                item_label = f"call {item.id}" if isinstance(item, InferenceCallRecord) else "hardware sample"
                logger.exception("Failed to persist %s", item_label)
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
            if row is None:
                return None
            call = _row_to_dict(row)
            samples = _query_samples_in_range_on_conn(
                conn,
                int(call["started_at"]),
                int(call["completed_at"]),
            )
            call["hardware_samples"] = samples
            call["hardware_summary"] = summarize_hardware_samples(samples)
            prompt_id = call.get("benchmark_prompt_id")
            if prompt_id:
                prompt_row = conn.execute(
                    "SELECT id, prompt_set, task_type, prompt_text FROM benchmark_prompts WHERE id = ?",
                    (prompt_id,),
                ).fetchone()
                call["benchmark_prompt"] = dict(prompt_row) if prompt_row else None
            else:
                call["benchmark_prompt"] = None
            return call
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
            calls = [_row_to_dict(r) for r in rows]
            if calls:
                min_start = min(int(c["started_at"]) for c in calls)
                max_end = max(int(c["completed_at"]) for c in calls)
                range_samples = _query_samples_in_range_on_conn(conn, min_start, max_end)
                matched = _match_samples_to_intervals(calls, range_samples)
                for call, call_samples in zip(calls, matched, strict=True):
                    call["hardware_summary"] = summarize_hardware_samples(call_samples)
            return calls
        finally:
            conn.close()

    def _list_hardware_samples_sync(
        self,
        limit: int,
        since_ms: int | None,
        until_ms: int | None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if since_ms is not None:
            clauses.append("sampled_at >= ?")
            params.append(since_ms)
        if until_ms is not None:
            clauses.append("sampled_at <= ?")
            params.append(until_ms)

        sql = (
            "SELECT id, gpu_util_pct, vram_used_mb, ram_used_mb, temperature_c, sampled_at "
            "FROM hardware_samples"
        )
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY sampled_at DESC, id DESC LIMIT ?"
        params.append(limit)

        conn = self._open_read_conn()
        try:
            rows = conn.execute(sql, params).fetchall()
            return [dict(r) for r in reversed(rows)]
        finally:
            conn.close()

    async def list_hardware_samples(
        self,
        limit: int = 300,
        since_ms: int | None = None,
        until_ms: int | None = None,
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._list_hardware_samples_sync, limit, since_ms, until_ms)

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

    def _search_calls_sync(
        self,
        *,
        limit: int,
        offset: int,
        q: str | None,
        agent_name: str | None,
        model: str | None,
        task_type: str | None,
        quantization: str | None,
        status: str | None,
        api_type: str | None,
        reliable_only: bool | None,
        cold_start: bool | None,
        benchmark_run_id: str | None,
        exclude_benchmarks: bool,
        since_ms: int | None,
        until_ms: int | None,
        sort_by: str,
        sort_dir: str,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        params: list[Any] = []

        if q is not None and q.strip():
            pattern = f"%{_escape_like(q.strip().lower())}%"
            search_cols = (
                "id",
                "trace_id",
                "agent_name",
                "task_type",
                "model",
                "quantization",
                "error_message",
                "benchmark_run_id",
                "prompt_text",
                "response_text",
            )
            or_parts = [f"LOWER(COALESCE({col}, '')) LIKE ? ESCAPE '\\'" for col in search_cols]
            clauses.append("(" + " OR ".join(or_parts) + ")")
            params.extend([pattern] * len(search_cols))

        if agent_name is not None:
            clauses.append("agent_name = ?")
            params.append(agent_name)
        if model is not None:
            clauses.append("model = ?")
            params.append(model)
        if task_type is not None:
            clauses.append("task_type = ?")
            params.append(task_type)
        if quantization is not None:
            clauses.append("quantization = ?")
            params.append(quantization)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if api_type is not None:
            clauses.append("api_type = ?")
            params.append(api_type)
        if reliable_only is not None:
            clauses.append("is_reliable_tps = ?")
            params.append(1 if reliable_only else 0)
        if cold_start is not None:
            clauses.append("is_cold_start = ?")
            params.append(1 if cold_start else 0)
        if benchmark_run_id is not None:
            clauses.append("benchmark_run_id = ?")
            params.append(benchmark_run_id)
        elif exclude_benchmarks:
            clauses.append("benchmark_run_id IS NULL")
        if since_ms is not None:
            clauses.append("started_at >= ?")
            params.append(since_ms)
        if until_ms is not None:
            clauses.append("started_at <= ?")
            params.append(until_ms)

        where_sql = (" WHERE " + " AND ".join(clauses)) if clauses else ""
        sort_col = _CALL_SORT_COLUMNS.get(sort_by, "started_at")
        direction = "ASC" if sort_dir.lower() == "asc" else "DESC"
        if sort_col == "started_at":
            order_sql = f"ORDER BY started_at {direction}, rowid {direction}"
        else:
            order_sql = (
                f"ORDER BY CASE WHEN {sort_col} IS NULL THEN 1 ELSE 0 END ASC, "
                f"{sort_col} {direction}, started_at DESC, rowid DESC"
            )

        conn = self._open_read_conn()
        try:
            total_row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM inference_calls{where_sql}",
                params,
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0

            rows = conn.execute(
                f"SELECT * FROM inference_calls{where_sql} {order_sql} LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
            calls = [_row_to_dict(r) for r in rows]
            if calls:
                min_start = min(int(c["started_at"]) for c in calls)
                max_end = max(int(c["completed_at"]) for c in calls)
                range_samples = _query_samples_in_range_on_conn(conn, min_start, max_end)
                matched = _match_samples_to_intervals(calls, range_samples)
                for call, call_samples in zip(calls, matched, strict=True):
                    call["hardware_summary"] = summarize_hardware_samples(call_samples)

            facets: dict[str, list[str]] = {}
            for key, col in (
                ("models", "model"),
                ("agents", "agent_name"),
                ("task_types", "task_type"),
                ("quantizations", "quantization"),
            ):
                f_rows = conn.execute(
                    f"SELECT DISTINCT {col} AS val FROM inference_calls "
                    f"WHERE {col} IS NOT NULL AND {col} != '' ORDER BY val ASC"
                ).fetchall()
                facets[key] = [str(r["val"]) for r in f_rows]

            return {
                "calls": calls,
                "total": total,
                "limit": limit,
                "offset": offset,
                "facets": facets,
            }
        finally:
            conn.close()

    async def search_calls(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        q: str | None = None,
        agent_name: str | None = None,
        model: str | None = None,
        task_type: str | None = None,
        quantization: str | None = None,
        status: str | None = None,
        api_type: str | None = None,
        reliable_only: bool | None = None,
        cold_start: bool | None = None,
        benchmark_run_id: str | None = None,
        exclude_benchmarks: bool = False,
        since_ms: int | None = None,
        until_ms: int | None = None,
        sort_by: str = "started_at",
        sort_dir: str = "desc",
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._search_calls_sync,
            limit=limit,
            offset=offset,
            q=q,
            agent_name=agent_name,
            model=model,
            task_type=task_type,
            quantization=quantization,
            status=status,
            api_type=api_type,
            reliable_only=reliable_only,
            cold_start=cold_start,
            benchmark_run_id=benchmark_run_id,
            exclude_benchmarks=exclude_benchmarks,
            since_ms=since_ms,
            until_ms=until_ms,
            sort_by=sort_by,
            sort_dir=sort_dir,
        )

    async def create_benchmark_run(
        self,
        run: BenchmarkRunRecord,
        prompts: list[BenchmarkPromptRecord],
    ) -> None:
        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(INSERT_BENCHMARK_RUN_SQL, run.to_db_tuple())
            for prompt in prompts:
                conn.execute(INSERT_BENCHMARK_PROMPT_SQL, prompt.to_db_tuple())
            conn.commit()

        await self._run_write(_op)

    async def update_benchmark_run_settings(
        self,
        run_id: str,
        settings: dict[str, Any],
    ) -> None:
        encoded = json.dumps(settings, ensure_ascii=False)

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "UPDATE benchmark_runs SET settings = ? WHERE id = ?",
                (encoded, run_id),
            )
            conn.commit()

        await self._run_write(_op)

    def _get_benchmark_prompts_by_set_sync(self, prompt_set: str) -> list[dict[str, Any]]:
        conn = self._open_read_conn()
        try:
            rows = conn.execute(
                "SELECT id, prompt_set, task_type, prompt_text "
                "FROM benchmark_prompts WHERE prompt_set = ? ORDER BY id ASC",
                (prompt_set,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    async def get_benchmark_prompts_by_set(self, prompt_set: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._get_benchmark_prompts_by_set_sync, prompt_set)

    def _list_known_models_sync(self) -> list[str]:
        conn = self._open_read_conn()
        try:
            rows = conn.execute(
                "SELECT DISTINCT model FROM inference_calls "
                "WHERE model IS NOT NULL AND model != '' ORDER BY model ASC"
            ).fetchall()
            return [str(r["model"]) for r in rows]
        finally:
            conn.close()

    async def list_known_models(self) -> list[str]:
        return await asyncio.to_thread(self._list_known_models_sync)

    def _summarize_model_trials(
        self,
        model: str,
        model_trials: list[dict[str, Any]],
        baseline_tps: float | None,
        baseline_ttft: float | None,
    ) -> dict[str, Any]:
        total_trials = len(model_trials)
        ok_trials_list = [t for t in model_trials if t["status"] == "ok"]
        error_trials = sum(1 for t in model_trials if t["status"] == "error")
        cancelled_trials = sum(1 for t in model_trials if t["status"] == "cancelled")
        reliable_trials_list = [t for t in ok_trials_list if t["is_reliable_tps"]]

        reliable_tps_vals = [float(t["tps"]) for t in reliable_trials_list if t["tps"] is not None]
        all_ok_tps_vals = [float(t["tps"]) for t in ok_trials_list if t["tps"] is not None]
        tps_pool = reliable_tps_vals if reliable_tps_vals else all_ok_tps_vals

        ttft_vals = [float(t["ttft_ms"]) for t in ok_trials_list if t["ttft_ms"] is not None]
        warm_ttft_vals = [
            float(t["ttft_ms"])
            for t in ok_trials_list
            if t["ttft_ms"] is not None and t["is_cold_start"] is not True
        ]
        load_vals = [float(t["load_ms"]) for t in ok_trials_list if t["load_ms"] is not None]
        gen_vals = [float(t["generation_ms"]) for t in ok_trials_list if t["generation_ms"] is not None]
        out_tok_vals = [float(t["output_tokens"]) for t in ok_trials_list if t["output_tokens"] is not None]
        vram_pct_vals = [
            float(t["model_vram_pct"]) for t in ok_trials_list if t["model_vram_pct"] is not None
        ]
        cold_start_count = sum(1 for t in ok_trials_list if t["is_cold_start"] is True)
        quant = next((t["quantization"] for t in model_trials if t.get("quantization")), None)

        gpu_avgs = [
            float(t["hardware_summary"]["avg_gpu_util_pct"])
            for t in model_trials
            if t.get("hardware_summary") and t["hardware_summary"].get("avg_gpu_util_pct") is not None
        ]
        vram_peaks = [
            float(t["hardware_summary"]["max_vram_used_mb"])
            for t in model_trials
            if t.get("hardware_summary") and t["hardware_summary"].get("max_vram_used_mb") is not None
        ]

        median_tps = _median_or_none(tps_pool)
        median_ttft_ms = _median_or_none(ttft_vals)
        warm_median_ttft_ms = _median_or_none(warm_ttft_vals)
        effective_ttft = warm_median_ttft_ms if warm_median_ttft_ms is not None else median_ttft_ms

        return {
            "model": model,
            "quantization": quant,
            "total_trials": total_trials,
            "ok_trials": len(ok_trials_list),
            "error_trials": error_trials,
            "cancelled_trials": cancelled_trials,
            "reliable_trials": len(reliable_trials_list),
            "cold_start_count": cold_start_count,
            "tps_includes_unreliable": bool(not reliable_tps_vals and all_ok_tps_vals),
            "median_tps": median_tps,
            "mean_tps": _avg_or_none(tps_pool),
            "min_tps": _min_or_none(tps_pool),
            "max_tps": _max_or_none(tps_pool),
            "median_ttft_ms": median_ttft_ms,
            "warm_median_ttft_ms": warm_median_ttft_ms,
            "median_load_ms": _median_or_none(load_vals),
            "max_load_ms": _max_or_none(load_vals),
            "median_generation_ms": _median_or_none(gen_vals),
            "median_output_tokens": _median_or_none(out_tok_vals),
            "avg_model_vram_pct": _avg_or_none(vram_pct_vals),
            "avg_gpu_util_pct": _avg_or_none(gpu_avgs),
            "max_vram_used_mb": _max_or_none(vram_peaks),
            "tps_delta_pct": _compute_delta_pct(median_tps, baseline_tps),
            "ttft_delta_pct": _compute_delta_pct(effective_ttft, baseline_ttft),
        }

    def _list_benchmark_runs_sync(self, limit: int, offset: int) -> list[dict[str, Any]]:
        conn = self._open_read_conn()
        try:
            run_rows = conn.execute(
                "SELECT id, prompt_set, repetitions, settings, created_at "
                "FROM benchmark_runs ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
            if not run_rows:
                return []

            results: list[dict[str, Any]] = []
            for rr in run_rows:
                run_id = str(rr["id"])
                settings = _parse_run_settings(rr["settings"])
                models_cfg = [str(m) for m in settings.get("models", []) if m]
                prompt_ids = [str(pid) for pid in settings.get("prompt_ids", []) if pid]
                repetitions = int(rr["repetitions"])

                trial_rows = conn.execute(
                    """
                    SELECT model, quantization, status, tps, ttft_ms, load_ms,
                           is_cold_start, is_reliable_tps
                    FROM inference_calls
                    WHERE benchmark_run_id = ?
                    ORDER BY started_at ASC, rowid ASC
                    """,
                    (run_id,),
                ).fetchall()
                trials = [_row_to_dict(t) for t in trial_rows]

                grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for t in trials:
                    grouped[str(t["model"])].append(t)

                ordered_models = list(models_cfg)
                for m in grouped:
                    if m not in ordered_models:
                        ordered_models.append(m)

                summaries: list[dict[str, Any]] = []
                for m in ordered_models:
                    m_trials = grouped.get(m, [])
                    ok_t = [t for t in m_trials if t["status"] == "ok"]
                    rel_tps = [float(t["tps"]) for t in ok_t if t["is_reliable_tps"] and t["tps"] is not None]
                    all_tps = [float(t["tps"]) for t in ok_t if t["tps"] is not None]
                    warm_ttft = [
                        float(t["ttft_ms"])
                        for t in ok_t
                        if t["ttft_ms"] is not None and t["is_cold_start"] is not True
                    ]
                    all_ttft = [float(t["ttft_ms"]) for t in ok_t if t["ttft_ms"] is not None]
                    load_vals = [float(t["load_ms"]) for t in ok_t if t["load_ms"] is not None]
                    quant = next((t["quantization"] for t in m_trials if t.get("quantization")), None)
                    summaries.append(
                        {
                            "model": m,
                            "quantization": quant,
                            "median_tps": _median_or_none(rel_tps if rel_tps else all_tps),
                            "warm_median_ttft_ms": _median_or_none(warm_ttft if warm_ttft else all_ttft),
                            "median_load_ms": _median_or_none(load_vals),
                            "ok_trials": len(ok_t),
                            "total_trials": len(m_trials),
                        }
                    )

                prompt_count = len(prompt_ids)
                if prompt_count == 0:
                    p_cnt_row = conn.execute(
                        "SELECT COUNT(*) AS cnt FROM benchmark_prompts WHERE prompt_set = ?",
                        (rr["prompt_set"],),
                    ).fetchone()
                    prompt_count = int(p_cnt_row["cnt"]) if p_cnt_row else 0

                expected_trials = len(ordered_models) * prompt_count * repetitions
                completed_trials = len(trials)
                failed_trials = sum(1 for t in trials if t["status"] != "ok")
                status = str(settings.get("status") or "completed")

                results.append(
                    {
                        "id": run_id,
                        "prompt_set": str(rr["prompt_set"]),
                        "repetitions": repetitions,
                        "created_at": int(rr["created_at"]),
                        "completed_at": settings.get("completed_at"),
                        "status": status,
                        "error_message": settings.get("error_message"),
                        "models": ordered_models,
                        "prompt_count": prompt_count,
                        "total_trials": expected_trials,
                        "completed_trials": completed_trials,
                        "failed_trials": failed_trials,
                        "settings": settings,
                        "model_summaries": summaries,
                    }
                )
            return results
        finally:
            conn.close()

    async def list_benchmark_runs(self, limit: int = 25, offset: int = 0) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._list_benchmark_runs_sync, limit, offset)

    def _get_benchmark_run_sync(self, run_id: str) -> dict[str, Any] | None:
        conn = self._open_read_conn()
        try:
            run_row = conn.execute(
                "SELECT id, prompt_set, repetitions, settings, created_at "
                "FROM benchmark_runs WHERE id = ?",
                (run_id,),
            ).fetchone()
            if run_row is None:
                return None

            settings = _parse_run_settings(run_row["settings"])
            prompt_set = str(run_row["prompt_set"])
            repetitions = int(run_row["repetitions"])
            prompt_ids = [str(pid) for pid in settings.get("prompt_ids", []) if pid]

            prompts: list[dict[str, Any]] = []
            if prompt_ids:
                placeholders = ",".join("?" for _ in prompt_ids)
                p_rows = conn.execute(
                    f"SELECT id, prompt_set, task_type, prompt_text "
                    f"FROM benchmark_prompts WHERE id IN ({placeholders})",
                    prompt_ids,
                ).fetchall()
                by_id = {str(r["id"]): dict(r) for r in p_rows}
                for pid in prompt_ids:
                    if pid in by_id:
                        prompts.append(by_id[pid])
            else:
                p_rows = conn.execute(
                    "SELECT id, prompt_set, task_type, prompt_text "
                    "FROM benchmark_prompts WHERE prompt_set = ? ORDER BY id ASC",
                    (prompt_set,),
                ).fetchall()
                prompts = [dict(r) for r in p_rows]

            trial_rows = conn.execute(
                "SELECT * FROM inference_calls WHERE benchmark_run_id = ? "
                "ORDER BY started_at ASC, rowid ASC",
                (run_id,),
            ).fetchall()
            trials = [_row_to_dict(r) for r in trial_rows]

            if trials:
                min_start = min(int(t["started_at"]) for t in trials)
                max_end = max(int(t["completed_at"]) for t in trials)
                range_samples = _query_samples_in_range_on_conn(conn, min_start, max_end)
                matched = _match_samples_to_intervals(trials, range_samples)
                for trial, trial_samples in zip(trials, matched, strict=True):
                    trial["hardware_summary"] = summarize_hardware_samples(trial_samples)

            grouped_by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for t in trials:
                grouped_by_model[str(t["model"])].append(t)

            ordered_models = [str(m) for m in settings.get("models", []) if m]
            for m in grouped_by_model:
                if m not in ordered_models:
                    ordered_models.append(m)

            by_model: list[dict[str, Any]] = []
            baseline_tps: float | None = None
            baseline_ttft: float | None = None
            for idx, m in enumerate(ordered_models):
                summary = self._summarize_model_trials(
                    m,
                    grouped_by_model.get(m, []),
                    baseline_tps=None if idx == 0 else baseline_tps,
                    baseline_ttft=None if idx == 0 else baseline_ttft,
                )
                if idx == 0:
                    baseline_tps = summary["median_tps"]
                    baseline_ttft = (
                        summary["warm_median_ttft_ms"]
                        if summary["warm_median_ttft_ms"] is not None
                        else summary["median_ttft_ms"]
                    )
                    summary["tps_delta_pct"] = None
                    summary["ttft_delta_pct"] = None
                by_model.append(summary)

            by_prompt: list[dict[str, Any]] = []
            for p in prompts:
                pid = str(p["id"])
                p_models: list[dict[str, Any]] = []
                for m in ordered_models:
                    pm_trials = [
                        t
                        for t in trials
                        if t["model"] == m and t.get("benchmark_prompt_id") == pid
                    ]
                    ok_t = [t for t in pm_trials if t["status"] == "ok"]
                    err_count = sum(1 for t in pm_trials if t["status"] != "ok")
                    rel_t = [t for t in ok_t if t["is_reliable_tps"]]
                    rel_tps = [float(t["tps"]) for t in rel_t if t["tps"] is not None]
                    all_tps = [float(t["tps"]) for t in ok_t if t["tps"] is not None]
                    ttft_vals = [float(t["ttft_ms"]) for t in ok_t if t["ttft_ms"] is not None]
                    warm_ttft_vals = [
                        float(t["ttft_ms"])
                        for t in ok_t
                        if t["ttft_ms"] is not None and t["is_cold_start"] is not True
                    ]
                    load_vals = [float(t["load_ms"]) for t in ok_t if t["load_ms"] is not None]
                    out_vals = [float(t["output_tokens"]) for t in ok_t if t["output_tokens"] is not None]
                    quant = next((t["quantization"] for t in pm_trials if t.get("quantization")), None)
                    p_models.append(
                        {
                            "model": m,
                            "quantization": quant,
                            "ok_trials": len(ok_t),
                            "error_trials": err_count,
                            "reliable_trials": len(rel_t),
                            "median_tps": _median_or_none(rel_tps if rel_tps else all_tps),
                            "median_ttft_ms": _median_or_none(ttft_vals),
                            "warm_median_ttft_ms": _median_or_none(warm_ttft_vals),
                            "median_load_ms": _median_or_none(load_vals),
                            "median_output_tokens": _median_or_none(out_vals),
                        }
                    )
                by_prompt.append(
                    {
                        "prompt_id": pid,
                        "task_type": p.get("task_type"),
                        "prompt_text": p["prompt_text"],
                        "models": p_models,
                    }
                )

            expected_trials = len(ordered_models) * len(prompts) * repetitions
            status = str(settings.get("status") or "completed")
            progress = {
                "status": status,
                "total_trials": expected_trials,
                "completed_trials": len(trials),
                "failed_trials": sum(1 for t in trials if t["status"] != "ok"),
                "current_model": None,
                "current_prompt_id": None,
                "current_repetition": None,
            }

            return {
                "id": run_id,
                "prompt_set": prompt_set,
                "repetitions": repetitions,
                "created_at": int(run_row["created_at"]),
                "completed_at": settings.get("completed_at"),
                "status": status,
                "error_message": settings.get("error_message"),
                "settings": settings,
                "progress": progress,
                "prompts": prompts,
                "by_model": by_model,
                "by_prompt": by_prompt,
                "trials": trials,
            }
        finally:
            conn.close()

    async def get_benchmark_run(self, run_id: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._get_benchmark_run_sync, run_id)

    def _get_metrics_sync(
        self,
        include_unreliable: bool,
        timeline_limit: int,
        hardware_limit: int,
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
            hw_rows = conn.execute(
                """
                SELECT id, gpu_util_pct, vram_used_mb, ram_used_mb, temperature_c, sampled_at
                FROM hardware_samples
                ORDER BY sampled_at DESC, id DESC
                LIMIT ?
                """,
                (hardware_limit,),
            ).fetchall()
            hardware_samples = [dict(r) for r in reversed(hw_rows)]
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

        timeline = timeline_candidates[-timeline_limit:]
        if timeline:
            min_start = min(int(pt["started_at"]) for pt in timeline)
            max_end = max(int(pt["completed_at"]) for pt in timeline)
            conn = self._open_read_conn()
            try:
                range_samples = _query_samples_in_range_on_conn(conn, min_start, max_end)
            finally:
                conn.close()
            matched_timeline = _match_samples_to_intervals(timeline, range_samples)
            for pt, pt_samples in zip(timeline, matched_timeline, strict=True):
                summary = summarize_hardware_samples(pt_samples)
                pt["avg_gpu_util_pct"] = summary["avg_gpu_util_pct"]
                pt["max_vram_used_mb"] = summary["max_vram_used_mb"]
                pt["avg_vram_used_mb"] = summary["avg_vram_used_mb"]
                pt["avg_ram_used_mb"] = summary["avg_ram_used_mb"]
                pt["avg_temperature_c"] = summary["avg_temperature_c"]
                pt["hardware_sample_count"] = summary["sample_count"]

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
            "timeline": timeline,
            "hardware_samples": hardware_samples,
        }

    async def get_metrics(
        self,
        include_unreliable: bool = False,
        timeline_limit: int = 60,
        hardware_limit: int = 300,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._get_metrics_sync,
            include_unreliable,
            timeline_limit,
            hardware_limit,
        )
