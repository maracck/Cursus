from __future__ import annotations

import json
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from app.config import Settings
from app.db import DatabaseManager
from app.exports import build_calls_json_export, render_calls_csv, utc_filename_stamp

router = APIRouter()

CallSortBy = Literal["started_at", "tps", "ttft_ms", "load_ms", "output_tokens", "generation_ms"]
SortDir = Literal["asc", "desc"]


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    return {
        "status": "ok",
        "version": "1.0.0",
        "engine": "ollama",
        "ollama_base_url": settings.ollama_base_url,
    }


@router.get("/calls")
async def list_calls(
    request: Request,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    q: str | None = Query(default=None),
    agent_name: str | None = Query(default=None),
    model: str | None = Query(default=None),
    task_type: str | None = Query(default=None),
    quantization: str | None = Query(default=None),
    status: str | None = Query(default=None),
    api_type: str | None = Query(default=None),
    reliable_only: bool | None = Query(default=None),
    cold_start: bool | None = Query(default=None),
    benchmark_run_id: str | None = Query(default=None),
    exclude_benchmarks: bool = Query(default=False),
    since_ms: int | None = Query(default=None),
    until_ms: int | None = Query(default=None),
    sort_by: Annotated[CallSortBy, Query()] = "started_at",
    sort_dir: Annotated[SortDir, Query()] = "desc",
) -> dict[str, Any]:
    db: DatabaseManager = request.app.state.db
    return await db.search_calls(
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


@router.get("/calls/export")
async def export_calls(
    request: Request,
    format: Literal["csv", "json"] = Query(default="csv"),
    limit: int = Query(default=10000, ge=1, le=50000),
    include_prompts: bool = Query(default=False),
    q: str | None = Query(default=None),
    agent_name: str | None = Query(default=None),
    model: str | None = Query(default=None),
    task_type: str | None = Query(default=None),
    quantization: str | None = Query(default=None),
    status: str | None = Query(default=None),
    api_type: str | None = Query(default=None),
    reliable_only: bool | None = Query(default=None),
    cold_start: bool | None = Query(default=None),
    benchmark_run_id: str | None = Query(default=None),
    exclude_benchmarks: bool = Query(default=False),
    since_ms: int | None = Query(default=None),
    until_ms: int | None = Query(default=None),
    sort_by: Annotated[CallSortBy, Query()] = "started_at",
    sort_dir: Annotated[SortDir, Query()] = "desc",
) -> Response:
    db: DatabaseManager = request.app.state.db
    result = await db.search_calls(
        limit=limit,
        offset=0,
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
    stamp = utc_filename_stamp()
    if format == "json":
        payload = build_calls_json_export(
            result["calls"],
            total_matching=result["total"],
            filters={
                "q": q,
                "agent_name": agent_name,
                "model": model,
                "task_type": task_type,
                "quantization": quantization,
                "status": status,
                "api_type": api_type,
                "reliable_only": reliable_only,
                "cold_start": cold_start,
                "benchmark_run_id": benchmark_run_id,
                "exclude_benchmarks": exclude_benchmarks if exclude_benchmarks else None,
                "since_ms": since_ms,
                "until_ms": until_ms,
                "sort_by": sort_by,
                "sort_dir": sort_dir,
                "include_prompts": include_prompts if include_prompts else None,
            },
            include_prompts=include_prompts,
        )
        return Response(
            content=json.dumps(payload, indent=2, ensure_ascii=False),
            media_type="application/json; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="agent-monitor-calls-{stamp}.json"',
                "Cache-Control": "no-store",
            },
        )

    csv_text = render_calls_csv(result["calls"], include_prompts=include_prompts)
    return Response(
        content=csv_text,
        media_type="text/csv; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="agent-monitor-calls-{stamp}.csv"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/calls/{call_id}")
async def get_call(request: Request, call_id: str) -> dict[str, Any]:
    db: DatabaseManager = request.app.state.db
    call = await db.get_call(call_id)
    if call is None:
        raise HTTPException(status_code=404, detail="Call not found")
    return call
