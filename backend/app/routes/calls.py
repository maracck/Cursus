from __future__ import annotations

from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request

from app.config import Settings
from app.db import DatabaseManager

router = APIRouter()

CallSortBy = Literal["started_at", "tps", "ttft_ms", "load_ms", "output_tokens", "generation_ms"]
SortDir = Literal["asc", "desc"]


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    return {
        "status": "ok",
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


@router.get("/calls/{call_id}")
async def get_call(request: Request, call_id: str) -> dict[str, Any]:
    db: DatabaseManager = request.app.state.db
    call = await db.get_call(call_id)
    if call is None:
        raise HTTPException(status_code=404, detail="Call not found")
    return call
