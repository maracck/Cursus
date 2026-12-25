from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from app.adapters.ollama import OllamaAdapter
from app.benchmarks import (
    BenchmarkConflictError,
    BenchmarkCreateRequest,
    BenchmarkRunner,
    BenchmarkValidationError,
)
from app.db import DatabaseManager

router = APIRouter()


@router.get("/benchmarks/presets")
async def list_benchmark_presets(request: Request) -> dict[str, Any]:
    runner: BenchmarkRunner = request.app.state.benchmark_runner
    return {"presets": runner.list_presets()}


@router.get("/benchmarks/models")
async def list_benchmark_models(request: Request) -> dict[str, Any]:
    adapter: OllamaAdapter = request.app.state.adapter
    db: DatabaseManager = request.app.state.db
    available = await adapter.list_available_models()
    known = await db.list_known_models()
    return {"models": available, "known_models": known}


@router.get("/benchmarks")
async def list_benchmarks(
    request: Request,
    limit: int = Query(default=25, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    db: DatabaseManager = request.app.state.db
    runner: BenchmarkRunner = request.app.state.benchmark_runner
    runs = await db.list_benchmark_runs(limit=limit, offset=offset)
    active_id = runner.active_run_id
    if active_id is not None:
        live = runner.get_live_progress(active_id)
        if live is not None:
            for run in runs:
                if run["id"] == active_id:
                    run["status"] = live["status"]
                    run["completed_trials"] = live["completed_trials"]
                    run["failed_trials"] = live["failed_trials"]
                    run["total_trials"] = live["total_trials"]
                    break
    return {"runs": runs, "active_run_id": active_id}


@router.post("/benchmarks", status_code=202)
async def create_benchmark(request: Request, payload: BenchmarkCreateRequest) -> dict[str, Any]:
    runner: BenchmarkRunner = request.app.state.benchmark_runner
    try:
        return await runner.start_run(payload)
    except BenchmarkConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except BenchmarkValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/benchmarks/{run_id}")
async def get_benchmark(request: Request, run_id: str) -> dict[str, Any]:
    db: DatabaseManager = request.app.state.db
    runner: BenchmarkRunner = request.app.state.benchmark_runner
    detail = await db.get_benchmark_run(run_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Benchmark run not found")
    live = runner.get_live_progress(run_id)
    if live is not None:
        detail["status"] = live["status"]
        detail["progress"] = live
    return detail


@router.post("/benchmarks/{run_id}/cancel")
async def cancel_benchmark(request: Request, run_id: str) -> dict[str, Any]:
    db: DatabaseManager = request.app.state.db
    runner: BenchmarkRunner = request.app.state.benchmark_runner
    existing = await db.get_benchmark_run(run_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Benchmark run not found")
    cancelled = await runner.cancel_run(run_id)
    if not cancelled:
        raise HTTPException(status_code=409, detail="Benchmark run is not currently active")
    updated = await db.get_benchmark_run(run_id)
    if updated is None:
        raise HTTPException(status_code=404, detail="Benchmark run not found")
    return updated
