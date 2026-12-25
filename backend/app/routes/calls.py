from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request

from app.config import Settings
from app.db import DatabaseManager

router = APIRouter()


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
    agent_name: str | None = Query(default=None),
    model: str | None = Query(default=None),
    task_type: str | None = Query(default=None),
    status: str | None = Query(default=None),
) -> dict[str, list[dict[str, Any]]]:
    db: DatabaseManager = request.app.state.db
    calls = await db.list_calls(
        limit=limit,
        offset=offset,
        agent_name=agent_name,
        model=model,
        task_type=task_type,
        status=status,
    )
    return {"calls": calls}


@router.get("/calls/{call_id}")
async def get_call(request: Request, call_id: str) -> dict[str, Any]:
    db: DatabaseManager = request.app.state.db
    call = await db.get_call(call_id)
    if call is None:
        raise HTTPException(status_code=404, detail="Call not found")
    return call
