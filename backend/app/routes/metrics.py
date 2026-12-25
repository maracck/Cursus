from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from app.adapters.ollama import OllamaAdapter
from app.db import DatabaseManager

router = APIRouter()


@router.get("/metrics")
async def get_metrics(
    request: Request,
    include_unreliable: bool = Query(default=False),
    timeline_limit: int = Query(default=60, ge=5, le=500),
) -> dict[str, Any]:
    db: DatabaseManager = request.app.state.db
    return await db.get_metrics(
        include_unreliable=include_unreliable,
        timeline_limit=timeline_limit,
    )


@router.get("/system/hardware")
async def get_system_hardware(request: Request) -> dict[str, Any]:
    adapter: OllamaAdapter = request.app.state.adapter
    status = await adapter.get_system_status()
    return {
        **status,
        "hardware": None,
        "poller_active": False,
    }
