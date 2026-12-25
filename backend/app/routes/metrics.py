from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query, Request

from app.adapters.ollama import OllamaAdapter
from app.db import DatabaseManager
from app.hardware import HardwarePoller

router = APIRouter()


@router.get("/metrics")
async def get_metrics(
    request: Request,
    include_unreliable: bool = Query(default=False),
    timeline_limit: int = Query(default=60, ge=5, le=500),
    hardware_limit: int = Query(default=300, ge=10, le=2000),
) -> dict[str, Any]:
    db: DatabaseManager = request.app.state.db
    return await db.get_metrics(
        include_unreliable=include_unreliable,
        timeline_limit=timeline_limit,
        hardware_limit=hardware_limit,
    )


@router.get("/system/hardware")
async def get_system_hardware(request: Request) -> dict[str, Any]:
    adapter: OllamaAdapter = request.app.state.adapter
    poller: HardwarePoller = request.app.state.poller
    status = await adapter.get_system_status()
    return {
        **status,
        "hardware": poller.latest_reading_dict(),
        "poller_active": poller.is_active,
        "alert_defaults": request.app.state.settings.alert_defaults_dict(),
    }
