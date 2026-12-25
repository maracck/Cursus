from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.adapters.ollama import OllamaAdapter
from app.db import DatabaseManager
from app.events import LiveEventHub
from app.hardware import HardwarePoller

router = APIRouter()

KEEPALIVE_INTERVAL_S = 5.0


def _format_sse(event: str, data: dict[str, Any]) -> bytes:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n".encode("utf-8")


@router.get("/stream")
async def stream_events(request: Request) -> StreamingResponse:
    events: LiveEventHub = request.app.state.events
    db: DatabaseManager = request.app.state.db
    adapter: OllamaAdapter = request.app.state.adapter
    poller: HardwarePoller = request.app.state.poller

    queue = events.subscribe()

    async def event_generator():
        try:
            system_status, recent_calls, metrics = await asyncio.gather(
                adapter.get_system_status(),
                db.list_calls(limit=50),
                db.get_metrics(),
            )
            snapshot = {
                "system": {
                    **system_status,
                    "hardware": poller.latest_reading_dict(),
                    "poller_active": poller.is_active,
                    "alert_defaults": request.app.state.settings.alert_defaults_dict(),
                },
                "active_calls": events.get_active_calls(),
                "recent_calls": recent_calls,
                "metrics": metrics,
            }
            yield _format_sse("snapshot", snapshot)
            last_status_emit = time.monotonic()

            while True:
                if await request.is_disconnected():
                    break
                remaining = KEEPALIVE_INTERVAL_S - (time.monotonic() - last_status_emit)
                if remaining <= 0:
                    status = await adapter.get_system_status()
                    yield _format_sse(
                        "system_status",
                        {
                            **status,
                            "hardware": poller.latest_reading_dict(),
                            "poller_active": poller.is_active,
                            "alert_defaults": request.app.state.settings.alert_defaults_dict(),
                        },
                    )
                    last_status_emit = time.monotonic()
                    continue
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=max(0.05, remaining))
                    yield _format_sse(str(msg["event"]), msg["data"])
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        break
                    status = await adapter.get_system_status()
                    yield _format_sse(
                        "system_status",
                        {
                            **status,
                            "hardware": poller.latest_reading_dict(),
                            "poller_active": poller.is_active,
                            "alert_defaults": request.app.state.settings.alert_defaults_dict(),
                        },
                    )
                    last_status_emit = time.monotonic()
        except asyncio.CancelledError:
            raise
        finally:
            events.unsubscribe(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
