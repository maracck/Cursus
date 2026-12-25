from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any


class LiveEventHub:
    """In-memory active-call registry and bounded SSE broadcast hub."""

    def __init__(self, subscriber_queue_size: int = 200) -> None:
        self._queue_size = subscriber_queue_size
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._active_calls: dict[str, dict[str, Any]] = {}
        self._on_call_started: Callable[[], None] | None = None

    def set_on_call_started(self, callback: Callable[[], None] | None) -> None:
        self._on_call_started = callback

    def has_active_calls(self) -> bool:
        return bool(self._active_calls)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._queue_size)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(queue)

    def publish(self, event: str, data: dict[str, Any]) -> None:
        """Synchronously publish an event to all subscribers.

        If a subscriber queue is full, drops its oldest event so slow UI tabs
        never block proxy streaming or SQLite persistence.
        """
        message = {"event": event, "data": data}
        for queue in tuple(self._subscribers):
            if queue.full():
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                queue.put_nowait(message)
            except asyncio.QueueFull:
                pass

    def mark_call_started(self, call_info: dict[str, Any]) -> None:
        call_id = str(call_info["id"])
        entry = {
            **call_info,
            "ttft_ms": None,
            "elapsed_ms": 0.0,
            "output_chunks": 0,
            "state": "streaming",
        }
        self._active_calls[call_id] = entry
        if self._on_call_started is not None:
            self._on_call_started()
        self.publish("call_started", dict(entry))

    def publish_hardware_sample(self, reading: dict[str, Any]) -> None:
        self.publish("hardware_sample", reading)

    def mark_call_progress(
        self,
        call_id: str,
        *,
        ttft_ms: float | None,
        elapsed_ms: float,
        output_chunks: int,
    ) -> None:
        entry = self._active_calls.get(call_id)
        if entry is None:
            return
        if ttft_ms is not None:
            entry["ttft_ms"] = round(ttft_ms, 2)
        entry["elapsed_ms"] = round(elapsed_ms, 1)
        entry["output_chunks"] = output_chunks
        self.publish(
            "call_progress",
            {
                "id": call_id,
                "ttft_ms": entry["ttft_ms"],
                "elapsed_ms": entry["elapsed_ms"],
                "output_chunks": entry["output_chunks"],
            },
        )

    def mark_call_finished(self, call_id: str) -> None:
        self._active_calls.pop(call_id, None)

    def publish_call_completed(self, call_dict: dict[str, Any]) -> None:
        call_id = call_dict.get("id")
        if isinstance(call_id, str):
            self._active_calls.pop(call_id, None)
        self.publish("call_completed", call_dict)

    def get_active_calls(self) -> list[dict[str, Any]]:
        return sorted(
            (dict(entry) for entry in self._active_calls.values()),
            key=lambda c: c.get("started_at") or 0,
            reverse=True,
        )
