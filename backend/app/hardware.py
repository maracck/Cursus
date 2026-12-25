from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import psutil

from app.db import DatabaseManager
from app.events import LiveEventHub
from app.models import HardwareReading, utc_now_ms

logger = logging.getLogger(__name__)

_MIB = 1024 * 1024


class HardwareReader(ABC):
    @abstractmethod
    def read(self) -> HardwareReading:
        """Read a single hardware snapshot synchronously (invoked via asyncio.to_thread)."""

    def close(self) -> None:
        """Release any underlying hardware handles."""
        return None


class SystemHardwareReader(HardwareReader):
    """Reads GPU metrics via NVML (nvidia-ml-py) and host RAM via psutil.

    Gracefully falls back to psutil-only mode when NVML or an NVIDIA GPU is unavailable.
    """

    def __init__(self, gpu_index: int = 0, nvml_module: Any | None = None) -> None:
        self._gpu_index = gpu_index
        self._nvml: Any | None = None
        self._handle: Any | None = None
        self._nvml_initialized = False
        self._nvml_available = False
        self._gpu_name: str | None = None
        self._init_nvml(nvml_module)

    def _init_nvml(self, nvml_module: Any | None) -> None:
        try:
            if nvml_module is None:
                import pynvml  # type: ignore[import-untyped]

                nvml_module = pynvml
            self._nvml = nvml_module
            self._nvml.nvmlInit()
            self._nvml_initialized = True
            self._handle = self._nvml.nvmlDeviceGetHandleByIndex(self._gpu_index)
            try:
                raw_name = self._nvml.nvmlDeviceGetName(self._handle)
                if isinstance(raw_name, bytes):
                    self._gpu_name = raw_name.decode("utf-8", errors="replace").strip() or None
                elif isinstance(raw_name, str):
                    self._gpu_name = raw_name.strip() or None
            except Exception as exc:
                logger.debug("NVML GPU name lookup failed: %s", exc)
            self._nvml_available = True
            logger.info(
                "NVML hardware reader initialized (gpu_index=%d, name=%s)",
                self._gpu_index,
                self._gpu_name or "unknown",
            )
        except Exception as exc:
            self._nvml_available = False
            self._handle = None
            if self._nvml_initialized and self._nvml is not None:
                try:
                    self._nvml.nvmlShutdown()
                except Exception:
                    pass
                self._nvml_initialized = False
            logger.info("NVML unavailable; falling back to psutil-only hardware polling (%s)", exc)

    def read(self) -> HardwareReading:
        sampled_at = utc_now_ms()
        ram_used_mb: float | None = None
        ram_total_mb: float | None = None
        try:
            vm = psutil.virtual_memory()
            ram_used_mb = round(float(vm.used) / _MIB, 1)
            ram_total_mb = round(float(vm.total) / _MIB, 1)
        except Exception as exc:
            logger.debug("psutil virtual_memory() failed: %s", exc)

        gpu_util_pct: float | None = None
        vram_used_mb: float | None = None
        vram_total_mb: float | None = None
        temperature_c: float | None = None

        if self._nvml_available and self._nvml is not None and self._handle is not None:
            try:
                util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                gpu_util_pct = round(float(util.gpu), 2)
            except Exception as exc:
                logger.debug("NVML utilization read failed: %s", exc)

            try:
                mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                vram_used_mb = round(float(mem.used) / _MIB, 1)
                vram_total_mb = round(float(mem.total) / _MIB, 1)
            except Exception as exc:
                logger.debug("NVML memory info read failed: %s", exc)

            try:
                temp_sensor = getattr(self._nvml, "NVML_TEMPERATURE_GPU", 0)
                temp = self._nvml.nvmlDeviceGetTemperature(self._handle, temp_sensor)
                temperature_c = round(float(temp), 2)
            except Exception as exc:
                logger.debug("NVML temperature read failed: %s", exc)

        return HardwareReading(
            gpu_util_pct=gpu_util_pct,
            vram_used_mb=vram_used_mb,
            vram_total_mb=vram_total_mb,
            ram_used_mb=ram_used_mb,
            ram_total_mb=ram_total_mb,
            temperature_c=temperature_c,
            gpu_name=self._gpu_name if self._nvml_available else None,
            backend="nvml" if self._nvml_available else "psutil-only",
            sampled_at=sampled_at,
        )

    def close(self) -> None:
        if self._nvml_initialized and self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception as exc:
                logger.debug("NVML shutdown failed: %s", exc)
            finally:
                self._nvml_initialized = False
                self._nvml_available = False
                self._handle = None


class HardwarePoller:
    """Background hardware sampler.

    Polls faster and persists samples to SQLite while calls are active; polls slower
    without writing DB rows when idle so live UI gauges stay fresh with minimal overhead.
    """

    def __init__(
        self,
        *,
        reader: HardwareReader,
        db: DatabaseManager,
        events: LiveEventHub,
        active_interval_ms: int = 500,
        idle_interval_ms: int = 2000,
        enabled: bool = True,
    ) -> None:
        self._reader = reader
        self._db = db
        self._events = events
        self._active_interval_s = max(0.05, active_interval_ms / 1000.0)
        self._idle_interval_s = max(0.1, idle_interval_ms / 1000.0)
        self._enabled = enabled

        self._latest: HardwareReading | None = None
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._wake_event: asyncio.Event | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def is_active(self) -> bool:
        return self._enabled and self._task is not None and not self._task.done()

    @property
    def latest_reading(self) -> HardwareReading | None:
        return self._latest

    def latest_reading_dict(self) -> dict[str, Any] | None:
        if self._latest is None:
            return None
        return self._latest.to_dict(persisted=False)

    def notify_call_started(self) -> None:
        """Wake the poller immediately when an inference call starts."""
        if not self._enabled or self._wake_event is None or self._loop is None:
            return
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self._loop:
            self._wake_event.set()
        else:
            self._loop.call_soon_threadsafe(self._wake_event.set)

    async def start(self) -> None:
        if not self._enabled or self._task is not None:
            return
        self._loop = asyncio.get_running_loop()
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        try:
            self._latest = await asyncio.to_thread(self._reader.read)
        except Exception:
            logger.exception("Initial hardware read failed")
        self._task = asyncio.create_task(self._poll_loop(), name="hardware-poller-loop")

    async def _poll_loop(self) -> None:
        assert self._stop_event is not None
        assert self._wake_event is not None
        last_persisted_monotonic = 0.0
        min_burst_gap_s = min(0.1, self._active_interval_s / 2.0)

        while not self._stop_event.is_set():
            interval_s = (
                self._active_interval_s if self._events.has_active_calls() else self._idle_interval_s
            )
            woken_early = False
            try:
                await asyncio.wait_for(self._wake_event.wait(), timeout=interval_s)
                woken_early = True
            except asyncio.TimeoutError:
                pass
            except asyncio.CancelledError:
                raise

            if self._stop_event.is_set():
                break

            if woken_early:
                self._wake_event.clear()
                if self._stop_event.is_set():
                    break
                if not self._events.has_active_calls():
                    continue
                if (time.monotonic() - last_persisted_monotonic) < min_burst_gap_s:
                    continue

            try:
                was_active = self._events.has_active_calls()
                reading = await asyncio.to_thread(self._reader.read)
                self._latest = reading
                persisted = was_active or self._events.has_active_calls()
                if persisted:
                    self._db.enqueue_hardware_sample(reading.to_sample_record())
                    last_persisted_monotonic = time.monotonic()
                self._events.publish_hardware_sample(reading.to_dict(persisted=persisted))
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Hardware polling tick failed")

    async def stop(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        if self._wake_event is not None:
            self._wake_event.set()
        if self._task is not None:
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        await asyncio.to_thread(self._reader.close)
        self._stop_event = None
        self._wake_event = None
        self._loop = None
