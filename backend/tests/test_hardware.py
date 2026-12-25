from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx

from app.db import DatabaseManager
from app.hardware import SystemHardwareReader
from app.models import HardwareSampleRecord, InferenceCallRecord, utc_now_ms
from app.routes import stream as stream_route


class _FakeNvml:
    NVML_TEMPERATURE_GPU = 0

    def __init__(self, *, fail_init: bool = False, fail_temp: bool = False) -> None:
        self.fail_init = fail_init
        self.fail_temp = fail_temp
        self.initialized = False
        self.shutdown_called = False

    def nvmlInit(self) -> None:
        if self.fail_init:
            raise RuntimeError("No NVIDIA driver")
        self.initialized = True

    def nvmlDeviceGetHandleByIndex(self, index: int) -> object:
        assert index == 0
        return object()

    def nvmlDeviceGetName(self, handle: object) -> bytes:
        return b"NVIDIA GeForce RTX 2050"

    def nvmlDeviceGetUtilizationRates(self, handle: object) -> SimpleNamespace:
        return SimpleNamespace(gpu=74)

    def nvmlDeviceGetMemoryInfo(self, handle: object) -> SimpleNamespace:
        return SimpleNamespace(used=2048 * 1024 * 1024, total=4096 * 1024 * 1024)

    def nvmlDeviceGetTemperature(self, handle: object, sensor: int) -> int:
        assert sensor == self.NVML_TEMPERATURE_GPU
        if self.fail_temp:
            raise RuntimeError("Temperature sensor unavailable")
        return 66

    def nvmlShutdown(self) -> None:
        self.shutdown_called = True
        self.initialized = False


def test_system_hardware_reader_with_mock_nvml() -> None:
    fake = _FakeNvml()
    reader = SystemHardwareReader(gpu_index=0, nvml_module=fake)
    try:
        reading = reader.read()
        assert reading.backend == "nvml"
        assert reading.gpu_name == "NVIDIA GeForce RTX 2050"
        assert reading.gpu_util_pct == 74.0
        assert reading.vram_used_mb == 2048.0
        assert reading.vram_total_mb == 4096.0
        assert reading.temperature_c == 66.0
        assert reading.ram_used_mb is not None and reading.ram_used_mb > 0
        assert reading.ram_total_mb is not None and reading.ram_total_mb > 0
    finally:
        reader.close()
    assert fake.shutdown_called is True


def test_system_hardware_reader_fallback_without_gpu() -> None:
    fake = _FakeNvml(fail_init=True)
    reader = SystemHardwareReader(gpu_index=0, nvml_module=fake)
    try:
        reading = reader.read()
        assert reading.backend == "psutil-only"
        assert reading.gpu_name is None
        assert reading.gpu_util_pct is None
        assert reading.vram_used_mb is None
        assert reading.vram_total_mb is None
        assert reading.temperature_c is None
        assert reading.ram_used_mb is not None and reading.ram_used_mb > 0
        assert reading.ram_total_mb is not None and reading.ram_total_mb > 0
    finally:
        reader.close()


def test_system_hardware_reader_partial_sensor_failure() -> None:
    fake = _FakeNvml(fail_temp=True)
    reader = SystemHardwareReader(gpu_index=0, nvml_module=fake)
    try:
        reading = reader.read()
        assert reading.backend == "nvml"
        assert reading.gpu_util_pct == 74.0
        assert reading.vram_used_mb == 2048.0
        assert reading.vram_total_mb == 4096.0
        assert reading.temperature_c is None
    finally:
        reader.close()


async def test_poller_samples_during_active_calls_and_matches_call_detail(mock_env_factory) -> None:
    env = mock_env_factory(hardware_poll_interval_ms=60, hardware_idle_poll_interval_ms=2000)
    db: DatabaseManager = env.proxy_app.state.db

    # Idle period must not persist rows into hardware_samples.
    await asyncio.sleep(0.15)
    assert await db.list_hardware_samples(limit=50) == []

    # Active call wakes the poller and records samples during the stream.
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            f"{env.proxy_url}/v1/chat/completions",
            headers={"X-Agent-Name": "hw-test", "X-Task-Type": "check"},
            json={"model": "llama3.2:3b", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200

    await env.flush_db()

    async with httpx.AsyncClient(timeout=5.0) as client:
        calls_resp = await client.get(f"{env.proxy_url}/calls")
        assert calls_resp.status_code == 200
        calls = calls_resp.json()["calls"]
        assert len(calls) == 1
        call = calls[0]
        assert call["hardware_summary"]["sample_count"] >= 1
        assert call["hardware_summary"]["avg_gpu_util_pct"] == 62.5
        assert call["hardware_summary"]["max_vram_used_mb"] == 2450.0

        detail_resp = await client.get(f"{env.proxy_url}/calls/{call['id']}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        samples = detail["hardware_samples"]
        assert len(samples) >= 1
        assert all(detail["started_at"] <= s["sampled_at"] <= detail["completed_at"] for s in samples)
        assert detail["hardware_summary"]["sample_count"] == len(samples)

        metrics_resp = await client.get(f"{env.proxy_url}/metrics")
        assert metrics_resp.status_code == 200
        metrics = metrics_resp.json()
        assert len(metrics["hardware_samples"]) >= 1
        assert len(metrics["timeline"]) == 1
        assert metrics["timeline"][0]["hardware_sample_count"] >= 1
        assert metrics["timeline"][0]["avg_gpu_util_pct"] == 62.5
        assert metrics["timeline"][0]["max_vram_used_mb"] == 2450.0


async def test_call_without_hardware_samples_returns_empty_and_null_summary(mock_env_factory) -> None:
    env = mock_env_factory(hardware_polling_enabled=False)

    async with httpx.AsyncClient(timeout=5.0) as client:
        sys_resp = await client.get(f"{env.proxy_url}/system/hardware")
        assert sys_resp.status_code == 200
        assert sys_resp.json()["poller_active"] is False
        assert sys_resp.json()["hardware"] is None

        chat_resp = await client.post(
            f"{env.proxy_url}/api/chat",
            json={"model": "llama3.2:3b", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert chat_resp.status_code == 200

    await env.flush_db()

    async with httpx.AsyncClient(timeout=5.0) as client:
        calls = (await client.get(f"{env.proxy_url}/calls")).json()["calls"]
        assert len(calls) == 1
        detail = (await client.get(f"{env.proxy_url}/calls/{calls[0]['id']}")).json()
        assert detail["hardware_samples"] == []
        summary = detail["hardware_summary"]
        assert summary["sample_count"] == 0
        assert summary["avg_gpu_util_pct"] is None
        assert summary["max_vram_used_mb"] is None
        assert summary["avg_ram_used_mb"] is None
        assert summary["avg_temperature_c"] is None


async def test_overlapping_calls_match_shared_machine_load_samples(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "overlap.db")
    await db.start()
    try:
        base = utc_now_ms()
        c1 = InferenceCallRecord(
            id="call-1",
            model="qwen3:1.7b",
            api_type="native",
            status="ok",
            started_at=base + 1000,
            completed_at=base + 2000,
        )
        c2 = InferenceCallRecord(
            id="call-2",
            model="qwen3:4b",
            api_type="native",
            status="ok",
            started_at=base + 1500,
            completed_at=base + 2500,
        )
        samples = [
            HardwareSampleRecord(
                gpu_util_pct=10.0,
                vram_used_mb=900.0,
                ram_used_mb=8000.0,
                temperature_c=50.0,
                sampled_at=base + 999,
            ),
            HardwareSampleRecord(
                gpu_util_pct=40.0,
                vram_used_mb=1800.0,
                ram_used_mb=8500.0,
                temperature_c=55.0,
                sampled_at=base + 1000,
            ),
            HardwareSampleRecord(
                gpu_util_pct=80.0,
                vram_used_mb=3200.0,
                ram_used_mb=9000.0,
                temperature_c=65.0,
                sampled_at=base + 1750,
            ),
            HardwareSampleRecord(
                gpu_util_pct=60.0,
                vram_used_mb=3000.0,
                ram_used_mb=8800.0,
                temperature_c=62.0,
                sampled_at=base + 2000,
            ),
            HardwareSampleRecord(
                gpu_util_pct=30.0,
                vram_used_mb=2200.0,
                ram_used_mb=8400.0,
                temperature_c=58.0,
                sampled_at=base + 2500,
            ),
            HardwareSampleRecord(
                gpu_util_pct=5.0,
                vram_used_mb=900.0,
                ram_used_mb=8000.0,
                temperature_c=49.0,
                sampled_at=base + 2501,
            ),
        ]
        db.enqueue_inference_call(c1)
        db.enqueue_inference_call(c2)
        for sample in samples:
            db.enqueue_hardware_sample(sample)
        await db.flush()

        d1 = await db.get_call("call-1")
        d2 = await db.get_call("call-2")
        assert d1 is not None and d2 is not None

        # Inclusive boundary check: sampled_at == started_at and sampled_at == completed_at
        assert [s["sampled_at"] for s in d1["hardware_samples"]] == [
            base + 1000,
            base + 1750,
            base + 2000,
        ]
        assert [s["sampled_at"] for s in d2["hardware_samples"]] == [
            base + 1750,
            base + 2000,
            base + 2500,
        ]
        # Shared machine load sample at base+1750 and base+2000 appears in both
        assert d1["hardware_summary"]["max_gpu_util_pct"] == 80.0
        assert d2["hardware_summary"]["max_gpu_util_pct"] == 80.0
        assert d1["hardware_summary"]["avg_gpu_util_pct"] == 60.0
    finally:
        await db.stop()


async def test_sse_stream_emits_hardware_samples_and_periodic_system_status(
    mock_env_factory, monkeypatch
) -> None:
    monkeypatch.setattr(stream_route, "KEEPALIVE_INTERVAL_S", 0.35)
    env = mock_env_factory(hardware_poll_interval_ms=60, hardware_idle_poll_interval_ms=120)

    collected: list[tuple[str, dict]] = []

    async def listen_sse() -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            async with client.stream("GET", f"{env.proxy_url}/stream") as resp:
                assert resp.status_code == 200
                current_event: str | None = None
                data_lines: list[str] = []
                saw_hw = False
                saw_status = False
                async for line in resp.aiter_lines():
                    if line == "":
                        if current_event is not None and data_lines:
                            payload = json.loads("\n".join(data_lines))
                            collected.append((current_event, payload))
                            if current_event == "hardware_sample":
                                saw_hw = True
                            elif current_event == "system_status":
                                saw_status = True
                            if saw_hw and saw_status:
                                return
                        current_event = None
                        data_lines = []
                    elif line.startswith("event:"):
                        current_event = line[6:].strip()
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))

    await asyncio.wait_for(listen_sse(), timeout=4.0)

    assert collected[0][0] == "snapshot"
    snapshot = collected[0][1]
    assert snapshot["system"]["poller_active"] is True
    assert snapshot["system"]["hardware"]["gpu_util_pct"] == 62.5

    event_names = [name for name, _ in collected]
    assert "hardware_sample" in event_names
    assert "system_status" in event_names

    status_payload = next(p for name, p in collected if name == "system_status")
    assert status_payload["poller_active"] is True
    assert status_payload["hardware"] is not None
