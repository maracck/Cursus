from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

ApiType = Literal["openai", "native"]
CallStatus = Literal["ok", "error", "cancelled"]
TpsSource = Literal["engine", "proxy"]


def utc_now_ms() -> int:
    return int(time.time() * 1000)


def new_call_id() -> str:
    return str(uuid.uuid4())


def new_benchmark_run_id() -> str:
    return str(uuid.uuid4())


@dataclass(slots=True)
class InferenceCallRecord:
    id: str = field(default_factory=new_call_id)
    trace_id: str | None = None
    agent_name: str | None = None
    task_type: str | None = None
    model: str = ""
    quantization: str | None = None
    engine: str = "ollama"
    api_type: ApiType = "openai"
    status: CallStatus = "ok"
    error_message: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    load_ms: float | None = None
    is_cold_start: bool | None = None
    ttft_ms: float | None = None
    generation_ms: float | None = None
    tps: float | None = None
    tps_source: TpsSource | None = None
    is_reliable_tps: bool = False
    model_vram_pct: float | None = None
    prompt_text: str | None = None
    response_text: str | None = None
    benchmark_run_id: str | None = None
    benchmark_prompt_id: str | None = None
    started_at: int = field(default_factory=utc_now_ms)
    completed_at: int = field(default_factory=utc_now_ms)

    def to_db_tuple(self) -> tuple[Any, ...]:
        return (
            self.id,
            self.trace_id,
            self.agent_name,
            self.task_type,
            self.model,
            self.quantization,
            self.engine,
            self.api_type,
            self.status,
            self.error_message,
            self.input_tokens,
            self.output_tokens,
            self.load_ms,
            None if self.is_cold_start is None else int(self.is_cold_start),
            self.ttft_ms,
            self.generation_ms,
            self.tps,
            self.tps_source,
            int(self.is_reliable_tps),
            self.model_vram_pct,
            self.prompt_text,
            self.response_text,
            self.benchmark_run_id,
            self.benchmark_prompt_id,
            self.started_at,
            self.completed_at,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "trace_id": self.trace_id,
            "agent_name": self.agent_name,
            "task_type": self.task_type,
            "model": self.model,
            "quantization": self.quantization,
            "engine": self.engine,
            "api_type": self.api_type,
            "status": self.status,
            "error_message": self.error_message,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "load_ms": self.load_ms,
            "is_cold_start": self.is_cold_start,
            "ttft_ms": self.ttft_ms,
            "generation_ms": self.generation_ms,
            "tps": self.tps,
            "tps_source": self.tps_source,
            "is_reliable_tps": self.is_reliable_tps,
            "model_vram_pct": self.model_vram_pct,
            "prompt_text": self.prompt_text,
            "response_text": self.response_text,
            "benchmark_run_id": self.benchmark_run_id,
            "benchmark_prompt_id": self.benchmark_prompt_id,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }


@dataclass(slots=True)
class HardwareSampleRecord:
    gpu_util_pct: float | None = None
    vram_used_mb: float | None = None
    ram_used_mb: float | None = None
    temperature_c: float | None = None
    sampled_at: int = field(default_factory=utc_now_ms)

    def to_db_tuple(self) -> tuple[Any, ...]:
        return (
            self.gpu_util_pct,
            self.vram_used_mb,
            self.ram_used_mb,
            self.temperature_c,
            self.sampled_at,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_util_pct": self.gpu_util_pct,
            "vram_used_mb": self.vram_used_mb,
            "ram_used_mb": self.ram_used_mb,
            "temperature_c": self.temperature_c,
            "sampled_at": self.sampled_at,
        }


@dataclass(slots=True)
class HardwareReading:
    gpu_util_pct: float | None = None
    vram_used_mb: float | None = None
    vram_total_mb: float | None = None
    ram_used_mb: float | None = None
    ram_total_mb: float | None = None
    temperature_c: float | None = None
    gpu_name: str | None = None
    backend: str = "psutil-only"
    sampled_at: int = field(default_factory=utc_now_ms)

    def to_sample_record(self) -> HardwareSampleRecord:
        return HardwareSampleRecord(
            gpu_util_pct=self.gpu_util_pct,
            vram_used_mb=self.vram_used_mb,
            ram_used_mb=self.ram_used_mb,
            temperature_c=self.temperature_c,
            sampled_at=self.sampled_at,
        )

    def to_dict(self, persisted: bool = False) -> dict[str, Any]:
        return {
            "gpu_util_pct": self.gpu_util_pct,
            "vram_used_mb": self.vram_used_mb,
            "vram_total_mb": self.vram_total_mb,
            "ram_used_mb": self.ram_used_mb,
            "ram_total_mb": self.ram_total_mb,
            "temperature_c": self.temperature_c,
            "gpu_name": self.gpu_name,
            "backend": self.backend,
            "sampled_at": self.sampled_at,
            "persisted": persisted,
        }


@dataclass(slots=True)
class BenchmarkPromptRecord:
    id: str
    prompt_set: str
    task_type: str | None
    prompt_text: str

    def to_db_tuple(self) -> tuple[Any, ...]:
        return (
            self.id,
            self.prompt_set,
            self.task_type,
            self.prompt_text,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt_set": self.prompt_set,
            "task_type": self.task_type,
            "prompt_text": self.prompt_text,
        }


@dataclass(slots=True)
class BenchmarkRunRecord:
    id: str
    prompt_set: str
    repetitions: int
    settings: str
    created_at: int = field(default_factory=utc_now_ms)

    def to_db_tuple(self) -> tuple[Any, ...]:
        return (
            self.id,
            self.prompt_set,
            self.repetitions,
            self.settings,
            self.created_at,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt_set": self.prompt_set,
            "repetitions": self.repetitions,
            "settings": self.settings,
            "created_at": self.created_at,
        }
