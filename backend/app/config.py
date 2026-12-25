from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes"}


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    return float(value.strip())


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    return int(value.strip())


@dataclass(slots=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8787
    ollama_base_url: str = "http://127.0.0.1:11434"
    db_path: Path = field(default_factory=lambda: BACKEND_DIR / "data" / "monitor.db")
    store_prompts: bool = False
    cold_start_threshold_ms: float = 500.0
    upstream_timeout_s: float = 300.0
    metadata_timeout_s: float = 1.5
    hardware_polling_enabled: bool = True
    hardware_poll_interval_ms: int = 500
    hardware_idle_poll_interval_ms: int = 2000
    hardware_gpu_index: int = 0

    def __post_init__(self) -> None:
        self.ollama_base_url = self.ollama_base_url.rstrip("/")
        self.db_path = Path(self.db_path)
        self.hardware_poll_interval_ms = max(50, self.hardware_poll_interval_ms)
        self.hardware_idle_poll_interval_ms = max(100, self.hardware_idle_poll_interval_ms)
        self.hardware_gpu_index = max(0, self.hardware_gpu_index)


def load_settings() -> Settings:
    raw_db_path = os.getenv("MONITOR_DB_PATH")
    db_path = Path(raw_db_path) if raw_db_path else BACKEND_DIR / "data" / "monitor.db"
    return Settings(
        host=os.getenv("MONITOR_HOST", "127.0.0.1").strip() or "127.0.0.1",
        port=_parse_int(os.getenv("MONITOR_PORT"), 8787),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        db_path=db_path,
        store_prompts=_parse_bool(os.getenv("STORE_PROMPTS"), default=False),
        cold_start_threshold_ms=_parse_float(os.getenv("COLD_START_THRESHOLD_MS"), 500.0),
        upstream_timeout_s=_parse_float(os.getenv("UPSTREAM_TIMEOUT_S"), 300.0),
        metadata_timeout_s=_parse_float(os.getenv("METADATA_TIMEOUT_S"), 1.5),
        hardware_polling_enabled=_parse_bool(os.getenv("HARDWARE_POLLING_ENABLED"), default=True),
        hardware_poll_interval_ms=_parse_int(os.getenv("HARDWARE_POLL_INTERVAL_MS"), 500),
        hardware_idle_poll_interval_ms=_parse_int(os.getenv("HARDWARE_IDLE_POLL_INTERVAL_MS"), 2000),
        hardware_gpu_index=_parse_int(os.getenv("HARDWARE_GPU_INDEX"), 0),
    )
