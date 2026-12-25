from __future__ import annotations

from abc import ABC, abstractmethod

from app.models import InferenceCallRecord


class EngineAdapter(ABC):
    engine_name: str

    @abstractmethod
    async def check_loaded_model(self, model: str) -> tuple[bool | None, float | None]:
        """Return (is_loaded, model_vram_pct). None values indicate lookup unavailable."""

    @abstractmethod
    async def get_quantization(self, model: str) -> str | None:
        """Return the cached or freshly fetched quantization string for a model."""

    @abstractmethod
    async def enrich_record(self, record: InferenceCallRecord) -> InferenceCallRecord:
        """Populate metadata fields (quantization, model_vram_pct) asynchronously."""
