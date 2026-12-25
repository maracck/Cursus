from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx

from app.adapters.base import EngineAdapter
from app.models import CallStatus, InferenceCallRecord

logger = logging.getLogger(__name__)

MIN_RELIABLE_TOKENS = 15
MIN_RELIABLE_GENERATION_MS = 150.0


def _is_non_empty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return len(value) > 0
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return bool(value)


def _model_matches(entry: dict[str, Any], target_model: str) -> bool:
    if not target_model:
        return False
    candidates = {target_model}
    if ":" not in target_model:
        candidates.add(f"{target_model}:latest")
    for key in ("name", "model"):
        value = entry.get(key)
        if isinstance(value, str) and value in candidates:
            return True
    return False


def compute_model_vram_pct(entry: dict[str, Any]) -> float | None:
    size = entry.get("size")
    size_vram = entry.get("size_vram")
    if isinstance(size, (int, float)) and size > 0 and isinstance(size_vram, (int, float)):
        return round((float(size_vram) / float(size)) * 100.0, 2)
    return None


def prepare_openai_request_body(body: dict[str, Any]) -> tuple[dict[str, Any], bool, bool]:
    """Return (outbound_body, is_streaming, injected_usage)."""
    is_streaming = bool(body.get("stream", False))
    if not is_streaming:
        return body, False, False

    raw_opts = body.get("stream_options")
    if isinstance(raw_opts, dict) and raw_opts.get("include_usage"):
        return body, True, False

    outbound = dict(body)
    new_opts = dict(raw_opts) if isinstance(raw_opts, dict) else {}
    new_opts["include_usage"] = True
    outbound["stream_options"] = new_opts
    return outbound, True, True


def serialize_messages_for_storage(body: dict[str, Any]) -> str | None:
    messages = body.get("messages")
    if messages is None:
        return None
    try:
        return json.dumps(messages, ensure_ascii=False)
    except (TypeError, ValueError):
        return None


def _split_sse_event(buf: bytearray) -> tuple[bytes, bytes] | None:
    idx_crlf = buf.find(b"\r\n\r\n")
    idx_lf = buf.find(b"\n\n")
    if idx_crlf == -1 and idx_lf == -1:
        return None
    if idx_crlf != -1 and (idx_lf == -1 or idx_crlf < idx_lf):
        delim_end = idx_crlf + 4
        event_body = bytes(buf[:idx_crlf])
        delim = b"\r\n\r\n"
    else:
        delim_end = idx_lf + 2
        event_body = bytes(buf[:idx_lf])
        delim = b"\n\n"
    del buf[:delim_end]
    return event_body, delim


def _delta_has_output(delta: dict[str, Any]) -> bool:
    return any(
        _is_non_empty(delta.get(k))
        for k in ("reasoning", "reasoning_content", "content", "tool_calls")
    )


class OpenAIStreamParser:
    """Parses OpenAI SSE chunks, measures timings, and strips injected usage chunks."""

    def __init__(self, injected_usage: bool, capture_response: bool = False) -> None:
        self.injected_usage = injected_usage
        self.capture_response = capture_response
        self._buffer = bytearray()

        self.t_first_token: float | None = None
        self.t_end: float | None = None
        self.input_tokens: int | None = None
        self.output_tokens: int | None = None
        self.saw_done: bool = False
        self.saw_finish_reason: bool = False
        self.saw_text_output: bool = False
        self.saw_tool_calls: bool = False
        self.stream_error: str | None = None
        self._response_parts: list[str] = []

    def feed(self, chunk: bytes) -> list[bytes]:
        self._buffer.extend(chunk)
        out: list[bytes] = []
        while True:
            split = _split_sse_event(self._buffer)
            if split is None:
                break
            event_body, delim = split
            emitted = self._process_event(event_body, delim)
            if emitted is not None:
                out.append(emitted)
        return out

    def finish(self) -> list[bytes]:
        if not self._buffer:
            return []
        trailing = bytes(self._buffer)
        self._buffer.clear()
        emitted = self._process_event(trailing, b"")
        return [emitted] if emitted is not None else []

    def _process_event(self, event_body: bytes, delim: bytes) -> bytes | None:
        raw_event = event_body + delim
        if not event_body.strip():
            return raw_event

        data_lines: list[str] = []
        for line in event_body.splitlines():
            if line.startswith(b"data:"):
                data_lines.append(line[5:].lstrip(b" ").decode("utf-8", errors="replace"))

        if not data_lines:
            return raw_event

        data_str = "\n".join(data_lines).strip()
        if data_str == "[DONE]":
            self.saw_done = True
            if self.t_end is None:
                self.t_end = time.perf_counter()
            return raw_event

        try:
            payload = json.loads(data_str)
        except json.JSONDecodeError:
            return raw_event

        if not isinstance(payload, dict):
            return raw_event

        if payload.get("error") is not None:
            self.stream_error = str(payload["error"])
            return raw_event

        usage = payload.get("usage")
        has_usage = isinstance(usage, dict)
        if has_usage:
            if usage.get("prompt_tokens") is not None:
                self.input_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                self.output_tokens = int(usage["completion_tokens"])

        choices = payload.get("choices")
        choices_list = choices if isinstance(choices, list) else []
        any_meaningful_choice = False

        for choice in choices_list:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason") is not None:
                self.saw_finish_reason = True
                any_meaningful_choice = True
            delta = choice.get("delta")
            if isinstance(delta, dict) and _delta_has_output(delta):
                any_meaningful_choice = True
                if self.t_first_token is None:
                    self.t_first_token = time.perf_counter()
                self.t_end = time.perf_counter()
                for key in ("reasoning", "reasoning_content", "content"):
                    val = delta.get(key)
                    if isinstance(val, str) and val:
                        self.saw_text_output = True
                        if self.capture_response:
                            self._response_parts.append(val)
                if _is_non_empty(delta.get("tool_calls")):
                    self.saw_tool_calls = True

        if self.injected_usage and has_usage:
            if not any_meaningful_choice:
                return None
            stripped = {k: v for k, v in payload.items() if k != "usage"}
            return b"data: " + json.dumps(stripped, ensure_ascii=False).encode("utf-8") + delim

        return raw_event

    @property
    def response_text(self) -> str | None:
        if not self.capture_response:
            return None
        return "".join(self._response_parts) if self._response_parts else None

    def finalize_metrics(
        self,
        *,
        t_start: float,
        status: CallStatus,
        error_message: str | None,
    ) -> dict[str, Any]:
        if self.stream_error and status == "ok":
            status = "error"
            error_message = self.stream_error
        elif status == "ok" and not self.saw_done and not self.saw_finish_reason:
            status = "error"
            error_message = "Upstream stream ended unexpectedly"

        ttft_ms: float | None = None
        if self.t_first_token is not None:
            ttft_ms = (self.t_first_token - t_start) * 1000.0

        generation_ms: float | None = None
        if self.t_first_token is not None and self.t_end is not None and self.t_end > self.t_first_token:
            generation_ms = (self.t_end - self.t_first_token) * 1000.0

        tps: float | None = None
        tps_source: str | None = None
        if (
            status == "ok"
            and self.output_tokens is not None
            and generation_ms is not None
            and generation_ms > 0
        ):
            tps = self.output_tokens / (generation_ms / 1000.0)
            tps_source = "proxy"

        is_tool_call_only = self.saw_tool_calls and not self.saw_text_output
        is_reliable_tps = bool(
            status == "ok"
            and tps is not None
            and not is_tool_call_only
            and self.output_tokens is not None
            and self.output_tokens >= MIN_RELIABLE_TOKENS
            and generation_ms is not None
            and generation_ms >= MIN_RELIABLE_GENERATION_MS
        )

        return {
            "status": status,
            "error_message": error_message,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "load_ms": None,
            "ttft_ms": ttft_ms,
            "generation_ms": generation_ms,
            "tps": tps,
            "tps_source": tps_source,
            "is_reliable_tps": is_reliable_tps,
            "response_text": self.response_text,
        }


def parse_openai_non_streaming(
    raw_body: bytes,
    capture_response: bool = False,
) -> dict[str, Any]:
    input_tokens: int | None = None
    output_tokens: int | None = None
    response_text: str | None = None
    status: CallStatus = "ok"
    error_message: str | None = None

    try:
        payload = json.loads(raw_body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return {
            "status": "error",
            "error_message": f"Invalid JSON response: {exc}",
            "input_tokens": None,
            "output_tokens": None,
            "load_ms": None,
            "ttft_ms": None,
            "generation_ms": None,
            "tps": None,
            "tps_source": None,
            "is_reliable_tps": False,
            "response_text": None,
        }

    if isinstance(payload, dict):
        if payload.get("error") is not None:
            status = "error"
            error_message = str(payload["error"])
        usage = payload.get("usage")
        if isinstance(usage, dict):
            if usage.get("prompt_tokens") is not None:
                input_tokens = int(usage["prompt_tokens"])
            if usage.get("completion_tokens") is not None:
                output_tokens = int(usage["completion_tokens"])
        if capture_response:
            choices = payload.get("choices")
            if isinstance(choices, list) and choices:
                msg = choices[0].get("message") if isinstance(choices[0], dict) else None
                if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                    response_text = msg["content"]

    return {
        "status": status,
        "error_message": error_message,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "load_ms": None,
        "ttft_ms": None,
        "generation_ms": None,
        "tps": None,
        "tps_source": None,
        "is_reliable_tps": False,
        "response_text": response_text,
    }


def _finalize_native_metrics(
    *,
    is_streaming: bool,
    t_start: float,
    t_first_token: float | None,
    t_end: float | None,
    saw_done: bool,
    stream_error: str | None,
    load_duration_ns: int | float | None,
    prompt_eval_count: int | None,
    eval_count: int | None,
    eval_duration_ns: int | float | None,
    cold_start_threshold_ms: float,
    status: CallStatus,
    error_message: str | None,
    response_text: str | None,
) -> dict[str, Any]:
    if stream_error and status == "ok":
        status = "error"
        error_message = stream_error
    elif is_streaming and status == "ok" and not saw_done:
        status = "error"
        error_message = "Upstream stream ended before done=true"

    load_ms: float | None = None
    is_cold_start: bool | None = None
    if load_duration_ns is not None:
        load_ms = float(load_duration_ns) / 1_000_000.0
        is_cold_start = load_ms >= cold_start_threshold_ms

    ttft_ms: float | None = None
    if is_streaming and t_first_token is not None:
        ttft_ms = (t_first_token - t_start) * 1000.0

    generation_ms: float | None = None
    if eval_duration_ns is not None and eval_duration_ns > 0:
        generation_ms = float(eval_duration_ns) / 1_000_000.0
    elif is_streaming and t_first_token is not None and t_end is not None and t_end > t_first_token:
        generation_ms = (t_end - t_first_token) * 1000.0

    tps: float | None = None
    tps_source: str | None = None
    if status == "ok" and eval_count is not None and eval_duration_ns is not None and eval_duration_ns > 0:
        tps = float(eval_count) / (float(eval_duration_ns) / 1_000_000_000.0)
        tps_source = "engine"

    is_reliable_tps = bool(
        status == "ok"
        and tps is not None
        and eval_count is not None
        and eval_count >= MIN_RELIABLE_TOKENS
        and generation_ms is not None
        and generation_ms >= MIN_RELIABLE_GENERATION_MS
    )

    return {
        "status": status,
        "error_message": error_message,
        "input_tokens": prompt_eval_count,
        "output_tokens": eval_count,
        "load_ms": load_ms,
        "is_cold_start": is_cold_start,
        "ttft_ms": ttft_ms,
        "generation_ms": generation_ms,
        "tps": tps,
        "tps_source": tps_source,
        "is_reliable_tps": is_reliable_tps,
        "response_text": response_text,
    }


class OllamaNativeStreamParser:
    """Parses native Ollama /api/chat newline-delimited JSON streams."""

    def __init__(self, capture_response: bool = False) -> None:
        self.capture_response = capture_response
        self._buffer = bytearray()

        self.t_first_token: float | None = None
        self.t_end: float | None = None
        self.saw_done: bool = False
        self.stream_error: str | None = None
        self.load_duration_ns: int | float | None = None
        self.prompt_eval_count: int | None = None
        self.eval_count: int | None = None
        self.eval_duration_ns: int | float | None = None
        self._response_parts: list[str] = []

    def feed(self, chunk: bytes) -> list[bytes]:
        self._buffer.extend(chunk)
        out: list[bytes] = []
        while True:
            idx = self._buffer.find(b"\n")
            if idx == -1:
                break
            raw_line = bytes(self._buffer[: idx + 1])
            del self._buffer[: idx + 1]
            self._process_line(raw_line)
            out.append(raw_line)
        return out

    def finish(self) -> list[bytes]:
        if not self._buffer:
            return []
        trailing = bytes(self._buffer)
        self._buffer.clear()
        self._process_line(trailing)
        return [trailing]

    def _process_line(self, raw_line: bytes) -> None:
        stripped = raw_line.strip()
        if not stripped:
            return
        try:
            payload = json.loads(stripped.decode("utf-8", errors="replace"))
        except json.JSONDecodeError:
            return
        if not isinstance(payload, dict):
            return

        if payload.get("error") is not None:
            self.stream_error = str(payload["error"])

        msg = payload.get("message")
        if isinstance(msg, dict):
            has_output = any(
                _is_non_empty(msg.get(k)) for k in ("thinking", "content", "tool_calls")
            )
            if has_output and self.t_first_token is None:
                self.t_first_token = time.perf_counter()
            if self.capture_response:
                for key in ("thinking", "content"):
                    val = msg.get(key)
                    if isinstance(val, str) and val:
                        self._response_parts.append(val)

        if payload.get("done") is True:
            self.saw_done = True
            self.t_end = time.perf_counter()
            if payload.get("load_duration") is not None:
                self.load_duration_ns = payload["load_duration"]
            if payload.get("prompt_eval_count") is not None:
                self.prompt_eval_count = int(payload["prompt_eval_count"])
            if payload.get("eval_count") is not None:
                self.eval_count = int(payload["eval_count"])
            if payload.get("eval_duration") is not None:
                self.eval_duration_ns = payload["eval_duration"]

    @property
    def response_text(self) -> str | None:
        if not self.capture_response:
            return None
        return "".join(self._response_parts) if self._response_parts else None

    def finalize_metrics(
        self,
        *,
        t_start: float,
        cold_start_threshold_ms: float,
        status: CallStatus,
        error_message: str | None,
    ) -> dict[str, Any]:
        return _finalize_native_metrics(
            is_streaming=True,
            t_start=t_start,
            t_first_token=self.t_first_token,
            t_end=self.t_end,
            saw_done=self.saw_done,
            stream_error=self.stream_error,
            load_duration_ns=self.load_duration_ns,
            prompt_eval_count=self.prompt_eval_count,
            eval_count=self.eval_count,
            eval_duration_ns=self.eval_duration_ns,
            cold_start_threshold_ms=cold_start_threshold_ms,
            status=status,
            error_message=error_message,
            response_text=self.response_text,
        )


def parse_ollama_native_non_streaming(
    raw_body: bytes,
    *,
    cold_start_threshold_ms: float,
    capture_response: bool = False,
) -> dict[str, Any]:
    try:
        payload = json.loads(raw_body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        return {
            "status": "error",
            "error_message": f"Invalid JSON response: {exc}",
            "input_tokens": None,
            "output_tokens": None,
            "load_ms": None,
            "is_cold_start": None,
            "ttft_ms": None,
            "generation_ms": None,
            "tps": None,
            "tps_source": None,
            "is_reliable_tps": False,
            "response_text": None,
        }

    if not isinstance(payload, dict):
        return {
            "status": "error",
            "error_message": "Unexpected non-object JSON response",
            "input_tokens": None,
            "output_tokens": None,
            "load_ms": None,
            "is_cold_start": None,
            "ttft_ms": None,
            "generation_ms": None,
            "tps": None,
            "tps_source": None,
            "is_reliable_tps": False,
            "response_text": None,
        }

    response_text: str | None = None
    if capture_response:
        msg = payload.get("message")
        if isinstance(msg, dict):
            parts = [
                msg[k]
                for k in ("thinking", "content")
                if isinstance(msg.get(k), str) and msg[k]
            ]
            response_text = "".join(parts) if parts else None

    return _finalize_native_metrics(
        is_streaming=False,
        t_start=0.0,
        t_first_token=None,
        t_end=None,
        saw_done=bool(payload.get("done", False)),
        stream_error=str(payload["error"]) if payload.get("error") is not None else None,
        load_duration_ns=payload.get("load_duration"),
        prompt_eval_count=(
            int(payload["prompt_eval_count"])
            if payload.get("prompt_eval_count") is not None
            else None
        ),
        eval_count=int(payload["eval_count"]) if payload.get("eval_count") is not None else None,
        eval_duration_ns=payload.get("eval_duration"),
        cold_start_threshold_ms=cold_start_threshold_ms,
        status="ok",
        error_message=None,
        response_text=response_text,
    )


class OllamaAdapter(EngineAdapter):
    engine_name = "ollama"

    def __init__(
        self,
        base_url: str,
        http_client: httpx.AsyncClient,
        metadata_timeout_s: float = 1.5,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = http_client
        self._metadata_timeout = metadata_timeout_s
        self._quantization_cache: dict[str, str] = {}

    async def check_loaded_model(self, model: str) -> tuple[bool | None, float | None]:
        if not model:
            return None, None
        try:
            resp = await self._client.get(
                f"{self.base_url}/api/ps",
                timeout=self._metadata_timeout,
            )
            if resp.status_code >= 400:
                return None, None
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Ollama /api/ps lookup failed for %s: %s", model, exc)
            return None, None

        models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return None, None

        for entry in models:
            if isinstance(entry, dict) and _model_matches(entry, model):
                return True, compute_model_vram_pct(entry)
        return False, None

    async def get_quantization(self, model: str) -> str | None:
        if not model:
            return None
        cached = self._quantization_cache.get(model)
        if cached is not None:
            return cached
        try:
            resp = await self._client.post(
                f"{self.base_url}/api/show",
                json={"model": model},
                timeout=self._metadata_timeout,
            )
            if resp.status_code >= 400:
                return None
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Ollama /api/show lookup failed for %s: %s", model, exc)
            return None

        details = payload.get("details") if isinstance(payload, dict) else None
        quant = details.get("quantization_level") if isinstance(details, dict) else None
        if isinstance(quant, str) and quant.strip():
            quant_val = quant.strip()
            self._quantization_cache[model] = quant_val
            return quant_val
        return None

    async def enrich_record(self, record: InferenceCallRecord) -> InferenceCallRecord:
        if record.quantization is None and record.model:
            record.quantization = await self.get_quantization(record.model)
        if (
            record.model_vram_pct is None
            and record.model
            and record.status in ("ok", "cancelled")
        ):
            is_loaded, vram_pct = await self.check_loaded_model(record.model)
            if is_loaded and vram_pct is not None:
                record.model_vram_pct = vram_pct
        return record

    async def get_system_status(self) -> dict[str, Any]:
        ollama_online = False
        ollama_version: str | None = None
        loaded_models: list[dict[str, Any]] = []

        try:
            ps_resp = await self._client.get(
                f"{self.base_url}/api/ps",
                timeout=self._metadata_timeout,
            )
            if ps_resp.status_code < 400:
                ollama_online = True
                payload = ps_resp.json()
                raw_models = payload.get("models") if isinstance(payload, dict) else None
                if isinstance(raw_models, list):
                    for entry in raw_models:
                        if not isinstance(entry, dict):
                            continue
                        name = str(entry.get("name") or entry.get("model") or "")
                        size = entry.get("size")
                        size_vram = entry.get("size_vram")
                        loaded_models.append(
                            {
                                "name": name,
                                "size_mb": (
                                    round(float(size) / (1024 * 1024), 1)
                                    if isinstance(size, (int, float))
                                    else None
                                ),
                                "size_vram_mb": (
                                    round(float(size_vram) / (1024 * 1024), 1)
                                    if isinstance(size_vram, (int, float))
                                    else None
                                ),
                                "model_vram_pct": compute_model_vram_pct(entry),
                            }
                        )
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Ollama /api/ps status probe failed: %s", exc)

        if ollama_online:
            try:
                ver_resp = await self._client.get(
                    f"{self.base_url}/api/version",
                    timeout=self._metadata_timeout,
                )
                if ver_resp.status_code < 400:
                    ver_payload = ver_resp.json()
                    if isinstance(ver_payload, dict) and ver_payload.get("version"):
                        ollama_version = str(ver_payload["version"])
            except (httpx.HTTPError, ValueError) as exc:
                logger.debug("Ollama /api/version probe failed: %s", exc)

        return {
            "ollama_online": ollama_online,
            "ollama_version": ollama_version,
            "loaded_models": loaded_models,
        }

    async def list_available_models(self) -> list[dict[str, Any]]:
        try:
            resp = await self._client.get(
                f"{self.base_url}/api/tags",
                timeout=self._metadata_timeout,
            )
            if resp.status_code >= 400:
                return []
            payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("Ollama /api/tags lookup failed: %s", exc)
            return []

        raw_models = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(raw_models, list):
            return []

        results: list[dict[str, Any]] = []
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name") or entry.get("model") or "").strip()
            if not name:
                continue
            model = str(entry.get("model") or name).strip()
            size = entry.get("size")
            size_mb = (
                round(float(size) / (1024 * 1024), 1)
                if isinstance(size, (int, float))
                else None
            )
            details = entry.get("details") if isinstance(entry.get("details"), dict) else {}
            quant_raw = details.get("quantization_level")
            quant = quant_raw.strip() if isinstance(quant_raw, str) and quant_raw.strip() else None
            if quant is not None:
                self._quantization_cache[name] = quant
                if model != name:
                    self._quantization_cache[model] = quant
            param_raw = details.get("parameter_size")
            parameter_size = (
                param_raw.strip() if isinstance(param_raw, str) and param_raw.strip() else None
            )
            family_raw = details.get("family")
            family = family_raw.strip() if isinstance(family_raw, str) and family_raw.strip() else None
            results.append(
                {
                    "name": name,
                    "model": model,
                    "size_mb": size_mb,
                    "quantization": quant,
                    "parameter_size": parameter_size,
                    "family": family,
                }
            )
        results.sort(key=lambda item: item["name"].lower())
        return results
