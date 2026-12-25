from __future__ import annotations

import asyncio
import json
import time
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app.adapters.ollama import (
    OllamaAdapter,
    OllamaNativeStreamParser,
    OpenAIStreamParser,
    parse_ollama_native_non_streaming,
    parse_openai_non_streaming,
    prepare_openai_request_body,
    serialize_messages_for_storage,
)
from app.config import Settings
from app.db import DatabaseManager
from app.events import LiveEventHub
from app.models import CallStatus, InferenceCallRecord, utc_now_ms

router = APIRouter()

_STRIP_REQUEST_HEADERS = frozenset(
    {
        "host",
        "content-length",
        "transfer-encoding",
        "connection",
        "accept-encoding",
        "x-agent-name",
        "x-task-type",
        "x-trace-id",
        "x-benchmark-run-id",
        "x-benchmark-prompt-id",
    }
)

_STRIP_RESPONSE_HEADERS = frozenset(
    {
        "content-length",
        "transfer-encoding",
        "connection",
        "content-encoding",
    }
)


def _clean_header(request: Request, name: str) -> str | None:
    val = request.headers.get(name)
    if val is None:
        return None
    stripped = val.strip()
    return stripped or None


def _filter_request_headers(request: Request) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in request.headers.items():
        if key.lower() not in _STRIP_REQUEST_HEADERS:
            headers[key] = value
    headers["content-type"] = "application/json"
    return headers


def _filter_response_headers(resp: httpx.Response) -> dict[str, str]:
    headers: dict[str, str] = {}
    for key, value in resp.headers.items():
        if key.lower() not in _STRIP_RESPONSE_HEADERS:
            headers[key] = value
    return headers


def _error_preview(body: bytes, max_chars: int = 300) -> str:
    text = body.decode("utf-8", errors="replace").strip()
    if len(text) > max_chars:
        return text[:max_chars] + "..."
    return text


def _build_base_record(
    request: Request,
    *,
    model: str,
    api_type: str,
    prompt_text: str | None,
    started_at: int,
    is_cold_start: bool | None = None,
    model_vram_pct: float | None = None,
) -> InferenceCallRecord:
    return InferenceCallRecord(
        trace_id=_clean_header(request, "x-trace-id"),
        agent_name=_clean_header(request, "x-agent-name"),
        task_type=_clean_header(request, "x-task-type"),
        benchmark_run_id=_clean_header(request, "x-benchmark-run-id"),
        benchmark_prompt_id=_clean_header(request, "x-benchmark-prompt-id"),
        model=model,
        engine="ollama",
        api_type=api_type,  # type: ignore[arg-type]
        is_cold_start=is_cold_start,
        model_vram_pct=model_vram_pct,
        prompt_text=prompt_text,
        started_at=started_at,
        completed_at=started_at,
    )


async def _parse_json_body(request: Request) -> tuple[dict[str, Any] | None, Response | None]:
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        return None, JSONResponse(
            status_code=400,
            content={"error": f"Invalid JSON request body: {exc}"},
        )
    if not isinstance(body, dict):
        return None, JSONResponse(
            status_code=400,
            content={"error": "Request body must be a JSON object"},
        )
    return body, None


@router.post("/v1/chat/completions")
async def proxy_openai_chat_completions(request: Request) -> Response:
    settings: Settings = request.app.state.settings
    client: httpx.AsyncClient = request.app.state.http_client
    adapter: OllamaAdapter = request.app.state.adapter
    db: DatabaseManager = request.app.state.db
    events: LiveEventHub = request.app.state.events

    body, err_resp = await _parse_json_body(request)
    if err_resp is not None or body is None:
        return err_resp or JSONResponse(status_code=400, content={"error": "Invalid body"})

    model = str(body.get("model") or "")
    outbound_body, is_streaming, injected_usage = prepare_openai_request_body(body)
    prompt_text = serialize_messages_for_storage(body) if settings.store_prompts else None

    # Pre-call cold-start check happens BEFORE starting the TTFT timer.
    is_loaded, pre_vram_pct = await adapter.check_loaded_model(model)
    if is_loaded is False:
        is_cold_start: bool | None = True
    elif is_loaded is True:
        is_cold_start = False
    else:
        is_cold_start = None

    started_at = utc_now_ms()
    t_start = time.perf_counter()
    record = _build_base_record(
        request,
        model=model,
        api_type="openai",
        prompt_text=prompt_text,
        started_at=started_at,
        is_cold_start=is_cold_start,
        model_vram_pct=pre_vram_pct if is_loaded else None,
    )
    events.mark_call_started(
        {
            "id": record.id,
            "model": record.model,
            "api_type": record.api_type,
            "agent_name": record.agent_name,
            "task_type": record.task_type,
            "trace_id": record.trace_id,
            "is_cold_start": record.is_cold_start,
            "model_vram_pct": record.model_vram_pct,
            "started_at": record.started_at,
        }
    )

    upstream_url = f"{settings.ollama_base_url}/v1/chat/completions"
    req_headers = _filter_request_headers(request)
    payload_bytes = json.dumps(outbound_body).encode("utf-8")

    try:
        upstream_req = client.build_request(
            "POST",
            upstream_url,
            headers=req_headers,
            content=payload_bytes,
            timeout=settings.upstream_timeout_s,
        )
        upstream_resp = await client.send(upstream_req, stream=True)
    except httpx.HTTPError as exc:
        record.status = "error"
        record.error_message = str(exc)
        record.completed_at = utc_now_ms()
        events.mark_call_finished(record.id)
        db.enqueue_inference_call(record)
        return JSONResponse(status_code=502, content={"error": str(exc)})

    if upstream_resp.status_code >= 400:
        try:
            err_body = await upstream_resp.aread()
        finally:
            await upstream_resp.aclose()
        record.status = "error"
        record.error_message = f"HTTP {upstream_resp.status_code}: {_error_preview(err_body)}"
        record.completed_at = utc_now_ms()
        events.mark_call_finished(record.id)
        db.enqueue_inference_call(record)
        return Response(
            content=err_body,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type"),
            headers=_filter_response_headers(upstream_resp),
        )

    if not is_streaming:
        try:
            raw_body = await upstream_resp.aread()
        except httpx.HTTPError as exc:
            record.status = "error"
            record.error_message = str(exc)
            record.completed_at = utc_now_ms()
            events.mark_call_finished(record.id)
            db.enqueue_inference_call(record)
            return JSONResponse(status_code=502, content={"error": str(exc)})
        finally:
            await upstream_resp.aclose()

        metrics = parse_openai_non_streaming(raw_body, capture_response=settings.store_prompts)
        for key, value in metrics.items():
            setattr(record, key, value)
        record.completed_at = utc_now_ms()
        events.mark_call_finished(record.id)
        db.enqueue_inference_call(record)
        return Response(
            content=raw_body,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type"),
            headers=_filter_response_headers(upstream_resp),
        )

    parser = OpenAIStreamParser(
        injected_usage=injected_usage,
        capture_response=settings.store_prompts,
    )
    resp_headers = _filter_response_headers(upstream_resp)
    media_type = upstream_resp.headers.get("content-type") or "text/event-stream"

    async def stream_openai():
        status: CallStatus = "ok"
        error_message: str | None = None
        recorded = False
        chunks_seen = 0
        emitted_ttft = False
        last_progress_emit = 0.0
        try:
            async for chunk in upstream_resp.aiter_bytes():
                for out_chunk in parser.feed(chunk):
                    chunks_seen += 1
                    now = time.perf_counter()
                    first_token_just_arrived = parser.t_first_token is not None and not emitted_ttft
                    if first_token_just_arrived or (now - last_progress_emit) >= 0.25:
                        if parser.t_first_token is not None:
                            emitted_ttft = True
                        last_progress_emit = now
                        events.mark_call_progress(
                            record.id,
                            ttft_ms=(
                                (parser.t_first_token - t_start) * 1000.0
                                if parser.t_first_token is not None
                                else None
                            ),
                            elapsed_ms=(now - t_start) * 1000.0,
                            output_chunks=chunks_seen,
                        )
                    yield out_chunk
            for out_chunk in parser.finish():
                chunks_seen += 1
                yield out_chunk
        except (asyncio.CancelledError, GeneratorExit):
            status = "cancelled"
            raise
        except httpx.HTTPError as exc:
            status = "error"
            error_message = str(exc)
        finally:
            try:
                await upstream_resp.aclose()
            except Exception:
                pass
            if not recorded:
                recorded = True
                metrics = parser.finalize_metrics(
                    t_start=t_start,
                    status=status,
                    error_message=error_message,
                )
                for key, value in metrics.items():
                    setattr(record, key, value)
                record.completed_at = utc_now_ms()
                events.mark_call_finished(record.id)
                db.enqueue_inference_call(record)

    return StreamingResponse(
        stream_openai(),
        status_code=upstream_resp.status_code,
        media_type=media_type,
        headers=resp_headers,
    )


@router.post("/api/chat")
async def proxy_ollama_native_chat(request: Request) -> Response:
    settings: Settings = request.app.state.settings
    client: httpx.AsyncClient = request.app.state.http_client
    db: DatabaseManager = request.app.state.db
    events: LiveEventHub = request.app.state.events

    body, err_resp = await _parse_json_body(request)
    if err_resp is not None or body is None:
        return err_resp or JSONResponse(status_code=400, content={"error": "Invalid body"})

    model = str(body.get("model") or "")
    # Ollama native /api/chat defaults to streaming when `stream` is omitted.
    is_streaming = bool(body.get("stream", True))
    prompt_text = serialize_messages_for_storage(body) if settings.store_prompts else None

    started_at = utc_now_ms()
    t_start = time.perf_counter()
    record = _build_base_record(
        request,
        model=model,
        api_type="native",
        prompt_text=prompt_text,
        started_at=started_at,
    )
    events.mark_call_started(
        {
            "id": record.id,
            "model": record.model,
            "api_type": record.api_type,
            "agent_name": record.agent_name,
            "task_type": record.task_type,
            "trace_id": record.trace_id,
            "is_cold_start": record.is_cold_start,
            "model_vram_pct": record.model_vram_pct,
            "started_at": record.started_at,
        }
    )

    upstream_url = f"{settings.ollama_base_url}/api/chat"
    req_headers = _filter_request_headers(request)
    payload_bytes = json.dumps(body).encode("utf-8")

    try:
        upstream_req = client.build_request(
            "POST",
            upstream_url,
            headers=req_headers,
            content=payload_bytes,
            timeout=settings.upstream_timeout_s,
        )
        upstream_resp = await client.send(upstream_req, stream=True)
    except httpx.HTTPError as exc:
        record.status = "error"
        record.error_message = str(exc)
        record.completed_at = utc_now_ms()
        events.mark_call_finished(record.id)
        db.enqueue_inference_call(record)
        return JSONResponse(status_code=502, content={"error": str(exc)})

    if upstream_resp.status_code >= 400:
        try:
            err_body = await upstream_resp.aread()
        finally:
            await upstream_resp.aclose()
        record.status = "error"
        record.error_message = f"HTTP {upstream_resp.status_code}: {_error_preview(err_body)}"
        record.completed_at = utc_now_ms()
        events.mark_call_finished(record.id)
        db.enqueue_inference_call(record)
        return Response(
            content=err_body,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type"),
            headers=_filter_response_headers(upstream_resp),
        )

    if not is_streaming:
        try:
            raw_body = await upstream_resp.aread()
        except httpx.HTTPError as exc:
            record.status = "error"
            record.error_message = str(exc)
            record.completed_at = utc_now_ms()
            events.mark_call_finished(record.id)
            db.enqueue_inference_call(record)
            return JSONResponse(status_code=502, content={"error": str(exc)})
        finally:
            await upstream_resp.aclose()

        metrics = parse_ollama_native_non_streaming(
            raw_body,
            cold_start_threshold_ms=settings.cold_start_threshold_ms,
            capture_response=settings.store_prompts,
        )
        for key, value in metrics.items():
            setattr(record, key, value)
        record.completed_at = utc_now_ms()
        events.mark_call_finished(record.id)
        db.enqueue_inference_call(record)
        return Response(
            content=raw_body,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type"),
            headers=_filter_response_headers(upstream_resp),
        )

    parser = OllamaNativeStreamParser(capture_response=settings.store_prompts)
    resp_headers = _filter_response_headers(upstream_resp)
    media_type = upstream_resp.headers.get("content-type") or "application/x-ndjson"

    async def stream_native():
        status: CallStatus = "ok"
        error_message: str | None = None
        recorded = False
        chunks_seen = 0
        emitted_ttft = False
        last_progress_emit = 0.0
        try:
            async for chunk in upstream_resp.aiter_bytes():
                for out_chunk in parser.feed(chunk):
                    chunks_seen += 1
                    now = time.perf_counter()
                    first_token_just_arrived = parser.t_first_token is not None and not emitted_ttft
                    if first_token_just_arrived or (now - last_progress_emit) >= 0.25:
                        if parser.t_first_token is not None:
                            emitted_ttft = True
                        last_progress_emit = now
                        events.mark_call_progress(
                            record.id,
                            ttft_ms=(
                                (parser.t_first_token - t_start) * 1000.0
                                if parser.t_first_token is not None
                                else None
                            ),
                            elapsed_ms=(now - t_start) * 1000.0,
                            output_chunks=chunks_seen,
                        )
                    yield out_chunk
            for out_chunk in parser.finish():
                chunks_seen += 1
                yield out_chunk
        except (asyncio.CancelledError, GeneratorExit):
            status = "cancelled"
            raise
        except httpx.HTTPError as exc:
            status = "error"
            error_message = str(exc)
        finally:
            try:
                await upstream_resp.aclose()
            except Exception:
                pass
            if not recorded:
                recorded = True
                metrics = parser.finalize_metrics(
                    t_start=t_start,
                    cold_start_threshold_ms=settings.cold_start_threshold_ms,
                    status=status,
                    error_message=error_message,
                )
                for key, value in metrics.items():
                    setattr(record, key, value)
                record.completed_at = utc_now_ms()
                events.mark_call_finished(record.id)
                db.enqueue_inference_call(record)

    return StreamingResponse(
        stream_native(),
        status_code=upstream_resp.status_code,
        media_type=media_type,
        headers=resp_headers,
    )
