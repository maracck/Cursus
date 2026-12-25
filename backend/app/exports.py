from __future__ import annotations

import csv
import io
import re
from datetime import datetime, timezone
from typing import Any

CALL_CSV_COLUMNS: tuple[str, ...] = (
    "id",
    "started_at",
    "started_at_iso",
    "completed_at",
    "completed_at_iso",
    "wall_ms",
    "trace_id",
    "agent_name",
    "task_type",
    "model",
    "quantization",
    "engine",
    "api_type",
    "status",
    "error_message",
    "input_tokens",
    "output_tokens",
    "load_ms",
    "is_cold_start",
    "ttft_ms",
    "generation_ms",
    "tps",
    "tps_source",
    "is_reliable_tps",
    "model_vram_pct",
    "benchmark_run_id",
    "benchmark_prompt_id",
    "hw_sample_count",
    "hw_avg_gpu_util_pct",
    "hw_max_gpu_util_pct",
    "hw_avg_vram_used_mb",
    "hw_max_vram_used_mb",
    "hw_avg_ram_used_mb",
    "hw_max_ram_used_mb",
    "hw_avg_temperature_c",
    "hw_max_temperature_c",
)

BENCHMARK_SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "created_at",
    "created_at_iso",
    "prompt_set",
    "repetitions",
    "status",
    "temperature",
    "num_predict",
    "seed",
    "warmup",
    "model",
    "quantization",
    "is_baseline",
    "total_trials",
    "ok_trials",
    "error_trials",
    "cancelled_trials",
    "reliable_trials",
    "cold_start_count",
    "median_tps",
    "mean_tps",
    "min_tps",
    "max_tps",
    "tps_delta_pct",
    "warm_median_ttft_ms",
    "median_ttft_ms",
    "ttft_delta_pct",
    "median_load_ms",
    "max_load_ms",
    "median_generation_ms",
    "median_output_tokens",
    "avg_model_vram_pct",
    "avg_gpu_util_pct",
    "max_vram_used_mb",
)

BENCHMARK_PROMPTS_CSV_COLUMNS: tuple[str, ...] = (
    "run_id",
    "prompt_set",
    "prompt_id",
    "task_type",
    "prompt_text",
    "model",
    "quantization",
    "ok_trials",
    "error_trials",
    "reliable_trials",
    "median_tps",
    "warm_median_ttft_ms",
    "median_ttft_ms",
    "median_load_ms",
    "median_output_tokens",
)

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


def epoch_ms_to_iso(ms: int | None) -> str:
    if ms is None:
        return ""
    dt = datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def utc_filename_stamp() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y%m%d-%H%M%S")


def sanitize_filename_part(raw: str, fallback: str = "export") -> str:
    cleaned = _SAFE_FILENAME_RE.sub("-", raw.strip()).strip("-_")
    return cleaned or fallback


def _fmt_csv_value(value: Any) -> str | int | float:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _call_to_csv_row(call: dict[str, Any], *, include_prompts: bool) -> dict[str, Any]:
    started_at = call.get("started_at")
    completed_at = call.get("completed_at")
    wall_ms: int | None = None
    if started_at is not None and completed_at is not None:
        wall_ms = max(0, int(completed_at) - int(started_at))
    hw = call.get("hardware_summary") or {}

    row: dict[str, Any] = {
        "id": _fmt_csv_value(call.get("id")),
        "started_at": _fmt_csv_value(started_at),
        "started_at_iso": epoch_ms_to_iso(int(started_at) if started_at is not None else None),
        "completed_at": _fmt_csv_value(completed_at),
        "completed_at_iso": epoch_ms_to_iso(int(completed_at) if completed_at is not None else None),
        "wall_ms": _fmt_csv_value(wall_ms),
        "trace_id": _fmt_csv_value(call.get("trace_id")),
        "agent_name": _fmt_csv_value(call.get("agent_name")),
        "task_type": _fmt_csv_value(call.get("task_type")),
        "model": _fmt_csv_value(call.get("model")),
        "quantization": _fmt_csv_value(call.get("quantization")),
        "engine": _fmt_csv_value(call.get("engine")),
        "api_type": _fmt_csv_value(call.get("api_type")),
        "status": _fmt_csv_value(call.get("status")),
        "error_message": _fmt_csv_value(call.get("error_message")),
        "input_tokens": _fmt_csv_value(call.get("input_tokens")),
        "output_tokens": _fmt_csv_value(call.get("output_tokens")),
        "load_ms": _fmt_csv_value(call.get("load_ms")),
        "is_cold_start": _fmt_csv_value(call.get("is_cold_start")),
        "ttft_ms": _fmt_csv_value(call.get("ttft_ms")),
        "generation_ms": _fmt_csv_value(call.get("generation_ms")),
        "tps": _fmt_csv_value(call.get("tps")),
        "tps_source": _fmt_csv_value(call.get("tps_source")),
        "is_reliable_tps": _fmt_csv_value(call.get("is_reliable_tps")),
        "model_vram_pct": _fmt_csv_value(call.get("model_vram_pct")),
        "benchmark_run_id": _fmt_csv_value(call.get("benchmark_run_id")),
        "benchmark_prompt_id": _fmt_csv_value(call.get("benchmark_prompt_id")),
        "hw_sample_count": _fmt_csv_value(hw.get("sample_count")),
        "hw_avg_gpu_util_pct": _fmt_csv_value(hw.get("avg_gpu_util_pct")),
        "hw_max_gpu_util_pct": _fmt_csv_value(hw.get("max_gpu_util_pct")),
        "hw_avg_vram_used_mb": _fmt_csv_value(hw.get("avg_vram_used_mb")),
        "hw_max_vram_used_mb": _fmt_csv_value(hw.get("max_vram_used_mb")),
        "hw_avg_ram_used_mb": _fmt_csv_value(hw.get("avg_ram_used_mb")),
        "hw_max_ram_used_mb": _fmt_csv_value(hw.get("max_ram_used_mb")),
        "hw_avg_temperature_c": _fmt_csv_value(hw.get("avg_temperature_c")),
        "hw_max_temperature_c": _fmt_csv_value(hw.get("max_temperature_c")),
    }
    if include_prompts:
        row["prompt_text"] = _fmt_csv_value(call.get("prompt_text"))
        row["response_text"] = _fmt_csv_value(call.get("response_text"))
    return row


def render_calls_csv(calls: list[dict[str, Any]], *, include_prompts: bool = False) -> str:
    columns = list(CALL_CSV_COLUMNS)
    if include_prompts:
        columns.extend(("prompt_text", "response_text"))

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for call in calls:
        writer.writerow(_call_to_csv_row(call, include_prompts=include_prompts))
    return buf.getvalue()


def build_calls_json_export(
    calls: list[dict[str, Any]],
    *,
    total_matching: int,
    filters: dict[str, Any],
    include_prompts: bool = False,
) -> dict[str, Any]:
    exported_calls: list[dict[str, Any]] = []
    for call in calls:
        copy = dict(call)
        if not include_prompts:
            copy.pop("prompt_text", None)
            copy.pop("response_text", None)
        exported_calls.append(copy)

    return {
        "export_version": "1.0",
        "export_type": "calls",
        "exported_at": utc_now_iso(),
        "total_matching": total_matching,
        "exported_count": len(exported_calls),
        "filters": {k: v for k, v in filters.items() if v is not None},
        "calls": exported_calls,
    }


def render_benchmark_summary_csv(detail: dict[str, Any]) -> str:
    settings = detail.get("settings") or {}
    created_at = detail.get("created_at")
    created_iso = epoch_ms_to_iso(int(created_at) if created_at is not None else None)

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(BENCHMARK_SUMMARY_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for idx, entry in enumerate(detail.get("by_model") or []):
        writer.writerow(
            {
                "run_id": _fmt_csv_value(detail.get("id")),
                "created_at": _fmt_csv_value(created_at),
                "created_at_iso": created_iso,
                "prompt_set": _fmt_csv_value(detail.get("prompt_set")),
                "repetitions": _fmt_csv_value(detail.get("repetitions")),
                "status": _fmt_csv_value(detail.get("status")),
                "temperature": _fmt_csv_value(settings.get("temperature")),
                "num_predict": _fmt_csv_value(settings.get("num_predict")),
                "seed": _fmt_csv_value(settings.get("seed")),
                "warmup": _fmt_csv_value(settings.get("warmup")),
                "model": _fmt_csv_value(entry.get("model")),
                "quantization": _fmt_csv_value(entry.get("quantization")),
                "is_baseline": "true" if idx == 0 else "false",
                "total_trials": _fmt_csv_value(entry.get("total_trials")),
                "ok_trials": _fmt_csv_value(entry.get("ok_trials")),
                "error_trials": _fmt_csv_value(entry.get("error_trials")),
                "cancelled_trials": _fmt_csv_value(entry.get("cancelled_trials")),
                "reliable_trials": _fmt_csv_value(entry.get("reliable_trials")),
                "cold_start_count": _fmt_csv_value(entry.get("cold_start_count")),
                "median_tps": _fmt_csv_value(entry.get("median_tps")),
                "mean_tps": _fmt_csv_value(entry.get("mean_tps")),
                "min_tps": _fmt_csv_value(entry.get("min_tps")),
                "max_tps": _fmt_csv_value(entry.get("max_tps")),
                "tps_delta_pct": _fmt_csv_value(entry.get("tps_delta_pct")),
                "warm_median_ttft_ms": _fmt_csv_value(entry.get("warm_median_ttft_ms")),
                "median_ttft_ms": _fmt_csv_value(entry.get("median_ttft_ms")),
                "ttft_delta_pct": _fmt_csv_value(entry.get("ttft_delta_pct")),
                "median_load_ms": _fmt_csv_value(entry.get("median_load_ms")),
                "max_load_ms": _fmt_csv_value(entry.get("max_load_ms")),
                "median_generation_ms": _fmt_csv_value(entry.get("median_generation_ms")),
                "median_output_tokens": _fmt_csv_value(entry.get("median_output_tokens")),
                "avg_model_vram_pct": _fmt_csv_value(entry.get("avg_model_vram_pct")),
                "avg_gpu_util_pct": _fmt_csv_value(entry.get("avg_gpu_util_pct")),
                "max_vram_used_mb": _fmt_csv_value(entry.get("max_vram_used_mb")),
            }
        )
    return buf.getvalue()


def render_benchmark_prompts_csv(detail: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(BENCHMARK_PROMPTS_CSV_COLUMNS), lineterminator="\n")
    writer.writeheader()
    for prompt_row in detail.get("by_prompt") or []:
        for model_res in prompt_row.get("models") or []:
            writer.writerow(
                {
                    "run_id": _fmt_csv_value(detail.get("id")),
                    "prompt_set": _fmt_csv_value(detail.get("prompt_set")),
                    "prompt_id": _fmt_csv_value(prompt_row.get("prompt_id")),
                    "task_type": _fmt_csv_value(prompt_row.get("task_type")),
                    "prompt_text": _fmt_csv_value(prompt_row.get("prompt_text")),
                    "model": _fmt_csv_value(model_res.get("model")),
                    "quantization": _fmt_csv_value(model_res.get("quantization")),
                    "ok_trials": _fmt_csv_value(model_res.get("ok_trials")),
                    "error_trials": _fmt_csv_value(model_res.get("error_trials")),
                    "reliable_trials": _fmt_csv_value(model_res.get("reliable_trials")),
                    "median_tps": _fmt_csv_value(model_res.get("median_tps")),
                    "warm_median_ttft_ms": _fmt_csv_value(model_res.get("warm_median_ttft_ms")),
                    "median_ttft_ms": _fmt_csv_value(model_res.get("median_ttft_ms")),
                    "median_load_ms": _fmt_csv_value(model_res.get("median_load_ms")),
                    "median_output_tokens": _fmt_csv_value(model_res.get("median_output_tokens")),
                }
            )
    return buf.getvalue()


def render_benchmark_trials_csv(detail: dict[str, Any]) -> str:
    prompt_lookup = {
        str(p["id"]): str(p.get("prompt_text") or "")
        for p in (detail.get("prompts") or [])
        if p.get("id") is not None
    }
    columns = [*CALL_CSV_COLUMNS, "benchmark_prompt_text"]

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    for trial in detail.get("trials") or []:
        row = _call_to_csv_row(trial, include_prompts=False)
        prompt_id = trial.get("benchmark_prompt_id")
        row["benchmark_prompt_text"] = prompt_lookup.get(str(prompt_id), "") if prompt_id else ""
        writer.writerow(row)
    return buf.getvalue()


def build_benchmark_json_export(detail: dict[str, Any]) -> dict[str, Any]:
    return {
        "export_version": "1.0",
        "export_type": "benchmark_baseline",
        "exported_at": utc_now_iso(),
        "run": detail,
    }
