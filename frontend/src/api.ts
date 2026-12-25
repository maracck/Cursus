import type {
  ApiType,
  BenchmarkCreatePayload,
  BenchmarkModelsResponse,
  BenchmarkPreset,
  BenchmarkRunDetail,
  BenchmarkRunsResponse,
  CallSortBy,
  CallsResponse,
  InferenceCall,
  MetricsPayload,
  SortDir,
  SystemStatus,
} from './types';

export interface CallsQuery {
  limit?: number;
  offset?: number;
  q?: string;
  agent_name?: string;
  model?: string;
  task_type?: string;
  quantization?: string;
  status?: string;
  api_type?: ApiType | '';
  reliable_only?: boolean;
  cold_start?: boolean;
  benchmark_run_id?: string;
  exclude_benchmarks?: boolean;
  since_ms?: number;
  until_ms?: number;
  sort_by?: CallSortBy;
  sort_dir?: SortDir;
}

function buildCallsParams(query: CallsQuery): URLSearchParams {
  const params = new URLSearchParams();
  if (query.limit !== undefined) params.set('limit', String(query.limit));
  if (query.offset !== undefined) params.set('offset', String(query.offset));
  if (query.q) params.set('q', query.q);
  if (query.agent_name) params.set('agent_name', query.agent_name);
  if (query.model) params.set('model', query.model);
  if (query.task_type) params.set('task_type', query.task_type);
  if (query.quantization) params.set('quantization', query.quantization);
  if (query.status) params.set('status', query.status);
  if (query.api_type) params.set('api_type', query.api_type);
  if (query.reliable_only !== undefined) params.set('reliable_only', String(query.reliable_only));
  if (query.cold_start !== undefined) params.set('cold_start', String(query.cold_start));
  if (query.benchmark_run_id) params.set('benchmark_run_id', query.benchmark_run_id);
  if (query.exclude_benchmarks) params.set('exclude_benchmarks', 'true');
  if (query.since_ms !== undefined) params.set('since_ms', String(query.since_ms));
  if (query.until_ms !== undefined) params.set('until_ms', String(query.until_ms));
  if (query.sort_by) params.set('sort_by', query.sort_by);
  if (query.sort_dir) params.set('sort_dir', query.sort_dir);
  return params;
}

export async function fetchCallsPage(query: CallsQuery = {}): Promise<CallsResponse> {
  const params = buildCallsParams(query);
  const qs = params.toString();
  const resp = await fetch(qs ? `/calls?${qs}` : '/calls');
  if (!resp.ok) {
    throw new Error(`Failed to fetch calls: HTTP ${resp.status}`);
  }
  return (await resp.json()) as CallsResponse;
}

export async function fetchCalls(query: CallsQuery = {}): Promise<InferenceCall[]> {
  const data = await fetchCallsPage(query);
  return data.calls;
}

export async function fetchCallById(id: string): Promise<InferenceCall> {
  const resp = await fetch(`/calls/${encodeURIComponent(id)}`);
  if (!resp.ok) {
    throw new Error(`Failed to fetch call ${id}: HTTP ${resp.status}`);
  }
  return (await resp.json()) as InferenceCall;
}

export async function fetchMetrics(includeUnreliable = false): Promise<MetricsPayload> {
  const params = new URLSearchParams();
  if (includeUnreliable) params.set('include_unreliable', 'true');
  const qs = params.toString();
  const resp = await fetch(qs ? `/metrics?${qs}` : '/metrics');
  if (!resp.ok) {
    throw new Error(`Failed to fetch metrics: HTTP ${resp.status}`);
  }
  return (await resp.json()) as MetricsPayload;
}

export async function fetchSystemStatus(): Promise<SystemStatus> {
  const resp = await fetch('/system/hardware');
  if (!resp.ok) {
    throw new Error(`Failed to fetch system status: HTTP ${resp.status}`);
  }
  return (await resp.json()) as SystemStatus;
}

export async function fetchBenchmarkPresets(): Promise<BenchmarkPreset[]> {
  const resp = await fetch('/benchmarks/presets');
  if (!resp.ok) {
    throw new Error(`Failed to fetch benchmark presets: HTTP ${resp.status}`);
  }
  const data = (await resp.json()) as { presets: BenchmarkPreset[] };
  return data.presets;
}

export async function fetchBenchmarkModels(): Promise<BenchmarkModelsResponse> {
  const resp = await fetch('/benchmarks/models');
  if (!resp.ok) {
    throw new Error(`Failed to fetch benchmark models: HTTP ${resp.status}`);
  }
  return (await resp.json()) as BenchmarkModelsResponse;
}

export async function fetchBenchmarks(limit = 25, offset = 0): Promise<BenchmarkRunsResponse> {
  const resp = await fetch(`/benchmarks?limit=${limit}&offset=${offset}`);
  if (!resp.ok) {
    throw new Error(`Failed to fetch benchmarks: HTTP ${resp.status}`);
  }
  return (await resp.json()) as BenchmarkRunsResponse;
}

export async function fetchBenchmarkById(id: string): Promise<BenchmarkRunDetail> {
  const resp = await fetch(`/benchmarks/${encodeURIComponent(id)}`);
  if (!resp.ok) {
    throw new Error(`Failed to fetch benchmark ${id}: HTTP ${resp.status}`);
  }
  return (await resp.json()) as BenchmarkRunDetail;
}

async function readErrorDetail(resp: Response, fallback: string): Promise<string> {
  try {
    const body = (await resp.json()) as { detail?: unknown; error?: unknown };
    if (typeof body.detail === 'string') return body.detail;
    if (typeof body.error === 'string') return body.error;
  } catch {
    // ignore parse failure
  }
  return `${fallback} (HTTP ${resp.status})`;
}

export async function startBenchmark(
  payload: BenchmarkCreatePayload,
): Promise<BenchmarkRunDetail> {
  const resp = await fetch('/benchmarks', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(await readErrorDetail(resp, 'Failed to start benchmark'));
  }
  return (await resp.json()) as BenchmarkRunDetail;
}

export async function cancelBenchmark(id: string): Promise<BenchmarkRunDetail> {
  const resp = await fetch(`/benchmarks/${encodeURIComponent(id)}/cancel`, {
    method: 'POST',
  });
  if (!resp.ok) {
    throw new Error(await readErrorDetail(resp, 'Failed to cancel benchmark'));
  }
  return (await resp.json()) as BenchmarkRunDetail;
}

export function buildCallsExportUrl(query: CallsQuery, format: 'csv' | 'json'): string {
  const unpaginated: CallsQuery = { ...query };
  delete unpaginated.limit;
  delete unpaginated.offset;
  const params = buildCallsParams(unpaginated);
  params.set('format', format);
  return `/calls/export?${params.toString()}`;
}

export function buildBenchmarkExportUrl(
  runId: string,
  format: 'csv' | 'json',
  scope: 'summary' | 'prompts' | 'trials' = 'summary',
): string {
  const params = new URLSearchParams({ format });
  if (format === 'csv') {
    params.set('scope', scope);
  }
  return `/benchmarks/${encodeURIComponent(runId)}/export?${params.toString()}`;
}

function parseContentDispositionFilename(header: string | null): string | null {
  if (!header) return null;
  const match = header.match(/filename\*?=(?:UTF-8'')?"?([^";]+)"?/i);
  if (!match) return null;
  try {
    return decodeURIComponent(match[1].trim());
  } catch {
    return match[1].trim();
  }
}

export async function downloadFromUrl(url: string, fallbackFilename: string): Promise<void> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(await readErrorDetail(resp, 'Export failed'));
  }
  const blob = await resp.blob();
  const filename =
    parseContentDispositionFilename(resp.headers.get('content-disposition')) ?? fallbackFilename;
  const objectUrl = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = objectUrl;
  link.download = filename;
  link.rel = 'noopener';
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
}

export function formatDeltaPct(
  value: number | null | undefined,
  isBaseline = false,
): string {
  if (isBaseline) return 'baseline';
  if (value === null || value === undefined || Number.isNaN(value)) return 'n/a';
  const sign = value > 0 ? '+' : '';
  return `${sign}${value.toFixed(1)}%`;
}

export function formatNumber(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'n/a';
  return value.toFixed(digits);
}

export function formatGiB(mb: number | null | undefined, digits = 2): string {
  if (mb === null || mb === undefined || Number.isNaN(mb)) return 'n/a';
  return `${(mb / 1024).toFixed(digits)} GiB`;
}

export function formatPct(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'n/a';
  return `${value.toFixed(digits)}%`;
}

export function formatMs(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return 'n/a';
  if (value >= 1000) return `${(value / 1000).toFixed(2)}s`;
  return `${Math.round(value)}ms`;
}

export function formatTime(epochMs: number): string {
  const d = new Date(epochMs);
  return d.toLocaleTimeString([], {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}
