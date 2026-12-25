import type { InferenceCall, MetricsPayload, SystemStatus } from './types';

export interface CallsQuery {
  limit?: number;
  offset?: number;
  agent_name?: string;
  model?: string;
  task_type?: string;
  status?: string;
}

export async function fetchCalls(query: CallsQuery = {}): Promise<InferenceCall[]> {
  const params = new URLSearchParams();
  if (query.limit !== undefined) params.set('limit', String(query.limit));
  if (query.offset !== undefined) params.set('offset', String(query.offset));
  if (query.agent_name) params.set('agent_name', query.agent_name);
  if (query.model) params.set('model', query.model);
  if (query.task_type) params.set('task_type', query.task_type);
  if (query.status) params.set('status', query.status);

  const qs = params.toString();
  const resp = await fetch(qs ? `/calls?${qs}` : '/calls');
  if (!resp.ok) {
    throw new Error(`Failed to fetch calls: HTTP ${resp.status}`);
  }
  const data = (await resp.json()) as { calls: InferenceCall[] };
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
