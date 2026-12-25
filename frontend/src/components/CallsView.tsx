import { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, RefreshCw, Search } from 'lucide-react';
import { fetchCalls, formatGiB, formatMs, formatNumber, formatPct, formatTime } from '../api';
import type { InferenceCall } from '../types';
import { StatusBadge } from './LiveCallFeed';

interface CallsViewProps {
  onSelectCall: (callId: string) => void;
}

export function CallsView({ onSelectCall }: CallsViewProps) {
  const [calls, setCalls] = useState<InferenceCall[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [modelFilter, setModelFilter] = useState('');
  const [agentFilter, setAgentFilter] = useState('');
  const [taskFilter, setTaskFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchCalls({
        limit: 100,
        model: modelFilter.trim() || undefined,
        agent_name: agentFilter.trim() || undefined,
        task_type: taskFilter.trim() || undefined,
        status: statusFilter || undefined,
      });
      setCalls(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load call history');
    } finally {
      setLoading(false);
    }
  }, [modelFilter, agentFilter, taskFilter, statusFilter]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <section className="panel" aria-label="Call history">
      <div className="panel-header">
        <h2 className="panel-title">
          <Search size={13} aria-hidden="true" />
          <span>Call History</span>
        </h2>
        <div className="panel-meta mono">
          <span>{calls.length} rows</span>
          <button type="button" className="icon-btn" onClick={() => void load()} aria-label="Refresh call history">
            <RefreshCw size={12} />
          </button>
        </div>
      </div>

      <div className="filters-bar">
        <input
          className="input"
          placeholder="Filter model (exact)..."
          value={modelFilter}
          onChange={(e) => setModelFilter(e.target.value)}
        />
        <input
          className="input"
          placeholder="Filter agent (exact)..."
          value={agentFilter}
          onChange={(e) => setAgentFilter(e.target.value)}
        />
        <input
          className="input"
          placeholder="Filter task type (exact)..."
          value={taskFilter}
          onChange={(e) => setTaskFilter(e.target.value)}
        />
        <select
          className="select"
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          aria-label="Filter status"
        >
          <option value="">All statuses</option>
          <option value="ok">ok</option>
          <option value="error">error</option>
          <option value="cancelled">cancelled</option>
        </select>
      </div>

      {error && (
        <div style={{ padding: 14 }}>
          <div className="callout err">
            <AlertTriangle size={14} aria-hidden="true" />
            <span>{error}</span>
          </div>
        </div>
      )}

      {loading ? (
        <div className="empty-state">Loading calls...</div>
      ) : calls.length === 0 ? (
        <div className="empty-state">No calls match the current filters.</div>
      ) : (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Agent</th>
                <th>Model</th>
                <th>API</th>
                <th>Task</th>
                <th className="num">Tokens (in/out)</th>
                <th className="num">TPS</th>
                <th className="num">TTFT</th>
                <th className="num">Load</th>
                <th className="num">VRAM %</th>
                <th className="num">GPU / Peak VRAM</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {calls.map((call) => {
                const hwSum = call.hardware_summary;
                const hasHw = hwSum != null && hwSum.sample_count > 0;
                return (
                <tr key={call.id} onClick={() => onSelectCall(call.id)}>
                  <td className="mono" style={{ color: 'var(--text-dim)' }}>{formatTime(call.started_at)}</td>
                  <td>{call.agent_name ?? <span style={{ color: 'var(--text-dim)' }}>—</span>}</td>
                  <td>
                    <span className="model-cell mono">
                      <span>{call.model}</span>
                      {call.quantization && <span className="badge">{call.quantization}</span>}
                    </span>
                  </td>
                  <td><span className="badge">{call.api_type}</span></td>
                  <td style={{ color: 'var(--text-muted)' }}>{call.task_type ?? '—'}</td>
                  <td className="num mono">{call.input_tokens ?? 'n/a'} / {call.output_tokens ?? 'n/a'}</td>
                  <td className="num mono" style={{ color: call.status === 'ok' && !call.is_reliable_tps ? 'var(--amber)' : 'var(--cyan)' }}>
                    {formatNumber(call.tps, 1)}
                  </td>
                  <td className="num mono">
                    {formatMs(call.ttft_ms)}
                    {call.is_cold_start && <span className="badge warn" style={{ marginLeft: 5 }}>cold</span>}
                  </td>
                  <td className="num mono">{formatMs(call.load_ms)}</td>
                  <td className="num mono" style={{ color: call.model_vram_pct !== null && call.model_vram_pct < 100 ? 'var(--amber)' : 'var(--text-muted)' }}>
                    {call.model_vram_pct !== null ? `${call.model_vram_pct.toFixed(1)}%` : 'n/a'}
                  </td>
                  <td className="num mono" style={{ color: 'var(--text-muted)' }}>
                    {hasHw
                      ? `${formatPct(hwSum.avg_gpu_util_pct, 0)} · ${formatGiB(hwSum.max_vram_used_mb, 2)}`
                      : 'n/a'}
                  </td>
                  <td><StatusBadge status={call.status} /></td>
                </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
