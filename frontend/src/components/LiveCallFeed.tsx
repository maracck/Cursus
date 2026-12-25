import { AlertTriangle, CheckCircle2, List, Slash, XCircle } from 'lucide-react';
import { formatGiB, formatMs, formatNumber, formatPct, formatTime } from '../api';
import type { ActiveCall, InferenceCall } from '../types';

interface LiveCallFeedProps {
  activeCalls: ActiveCall[];
  calls: InferenceCall[];
  newCallIds: Set<string>;
  onSelectCall: (callId: string) => void;
}

export function StatusBadge({ status }: { status: InferenceCall['status'] }) {
  if (status === 'ok') {
    return (
      <span className="badge ok">
        <CheckCircle2 size={10} aria-hidden="true" />
        <span>ok</span>
      </span>
    );
  }
  if (status === 'cancelled') {
    return (
      <span className="badge warn">
        <Slash size={10} aria-hidden="true" />
        <span>cancelled</span>
      </span>
    );
  }
  return (
    <span className="badge err">
      <XCircle size={10} aria-hidden="true" />
      <span>error</span>
    </span>
  );
}

export function LiveCallFeed({ activeCalls, calls, newCallIds, onSelectCall }: LiveCallFeedProps) {
  return (
    <section className="panel" aria-label="Live call feed">
      <div className="panel-header">
        <h2 className="panel-title">
          <List size={13} aria-hidden="true" />
          <span>Live Call Feed</span>
        </h2>
        <span className="panel-meta mono">
          {activeCalls.length > 0 ? `${activeCalls.length} streaming` : `${calls.length} recent`}
        </span>
      </div>

      {activeCalls.length === 0 && calls.length === 0 ? (
        <div className="empty-state">No inference calls recorded yet.</div>
      ) : (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Time</th>
                <th>Agent</th>
                <th>Model</th>
                <th>Task</th>
                <th className="num">TPS</th>
                <th className="num">TTFT</th>
                <th className="num">VRAM %</th>
                <th className="num">GPU / Peak</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {activeCalls.map((call) => (
                <tr key={`active-${call.id}`} className="active-row">
                  <td className="mono" style={{ color: 'var(--text-dim)' }}>
                    {formatTime(call.started_at)}
                  </td>
                  <td>{call.agent_name ?? <span style={{ color: 'var(--text-dim)' }}>—</span>}</td>
                  <td>
                    <span className="model-cell mono">
                      <span>{call.model}</span>
                    </span>
                  </td>
                  <td style={{ color: 'var(--text-muted)' }}>
                    {call.task_type ?? <span style={{ color: 'var(--text-dim)' }}>—</span>}
                  </td>
                  <td className="num mono" style={{ color: 'var(--cyan)' }}>
                    {call.output_chunks} ch
                  </td>
                  <td className="num mono">{formatMs(call.ttft_ms)}</td>
                  <td
                    className="num mono"
                    style={{
                      color:
                        call.model_vram_pct !== null && call.model_vram_pct < 100
                          ? 'var(--amber)'
                          : 'var(--text-muted)',
                    }}
                  >
                    {call.model_vram_pct !== null ? `${call.model_vram_pct.toFixed(0)}%` : 'n/a'}
                  </td>
                  <td className="num mono" style={{ color: 'var(--text-dim)' }}>
                    sampling…
                  </td>
                  <td>
                    <span className="badge live">
                      <span className="pulse-dot" aria-hidden="true" />
                      <span>streaming</span>
                    </span>
                  </td>
                </tr>
              ))}
              {calls.map((call) => {
                const isNew = newCallIds.has(call.id);
                const unreliable = call.status === 'ok' && !call.is_reliable_tps;
                const hwSum = call.hardware_summary;
                const hasHw = hwSum != null && hwSum.sample_count > 0;
                return (
                  <tr
                    key={call.id}
                    className={isNew ? 'slide-in' : ''}
                    onClick={() => onSelectCall(call.id)}
                  >
                    <td className="mono" style={{ color: 'var(--text-dim)' }}>
                      {formatTime(call.started_at)}
                    </td>
                    <td>{call.agent_name ?? <span style={{ color: 'var(--text-dim)' }}>—</span>}</td>
                    <td>
                      <span className="model-cell mono">
                        <span>{call.model}</span>
                        {call.quantization && (
                          <span className="badge">{call.quantization}</span>
                        )}
                      </span>
                    </td>
                    <td style={{ color: 'var(--text-muted)' }}>
                      {call.task_type ?? <span style={{ color: 'var(--text-dim)' }}>—</span>}
                    </td>
                    <td className="num mono" style={{ color: unreliable ? 'var(--amber)' : 'var(--cyan)' }}>
                      {formatNumber(call.tps, 1)}
                      {unreliable && (
                        <span title="Unreliable TPS (short reply, tool-call only, or non-streaming)" style={{ marginLeft: 4 }}>
                          <AlertTriangle size={11} aria-hidden="true" />
                        </span>
                      )}
                    </td>
                    <td className="num mono">
                      {formatMs(call.ttft_ms)}
                      {call.is_cold_start && (
                        <span className="badge warn" style={{ marginLeft: 6 }}>
                          cold
                        </span>
                      )}
                    </td>
                    <td
                      className="num mono"
                      style={{
                        color:
                          call.model_vram_pct !== null && call.model_vram_pct < 100
                            ? 'var(--amber)'
                            : 'var(--text-muted)',
                      }}
                    >
                      {call.model_vram_pct !== null ? `${call.model_vram_pct.toFixed(0)}%` : 'n/a'}
                    </td>
                    <td className="num mono" style={{ color: 'var(--text-muted)' }}>
                      {hasHw
                        ? `${formatPct(hwSum.avg_gpu_util_pct, 0)} · ${formatGiB(hwSum.max_vram_used_mb, 1)}`
                        : 'n/a'}
                    </td>
                    <td>
                      <StatusBadge status={call.status} />
                    </td>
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
