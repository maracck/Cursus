import { useEffect, useState } from 'react';
import { AlertTriangle, CheckCircle2, Snowflake, X, XCircle } from 'lucide-react';
import { fetchCallById, formatMs, formatNumber, formatTime } from '../api';
import type { InferenceCall } from '../types';
import { StatusBadge } from './LiveCallFeed';

interface CallDetailDrawerProps {
  callId: string | null;
  onClose: () => void;
}

export function CallDetailDrawer({ callId, onClose }: CallDetailDrawerProps) {
  const [call, setCall] = useState<InferenceCall | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!callId) {
      setCall(null);
      setError(null);
      return;
    }

    let cancelled = false;
    setLoading(true);
    setError(null);

    fetchCallById(callId)
      .then((data) => {
        if (!cancelled) setCall(data);
      })
      .catch((err) => {
        if (!cancelled) setError(err instanceof Error ? err.message : 'Failed to load call');
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [callId]);

  useEffect(() => {
    if (!callId) return;
    const onKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [callId, onClose]);

  if (!callId) return null;

  return (
    <div className="drawer-backdrop" onClick={onClose} role="dialog" aria-modal="true" aria-label="Call details">
      <div className="drawer" onClick={(evt) => evt.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <div style={{ fontWeight: 600, fontSize: 14 }}>
              {call ? call.model : 'Loading call...'}
            </div>
            <div className="mono" style={{ fontSize: 11, color: 'var(--text-dim)', marginTop: 2 }}>
              {callId}
            </div>
          </div>
          <button type="button" className="icon-btn" onClick={onClose} aria-label="Close call details">
            <X size={14} />
          </button>
        </div>

        <div className="drawer-body">
          {loading && <div className="empty-state">Loading telemetry...</div>}
          {error && (
            <div className="callout err">
              <XCircle size={14} aria-hidden="true" />
              <span>{error}</span>
            </div>
          )}

          {call && (
            <>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <StatusBadge status={call.status} />
                <span className="badge">{call.api_type}</span>
                {call.quantization && <span className="badge">{call.quantization}</span>}
                {call.is_reliable_tps ? (
                  <span className="badge ok">
                    <CheckCircle2 size={10} aria-hidden="true" />
                    <span>reliable TPS</span>
                  </span>
                ) : (
                  <span className="badge warn">
                    <AlertTriangle size={10} aria-hidden="true" />
                    <span>unreliable TPS</span>
                  </span>
                )}
                {call.is_cold_start && (
                  <span className="badge warn">
                    <Snowflake size={10} aria-hidden="true" />
                    <span>cold start</span>
                  </span>
                )}
              </div>

              {call.error_message && (
                <div className="callout err">
                  <XCircle size={14} aria-hidden="true" />
                  <span className="mono">{call.error_message}</span>
                </div>
              )}

              {call.model_vram_pct !== null && call.model_vram_pct < 100 && (
                <div className="callout warn">
                  <AlertTriangle size={14} aria-hidden="true" />
                  <span>
                    Only <strong className="mono">{call.model_vram_pct.toFixed(1)}%</strong> of this model fit in VRAM; the remainder ran in system RAM.
                  </span>
                </div>
              )}

              <div className="detail-grid">
                <div className="detail-cell">
                  <span className="detail-label">TPS</span>
                  <span className="detail-value" style={{ color: 'var(--cyan)' }}>
                    {formatNumber(call.tps, 2)} tok/s
                  </span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">TPS Source</span>
                  <span className="detail-value">{call.tps_source ?? 'n/a'}</span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">TTFT</span>
                  <span className="detail-value">{formatMs(call.ttft_ms)}</span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">Generation</span>
                  <span className="detail-value">{formatMs(call.generation_ms)}</span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">Load Time</span>
                  <span className="detail-value">{formatMs(call.load_ms)}</span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">Model VRAM %</span>
                  <span className="detail-value">
                    {call.model_vram_pct !== null ? `${call.model_vram_pct.toFixed(2)}%` : 'n/a'}
                  </span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">Input Tokens</span>
                  <span className="detail-value">{call.input_tokens ?? 'n/a'}</span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">Output Tokens</span>
                  <span className="detail-value">{call.output_tokens ?? 'n/a'}</span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">Agent</span>
                  <span className="detail-value">{call.agent_name ?? 'n/a'}</span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">Task Type</span>
                  <span className="detail-value">{call.task_type ?? 'n/a'}</span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">Started</span>
                  <span className="detail-value">{formatTime(call.started_at)}</span>
                </div>
                <div className="detail-cell">
                  <span className="detail-label">Total Wall</span>
                  <span className="detail-value">{formatMs(call.completed_at - call.started_at)}</span>
                </div>
              </div>

              {call.trace_id && (
                <div>
                  <div className="detail-label" style={{ marginBottom: 4 }}>Trace ID</div>
                  <div className="code-block">{call.trace_id}</div>
                </div>
              )}

              <div>
                <div className="detail-label" style={{ marginBottom: 4 }}>Matched Hardware Samples</div>
                <div className="callout">
                  <span style={{ color: 'var(--text-dim)' }}>
                    Phase 3 will sample GPU util, VRAM, RAM, and temperature every 500 ms via NVML and match them to this call.
                  </span>
                </div>
              </div>

              {call.prompt_text && (
                <div>
                  <div className="detail-label" style={{ marginBottom: 4 }}>Prompt (STORE_PROMPTS=true)</div>
                  <pre className="code-block">{call.prompt_text}</pre>
                </div>
              )}

              {call.response_text && (
                <div>
                  <div className="detail-label" style={{ marginBottom: 4 }}>Response (STORE_PROMPTS=true)</div>
                  <pre className="code-block">{call.response_text}</pre>
                </div>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
}
