import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, BarChart3, CheckCircle2, Cpu, Snowflake, X, XCircle } from 'lucide-react';
import { evaluateCallAlerts } from '../alerts';
import { fetchCallById, formatGiB, formatMs, formatNumber, formatPct, formatTime } from '../api';
import type { AlertThresholds, HardwareSample, InferenceCall } from '../types';
import { StatusBadge } from './LiveCallFeed';

function HardwareMiniChart({ samples }: { samples: HardwareSample[] }) {
  if (samples.length < 2) return null;

  const w = 390;
  const h = 84;
  const padX = 6;
  const padY = 8;
  const iw = w - padX * 2;
  const ih = h - padY * 2;

  const minTs = samples[0].sampled_at;
  const maxTs = samples[samples.length - 1].sampled_at;
  const span = Math.max(maxTs - minTs, 1);
  const getX = (ts: number) => padX + ((ts - minTs) / span) * iw;

  const vramVals = samples
    .map((s) => s.vram_used_mb)
    .filter((v): v is number => v !== null);
  const maxVram = vramVals.length > 0 ? Math.max(...vramVals, 1) * 1.1 : 1;

  const gpuPts = samples
    .filter((s): s is HardwareSample & { gpu_util_pct: number } => s.gpu_util_pct !== null)
    .map((s) => `${getX(s.sampled_at).toFixed(1)},${(padY + ih - (Math.min(100, Math.max(0, s.gpu_util_pct)) / 100) * ih).toFixed(1)}`);

  const vramPts = samples
    .filter((s): s is HardwareSample & { vram_used_mb: number } => s.vram_used_mb !== null)
    .map((s) => `${getX(s.sampled_at).toFixed(1)},${(padY + ih - (s.vram_used_mb / maxVram) * ih).toFixed(1)}`);

  return (
    <div className="hw-mini-chart-wrap">
      <div className="hw-mini-legend mono">
        <span style={{ color: 'var(--cyan)' }}>— GPU %</span>
        <span style={{ color: 'var(--amber)' }}>— VRAM (MiB)</span>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} className="hw-mini-svg" role="img" aria-label="Matched GPU and VRAM samples">
        <line x1={padX} y1={padY + ih} x2={w - padX} y2={padY + ih} stroke="#1a222d" strokeWidth="1" />
        <line x1={padX} y1={padY + ih / 2} x2={w - padX} y2={padY + ih / 2} stroke="#1a222d" strokeWidth="1" strokeDasharray="3 3" />
        {vramPts.length >= 2 && (
          <path d={`M ${vramPts.join(' L ')}`} fill="none" stroke="#f59e0b" strokeWidth="1.75" strokeLinejoin="round" />
        )}
        {gpuPts.length >= 2 && (
          <path d={`M ${gpuPts.join(' L ')}`} fill="none" stroke="#22d3ee" strokeWidth="1.75" strokeLinejoin="round" />
        )}
      </svg>
    </div>
  );
}

function getUnreliableReason(call: InferenceCall): string | null {
  if (call.is_reliable_tps) return null;
  if (call.status !== 'ok') return `Call status is ${call.status}; excluded from TPS averages.`;
  if (call.api_type === 'openai' && call.tps === null) {
    return 'Non-streaming /v1 call has no eval_duration, so TPS is n/a.';
  }
  if (call.output_tokens !== null && call.output_tokens < 15) {
    return `Short reply (${call.output_tokens} output tokens < 15); excluded from default TPS averages.`;
  }
  if (call.generation_ms !== null && call.generation_ms < 150) {
    return `Very short generation window (${Math.round(call.generation_ms)}ms < 150ms); excluded from default TPS averages.`;
  }
  return 'Marked unreliable (e.g. tool-calls-only burst or missing timing/token counts).';
}

function TimingBreakdownBar({ call }: { call: InferenceCall }) {
  const wallMs = Math.max(0, call.completed_at - call.started_at);
  const loadMs = call.load_ms ?? 0;
  const genMs = call.generation_ms ?? 0;
  const ttftRaw = call.ttft_ms ?? 0;
  const prefillWaitMs = call.ttft_ms !== null ? Math.max(0, ttftRaw - loadMs) : 0;
  const total = Math.max(wallMs, loadMs + prefillWaitMs + genMs, 1);

  if (call.load_ms === null && call.ttft_ms === null && call.generation_ms === null) {
    return null;
  }

  const loadPct = (loadMs / total) * 100;
  const prefillPct = (prefillWaitMs / total) * 100;
  const genPct = (genMs / total) * 100;

  return (
    <div className="timing-breakdown">
      <div className="detail-label" style={{ display: 'flex', justifyContent: 'space-between' }}>
        <span>Timing Breakdown</span>
        <span className="mono">{formatMs(wallMs)} wall</span>
      </div>
      <div className="timing-track" role="img" aria-label="Call timing breakdown">
        {loadPct > 0 && (
          <div
            className="timing-seg load"
            style={{ width: `${Math.min(100, loadPct)}%` }}
            title={`Load: ${formatMs(call.load_ms)}`}
          />
        )}
        {prefillPct > 0 && (
          <div
            className="timing-seg prefill"
            style={{ width: `${Math.min(100, prefillPct)}%` }}
            title={`Prefill / TTFT wait: ${formatMs(prefillWaitMs)}`}
          />
        )}
        {genPct > 0 && (
          <div
            className="timing-seg gen"
            style={{ width: `${Math.min(100, genPct)}%` }}
            title={`Generation: ${formatMs(call.generation_ms)}`}
          />
        )}
      </div>
      <div className="timing-legend mono">
        <span className="legend-item">
          <span className="timing-dot load" />
          Load {formatMs(call.load_ms)}
        </span>
        <span className="legend-item">
          <span className="timing-dot prefill" />
          TTFT {formatMs(call.ttft_ms)}
        </span>
        <span className="legend-item">
          <span className="timing-dot gen" />
          Gen {formatMs(call.generation_ms)}
        </span>
      </div>
    </div>
  );
}

interface CallDetailDrawerProps {
  callId: string | null;
  thresholds: AlertThresholds;
  onClose: () => void;
  onOpenBenchmarkRun?: (runId: string) => void;
}

export function CallDetailDrawer({
  callId,
  thresholds,
  onClose,
  onOpenBenchmarkRun,
}: CallDetailDrawerProps) {
  const [call, setCall] = useState<InferenceCall | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const prevFocusRef = useRef<HTMLElement | null>(null);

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
    prevFocusRef.current = document.activeElement as HTMLElement | null;
    closeBtnRef.current?.focus();
    const onKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      prevFocusRef.current?.focus();
    };
  }, [callId, onClose]);

  if (!callId) return null;

  const callAlerts = call ? evaluateCallAlerts(call, thresholds) : null;

  return (
    <div
      className="drawer-backdrop"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-labelledby="call-drawer-title"
    >
      <div className="drawer" onClick={(evt) => evt.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <div id="call-drawer-title" style={{ fontWeight: 600, fontSize: 14 }}>
              {call ? call.model : 'Loading call...'}
            </div>
            <div className="mono" style={{ fontSize: 11, color: 'var(--text-dim)', marginTop: 2 }}>
              {callId}
            </div>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close call details"
          >
            <X size={14} aria-hidden="true" />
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

              {callAlerts?.lowTps && (
                <div className="callout warn">
                  <AlertTriangle size={14} aria-hidden="true" />
                  <span>
                    <strong>Low TPS alert:</strong>{' '}
                    <span className="mono">{formatNumber(call.tps, 2)} tok/s</span> is below your
                    threshold of <span className="mono">{thresholds.minTps} tok/s</span>.
                  </span>
                </div>
              )}

              {callAlerts?.highTtft && (
                <div className="callout warn">
                  <AlertTriangle size={14} aria-hidden="true" />
                  <span>
                    <strong>High TTFT alert:</strong>{' '}
                    <span className="mono">{formatMs(call.ttft_ms)}</span> exceeds your threshold
                    of <span className="mono">{formatMs(thresholds.maxTtftMs)}</span>.
                  </span>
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

              {!call.is_reliable_tps && (
                <div className="callout warn">
                  <AlertTriangle size={14} aria-hidden="true" />
                  <span>{getUnreliableReason(call)}</span>
                </div>
              )}

              <TimingBreakdownBar call={call} />

              {call.benchmark_run_id && (
                <div className="benchmark-context-box">
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                    <span className="detail-label" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                      <BarChart3 size={11} aria-hidden="true" />
                      <span>Benchmark Trial Context</span>
                    </span>
                    {onOpenBenchmarkRun && (
                      <button
                        type="button"
                        className="btn-ghost"
                        onClick={() => onOpenBenchmarkRun(call.benchmark_run_id!)}
                      >
                        Open benchmark
                      </button>
                    )}
                  </div>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                    run: {call.benchmark_run_id}
                    {call.benchmark_prompt ? ` · ${call.benchmark_prompt.prompt_set} / ${call.benchmark_prompt.task_type ?? 'general'}` : ''}
                  </div>
                  {call.benchmark_prompt && (
                    <pre className="code-block" style={{ maxHeight: 110 }}>
                      {call.benchmark_prompt.prompt_text}
                    </pre>
                  )}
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
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 6 }}>
                  <div className="detail-label" style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    <Cpu size={11} aria-hidden="true" />
                    <span>Matched Hardware Samples</span>
                  </div>
                  <span className="badge">{call.hardware_summary?.sample_count ?? 0} samples</span>
                </div>

                {!call.hardware_samples || call.hardware_samples.length === 0 ? (
                  <div className="callout">
                    <span style={{ color: 'var(--text-dim)' }}>
                      No hardware samples matched this call window (<span className="mono">n/a</span>).
                    </span>
                  </div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                    <div className="detail-grid">
                      <div className="detail-cell">
                        <span className="detail-label">GPU avg / peak</span>
                        <span className="detail-value" style={{ color: 'var(--cyan)' }}>
                          {formatPct(call.hardware_summary?.avg_gpu_util_pct, 0)} /{' '}
                          {formatPct(call.hardware_summary?.max_gpu_util_pct, 0)}
                        </span>
                      </div>
                      <div className="detail-cell">
                        <span className="detail-label">VRAM avg / peak</span>
                        <span className="detail-value" style={{ color: 'var(--amber)' }}>
                          {formatGiB(call.hardware_summary?.avg_vram_used_mb, 2)} /{' '}
                          {formatGiB(call.hardware_summary?.max_vram_used_mb, 2)}
                        </span>
                      </div>
                      <div className="detail-cell">
                        <span className="detail-label">RAM avg / peak</span>
                        <span className="detail-value">
                          {formatGiB(call.hardware_summary?.avg_ram_used_mb, 1)} /{' '}
                          {formatGiB(call.hardware_summary?.max_ram_used_mb, 1)}
                        </span>
                      </div>
                      <div className="detail-cell">
                        <span className="detail-label">Temp avg / peak</span>
                        <span className="detail-value">
                          {call.hardware_summary?.avg_temperature_c != null
                            ? `${call.hardware_summary.avg_temperature_c.toFixed(1)}°C`
                            : 'n/a'}{' '}
                          /{' '}
                          {call.hardware_summary?.max_temperature_c != null
                            ? `${call.hardware_summary.max_temperature_c.toFixed(1)}°C`
                            : 'n/a'}
                        </span>
                      </div>
                    </div>

                    <HardwareMiniChart samples={call.hardware_samples} />

                    <div className="hw-table-scroll">
                      <table className="data-table hw-mini-table">
                        <thead>
                          <tr>
                            <th>Time</th>
                            <th className="num">GPU %</th>
                            <th className="num">VRAM</th>
                            <th className="num">RAM</th>
                            <th className="num">Temp</th>
                          </tr>
                        </thead>
                        <tbody>
                          {call.hardware_samples.map((s, idx) => (
                            <tr key={s.id ?? `${s.sampled_at}-${idx}`}>
                              <td className="mono" style={{ color: 'var(--text-dim)' }}>
                                {formatTime(s.sampled_at)}
                              </td>
                              <td className="num mono">{formatPct(s.gpu_util_pct, 0)}</td>
                              <td className="num mono">{formatGiB(s.vram_used_mb, 2)}</td>
                              <td className="num mono">{formatGiB(s.ram_used_mb, 1)}</td>
                              <td className="num mono">
                                {s.temperature_c != null ? `${s.temperature_c.toFixed(1)}°C` : 'n/a'}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    <div style={{ fontSize: 11, color: 'var(--text-dim)' }}>
                      Samples reflect total machine load during this call&apos;s window (including overlapping calls).
                    </div>
                  </div>
                )}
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
