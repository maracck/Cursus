import { useMemo, useState } from 'react';
import { AlertTriangle, LineChart } from 'lucide-react';
import { evaluateCallAlerts } from '../alerts';
import { formatGiB, formatMs, formatNumber, formatPct, formatTime } from '../api';
import type { AlertThresholds, HardwareReading, TimelinePoint } from '../types';

interface TimelineChartProps {
  timeline: TimelinePoint[];
  hardwareSamples: HardwareReading[];
  vramTotalMb: number | null;
  thresholds: AlertThresholds;
  onSelectCall: (callId: string) => void;
}

type TimeWindow = '5m' | '15m' | 'all';

const VIEW_W = 920;
const VIEW_H = 236;
const PAD_L = 46;
const PAD_R = 46;
const PAD_T = 18;
const PAD_B = 28;
const INNER_W = VIEW_W - PAD_L - PAD_R;
const INNER_H = VIEW_H - PAD_T - PAD_B;

const WINDOW_MS: Record<TimeWindow, number | null> = {
  '5m': 5 * 60 * 1000,
  '15m': 15 * 60 * 1000,
  all: null,
};

export function TimelineChart({
  timeline,
  hardwareSamples,
  vramTotalMb,
  thresholds,
  onSelectCall,
}: TimelineChartProps) {
  const [windowKey, setWindowKey] = useState<TimeWindow>('all');
  const [hoveredCallId, setHoveredCallId] = useState<string | null>(null);
  const [hoveredSampleIdx, setHoveredSampleIdx] = useState<number | null>(null);

  const callPoints = useMemo(
    () => timeline.filter((pt) => pt.tps !== null || pt.model_vram_pct !== null),
    [timeline],
  );

  const { minTs, maxTs, filteredCalls, filteredSamples, effectiveVramTotalMb } = useMemo(() => {
    const inferredTotal =
      vramTotalMb ??
      hardwareSamples.find((s) => s.vram_total_mb != null && s.vram_total_mb > 0)?.vram_total_mb ??
      null;

    const allTimestamps: number[] = [];
    for (const pt of callPoints) {
      allTimestamps.push(pt.started_at);
    }
    for (const s of hardwareSamples) {
      allTimestamps.push(s.sampled_at);
    }

    if (allTimestamps.length === 0) {
      return {
        minTs: 0,
        maxTs: 0,
        filteredCalls: [] as TimelinePoint[],
        filteredSamples: [] as HardwareReading[],
        effectiveVramTotalMb: inferredTotal,
      };
    }

    const latestTs = Math.max(...allTimestamps);
    const windowMs = WINDOW_MS[windowKey];
    const cutoff = windowMs !== null ? latestTs - windowMs : null;

    const fCalls =
      cutoff !== null ? callPoints.filter((pt) => pt.started_at >= cutoff) : callPoints;
    const fSamples =
      cutoff !== null ? hardwareSamples.filter((s) => s.sampled_at >= cutoff) : hardwareSamples;

    const visibleTimestamps: number[] = [
      ...fCalls.map((pt) => pt.started_at),
      ...fSamples.map((s) => s.sampled_at),
    ];

    const lo = visibleTimestamps.length > 0 ? Math.min(...visibleTimestamps) : latestTs;
    const hi = visibleTimestamps.length > 0 ? Math.max(...visibleTimestamps) : latestTs;

    return {
      minTs: lo,
      maxTs: hi,
      filteredCalls: fCalls,
      filteredSamples: fSamples,
      effectiveVramTotalMb: inferredTotal,
    };
  }, [callPoints, hardwareSamples, vramTotalMb, windowKey]);

  const timeSpan = Math.max(maxTs - minTs, 1);
  const getX = (ts: number) => {
    if (maxTs === minTs) return PAD_L + INNER_W / 2;
    return PAD_L + ((ts - minTs) / timeSpan) * INNER_W;
  };

  const tpsValues = filteredCalls.map((p) => p.tps).filter((v): v is number => v !== null);
  const maxTps = Math.max(...tpsValues, 20) * 1.15;
  const getTpsY = (tps: number) => PAD_T + INNER_H - (tps / maxTps) * INNER_H;
  const getPctY = (pct: number) =>
    PAD_T + INNER_H - (Math.min(100, Math.max(0, pct)) / 100) * INNER_H;

  const tpsPathSegments = filteredCalls
    .filter((pt): pt is TimelinePoint & { tps: number } => pt.tps !== null)
    .map((pt) => `${getX(pt.started_at).toFixed(1)},${getTpsY(pt.tps).toFixed(1)}`);

  const hasGpuVramSeries =
    effectiveVramTotalMb !== null &&
    effectiveVramTotalMb > 0 &&
    filteredSamples.some((s) => s.vram_used_mb !== null);

  const gpuVramCoords = hasGpuVramSeries
    ? filteredSamples
        .filter((s): s is HardwareReading & { vram_used_mb: number } => s.vram_used_mb !== null)
        .map((s) => {
          const pct = Math.min(100, Math.max(0, (s.vram_used_mb / effectiveVramTotalMb!) * 100));
          return { x: getX(s.sampled_at), y: getPctY(pct) };
        })
    : [];

  const fallbackModelVramSegments = !hasGpuVramSeries
    ? filteredCalls
        .filter((pt): pt is TimelinePoint & { model_vram_pct: number } => pt.model_vram_pct !== null)
        .map((pt) => `${getX(pt.started_at).toFixed(1)},${getPctY(pt.model_vram_pct).toFixed(1)}`)
    : [];

  const gpuUtilCoords = filteredSamples
    .filter((s): s is HardwareReading & { gpu_util_pct: number } => s.gpu_util_pct !== null)
    .map((s) => `${getX(s.sampled_at).toFixed(1)},${getPctY(s.gpu_util_pct).toFixed(1)}`);

  const hoveredCall =
    hoveredCallId !== null ? filteredCalls.find((pt) => pt.id === hoveredCallId) ?? null : null;
  const hoveredCallAlerts = hoveredCall ? evaluateCallAlerts(hoveredCall, thresholds) : null;
  const showMinTpsLine =
    thresholds.enabled && thresholds.minTps > 0 && thresholds.minTps < maxTps;
  const hoveredSample =
    hoveredCall === null && hoveredSampleIdx !== null
      ? filteredSamples[hoveredSampleIdx] ?? null
      : null;

  const hasAnyData = filteredCalls.length > 0 || filteredSamples.length > 0;

  const handleSvgMouseMove = (evt: React.MouseEvent<SVGSVGElement>) => {
    if (filteredSamples.length === 0) return;
    const rect = evt.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    const svgX = ((evt.clientX - rect.left) / rect.width) * VIEW_W;
    if (svgX < PAD_L || svgX > VIEW_W - PAD_R) {
      setHoveredSampleIdx(null);
      return;
    }
    const targetTs = minTs + ((svgX - PAD_L) / INNER_W) * timeSpan;
    let bestIdx = 0;
    let bestDist = Infinity;
    for (let i = 0; i < filteredSamples.length; i += 1) {
      const dist = Math.abs(filteredSamples[i].sampled_at - targetTs);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
    setHoveredSampleIdx(bestIdx);
  };

  const gpuVramLinePath =
    gpuVramCoords.length >= 2
      ? `M ${gpuVramCoords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(' L ')}`
      : null;
  const gpuVramAreaPath =
    gpuVramCoords.length >= 2
      ? `${gpuVramLinePath} L ${gpuVramCoords[gpuVramCoords.length - 1].x.toFixed(1)},${(PAD_T + INNER_H).toFixed(1)} L ${gpuVramCoords[0].x.toFixed(1)},${(PAD_T + INNER_H).toFixed(1)} Z`
      : null;

  const axisTicks = maxTs === minTs ? [minTs] : [minTs, minTs + timeSpan / 2, maxTs];

  return (
    <section className="panel" aria-label="TPS, VRAM, and GPU utilization over time">
      <div className="panel-header">
        <h2 className="panel-title">
          <LineChart size={13} aria-hidden="true" />
          <span>TPS, VRAM &amp; GPU Over Time (Shared Axis)</span>
        </h2>
        <div className="panel-meta">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#22d3ee' }} />
            <span>TPS (tok/s)</span>
          </span>
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#f59e0b' }} />
            <span>{hasGpuVramSeries ? 'GPU VRAM (%)' : 'Model VRAM (%)'}</span>
          </span>
          <span className="legend-item">
            <span className="legend-swatch dashed-slate" />
            <span>GPU Util (%)</span>
          </span>
          <div className="window-pills" role="group" aria-label="Timeline window">
            {(['5m', '15m', 'all'] as const).map((key) => (
              <button
                key={key}
                type="button"
                className={`window-pill ${windowKey === key ? 'active' : ''}`}
                aria-pressed={windowKey === key}
                onClick={() => setWindowKey(key)}
              >
                {key === 'all' ? 'All' : key}
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="timeline-body">
        {!hasAnyData ? (
          <div className="empty-state">
            Waiting for hardware samples or completed calls. Send a request through the proxy (
            <span className="mono">127.0.0.1:8787</span>) to plot TPS and hardware load.
          </div>
        ) : (
          <>
            <svg
              className="timeline-svg"
              viewBox={`0 0 ${VIEW_W} ${VIEW_H}`}
              role="img"
              aria-label="Shared-axis TPS, GPU VRAM, and GPU utilization timeline"
              onMouseMove={handleSvgMouseMove}
              onMouseLeave={() => {
                setHoveredSampleIdx(null);
                setHoveredCallId(null);
              }}
            >
              {/* Horizontal grid lines */}
              {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                const y = PAD_T + INNER_H * (1 - frac);
                const tpsLabel = Math.round(maxTps * frac);
                const pctLabel = `${Math.round(frac * 100)}%`;
                return (
                  <g key={frac}>
                    <line
                      x1={PAD_L}
                      y1={y}
                      x2={VIEW_W - PAD_R}
                      y2={y}
                      stroke="#1a222d"
                      strokeWidth="1"
                    />
                    <text
                      x={PAD_L - 8}
                      y={y + 3}
                      textAnchor="end"
                      fill="#5e6d80"
                      fontSize="10"
                      fontFamily="JetBrains Mono, Consolas, monospace"
                    >
                      {tpsLabel}
                    </text>
                    <text
                      x={VIEW_W - PAD_R + 8}
                      y={y + 3}
                      textAnchor="start"
                      fill="#5e6d80"
                      fontSize="10"
                      fontFamily="JetBrains Mono, Consolas, monospace"
                    >
                      {pctLabel}
                    </text>
                  </g>
                );
              })}

              {/* GPU VRAM % shaded area + line */}
              {gpuVramAreaPath && (
                <path d={gpuVramAreaPath} fill="#f59e0b" fillOpacity="0.1" />
              )}
              {gpuVramLinePath && (
                <path
                  d={gpuVramLinePath}
                  fill="none"
                  stroke="#f59e0b"
                  strokeWidth="1.75"
                  strokeLinejoin="round"
                />
              )}

              {/* Fallback Model VRAM % dashed line when NVML total is unavailable */}
              {fallbackModelVramSegments.length >= 2 && (
                <path
                  d={`M ${fallbackModelVramSegments.join(' L ')}`}
                  fill="none"
                  stroke="#f59e0b"
                  strokeWidth="1.75"
                  strokeDasharray="5 4"
                  strokeLinejoin="round"
                />
              )}

              {/* GPU Util % dashed slate line */}
              {gpuUtilCoords.length >= 2 && (
                <path
                  d={`M ${gpuUtilCoords.join(' L ')}`}
                  fill="none"
                  stroke="#8b9bb0"
                  strokeWidth="1.5"
                  strokeDasharray="4 3"
                  strokeLinejoin="round"
                />
              )}

              {/* TPS line */}
              {tpsPathSegments.length >= 2 && (
                <path
                  d={`M ${tpsPathSegments.join(' L ')}`}
                  fill="none"
                  stroke="#22d3ee"
                  strokeWidth="2"
                  strokeLinejoin="round"
                  strokeLinecap="round"
                />
              )}

              {/* Hover crosshair for nearest hardware sample */}
              {hoveredSample && (
                <line
                  x1={getX(hoveredSample.sampled_at)}
                  y1={PAD_T}
                  x2={getX(hoveredSample.sampled_at)}
                  y2={PAD_T + INNER_H}
                  stroke="#2b3748"
                  strokeWidth="1"
                  strokeDasharray="2 2"
                />
              )}

              {/* Horizontal Min TPS threshold line */}
              {showMinTpsLine && (
                <g aria-hidden="true">
                  <line
                    x1={PAD_L}
                    y1={getTpsY(thresholds.minTps)}
                    x2={VIEW_W - PAD_R}
                    y2={getTpsY(thresholds.minTps)}
                    stroke="#f59e0b"
                    strokeOpacity="0.65"
                    strokeWidth="1.25"
                    strokeDasharray="6 4"
                  />
                  <text
                    x={PAD_L + 6}
                    y={Math.max(PAD_T + 10, getTpsY(thresholds.minTps) - 4)}
                    fill="#f59e0b"
                    fontSize="10"
                    fontFamily="JetBrains Mono, Consolas, monospace"
                  >
                    min {thresholds.minTps} t/s
                  </text>
                </g>
              )}

              {/* Call Points */}
              {filteredCalls.map((pt) => {
                const x = getX(pt.started_at);
                const isHovered = hoveredCallId === pt.id;
                const alerts = evaluateCallAlerts(pt, thresholds);
                const alertLabels: string[] = [];
                if (alerts.lowTps) alertLabels.push('low TPS');
                if (alerts.highTtft) alertLabels.push('high TTFT');
                const ariaLabel = `${pt.model} at ${formatTime(pt.started_at)}, TPS ${formatNumber(pt.tps, 1)}, TTFT ${formatMs(pt.ttft_ms)}${alertLabels.length ? `, alert: ${alertLabels.join(' and ')}` : ''}. Press Enter for details.`;
                return (
                  <g
                    key={pt.id}
                    tabIndex={0}
                    role="button"
                    aria-label={ariaLabel}
                    className="chart-point"
                    style={{ cursor: 'pointer' }}
                    onMouseEnter={() => setHoveredCallId(pt.id)}
                    onMouseLeave={() => setHoveredCallId(null)}
                    onFocus={() => setHoveredCallId(pt.id)}
                    onBlur={() => setHoveredCallId(null)}
                    onClick={() => onSelectCall(pt.id)}
                    onKeyDown={(evt) => {
                      if (evt.key === 'Enter' || evt.key === ' ') {
                        evt.preventDefault();
                        onSelectCall(pt.id);
                      }
                    }}
                  >
                    {isHovered && (
                      <line
                        x1={x}
                        y1={PAD_T}
                        x2={x}
                        y2={PAD_T + INNER_H}
                        stroke={alerts.hasAny ? '#f59e0b' : '#22d3ee'}
                        strokeOpacity="0.45"
                        strokeWidth="1"
                      />
                    )}
                    {pt.tps !== null && (
                      <circle
                        cx={x}
                        cy={getTpsY(pt.tps)}
                        r={isHovered ? 5.5 : alerts.hasAny ? 4.5 : 3.5}
                        fill={
                          alerts.hasAny
                            ? '#f59e0b'
                            : pt.is_reliable_tps
                              ? '#22d3ee'
                              : '#080b0f'
                        }
                        stroke={alerts.hasAny ? '#f59e0b' : '#22d3ee'}
                        strokeWidth="1.75"
                      />
                    )}
                    {!hasGpuVramSeries && pt.model_vram_pct !== null && (
                      <circle
                        cx={x}
                        cy={getPctY(pt.model_vram_pct)}
                        r={isHovered ? 4.5 : 3}
                        fill="#f59e0b"
                      />
                    )}
                    <rect x={x - 9} y={PAD_T} width={18} height={INNER_H} fill="transparent" />
                  </g>
                );
              })}

              {/* X-axis timestamps */}
              {axisTicks.map((ts, idx) => {
                const isSingle = axisTicks.length === 1;
                const textAnchor = isSingle
                  ? 'middle'
                  : idx === 0
                    ? 'start'
                    : idx === axisTicks.length - 1
                      ? 'end'
                      : 'middle';
                return (
                  <text
                    key={`${idx}-${ts}`}
                    x={getX(ts)}
                    y={VIEW_H - 8}
                    textAnchor={textAnchor}
                    fill="#5e6d80"
                    fontSize="10"
                    fontFamily="JetBrains Mono, Consolas, monospace"
                  >
                    {formatTime(ts)}
                  </text>
                );
              })}
            </svg>

            {hoveredCall && (
              <div className="chart-tooltip mono">
                <div style={{ color: 'var(--text)', fontWeight: 600 }}>
                  {hoveredCall.model}
                  {hoveredCall.quantization ? ` · ${hoveredCall.quantization}` : ''}
                </div>
                <div style={{ color: 'var(--text-muted)' }}>
                  {hoveredCall.task_type ?? 'untagged'} · {formatTime(hoveredCall.started_at)}
                </div>
                <div style={{ color: 'var(--cyan)' }}>
                  TPS: {formatNumber(hoveredCall.tps, 2)} tok/s
                  {hoveredCall.is_reliable_tps ? '' : ' (unreliable)'}
                </div>
                <div style={{ color: 'var(--amber)' }}>
                  Model VRAM:{' '}
                  {hoveredCall.model_vram_pct !== null
                    ? `${hoveredCall.model_vram_pct.toFixed(1)}%`
                    : 'n/a'}
                </div>
                <div style={{ color: 'var(--text-muted)' }}>
                  TTFT: {formatMs(hoveredCall.ttft_ms)}
                  {hoveredCall.is_cold_start ? ' (cold)' : ''}
                </div>
                <div style={{ color: 'var(--text-muted)', borderTop: '1px solid var(--border)', paddingTop: 3 }}>
                  GPU: {formatPct(hoveredCall.avg_gpu_util_pct, 0)} · Peak VRAM:{' '}
                  {formatGiB(hoveredCall.max_vram_used_mb, 2)} · Temp:{' '}
                  {hoveredCall.avg_temperature_c != null
                    ? `${hoveredCall.avg_temperature_c.toFixed(1)}°C`
                    : 'n/a'}
                </div>
                {hoveredCallAlerts?.hasAny && (
                  <div
                    style={{
                      color: 'var(--amber)',
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: 5,
                      borderTop: '1px solid var(--amber-border)',
                      paddingTop: 3,
                    }}
                  >
                    <AlertTriangle size={11} aria-hidden="true" />
                    <span>
                      Alert:{' '}
                      {[
                        hoveredCallAlerts.lowTps ? `Low TPS (< ${thresholds.minTps})` : null,
                        hoveredCallAlerts.highTtft
                          ? `High TTFT (> ${formatMs(thresholds.maxTtftMs)})`
                          : null,
                      ]
                        .filter(Boolean)
                        .join(', ')}
                    </span>
                  </div>
                )}
              </div>
            )}

            {hoveredSample && (
              <div className="chart-tooltip mono">
                <div style={{ color: 'var(--text)', fontWeight: 600 }}>
                  Hardware · {formatTime(hoveredSample.sampled_at)}
                </div>
                <div style={{ color: 'var(--text-muted)' }}>
                  GPU Util: {formatPct(hoveredSample.gpu_util_pct, 0)}
                </div>
                <div style={{ color: 'var(--amber)' }}>
                  VRAM: {formatGiB(hoveredSample.vram_used_mb, 2)}
                  {effectiveVramTotalMb != null ? ` / ${formatGiB(effectiveVramTotalMb, 1)}` : ''}
                </div>
                <div style={{ color: 'var(--text-muted)' }}>
                  RAM: {formatGiB(hoveredSample.ram_used_mb, 1)}
                </div>
                <div style={{ color: 'var(--text-muted)' }}>
                  Temp:{' '}
                  {hoveredSample.temperature_c != null
                    ? `${hoveredSample.temperature_c.toFixed(1)} °C`
                    : 'n/a'}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
}
