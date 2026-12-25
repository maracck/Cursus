import { useState } from 'react';
import { LineChart } from 'lucide-react';
import { formatMs, formatNumber, formatTime } from '../api';
import type { TimelinePoint } from '../types';

interface TimelineChartProps {
  timeline: TimelinePoint[];
  onSelectCall: (callId: string) => void;
}

const VIEW_W = 920;
const VIEW_H = 220;
const PAD_L = 46;
const PAD_R = 46;
const PAD_T = 18;
const PAD_B = 28;
const INNER_W = VIEW_W - PAD_L - PAD_R;
const INNER_H = VIEW_H - PAD_T - PAD_B;

export function TimelineChart({ timeline, onSelectCall }: TimelineChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const points = timeline.filter((pt) => pt.tps !== null || pt.model_vram_pct !== null);
  const tpsValues = points.map((p) => p.tps).filter((v): v is number => v !== null);
  const maxTps = Math.max(...tpsValues, 20) * 1.15;

  const getX = (index: number) => {
    if (points.length <= 1) return PAD_L + INNER_W / 2;
    return PAD_L + (index / (points.length - 1)) * INNER_W;
  };
  const getTpsY = (tps: number) => PAD_T + INNER_H - (tps / maxTps) * INNER_H;
  const getVramY = (pct: number) => PAD_T + INNER_H - (Math.min(100, Math.max(0, pct)) / 100) * INNER_H;

  const tpsPathSegments = points
    .map((pt, i) => (pt.tps !== null ? `${getX(i).toFixed(1)},${getTpsY(pt.tps).toFixed(1)}` : null))
    .filter((seg): seg is string => seg !== null);

  const vramPathSegments = points
    .map((pt, i) =>
      pt.model_vram_pct !== null
        ? `${getX(i).toFixed(1)},${getVramY(pt.model_vram_pct).toFixed(1)}`
        : null,
    )
    .filter((seg): seg is string => seg !== null);

  const hovered = hoveredIdx !== null ? points[hoveredIdx] ?? null : null;

  return (
    <section className="panel" aria-label="TPS and Model VRAM over time">
      <div className="panel-header">
        <h2 className="panel-title">
          <LineChart size={13} aria-hidden="true" />
          <span>TPS &amp; Model VRAM Share Over Time (Shared Axis)</span>
        </h2>
        <div className="panel-meta">
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#22d3ee' }} />
            <span>TPS (tok/s)</span>
          </span>
          <span className="legend-item">
            <span className="legend-swatch dashed" />
            <span>Model VRAM (%)</span>
          </span>
        </div>
      </div>

      <div className="timeline-body">
        {points.length === 0 ? (
          <div className="empty-state">
            Waiting for completed calls. Send a request through the proxy (<span className="mono">127.0.0.1:8787</span>) to plot TPS and VRAM share.
          </div>
        ) : (
          <>
            <svg className="timeline-svg" viewBox={`0 0 ${VIEW_W} ${VIEW_H}`} role="img" aria-label="Shared-axis TPS and Model VRAM timeline">
              {/* Horizontal grid lines */}
              {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
                const y = PAD_T + INNER_H * (1 - frac);
                const tpsLabel = Math.round(maxTps * frac);
                const vramLabel = `${Math.round(frac * 100)}%`;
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
                      {vramLabel}
                    </text>
                  </g>
                );
              })}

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

              {/* VRAM % dashed line */}
              {vramPathSegments.length >= 2 && (
                <path
                  d={`M ${vramPathSegments.join(' L ')}`}
                  fill="none"
                  stroke="#f59e0b"
                  strokeWidth="1.75"
                  strokeDasharray="5 4"
                  strokeLinejoin="round"
                />
              )}

              {/* Points */}
              {points.map((pt, i) => {
                const x = getX(i);
                const isHovered = hoveredIdx === i;
                return (
                  <g
                    key={pt.id}
                    style={{ cursor: 'pointer' }}
                    onMouseEnter={() => setHoveredIdx(i)}
                    onMouseLeave={() => setHoveredIdx(null)}
                    onClick={() => onSelectCall(pt.id)}
                  >
                    {isHovered && (
                      <line
                        x1={x}
                        y1={PAD_T}
                        x2={x}
                        y2={PAD_T + INNER_H}
                        stroke="#2b3748"
                        strokeWidth="1"
                      />
                    )}
                    {pt.tps !== null && (
                      <circle
                        cx={x}
                        cy={getTpsY(pt.tps)}
                        r={isHovered ? 5.5 : 3.5}
                        fill={pt.is_reliable_tps ? '#22d3ee' : '#080b0f'}
                        stroke="#22d3ee"
                        strokeWidth="1.75"
                      />
                    )}
                    {pt.model_vram_pct !== null && (
                      <circle
                        cx={x}
                        cy={getVramY(pt.model_vram_pct)}
                        r={isHovered ? 4.5 : 3}
                        fill="#f59e0b"
                      />
                    )}
                    {/* Invisible hit column for easier hovering */}
                    <rect
                      x={x - 10}
                      y={PAD_T}
                      width={20}
                      height={INNER_H}
                      fill="transparent"
                    />
                  </g>
                );
              })}

              {/* X-axis timestamps */}
              {[0, Math.floor((points.length - 1) / 2), points.length - 1]
                .filter((val, idx, arr) => val >= 0 && arr.indexOf(val) === idx)
                .map((idx) => (
                  <text
                    key={idx}
                    x={getX(idx)}
                    y={VIEW_H - 8}
                    textAnchor={idx === 0 ? 'start' : idx === points.length - 1 ? 'end' : 'middle'}
                    fill="#5e6d80"
                    fontSize="10"
                    fontFamily="JetBrains Mono, Consolas, monospace"
                  >
                    {formatTime(points[idx].started_at)}
                  </text>
                ))}
            </svg>

            {hovered && (
              <div className="chart-tooltip mono">
                <div style={{ color: 'var(--text)', fontWeight: 600 }}>
                  {hovered.model}
                  {hovered.quantization ? ` · ${hovered.quantization}` : ''}
                </div>
                <div style={{ color: 'var(--text-muted)' }}>
                  {hovered.task_type ?? 'untagged'} · {formatTime(hovered.started_at)}
                </div>
                <div style={{ color: 'var(--cyan)' }}>
                  TPS: {formatNumber(hovered.tps, 2)} tok/s{hovered.is_reliable_tps ? '' : ' (unreliable)'}
                </div>
                <div style={{ color: 'var(--amber)' }}>
                  VRAM share: {hovered.model_vram_pct !== null ? `${hovered.model_vram_pct.toFixed(1)}%` : 'n/a'}
                </div>
                <div style={{ color: 'var(--text-muted)' }}>
                  TTFT: {formatMs(hovered.ttft_ms)}{hovered.is_cold_start ? ' (cold)' : ''}
                </div>
              </div>
            )}
          </>
        )}
      </div>
    </section>
  );
}
