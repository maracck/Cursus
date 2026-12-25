import { AlertTriangle, Clock, Cpu, Gauge, HardDrive, Zap } from 'lucide-react';
import { formatMs, formatNumber } from '../api';
import { useAnimatedNumber } from '../hooks/useAnimatedNumber';
import type { MetricsPayload, SystemStatus } from '../types';

interface MetricTilesProps {
  metrics: MetricsPayload;
  system: SystemStatus;
  activeCallCount: number;
}

interface SparklineProps {
  values: number[];
  color: string;
  label: string;
}

function Sparkline({ values, color, label }: SparklineProps) {
  if (values.length < 2) {
    return (
      <svg className="sparkline" viewBox="0 0 180 30" role="img" aria-label={label}>
        <line
          x1="0"
          y1="24"
          x2="180"
          y2="24"
          stroke="#1e2733"
          strokeWidth="1"
          strokeDasharray="3 3"
        />
      </svg>
    );
  }

  const max = Math.max(...values, 1);
  const min = Math.min(...values, 0);
  const span = Math.max(max - min, 1);
  const stepX = 180 / (values.length - 1);

  const pts = values.map((v, i) => {
    const x = i * stepX;
    const y = 26 - ((v - min) / span) * 20;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  });

  const linePath = `M ${pts.join(' L ')}`;
  const areaPath = `${linePath} L 180,30 L 0,30 Z`;

  return (
    <svg className="sparkline" viewBox="0 0 180 30" preserveAspectRatio="none" role="img" aria-label={label}>
      <path d={areaPath} fill={color} fillOpacity="0.1" />
      <path d={linePath} fill="none" stroke={color} strokeWidth="1.75" strokeLinejoin="round" strokeLinecap="round" />
    </svg>
  );
}

export function MetricTiles({ metrics, system, activeCallCount }: MetricTilesProps) {
  const { summary, timeline } = metrics;

  const tpsTarget = summary.latest_tps ?? summary.avg_tps;
  const animatedTps = useAnimatedNumber(tpsTarget);

  const ttftTarget = summary.latest_ttft_ms ?? summary.warm_avg_ttft_ms;
  const animatedTtft = useAnimatedNumber(ttftTarget);

  const tpsSeries = timeline
    .filter((pt) => pt.is_reliable_tps && pt.tps !== null)
    .slice(-20)
    .map((pt) => pt.tps as number);

  const ttftSeries = timeline
    .filter((pt) => !pt.is_cold_start && pt.ttft_ms !== null)
    .slice(-20)
    .map((pt) => pt.ttft_ms as number);

  const loadedModel = system.loaded_models[0] ?? null;
  const vramPct = loadedModel?.model_vram_pct ?? null;
  const animatedVramPct = useAnimatedNumber(vramPct);
  const vramSpilling = vramPct !== null && vramPct < 100;

  const hw = system.hardware;

  return (
    <section className="kpi-grid" aria-label="Live performance metrics">
      {/* TPS Tile */}
      <div className="kpi-tile">
        <div className="kpi-top">
          <span className="kpi-label">
            <Zap size={13} color="var(--cyan)" aria-hidden="true" />
            <span>TPS (Live)</span>
          </span>
          <span className="kpi-tag">
            {activeCallCount > 0 ? `${activeCallCount} active` : `${summary.reliable_calls} reliable`}
          </span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value cyan">{formatNumber(animatedTps, 1)}</span>
          <span className="kpi-unit">tok/s</span>
        </div>
        <Sparkline values={tpsSeries} color="#22d3ee" label="Recent reliable TPS sparkline" />
        <div className="kpi-sub mono">
          <span>avg {formatNumber(summary.avg_tps, 1)}</span>
          <span>med {formatNumber(summary.median_tps, 1)}</span>
        </div>
      </div>

      {/* TTFT Tile */}
      <div className="kpi-tile">
        <div className="kpi-top">
          <span className="kpi-label">
            <Clock size={13} color="var(--text-muted)" aria-hidden="true" />
            <span>TTFT (Warm)</span>
          </span>
          <span className="kpi-tag">{summary.cold_start_count} cold</span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value">{formatMs(animatedTtft)}</span>
        </div>
        <Sparkline values={ttftSeries} color="#8b9bb0" label="Recent warm TTFT sparkline" />
        <div className="kpi-sub mono">
          <span>warm avg {formatMs(summary.warm_avg_ttft_ms)}</span>
          <span>load {formatMs(summary.avg_load_ms)}</span>
        </div>
      </div>

      {/* VRAM Tile */}
      <div className="kpi-tile">
        <div className="kpi-top">
          <span className="kpi-label">
            <HardDrive size={13} color={vramSpilling ? 'var(--amber)' : 'var(--cyan)'} aria-hidden="true" />
            <span>Model VRAM</span>
          </span>
          {vramSpilling ? (
            <span className="badge warn">
              <AlertTriangle size={10} aria-hidden="true" />
              <span>RAM spill</span>
            </span>
          ) : (
            <span className="kpi-tag">Phase 3: NVML</span>
          )}
        </div>
        <div className="kpi-value-row">
          <span className={`kpi-value ${vramSpilling ? 'amber' : ''}`}>
            {animatedVramPct !== null ? `${animatedVramPct.toFixed(1)}` : 'n/a'}
          </span>
          {animatedVramPct !== null && <span className="kpi-unit">%</span>}
        </div>
        <div className="gauge-track" role="progressbar" aria-valuenow={vramPct ?? 0} aria-valuemin={0} aria-valuemax={100}>
          <div
            className={`gauge-fill ${vramSpilling ? 'amber' : 'cyan'}`}
            style={{ width: `${Math.min(100, Math.max(0, vramPct ?? 0))}%` }}
          />
        </div>
        <div className="kpi-sub mono">
          <span>{loadedModel ? loadedModel.name : 'no model loaded'}</span>
          <span>
            {loadedModel?.size_vram_mb != null ? `${(loadedModel.size_vram_mb / 1024).toFixed(2)} GiB` : 'n/a'}
          </span>
        </div>
      </div>

      {/* GPU Tile */}
      <div className="kpi-tile">
        <div className="kpi-top">
          <span className="kpi-label">
            <Gauge size={13} color="var(--text-muted)" aria-hidden="true" />
            <span>GPU / Temp</span>
          </span>
          <span className="kpi-tag">{system.poller_active ? '500ms' : 'Phase 3'}</span>
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value">
            {hw?.gpu_util_pct != null ? `${hw.gpu_util_pct.toFixed(0)}` : 'n/a'}
          </span>
          {hw?.gpu_util_pct != null && <span className="kpi-unit">%</span>}
        </div>
        <div className="gauge-track" role="progressbar" aria-valuenow={hw?.gpu_util_pct ?? 0} aria-valuemin={0} aria-valuemax={100}>
          <div
            className="gauge-fill cyan"
            style={{ width: `${Math.min(100, Math.max(0, hw?.gpu_util_pct ?? 0))}%` }}
          />
        </div>
        <div className="kpi-sub mono">
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
            <Cpu size={11} aria-hidden="true" />
            {hw?.temperature_c != null ? `${hw.temperature_c.toFixed(1)} °C` : 'temp n/a'}
          </span>
          <span>{system.poller_active ? 'poller on' : 'poller pending'}</span>
        </div>
      </div>
    </section>
  );
}
