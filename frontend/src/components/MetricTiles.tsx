import { AlertTriangle, Clock, Cpu, Gauge, HardDrive, Zap } from 'lucide-react';
import { formatGiB, formatMs, formatNumber } from '../api';
import { useAnimatedNumber } from '../hooks/useAnimatedNumber';
import type { AlertThresholds, MetricsPayload, SystemStatus } from '../types';

interface MetricTilesProps {
  metrics: MetricsPayload;
  system: SystemStatus;
  activeCallCount: number;
  thresholds: AlertThresholds;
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

export function MetricTiles({ metrics, system, activeCallCount, thresholds }: MetricTilesProps) {
  const { summary, timeline } = metrics;

  const tpsTarget = summary.latest_tps ?? summary.avg_tps;
  const animatedTps = useAnimatedNumber(tpsTarget);

  const ttftTarget = summary.latest_ttft_ms ?? summary.warm_avg_ttft_ms;
  const animatedTtft = useAnimatedNumber(ttftTarget);

  const liveLowTps =
    thresholds.enabled &&
    thresholds.minTps > 0 &&
    tpsTarget !== null &&
    tpsTarget < thresholds.minTps;
  const liveHighTtft =
    thresholds.enabled &&
    thresholds.maxTtftMs > 0 &&
    ttftTarget !== null &&
    ttftTarget > thresholds.maxTtftMs;

  const tpsSeries = timeline
    .filter((pt) => pt.is_reliable_tps && pt.tps !== null)
    .slice(-20)
    .map((pt) => pt.tps as number);

  const ttftSeries = timeline
    .filter((pt) => !pt.is_cold_start && pt.ttft_ms !== null)
    .slice(-20)
    .map((pt) => pt.ttft_ms as number);

  const loadedModel = system.loaded_models[0] ?? null;
  const modelVramPct = loadedModel?.model_vram_pct ?? null;
  const vramSpilling = modelVramPct !== null && modelVramPct < 100;

  const hw = system.hardware;
  const hasNvmlVram =
    hw?.vram_used_mb != null && hw?.vram_total_mb != null && hw.vram_total_mb > 0;
  const gpuVramPct = hasNvmlVram
    ? Math.min(100, Math.max(0, (hw.vram_used_mb! / hw.vram_total_mb!) * 100))
    : null;
  const vramDisplayPct = gpuVramPct ?? modelVramPct;
  const animatedVramPct = useAnimatedNumber(vramDisplayPct);
  const vramHigh = gpuVramPct !== null && gpuVramPct >= 90;
  const vramWarn = vramSpilling || vramHigh;

  const gpuUtilPct = hw?.gpu_util_pct ?? null;
  const animatedGpuUtil = useAnimatedNumber(gpuUtilPct);
  const gpuHigh = gpuUtilPct !== null && gpuUtilPct >= 90;
  const tempC = hw?.temperature_c ?? null;
  const tempHigh = tempC !== null && tempC >= 80;
  const compactGpuName = hw?.gpu_name
    ? hw.gpu_name.replace(/^NVIDIA\s+GeForce\s+/i, '').replace(/^NVIDIA\s+/i, '')
    : null;

  return (
    <section className="kpi-grid" aria-label="Live performance metrics">
      {/* TPS Tile */}
      <div className={`kpi-tile ${liveLowTps ? 'kpi-tile-warn' : ''}`}>
        <div className="kpi-top">
          <span className="kpi-label">
            <Zap size={13} color={liveLowTps ? 'var(--amber)' : 'var(--cyan)'} aria-hidden="true" />
            <span>TPS (Live)</span>
          </span>
          {liveLowTps ? (
            <span className="badge warn">
              <AlertTriangle size={10} aria-hidden="true" />
              <span>Low TPS (&lt; {thresholds.minTps})</span>
            </span>
          ) : (
            <span className="kpi-tag">
              {activeCallCount > 0 ? `${activeCallCount} active` : `${summary.reliable_calls} reliable`}
            </span>
          )}
        </div>
        <div className="kpi-value-row">
          <span className={`kpi-value ${liveLowTps ? 'amber' : 'cyan'}`}>
            {formatNumber(animatedTps, 1)}
          </span>
          <span className="kpi-unit">tok/s</span>
        </div>
        <Sparkline
          values={tpsSeries}
          color={liveLowTps ? '#f59e0b' : '#22d3ee'}
          label="Recent reliable TPS sparkline"
        />
        <div className="kpi-sub mono">
          <span>avg {formatNumber(summary.avg_tps, 1)}</span>
          <span>med {formatNumber(summary.median_tps, 1)}</span>
        </div>
      </div>

      {/* TTFT Tile */}
      <div className={`kpi-tile ${liveHighTtft ? 'kpi-tile-warn' : ''}`}>
        <div className="kpi-top">
          <span className="kpi-label">
            <Clock
              size={13}
              color={liveHighTtft ? 'var(--amber)' : 'var(--text-muted)'}
              aria-hidden="true"
            />
            <span>TTFT (Warm)</span>
          </span>
          {liveHighTtft ? (
            <span className="badge warn">
              <AlertTriangle size={10} aria-hidden="true" />
              <span>High TTFT (&gt; {formatMs(thresholds.maxTtftMs)})</span>
            </span>
          ) : (
            <span className="kpi-tag">{summary.cold_start_count} cold</span>
          )}
        </div>
        <div className="kpi-value-row">
          <span className={`kpi-value ${liveHighTtft ? 'amber' : ''}`}>
            {formatMs(animatedTtft)}
          </span>
        </div>
        <Sparkline
          values={ttftSeries}
          color={liveHighTtft ? '#f59e0b' : '#8b9bb0'}
          label="Recent warm TTFT sparkline"
        />
        <div className="kpi-sub mono">
          <span>warm avg {formatMs(summary.warm_avg_ttft_ms)}</span>
          <span>load {formatMs(summary.avg_load_ms)}</span>
        </div>
      </div>

      {/* VRAM Tile */}
      <div className={`kpi-tile ${vramWarn ? 'kpi-tile-warn' : ''}`}>
        <div className="kpi-top">
          <span className="kpi-label">
            <HardDrive size={13} color={vramWarn ? 'var(--amber)' : 'var(--cyan)'} aria-hidden="true" />
            <span>VRAM</span>
          </span>
          {vramSpilling ? (
            <span className="badge warn">
              <AlertTriangle size={10} aria-hidden="true" />
              <span>RAM spill</span>
            </span>
          ) : vramHigh ? (
            <span className="badge warn">
              <AlertTriangle size={10} aria-hidden="true" />
              <span>High VRAM</span>
            </span>
          ) : hasNvmlVram ? (
            <span className="kpi-tag">
              {formatGiB(hw.vram_used_mb, 2)} / {formatGiB(hw.vram_total_mb, 1)}
            </span>
          ) : (
            <span className="kpi-tag">model share</span>
          )}
        </div>
        <div className="kpi-value-row">
          <span className={`kpi-value ${vramWarn ? 'amber' : ''}`}>
            {animatedVramPct !== null ? `${animatedVramPct.toFixed(1)}` : 'n/a'}
          </span>
          {animatedVramPct !== null && <span className="kpi-unit">%</span>}
        </div>
        <div
          className="gauge-track"
          role="progressbar"
          aria-label="VRAM utilization"
          aria-valuenow={Math.round(vramDisplayPct ?? 0)}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuetext={
            vramDisplayPct !== null ? `${vramDisplayPct.toFixed(1)}% VRAM` : 'VRAM unavailable'
          }
        >
          <div
            className={`gauge-fill ${vramWarn ? 'amber' : 'cyan'}`}
            style={{ width: `${Math.min(100, Math.max(0, vramDisplayPct ?? 0))}%` }}
          />
        </div>
        <div className="kpi-sub mono">
          <span title={loadedModel ? loadedModel.name : undefined}>
            {loadedModel && modelVramPct !== null
              ? `model: ${modelVramPct.toFixed(0)}% VRAM`
              : loadedModel
                ? loadedModel.name
                : 'idle'}
          </span>
          <span>RAM {formatGiB(hw?.ram_used_mb, 1)}</span>
        </div>
      </div>

      {/* GPU Tile */}
      <div className={`kpi-tile ${gpuHigh || tempHigh ? 'kpi-tile-warn' : ''}`}>
        <div className="kpi-top">
          <span className="kpi-label">
            <Gauge
              size={13}
              color={gpuHigh || tempHigh ? 'var(--amber)' : 'var(--text-muted)'}
              aria-hidden="true"
            />
            <span>GPU / Temp</span>
          </span>
          {gpuHigh ? (
            <span className="badge warn">
              <AlertTriangle size={10} aria-hidden="true" />
              <span>High GPU</span>
            </span>
          ) : (
            <span className="kpi-tag">
              {system.poller_active
                ? activeCallCount > 0
                  ? '500ms active'
                  : '2s idle'
                : 'poller off'}
            </span>
          )}
        </div>
        <div className="kpi-value-row">
          <span className={`kpi-value ${gpuHigh ? 'amber' : ''}`}>
            {animatedGpuUtil !== null ? `${animatedGpuUtil.toFixed(0)}` : 'n/a'}
          </span>
          {animatedGpuUtil !== null && <span className="kpi-unit">%</span>}
        </div>
        <div
          className="gauge-track"
          role="progressbar"
          aria-label="GPU utilization"
          aria-valuenow={Math.round(gpuUtilPct ?? 0)}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuetext={
            gpuUtilPct !== null ? `${gpuUtilPct.toFixed(0)}% GPU` : 'GPU utilization unavailable'
          }
        >
          <div
            className={`gauge-fill ${gpuHigh ? 'amber' : 'cyan'}`}
            style={{ width: `${Math.min(100, Math.max(0, gpuUtilPct ?? 0))}%` }}
          />
        </div>
        <div className="kpi-sub mono">
          <span
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 4,
              color: tempHigh ? 'var(--amber)' : undefined,
            }}
          >
            {tempHigh ? (
              <AlertTriangle size={11} aria-hidden="true" />
            ) : (
              <Cpu size={11} aria-hidden="true" />
            )}
            {tempC !== null ? `${tempC.toFixed(1)} °C${tempHigh ? ' · High' : ''}` : 'temp n/a'}
          </span>
          <span title={hw?.gpu_name ?? undefined} className="truncate-label">
            {compactGpuName ?? (hw?.backend === 'psutil-only' ? 'RAM-only' : 'n/a')}
          </span>
        </div>
      </div>
    </section>
  );
}
