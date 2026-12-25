import type {
  AlertDefaults,
  AlertThresholds,
  InferenceCall,
  MetricsPayload,
  TimelinePoint,
} from './types';

export const DEFAULT_ALERT_THRESHOLDS: AlertThresholds = {
  enabled: true,
  maxTtftMs: 1500,
  minTps: 15,
  ignoreColdStarts: true,
};

export function fromBackendAlertDefaults(defaults?: AlertDefaults | null): AlertThresholds {
  if (!defaults) {
    return { ...DEFAULT_ALERT_THRESHOLDS };
  }
  return {
    enabled: true,
    maxTtftMs:
      Number.isFinite(defaults.max_ttft_ms) && defaults.max_ttft_ms > 0
        ? defaults.max_ttft_ms
        : DEFAULT_ALERT_THRESHOLDS.maxTtftMs,
    minTps:
      Number.isFinite(defaults.min_tps) && defaults.min_tps > 0
        ? defaults.min_tps
        : DEFAULT_ALERT_THRESHOLDS.minTps,
    ignoreColdStarts: Boolean(defaults.ignore_cold_starts),
  };
}

export interface CallAlertFlags {
  highTtft: boolean;
  lowTps: boolean;
  hasAny: boolean;
}

type AlertEvaluatableCall = Pick<
  InferenceCall | TimelinePoint,
  'ttft_ms' | 'tps' | 'is_reliable_tps' | 'is_cold_start'
> & {
  status?: InferenceCall['status'];
};

export function evaluateCallAlerts(
  call: AlertEvaluatableCall,
  thresholds: AlertThresholds,
): CallAlertFlags {
  if (!thresholds.enabled) {
    return { highTtft: false, lowTps: false, hasAny: false };
  }
  if (call.status !== undefined && call.status !== 'ok') {
    return { highTtft: false, lowTps: false, hasAny: false };
  }

  const highTtft =
    thresholds.maxTtftMs > 0 &&
    call.ttft_ms !== null &&
    call.ttft_ms > thresholds.maxTtftMs &&
    !(thresholds.ignoreColdStarts && call.is_cold_start === true);

  const lowTps =
    thresholds.minTps > 0 &&
    call.is_reliable_tps &&
    call.tps !== null &&
    call.tps < thresholds.minTps;

  return {
    highTtft,
    lowTps,
    hasAny: highTtft || lowTps,
  };
}

export interface LiveAlertSummary {
  liveHighTtft: boolean;
  liveLowTps: boolean;
  flaggedRecentCount: number;
  highTtftCount: number;
  lowTpsCount: number;
  activeAlertCount: number;
}

export function evaluateLiveAlerts(
  metrics: MetricsPayload,
  recentCalls: InferenceCall[],
  thresholds: AlertThresholds,
): LiveAlertSummary {
  if (!thresholds.enabled) {
    return {
      liveHighTtft: false,
      liveLowTps: false,
      flaggedRecentCount: 0,
      highTtftCount: 0,
      lowTpsCount: 0,
      activeAlertCount: 0,
    };
  }

  const { summary } = metrics;
  const currentTps = summary.latest_tps ?? summary.avg_tps;
  const currentTtft = summary.latest_ttft_ms ?? summary.warm_avg_ttft_ms;

  const liveLowTps =
    thresholds.minTps > 0 && currentTps !== null && currentTps < thresholds.minTps;
  const liveHighTtft =
    thresholds.maxTtftMs > 0 && currentTtft !== null && currentTtft > thresholds.maxTtftMs;

  let flaggedRecentCount = 0;
  let highTtftCount = 0;
  let lowTpsCount = 0;

  for (const call of recentCalls) {
    const flags = evaluateCallAlerts(call, thresholds);
    if (flags.highTtft) highTtftCount += 1;
    if (flags.lowTps) lowTpsCount += 1;
    if (flags.hasAny) flaggedRecentCount += 1;
  }

  const liveFlagCount = (liveLowTps ? 1 : 0) + (liveHighTtft ? 1 : 0);

  return {
    liveHighTtft,
    liveLowTps,
    flaggedRecentCount,
    highTtftCount,
    lowTpsCount,
    activeAlertCount: liveFlagCount > 0 ? liveFlagCount : flaggedRecentCount,
  };
}
