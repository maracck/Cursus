import { useCallback, useEffect, useRef, useState } from 'react';
import { fetchMetrics } from '../api';
import type {
  ActiveCall,
  BenchmarkEventPayload,
  CallProgressPayload,
  HardwareReading,
  InferenceCall,
  MetricsPayload,
  SnapshotPayload,
  StreamConnectionState,
  SystemStatus,
} from '../types';

const EMPTY_METRICS: MetricsPayload = {
  summary: {
    total_calls: 0,
    ok_calls: 0,
    error_calls: 0,
    cancelled_calls: 0,
    reliable_calls: 0,
    avg_tps: null,
    median_tps: null,
    latest_tps: null,
    warm_avg_ttft_ms: null,
    cold_avg_ttft_ms: null,
    cold_start_count: 0,
    latest_ttft_ms: null,
    avg_load_ms: null,
  },
  by_task_type: [],
  by_model: [],
  by_agent: [],
  timeline: [],
  hardware_samples: [],
};

const EMPTY_SYSTEM: SystemStatus = {
  ollama_online: false,
  ollama_version: null,
  loaded_models: [],
  hardware: null,
  poller_active: false,
};

interface PendingState {
  system: SystemStatus;
  activeCalls: ActiveCall[];
  recentCalls: InferenceCall[];
  metrics: MetricsPayload;
  liveHardwareSamples: HardwareReading[];
}

export interface MonitorStreamState {
  connection: StreamConnectionState;
  system: SystemStatus;
  activeCalls: ActiveCall[];
  recentCalls: InferenceCall[];
  metrics: MetricsPayload;
  liveHardwareSamples: HardwareReading[];
  paused: boolean;
  bufferedCount: number;
  newCallIds: Set<string>;
  benchmarkEvent: BenchmarkEventPayload | null;
  benchmarkRevision: number;
  togglePause: () => void;
  refreshMetrics: () => Promise<void>;
}

const MAX_RECENT_CALLS = 60;
const MAX_HARDWARE_SAMPLES = 300;

function mergeHardwareSample(
  existing: HardwareReading[],
  incoming: HardwareReading,
): HardwareReading[] {
  if (existing.length > 0 && existing[existing.length - 1].sampled_at === incoming.sampled_at) {
    const updated = existing.slice();
    updated[updated.length - 1] = incoming;
    return updated;
  }
  const filtered = existing.filter((s) => s.sampled_at !== incoming.sampled_at);
  filtered.push(incoming);
  filtered.sort((a, b) => a.sampled_at - b.sampled_at);
  if (filtered.length > MAX_HARDWARE_SAMPLES) {
    return filtered.slice(-MAX_HARDWARE_SAMPLES);
  }
  return filtered;
}

export function useMonitorStream(): MonitorStreamState {
  const [connection, setConnection] = useState<StreamConnectionState>('connecting');
  const [system, setSystem] = useState<SystemStatus>(EMPTY_SYSTEM);
  const [activeCalls, setActiveCalls] = useState<ActiveCall[]>([]);
  const [recentCalls, setRecentCalls] = useState<InferenceCall[]>([]);
  const [metrics, setMetrics] = useState<MetricsPayload>(EMPTY_METRICS);
  const [liveHardwareSamples, setLiveHardwareSamples] = useState<HardwareReading[]>([]);
  const [paused, setPaused] = useState(false);
  const [bufferedCount, setBufferedCount] = useState(0);
  const [newCallIds, setNewCallIds] = useState<Set<string>>(() => new Set());
  const [benchmarkEvent, setBenchmarkEvent] = useState<BenchmarkEventPayload | null>(null);
  const [benchmarkRevision, setBenchmarkRevision] = useState(0);

  const pausedRef = useRef(paused);
  pausedRef.current = paused;

  const latestRef = useRef<PendingState>({
    system: EMPTY_SYSTEM,
    activeCalls: [],
    recentCalls: [],
    metrics: EMPTY_METRICS,
    liveHardwareSamples: [],
  });

  const markRowNew = useCallback((callId: string) => {
    setNewCallIds((prev) => {
      const next = new Set(prev);
      next.add(callId);
      return next;
    });
    window.setTimeout(() => {
      setNewCallIds((prev) => {
        if (!prev.has(callId)) return prev;
        const next = new Set(prev);
        next.delete(callId);
        return next;
      });
    }, 1200);
  }, []);

  const refreshMetrics = useCallback(async () => {
    try {
      const nextMetrics = await fetchMetrics();
      latestRef.current.metrics = nextMetrics;
      if (!pausedRef.current) {
        setMetrics(nextMetrics);
      }
    } catch {
      // Keep last known metrics on transient refresh failure.
    }
  }, []);

  const togglePause = useCallback(() => {
    setPaused((wasPaused) => {
      const nextPaused = !wasPaused;
      pausedRef.current = nextPaused;
      if (!nextPaused) {
        const snap = latestRef.current;
        setSystem(snap.system);
        setActiveCalls(snap.activeCalls);
        setRecentCalls(snap.recentCalls);
        setMetrics(snap.metrics);
        setLiveHardwareSamples(snap.liveHardwareSamples);
        setBufferedCount(0);
      }
      return nextPaused;
    });
  }, []);

  useEffect(() => {
    let disposed = false;
    let source: EventSource | null = null;
    let reconnectTimer: number | null = null;

    const connect = () => {
      if (disposed) return;
      setConnection((prev) => (prev === 'connecting' ? 'connecting' : 'reconnecting'));
      source = new EventSource('/stream');

      source.addEventListener('open', () => {
        if (!disposed) setConnection('live');
      });

      source.addEventListener('snapshot', (evt) => {
        if (disposed) return;
        const data = JSON.parse((evt as MessageEvent<string>).data) as SnapshotPayload;
        let seededSamples: HardwareReading[] = (data.metrics.hardware_samples ?? []).slice(
          -MAX_HARDWARE_SAMPLES,
        );
        if (data.system.hardware) {
          seededSamples = mergeHardwareSample(seededSamples, data.system.hardware);
        }
        latestRef.current = {
          system: data.system,
          activeCalls: data.active_calls,
          recentCalls: data.recent_calls.slice(0, MAX_RECENT_CALLS),
          metrics: data.metrics,
          liveHardwareSamples: seededSamples,
        };
        setConnection('live');
        if (!pausedRef.current) {
          setSystem(data.system);
          setActiveCalls(data.active_calls);
          setRecentCalls(data.recent_calls.slice(0, MAX_RECENT_CALLS));
          setMetrics(data.metrics);
          setLiveHardwareSamples(seededSamples);
        }
      });

      source.addEventListener('system_status', (evt) => {
        if (disposed) return;
        const data = JSON.parse((evt as MessageEvent<string>).data) as SystemStatus;
        const prevHw = latestRef.current.system.hardware;
        const nextHw =
          data.hardware && (!prevHw || data.hardware.sampled_at >= prevHw.sampled_at)
            ? data.hardware
            : prevHw ?? data.hardware;
        const merged: SystemStatus = {
          ...data,
          hardware: nextHw,
        };
        latestRef.current.system = merged;
        // System online/offline status stays live even when the feed is paused.
        setSystem(merged);
      });

      source.addEventListener('hardware_sample', (evt) => {
        if (disposed) return;
        const reading = JSON.parse((evt as MessageEvent<string>).data) as HardwareReading;
        const nextSystem: SystemStatus = {
          ...latestRef.current.system,
          hardware: reading,
          poller_active: true,
        };
        latestRef.current.system = nextSystem;
        const nextSamples = mergeHardwareSample(latestRef.current.liveHardwareSamples, reading);
        latestRef.current.liveHardwareSamples = nextSamples;
        setSystem(nextSystem);
        if (!pausedRef.current) {
          setLiveHardwareSamples(nextSamples);
        }
      });

      source.addEventListener('call_started', (evt) => {
        if (disposed) return;
        const entry = JSON.parse((evt as MessageEvent<string>).data) as ActiveCall;
        const filtered = latestRef.current.activeCalls.filter((c) => c.id !== entry.id);
        const nextActive = [entry, ...filtered];
        latestRef.current.activeCalls = nextActive;
        if (pausedRef.current) {
          setBufferedCount((c) => c + 1);
        } else {
          setActiveCalls(nextActive);
        }
      });

      source.addEventListener('call_progress', (evt) => {
        if (disposed) return;
        const prog = JSON.parse((evt as MessageEvent<string>).data) as CallProgressPayload;
        const nextActive = latestRef.current.activeCalls.map((c) =>
          c.id === prog.id
            ? {
                ...c,
                ttft_ms: prog.ttft_ms ?? c.ttft_ms,
                elapsed_ms: prog.elapsed_ms,
                output_chunks: prog.output_chunks,
              }
            : c,
        );
        latestRef.current.activeCalls = nextActive;
        if (!pausedRef.current) {
          setActiveCalls(nextActive);
        }
      });

      source.addEventListener('call_completed', (evt) => {
        if (disposed) return;
        const call = JSON.parse((evt as MessageEvent<string>).data) as InferenceCall;
        latestRef.current.activeCalls = latestRef.current.activeCalls.filter(
          (c) => c.id !== call.id,
        );
        const deduped = latestRef.current.recentCalls.filter((c) => c.id !== call.id);
        const nextRecent = [call, ...deduped].slice(0, MAX_RECENT_CALLS);
        latestRef.current.recentCalls = nextRecent;

        if (pausedRef.current) {
          setBufferedCount((c) => c + 1);
        } else {
          setActiveCalls(latestRef.current.activeCalls);
          setRecentCalls(nextRecent);
          markRowNew(call.id);
        }
        void refreshMetrics();
      });

      const handleBenchmarkEvent = (
        eventType: BenchmarkEventPayload['event_type'],
        evt: Event,
      ) => {
        if (disposed) return;
        const data = JSON.parse(
          (evt as MessageEvent<string>).data,
        ) as Omit<BenchmarkEventPayload, 'event_type'>;
        setBenchmarkEvent({ ...data, event_type: eventType });
        setBenchmarkRevision((rev) => rev + 1);
      };

      source.addEventListener('benchmark_started', (evt) =>
        handleBenchmarkEvent('benchmark_started', evt),
      );
      source.addEventListener('benchmark_progress', (evt) =>
        handleBenchmarkEvent('benchmark_progress', evt),
      );
      source.addEventListener('benchmark_completed', (evt) =>
        handleBenchmarkEvent('benchmark_completed', evt),
      );

      source.addEventListener('error', () => {
        if (disposed) return;
        setConnection('reconnecting');
        source?.close();
        source = null;
        if (reconnectTimer === null) {
          reconnectTimer = window.setTimeout(() => {
            reconnectTimer = null;
            connect();
          }, 2000);
        }
      });
    };

    connect();

    return () => {
      disposed = true;
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
      }
      source?.close();
    };
  }, [markRowNew, refreshMetrics]);

  return {
    connection,
    system,
    activeCalls,
    recentCalls,
    metrics,
    liveHardwareSamples,
    paused,
    bufferedCount,
    newCallIds,
    benchmarkEvent,
    benchmarkRevision,
    togglePause,
    refreshMetrics,
  };
}
