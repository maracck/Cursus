import { useCallback, useEffect, useState } from 'react';
import { DEFAULT_ALERT_THRESHOLDS, fromBackendAlertDefaults } from '../alerts';
import type { AlertDefaults, AlertThresholds } from '../types';

const STORAGE_KEY = 'agent_monitor.alert_thresholds.v1';

function readStoredThresholds(): AlertThresholds | null {
  if (typeof window === 'undefined') return null;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as Partial<AlertThresholds>;
    if (
      typeof parsed.enabled !== 'boolean' ||
      typeof parsed.maxTtftMs !== 'number' ||
      typeof parsed.minTps !== 'number' ||
      typeof parsed.ignoreColdStarts !== 'boolean'
    ) {
      return null;
    }
    if (!Number.isFinite(parsed.maxTtftMs) || parsed.maxTtftMs <= 0) return null;
    if (!Number.isFinite(parsed.minTps) || parsed.minTps <= 0) return null;
    return {
      enabled: parsed.enabled,
      maxTtftMs: parsed.maxTtftMs,
      minTps: parsed.minTps,
      ignoreColdStarts: parsed.ignoreColdStarts,
    };
  } catch {
    return null;
  }
}

export function useAlertThresholds(backendDefaults?: AlertDefaults | null) {
  const [stored] = useState<AlertThresholds | null>(() => readStoredThresholds());
  const [hasCustomOverrides, setHasCustomOverrides] = useState<boolean>(() => stored !== null);
  const [thresholds, setThresholds] = useState<AlertThresholds>(
    () => stored ?? fromBackendAlertDefaults(backendDefaults),
  );

  useEffect(() => {
    if (hasCustomOverrides || !backendDefaults) return;
    setThresholds(fromBackendAlertDefaults(backendDefaults));
  }, [backendDefaults, hasCustomOverrides]);

  const updateThresholds = useCallback((patch: Partial<AlertThresholds>) => {
    setThresholds((prev) => {
      const next: AlertThresholds = {
        enabled: patch.enabled ?? prev.enabled,
        maxTtftMs:
          patch.maxTtftMs !== undefined && Number.isFinite(patch.maxTtftMs) && patch.maxTtftMs > 0
            ? patch.maxTtftMs
            : prev.maxTtftMs,
        minTps:
          patch.minTps !== undefined && Number.isFinite(patch.minTps) && patch.minTps > 0
            ? patch.minTps
            : prev.minTps,
        ignoreColdStarts: patch.ignoreColdStarts ?? prev.ignoreColdStarts,
      };
      try {
        window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
      } catch {
        // ignore storage quota errors
      }
      return next;
    });
    setHasCustomOverrides(true);
  }, []);

  const resetToDefaults = useCallback(() => {
    try {
      window.localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore storage errors
    }
    setHasCustomOverrides(false);
    setThresholds(
      backendDefaults
        ? fromBackendAlertDefaults(backendDefaults)
        : { ...DEFAULT_ALERT_THRESHOLDS },
    );
  }, [backendDefaults]);

  return {
    thresholds,
    updateThresholds,
    resetToDefaults,
    hasCustomOverrides,
  };
}
