import { useEffect, useRef } from 'react';
import { AlertTriangle, Bell, RotateCcw, X } from 'lucide-react';
import type { LiveAlertSummary } from '../alerts';
import type { AlertThresholds } from '../types';

interface AlertSettingsModalProps {
  open: boolean;
  thresholds: AlertThresholds;
  hasCustomOverrides: boolean;
  liveAlerts: LiveAlertSummary;
  onUpdate: (patch: Partial<AlertThresholds>) => void;
  onReset: () => void;
  onClose: () => void;
}

export function AlertSettingsModal({
  open,
  thresholds,
  hasCustomOverrides,
  liveAlerts,
  onUpdate,
  onReset,
  onClose,
}: AlertSettingsModalProps) {
  const firstInputRef = useRef<HTMLInputElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    firstInputRef.current?.focus();

    const onKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === 'Escape') {
        evt.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      previousFocusRef.current?.focus();
    };
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="modal-backdrop"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-labelledby="alert-settings-title"
    >
      <div className="modal-card" onClick={(evt) => evt.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <h2
              id="alert-settings-title"
              style={{
                margin: 0,
                fontSize: 14,
                fontWeight: 600,
                display: 'inline-flex',
                alignItems: 'center',
                gap: 7,
              }}
            >
              <Bell size={14} color="var(--cyan)" aria-hidden="true" />
              <span>Alert Thresholds</span>
            </h2>
            <div style={{ fontSize: 11, color: 'var(--text-muted)', marginTop: 2 }}>
              Saved locally in this browser. Server defaults come from <span className="mono">ALERT_*</span> env vars.
            </div>
          </div>
          <button
            type="button"
            className="icon-btn"
            onClick={onClose}
            aria-label="Close alert thresholds dialog"
          >
            <X size={14} aria-hidden="true" />
          </button>
        </div>

        <div className="modal-body">
          <label className="checkbox-field" style={{ alignSelf: 'flex-start', color: 'var(--text)' }}>
            <input
              ref={firstInputRef}
              type="checkbox"
              checked={thresholds.enabled}
              onChange={(e) => onUpdate({ enabled: e.target.checked })}
            />
            <span>Enable threshold alerts (High TTFT / Low TPS)</span>
          </label>

          <div className="detail-grid">
            <label className="field-label">
              <span>Max TTFT (ms)</span>
              <input
                className="input mono"
                type="number"
                min={50}
                max={60000}
                step={50}
                disabled={!thresholds.enabled}
                value={thresholds.maxTtftMs}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  if (Number.isFinite(val) && val > 0) {
                    onUpdate({ maxTtftMs: val });
                  }
                }}
              />
            </label>

            <label className="field-label">
              <span>Min TPS (tok/s)</span>
              <input
                className="input mono"
                type="number"
                min={0.5}
                max={1000}
                step={0.5}
                disabled={!thresholds.enabled}
                value={thresholds.minTps}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  if (Number.isFinite(val) && val > 0) {
                    onUpdate({ minTps: val });
                  }
                }}
              />
            </label>
          </div>

          <label className="checkbox-field" style={{ alignSelf: 'flex-start' }}>
            <input
              type="checkbox"
              disabled={!thresholds.enabled}
              checked={thresholds.ignoreColdStarts}
              onChange={(e) => onUpdate({ ignoreColdStarts: e.target.checked })}
            />
            <span>Ignore cold-start calls for High TTFT alerts</span>
          </label>

          <div className={`callout ${thresholds.enabled && liveAlerts.activeAlertCount > 0 ? 'warn' : ''}`}>
            {thresholds.enabled && liveAlerts.activeAlertCount > 0 ? (
              <AlertTriangle size={14} aria-hidden="true" style={{ flexShrink: 0, marginTop: 1 }} />
            ) : (
              <Bell size={14} aria-hidden="true" style={{ flexShrink: 0, marginTop: 1, color: 'var(--text-dim)' }} />
            )}
            <div style={{ fontSize: 12 }}>
              {!thresholds.enabled ? (
                <span>Alerts are currently paused.</span>
              ) : liveAlerts.activeAlertCount === 0 ? (
                <span>No recent calls exceed your current thresholds.</span>
              ) : (
                <span>
                  <strong className="mono">{liveAlerts.flaggedRecentCount}</strong> recent call
                  {liveAlerts.flaggedRecentCount === 1 ? '' : 's'} flagged ({liveAlerts.highTtftCount} High TTFT,{' '}
                  {liveAlerts.lowTpsCount} Low TPS)
                  {liveAlerts.liveLowTps || liveAlerts.liveHighTtft ? ' · live KPI breached.' : '.'}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="modal-footer">
          <button
            type="button"
            className="btn-secondary"
            onClick={onReset}
            disabled={!hasCustomOverrides}
          >
            <RotateCcw size={12} aria-hidden="true" />
            <span>Reset defaults</span>
          </button>
          <button type="button" className="btn-primary" onClick={onClose}>
            Done
          </button>
        </div>
      </div>
    </div>
  );
}
