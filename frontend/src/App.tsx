import { useMemo, useState } from 'react';
import { AlertTriangle, SlidersHorizontal } from 'lucide-react';
import { evaluateLiveAlerts } from './alerts';
import { formatMs } from './api';
import { AlertSettingsModal } from './components/AlertSettingsModal';
import { BenchmarksView } from './components/BenchmarksView';
import { CallDetailDrawer } from './components/CallDetailDrawer';
import { CallsView } from './components/CallsView';
import { LiveCallFeed } from './components/LiveCallFeed';
import { MetricTiles } from './components/MetricTiles';
import { TaskSpeedChart } from './components/TaskSpeedChart';
import { TimelineChart } from './components/TimelineChart';
import { TopBar } from './components/TopBar';
import { useAlertThresholds } from './hooks/useAlertThresholds';
import { useMonitorStream } from './hooks/useMonitorStream';
import type { NavTab } from './types';

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('live');
  const [selectedCallId, setSelectedCallId] = useState<string | null>(null);
  const [callsBenchmarkFilter, setCallsBenchmarkFilter] = useState<string | null>(null);
  const [selectedBenchmarkRunId, setSelectedBenchmarkRunId] = useState<string | null>(null);
  const [alertModalOpen, setAlertModalOpen] = useState(false);
  const stream = useMonitorStream();
  const alertConfig = useAlertThresholds(stream.system.alert_defaults);

  const liveAlerts = useMemo(
    () => evaluateLiveAlerts(stream.metrics, stream.recentCalls, alertConfig.thresholds),
    [stream.metrics, stream.recentCalls, alertConfig.thresholds],
  );

  const handleOpenBenchmarkRun = (runId: string) => {
    setSelectedCallId(null);
    setSelectedBenchmarkRunId(runId);
    setActiveTab('benchmarks');
  };

  const handleInspectRunCalls = (runId: string) => {
    setCallsBenchmarkFilter(runId);
    setActiveTab('calls');
  };

  const bannerParts: string[] = [];
  if (liveAlerts.liveLowTps) {
    bannerParts.push(`live TPS below ${alertConfig.thresholds.minTps} tok/s`);
  }
  if (liveAlerts.liveHighTtft) {
    bannerParts.push(`live TTFT above ${formatMs(alertConfig.thresholds.maxTtftMs)}`);
  }
  if (liveAlerts.flaggedRecentCount > 0) {
    bannerParts.push(
      `${liveAlerts.flaggedRecentCount} recent call${liveAlerts.flaggedRecentCount === 1 ? '' : 's'} flagged (${liveAlerts.highTtftCount} high TTFT, ${liveAlerts.lowTpsCount} low TPS)`,
    );
  }

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Skip to main content
      </a>

      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        system={stream.system}
        connection={stream.connection}
        paused={stream.paused}
        bufferedCount={stream.bufferedCount}
        onTogglePause={stream.togglePause}
        alertsEnabled={alertConfig.thresholds.enabled}
        activeAlertCount={liveAlerts.activeAlertCount}
        onOpenAlertSettings={() => setAlertModalOpen(true)}
      />

      <main id="main-content" className="main-content" tabIndex={-1}>
        {activeTab === 'live' && (
          <>
            {alertConfig.thresholds.enabled && liveAlerts.activeAlertCount > 0 && (
              <div className="alert-banner" role="status" aria-live="polite">
                <div className="alert-banner-text">
                  <AlertTriangle size={14} aria-hidden="true" />
                  <span>
                    <strong>Threshold alert:</strong> {bannerParts.join(' · ')}
                  </span>
                </div>
                <button
                  type="button"
                  className="btn-ghost"
                  style={{ color: 'var(--amber)', borderColor: 'var(--amber-border)' }}
                  onClick={() => setAlertModalOpen(true)}
                >
                  <SlidersHorizontal size={11} aria-hidden="true" />
                  <span>Configure thresholds</span>
                </button>
              </div>
            )}

            <MetricTiles
              metrics={stream.metrics}
              system={stream.system}
              activeCallCount={stream.activeCalls.length}
              thresholds={alertConfig.thresholds}
            />
            <TimelineChart
              timeline={stream.metrics.timeline}
              hardwareSamples={stream.liveHardwareSamples}
              vramTotalMb={stream.system.hardware?.vram_total_mb ?? null}
              thresholds={alertConfig.thresholds}
              onSelectCall={setSelectedCallId}
            />
            <div className="split-grid">
              <TaskSpeedChart items={stream.metrics.by_task_type} />
              <LiveCallFeed
                activeCalls={stream.activeCalls}
                calls={stream.recentCalls}
                newCallIds={stream.newCallIds}
                thresholds={alertConfig.thresholds}
                onSelectCall={setSelectedCallId}
              />
            </div>
          </>
        )}

        {activeTab === 'calls' && (
          <CallsView
            onSelectCall={setSelectedCallId}
            selectedCallId={selectedCallId}
            benchmarkRunIdFilter={callsBenchmarkFilter}
            onClearBenchmarkRunFilter={() => setCallsBenchmarkFilter(null)}
            onOpenBenchmarkRun={handleOpenBenchmarkRun}
            thresholds={alertConfig.thresholds}
          />
        )}

        {activeTab === 'benchmarks' && (
          <BenchmarksView
            onSelectCall={setSelectedCallId}
            onInspectRunCalls={handleInspectRunCalls}
            initialRunId={selectedBenchmarkRunId}
            benchmarkEvent={stream.benchmarkEvent}
            benchmarkRevision={stream.benchmarkRevision}
          />
        )}
      </main>

      <CallDetailDrawer
        callId={selectedCallId}
        thresholds={alertConfig.thresholds}
        onClose={() => setSelectedCallId(null)}
        onOpenBenchmarkRun={handleOpenBenchmarkRun}
      />

      <AlertSettingsModal
        open={alertModalOpen}
        thresholds={alertConfig.thresholds}
        hasCustomOverrides={alertConfig.hasCustomOverrides}
        liveAlerts={liveAlerts}
        onUpdate={alertConfig.updateThresholds}
        onReset={alertConfig.resetToDefaults}
        onClose={() => setAlertModalOpen(false)}
      />
    </div>
  );
}

export default App;
