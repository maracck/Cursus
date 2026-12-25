import { useState } from 'react';
import { BenchmarksView } from './components/BenchmarksView';
import { CallDetailDrawer } from './components/CallDetailDrawer';
import { CallsView } from './components/CallsView';
import { LiveCallFeed } from './components/LiveCallFeed';
import { MetricTiles } from './components/MetricTiles';
import { TaskSpeedChart } from './components/TaskSpeedChart';
import { TimelineChart } from './components/TimelineChart';
import { TopBar } from './components/TopBar';
import { useMonitorStream } from './hooks/useMonitorStream';
import type { NavTab } from './types';

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('live');
  const [selectedCallId, setSelectedCallId] = useState<string | null>(null);
  const [callsBenchmarkFilter, setCallsBenchmarkFilter] = useState<string | null>(null);
  const [selectedBenchmarkRunId, setSelectedBenchmarkRunId] = useState<string | null>(null);
  const stream = useMonitorStream();

  const handleOpenBenchmarkRun = (runId: string) => {
    setSelectedCallId(null);
    setSelectedBenchmarkRunId(runId);
    setActiveTab('benchmarks');
  };

  const handleInspectRunCalls = (runId: string) => {
    setCallsBenchmarkFilter(runId);
    setActiveTab('calls');
  };

  return (
    <div className="app-shell">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        system={stream.system}
        connection={stream.connection}
        paused={stream.paused}
        bufferedCount={stream.bufferedCount}
        onTogglePause={stream.togglePause}
      />

      <main className="main-content">
        {activeTab === 'live' && (
          <>
            <MetricTiles
              metrics={stream.metrics}
              system={stream.system}
              activeCallCount={stream.activeCalls.length}
            />
            <TimelineChart
              timeline={stream.metrics.timeline}
              hardwareSamples={stream.liveHardwareSamples}
              vramTotalMb={stream.system.hardware?.vram_total_mb ?? null}
              onSelectCall={setSelectedCallId}
            />
            <div className="split-grid">
              <TaskSpeedChart items={stream.metrics.by_task_type} />
              <LiveCallFeed
                activeCalls={stream.activeCalls}
                calls={stream.recentCalls}
                newCallIds={stream.newCallIds}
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
        onClose={() => setSelectedCallId(null)}
        onOpenBenchmarkRun={handleOpenBenchmarkRun}
      />
    </div>
  );
}

export default App;
