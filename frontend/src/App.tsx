import { useState } from 'react';
import { BarChart3 } from 'lucide-react';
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
  const stream = useMonitorStream();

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
          <CallsView onSelectCall={setSelectedCallId} />
        )}

        {activeTab === 'benchmarks' && (
          <section className="panel placeholder-card" aria-label="Benchmarks coming in Phase 4">
            <BarChart3 size={28} color="var(--cyan)" aria-hidden="true" />
            <h2 style={{ margin: 0, fontSize: 16, color: 'var(--text)' }}>Benchmarks (Phase 4)</h2>
            <p style={{ margin: 0, maxWidth: 460 }}>
              Run repeated fixed-prompt trials across Ollama models and quantizations (for example{' '}
              <span className="mono">qwen3:1.7b</span> vs <span className="mono">qwen3:4b</span>) and compare
              median TPS, TTFT, and load times side by side.
            </p>
          </section>
        )}
      </main>

      <CallDetailDrawer
        callId={selectedCallId}
        onClose={() => setSelectedCallId(null)}
      />
    </div>
  );
}

export default App;
