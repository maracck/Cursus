import { BarChart2 } from 'lucide-react';
import { formatMs, formatNumber } from '../api';
import type { TaskTypeMetric } from '../types';

interface TaskSpeedChartProps {
  items: TaskTypeMetric[];
}

export function TaskSpeedChart({ items }: TaskSpeedChartProps) {
  const maxTps = Math.max(
    ...items.map((i) => i.avg_tps ?? 0),
    1,
  );

  return (
    <section className="panel" aria-label="Speed by task type">
      <div className="panel-header">
        <h2 className="panel-title">
          <BarChart2 size={13} aria-hidden="true" />
          <span>Speed by Task Type</span>
        </h2>
        <span className="panel-meta mono">reliable calls · avg tok/s</span>
      </div>

      {items.length === 0 ? (
        <div className="empty-state">
          No task metrics yet. Tag calls with <span className="mono">X-Task-Type</span> to compare speeds.
        </div>
      ) : (
        <div className="task-list">
          {items.map((item) => {
            const pct = item.avg_tps !== null ? (item.avg_tps / maxTps) * 100 : 0;
            return (
              <div className="task-row" key={item.task_type}>
                <div className="task-row-header">
                  <span className="task-name">{item.task_type}</span>
                  <span className="task-stats mono">
                    <span style={{ color: 'var(--cyan)' }}>
                      {formatNumber(item.avg_tps, 1)} t/s
                    </span>
                    <span>med {formatNumber(item.median_tps, 1)}</span>
                    <span>ttft {formatMs(item.warm_avg_ttft_ms)}</span>
                    <span>n={item.call_count}</span>
                  </span>
                </div>
                <div className="task-bar-track">
                  <div className="task-bar-fill" style={{ width: `${Math.max(item.avg_tps ? 3 : 0, pct)}%` }} />
                </div>
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
