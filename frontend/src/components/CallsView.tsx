import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Download,
  RefreshCw,
  RotateCcw,
  Search,
  Snowflake,
  X,
} from 'lucide-react';
import { evaluateCallAlerts } from '../alerts';
import {
  buildCallsExportUrl,
  downloadFromUrl,
  fetchCallsPage,
  formatGiB,
  formatMs,
  formatNumber,
  formatPct,
  formatTime,
  type CallsQuery,
} from '../api';
import type {
  AlertThresholds,
  ApiType,
  CallSortBy,
  CallsFacets,
  InferenceCall,
  SortDir,
} from '../types';
import { StatusBadge } from './LiveCallFeed';

interface CallsViewProps {
  onSelectCall: (callId: string) => void;
  selectedCallId: string | null;
  benchmarkRunIdFilter: string | null;
  onClearBenchmarkRunFilter: () => void;
  onOpenBenchmarkRun: (runId: string) => void;
  thresholds: AlertThresholds;
}

const EMPTY_FACETS: CallsFacets = {
  models: [],
  agents: [],
  task_types: [],
  quantizations: [],
};

export function CallsView({
  onSelectCall,
  selectedCallId,
  benchmarkRunIdFilter,
  onClearBenchmarkRunFilter,
  onOpenBenchmarkRun,
  thresholds,
}: CallsViewProps) {
  const [calls, setCalls] = useState<InferenceCall[]>([]);
  const [total, setTotal] = useState(0);
  const [facets, setFacets] = useState<CallsFacets>(EMPTY_FACETS);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [exportingFormat, setExportingFormat] = useState<'csv' | 'json' | null>(null);

  const [searchInput, setSearchInput] = useState('');
  const [debouncedQ, setDebouncedQ] = useState('');
  const [modelFilter, setModelFilter] = useState('');
  const [quantFilter, setQuantFilter] = useState('');
  const [agentFilter, setAgentFilter] = useState('');
  const [taskFilter, setTaskFilter] = useState('');
  const [apiFilter, setApiFilter] = useState<ApiType | ''>('');
  const [statusFilter, setStatusFilter] = useState('');
  const [reliableFilter, setReliableFilter] = useState<'all' | 'reliable' | 'unreliable'>('all');
  const [coldFilter, setColdFilter] = useState<'all' | 'cold' | 'warm'>('all');
  const [excludeBenchmarks, setExcludeBenchmarks] = useState(false);

  const [sortBy, setSortBy] = useState<CallSortBy>('started_at');
  const [sortDir, setSortDir] = useState<SortDir>('desc');
  const [pageSize, setPageSize] = useState(50);
  const [page, setPage] = useState(0);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      setDebouncedQ(searchInput.trim());
      setPage(0);
    }, 200);
    return () => window.clearTimeout(timer);
  }, [searchInput]);

  useEffect(() => {
    if (benchmarkRunIdFilter) {
      setExcludeBenchmarks(false);
      setPage(0);
    }
  }, [benchmarkRunIdFilter]);

  const currentQuery = useMemo<CallsQuery>(
    () => ({
      q: debouncedQ || undefined,
      model: modelFilter || undefined,
      quantization: quantFilter || undefined,
      agent_name: agentFilter || undefined,
      task_type: taskFilter || undefined,
      api_type: apiFilter || undefined,
      status: statusFilter || undefined,
      reliable_only:
        reliableFilter === 'reliable'
          ? true
          : reliableFilter === 'unreliable'
            ? false
            : undefined,
      cold_start:
        coldFilter === 'cold' ? true : coldFilter === 'warm' ? false : undefined,
      benchmark_run_id: benchmarkRunIdFilter || undefined,
      exclude_benchmarks: !benchmarkRunIdFilter && excludeBenchmarks ? true : undefined,
      sort_by: sortBy,
      sort_dir: sortDir,
    }),
    [
      debouncedQ,
      modelFilter,
      quantFilter,
      agentFilter,
      taskFilter,
      apiFilter,
      statusFilter,
      reliableFilter,
      coldFilter,
      benchmarkRunIdFilter,
      excludeBenchmarks,
      sortBy,
      sortDir,
    ],
  );

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchCallsPage({
        ...currentQuery,
        limit: pageSize,
        offset: page * pageSize,
      });
      setCalls(data.calls);
      setTotal(data.total);
      setFacets(data.facets);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load call history');
    } finally {
      setLoading(false);
    }
  }, [currentQuery, pageSize, page]);

  const handleExport = async (format: 'csv' | 'json') => {
    setError(null);
    setExportingFormat(format);
    try {
      const url = buildCallsExportUrl(currentQuery, format);
      await downloadFromUrl(url, `agent-monitor-calls.${format}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : `Failed to export ${format.toUpperCase()}`);
    } finally {
      setExportingFormat(null);
    }
  };

  const flaggedOnPageCount = useMemo(
    () => calls.filter((c) => evaluateCallAlerts(c, thresholds).hasAny).length,
    [calls, thresholds],
  );

  useEffect(() => {
    void load();
  }, [load]);

  const toggleSort = (col: CallSortBy) => {
    if (sortBy === col) {
      setSortDir((prev) => (prev === 'desc' ? 'asc' : 'desc'));
    } else {
      setSortBy(col);
      setSortDir(col === 'ttft_ms' || col === 'load_ms' ? 'asc' : 'desc');
    }
    setPage(0);
  };

  const renderSortIcon = (col: CallSortBy) => {
    if (sortBy !== col) return <ArrowUpDown size={10} aria-hidden="true" />;
    return sortDir === 'asc' ? (
      <ArrowUp size={10} aria-hidden="true" />
    ) : (
      <ArrowDown size={10} aria-hidden="true" />
    );
  };

  const getAriaSort = (col: CallSortBy): 'ascending' | 'descending' | 'none' => {
    if (sortBy !== col) return 'none';
    return sortDir === 'asc' ? 'ascending' : 'descending';
  };

  const hasActiveFilters = Boolean(
    searchInput.trim() ||
      modelFilter ||
      quantFilter ||
      agentFilter ||
      taskFilter ||
      apiFilter ||
      statusFilter ||
      reliableFilter !== 'all' ||
      coldFilter !== 'all' ||
      benchmarkRunIdFilter ||
      excludeBenchmarks,
  );

  const resetFilters = () => {
    setSearchInput('');
    setDebouncedQ('');
    setModelFilter('');
    setQuantFilter('');
    setAgentFilter('');
    setTaskFilter('');
    setApiFilter('');
    setStatusFilter('');
    setReliableFilter('all');
    setColdFilter('all');
    setExcludeBenchmarks(false);
    onClearBenchmarkRunFilter();
    setSortBy('started_at');
    setSortDir('desc');
    setPage(0);
  };

  const startIdx = total === 0 ? 0 : page * pageSize + 1;
  const endIdx = Math.min(total, (page + 1) * pageSize);
  const totalPages = Math.max(1, Math.ceil(total / pageSize));

  return (
    <section className="panel" aria-label="Call history">
      <div className="panel-header">
        <h2 className="panel-title">
          <Search size={13} aria-hidden="true" />
          <span>Call Inspector</span>
        </h2>
        <div className="panel-meta mono" style={{ flexWrap: 'wrap' }}>
          <span>
            {total === 0 ? '0 matches' : `${startIdx}–${endIdx} of ${total}`}
          </span>
          <button
            type="button"
            className="btn-ghost"
            disabled={exportingFormat !== null}
            onClick={() => void handleExport('csv')}
          >
            <Download size={11} aria-hidden="true" />
            <span>{exportingFormat === 'csv' ? 'Exporting…' : 'Export CSV'}</span>
          </button>
          <button
            type="button"
            className="btn-ghost"
            disabled={exportingFormat !== null}
            onClick={() => void handleExport('json')}
          >
            <Download size={11} aria-hidden="true" />
            <span>{exportingFormat === 'json' ? 'Exporting…' : 'Export JSON'}</span>
          </button>
          {hasActiveFilters && (
            <button type="button" className="btn-ghost" onClick={resetFilters}>
              <RotateCcw size={11} aria-hidden="true" />
              <span>Reset filters</span>
            </button>
          )}
          <button
            type="button"
            className="icon-btn"
            onClick={() => void load()}
            aria-label="Refresh call history"
          >
            <RefreshCw size={12} aria-hidden="true" />
          </button>
        </div>
      </div>

      <div className="filters-bar">
        <div className="search-input-wrap">
          <Search size={12} className="search-icon" aria-hidden="true" />
          <input
            className="input search-input"
            placeholder="Search model, agent, task, trace, error, prompt..."
            value={searchInput}
            onChange={(e) => setSearchInput(e.target.value)}
            aria-label="Search calls"
          />
          {searchInput && (
            <button
              type="button"
              className="search-clear"
              onClick={() => setSearchInput('')}
              aria-label="Clear search"
            >
              <X size={11} />
            </button>
          )}
        </div>

        <select
          className="select"
          value={modelFilter}
          onChange={(e) => {
            setModelFilter(e.target.value);
            setPage(0);
          }}
          aria-label="Filter model"
        >
          <option value="">All models</option>
          {facets.models.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>

        <select
          className="select"
          value={quantFilter}
          onChange={(e) => {
            setQuantFilter(e.target.value);
            setPage(0);
          }}
          aria-label="Filter quantization"
        >
          <option value="">All quants</option>
          {facets.quantizations.map((q) => (
            <option key={q} value={q}>
              {q}
            </option>
          ))}
        </select>

        <select
          className="select"
          value={agentFilter}
          onChange={(e) => {
            setAgentFilter(e.target.value);
            setPage(0);
          }}
          aria-label="Filter agent"
        >
          <option value="">All agents</option>
          {facets.agents.map((a) => (
            <option key={a} value={a}>
              {a}
            </option>
          ))}
        </select>

        <select
          className="select"
          value={taskFilter}
          onChange={(e) => {
            setTaskFilter(e.target.value);
            setPage(0);
          }}
          aria-label="Filter task type"
        >
          <option value="">All tasks</option>
          {facets.task_types.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </select>

        <select
          className="select"
          value={apiFilter}
          onChange={(e) => {
            setApiFilter(e.target.value as ApiType | '');
            setPage(0);
          }}
          aria-label="Filter API type"
        >
          <option value="">All APIs</option>
          <option value="native">native (/api/chat)</option>
          <option value="openai">openai (/v1)</option>
        </select>

        <select
          className="select"
          value={statusFilter}
          onChange={(e) => {
            setStatusFilter(e.target.value);
            setPage(0);
          }}
          aria-label="Filter status"
        >
          <option value="">All statuses</option>
          <option value="ok">ok</option>
          <option value="error">error</option>
          <option value="cancelled">cancelled</option>
        </select>
      </div>

      <div className="filters-chips-bar">
        <button
          type="button"
          className={`filter-chip ${reliableFilter === 'reliable' ? 'active' : ''}`}
          aria-pressed={reliableFilter === 'reliable'}
          onClick={() => {
            setReliableFilter((prev) => (prev === 'reliable' ? 'all' : 'reliable'));
            setPage(0);
          }}
        >
          Reliable TPS only
        </button>
        <button
          type="button"
          className={`filter-chip ${reliableFilter === 'unreliable' ? 'warn-active' : ''}`}
          aria-pressed={reliableFilter === 'unreliable'}
          onClick={() => {
            setReliableFilter((prev) => (prev === 'unreliable' ? 'all' : 'unreliable'));
            setPage(0);
          }}
        >
          Unreliable TPS
        </button>
        <button
          type="button"
          className={`filter-chip ${coldFilter === 'warm' ? 'active' : ''}`}
          aria-pressed={coldFilter === 'warm'}
          onClick={() => {
            setColdFilter((prev) => (prev === 'warm' ? 'all' : 'warm'));
            setPage(0);
          }}
        >
          Warm starts
        </button>
        <button
          type="button"
          className={`filter-chip ${coldFilter === 'cold' ? 'warn-active' : ''}`}
          aria-pressed={coldFilter === 'cold'}
          onClick={() => {
            setColdFilter((prev) => (prev === 'cold' ? 'all' : 'cold'));
            setPage(0);
          }}
        >
          Cold starts
        </button>
        {!benchmarkRunIdFilter && (
          <button
            type="button"
            className={`filter-chip ${excludeBenchmarks ? 'active' : ''}`}
            aria-pressed={excludeBenchmarks}
            onClick={() => {
              setExcludeBenchmarks((prev) => !prev);
              setPage(0);
            }}
          >
            Hide benchmark trials
          </button>
        )}
        {flaggedOnPageCount > 0 && (
          <span className="badge warn" role="status">
            <AlertTriangle size={10} aria-hidden="true" />
            <span>
              {flaggedOnPageCount} alert{flaggedOnPageCount === 1 ? '' : 's'} on page
            </span>
          </span>
        )}
        {benchmarkRunIdFilter && (
          <span className="filter-chip active" style={{ cursor: 'default' }}>
            <BarChart3 size={11} aria-hidden="true" />
            <span className="mono">run: {benchmarkRunIdFilter.slice(0, 8)}</span>
            <button
              type="button"
              className="chip-link"
              onClick={() => onOpenBenchmarkRun(benchmarkRunIdFilter)}
              title="Open benchmark comparison"
            >
              view
            </button>
            <button
              type="button"
              className="search-clear"
              onClick={onClearBenchmarkRunFilter}
              aria-label="Clear benchmark run filter"
            >
              <X size={11} />
            </button>
          </span>
        )}
      </div>

      {error && (
        <div style={{ padding: 14 }}>
          <div className="callout err">
            <AlertTriangle size={14} aria-hidden="true" />
            <span>{error}</span>
          </div>
        </div>
      )}

      {loading ? (
        <div className="empty-state">Loading calls...</div>
      ) : calls.length === 0 ? (
        <div className="empty-state">No calls match the current filters.</div>
      ) : (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th aria-sort={getAriaSort('started_at')}>
                  <button
                    type="button"
                    className={`sort-btn ${sortBy === 'started_at' ? 'active' : ''}`}
                    onClick={() => toggleSort('started_at')}
                  >
                    <span>Time</span>
                    {renderSortIcon('started_at')}
                  </button>
                </th>
                <th>Agent</th>
                <th>Model</th>
                <th>API</th>
                <th>Task</th>
                <th className="num" aria-sort={getAriaSort('output_tokens')}>
                  <button
                    type="button"
                    className={`sort-btn num ${sortBy === 'output_tokens' ? 'active' : ''}`}
                    onClick={() => toggleSort('output_tokens')}
                  >
                    <span>Tokens (in/out)</span>
                    {renderSortIcon('output_tokens')}
                  </button>
                </th>
                <th className="num" aria-sort={getAriaSort('tps')}>
                  <button
                    type="button"
                    className={`sort-btn num ${sortBy === 'tps' ? 'active' : ''}`}
                    onClick={() => toggleSort('tps')}
                  >
                    <span>TPS</span>
                    {renderSortIcon('tps')}
                  </button>
                </th>
                <th className="num" aria-sort={getAriaSort('ttft_ms')}>
                  <button
                    type="button"
                    className={`sort-btn num ${sortBy === 'ttft_ms' ? 'active' : ''}`}
                    onClick={() => toggleSort('ttft_ms')}
                  >
                    <span>TTFT</span>
                    {renderSortIcon('ttft_ms')}
                  </button>
                </th>
                <th className="num" aria-sort={getAriaSort('load_ms')}>
                  <button
                    type="button"
                    className={`sort-btn num ${sortBy === 'load_ms' ? 'active' : ''}`}
                    onClick={() => toggleSort('load_ms')}
                  >
                    <span>Load</span>
                    {renderSortIcon('load_ms')}
                  </button>
                </th>
                <th className="num">VRAM %</th>
                <th className="num">GPU / Peak VRAM</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {calls.map((call) => {
                const hwSum = call.hardware_summary;
                const hasHw = hwSum != null && hwSum.sample_count > 0;
                const isSelected = selectedCallId === call.id;
                const unreliable = call.status === 'ok' && !call.is_reliable_tps;
                const alerts = evaluateCallAlerts(call, thresholds);
                return (
                  <tr
                    key={call.id}
                    className={isSelected ? 'selected-row' : undefined}
                    tabIndex={0}
                    onClick={() => onSelectCall(call.id)}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') {
                        e.preventDefault();
                        onSelectCall(call.id);
                      }
                    }}
                  >
                    <td className="mono" style={{ color: 'var(--text-dim)' }}>
                      {formatTime(call.started_at)}
                    </td>
                    <td>
                      <span className="model-cell">
                        <span>
                          {call.agent_name ?? (
                            <span style={{ color: 'var(--text-dim)' }}>—</span>
                          )}
                        </span>
                        {call.benchmark_run_id && (
                          <span className="badge cyan" title={`Benchmark run ${call.benchmark_run_id}`}>
                            bench
                          </span>
                        )}
                      </span>
                    </td>
                    <td>
                      <span className="model-cell mono">
                        <span>{call.model}</span>
                        {call.quantization && <span className="badge">{call.quantization}</span>}
                      </span>
                    </td>
                    <td>
                      <span className="badge">{call.api_type}</span>
                    </td>
                    <td style={{ color: 'var(--text-muted)' }}>{call.task_type ?? '—'}</td>
                    <td className="num mono">
                      {call.input_tokens ?? 'n/a'} / {call.output_tokens ?? 'n/a'}
                    </td>
                    <td
                      className="num mono"
                      style={{
                        color: unreliable || alerts.lowTps ? 'var(--amber)' : 'var(--cyan)',
                      }}
                    >
                      <span className="inline-metric">
                        <span>{formatNumber(call.tps, 1)}</span>
                        {unreliable && (
                          <span
                            className="badge warn"
                            style={{ marginLeft: 5 }}
                            title="Unreliable TPS (short reply, tool-call-only, or non-streaming)"
                          >
                            <AlertTriangle size={10} aria-hidden="true" />
                            <span>unrel.</span>
                          </span>
                        )}
                        {alerts.lowTps && (
                          <span
                            className="badge warn"
                            style={{ marginLeft: 5 }}
                            title={`Below minimum TPS threshold (${thresholds.minTps} tok/s)`}
                          >
                            <AlertTriangle size={10} aria-hidden="true" />
                            <span>low TPS</span>
                          </span>
                        )}
                      </span>
                    </td>
                    <td
                      className="num mono"
                      style={{ color: alerts.highTtft ? 'var(--amber)' : undefined }}
                    >
                      <span className="inline-metric">
                        <span>{formatMs(call.ttft_ms)}</span>
                        {call.is_cold_start && (
                          <span className="badge warn" style={{ marginLeft: 5 }}>
                            <Snowflake size={10} aria-hidden="true" />
                            <span>cold</span>
                          </span>
                        )}
                        {alerts.highTtft && (
                          <span
                            className="badge warn"
                            style={{ marginLeft: 5 }}
                            title={`Above maximum TTFT threshold (${formatMs(thresholds.maxTtftMs)})`}
                          >
                            <AlertTriangle size={10} aria-hidden="true" />
                            <span>high TTFT</span>
                          </span>
                        )}
                      </span>
                    </td>
                    <td className="num mono">{formatMs(call.load_ms)}</td>
                    <td
                      className="num mono"
                      style={{
                        color:
                          call.model_vram_pct !== null && call.model_vram_pct < 100
                            ? 'var(--amber)'
                            : 'var(--text-muted)',
                      }}
                    >
                      {call.model_vram_pct !== null ? (
                        <span className="inline-metric">
                          <span>{call.model_vram_pct.toFixed(1)}%</span>
                          {call.model_vram_pct < 100 && (
                            <span className="badge warn" style={{ marginLeft: 5 }}>
                              <AlertTriangle size={10} aria-hidden="true" />
                              <span>spill</span>
                            </span>
                          )}
                        </span>
                      ) : (
                        'n/a'
                      )}
                    </td>
                    <td className="num mono" style={{ color: 'var(--text-muted)' }}>
                      {hasHw
                        ? `${formatPct(hwSum.avg_gpu_util_pct, 0)} · ${formatGiB(hwSum.max_vram_used_mb, 2)}`
                        : 'n/a'}
                    </td>
                    <td>
                      <StatusBadge status={call.status} />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      <div className="pagination-bar">
        <div className="mono" style={{ color: 'var(--text-dim)', fontSize: 11 }}>
          Page {page + 1} of {totalPages}
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <select
            className="select"
            style={{ height: 26, fontSize: 11 }}
            value={pageSize}
            onChange={(e) => {
              setPageSize(Number(e.target.value));
              setPage(0);
            }}
            aria-label="Rows per page"
          >
            <option value={25}>25 / page</option>
            <option value={50}>50 / page</option>
            <option value={100}>100 / page</option>
          </select>
          <button
            type="button"
            className="icon-btn"
            style={{ width: 26, height: 26 }}
            disabled={page === 0}
            onClick={() => setPage((p) => Math.max(0, p - 1))}
            aria-label="Previous page"
          >
            <ChevronLeft size={13} />
          </button>
          <button
            type="button"
            className="icon-btn"
            style={{ width: 26, height: 26 }}
            disabled={endIdx >= total}
            onClick={() => setPage((p) => p + 1)}
            aria-label="Next page"
          >
            <ChevronRight size={13} />
          </button>
        </div>
      </div>
    </section>
  );
}
