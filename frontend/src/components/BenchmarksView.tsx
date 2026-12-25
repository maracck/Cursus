import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  Download,
  History,
  Play,
  Plus,
  RefreshCw,
  Snowflake,
  Square,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import {
  buildBenchmarkExportUrl,
  cancelBenchmark,
  downloadFromUrl,
  fetchBenchmarkById,
  fetchBenchmarkModels,
  fetchBenchmarkPresets,
  fetchBenchmarks,
  formatDeltaPct,
  formatGiB,
  formatMs,
  formatNumber,
  formatPct,
  formatTime,
  startBenchmark,
} from '../api';
import type {
  AvailableOllamaModel,
  BenchmarkEventPayload,
  BenchmarkModelSummary,
  BenchmarkPreset,
  BenchmarkRunDetail,
  BenchmarkRunListItem,
  BenchmarkStatus,
} from '../types';
import { StatusBadge } from './LiveCallFeed';

interface BenchmarksViewProps {
  onSelectCall: (callId: string) => void;
  onInspectRunCalls: (runId: string) => void;
  initialRunId: string | null;
  benchmarkEvent: BenchmarkEventPayload | null;
  benchmarkRevision: number;
}

function BenchmarkStatusPill({ status }: { status: BenchmarkStatus }) {
  if (status === 'running') {
    return (
      <span className="badge live">
        <span className="pulse-dot" style={{ width: 6, height: 6 }} aria-hidden="true" />
        <span>running</span>
      </span>
    );
  }
  if (status === 'completed') {
    return (
      <span className="badge ok">
        <CheckCircle2 size={10} aria-hidden="true" />
        <span>completed</span>
      </span>
    );
  }
  if (status === 'cancelled') {
    return (
      <span className="badge warn">
        <AlertTriangle size={10} aria-hidden="true" />
        <span>cancelled</span>
      </span>
    );
  }
  return (
    <span className="badge err">
      <XCircle size={10} aria-hidden="true" />
      <span>failed</span>
    </span>
  );
}

function effectiveTtft(summary: BenchmarkModelSummary): number | null {
  return summary.warm_median_ttft_ms ?? summary.median_ttft_ms;
}

export function BenchmarksView({
  onSelectCall,
  onInspectRunCalls,
  initialRunId,
  benchmarkEvent,
  benchmarkRevision,
}: BenchmarksViewProps) {
  const [presets, setPresets] = useState<BenchmarkPreset[]>([]);
  const [availableModels, setAvailableModels] = useState<AvailableOllamaModel[]>([]);
  const [knownModels, setKnownModels] = useState<string[]>([]);
  const [runs, setRuns] = useState<BenchmarkRunListItem[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(initialRunId);
  const [selectedRun, setSelectedRun] = useState<BenchmarkRunDetail | null>(null);
  const [loadingRuns, setLoadingRuns] = useState(true);
  const [loadingDetail, setLoadingDetail] = useState(false);

  // Launcher form state
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  const [manualModel, setManualModel] = useState('');
  const [promptSet, setPromptSet] = useState<string>('quick');
  const [customPrompts, setCustomPrompts] = useState<
    Array<{ task_type: string; prompt_text: string }>
  >([
    {
      task_type: 'coding',
      prompt_text:
        'Write a concise Python function to check if two strings are anagrams, with type hints and a brief explanation.',
    },
  ]);
  const [repetitions, setRepetitions] = useState(3);
  const [temperature, setTemperature] = useState(0);
  const [numPredict, setNumPredict] = useState(256);
  const [seed, setSeed] = useState<string>('42');
  const [warmup, setWarmup] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [exportingKey, setExportingKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [trialsExpanded, setTrialsExpanded] = useState(true);

  const loadMetaAndRuns = useCallback(async () => {
    setLoadingRuns(true);
    try {
      const [presetList, modelData, runsData] = await Promise.all([
        fetchBenchmarkPresets(),
        fetchBenchmarkModels(),
        fetchBenchmarks(25, 0),
      ]);
      setPresets(presetList);
      setAvailableModels(modelData.models);
      setKnownModels(modelData.known_models);
      setRuns(runsData.runs);
      setActiveRunId(runsData.active_run_id);

      setSelectedModels((prev) => {
        if (prev.length > 0) return prev;
        if (modelData.models.length >= 2) {
          return [modelData.models[0].name, modelData.models[1].name];
        }
        if (modelData.models.length === 1) {
          return [modelData.models[0].name];
        }
        return [];
      });

      setSelectedRunId((prev) => {
        if (initialRunId && runsData.runs.some((r) => r.id === initialRunId)) {
          return initialRunId;
        }
        if (prev && runsData.runs.some((r) => r.id === prev)) return prev;
        return runsData.active_run_id ?? runsData.runs[0]?.id ?? null;
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load benchmark data');
    } finally {
      setLoadingRuns(false);
    }
  }, [initialRunId]);

  const loadRunDetail = useCallback(async (runId: string) => {
    setLoadingDetail(true);
    try {
      const detail = await fetchBenchmarkById(runId);
      setSelectedRun(detail);
      setTrialsExpanded(detail.trials.length <= 30);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load benchmark run');
    } finally {
      setLoadingDetail(false);
    }
  }, []);

  useEffect(() => {
    void loadMetaAndRuns();
  }, [loadMetaAndRuns]);

  useEffect(() => {
    if (initialRunId) {
      setSelectedRunId(initialRunId);
    }
  }, [initialRunId]);

  useEffect(() => {
    if (!selectedRunId) {
      setSelectedRun(null);
      return;
    }
    void loadRunDetail(selectedRunId);
  }, [selectedRunId, loadRunDetail]);

  // React to live SSE benchmark events
  useEffect(() => {
    if (!benchmarkEvent || benchmarkRevision === 0) return;

    if (benchmarkEvent.event_type === 'benchmark_started') {
      setActiveRunId(benchmarkEvent.run_id);
      void loadMetaAndRuns();
      return;
    }

    if (benchmarkEvent.event_type === 'benchmark_progress') {
      setActiveRunId(benchmarkEvent.run_id);
      setRuns((prev) =>
        prev.map((r) =>
          r.id === benchmarkEvent.run_id
            ? {
                ...r,
                status: benchmarkEvent.status,
                completed_trials: benchmarkEvent.completed_trials,
                failed_trials: benchmarkEvent.failed_trials,
                total_trials: benchmarkEvent.total_trials,
              }
            : r,
        ),
      );
      if (selectedRunId === benchmarkEvent.run_id) {
        void fetchBenchmarkById(benchmarkEvent.run_id)
          .then((detail) => setSelectedRun(detail))
          .catch(() => {
            // ignore transient refresh failure during progress
          });
      }
      return;
    }

    if (benchmarkEvent.event_type === 'benchmark_completed') {
      setActiveRunId(null);
      void loadMetaAndRuns();
      if (selectedRunId === benchmarkEvent.run_id) {
        void loadRunDetail(benchmarkEvent.run_id);
      }
    }
  }, [benchmarkEvent, benchmarkRevision, selectedRunId, loadMetaAndRuns, loadRunDetail]);

  const toggleModelSelection = (name: string) => {
    setSelectedModels((prev) =>
      prev.includes(name) ? prev.filter((m) => m !== name) : [...prev, name],
    );
  };

  const addManualModel = () => {
    const trimmed = manualModel.trim();
    if (!trimmed) return;
    setSelectedModels((prev) => (prev.includes(trimmed) ? prev : [...prev, trimmed]));
    setManualModel('');
  };

  const activePreset = useMemo(
    () => presets.find((p) => p.id === promptSet) ?? null,
    [presets, promptSet],
  );

  const promptCount =
    promptSet === 'custom'
      ? customPrompts.filter((p) => p.prompt_text.trim()).length
      : (activePreset?.prompts.length ?? 0);

  const plannedTrialCount = selectedModels.length * promptCount * repetitions;

  const handleStart = async () => {
    setError(null);
    if (selectedModels.length === 0) {
      setError('Select at least one Ollama model to benchmark.');
      return;
    }
    const validCustom = customPrompts
      .map((p) => ({
        task_type: p.task_type.trim() || 'general',
        prompt_text: p.prompt_text.trim(),
      }))
      .filter((p) => p.prompt_text.length > 0);
    if (promptSet === 'custom' && validCustom.length === 0) {
      setError('Add at least one non-empty custom prompt.');
      return;
    }

    setSubmitting(true);
    try {
      const parsedSeed = seed.trim() === '' ? null : Number.parseInt(seed, 10);
      const detail = await startBenchmark({
        models: selectedModels,
        prompt_set: promptSet,
        repetitions,
        temperature,
        num_predict: numPredict > 0 ? numPredict : null,
        seed: Number.isFinite(parsedSeed) ? parsedSeed : null,
        warmup,
        prompts: promptSet === 'custom' ? validCustom : undefined,
      });
      setActiveRunId(detail.id);
      setSelectedRunId(detail.id);
      setSelectedRun(detail);
      const runsData = await fetchBenchmarks(25, 0);
      setRuns(runsData.runs);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to start benchmark run');
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async (runId: string) => {
    setError(null);
    setCancelling(true);
    try {
      const updated = await cancelBenchmark(runId);
      setActiveRunId(null);
      setSelectedRun(updated);
      const runsData = await fetchBenchmarks(25, 0);
      setRuns(runsData.runs);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to cancel benchmark run');
    } finally {
      setCancelling(false);
    }
  };

  const handleExportBenchmark = async (
    runId: string,
    format: 'csv' | 'json',
    scope: 'summary' | 'prompts' | 'trials' = 'summary',
  ) => {
    setError(null);
    const key = `${format}:${scope}`;
    setExportingKey(key);
    try {
      const url = buildBenchmarkExportUrl(runId, format, scope);
      const suffix = format === 'csv' && scope !== 'summary' ? `-${scope}` : '';
      await downloadFromUrl(url, `benchmark-${runId.slice(0, 8)}${suffix}.${format}`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to export benchmark baseline');
    } finally {
      setExportingKey(null);
    }
  };

  const modelChoices = useMemo(() => {
    const installedNames = new Set(availableModels.map((m) => m.name));
    const extras: AvailableOllamaModel[] = knownModels
      .filter((name) => !installedNames.has(name))
      .map((name) => ({
        name,
        model: name,
        size_mb: null,
        quantization: null,
        parameter_size: null,
        family: null,
      }));
    return [...availableModels, ...extras];
  }, [availableModels, knownModels]);

  const maxMedianTps = useMemo(() => {
    if (!selectedRun) return 0;
    return Math.max(0, ...selectedRun.by_model.map((m) => m.median_tps ?? 0));
  }, [selectedRun]);

  const maxTtft = useMemo(() => {
    if (!selectedRun) return 0;
    return Math.max(0, ...selectedRun.by_model.map((m) => effectiveTtft(m) ?? 0));
  }, [selectedRun]);

  const fastestModel = useMemo(() => {
    if (!selectedRun || selectedRun.by_model.length < 2) return null;
    const candidates = selectedRun.by_model.filter((m) => m.median_tps !== null);
    if (candidates.length < 2) return null;
    return candidates.reduce((best, cur) =>
      (cur.median_tps ?? -1) > (best.median_tps ?? -1) ? cur : best,
    ).model;
  }, [selectedRun]);

  return (
    <div className="benchmarks-layout">
      {/* Launcher Panel */}
      <section className="panel" aria-label="Benchmark runner">
        <div className="panel-header">
          <h2 className="panel-title">
            <BarChart3 size={13} aria-hidden="true" />
            <span>Run Fixed-Prompt Benchmark</span>
          </h2>
          <div className="panel-meta mono">
            <span>native /api/chat</span>
            <span>{plannedTrialCount} trials planned</span>
            <button
              type="button"
              className="icon-btn"
              onClick={() => void loadMetaAndRuns()}
              aria-label="Refresh models and benchmark runs"
            >
              <RefreshCw size={12} />
            </button>
          </div>
        </div>

        <div className="bench-launcher-body">
          {error && (
            <div className="callout err">
              <AlertTriangle size={14} aria-hidden="true" />
              <span>{error}</span>
            </div>
          )}

          <div className="bench-launcher-grid">
            {/* Models Picker */}
            <div className="bench-field-group">
              <div className="detail-label">Models to Compare (first = baseline)</div>
              {modelChoices.length > 0 && (
                <div className="model-chips-wrap">
                  {modelChoices.map((m) => {
                    const selected = selectedModels.includes(m.name);
                    return (
                      <button
                        key={m.name}
                        type="button"
                        className={`model-chip ${selected ? 'selected' : ''}`}
                        onClick={() => toggleModelSelection(m.name)}
                        aria-pressed={selected}
                      >
                        <span className="mono">{m.name}</span>
                        {m.quantization && <span className="badge">{m.quantization}</span>}
                        {m.size_mb !== null && (
                          <span className="mono" style={{ fontSize: 10, color: 'var(--text-dim)' }}>
                            {(m.size_mb / 1024).toFixed(1)}G
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>
              )}

              <div className="inline-add-row">
                <input
                  className="input mono"
                  style={{ flex: 1 }}
                  placeholder="Add model tag (e.g. llama3.2:3b-q8_0)"
                  value={manualModel}
                  onChange={(e) => setManualModel(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter') {
                      e.preventDefault();
                      addManualModel();
                    }
                  }}
                />
                <button type="button" className="btn-secondary" onClick={addManualModel}>
                  <Plus size={12} aria-hidden="true" />
                  <span>Add</span>
                </button>
              </div>

              {selectedModels.length > 0 && (
                <div className="selected-models-list">
                  {selectedModels.map((name, idx) => (
                    <span key={name} className="selected-model-tag mono">
                      <span>{name}</span>
                      {idx === 0 && <span className="badge cyan">baseline</span>}
                      <button
                        type="button"
                        className="search-clear"
                        onClick={() => toggleModelSelection(name)}
                        aria-label={`Remove ${name}`}
                      >
                        <X size={11} />
                      </button>
                    </span>
                  ))}
                </div>
              )}
            </div>

            {/* Settings */}
            <div className="bench-field-group">
              <div className="detail-label">Prompt Set &amp; Settings</div>
              <div className="bench-settings-grid">
                <label className="field-label">
                  <span>Prompt Set</span>
                  <select
                    className="select"
                    value={promptSet}
                    onChange={(e) => setPromptSet(e.target.value)}
                  >
                    {presets.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.name}
                      </option>
                    ))}
                    <option value="custom">Custom prompts</option>
                  </select>
                </label>

                <label className="field-label">
                  <span>Repetitions</span>
                  <input
                    className="input mono"
                    type="number"
                    min={1}
                    max={20}
                    value={repetitions}
                    onChange={(e) =>
                      setRepetitions(Math.max(1, Math.min(20, Number(e.target.value) || 1)))
                    }
                  />
                </label>

                <label className="field-label">
                  <span>Temperature</span>
                  <input
                    className="input mono"
                    type="number"
                    min={0}
                    max={2}
                    step={0.1}
                    value={temperature}
                    onChange={(e) =>
                      setTemperature(Math.max(0, Math.min(2, Number(e.target.value) || 0)))
                    }
                  />
                </label>

                <label className="field-label">
                  <span>Max Tokens</span>
                  <input
                    className="input mono"
                    type="number"
                    min={1}
                    max={4096}
                    value={numPredict}
                    onChange={(e) => setNumPredict(Math.max(1, Number(e.target.value) || 256))}
                  />
                </label>

                <label className="field-label">
                  <span>Seed</span>
                  <input
                    className="input mono"
                    type="number"
                    placeholder="none"
                    value={seed}
                    onChange={(e) => setSeed(e.target.value)}
                  />
                </label>

                <label className="checkbox-field">
                  <input
                    type="checkbox"
                    checked={warmup}
                    onChange={(e) => setWarmup(e.target.checked)}
                  />
                  <span>Warmup call per model</span>
                </label>
              </div>

              <div className="bench-action-row">
                {activeRunId ? (
                  <button
                    type="button"
                    className="btn-danger"
                    disabled={cancelling}
                    onClick={() => void handleCancel(activeRunId)}
                  >
                    <Square size={12} aria-hidden="true" />
                    <span>{cancelling ? 'Cancelling...' : 'Cancel active run'}</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={submitting || selectedModels.length === 0 || promptCount === 0}
                    onClick={() => void handleStart()}
                  >
                    <Play size={12} aria-hidden="true" />
                    <span>
                      {submitting
                        ? 'Starting...'
                        : `Run Benchmark (${plannedTrialCount} trials)`}
                    </span>
                  </button>
                )}
              </div>
            </div>
          </div>

          {/* Prompt Preview or Custom Editor */}
          {promptSet === 'custom' ? (
            <div className="prompt-preview-box">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="detail-label">Custom Prompts</span>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() =>
                    setCustomPrompts((prev) => [...prev, { task_type: 'general', prompt_text: '' }])
                  }
                >
                  <Plus size={11} aria-hidden="true" />
                  <span>Add prompt</span>
                </button>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                {customPrompts.map((p, idx) => (
                  <div key={idx} className="custom-prompt-row">
                    <input
                      className="input mono"
                      style={{ width: 130 }}
                      placeholder="task type"
                      value={p.task_type}
                      onChange={(e) =>
                        setCustomPrompts((prev) =>
                          prev.map((item, i) =>
                            i === idx ? { ...item, task_type: e.target.value } : item,
                          ),
                        )
                      }
                    />
                    <input
                      className="input"
                      style={{ flex: 1 }}
                      placeholder="Enter fixed benchmark prompt..."
                      value={p.prompt_text}
                      onChange={(e) =>
                        setCustomPrompts((prev) =>
                          prev.map((item, i) =>
                            i === idx ? { ...item, prompt_text: e.target.value } : item,
                          ),
                        )
                      }
                    />
                    {customPrompts.length > 1 && (
                      <button
                        type="button"
                        className="icon-btn"
                        onClick={() =>
                          setCustomPrompts((prev) => prev.filter((_, i) => i !== idx))
                        }
                        aria-label="Remove prompt"
                      >
                        <Trash2 size={12} />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          ) : (
            activePreset && (
              <div className="prompt-preview-box">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
                  <span className="detail-label">{activePreset.description}</span>
                  <span className="badge">{activePreset.prompts.length} prompts</span>
                </div>
                <div className="prompt-preview-list">
                  {activePreset.prompts.map((p) => (
                    <div key={p.id} className="prompt-preview-item">
                      <span className="badge">{p.task_type ?? 'general'}</span>
                      <span className="prompt-preview-text">{p.prompt_text}</span>
                    </div>
                  ))}
                </div>
              </div>
            )
          )}
        </div>
      </section>

      {/* Recent Runs Strip */}
      <section className="panel" aria-label="Recent benchmark runs">
        <div className="panel-header">
          <h2 className="panel-title">
            <History size={13} aria-hidden="true" />
            <span>Benchmark Runs</span>
          </h2>
          <span className="panel-meta mono">{runs.length} runs</span>
        </div>

        {loadingRuns ? (
          <div className="empty-state">Loading benchmark runs...</div>
        ) : runs.length === 0 ? (
          <div className="empty-state">
            No benchmark runs yet. Select two models or quantizations above and start a comparison.
          </div>
        ) : (
          <div className="runs-strip">
            {runs.map((run) => {
              const isSelected = selectedRunId === run.id;
              return (
                <button
                  key={run.id}
                  type="button"
                  className={`run-card ${isSelected ? 'selected' : ''}`}
                  onClick={() => setSelectedRunId(run.id)}
                >
                  <div className="run-card-top">
                    <BenchmarkStatusPill status={run.status} />
                    <span className="mono" style={{ fontSize: 10, color: 'var(--text-dim)' }}>
                      {formatTime(run.created_at)}
                    </span>
                  </div>
                  <div className="mono" style={{ fontSize: 11, color: 'var(--text)' }}>
                    {run.prompt_set} · {run.repetitions}× · {run.completed_trials}/{run.total_trials}
                  </div>
                  <div className="run-card-models">
                    {run.model_summaries.map((ms) => (
                      <div key={ms.model} className="run-card-model-row mono">
                        <span className="truncate-label" style={{ maxWidth: 150 }}>
                          {ms.model}
                        </span>
                        <span style={{ color: 'var(--cyan)' }}>
                          {ms.median_tps !== null ? `${formatNumber(ms.median_tps, 1)} t/s` : 'n/a'}
                        </span>
                      </div>
                    ))}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>

      {/* Selected Run Side-by-Side Comparison */}
      {selectedRun && (
        <section className="panel" aria-label="Benchmark comparison">
          <div className="panel-header">
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <h2 className="panel-title">
                <Clock size={13} aria-hidden="true" />
                <span>Side-by-Side Comparison</span>
              </h2>
              <BenchmarkStatusPill status={selectedRun.status} />
              <span className="mono" style={{ fontSize: 11, color: 'var(--text-dim)' }}>
                {selectedRun.id.slice(0, 8)}
              </span>
            </div>

            <div className="panel-meta mono" style={{ flexWrap: 'wrap' }}>
              <span className="badge">{selectedRun.prompt_set}</span>
              <span className="badge">{selectedRun.repetitions} reps</span>
              <span className="badge">temp {selectedRun.settings.temperature ?? 'default'}</span>
              {selectedRun.settings.num_predict !== undefined &&
                selectedRun.settings.num_predict !== null && (
                  <span className="badge">max {selectedRun.settings.num_predict}</span>
                )}
              {selectedRun.settings.seed !== undefined && selectedRun.settings.seed !== null && (
                <span className="badge">seed {selectedRun.settings.seed}</span>
              )}
              <button
                type="button"
                className="btn-ghost"
                disabled={exportingKey !== null}
                onClick={() => void handleExportBenchmark(selectedRun.id, 'json')}
              >
                <Download size={11} aria-hidden="true" />
                <span>{exportingKey === 'json:summary' ? 'Exporting…' : 'Export JSON'}</span>
              </button>
              <button
                type="button"
                className="btn-ghost"
                disabled={exportingKey !== null}
                onClick={() => void handleExportBenchmark(selectedRun.id, 'csv', 'summary')}
              >
                <Download size={11} aria-hidden="true" />
                <span>{exportingKey === 'csv:summary' ? 'Exporting…' : 'Export CSV'}</span>
              </button>
              <button
                type="button"
                className="btn-ghost"
                disabled={exportingKey !== null}
                onClick={() => void handleExportBenchmark(selectedRun.id, 'csv', 'prompts')}
              >
                <Download size={11} aria-hidden="true" />
                <span>{exportingKey === 'csv:prompts' ? 'Exporting…' : 'Prompts CSV'}</span>
              </button>
              <button
                type="button"
                className="btn-ghost"
                onClick={() => onInspectRunCalls(selectedRun.id)}
              >
                Inspect in History
              </button>
              {selectedRun.status === 'running' && (
                <button
                  type="button"
                  className="btn-danger"
                  style={{ height: 26, padding: '0 8px', fontSize: 11 }}
                  disabled={cancelling}
                  onClick={() => void handleCancel(selectedRun.id)}
                >
                  <Square size={10} aria-hidden="true" />
                  <span>Cancel</span>
                </button>
              )}
            </div>
          </div>

          {selectedRun.status === 'running' && (
            <div className="bench-progress-wrap">
              <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11 }}>
                <span>
                  Running {selectedRun.progress.current_model ?? '...'}
                  {selectedRun.progress.current_repetition
                    ? ` (rep ${selectedRun.progress.current_repetition})`
                    : ''}
                </span>
                <span>
                  {selectedRun.progress.completed_trials} / {selectedRun.progress.total_trials} trials
                </span>
              </div>
              <div
                className="gauge-track"
                role="progressbar"
                aria-label="Benchmark progress"
                aria-valuemin={0}
                aria-valuemax={Math.max(1, selectedRun.progress.total_trials)}
                aria-valuenow={selectedRun.progress.completed_trials}
                aria-valuetext={`${selectedRun.progress.completed_trials} of ${selectedRun.progress.total_trials} trials completed`}
              >
                <div
                  className="gauge-fill cyan"
                  style={{
                    width: `${
                      selectedRun.progress.total_trials > 0
                        ? Math.min(
                            100,
                            (selectedRun.progress.completed_trials /
                              selectedRun.progress.total_trials) *
                              100,
                          )
                        : 0
                    }%`,
                  }}
                />
              </div>
            </div>
          )}

          {selectedRun.error_message && (
            <div style={{ padding: '12px 14px 0' }}>
              <div className="callout err">
                <XCircle size={14} aria-hidden="true" />
                <span className="mono">{selectedRun.error_message}</span>
              </div>
            </div>
          )}

          {loadingDetail && !selectedRun.by_model.length ? (
            <div className="empty-state">Loading benchmark results...</div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 14, padding: 14 }}>
              {/* Model Comparison Table */}
              <div className="table-wrap" style={{ border: '1px solid var(--border)', borderRadius: 6 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Model / Quant</th>
                      <th className="num">Median TPS</th>
                      <th className="num">TPS Range</th>
                      <th className="num">Warm TTFT</th>
                      <th className="num">Median Load</th>
                      <th className="num">Model VRAM %</th>
                      <th className="num">GPU / Peak VRAM</th>
                      <th className="num">Trials</th>
                    </tr>
                  </thead>
                  <tbody>
                    {selectedRun.by_model.map((m, idx) => {
                      const isBaseline = idx === 0;
                      const isFastest = fastestModel === m.model;
                      const effTtft = effectiveTtft(m);
                      return (
                        <tr key={m.model} style={{ cursor: 'default' }}>
                          <td>
                            <span className="model-cell mono">
                              <strong>{m.model}</strong>
                              {m.quantization && <span className="badge">{m.quantization}</span>}
                              {isBaseline && <span className="badge">baseline</span>}
                              {isFastest && <span className="badge ok">fastest</span>}
                            </span>
                          </td>
                          <td className="num mono">
                            <span style={{ color: 'var(--cyan)', fontWeight: 600 }}>
                              {formatNumber(m.median_tps, 2)}
                            </span>
                            {!isBaseline && m.tps_delta_pct !== null && (
                              <span
                                className="delta-tag"
                                style={{
                                  color: m.tps_delta_pct >= 0 ? 'var(--green)' : 'var(--amber)',
                                }}
                              >
                                {formatDeltaPct(m.tps_delta_pct)}
                              </span>
                            )}
                          </td>
                          <td className="num mono" style={{ color: 'var(--text-muted)' }}>
                            {m.min_tps !== null && m.max_tps !== null
                              ? `${formatNumber(m.min_tps, 1)}–${formatNumber(m.max_tps, 1)}`
                              : 'n/a'}
                          </td>
                          <td className="num mono">
                            <span>{formatMs(effTtft)}</span>
                            {!isBaseline && m.ttft_delta_pct !== null && (
                              <span
                                className="delta-tag"
                                style={{
                                  color: m.ttft_delta_pct <= 0 ? 'var(--green)' : 'var(--amber)',
                                }}
                              >
                                {formatDeltaPct(m.ttft_delta_pct)}
                              </span>
                            )}
                            {m.cold_start_count > 0 && (
                              <div style={{ fontSize: 10, color: 'var(--text-dim)' }}>
                                all: {formatMs(m.median_ttft_ms)} ({m.cold_start_count} cold)
                              </div>
                            )}
                          </td>
                          <td className="num mono">
                            <div>{formatMs(m.median_load_ms)}</div>
                            {m.max_load_ms !== null &&
                              m.median_load_ms !== null &&
                              m.max_load_ms > m.median_load_ms * 1.5 && (
                                <div style={{ fontSize: 10, color: 'var(--text-dim)' }}>
                                  max: {formatMs(m.max_load_ms)}
                                </div>
                              )}
                          </td>
                          <td
                            className="num mono"
                            style={{
                              color:
                                m.avg_model_vram_pct !== null && m.avg_model_vram_pct < 100
                                  ? 'var(--amber)'
                                  : 'var(--text-muted)',
                            }}
                          >
                            {m.avg_model_vram_pct !== null ? (
                              <span className="inline-metric">
                                <span>{m.avg_model_vram_pct.toFixed(1)}%</span>
                                {m.avg_model_vram_pct < 100 && (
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
                            {m.avg_gpu_util_pct !== null || m.max_vram_used_mb !== null
                              ? `${formatPct(m.avg_gpu_util_pct, 0)} · ${formatGiB(m.max_vram_used_mb, 2)}`
                              : 'n/a'}
                          </td>
                          <td className="num mono">
                            <span>
                              {m.ok_trials}/{m.total_trials}
                            </span>
                            {m.error_trials + m.cancelled_trials > 0 && (
                              <span className="badge err" style={{ marginLeft: 5 }}>
                                <XCircle size={10} aria-hidden="true" />
                                <span>{m.error_trials + m.cancelled_trials} err</span>
                              </span>
                            )}
                            {m.tps_includes_unreliable && (
                              <div style={{ marginTop: 3 }}>
                                <span className="badge warn">
                                  <AlertTriangle size={10} aria-hidden="true" />
                                  <span>incl. short</span>
                                </span>
                              </div>
                            )}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              {/* Side-by-Side Visual Bars */}
              {selectedRun.by_model.length > 0 && (
                <div className="compare-bars-grid">
                  <div className="compare-bar-card">
                    <div className="detail-label" style={{ marginBottom: 8 }}>
                      Median TPS (higher is better)
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                      {selectedRun.by_model.map((m) => (
                        <div key={m.model} className="compare-bar-row">
                          <div className="compare-bar-top mono">
                            <span>{m.model}</span>
                            <span style={{ color: 'var(--cyan)' }}>
                              {formatNumber(m.median_tps, 1)} t/s
                            </span>
                          </div>
                          <div className="task-bar-track">
                            <div
                              className="task-bar-fill"
                              style={{
                                width: `${
                                  maxMedianTps > 0 && m.median_tps !== null
                                    ? (m.median_tps / maxMedianTps) * 100
                                    : 0
                                }%`,
                              }}
                            />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="compare-bar-card">
                    <div className="detail-label" style={{ marginBottom: 8 }}>
                      Warm Median TTFT (lower is better)
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                      {selectedRun.by_model.map((m) => {
                        const val = effectiveTtft(m);
                        return (
                          <div key={m.model} className="compare-bar-row">
                            <div className="compare-bar-top mono">
                              <span>{m.model}</span>
                              <span style={{ color: 'var(--amber)' }}>{formatMs(val)}</span>
                            </div>
                            <div className="task-bar-track">
                              <div
                                className="task-bar-fill amber"
                                style={{
                                  width: `${
                                    maxTtft > 0 && val !== null ? (val / maxTtft) * 100 : 0
                                  }%`,
                                }}
                              />
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              )}

              {/* Per-Prompt Matrix */}
              {selectedRun.by_prompt.length > 0 && (
                <div>
                  <div className="detail-label" style={{ marginBottom: 6 }}>
                    Per-Prompt Median Breakdown
                  </div>
                  <div
                    className="table-wrap"
                    style={{ border: '1px solid var(--border)', borderRadius: 6 }}
                  >
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Prompt</th>
                          {selectedRun.by_model.map((m) => (
                            <th key={m.model} className="num">
                              <span className="mono">{m.model}</span>
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {selectedRun.by_prompt.map((row) => (
                          <tr key={row.prompt_id} style={{ cursor: 'default' }}>
                            <td style={{ whiteSpace: 'normal', maxWidth: 360 }}>
                              <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                                <span className="badge" style={{ alignSelf: 'flex-start' }}>
                                  {row.task_type ?? 'general'}
                                </span>
                                <span style={{ color: 'var(--text-muted)', fontSize: 12 }}>
                                  {row.prompt_text}
                                </span>
                              </div>
                            </td>
                            {row.models.map((pm) => (
                              <td key={pm.model} className="num mono">
                                <div style={{ color: 'var(--cyan)', fontWeight: 600 }}>
                                  {pm.median_tps !== null
                                    ? `${formatNumber(pm.median_tps, 1)} t/s`
                                    : 'n/a'}
                                </div>
                                <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                                  TTFT {formatMs(pm.warm_median_ttft_ms ?? pm.median_ttft_ms)}
                                </div>
                                <div style={{ fontSize: 10, color: 'var(--text-dim)' }}>
                                  load {formatMs(pm.median_load_ms)} ·{' '}
                                  {pm.median_output_tokens !== null
                                    ? `${Math.round(pm.median_output_tokens)} tok`
                                    : 'n/a'}
                                </div>
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Individual Trials Table */}
              <div>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="section-toggle"
                    aria-expanded={trialsExpanded}
                    onClick={() => setTrialsExpanded((v) => !v)}
                  >
                    {trialsExpanded ? (
                      <ChevronDown size={13} aria-hidden="true" />
                    ) : (
                      <ChevronRight size={13} aria-hidden="true" />
                    )}
                    <span className="detail-label">
                      Individual Trials ({selectedRun.trials.length}) — click any row for matched hardware samples
                    </span>
                  </button>
                  <button
                    type="button"
                    className="btn-ghost"
                    disabled={exportingKey !== null}
                    onClick={() => void handleExportBenchmark(selectedRun.id, 'csv', 'trials')}
                  >
                    <Download size={11} aria-hidden="true" />
                    <span>{exportingKey === 'csv:trials' ? 'Exporting…' : 'Trials CSV'}</span>
                  </button>
                </div>

                {trialsExpanded && selectedRun.trials.length > 0 && (
                  <div
                    className="table-wrap"
                    style={{ border: '1px solid var(--border)', borderRadius: 6, marginTop: 6 }}
                  >
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Time</th>
                          <th>Model</th>
                          <th>Task</th>
                          <th className="num">Out Tok</th>
                          <th className="num">TPS</th>
                          <th className="num">TTFT</th>
                          <th className="num">Load</th>
                          <th className="num">GPU / Peak VRAM</th>
                          <th>Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {selectedRun.trials.map((trial) => {
                          const hw = trial.hardware_summary;
                          const hasHw = hw != null && hw.sample_count > 0;
                          const unreliable = trial.status === 'ok' && !trial.is_reliable_tps;
                          return (
                            <tr
                              key={trial.id}
                              tabIndex={0}
                              onClick={() => onSelectCall(trial.id)}
                              onKeyDown={(e) => {
                                if (e.key === 'Enter' || e.key === ' ') {
                                  e.preventDefault();
                                  onSelectCall(trial.id);
                                }
                              }}
                            >
                              <td className="mono" style={{ color: 'var(--text-dim)' }}>
                                {formatTime(trial.started_at)}
                              </td>
                              <td className="mono">
                                <span className="model-cell">
                                  <span>{trial.model}</span>
                                  {trial.quantization && (
                                    <span className="badge">{trial.quantization}</span>
                                  )}
                                </span>
                              </td>
                              <td style={{ color: 'var(--text-muted)' }}>
                                {trial.task_type ?? '—'}
                              </td>
                              <td className="num mono">{trial.output_tokens ?? 'n/a'}</td>
                              <td
                                className="num mono"
                                style={{
                                  color: unreliable ? 'var(--amber)' : 'var(--cyan)',
                                }}
                              >
                                <span className="inline-metric">
                                  <span>{formatNumber(trial.tps, 1)}</span>
                                  {unreliable && (
                                    <span className="badge warn" style={{ marginLeft: 5 }}>
                                      <AlertTriangle size={10} aria-hidden="true" />
                                      <span>unrel.</span>
                                    </span>
                                  )}
                                </span>
                              </td>
                              <td className="num mono">
                                <span className="inline-metric">
                                  <span>{formatMs(trial.ttft_ms)}</span>
                                  {trial.is_cold_start && (
                                    <span className="badge warn" style={{ marginLeft: 5 }}>
                                      <Snowflake size={10} aria-hidden="true" />
                                      <span>cold</span>
                                    </span>
                                  )}
                                </span>
                              </td>
                              <td className="num mono">{formatMs(trial.load_ms)}</td>
                              <td className="num mono" style={{ color: 'var(--text-muted)' }}>
                                {hasHw
                                  ? `${formatPct(hw.avg_gpu_util_pct, 0)} · ${formatGiB(hw.max_vram_used_mb, 2)}`
                                  : 'n/a'}
                              </td>
                              <td>
                                <StatusBadge status={trial.status} />
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
