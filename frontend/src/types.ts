export type ApiType = 'openai' | 'native';
export type CallStatus = 'ok' | 'error' | 'cancelled';
export type TpsSource = 'engine' | 'proxy' | null;

export interface InferenceCall {
  id: string;
  trace_id: string | null;
  agent_name: string | null;
  task_type: string | null;
  model: string;
  quantization: string | null;
  engine: string;
  api_type: ApiType;
  status: CallStatus;
  error_message: string | null;
  input_tokens: number | null;
  output_tokens: number | null;
  load_ms: number | null;
  is_cold_start: boolean | null;
  ttft_ms: number | null;
  generation_ms: number | null;
  tps: number | null;
  tps_source: TpsSource;
  is_reliable_tps: boolean;
  model_vram_pct: number | null;
  prompt_text: string | null;
  response_text: string | null;
  benchmark_run_id: string | null;
  benchmark_prompt_id: string | null;
  started_at: number;
  completed_at: number;
  hardware_summary?: HardwareSummary | null;
  hardware_samples?: HardwareSample[];
  benchmark_prompt?: BenchmarkPromptInfo | null;
}

export interface ActiveCall {
  id: string;
  model: string;
  api_type: ApiType;
  agent_name: string | null;
  task_type: string | null;
  trace_id: string | null;
  is_cold_start: boolean | null;
  model_vram_pct: number | null;
  started_at: number;
  ttft_ms: number | null;
  elapsed_ms: number;
  output_chunks: number;
  state: 'streaming';
}

export interface LoadedModelInfo {
  name: string;
  size_mb: number | null;
  size_vram_mb: number | null;
  model_vram_pct: number | null;
}

export interface HardwareSample {
  id?: number;
  gpu_util_pct: number | null;
  vram_used_mb: number | null;
  ram_used_mb: number | null;
  temperature_c: number | null;
  sampled_at: number;
}

export interface HardwareSummary {
  sample_count: number;
  avg_gpu_util_pct: number | null;
  max_gpu_util_pct: number | null;
  avg_vram_used_mb: number | null;
  max_vram_used_mb: number | null;
  avg_ram_used_mb: number | null;
  max_ram_used_mb: number | null;
  avg_temperature_c: number | null;
  max_temperature_c: number | null;
}

export interface HardwareReading extends HardwareSample {
  vram_total_mb?: number | null;
  ram_total_mb?: number | null;
  gpu_name?: string | null;
  backend?: string;
  persisted?: boolean;
}

export interface AlertDefaults {
  max_ttft_ms: number;
  min_tps: number;
  ignore_cold_starts: boolean;
}

export interface AlertThresholds {
  enabled: boolean;
  maxTtftMs: number;
  minTps: number;
  ignoreColdStarts: boolean;
}

export interface SystemStatus {
  ollama_online: boolean;
  ollama_version: string | null;
  loaded_models: LoadedModelInfo[];
  hardware: HardwareReading | null;
  poller_active: boolean;
  alert_defaults?: AlertDefaults;
}

export interface MetricsSummary {
  total_calls: number;
  ok_calls: number;
  error_calls: number;
  cancelled_calls: number;
  reliable_calls: number;
  avg_tps: number | null;
  median_tps: number | null;
  latest_tps: number | null;
  warm_avg_ttft_ms: number | null;
  cold_avg_ttft_ms: number | null;
  cold_start_count: number;
  latest_ttft_ms: number | null;
  avg_load_ms: number | null;
}

export interface TaskTypeMetric {
  task_type: string;
  call_count: number;
  reliable_count: number;
  avg_tps: number | null;
  median_tps: number | null;
  warm_avg_ttft_ms: number | null;
}

export interface ModelMetric {
  model: string;
  quantization: string | null;
  call_count: number;
  reliable_count: number;
  avg_tps: number | null;
  median_tps: number | null;
  warm_avg_ttft_ms: number | null;
  avg_model_vram_pct: number | null;
}

export interface AgentMetric {
  agent_name: string;
  call_count: number;
  reliable_count: number;
  avg_tps: number | null;
  warm_avg_ttft_ms: number | null;
}

export interface TimelinePoint {
  id: string;
  started_at: number;
  completed_at: number;
  model: string;
  quantization: string | null;
  task_type: string | null;
  agent_name: string | null;
  tps: number | null;
  ttft_ms: number | null;
  model_vram_pct: number | null;
  is_cold_start: boolean | null;
  is_reliable_tps: boolean;
  output_tokens: number | null;
  avg_gpu_util_pct?: number | null;
  max_vram_used_mb?: number | null;
  avg_vram_used_mb?: number | null;
  avg_ram_used_mb?: number | null;
  avg_temperature_c?: number | null;
  hardware_sample_count?: number;
}

export interface MetricsPayload {
  summary: MetricsSummary;
  by_task_type: TaskTypeMetric[];
  by_model: ModelMetric[];
  by_agent: AgentMetric[];
  timeline: TimelinePoint[];
  hardware_samples?: HardwareSample[];
}

export interface SnapshotPayload {
  system: SystemStatus;
  active_calls: ActiveCall[];
  recent_calls: InferenceCall[];
  metrics: MetricsPayload;
}

export interface CallProgressPayload {
  id: string;
  ttft_ms: number | null;
  elapsed_ms: number;
  output_chunks: number;
}

export type StreamConnectionState = 'connecting' | 'live' | 'reconnecting';
export type NavTab = 'live' | 'calls' | 'benchmarks';

export type CallSortBy =
  | 'started_at'
  | 'tps'
  | 'ttft_ms'
  | 'load_ms'
  | 'output_tokens'
  | 'generation_ms';
export type SortDir = 'asc' | 'desc';

export interface CallsFacets {
  models: string[];
  agents: string[];
  task_types: string[];
  quantizations: string[];
}

export interface CallsResponse {
  calls: InferenceCall[];
  total: number;
  limit: number;
  offset: number;
  facets: CallsFacets;
}

export interface BenchmarkPromptInfo {
  id: string;
  prompt_set: string;
  task_type: string | null;
  prompt_text: string;
}

export interface AvailableOllamaModel {
  name: string;
  model: string;
  size_mb: number | null;
  quantization: string | null;
  parameter_size: string | null;
  family: string | null;
}

export interface BenchmarkModelsResponse {
  models: AvailableOllamaModel[];
  known_models: string[];
}

export interface BenchmarkPreset {
  id: string;
  name: string;
  description: string;
  prompts: BenchmarkPromptInfo[];
}

export type BenchmarkStatus = 'running' | 'completed' | 'cancelled' | 'failed';

export interface BenchmarkProgress {
  status: BenchmarkStatus;
  total_trials: number;
  completed_trials: number;
  failed_trials: number;
  current_model: string | null;
  current_prompt_id: string | null;
  current_repetition: number | null;
}

export interface BenchmarkSettings {
  models?: string[];
  prompt_ids?: string[];
  temperature?: number | null;
  num_predict?: number | null;
  seed?: number | null;
  keep_alive?: string | null;
  warmup?: boolean;
  status?: BenchmarkStatus;
  completed_at?: number | null;
  error_message?: string | null;
}

export interface BenchmarkModelSummary {
  model: string;
  quantization: string | null;
  total_trials: number;
  ok_trials: number;
  error_trials: number;
  cancelled_trials: number;
  reliable_trials: number;
  cold_start_count: number;
  tps_includes_unreliable: boolean;
  median_tps: number | null;
  mean_tps: number | null;
  min_tps: number | null;
  max_tps: number | null;
  median_ttft_ms: number | null;
  warm_median_ttft_ms: number | null;
  median_load_ms: number | null;
  max_load_ms: number | null;
  median_generation_ms: number | null;
  median_output_tokens: number | null;
  avg_model_vram_pct: number | null;
  avg_gpu_util_pct: number | null;
  max_vram_used_mb: number | null;
  tps_delta_pct: number | null;
  ttft_delta_pct: number | null;
}

export interface BenchmarkPromptModelResult {
  model: string;
  quantization: string | null;
  ok_trials: number;
  error_trials: number;
  reliable_trials: number;
  median_tps: number | null;
  median_ttft_ms: number | null;
  warm_median_ttft_ms: number | null;
  median_load_ms: number | null;
  median_output_tokens: number | null;
}

export interface BenchmarkPromptComparison {
  prompt_id: string;
  task_type: string | null;
  prompt_text: string;
  models: BenchmarkPromptModelResult[];
}

export interface BenchmarkRunListItem {
  id: string;
  prompt_set: string;
  repetitions: number;
  created_at: number;
  completed_at: number | null;
  status: BenchmarkStatus;
  error_message: string | null;
  models: string[];
  prompt_count: number;
  total_trials: number;
  completed_trials: number;
  failed_trials: number;
  settings: BenchmarkSettings;
  model_summaries: Array<{
    model: string;
    quantization: string | null;
    median_tps: number | null;
    warm_median_ttft_ms: number | null;
    median_load_ms: number | null;
    ok_trials: number;
    total_trials: number;
  }>;
}

export interface BenchmarkRunsResponse {
  runs: BenchmarkRunListItem[];
  active_run_id: string | null;
}

export interface BenchmarkRunDetail {
  id: string;
  prompt_set: string;
  repetitions: number;
  created_at: number;
  completed_at: number | null;
  status: BenchmarkStatus;
  error_message: string | null;
  settings: BenchmarkSettings;
  progress: BenchmarkProgress;
  prompts: BenchmarkPromptInfo[];
  by_model: BenchmarkModelSummary[];
  by_prompt: BenchmarkPromptComparison[];
  trials: InferenceCall[];
}

export interface BenchmarkCreatePayload {
  models: string[];
  prompt_set: string;
  repetitions: number;
  temperature: number;
  num_predict: number | null;
  seed: number | null;
  keep_alive?: string | null;
  warmup: boolean;
  prompts?: Array<{ task_type: string; prompt_text: string }>;
}

export interface BenchmarkEventPayload extends BenchmarkProgress {
  run_id: string;
  event_type: 'benchmark_started' | 'benchmark_progress' | 'benchmark_completed';
  error_message?: string | null;
}
