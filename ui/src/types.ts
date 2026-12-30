export type ExecutionProvider = "auto" | "gpu" | "npu" | "cuda" | "directml" | "cpu";
export type Precision = "standard" | "int8";
export type IndexStatus = "ready" | "indexing" | "stale" | "never_indexed";

export interface IndexConfig {
  id: string;
  name: string;
  description?: string | null;
  root_path: string;
  embed_model: string;
  allowed_extensions: string[];
  include_dirs: string[];
  ignore_dirs: string[];
  chunk_size: number;
  chunk_overlap: number;
  max_file_bytes: number;
  /** HTML files are source code, not pages to read. */
  html_source: boolean;
  precision: Precision;
  auto_update_on_search: boolean;
  auto_update_cooldown_hours: number;
  last_indexed_at: string | null;
  chunk_count: number;
}

export interface IndexInfo extends IndexConfig {
  status: IndexStatus;
  needs_rebuild: boolean;
  /** The last full build did not finish. */
  incomplete: boolean;
}

export interface SaveResult {
  index: IndexConfig;
  created: boolean;
  note: string | null;
  needs_rebuild: boolean;
}

export interface ModelSpec {
  id: string;
  dim: number;
  max_context: number;
  max_chunk_chars: number;
  description: string;
  /** FP32 size. */
  size_gb: number;
  /** Null when the model has no such version. */
  fp16_gb: number | null;
  int8_gb: number | null;
  recommended: boolean;
  multilingual: boolean;
}

/** Decides the precision models run in on this PC. */
export interface DeviceSummary {
  gpu: boolean;
  /** From the environment variable ALL_INDEX_FP16. */
  fp16_override: boolean | null;
}

export interface RunningModel {
  name: string;
  variant: "fp32" | "fp16" | "int8";
  device: string;
  sessions: number;
  warning: string | null;
  /** Bytes; null if it can't be measured. */
  gpu_memory: { used: number; limit: number; others: number } | null;
}

/** A saved choice of file types and folders. */
export interface FilePreset {
  name: string;
  allowed_extensions: string[];
  include_dirs: string[];
  ignore_dirs: string[];
  html_source: boolean;
}

export interface GlobalSettings {
  /** Default for indexes of source code. */
  active_embed_model: string;
  /** Default for indexes of documents, or of both. */
  document_embed_model: string;
  execution_provider: ExecutionProvider;
  embed_batch_size: number;
  embed_token_budget: number;
  force_fp32: boolean;
  resource_mode: "auto" | "max" | "low";
  reranker_model: string | null;
  rerank_candidates: number;
  auto_sync_max_files: number;
  snippet_max_lines: number;
  data_dir: string;
  gpu_features: string[];
  check_updates: boolean;
  app_version: string;
  default_precision: "standard" | "int8";
  setup_completed: boolean;
  index_count: number;
  /** The user's own presets; changed with `saveFilePresets` only. */
  file_presets: FilePreset[];
}

export interface HardwareSummary {
  hardware: {
    cpu_threads: number;
    ram_gb: number;
    gpus: { name: string; vram_gb: number; integrated: boolean }[];
  };
  recommendation: {
    tier: "gpu" | "small_gpu" | "integrated" | "cpu";
    model: string;
    document_model: string;
    precision: "standard" | "int8";
    resource_mode: "auto" | "max" | "low";
    reason: string;
  };
}

export interface UpdateInfo {
  current: string;
  latest: string;
  available: boolean;
  /** Release page ("What's new"). */
  url: string;
  notes: string;
  published_at: string | null;
}

export interface UpdateProgress {
  downloaded: number;
  total: number | null;
  done: boolean;
}

export type Phase =
  | "waiting"
  | "scanning"
  | "hashing"
  | "deleting"
  | "chunking"
  | "downloading_model"
  | "loading_model"
  | "embedding"
  | "building_index"
  | "done"
  | "cancelled"
  | "error";

export interface Progress {
  index_id: string;
  phase: Phase;
  files_scanned: number;
  files_total: number;
  files_changed: number;
  chunks_embedded: number;
  chunks_total: number;
  chunks_per_sec: number;
  elapsed_secs: number;
  eta_secs: number | null;
  files_chunked: number;
  files_to_chunk: number;
  index_step: number;
  index_steps: number;
  /** Model download in bytes; total is 0 until known. */
  download_done: number;
  download_total: number;
  message: string | null;
  model: RunningModel | null;
}

export interface SearchHit {
  path: string;
  start_line: number;
  end_line: number;
  score: number;
  text: string;
  context?: string;
  /** The file no longer contains this text. */
  outdated?: boolean;
  /** Converted document: `context` names the page or section, lines mean nothing. */
  document?: boolean;
}

export interface SearchOutcome {
  hits: SearchHit[];
  notes: string[];
}

export interface IndexPreview {
  files: number;
  bytes: number;
  folders: { path: string; files: number; bytes: number }[];
}

export interface FinishedEvent {
  index_id: string;
  ok: boolean;
  cancelled: boolean;
  message: string;
  warning: string | null;
}

export interface AgentInfo {
  id: string;
  name: string;
  /** Products that share this configuration. */
  covers: string;
  /** Looks installed on this PC. */
  detected: boolean;
  status: "not_connected" | "connected" | "outdated" | "unreadable";
  problem: string | null;
  /** Files changed by connecting; empty when the agent's own CLI is used. */
  files: string[];
  /** Command or configuration for doing it by hand. */
  manual: string;
}

export interface ConnectInfo {
  exe_path: string;
  exe_exists: boolean;
  /** Installed agents first. */
  agents: AgentInfo[];
  /** Configuration for clients that are not listed. */
  generic: string;
  instructions: string;
}

export interface DeviceInfo {
  ep: string;
  ep_vendor: string;
  kind: string;
  vendor: string;
}

export interface RuntimeInfo {
  flavour: "winml" | "bundled";
  dll_dir: string | null;
  registered_providers: string[];
  devices: DeviceInfo[];
  vendor_gpu: boolean;
}

export interface ProviderStatus {
  name: string;
  version: string;
  ready_state: "ready" | "not_ready" | "not_present";
  certified: boolean;
  registered: boolean;
}

export interface GpuStatus {
  runtime: RuntimeInfo | null;
  runtime_error: string | null;
  providers: ProviderStatus[];
  providers_error: string | null;
  windows_ml: boolean;
}

export interface WinmlProgress {
  provider: string;
  progress: number;
  done: boolean;
  ok: boolean;
  message: string | null;
}

export interface ExportMeta {
  format: number;
  app_version: string;
  chunker_version: number;
  created_at: string;
  label: string | null;
  index: IndexConfig;
  chunk_count: number;
  file_count: number;
  dim: number;
}

export interface ExportReport {
  path: string;
  bytes: number;
  chunks: number;
  secs: number;
}

export interface ImportReport {
  index_id: string;
  chunks: number;
  files: number;
  files_rejected: number;
  warnings: string[];
  secs: number;
}
