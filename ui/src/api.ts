import { invoke } from "@tauri-apps/api/core";
import type {
  ConnectInfo,
  DeviceSummary,
  ExportMeta,
  ExportReport,
  ImportReport,
  GpuStatus,
  FilePreset,
  GlobalSettings,
  HardwareSummary,
  UpdateInfo,
  IndexConfig,
  IndexInfo,
  IndexPreview,
  ModelSpec,
  SaveResult,
  SearchOutcome,
} from "./types";

export const api = {
  listIndexes: () => invoke<IndexInfo[]>("list_indexes"),
  listModels: () => invoke<ModelSpec[]>("list_models"),
  deviceSummary: () => invoke<DeviceSummary>("device_summary"),
  listRerankers: () => invoke<string[]>("list_rerankers"),
  getSettings: () => invoke<GlobalSettings>("get_settings"),
  saveSettings: (settings: GlobalSettings) => invoke<GlobalSettings>("save_settings", { settings }),
  saveFilePresets: (presets: FilePreset[]) => invoke<GlobalSettings>("save_file_presets", { presets }),
  saveIndex: (index: IndexConfig, originalId: string | null) =>
    invoke<SaveResult>("save_index", { index, originalId }),
  deleteIndex: (indexId: string) => invoke<void>("delete_index", { indexId }),
  startIndex: (indexId: string, forceFull: boolean) =>
    invoke<void>("start_index", { indexId, forceFull }),
  cancelIndex: (indexId: string) => invoke<boolean>("cancel_index", { indexId }),
  /** Loads the index's model ahead of the first search. */
  preloadIndex: (indexId: string) => invoke<void>("preload_index", { indexId }),
  searchIndex: (indexId: string, query: string, limit: number, pathFilter: string | null, extensions: string[]) =>
    invoke<SearchOutcome>("search_index", { indexId, query, limit, pathFilter, extensions }),
  /** Null when a newer request replaced this one. */
  previewIndex: (index: IndexConfig) => invoke<IndexPreview | null>("preview_index", { index }),
  cancelPreview: () => invoke<void>("cancel_preview"),
  agentsSnippet: (indexId: string) => invoke<string>("agents_snippet", { indexId }),
  gpuStatus: () => invoke<GpuStatus>("gpu_status"),
  hardwareSummary: () => invoke<HardwareSummary>("hardware_summary"),
  winmlInstall: (provider: string | null) => invoke<void>("winml_install", { provider }),
  winmlCancel: () => invoke<boolean>("winml_cancel"),
  exportIndex: (indexId: string, path: string, label: string | null) =>
    invoke<ExportReport>("export_index", { indexId, path, label }),
  inspectExport: (path: string) => invoke<ExportMeta>("inspect_export", { path }),
  importIndex: (path: string, rootPath: string, indexId: string, name: string | null) =>
    invoke<ImportReport>("import_index", { path, rootPath, indexId, name }),
  connectInfo: () => invoke<ConnectInfo>("connect_info"),
  connectAgent: (id: string) => invoke<string>("connect_agent", { id }),
  disconnectAgent: (id: string) => invoke<string>("disconnect_agent", { id }),
  /** `manual = false`: respects the setting and checks at most daily (may return null). */
  checkUpdate: (manual: boolean) => invoke<UpdateInfo | null>("check_update", { manual }),
  /** Downloads, verifies and installs the update found by checkUpdate, then restarts the app. */
  installUpdate: () => invoke<void>("install_update"),
  openRelease: (url: string) => invoke<void>("open_release", { url }),
};
