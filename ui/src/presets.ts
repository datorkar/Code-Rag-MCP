import type { GlobalSettings, IndexConfig, ModelSpec } from "./types";

export const EXTENSION_PRESETS: Record<string, string[]> = {
  "Unreal Project": [".cpp", ".h", ".cs", ".usf", ".ush", ".ini"],
  "Unreal Engine Headers": [".h", ".hpp", ".inl"],
  "Rust / C++": [".rs", ".cpp", ".cc", ".h", ".hpp", ".toml"],
  "Web / TS": [".ts", ".tsx", ".js", ".jsx", ".css", ".json"],
  Python: [".py", ".pyi"],
};

/** Include folders, relative to the index root. */
export const INCLUDE_PRESETS: Record<string, string[]> = {
  "UE Engine (root = Engine)": ["Source/Runtime", "Source/Editor", "Source/Developer", "Plugins/**/Source", "Shaders"],
  "UE Engine runtime only": ["Source/Runtime", "Plugins/Runtime/**/Source", "Shaders"],
  "UE Project": ["Source", "Plugins/**/Source", "Config"],
  "Project plugins": ["Plugins/**/Source"],
};

export const IGNORE_PRESETS: Record<string, string[]> = {
  "UE5 Build Output": ["Binaries", "Build", "DerivedDataCache", "Intermediate", "Saved"],
  "UE5 Content / 3rd party": ["Content", "ThirdParty"],
  "UE5 Platforms": ["Android", "IOS", "Mac", "Unix", "Linux", "Apple", "TVOS", "VisionOS"],
  "UE5 RHI Backends": ["VulkanRHI", "OpenGLDrv", "D3D11RHI", "D3D12RHI", "MetalRHI"],
  "JS / Rust": ["node_modules", "dist", "target", ".next", "build"],
};

export const DEFAULT_INDEX = {
  id: "",
  name: "",
  description: null,
  root_path: "",
  embed_model: "jinaai/jina-embeddings-v2-base-code",
  allowed_extensions: EXTENSION_PRESETS["Unreal Project"],
  include_dirs: [] as string[],
  ignore_dirs: [...IGNORE_PRESETS["UE5 Build Output"], ...IGNORE_PRESETS["UE5 Content / 3rd party"]],
  chunk_size: 2000,
  chunk_overlap: 200,
  max_file_bytes: 2 * 1024 * 1024,
  precision: "standard" as const,
  auto_update_on_search: true,
  auto_update_cooldown_hours: 5 / 60,
  last_indexed_at: null,
  chunk_count: 0,
};

export function slugify(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

/** Defaults for a new index, with chunks no longer than the model can read. */
export function newIndexConfig(settings: GlobalSettings | null, models: ModelSpec[]): IndexConfig {
  const id = settings?.active_embed_model ?? DEFAULT_INDEX.embed_model;
  const max = models.find((m) => m.id === id)?.max_chunk_chars ?? Infinity;
  const size = Math.min(DEFAULT_INDEX.chunk_size, max);
  return {
    ...DEFAULT_INDEX,
    embed_model: id,
    precision: settings?.default_precision ?? DEFAULT_INDEX.precision,
    chunk_size: size,
    chunk_overlap: Math.min(DEFAULT_INDEX.chunk_overlap, Math.floor(size / 10)),
  };
}

export function fmtBytes(b: number): string {
  if (b >= 1e9) return `${(b / 1e9).toFixed(2)} GB`;
  if (b >= 1e6) return `${(b / 1e6).toFixed(b >= 1e8 ? 0 : 1)} MB`;
  return `${Math.ceil(b / 1e3)} KB`;
}

/** Cooldown between searches that look for changes. */
export function fmtCooldown(hours: number): string {
  const min = Math.round(hours * 60);
  if (min === 0) return "every search";
  if (min < 60) return `every ${min} min`;
  return `every ${Number((min / 60).toFixed(1))} h`;
}

export function timeAgo(iso: string | null, now: number): string {
  if (!iso) return "never";
  const s = (now - new Date(iso).getTime()) / 1000;
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.floor(s / 60)} min ago`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ago`;
  return `${Math.floor(s / 86400)} d ago`;
}
