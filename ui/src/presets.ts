import type { DeviceSummary, FilePreset, GlobalSettings, IndexConfig, ModelSpec, Precision } from "./types";

const DOCUMENT_EXTENSIONS = [".md", ".txt", ".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm"];

const CPP = [".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inl"];
const WEB = [".js", ".jsx", ".mjs", ".ts", ".tsx", ".vue", ".svelte", ".html", ".css", ".scss"];

/** Built-in choices of file types and folders. The first one is the default for source code. */
export const FILE_PRESETS: FilePreset[] = [
  {
    name: "All code",
    allowed_extensions: [
      ...CPP,
      ...WEB,
      ...[".cs", ".java", ".kt", ".swift", ".go", ".rs", ".py", ".rb", ".php", ".lua", ".sql"],
      ...[".sh", ".ps1", ".hlsl", ".glsl", ".toml", ".yaml", ".yml"],
    ],
    // Only names that are hardly ever used for a project's own source.
    ignore_dirs: ["node_modules", "dist", "build", "obj", "vendor", "third_party", "ThirdParty", "venv", "__pycache__"],
  },
  { name: "C / C++", allowed_extensions: CPP, ignore_dirs: ["build", "out", "third_party", "ThirdParty", "external"] },
  { name: "C# / .NET", allowed_extensions: [".cs", ".csproj", ".razor", ".xaml"], ignore_dirs: ["bin", "obj", "packages"] },
  { name: "Java / Kotlin", allowed_extensions: [".java", ".kt", ".kts", ".gradle"], ignore_dirs: ["build", "out", "target"] },
  { name: "Python", allowed_extensions: [".py", ".pyi", ".toml"], ignore_dirs: ["venv", "env", "__pycache__", "build", "dist", "site-packages"] },
  { name: "Rust", allowed_extensions: [".rs", ".toml"], ignore_dirs: ["target"] },
  { name: "Web", allowed_extensions: WEB, ignore_dirs: ["node_modules", "dist", "build", "out", "coverage"] },
  {
    name: "Unreal Engine 5",
    allowed_extensions: [".cpp", ".h", ".hpp", ".inl", ".cs", ".usf", ".ush", ".ini"],
    ignore_dirs: ["Binaries", "Build", "DerivedDataCache", "Intermediate", "Saved", "Content", "ThirdParty"],
  },
  { name: "Documents", allowed_extensions: DOCUMENT_EXTENSIONS, ignore_dirs: [], html_source: false },
].map((p) => ({ include_dirs: [], html_source: true, ...p }));

const [ALL_CODE] = FILE_PRESETS;

/** With code and documents in one folder, the code presets keep the documents. */
export function forContent(p: FilePreset, type: ContentType): FilePreset {
  if (type !== "both") return p;
  return { ...p, allowed_extensions: [...new Set([...p.allowed_extensions, ...DOCUMENT_EXTENSIONS])], html_source: false };
}

export const hasHtml = (extensions: string[]) => extensions.some((e) => [".html", ".htm", ".xhtml"].includes(e));

export function applyPreset(ix: IndexConfig, p: FilePreset): IndexConfig {
  return {
    ...ix,
    allowed_extensions: p.allowed_extensions,
    include_dirs: p.include_dirs,
    ignore_dirs: p.ignore_dirs,
    // Changing this rebuilds the index, so only where it matters.
    html_source: hasHtml(p.allowed_extensions) ? p.html_source : ix.html_source,
  };
}

/** Whether the index has exactly this selection. */
export function isActive(p: FilePreset, ix: IndexConfig): boolean {
  const key = (v: string[]) => [...new Set(v.map((s) => s.toLowerCase()))].sort().join("\n");
  return (
    key(p.allowed_extensions) === key(ix.allowed_extensions) &&
    key(p.include_dirs) === key(ix.include_dirs ?? []) &&
    key(p.ignore_dirs) === key(ix.ignore_dirs) &&
    (!hasHtml(p.allowed_extensions) || p.html_source === ix.html_source)
  );
}

export const DEFAULT_INDEX = {
  id: "",
  name: "",
  description: null,
  root_path: "",
  embed_model: "jinaai/jina-embeddings-v2-base-code",
  allowed_extensions: ALL_CODE.allowed_extensions,
  include_dirs: [] as string[],
  ignore_dirs: ALL_CODE.ignore_dirs,
  chunk_size: 2000,
  chunk_overlap: 200,
  max_file_bytes: 2 * 1024 * 1024,
  html_source: true,
  precision: "standard" as const,
  auto_update_on_search: true,
  auto_update_cooldown_hours: 5 / 60,
  last_indexed_at: null,
  chunk_count: 0,
};

/** The settings that decide which file of a model is used. */
export type ModelUse = Pick<GlobalSettings, "execution_provider" | "force_fp32"> & { device: DeviceSummary | null };

/** The version of a model that runs on this PC; null until the hardware is known. */
export function modelVersion(m: ModelSpec, precision: Precision, use: ModelUse) {
  if (precision === "int8" && m.int8_gb !== null) return { name: "INT8", gb: m.int8_gb };
  if (!use.device) return null;
  const gpu = use.device.gpu && use.execution_provider !== "cpu";
  const fp16 = gpu && (use.device.fp16_override ?? !use.force_fp32) && m.fp16_gb !== null;
  return { name: fp16 ? "FP16" : "FP32", gb: fp16 ? m.fp16_gb! : m.size_gb, gpu };
}

/** Text of a model in a drop-down list. */
export function modelLabel(m: ModelSpec, precision: Precision, use: ModelUse): string {
  const v = modelVersion(m, precision, use);
  const size = v ? `${v.name} ${v.gb.toFixed(2)} GB` : `${m.size_gb.toFixed(2)} GB`;
  return `${m.id} [${m.dim}d · ${m.max_context} ctx · ${size}${m.multilingual ? " · multilingual" : ""}]`;
}

/** INT8 only where the model has it. */
export const withPrecision = (precision: Precision, m: ModelSpec | undefined): Precision =>
  m?.int8_gb === null ? "standard" : precision;

export type ContentType = "code" | "documents" | "both";

/** What the index is for decides file types, ignored folders and model. */
export function applyContentType(
  ix: IndexConfig,
  type: ContentType,
  settings: GlobalSettings | null,
  models: ModelSpec[],
): IndexConfig {
  const embed_model =
    type === "code"
      ? (settings?.active_embed_model ?? DEFAULT_INDEX.embed_model)
      : (settings?.document_embed_model ?? "BAAI/bge-m3");
  const model = models.find((m) => m.id === embed_model);
  const max = model?.max_chunk_chars ?? Infinity;
  const chunk_size = Math.min(DEFAULT_INDEX.chunk_size, max);
  const files = type === "documents" ? FILE_PRESETS.find((p) => p.name === "Documents")! : forContent(ALL_CODE, type);
  return {
    ...ix,
    embed_model,
    precision: withPrecision(ix.precision, model),
    chunk_size,
    chunk_overlap: Math.min(DEFAULT_INDEX.chunk_overlap, Math.floor(chunk_size / 10)),
    allowed_extensions: files.allowed_extensions,
    html_source: files.html_source,
    ignore_dirs: files.ignore_dirs,
  };
}

export function slugify(s: string): string {
  return s
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

/** Defaults for a new index. */
export function newIndexConfig(settings: GlobalSettings | null, models: ModelSpec[]): IndexConfig {
  const precision = settings?.default_precision ?? DEFAULT_INDEX.precision;
  return applyContentType({ ...DEFAULT_INDEX, precision }, "code", settings, models);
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
