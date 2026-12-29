import { useEffect, useMemo, useRef, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import { api } from "../api";
import type { DeviceSummary, FilePreset, GlobalSettings, IndexConfig, IndexPreview, ModelSpec } from "../types";
import { applyContentType, type ContentType, fmtBytes, fmtCooldown, hasHtml, modelLabel, modelVersion, slugify, withPrecision } from "../presets";
import { ChipInput } from "./ChipInput";
import { Choice, Field, Modal } from "./Modal";
import { PresetBar } from "./PresetBar";

interface Props {
  initial: IndexConfig;
  isNew: boolean;
  models: ModelSpec[];
  device: DeviceSummary | null;
  settings: GlobalSettings | null;
  onClose: () => void;
  onSave: (ix: IndexConfig, rebuild: boolean) => Promise<void>;
  onSavePresets: (presets: FilePreset[]) => Promise<void>;
}

export function IndexModal({ initial, isNew, models, device, settings, onClose, onSave, onSavePresets }: Props) {
  const [ix, setIx] = useState<IndexConfig>(initial);
  const [type, setType] = useState<ContentType>("code");
  const [idTouched, setIdTouched] = useState(!isNew);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const set = <K extends keyof IndexConfig>(k: K, v: IndexConfig[K]) => setIx((p) => ({ ...p, [k]: v }));

  const built = !isNew && initial.last_indexed_at !== null;
  const rebuildNeeded =
    built &&
    (ix.embed_model !== initial.embed_model ||
      ix.chunk_size !== initial.chunk_size ||
      ix.html_source !== initial.html_source ||
      ix.chunk_overlap !== initial.chunk_overlap ||
      (ix.precision === "int8") !== (initial.precision === "int8"));
  const model = useMemo(() => models.find((m) => m.id === ix.embed_model), [models, ix.embed_model]);
  const use = {
    device,
    execution_provider: settings?.execution_provider ?? "auto",
    force_fp32: settings?.force_fp32 ?? false,
  } as const;
  const version = model && modelVersion(model, ix.precision, use);

  const pickFolder = async () => {
    const dir = await open({ directory: true, multiple: false, defaultPath: ix.root_path || undefined });
    if (typeof dir === "string") {
      set("root_path", dir);
      if (!ix.name) {
        const base = dir.split(/[\\/]/).filter(Boolean).pop() ?? "";
        setIx((p) => ({ ...p, root_path: dir, name: base, id: idTouched ? p.id : slugify(base) }));
      }
    }
  };

  /** Pick a folder inside the root and add it as an include path. */
  const pickInclude = async () => {
    if (!ix.root_path) return;
    const dir = await open({ directory: true, multiple: false, defaultPath: ix.root_path });
    if (typeof dir !== "string") return;
    const norm = (p: string) => p.replace(/\\/g, "/").replace(/\/+$/, "");
    const root = norm(ix.root_path);
    const d = norm(dir);
    if (d.toLowerCase() === root.toLowerCase()) return;
    if (!d.toLowerCase().startsWith(root.toLowerCase() + "/")) {
      setError("That folder is not inside the root folder.");
      return;
    }
    const rel = d.slice(root.length + 1);
    if (!ix.include_dirs.includes(rel)) set("include_dirs", [...ix.include_dirs, rel]);
  };

  const submit = async (rebuild: boolean) => {
    setBusy(true);
    setError(null);
    try {
      await onSave(ix, rebuild);
    } catch (e) {
      setError(String(e));
      setBusy(false);
    }
  };

  return (
    <Modal
      title={isNew ? "Add index" : `Edit “${initial.name}”`}
      onClose={onClose}
      wide
      locked={busy}
      dirty={JSON.stringify(ix) !== JSON.stringify(initial)}
      dismissOnBackdrop={false}
      footer={
        <>
          <button className="btn-ghost" onClick={onClose} disabled={busy}>
            Cancel
          </button>
          {rebuildNeeded ? (
            <>
              <button className="btn-ghost" onClick={() => submit(false)} disabled={busy}>
                Save only
              </button>
              <button className="btn-primary" onClick={() => submit(true)} disabled={busy}>
                Save &amp; rebuild
              </button>
            </>
          ) : (
            <button className="btn-primary" onClick={() => submit(isNew)} disabled={busy || !ix.root_path.trim()}>
              {isNew ? "Create & index" : "Save"}
            </button>
          )}
        </>
      }
    >
      <div className="grid grid-cols-2 gap-4">
        {isNew && (
          <div className="col-span-2">
            <Choice
              label="What is in this folder?"
              value={type}
              options={
                [
                  ["code", "Source code"],
                  ["documents", "Documents"],
                  ["both", "Code and documents"],
                ] as const
              }
              onChange={(t) => {
                setType(t);
                setIx((p) => applyContentType(p, t, settings, models));
              }}
            />
            <p className="mt-1 text-xs text-zinc-500">Sets the file types, ignored folders and model below. You can still change them.</p>
          </div>
        )}
        <Field label="Name">
          {(id) => (
            <input
              id={id}
              className="input"
              value={ix.name}
              placeholder="My project"
              onChange={(e) => {
                const name = e.target.value;
                setIx((p) => ({ ...p, name, id: idTouched ? p.id : slugify(name) }));
              }}
            />
          )}
        </Field>
        <Field label="ID (used by agents)">
          {(id) => (
            <input
              id={id}
              className="input font-mono disabled:opacity-60"
              value={ix.id}
              disabled={!isNew}
              placeholder="my-project"
              onChange={(e) => {
                setIdTouched(true);
                set("id", e.target.value.replace(/[^A-Za-z0-9_-]/g, ""));
              }}
            />
          )}
        </Field>

        <Field label="Root folder" className="col-span-2">
          {(id) => (
            <div className="flex gap-2">
              <input
                id={id}
                className="input font-mono"
                value={ix.root_path}
                placeholder="D:\Projects\MyProject"
                onChange={(e) => set("root_path", e.target.value)}
              />
              <button type="button" className="btn-ghost shrink-0" onClick={pickFolder}>
                Browse…
              </button>
            </div>
          )}
        </Field>

        <Field label="Description (optional, shown to agents)" className="col-span-2">
          {(id) => (
            <input
              id={id}
              className="input"
              value={ix.description ?? ""}
              placeholder={type === "documents" ? "Design documents for project X" : "Source code of project X"}
              onChange={(e) => set("description", e.target.value || null)}
            />
          )}
        </Field>

        <div className="col-span-2">
          <Field label="Embedding model">
            {(id) => (
              <select
                id={id}
                className="input"
                value={ix.embed_model}
                onChange={(e) => {
                  const m = models.find((x) => x.id === e.target.value);
                  setIx((p) => {
                    const size = m ? Math.min(p.chunk_size, m.max_chunk_chars) : p.chunk_size;
                    const overlap = p.chunk_overlap >= size ? Math.floor(size / 10) : p.chunk_overlap;
                    return { ...p, embed_model: e.target.value, precision: withPrecision(p.precision, m), chunk_size: size, chunk_overlap: overlap };
                  });
                }}
              >
                {!model && <option value={ix.embed_model}>{ix.embed_model} (unknown)</option>}
                <optgroup label="Recommended">
                  {models
                    .filter((m) => m.recommended)
                    .map((m) => (
                      <option key={m.id} value={m.id}>
                        {modelLabel(m, ix.precision, use)}
                      </option>
                    ))}
                </optgroup>
                <optgroup label="Other">
                  {models
                    .filter((m) => !m.recommended)
                    .map((m) => (
                      <option key={m.id} value={m.id}>
                        {modelLabel(m, ix.precision, use)}
                      </option>
                    ))}
                </optgroup>
              </select>
            )}
          </Field>
          {model && (
            <p className="mt-1 text-xs text-zinc-500">
              {model.description}
              {version && (
                <>
                  <br />
                  On this PC: {version.name}
                  {version.gpu !== undefined && (version.gpu ? " on your GPU" : " on the CPU")} · {version.gb.toFixed(2)} GB
                  {version.gpu && model.fp16_gb === null && ". It has no FP16 version, so it needs twice the GPU memory of similar models."}
                </>
              )}
            </p>
          )}
          {rebuildNeeded && (
            <p className="mt-2 rounded border border-amber-600/40 bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-300">
              Changing the model, precision or chunking invalidates all {initial.chunk_count.toLocaleString()} stored
              chunks. Until you rebuild, searches keep using the old index.
            </p>
          )}
        </div>

        <PresetBar ix={ix} type={isNew ? type : "code"} saved={settings?.file_presets ?? []} onApply={setIx} onSaved={onSavePresets} />

        <Field label="File extensions" className="col-span-2">
          {(id) => (
            <ChipInput
              id={id}
              values={ix.allowed_extensions}
              onChange={(v) => set("allowed_extensions", v)}
              placeholder=".py .ts .pdf .docx"
              normalize={(s) => (s ? (s.startsWith(".") ? s : `.${s}`).toLowerCase() : s)}
            />
          )}
        </Field>
        {hasHtml(ix.allowed_extensions) && (
          <label className="col-span-2 flex items-center gap-2 text-sm">
            <input type="checkbox" className="accent-indigo-500" checked={ix.html_source} onChange={(e) => set("html_source", e.target.checked)} />
            HTML files are source code: search their tags and scripts, not only the text of the page
          </label>
        )}

        <Field
          label="Include folders (optional; relative to the root, empty = everything)"
          className="col-span-2"
          hint={
            <>
              Only these folders are indexed (and everything below them). <code className="font-mono">*</code> matches
              within a folder name, <code className="font-mono">**</code> any number of folders, e.g.{" "}
              <code className="font-mono">packages/**/src</code>. Ignore directories below still apply.
            </>
          }
        >
          {(id) => (
            <ChipInput
              id={id}
              values={ix.include_dirs ?? []}
              onChange={(v) => set("include_dirs", v)}
              placeholder="src, packages/**/src"
              splitOnSpace={false}
              normalize={(s) => s.replace(/\\/g, "/").replace(/^\.?\/+|\/+$/g, "")}
              action={
                <button type="button" className="btn-ghost shrink-0" onClick={pickInclude} disabled={!ix.root_path}>
                  Add folder…
                </button>
              }
            />
          )}
        </Field>

        <Field label="Ignore directories (by name, any depth; .gitignore is also respected)" className="col-span-2">
          {(id) => (
            <ChipInput
              id={id}
              values={ix.ignore_dirs}
              onChange={(v) => set("ignore_dirs", v)}
              placeholder="node_modules build dist"
            />
          )}
        </Field>

        <FilePreview ix={ix} />

        <details className="group col-span-2 rounded-md border border-zinc-800">
          <summary className="cursor-pointer px-3 py-2 text-sm text-zinc-300 select-none hover:text-zinc-100">
            Advanced
            <span className="ml-2 text-xs text-zinc-500">
              {ix.precision === "int8" ? "INT8" : "Standard precision"} · {ix.chunk_size} character chunks ·{" "}
              {ix.auto_update_on_search ? `updates on search, ${fmtCooldown(ix.auto_update_cooldown_hours)}` : "no auto-update"}
            </span>
          </summary>
          <div className="grid grid-cols-2 gap-4 border-t border-zinc-800 p-3">
            <div className="col-span-2">
              <Choice
                label="Precision"
                value={ix.precision}
                options={
                  [
                    ["standard", "Standard"],
                    ["int8", "INT8 (fast CPU)"],
                  ] as const
                }
                disabled={model?.int8_gb === null ? ["int8"] : []}
                onChange={(v) => set("precision", v)}
              />
              <p className="mt-1 text-xs text-zinc-500">
                {model?.int8_gb === null
                  ? "This model has no INT8 version; it runs in full precision."
                  : ix.precision === "int8"
                  ? "Quantized model: ~1.4x faster on CPU, but ~10% of top results differ from full precision. Best for big read-only indexes on CPU. Switching to/from INT8 rebuilds the index."
                  : "Full quality: FP16 on GPU if the model has it (same results, faster), otherwise FP32. Chosen automatically."}
              </p>
            </div>
            <Field label={`Chunk size (chars)${model ? ` · max ${model.max_chunk_chars.toLocaleString()}` : ""}`}>
              {(id) => (
                <input
                  id={id}
                  type="number"
                  className="input"
                  min={200}
                  max={model?.max_chunk_chars}
                  step={100}
                  value={ix.chunk_size}
                  onChange={(e) => set("chunk_size", Number(e.target.value))}
                />
              )}
            </Field>
            <Field label="Chunk overlap (chars)">
              {(id) => (
                <input
                  id={id}
                  type="number"
                  className="input"
                  min={0}
                  step={50}
                  value={ix.chunk_overlap}
                  onChange={(e) => set("chunk_overlap", Number(e.target.value))}
                />
              )}
            </Field>
            {model && ix.chunk_size > model.max_chunk_chars && (
              <p className="col-span-2 rounded border border-amber-600/40 bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-300">
                {model.id} reads at most {model.max_context} tokens: chunk size will be lowered to{" "}
                {model.max_chunk_chars.toLocaleString()} characters on save.
              </p>
            )}
            <div className="col-span-2">
              <label className="flex items-center gap-2 text-sm">
                <input
                  type="checkbox"
                  className="accent-indigo-500"
                  checked={ix.auto_update_on_search}
                  onChange={(e) => set("auto_update_on_search", e.target.checked)}
                />
                Pick up changed files when an agent searches
              </label>
              <label className={`mt-2 flex items-center gap-2 text-xs text-zinc-400 ${ix.auto_update_on_search ? "" : "opacity-40"}`}>
                Look for changes at most every
                <input
                  type="number"
                  className="input w-24"
                  min={0}
                  step={1}
                  disabled={!ix.auto_update_on_search}
                  value={Math.round(ix.auto_update_cooldown_hours * 60)}
                  onChange={(e) => set("auto_update_cooldown_hours", Math.max(0, Number(e.target.value)) / 60)}
                />
                minutes (0 = on every search)
              </label>
              <p className="mt-1 text-xs text-zinc-500">
                Searches answer right away; the update runs in the background and shows up in the next search.
              </p>
            </div>
          </div>
        </details>
      </div>
      {error && <p className="mt-4 rounded bg-red-500/10 px-3 py-2 text-sm text-red-400">{error}</p>}
    </Modal>
  );
}

/** How many files these settings select, counted while you edit. */
function FilePreview({ ix }: { ix: IndexConfig }) {
  const [state, setState] = useState<{ busy: boolean; data: IndexPreview | null; error: string | null }>({
    busy: false,
    data: null,
    error: null,
  });
  // Only what decides which files are included.
  const key = JSON.stringify([ix.root_path.trim(), ix.allowed_extensions, ix.include_dirs, ix.ignore_dirs, ix.max_file_bytes]);
  const latest = useRef(ix);
  latest.current = ix;

  useEffect(() => {
    if (!latest.current.root_path.trim()) {
      setState({ busy: false, data: null, error: null });
      return;
    }
    let stale = false;
    setState((s) => ({ ...s, busy: true }));
    const t = setTimeout(() => {
      api
        .previewIndex(latest.current)
        .then((data) => !stale && data && setState({ busy: false, data, error: null }))
        .catch((e) => !stale && setState({ busy: false, data: null, error: String(e) }));
    }, 500);
    return () => {
      stale = true;
      clearTimeout(t);
      api.cancelPreview().catch(() => {});
    };
  }, [key]);

  const { busy, data, error } = state;
  if (!busy && !data && !error) return null;
  const empty = data?.files === 0;
  return (
    <div className="col-span-2 rounded-md border border-zinc-800 bg-zinc-950/60 px-3 py-2 text-xs" aria-live="polite">
      {data ? (
        <div className={busy ? "opacity-50" : ""}>
          <div className={empty ? "text-amber-300" : "text-zinc-200"}>
            {empty
              ? "No files match these settings."
              : `${data.files.toLocaleString()} files · ${fmtBytes(data.bytes)} will be indexed`}
            {busy && " (counting…)"}
          </div>
          {data.folders.length > 1 && (
            <div className="mt-1 flex flex-wrap gap-x-4 gap-y-0.5 text-zinc-500">
              {data.folders.map((f) => (
                <span key={f.path}>
                  <span className="font-mono text-zinc-400">{f.path === "." ? "(root)" : f.path}</span> {f.files.toLocaleString()}
                </span>
              ))}
            </div>
          )}
        </div>
      ) : (
        <span className={error ? "text-amber-300" : "text-zinc-500"}>{busy ? "Counting files…" : error}</span>
      )}
    </div>
  );
}
