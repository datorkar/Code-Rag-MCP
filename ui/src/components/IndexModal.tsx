import { useMemo, useState } from "react";
import { open } from "@tauri-apps/plugin-dialog";
import type { IndexConfig, ModelSpec } from "../types";
import { EXTENSION_PRESETS, IGNORE_PRESETS, INCLUDE_PRESETS, slugify } from "../presets";
import { ChipInput } from "./ChipInput";
import { Modal } from "./Modal";

interface Props {
  initial: IndexConfig;
  isNew: boolean;
  models: ModelSpec[];
  onClose: () => void;
  onSave: (ix: IndexConfig, rebuild: boolean) => Promise<void>;
}

export function IndexModal({ initial, isNew, models, onClose, onSave }: Props) {
  const [ix, setIx] = useState<IndexConfig>(initial);
  const [idTouched, setIdTouched] = useState(!isNew);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const set = <K extends keyof IndexConfig>(k: K, v: IndexConfig[K]) => setIx((p) => ({ ...p, [k]: v }));

  const built = !isNew && initial.last_indexed_at !== null;
  const rebuildNeeded =
    built &&
    (ix.embed_model !== initial.embed_model ||
      ix.chunk_size !== initial.chunk_size ||
      ix.chunk_overlap !== initial.chunk_overlap ||
      (ix.precision === "int8") !== (initial.precision === "int8"));
  const model = useMemo(() => models.find((m) => m.id === ix.embed_model), [models, ix.embed_model]);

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
            <button className="btn-primary" onClick={() => submit(isNew)} disabled={busy}>
              {isNew ? "Create & index" : "Save"}
            </button>
          )}
        </>
      }
    >
      <div className="grid grid-cols-2 gap-4">
        <div>
          <label className="label">Name</label>
          <input
            className="input"
            value={ix.name}
            placeholder="My Unreal Project"
            onChange={(e) => {
              const name = e.target.value;
              setIx((p) => ({ ...p, name, id: idTouched ? p.id : slugify(name) }));
            }}
          />
        </div>
        <div>
          <label className="label">ID (used by Claude)</label>
          <input
            className="input font-mono disabled:opacity-60"
            value={ix.id}
            disabled={!isNew}
            placeholder="my-game"
            onChange={(e) => {
              setIdTouched(true);
              set("id", e.target.value.replace(/[^A-Za-z0-9_-]/g, ""));
            }}
          />
        </div>

        <div className="col-span-2">
          <label className="label">Root folder</label>
          <div className="flex gap-2">
            <input
              className="input font-mono"
              value={ix.root_path}
              placeholder="D:\Projects\MyUnrealGame"
              onChange={(e) => set("root_path", e.target.value)}
            />
            <button className="btn-ghost shrink-0" onClick={pickFolder}>
              Browse…
            </button>
          </div>
        </div>

        <div className="col-span-2">
          <label className="label">Description (optional, shown to Claude)</label>
          <input
            className="input"
            value={ix.description ?? ""}
            placeholder="Gameplay code for project X"
            onChange={(e) => set("description", e.target.value || null)}
          />
        </div>

        <div className="col-span-2">
          <label className="label">Embedding model</label>
          <select
            className="input"
            value={ix.embed_model}
            onChange={(e) => {
              const m = models.find((x) => x.id === e.target.value);
              setIx((p) => {
                const size = m ? Math.min(p.chunk_size, m.max_chunk_chars) : p.chunk_size;
                const overlap = p.chunk_overlap >= size ? Math.floor(size / 10) : p.chunk_overlap;
                return { ...p, embed_model: e.target.value, chunk_size: size, chunk_overlap: overlap };
              });
            }}
          >
            {!model && <option value={ix.embed_model}>{ix.embed_model} (unknown)</option>}
            <optgroup label="Recommended">
              {models
                .filter((m) => m.recommended)
                .map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id} [{m.dim}d · {m.max_context} ctx · {m.size_gb.toFixed(2)} GB]
                  </option>
                ))}
            </optgroup>
            <optgroup label="Other">
              {models
                .filter((m) => !m.recommended)
                .map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id} [{m.dim}d · {m.max_context} ctx · {m.size_gb.toFixed(2)} GB]
                  </option>
                ))}
            </optgroup>
          </select>
          {model && <p className="mt-1 text-xs text-zinc-500">{model.description}</p>}
          {model && ix.chunk_size > model.max_chunk_chars && (
            <p className="mt-2 rounded border border-amber-600/40 bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-300">
              {model.id} reads at most {model.max_context} tokens: chunk size will be lowered to{" "}
              {model.max_chunk_chars.toLocaleString()} characters on save.
            </p>
          )}
          {rebuildNeeded && (
            <p className="mt-2 rounded border border-amber-600/40 bg-amber-500/10 px-2.5 py-1.5 text-xs text-amber-300">
              Changing the model or chunking invalidates all {initial.chunk_count.toLocaleString()} stored chunks — a
              full rebuild is required before search works again.
            </p>
          )}
        </div>

        <div className="col-span-2">
          <label className="label">Precision</label>
          <div className="grid grid-cols-2 gap-1">
            {(
              [
                ["standard", "Standard", "FP16 on GPU, FP32 on CPU — full quality"],
                ["int8", "INT8 (fast CPU)", "~1.4x faster on CPU, ~10% of top results differ"],
              ] as const
            ).map(([value, label, hint]) => (
              <button
                key={value}
                type="button"
                title={hint}
                className={`btn justify-center ${ix.precision === value ? "bg-indigo-600 text-white" : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"}`}
                onClick={() => set("precision", value)}
              >
                {label}
              </button>
            ))}
          </div>
          <p className="mt-1 text-xs text-zinc-500">
            {ix.precision === "int8"
              ? "Quantized model: ~1.4x faster on CPU, but ~10% of top results differ from full precision. Best for big read-only indexes on CPU. Switching to/from INT8 rebuilds the index."
              : "Full quality: FP16 on GPU (identical results, faster) and FP32 on CPU, chosen automatically."}
          </p>
        </div>

        <div className="col-span-2">
          <label className="label">File extensions</label>
          <ChipInput
            values={ix.allowed_extensions}
            onChange={(v) => set("allowed_extensions", v)}
            placeholder=".cpp .h .usf"
            presets={EXTENSION_PRESETS}
            normalize={(s) => (s ? (s.startsWith(".") ? s : `.${s}`).toLowerCase() : s)}
          />
        </div>

        <div className="col-span-2">
          <div className="flex items-end justify-between">
            <label className="label">Include folders (optional; relative to the root, empty = everything)</label>
            <button type="button" className="btn-ghost mb-1 px-2 py-0.5 text-xs" onClick={pickInclude} disabled={!ix.root_path}>
              Add folder…
            </button>
          </div>
          <ChipInput
            values={ix.include_dirs ?? []}
            onChange={(v) => set("include_dirs", v)}
            placeholder="Source/Runtime  Plugins/**/Source"
            presets={INCLUDE_PRESETS}
            splitOnSpace={false}
            normalize={(s) => s.replace(/\\/g, "/").replace(/^\.?\/+|\/+$/g, "")}
          />
          <p className="mt-1 text-xs text-zinc-500">
            Only these folders are indexed (and everything below them). <code className="font-mono">*</code> matches
            within a folder name, <code className="font-mono">**</code> any number of folders, e.g.{" "}
            <code className="font-mono">Plugins/**/Source</code>. Ignore directories below still apply.
          </p>
        </div>

        <div className="col-span-2">
          <label className="label">Ignore directories (by name, any depth; .gitignore is also respected)</label>
          <ChipInput
            values={ix.ignore_dirs}
            onChange={(v) => set("ignore_dirs", v)}
            placeholder="Binaries Intermediate Saved"
            presets={IGNORE_PRESETS}
          />
        </div>

        <div>
          <label className="label">Chunk size (chars){model ? ` · max ${model.max_chunk_chars.toLocaleString()}` : ""}</label>
          <input
            type="number"
            className="input"
            min={200}
            max={model?.max_chunk_chars}
            step={100}
            value={ix.chunk_size}
            onChange={(e) => set("chunk_size", Number(e.target.value))}
          />
        </div>
        <div>
          <label className="label">Chunk overlap (chars)</label>
          <input
            type="number"
            className="input"
            min={0}
            step={50}
            value={ix.chunk_overlap}
            onChange={(e) => set("chunk_overlap", Number(e.target.value))}
          />
        </div>

        <div className="col-span-2 rounded-md border border-zinc-800 p-3">
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              className="accent-indigo-500"
              checked={ix.auto_update_on_search}
              onChange={(e) => set("auto_update_on_search", e.target.checked)}
            />
            Auto-update incrementally when Claude searches
          </label>
          <div className={`mt-3 flex items-center gap-3 ${ix.auto_update_on_search ? "" : "opacity-40"}`}>
            <span className="w-28 text-xs text-zinc-400">Cooldown</span>
            <input
              type="range"
              min={0}
              max={168}
              step={1}
              className="flex-1 accent-indigo-500"
              disabled={!ix.auto_update_on_search}
              value={ix.auto_update_cooldown_hours}
              onChange={(e) => set("auto_update_cooldown_hours", Number(e.target.value))}
            />
            <input
              type="number"
              className="input w-20"
              min={0}
              step={0.5}
              disabled={!ix.auto_update_on_search}
              value={ix.auto_update_cooldown_hours}
              onChange={(e) => set("auto_update_cooldown_hours", Number(e.target.value))}
            />
            <span className="text-xs text-zinc-500">hours</span>
          </div>
          <p className="mt-1 text-xs text-zinc-500">
            0 = check for changed files on every search (cheap: unchanged files are skipped by size + mtime).
          </p>
        </div>
      </div>
      {error && <p className="mt-4 rounded bg-red-500/10 px-3 py-2 text-sm text-red-400">{error}</p>}
    </Modal>
  );
}
