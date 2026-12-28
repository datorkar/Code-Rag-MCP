import { useState } from "react";
import { ask } from "@tauri-apps/plugin-dialog";
import { applyPreset, type ContentType, FILE_PRESETS, forContent, isActive } from "../presets";
import type { FilePreset, IndexConfig } from "../types";

interface Props {
  ix: IndexConfig;
  type: ContentType;
  /** The user's own presets. */
  saved: FilePreset[];
  onApply: (ix: IndexConfig) => void;
  onSaved: (presets: FilePreset[]) => Promise<void>;
}

const chip = "rounded border px-2 py-1 text-xs";
const idle = "border-zinc-700 text-zinc-300 hover:border-indigo-500 hover:text-indigo-300";
const on = "border-indigo-500 bg-indigo-500/15 text-indigo-200";

/** Buttons that fill in file types, included and ignored folders; the current selection can be saved as one. */
export function PresetBar({ ix, type, saved, onApply, onSaved }: Props) {
  /** Name being typed; null = not saving. */
  const [name, setName] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const same = (a: string, b: string) => a.trim().toLowerCase() === b.trim().toLowerCase();
  const builtIn = name !== null && FILE_PRESETS.some((p) => same(p.name, name));
  const replaces = name !== null && saved.some((p) => same(p.name, name));

  const store = async (presets: FilePreset[]) => {
    setBusy(true);
    setError(null);
    try {
      await onSaved(presets);
      setName(null);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  const save = () => {
    if (busy || !name?.trim() || builtIn) return;
    const { allowed_extensions, include_dirs, ignore_dirs, html_source } = ix;
    const preset = { name: name.trim(), allowed_extensions, include_dirs, ignore_dirs, html_source };
    store(replaces ? saved.map((p) => (same(p.name, name) ? preset : p)) : [...saved, preset]);
  };

  const remove = async (p: FilePreset) => {
    if (await ask(`Delete the preset “${p.name}”? Indexes keep their settings.`, { kind: "warning" }))
      store(saved.filter((x) => x !== p));
  };

  return (
    <div role="group" aria-label="Presets" className="col-span-2">
      <div className="label">Presets</div>
      <div className="flex flex-wrap items-center gap-1.5">
        {FILE_PRESETS.map((b) => {
          const p = forContent(b, type);
          const active = isActive(p, ix);
          return (
            <button key={p.name} type="button" aria-pressed={active} className={`${chip} ${active ? on : idle}`} onClick={() => onApply(applyPreset(ix, p))}>
              {p.name}
            </button>
          );
        })}
        {saved.map((p) => {
          const active = isActive(p, ix);
          return (
            <span key={`saved:${p.name}`} className={`inline-flex max-w-full items-center rounded border text-xs ${active ? on : idle}`}>
              <button type="button" aria-pressed={active} className="truncate py-1 pl-2" onClick={() => onApply(applyPreset(ix, p))}>
                ★ {p.name}
              </button>
              <button type="button" className="px-1.5 py-1 text-zinc-500 hover:text-red-400" disabled={busy} onClick={() => remove(p)} aria-label={`Delete preset ${p.name}`}>
                ×
              </button>
            </span>
          );
        })}
        {name === null ? (
          <button
            type="button"
            className={`${chip} border-dashed border-zinc-600 text-zinc-400 enabled:hover:border-indigo-500 enabled:hover:text-indigo-300 disabled:opacity-40`}
            disabled={!ix.allowed_extensions.length}
            onClick={() => setName("")}
          >
            + Save current…
          </button>
        ) : (
          <span className="inline-flex items-center gap-1.5">
            <input
              autoFocus
              className="input w-44 py-0.5 text-xs"
              aria-label="Preset name"
              placeholder="Preset name"
              maxLength={40}
              value={name}
              onChange={(e) => setName(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") save();
                if (e.key === "Escape") {
                  // Not the dialog.
                  e.preventDefault();
                  setName(null);
                }
              }}
            />
            <button type="button" className="btn-ghost px-2 py-0.5 text-xs" disabled={busy || !name.trim() || builtIn} onClick={save}>
              {replaces ? "Replace" : "Save"}
            </button>
            <button type="button" className="text-xs text-zinc-500 hover:text-zinc-200" onClick={() => setName(null)}>
              Cancel
            </button>
          </span>
        )}
      </div>
      <p className={`mt-1 text-xs ${error || builtIn ? "text-red-400" : "text-zinc-500"}`} aria-live="polite">
        {error ??
          (builtIn
            ? "A built-in preset has this name. Choose another one."
            : "A preset replaces the file extensions, included folders and ignored folders below.")}
      </p>
    </div>
  );
}
