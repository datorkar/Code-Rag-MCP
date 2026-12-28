import { useEffect, useRef, useState, type FormEvent } from "react";
import { writeText } from "@tauri-apps/plugin-clipboard-manager";
import { api } from "../api";
import type { IndexInfo, SearchHit, SearchOutcome } from "../types";
import { Field, Modal } from "./Modal";

/** Try a search: the same results agents get from `search_index`. */
export function SearchModal({ indexes, initialId, onClose }: { indexes: IndexInfo[]; initialId: string; onClose: () => void }) {
  const [id, setId] = useState(initialId);
  const [query, setQuery] = useState("");
  const [path, setPath] = useState("");
  const [exts, setExts] = useState("");
  const [busy, setBusy] = useState(false);
  const [slow, setSlow] = useState(false);
  const [result, setResult] = useState<{ out: SearchOutcome; secs: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const run = useRef(0);

  // Load the model while the query is typed. Errors show up in the search itself.
  useEffect(() => {
    api.preloadIndex(id).catch(() => {});
  }, [id]);

  // The first search loads the model; say so if it takes a moment.
  useEffect(() => {
    if (!busy) return setSlow(false);
    const t = setTimeout(() => setSlow(true), 1500);
    return () => clearTimeout(t);
  }, [busy]);

  const search = async (e: FormEvent) => {
    e.preventDefault();
    if (!query.trim() || busy) return;
    const n = ++run.current;
    setBusy(true);
    setError(null);
    const t0 = performance.now();
    try {
      const out = await api.searchIndex(id, query.trim(), 10, path.trim() || null, exts.split(/[\s,;]+/).filter(Boolean));
      if (n === run.current) setResult({ out, secs: (performance.now() - t0) / 1000 });
    } catch (err) {
      if (n === run.current) {
        setResult(null);
        setError(String(err));
      }
    } finally {
      if (n === run.current) setBusy(false);
    }
  };

  const change = (f: () => void) => {
    f();
    // Results on screen belong to the previous index.
    run.current++;
    setBusy(false);
    setResult(null);
    setError(null);
  };

  return (
    <Modal title="Search" onClose={onClose} wide>
      <form onSubmit={search} className="space-y-3">
        <Field label="Search for">
          {(fid) => (
            <div className="flex gap-2">
              <input
                id={fid}
                className="input"
                value={query}
                placeholder="where is the walking movement calculated, or PhysWalking"
                onChange={(e) => setQuery(e.target.value)}
              />
              <button className="btn-primary shrink-0" disabled={busy || !query.trim()}>
                {busy ? "Searching…" : "Search"}
              </button>
            </div>
          )}
        </Field>
        <div className="grid grid-cols-3 gap-3">
          <Field label="Index">
            {(fid) => (
              <select id={fid} className="input" value={id} onChange={(e) => change(() => setId(e.target.value))}>
                {indexes.map((i) => (
                  <option key={i.id} value={i.id} disabled={!i.last_indexed_at}>
                    {i.name}
                  </option>
                ))}
              </select>
            )}
          </Field>
          <Field label="Folder or path pattern">
            {(fid) => (
              <input id={fid} className="input font-mono" value={path} placeholder="Runtime/Engine" onChange={(e) => setPath(e.target.value)} />
            )}
          </Field>
          <Field label="File types">
            {(fid) => <input id={fid} className="input font-mono" value={exts} placeholder=".h .pdf" onChange={(e) => setExts(e.target.value)} />}
          </Field>
        </div>
      </form>

      <div className="mt-4 min-h-24" aria-live="polite">
        {error && <p className="rounded bg-red-500/10 px-3 py-2 text-sm whitespace-pre-wrap text-red-300">{error}</p>}
        {busy && slow && <p className="mb-3 text-xs text-zinc-500">Loading the model. This only happens on the first search.</p>}
        {!result && !error && !busy && (
          <p className="text-xs text-zinc-500">Shows the same results your agents get, so you can check what an index finds.</p>
        )}
        {result && (
          <div className={busy ? "opacity-50" : ""}>
            <p className="mb-2 text-xs text-zinc-500">
              {result.out.hits.length} result{result.out.hits.length === 1 ? "" : "s"} · {result.secs.toFixed(1)} s
            </p>
            {result.out.notes.map((n) => (
              <p key={n} className="mb-2 rounded bg-amber-500/10 px-3 py-2 text-xs text-amber-300">
                {n}
              </p>
            ))}
            <div className="space-y-3">
              {result.out.hits.map((h, i) => (
                <Hit key={`${h.path}:${h.start_line}:${i}`} hit={h} />
              ))}
            </div>
          </div>
        )}
      </div>
    </Modal>
  );
}

function Hit({ hit }: { hit: SearchHit }) {
  const [copied, setCopied] = useState(false);
  const where = hit.document ? hit.path : `${hit.path}:${hit.start_line}`;
  return (
    <div className="rounded-md border border-zinc-800">
      <div className="flex items-center justify-between gap-3 border-b border-zinc-800 px-3 py-1.5 text-xs">
        <div className="min-w-0">
          <div className="truncate font-mono text-zinc-200" title={hit.path}>
            {hit.path}
            {!hit.document && (
              <span className="text-zinc-500">
                :{hit.start_line}-{hit.end_line}
              </span>
            )}
          </div>
          {hit.context && (
            <div className="truncate text-zinc-500" title={hit.context}>
              {hit.context}
            </div>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-2">
          {hit.outdated && (
            <span className="text-amber-300" title="The file changed since it was indexed.">
              outdated
            </span>
          )}
          <span className="font-mono text-zinc-500" title="Score">
            {hit.score.toFixed(3)}
          </span>
          <button
            type="button"
            className="text-indigo-300 hover:text-indigo-200"
            onClick={async () => {
              await writeText(where);
              setCopied(true);
              setTimeout(() => setCopied(false), 1500);
            }}
          >
            {copied ? "Copied ✓" : "Copy path"}
          </button>
        </div>
      </div>
      <pre className={`max-h-64 overflow-auto p-3 text-xs text-zinc-300 ${hit.document ? "font-sans whitespace-pre-wrap" : "font-mono"}`}>{hit.text}</pre>
    </div>
  );
}
