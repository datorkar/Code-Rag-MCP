import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { AgentInfo, ConnectInfo } from "../types";
import { Snippet } from "./Snippet";

const STATUS: Record<AgentInfo["status"], { text: string; cls: string } | null> = {
  not_connected: null,
  connected: { text: "Connected", cls: "bg-emerald-500/10 text-emerald-300" },
  outdated: { text: "Needs update", cls: "bg-amber-500/10 text-amber-300" },
  unreadable: { text: "Set up by hand", cls: "bg-amber-500/10 text-amber-300" },
};

/** Coding agents with their connection state and Connect / Disconnect buttons. */
export function AgentList({ onInfo }: { onInfo?: (i: ConnectInfo) => void }) {
  const [info, setInfo] = useState<ConnectInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [results, setResults] = useState<Record<string, { ok: boolean; text: string }>>({});
  const [showAll, setShowAll] = useState(false);
  const [open, setOpen] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const i = await api.connectInfo();
      setInfo(i);
      onInfo?.(i);
    } catch (e) {
      setError(String(e));
    }
  }, [onInfo]);
  useEffect(() => {
    refresh();
  }, [refresh]);

  const run = async (a: AgentInfo, call: (id: string) => Promise<string>) => {
    setBusy(a.id);
    let r;
    try {
      r = { ok: true, text: await call(a.id) };
    } catch (e) {
      r = { ok: false, text: String(e) };
      setOpen(a.id); // show how to do it by hand
    }
    setResults((x) => ({ ...x, [a.id]: r }));
    await refresh();
    setBusy(null);
  };

  if (!info) return <p className="text-sm text-zinc-500">{error ?? "Looking for installed agents…"}</p>;

  const found = info.agents.filter((a) => a.detected || a.status !== "not_connected");
  const others = info.agents.filter((a) => !found.includes(a));
  const shown = showAll || found.length === 0 ? info.agents : found;

  return (
    <div>
      {error && <p className="mb-2 text-xs text-red-400">{error}</p>}
      {!info.exe_exists && (
        <p className="mb-2 rounded bg-red-500/10 px-3 py-2 text-xs text-red-300">
          The search server is missing: {info.exe_path}. Reinstall the app to restore it.
        </p>
      )}
      {found.length === 0 && <p className="mb-2 text-xs text-zinc-500">No installed agents were found. You can still connect one.</p>}
      <ul className="divide-y divide-zinc-800 rounded-md border border-zinc-800">
        {shown.map((a) => {
          const s = STATUS[a.status];
          const r = results[a.id];
          const connected = a.status === "connected";
          return (
            <li key={a.id} className="px-3 py-2">
              <div className="flex items-center gap-3">
                <div className="min-w-0 flex-1">
                  <div className="flex items-center gap-2 text-sm text-zinc-100">
                    {a.name}
                    {s && <span className={`rounded px-1.5 py-0.5 text-[11px] ${s.cls}`}>{s.text}</span>}
                  </div>
                  <div className="truncate text-xs text-zinc-500">{a.covers}</div>
                </div>
                <button
                  className="text-xs text-zinc-400 hover:text-zinc-200"
                  aria-expanded={open === a.id}
                  aria-label={`Details for ${a.name}`}
                  onClick={() => setOpen(open === a.id ? null : a.id)}
                >
                  Details
                </button>
                <button
                  className={`${connected ? "btn-ghost" : "btn-primary"} w-28 shrink-0 justify-center`}
                  aria-label={`${connected ? "Disconnect" : a.status === "outdated" ? "Update" : "Connect"} ${a.name}`}
                  disabled={busy !== null || a.status === "unreadable" || (!connected && !info.exe_exists)}
                  onClick={() => run(a, connected ? api.disconnectAgent : api.connectAgent)}
                >
                  {busy === a.id ? "Working…" : connected ? "Disconnect" : a.status === "outdated" ? "Update" : "Connect"}
                </button>
              </div>
              {r && (
                <p role="status" className={`mt-1 text-xs whitespace-pre-wrap ${r.ok ? "text-emerald-300" : "text-red-300"}`}>
                  {r.text}
                </p>
              )}
              {open === a.id && (
                <div className="mt-2">
                  {a.problem && <p className="mb-2 text-xs text-amber-300">{a.problem}</p>}
                  {a.files.map((f) => (
                    <p key={f} className="mb-1 font-mono text-xs break-all text-zinc-400">
                      {f}
                    </p>
                  ))}
                  <Snippet
                    title={a.files.length ? "To do it by hand, add this" : "To do it by hand, run this"}
                    text={a.manual}
                  />
                </div>
              )}
            </li>
          );
        })}
      </ul>
      {found.length > 0 && others.length > 0 && (
        <button className="mt-2 text-xs text-indigo-300 hover:text-indigo-200" onClick={() => setShowAll(!showAll)}>
          {showAll ? "Show installed only" : `Show ${others.length} more`}
        </button>
      )}
    </div>
  );
}
