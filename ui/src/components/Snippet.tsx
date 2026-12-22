import { useState } from "react";
import { writeText } from "@tauri-apps/plugin-clipboard-manager";

export function Snippet({ title, text }: { title: string; text: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="mb-4">
      <div className="mb-1 flex items-center justify-between gap-3">
        <span className="label mb-0 min-w-0 break-words">{title}</span>
        <button
          className="shrink-0 text-xs text-indigo-300 hover:text-indigo-200"
          onClick={async () => {
            await writeText(text);
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
          }}
        >
          {copied ? "Copied ✓" : "Copy"}
        </button>
      </div>
      <pre className="max-h-56 overflow-auto rounded-md border border-zinc-800 bg-zinc-950 p-3 font-mono text-xs whitespace-pre-wrap text-zinc-300">
        {text}
      </pre>
    </div>
  );
}
