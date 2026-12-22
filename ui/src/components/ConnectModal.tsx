import { useState } from "react";
import type { ConnectInfo } from "../types";
import { AgentList } from "./AgentList";
import { Modal } from "./Modal";
import { Snippet } from "./Snippet";

export function ConnectModal({ onClose }: { onClose: () => void }) {
  const [info, setInfo] = useState<ConnectInfo | null>(null);
  return (
    <Modal title="Connect your coding agents" onClose={onClose} wide>
      <p className="mb-3 text-sm text-zinc-400">
        Adds the search tool to an agent, for all your projects. Your indexes are shared between all connected agents.
      </p>
      <AgentList onInfo={setInfo} />
      {info && (
        <div className="mt-4 space-y-2">
          <details>
            <summary className="cursor-pointer text-sm text-zinc-300">Another agent or tool</summary>
            <div className="mt-2">
              <p className="mb-2 text-xs text-zinc-500">
                Any tool that supports local (stdio) MCP servers works. Most accept this format; otherwise use the path below
                as the command, without arguments.
              </p>
              <Snippet title="MCP configuration" text={info.generic} />
              <Snippet title="Command" text={info.exe_path} />
            </div>
          </details>
          <details>
            <summary className="cursor-pointer text-sm text-zinc-300">Instructions for your agents</summary>
            <div className="mt-2">
              <p className="mb-2 text-xs text-zinc-500">
                Tells agents to search your indexes before reading files. Paste it into a project&apos;s AGENTS.md (or CLAUDE.md /
                GEMINI.md). The AGENTS.md button on an index has a version for that project.
              </p>
              <Snippet title="AGENTS.md" text={info.instructions} />
            </div>
          </details>
        </div>
      )}
    </Modal>
  );
}
