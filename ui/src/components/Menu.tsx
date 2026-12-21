import { useEffect, useRef, useState, type KeyboardEvent } from "react";

export interface MenuItem {
  label: string;
  hint?: string;
  danger?: boolean;
  disabled?: boolean;
  onSelect: () => void;
}

/** "⋯" button with a small drop-down menu. */
export function Menu({ label, items }: { label: string; items: MenuItem[] }) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!open) return;
    list.current?.querySelector<HTMLElement>("[role=menuitem]:not([disabled])")?.focus();
    list.current?.scrollIntoView({ block: "nearest" });
    const away = (e: MouseEvent) => !root.current?.contains(e.target as Node) && setOpen(false);
    document.addEventListener("mousedown", away);
    return () => document.removeEventListener("mousedown", away);
  }, [open]);

  const onKey = (e: KeyboardEvent) => {
    if (!open) return;
    if (e.key === "Escape" || e.key === "Tab") {
      if (e.key === "Escape") e.preventDefault();
      setOpen(false);
      button.current?.focus();
    } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      const all = [...(list.current?.querySelectorAll<HTMLElement>("[role=menuitem]:not([disabled])") ?? [])];
      const i = all.indexOf(document.activeElement as HTMLElement);
      all[(i + (e.key === "ArrowDown" ? 1 : -1) + all.length) % all.length]?.focus();
    }
  };

  return (
    <div ref={root} className="relative" onKeyDown={onKey}>
      <button
        ref={button}
        className="btn-ghost px-2"
        aria-label={label}
        aria-haspopup="menu"
        aria-expanded={open}
        title="More actions"
        onClick={() => setOpen((o) => !o)}
      >
        ⋯
      </button>
      {open && (
        <div
          ref={list}
          role="menu"
          aria-label={label}
          className="absolute right-0 z-20 mt-1 w-60 rounded-md border border-zinc-700 bg-zinc-900 py-1 shadow-xl"
        >
          {items.map((i) => (
            <button
              key={i.label}
              role="menuitem"
              disabled={i.disabled}
              className={`block w-full px-3 py-1.5 text-left text-sm outline-none disabled:opacity-40 ${
                i.danger ? "text-red-400 enabled:hover:bg-red-500/10 focus:bg-red-500/10" : "text-zinc-200 enabled:hover:bg-zinc-800 focus:bg-zinc-800"
              }`}
              onClick={() => {
                setOpen(false);
                button.current?.focus();
                i.onSelect();
              }}
            >
              {i.label}
              {i.hint && <span className="block text-xs text-zinc-500">{i.hint}</span>}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
