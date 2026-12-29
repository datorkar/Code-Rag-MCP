import { useCallback, useEffect, useId, useRef, type KeyboardEvent, type ReactNode } from "react";
import { ask } from "@tauri-apps/plugin-dialog";

const FOCUSABLE =
  'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, a[href], [tabindex]:not([tabindex="-1"])';

export function Modal({
  title,
  onClose,
  children,
  footer,
  wide,
  locked,
  dirty,
  dismissOnBackdrop = true,
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
  wide?: boolean;
  /** Ignore Esc / × / backdrop while an operation is running. */
  locked?: boolean;
  /** Unsaved input: Esc / × ask first, and a click outside does nothing. */
  dirty?: boolean;
  /** Close on a click outside the dialog (off for forms). */
  dismissOnBackdrop?: boolean;
}) {
  const titleId = useId();
  const box = useRef<HTMLDivElement>(null);
  const asking = useRef(false);

  const close = useCallback(async () => {
    if (locked || asking.current) return;
    if (dirty) {
      asking.current = true;
      const discard = await ask("Discard your changes?", { title, kind: "warning" }).finally(() => (asking.current = false));
      if (!discard) return;
    }
    onClose();
  }, [locked, dirty, onClose, title]);

  useEffect(() => {
    // `defaultPrevented`: an open menu used this Esc.
    const h = (e: globalThis.KeyboardEvent) => e.key === "Escape" && !e.defaultPrevented && close();
    window.addEventListener("keydown", h);
    return () => window.removeEventListener("keydown", h);
  }, [close]);

  // Focus the first field on open, and give focus back on close.
  useEffect(() => {
    const before = document.activeElement as HTMLElement | null;
    const first = box.current?.querySelector<HTMLElement>("[data-body] input:not([disabled]):not([readonly]), [data-body] select");
    (first ?? box.current)?.focus();
    return () => before?.focus();
  }, []);

  const trapTab = (e: KeyboardEvent) => {
    if (e.key !== "Tab" || !box.current) return;
    const items = [...box.current.querySelectorAll<HTMLElement>(FOCUSABLE)].filter((x) => x.offsetParent !== null);
    if (!items.length) return;
    const [first, last] = [items[0], items[items.length - 1]];
    const at = document.activeElement;
    if (e.shiftKey && (at === first || at === box.current)) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && at === last) {
      e.preventDefault();
      first.focus();
    }
  };

  return (
    <div
      className="fixed inset-0 z-40 flex items-center justify-center bg-black/60 p-4"
      onMouseDown={dismissOnBackdrop && !dirty ? close : undefined}
    >
      <div
        ref={box}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
        className={`flex max-h-full w-full flex-col rounded-lg border border-zinc-800 bg-zinc-900 shadow-2xl outline-none ${wide ? "max-w-3xl" : "max-w-xl"}`}
        onMouseDown={(e) => e.stopPropagation()}
        onKeyDown={trapTab}
      >
        <div className="flex items-center justify-between border-b border-zinc-800 px-5 py-3">
          <h2 id={titleId} className="text-base font-semibold text-zinc-100">
            {title}
          </h2>
          <button
            className="text-xl leading-none text-zinc-500 hover:text-zinc-200 disabled:opacity-30"
            onClick={close}
            disabled={locked}
            aria-label="Close"
          >
            ×
          </button>
        </div>
        <div data-body className="overflow-y-auto px-5 py-4">
          {children}
        </div>
        {footer && <div className="flex justify-end gap-2 border-t border-zinc-800 px-5 py-3">{footer}</div>}
      </div>
    </div>
  );
}

/** A labelled form control; `children` gets the id that links it to the label. */
export function Field({
  label,
  hint,
  className,
  children,
}: {
  label: string;
  hint?: ReactNode;
  className?: string;
  children: (id: string) => ReactNode;
}) {
  const id = useId();
  return (
    <div className={className}>
      <label className="label" htmlFor={id}>
        {label}
      </label>
      {children(id)}
      {hint && <p className="mt-1 text-xs text-zinc-500">{hint}</p>}
    </div>
  );
}

/** Buttons that act as one choice. */
export function Choice<T extends string>({
  label,
  value,
  options,
  disabled = [],
  onChange,
}: {
  label: string;
  value: T;
  options: readonly (readonly [T, string])[];
  /** Options that can't be chosen. */
  disabled?: readonly T[];
  onChange: (v: T) => void;
}) {
  return (
    <div role="group" aria-label={label}>
      <div className="label">{label}</div>
      <div className="flex gap-1">
        {options.map(([v, text]) => (
          <button
            key={v}
            type="button"
            aria-pressed={value === v}
            disabled={disabled.includes(v)}
            className={`btn flex-1 justify-center ${value === v ? "bg-indigo-600 text-white" : "bg-zinc-800 text-zinc-300 hover:bg-zinc-700"}`}
            onClick={() => onChange(v)}
          >
            {text}
          </button>
        ))}
      </div>
    </div>
  );
}
