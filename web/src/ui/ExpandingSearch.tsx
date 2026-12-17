import { useEffect, useRef, useState, type ReactNode } from "react";
import { useSizeMorph } from "./useSizeMorph";

// props for the search that grows out of its icon
type ExpandingSearchProps = {
  value: string;
  onChange: (value: string) => void;
  // runs on enter
  onSubmit?: (value: string) => void;
  // label for the input and the icon button
  label: string;
  placeholder?: string;
  // starts open, like on the search screen itself
  defaultOpen?: boolean;
  // the magnifier, swappable per app
  icon: ReactNode;
  // anything after the input, like a clear button
  trailing?: ReactNode;
  className?: string;
  inputId?: string;
  maxLength?: number;
  // tells the parent when it opens or folds back, so the row around it can make room
  onOpenChange?: (open: boolean) => void;
};

// a round icon button that grows into the search bar in place, the same element stretches open, focus lands in the box
export function ExpandingSearch({ value, onChange, onSubmit, label, placeholder, defaultOpen = false, icon, trailing, className = "", inputId, maxLength, onOpenChange }: ExpandingSearchProps) {
  const [open, setOpenState] = useState(defaultOpen);
  // opens or folds and lets the parent know
  const setOpen = (next: boolean) => {
    setOpenState(next);
    onOpenChange?.(next);
  };
  const shell = useRef<HTMLDivElement>(null);
  const input = useRef<HTMLInputElement>(null);
  // the shell grows sideways when it opens
  useSizeMorph(shell, { height: false, duration: 420 });

  // opening puts the cursor in the box, unless it started open on page load
  const opened = useRef(defaultOpen);
  useEffect(() => {
    if (open && !opened.current) input.current?.focus();
    opened.current = open;
  }, [open]);

  return (
    <div ref={shell} className={`glass search-field flex min-h-[52px] items-center rounded-full ${open ? "w-full gap-2.5 pr-1.5 pl-3" : "w-[52px] justify-center"} ${className}`}>
      {open ? (
        <>
          {/* the icon stays where it was, now as a plain mark */}
          <span aria-hidden="true" className="shrink-0 text-[var(--ui-muted)]">
            {icon}
          </span>
          <label htmlFor={inputId} className="sr-only">
            {label}
          </label>
          {/* the box fades in behind the icon as the bar grows */}
          <input
            ref={input}
            id={inputId}
            type="text"
            value={value}
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") onSubmit?.(value);
              // escape on an empty box folds it back into the icon
              if (e.key === "Escape" && value === "" && !defaultOpen) setOpen(false);
            }}
            placeholder={placeholder}
            autoComplete="off"
            autoCapitalize="none"
            spellCheck={false}
            enterKeyHint="search"
            maxLength={maxLength}
            className="reveal-wipe min-w-0 flex-1 bg-transparent py-3 font-sans text-[16px] text-[var(--ui-ink)] outline-none placeholder:text-[var(--ui-muted)]"
          />
          {trailing}
        </>
      ) : (
        // closed: just the icon, a full 52px tap target
        <button type="button" aria-label={label} aria-expanded={false} onClick={() => setOpen(true)} className="grid size-[52px] place-items-center rounded-full text-[var(--ui-ink)]">
          {icon}
        </button>
      )}
    </div>
  );
}
