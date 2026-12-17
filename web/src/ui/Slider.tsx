import { useEffect, useRef, useState, type KeyboardEvent as ReactKeyboardEvent, type PointerEvent as ReactPointerEvent } from "react";
import { animate, prefersReducedMotion } from "./interactions";
import { rubberband } from "./math";

// props for the rubber band slider
type SliderProps = {
  value: number;
  min?: number;
  max: number;
  step?: number;
  onChange: (value: number) => void;
  // what a screen reader calls it, like "Seek in chapter audio"
  label: string;
  // spoken value, like "1:05 of 4:20"
  valueText?: string;
  disabled?: boolean;
  className?: string;
  // the id of hint text under the slider, read out with it
  describedBy?: string;
  // an id for the slider itself, so a label can point at it
  id?: string;
};

// a slider whose track stretches when you drag past either end and springs back when you let go
export function Slider({ value, min = 0, max, step = 1, onChange, label, valueText, disabled = false, className = "", describedBy, id }: SliderProps) {
  // the outer hit area, never scaled, so pointer math stays right while the bar stretches
  const track = useRef<HTMLDivElement>(null);
  // the part that stretches, the whole bar
  const body = useRef<HTMLDivElement>(null);
  // true while dragging, the thumb grows a little
  const [dragging, setDragging] = useState(false);
  // the bounce back after a key press past the end
  const settleTimer = useRef<number | null>(null);
  useEffect(
    () => () => {
      if (settleTimer.current !== null) window.clearTimeout(settleTimer.current);
    },
    [],
  );

  // where the value sits along the track, 0 to 1
  const span = max - min || 1;
  const ratio = Math.min(1, Math.max(0, (value - min) / span));

  // snaps a raw value to the step and the range
  function clamp(v: number) {
    const stepped = Math.round((v - min) / step) * step + min;
    return Math.min(max, Math.max(min, stepped));
  }

  // pointer x to a value, and how far past the ends it went
  function fromPointer(clientX: number) {
    const box = track.current!.getBoundingClientRect();
    const raw = (clientX - box.left) / (box.width || 1);
    const over = clientX < box.left ? clientX - box.left : clientX > box.right ? clientX - box.right : 0;
    return { value: clamp(min + raw * span), over };
  }

  // stretches the bar toward the pull, from the far end so it looks anchored
  function stretch(over: number) {
    const el = body.current;
    if (!el || prefersReducedMotion()) return;
    const px = rubberband(over);
    const width = el.getBoundingClientRect().width || 1;
    el.style.transformOrigin = px < 0 ? "right center" : "left center";
    el.style.transform = `scaleX(${1 + Math.abs(px) / width})`;
  }

  // let go: the bar springs back to its size
  function settle() {
    const el = body.current;
    if (!el) return;
    const from = el.style.transform;
    el.style.transform = "";
    if (from && from !== "scaleX(1)") {
      const spring = getComputedStyle(document.documentElement).getPropertyValue("--spring").trim() || "ease-out";
      animate(el, [{ transform: from }, { transform: "scaleX(1)" }], { duration: 520, easing: spring });
    }
  }

  // drag starts anywhere on the bar, the value jumps to the finger
  function onDown(e: ReactPointerEvent<HTMLDivElement>) {
    if (disabled || e.button !== 0) return;
    e.currentTarget.setPointerCapture?.(e.pointerId);
    setDragging(true);
    const next = fromPointer(e.clientX);
    if (next.value !== value) onChange(next.value);
  }

  // dragging: moves the value, stretches past the ends
  function onMove(e: ReactPointerEvent<HTMLDivElement>) {
    if (!dragging) return;
    const next = fromPointer(e.clientX);
    if (next.value !== value) onChange(next.value);
    stretch(next.over);
  }

  // dragging ends
  function onUp() {
    if (!dragging) return;
    setDragging(false);
    settle();
  }

  // keyboard: arrows step, page keys jump a tenth, home and end go to the ends
  function onKey(e: ReactKeyboardEvent<HTMLDivElement>) {
    if (disabled) return;
    const big = Math.max(step, span / 10);
    const moves: Record<string, number> = {
      ArrowRight: value + step,
      ArrowUp: value + step,
      ArrowLeft: value - step,
      ArrowDown: value - step,
      PageUp: value + big,
      PageDown: value - big,
      Home: min,
      End: max,
    };
    if (!(e.key in moves)) return;
    e.preventDefault();
    const raw = moves[e.key];
    // a key press past the end gives the same little stretch and bounce
    if ((raw > max && value >= max) || (raw < min && value <= min)) {
      stretch(raw > max ? 24 : -24);
      if (settleTimer.current !== null) window.clearTimeout(settleTimer.current);
      settleTimer.current = window.setTimeout(settle, 90);
    }
    onChange(clamp(raw));
  }

  return (
    // 44px tall hit area, the visible bar is thin in the middle
    <div
      ref={track}
      role="slider"
      id={id}
      aria-describedby={describedBy}
      tabIndex={disabled ? -1 : 0}
      aria-label={label}
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={value}
      aria-valuetext={valueText}
      aria-disabled={disabled || undefined}
      data-press="off"
      onPointerDown={onDown}
      onPointerMove={onMove}
      onPointerUp={onUp}
      onPointerCancel={onUp}
      onKeyDown={onKey}
      className={`relative flex h-11 cursor-pointer touch-none items-center rounded-full ${disabled ? "opacity-40" : ""} ${className}`}
    >
      {/* the bar that stretches */}
      <div ref={body} className="relative h-1.5 w-full rounded-full bg-[color-mix(in_srgb,var(--ui-ink)_15%,transparent)]">
        {/* the filled part up to the value */}
        <div className="absolute inset-y-0 left-0 rounded-full bg-[var(--ui-accent)]" style={{ width: `${ratio * 100}%` }} />
        {/* the thumb, grows a bit while held */}
        <div
          className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full bg-[var(--ui-pill)] shadow-[0_1px_6px_rgba(0,0,0,0.4)] transition-[scale] duration-150 motion-reduce:transition-none"
          style={{ left: `${ratio * 100}%`, scale: dragging ? "1.25" : "1" }}
        />
      </div>
    </div>
  );
}
