import { useEffect, useId, useRef, useState, type CSSProperties, type ReactNode, type Ref } from "react";
import { prefersReducedMotion } from "./interactions";

// props for the hold to confirm pill
type HoldButtonProps = {
  // runs once the pill is full
  onConfirm: () => void;
  // the label, like "Sign out"
  children: ReactNode;
  // what a screen reader hears, should say it's a hold, like "Hold to sign out"
  label: string;
  // how long a full hold takes
  holdMs?: number;
  className?: string;
  // fill color, defaults to the ribbon red
  fillColor?: string;
  disabled?: boolean;
  // classes for the outer wrapper, like flex-1 to fill a row
  wrapClassName?: string;
  // lets a dialog put focus on the hold button when it opens
  ref?: Ref<HTMLButtonElement>;
};

// letting go drains the fill this many times faster than it filled
const DRAIN_SPEED = 1.6;

// a pill you hold to confirm: it fills while held, drains when let go, and picks up again from wherever it is
export function HoldButton({ onConfirm, children, label, holdMs = 1200, className = "", fillColor, disabled = false, wrapClassName = "", ref }: HoldButtonProps) {
  const btn = useRef<HTMLButtonElement>(null);
  const fill = useRef<HTMLSpanElement>(null);
  // how full the pill is, 0 to 1, kept in a ref so the frame loop doesn't re-render
  const progress = useRef(0);
  // true while a finger, mouse or key is holding it
  const holding = useRef(false);
  // the frame loop handle and the last frame time
  const frame = useRef<number | null>(null);
  const last = useRef(0);
  // true while the hint for a quick tap is up
  const [hint, setHint] = useState(false);
  // ties the hint to the button for screen readers
  const hintId = useId();
  // newest disabled value, the frame loop reads it
  const disabledRef = useRef(disabled);
  useEffect(() => {
    disabledRef.current = disabled;
  }, [disabled]);
  // true after a screen reader activation, a second one within a few seconds confirms
  const [armed, setArmed] = useState(false);

  // newest confirm callback, so the loop never calls a stale one
  const confirmRef = useRef(onConfirm);
  useEffect(() => {
    confirmRef.current = onConfirm;
  }, [onConfirm]);

  // paints the fill and the value screen readers can read
  function paint() {
    const p = progress.current;
    fill.current?.style.setProperty("--hold", String(p));
    btn.current?.setAttribute("data-hold", p > 0 ? "on" : "off");
  }

  // one frame: fills while held, drains when not, stops at the ends
  function tick(now: number) {
    // a frame time can land a hair before the start time, so never step backwards. slow frames still count, a long gap like a hidden tab is capped
    const dt = Math.max(0, Math.min(250, now - last.current));
    last.current = now;
    const step = dt / holdMs;
    // turned off mid hold: let go
    if (disabledRef.current) holding.current = false;
    progress.current = holding.current ? Math.min(1, progress.current + step) : Math.max(0, progress.current - step * DRAIN_SPEED);
    paint();

    // full: confirm, buzz if the phone can, and reset
    if (progress.current >= 1) {
      holding.current = false;
      frame.current = null;
      navigator.vibrate?.(12);
      progress.current = 0;
      paint();
      confirmRef.current();
      return;
    }
    // empty and not held: stop the loop
    if (!holding.current && progress.current <= 0) {
      frame.current = null;
      return;
    }
    frame.current = requestAnimationFrame(tick);
  }

  // starts or keeps the loop going
  function run() {
    if (frame.current !== null) return;
    last.current = performance.now();
    frame.current = requestAnimationFrame(tick);
  }

  // holding starts, from wherever the fill is now
  function start() {
    if (disabled) return;
    holding.current = true;
    setHint(false);
    run();
  }

  // let go: drains back down unless it already confirmed
  function stop() {
    if (!holding.current) return;
    holding.current = false;
    // a tap that barely filled anything gets the hint and a small shake
    if (progress.current < 0.12) nudge();
    run();
  }

  // shows how to use it after a quick tap
  function nudge() {
    setHint(true);
    const el = btn.current;
    if (!el || prefersReducedMotion()) return;
    el.classList.remove("hold-nudge");
    void el.offsetWidth;
    el.classList.add("hold-nudge");
  }

  // stops the loop if the button goes away mid hold
  useEffect(
    () => () => {
      if (frame.current !== null) cancelAnimationFrame(frame.current);
    },
    [],
  );

  // the hint hides itself after a moment
  useEffect(() => {
    if (!hint) return;
    const t = window.setTimeout(() => setHint(false), 2200);
    return () => window.clearTimeout(t);
  }, [hint]);

  // the armed state runs out so a stray later activation can't confirm
  useEffect(() => {
    if (!armed) return;
    const t = window.setTimeout(() => setArmed(false), 4000);
    return () => window.clearTimeout(t);
  }, [armed]);

  // screen readers and voice control send a click with no held key or finger. first one arms, a second one confirms
  function assistiveClick(detail: number) {
    if (detail !== 0 || disabled) return;
    if (armed) {
      setArmed(false);
      confirmRef.current();
    } else setArmed(true);
  }

  return (
    <span className={`relative inline-flex ${wrapClassName}`}>
      <button
        ref={(el) => {
          btn.current = el;
          // hands the same button to the caller's ref too
          if (typeof ref === "function") ref(el);
          else if (ref) ref.current = el;
        }}
        type="button"
        aria-label={label}
        aria-describedby={hintId}
        disabled={disabled}
        className={`hold-btn ${className}`}
        style={fillColor ? ({ ["--hold-color" as string]: fillColor } as CSSProperties) : undefined}
        // pointer holds, capture so sliding off the button keeps the hold until release
        onPointerDown={(e) => {
          if (e.button !== 0) return;
          e.currentTarget.setPointerCapture?.(e.pointerId);
          start();
        }}
        onPointerUp={stop}
        onPointerCancel={stop}
        // keyboard holds with space or enter
        onKeyDown={(e) => {
          if ((e.key === " " || e.key === "Enter") && !e.repeat) {
            e.preventDefault();
            start();
          }
        }}
        onKeyUp={(e) => {
          if (e.key === " " || e.key === "Enter") {
            e.preventDefault();
            stop();
          }
        }}
        onBlur={stop}
        onLostPointerCapture={stop}
        // no pointer and no key held, like a screen reader
        onClick={(e) => assistiveClick(e.detail)}
        // stops the long press menu on phones
        onContextMenu={(e) => e.preventDefault()}
      >
        {/* the fill that grows from the left */}
        <span ref={fill} aria-hidden="true" className="hold-fill" />
        {children}
      </button>
      {/* small hint floating under the pill after a quick tap, also read out as the description */}
      <span id={hintId} role="status" className={`pointer-events-none absolute top-full left-1/2 mt-1 -translate-x-1/2 whitespace-nowrap font-sans text-[11px] text-[var(--ui-muted)] transition-opacity duration-200 ${hint || armed ? "opacity-100" : "opacity-0"}`}>
        {armed ? "Activate again to confirm" : hint ? "Press and hold" : ""}
      </span>
    </span>
  );
}
