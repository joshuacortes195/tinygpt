import { useEffect, useRef, useState, type ButtonHTMLAttributes, type CSSProperties, type ReactNode } from "react";
import { IconSwap } from "./IconSwap";

// props: a normal button plus the async job and optional labels for each step
type ProgressButtonProps = Omit<ButtonHTMLAttributes<HTMLButtonElement>, "children"> & {
  // the job, the button turns into its progress bar while this runs
  onRun?: () => Promise<unknown>;
  // or the screen says when it's working, like a form submit or a transition, and the button follows
  pending?: boolean;
  children: ReactNode;
  // shown while working, like "Sending"
  workingLabel?: ReactNode;
  // shown for a moment once it worked, like "Sent"
  doneLabel?: ReactNode;
  // real progress from 0 to 1 when the job knows it, otherwise the bar creeps on its own
  progress?: number;
  // classes for the label wrapper, like w-full for a row that spreads its parts apart
  labelClassName?: string;
  // gets the error when the job fails, so a screen can't fail silently
  onError?: (error: unknown) => void;
};

// idle, working, done or failed
type Phase = "idle" | "working" | "done" | "failed";

// how long the done label stays before the button is itself again
const DONE_MS = 1100;

// a button that becomes its own progress bar while its job runs, then turns back
export function ProgressButton({ onRun, pending, children, workingLabel, doneLabel, progress, className = "", labelClassName = "", onError, disabled, onClick, ...rest }: ProgressButtonProps) {
  const [phase, setPhase] = useState<Phase>("idle");
  // the bar's fill, 0 to 1
  const [fill, setFill] = useState(0);
  // false after unmount, so a late finish doesn't set state
  const alive = useRef(true);
  // true from the tap until the button is back to idle, so a fast second tap can't start the job twice
  const busy = useRef(false);
  useEffect(() => {
    // set again on mount, dev mode mounts twice and the first cleanup would leave it false
    alive.current = true;
    return () => {
      alive.current = false;
    };
  }, []);

  // following the screen's own pending flag: rising starts the bar, falling finishes it
  // starts from not pending, so a button that shows up already pending still fills
  const [seenPending, setSeenPending] = useState<boolean | undefined>(false);
  if (pending !== seenPending) {
    setSeenPending(pending);
    if (pending) {
      setPhase("working");
      setFill(0.12);
    } else if (phase === "working") {
      setPhase("done");
      setFill(1);
    }
  }

  // while working the bar creeps toward 90%, so it never looks stuck
  useEffect(() => {
    if (phase !== "working") return;
    const t = window.setInterval(() => setFill((f) => f + (0.9 - f) * 0.12), 160);
    return () => window.clearInterval(t);
  }, [phase]);

  // done or failed turns back into the plain button after a moment
  useEffect(() => {
    if (phase !== "done" && phase !== "failed") return;
    const t = window.setTimeout(() => {
      busy.current = false;
      setPhase("idle");
      setFill(0);
    }, phase === "done" ? DONE_MS : 300);
    return () => window.clearTimeout(t);
  }, [phase]);

  // real progress wins over the creep when it's given
  const shown = phase === "working" && progress !== undefined ? Math.max(fill, progress) : fill;

  // runs the job: fills straight away so it answers inside the doherty threshold, then fills and resets
  async function run() {
    if (!onRun || busy.current) return;
    busy.current = true;
    setPhase("working");
    setFill(0.12);
    let ok = true;
    try {
      await onRun();
    } catch (error) {
      ok = false;
      onError?.(error);
    }
    if (!alive.current) return;
    setFill(1);
    setPhase(ok ? "done" : "failed");
  }

  // which label is on, swapped with the blur cross fade
  const label = phase === "working" ? (workingLabel ?? children) : phase === "done" ? (doneLabel ?? children) : children;

  return (
    <button
      type="button"
      {...rest}
      disabled={disabled}
      aria-busy={phase === "working" || undefined}
      onClick={(e) => {
        onClick?.(e);
        void run();
      }}
      className={`progress-btn ${phase === "done" ? "is-done" : ""} ${className}`}
      style={{ ...rest.style, ["--progress" as string]: String(shown) } as CSSProperties}
    >
      {/* the bar, it's the button's own background filling up */}
      <span aria-hidden="true" className="progress-fill" />
      <IconSwap className={labelClassName} swapKey={phase === "failed" ? "idle" : phase}>{label}</IconSwap>
    </button>
  );
}
