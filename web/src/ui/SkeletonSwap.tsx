import { useEffect, useRef, useState, type ReactNode } from "react";

// props for the skeleton to content hand off
type SkeletonSwapProps = {
  // true while the content is on its way
  loading: boolean;
  // the stand in shapes, sized like the real content
  skeleton: ReactNode;
  // the real content, can be empty while loading
  children?: ReactNode;
  className?: string;
};

// a load faster than this skips the hand off, so quick loads don't flicker
const INSTANT_MS = 80;

// shows a skeleton in the content's spot, then hands off: the skeleton blurs away while the content reveals in the same place
export function SkeletonSwap({ loading, skeleton, children, className = "" }: SkeletonSwapProps) {
  // when loading started, to tell a quick load from a slow one
  const started = useRef(0);
  // true while the old skeleton is still blurring out
  const [handing, setHanding] = useState(false);
  // the loading value we last saw
  const [seen, setSeen] = useState(loading);

  // loading finished: start the hand off
  if (loading !== seen) {
    setSeen(loading);
    if (!loading) setHanding(true);
  }

  // starts the clock when loading begins
  useEffect(() => {
    if (loading) started.current = performance.now();
  }, [loading]);

  // the hand off ends after the blur out, or right away when the load was too quick to need one
  useEffect(() => {
    if (!handing) return;
    const quick = performance.now() - started.current < INSTANT_MS;
    const t = window.setTimeout(() => setHanding(false), quick ? 0 : 320);
    return () => window.clearTimeout(t);
  }, [handing]);

  return (
    // both layers share one grid cell, so the layout doesn't move, see .skeleton-swap in motion.css
    <div className={`skeleton-swap ${className}`} aria-busy={loading || undefined}>
      {loading ? (
        <div aria-hidden="true">{skeleton}</div>
      ) : (
        <>
          {handing && (
            <div aria-hidden="true" className="skeleton-out">
              {skeleton}
            </div>
          )}
          <div className={handing ? "skeleton-in" : undefined}>{children}</div>
        </>
      )}
    </div>
  );
}

// a few skeleton lines like a paragraph, the last one shorter
export function SkeletonLines({ lines = 3, className = "" }: { lines?: number; className?: string }) {
  return (
    <div className={className}>
      {Array.from({ length: lines }, (_, i) => (
        <span key={i} className="skeleton skeleton-line" style={{ width: i === lines - 1 ? "62%" : `${92 - (i % 3) * 6}%` }} />
      ))}
    </div>
  );
}
