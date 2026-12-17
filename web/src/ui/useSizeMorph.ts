import { useLayoutEffect, useRef, type RefObject } from "react";
import { animate, prefersReducedMotion } from "./interactions";

// grows or shrinks an element smoothly whenever its content changes size, so it expands in place instead of snapping or being swapped out
export function useSizeMorph<T extends HTMLElement>(ref: RefObject<T | null>, options: { width?: boolean; height?: boolean; duration?: number } = {}) {
  const { width = true, height = true, duration = 360 } = options;
  // the size it had last time it was measured
  const last = useRef<{ w: number; h: number } | null>(null);
  // true while our own animation runs, so it doesn't measure itself mid move
  const running = useRef<Animation | null>(null);
  // disconnects the current watcher
  const stop = useRef<(() => void) | null>(null);

  // the element we're watching right now
  const bound = useRef<T | null>(null);
  // runs after every render but only rebinds when the element behind the ref changed, so one that mounts later is still watched
  useLayoutEffect(() => {
    const el = ref.current;
    if (el === bound.current) return;
    bound.current = el;
    stop.current?.();
    stop.current = null;
    if (!el || typeof ResizeObserver !== "function") return;
    last.current = { w: el.offsetWidth, h: el.offsetHeight };

    // a size change: animate from the old size to the new one
    const ro = new ResizeObserver(() => {
      if (running.current) return;
      const prev = last.current;
      const next = { w: el.offsetWidth, h: el.offsetHeight };
      last.current = next;
      if (!prev || prefersReducedMotion()) return;
      const dw = width && Math.abs(prev.w - next.w) > 1;
      const dh = height && Math.abs(prev.h - next.h) > 1;
      if (!dw && !dh) return;
      const from: Keyframe = {};
      const to: Keyframe = {};
      if (dw) {
        from.width = `${prev.w}px`;
        to.width = `${next.w}px`;
        // a stretchy flex item ignores width, so its basis moves instead and it stops stretching for the ride
        if (Number(getComputedStyle(el).flexGrow) > 0) {
          from.flexBasis = `${prev.w}px`;
          to.flexBasis = `${next.w}px`;
          from.flexGrow = "0";
          to.flexGrow = "0";
        }
      }
      if (dh) {
        from.height = `${prev.h}px`;
        to.height = `${next.h}px`;
      }
      // clips the content while it grows, then lets go
      const overflow = el.style.overflow;
      el.style.overflow = "hidden";
      const spring = getComputedStyle(document.documentElement).getPropertyValue("--spring").trim() || "cubic-bezier(0.23, 1, 0.32, 1)";
      const anim = animate(el, [from, to], { duration, easing: spring });
      running.current = anim;
      const done = () => {
        running.current = null;
        el.style.overflow = overflow;
        last.current = { w: el.offsetWidth, h: el.offsetHeight };
      };
      if (anim) {
        anim.onfinish = done;
        anim.oncancel = done;
      } else done();
    });
    ro.observe(el);
    stop.current = () => ro.disconnect();
  });

  // stops watching when the component goes away
  useLayoutEffect(
    () => () => {
      stop.current?.();
      stop.current = null;
      bound.current = null;
    },
    [],
  );
}
