import { useLayoutEffect, useRef } from "react";
import { createPortal } from "react-dom";
import { stagePath } from "./math";
import { usePresence } from "./presence";

// props for the staged focus layer
type FocusStageProps = {
  // what stays sharp, like the picked verse. null dims the whole page
  target: HTMLElement | null;
  // true while the sheet or panel is up
  active: boolean;
  // stacking spot, just under the sheet that owns the focus
  zIndex?: number;
  // extra room around the target's lines, in px
  pad?: number;
  // holds the page behind still while staged, so swiping in the sheet can't drag the focus around. on by default
  lockScroll?: boolean;
};

// dims and blurs the page behind a sheet, leaving the thing in focus sharp. taps pass straight through
export function FocusStage({ target, active, zIndex = 25, pad = 4, lockScroll = true }: FocusStageProps) {
  const layer = useRef<HTMLDivElement>(null);
  const { mounted, leaving } = usePresence(active, 300);
  // keeps the hole on the target while the page scrolls or resizes
  useLayoutEffect(() => {
    const el = layer.current;
    if (!mounted || !el) return;
    let frame = 0;
    // measures each line box of the target and cuts holes there
    const cut = () => {
      frame = 0;
      const rects = target && target.isConnected ? Array.from(target.getClientRects()) : [];
      el.style.clipPath = stagePath(rects, window.innerWidth, window.innerHeight, pad);
    };
    // one measure per frame at most
    const queue = () => {
      if (!frame) frame = requestAnimationFrame(cut);
    };
    cut();
    // capture catches scrolls inside any scroll box, like the reader sheet
    window.addEventListener("scroll", queue, { capture: true, passive: true });
    window.addEventListener("resize", queue);
    // the target can reflow, like a highlight being added
    const ro = target && typeof ResizeObserver === "function" ? new ResizeObserver(queue) : null;
    if (target) ro?.observe(target);
    return () => {
      if (frame) cancelAnimationFrame(frame);
      window.removeEventListener("scroll", queue, { capture: true });
      window.removeEventListener("resize", queue);
      ro?.disconnect();
    };
  }, [mounted, target, pad]);

  // freezes the scroll box around the target and the page itself while staged, then puts them back
  useLayoutEffect(() => {
    if (!active || !lockScroll) return;
    const boxes: HTMLElement[] = [];
    // every scrolling ancestor of the target, plus the page
    for (let el = target?.parentElement ?? null; el; el = el.parentElement) {
      const oy = getComputedStyle(el).overflowY;
      if (oy === "auto" || oy === "scroll") boxes.push(el);
    }
    if (document.scrollingElement instanceof HTMLElement) boxes.push(document.scrollingElement);
    const saved = boxes.map((el) => [el.style.overflow, el.style.overscrollBehavior] as const);
    boxes.forEach((el) => {
      el.style.overflow = "hidden";
      el.style.overscrollBehavior = "none";
    });
    return () => {
      boxes.forEach((el, i) => {
        el.style.overflow = saved[i][0];
        el.style.overscrollBehavior = saved[i][1];
      });
    };
  }, [active, lockScroll, target]);

  if (!mounted) return null;
  // the layer itself, see .focus-stage in motion.css
  return createPortal(<div ref={layer} aria-hidden="true" className={`focus-stage ${leaving ? "is-leaving" : ""}`} style={{ zIndex }} />, document.body);
}
