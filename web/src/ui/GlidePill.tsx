import { useLayoutEffect, useRef, useState, type RefObject } from "react";
import { animate, prefersReducedMotion } from "./interactions";
import { glideFrames, type Box } from "./math";

// props for the gliding pill
type GlidePillProps = {
  // the row of tabs, it needs the glide-host class and position relative
  hostRef: RefObject<HTMLElement | null>;
  // changes when the active tab changes, like the tab id
  activeKey: string | number | null;
  // finds the active tab inside the host
  selector?: string;
  // the pill's color classes, like "bg-[var(--ui-pill)]"
  className?: string;
};

// a pill that slides between tabs, the front edge moves first and the back edge catches up
export function GlidePill({ hostRef, activeKey, selector = '[aria-selected="true"], [aria-current="page"], [aria-pressed="true"]', className = "bg-[var(--ui-pill)]" }: GlidePillProps) {
  const pill = useRef<HTMLSpanElement>(null);
  // where it was last, so the next move knows which way it's going
  const last = useRef<Box | null>(null);
  // bumps once if the row wasn't ready on the first try
  const [retry, setRetry] = useState(0);

  // measures the active tab and slides the pill there
  useLayoutEffect(() => {
    const host = hostRef.current;
    const el = pill.current;
    // the pill sits inside its own row, so on the first commit the row's ref can land after this runs. try again next frame
    if (!host || !el) {
      const f = requestAnimationFrame(() => setRetry((n) => n + 1));
      return () => cancelAnimationFrame(f);
    }
    // the pill measures from the host, so the host has to be the positioned parent
    if (getComputedStyle(host).position === "static") host.style.position = "relative";
    host.classList.add("glide-host");

    // puts the pill on the active tab, animating from the last spot when there is one
    const place = (animated: boolean) => {
      const active = host.querySelector<HTMLElement>(selector);
      if (!active) {
        el.style.opacity = "0";
        last.current = null;
        return;
      }
      // offset and size of the tab inside the host, scrolling rows included
      const box: Box = { left: active.offsetLeft, top: active.offsetTop, width: active.offsetWidth, height: active.offsetHeight };
      const from = last.current;
      last.current = box;
      el.style.opacity = "1";
      el.style.left = `${box.left}px`;
      el.style.top = `${box.top}px`;
      el.style.width = `${box.width}px`;
      el.style.height = `${box.height}px`;
      if (!animated || !from || prefersReducedMotion()) return;
      if (from.left === box.left && from.width === box.width && from.top === box.top) return;
      animate(el, glideFrames(from, box), { duration: 450, easing: "linear" });
    };

    place(true);

    // tab sizes change with fonts and screen size, the pill follows without animating
    const ro = typeof ResizeObserver === "function" ? new ResizeObserver(() => place(false)) : null;
    ro?.observe(host);
    // the tabs themselves too, a font loading changes their width without resizing the row
    host.querySelectorAll(":scope > :not(.glide-pill)").forEach((tab) => ro?.observe(tab));
    return () => ro?.disconnect();
  }, [hostRef, activeKey, selector, retry]);

  // sits behind the tabs, see .glide-pill in motion.css
  return <span ref={pill} aria-hidden="true" className={`glide-pill ${className}`} style={{ opacity: 0 }} />;
}
