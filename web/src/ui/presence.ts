import { useEffect, useLayoutEffect, useState, type RefObject } from "react";

// no animation support (old browsers, tests), so exits finish straight away
const canAnimate = () => typeof document !== "undefined" && typeof document.body?.animate === "function";

// keeps something on screen long enough to play its exit, then takes it off
export function usePresence(open: boolean, exitMs = 200): { mounted: boolean; leaving: boolean } {
  // true while it should be in the page, including the exit
  const [mounted, setMounted] = useState(open);
  // the open value we last saw, a change starts an enter or an exit
  const [seen, setSeen] = useState(open);

  // opening mounts right away
  if (open !== seen) {
    setSeen(open);
    if (open) setMounted(true);
    else if (!canAnimate()) setMounted(false);
  }

  // closing waits for the exit animation, then unmounts
  useEffect(() => {
    if (open || !mounted) return;
    const t = window.setTimeout(() => setMounted(false), exitMs);
    return () => window.clearTimeout(t);
  }, [open, mounted, exitMs]);

  return { mounted, leaving: mounted && !open };
}

// points a popover's transform origin at the button that opened it, so it grows out of that button and shrinks back into it
export function useOriginFrom(trigger: RefObject<HTMLElement | null>, panel: RefObject<HTMLElement | null>, mounted: boolean) {
  useLayoutEffect(() => {
    const t = trigger.current;
    const p = panel.current;
    if (!mounted || !t || !p) return;
    const tb = t.getBoundingClientRect();
    // the pop in starts scaled down around its middle, so the middle is right but the size isn't. rebuild the real box from the middle and the layout size
    const scaled = p.getBoundingClientRect();
    const cx = scaled.left + scaled.width / 2;
    const cy = scaled.top + scaled.height / 2;
    const pb = { left: cx - p.offsetWidth / 2, top: cy - p.offsetHeight / 2 };
    // the button's middle, measured from the panel's top left corner
    const x = tb.left + tb.width / 2 - pb.left;
    const y = tb.top + tb.height / 2 - pb.top;
    // the panel is a dom node we own, setting its origin is the point of this hook
    // eslint-disable-next-line react-hooks/immutability
    p.style.transformOrigin = `${Math.round(x)}px ${Math.round(y)}px`;
  }, [trigger, panel, mounted]);
}
