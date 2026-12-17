import { useEffect, useState, type ReactNode } from "react";

// no animation support (old browsers, tests): swap straight away, nothing waits on an animation end
const canAnimate = () => typeof document !== "undefined" && typeof document.body?.animate === "function";

// props for the cross fade swap
type IconSwapProps = {
  // changes whenever the shown thing should change, like "play" or "pause"
  swapKey: string;
  children: ReactNode;
  className?: string;
};

// one layer in the swap, the old ones stay a moment to blur out
type Layer = { key: string; node: ReactNode; out: boolean };

// swaps an icon or a short label with a blur cross fade instead of a hard cut
export function IconSwap({ swapKey, children, className = "" }: IconSwapProps) {
  // the layers on screen, newest last. the first render shows without animating
  const [layers, setLayers] = useState<Layer[]>([{ key: swapKey, node: children, out: false }]);
  // the key we last rendered, a change means a new layer goes on top
  const [shownKey, setShownKey] = useState(swapKey);
  // true after the first change, so the first icon doesn't animate in on load
  const [changed, setChanged] = useState(false);

  // a new key: the old layers start leaving and the new one comes in
  if (swapKey !== shownKey) {
    setShownKey(swapKey);
    setChanged(true);
    setLayers((cur) => [
      ...(canAnimate() ? cur.filter((l) => l.key !== swapKey).map((l) => ({ ...l, out: true })) : []),
      { key: swapKey, node: children, out: false },
    ]);
  }

  // backup cleanup in case an animation end never fires, like a hidden tab
  const leaving = layers.some((l) => l.out);
  useEffect(() => {
    if (!leaving) return;
    const t = window.setTimeout(() => setLayers((cur) => cur.filter((l) => !l.out)), 400);
    return () => window.clearTimeout(t);
  }, [leaving]);

  // the current layer always shows the newest children, so a label update without a key change still lands
  const shown = layers.map((l) => (l.key === swapKey && !l.out ? { ...l, node: children } : l));

  return (
    // all layers share one grid cell, see .icon-swap in motion.css
    <span className={`icon-swap ${className}`}>
      {shown.map((l) => (
        <span
          key={l.key}
          aria-hidden={l.out || undefined}
          className={l.out ? "swap-out" : changed ? "swap-in" : undefined}
          // a layer that finished leaving is dropped
          onAnimationEnd={l.out ? (e) => e.target === e.currentTarget && setLayers((cur) => cur.filter((x) => x.key !== l.key || !x.out)) : undefined}
        >
          {l.node}
        </span>
      ))}
    </span>
  );
}
