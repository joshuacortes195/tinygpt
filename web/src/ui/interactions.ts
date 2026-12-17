// app wide touch feel: press pulse, toggle squash and magnetic buttons. installed once, works on every button without wiring

// what counts as a pressable thing. links get it by opting in with data-press
const PRESSABLE = 'button:not([data-press="off"]), [role="button"]:not([data-press="off"]), [data-press]:not([data-press="off"])';

// attributes that mean a toggle changed state
const TOGGLE_ATTRS = ["aria-pressed", "aria-checked", "aria-expanded"];

// true when the person asked for less motion
export function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches === true;
}

// true on a mouse or trackpad, magnetic buttons only make sense there
export function hasFinePointer(): boolean {
  return typeof window !== "undefined" && window.matchMedia?.("(hover: hover) and (pointer: fine)").matches === true;
}

// web animations are missing in some test setups and old browsers, every animation goes through this
export function animate(el: Element, frames: Keyframe[], options: KeyframeAnimationOptions): Animation | null {
  if (typeof (el as HTMLElement).animate !== "function") return null;
  return (el as HTMLElement).animate(frames, options);
}

// the element that was pressed last and when, the squash only plays for a toggle the person just pressed
// a weak ref, so a button that left the page can be cleaned up
let lastPressed: { el: WeakRef<Element>; at: number } | null = null;

// the running press animation per element, so a new press picks up from where the last one is
const pressAnims = new WeakMap<Element, Animation>();

// finds the pressable thing under an event, skips disabled ones
function pressableFrom(target: EventTarget | null): HTMLElement | null {
  if (!(target instanceof Element)) return null;
  const el = target.closest<HTMLElement>(PRESSABLE);
  if (!el || el.matches(":disabled, [aria-disabled='true']")) return null;
  // inline things like a verse in a paragraph can't scale, they have their own picked look
  if (getComputedStyle(el).display === "inline") return null;
  return el;
}

// presses the button in a little, quick so it feels instant
function pressIn(el: HTMLElement) {
  lastPressed = { el: new WeakRef(el), at: performance.now() };
  if (prefersReducedMotion()) return;
  pressAnims.get(el)?.cancel();
  const anim = animate(el, [{ scale: "1" }, { scale: "0.96" }], { duration: 110, easing: "cubic-bezier(0.23, 1, 0.32, 1)", fill: "forwards" });
  if (anim) pressAnims.set(el, anim);
}

// lets go: springs back with a small overshoot and sends a soft ring out from the edge
function pressOut(el: HTMLElement) {
  if (prefersReducedMotion()) return;
  const running = pressAnims.get(el);
  // starts from wherever the press got to
  const now = getComputedStyle(el).scale;
  const from = running && now && now !== "none" ? now : "0.96";
  running?.cancel();
  const back = animate(el, [{ scale: from }, { scale: "1" }], { duration: 380, easing: springEasing() });
  if (back) {
    pressAnims.set(el, back);
    back.onfinish = () => pressAnims.delete(el);
  }
  // the pulse ring, drawn with outline so it never needs extra elements
  animate(
    el,
    [
      { outline: "2px solid color-mix(in srgb, currentColor 40%, transparent)", outlineOffset: "0px" },
      { outline: "2px solid transparent", outlineOffset: "7px" },
    ],
    { duration: 420, easing: "cubic-bezier(0.23, 1, 0.32, 1)" },
  );
}

// the spring curve as a string, read from the css variable so there is one source
let cachedSpring: string | null = null;
function springEasing(): string {
  if (cachedSpring) return cachedSpring;
  const fromCss = getComputedStyle(document.documentElement).getPropertyValue("--spring").trim();
  // linear() needs a recent browser, fall back to an ease out
  cachedSpring = fromCss && CSS.supports?.("transition-timing-function", fromCss) ? fromCss : "cubic-bezier(0.23, 1, 0.32, 1)";
  return cachedSpring;
}

// a toggle flipped: squash flat and wide, then spring back
function squash(el: Element) {
  if (prefersReducedMotion()) return;
  if (getComputedStyle(el).display === "inline") return;
  animate(
    el,
    [
      { scale: "1 1" },
      { scale: "1.08 0.88", offset: 0.3 },
      { scale: "0.97 1.04", offset: 0.6 },
      { scale: "1 1" },
    ],
    { duration: 420, easing: "ease-out" },
  );
}

// magnetic pull toward the pointer, mouse only, the button leans a bit toward the cursor
function magnetMove(el: HTMLElement, e: PointerEvent) {
  const box = el.getBoundingClientRect();
  // how far the pointer is from the middle, scaled down so it's a lean not a follow
  const strength = Number(el.dataset.magnetic) || 0.22;
  const dx = (e.clientX - (box.left + box.width / 2)) * strength;
  const dy = (e.clientY - (box.top + box.height / 2)) * strength;
  // capped so big buttons don't wander off
  const cap = 6;
  el.style.translate = `${Math.max(-cap, Math.min(cap, dx))}px ${Math.max(-cap, Math.min(cap, dy))}px`;
  el.style.transition = "translate 120ms cubic-bezier(0.23, 1, 0.32, 1)";
}

// pointer left: settle back into place with the spring
function magnetRelease(el: HTMLElement) {
  el.style.transition = `translate 520ms ${springEasing()}`;
  el.style.translate = "";
}

// keeps the installed listeners so tests and hot reload can take them off again
let uninstall: (() => void) | null = null;

// turns the whole kit on for the page, call once from main
export function installInteractions(root: Document = document): () => void {
  if (uninstall) return uninstall;

  // press in on pointer down
  const onDown = (e: PointerEvent) => {
    if (e.button !== 0) return;
    const el = pressableFrom(e.target);
    if (!el) return;
    pressIn(el);
    // let go anywhere, even off the button, springs it back
    const up = () => {
      pressOut(el);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  };

  // space and enter press the same way as a tap
  const onKeyDown = (e: KeyboardEvent) => {
    if (e.repeat || (e.key !== " " && e.key !== "Enter")) return;
    const el = pressableFrom(e.target);
    if (el) pressIn(el);
  };
  const onKeyUp = (e: KeyboardEvent) => {
    if (e.key !== " " && e.key !== "Enter") return;
    const el = pressableFrom(e.target);
    if (el) pressOut(el);
  };

  // magnetic buttons, only buttons that opt in with data-magnetic, only with a mouse
  let magnet: HTMLElement | null = null;
  const onMove = (e: PointerEvent) => {
    if (e.pointerType !== "mouse" || prefersReducedMotion() || !hasFinePointer()) return;
    const el = e.target instanceof Element ? e.target.closest<HTMLElement>("[data-magnetic]") : null;
    if (magnet && magnet !== el) magnetRelease(magnet);
    magnet = el;
    if (el) magnetMove(el, e);
  };
  const onLeaveWindow = () => {
    if (magnet) magnetRelease(magnet);
    magnet = null;
  };

  // watches toggles flip, the one just pressed gets squashed
  const observer =
    typeof MutationObserver === "function"
      ? new MutationObserver((records) => {
          const now = performance.now();
          for (const r of records) {
            const el = r.target as Element;
            if (r.oldValue === el.getAttribute(r.attributeName ?? "")) continue;
            // tabs glide instead of squashing
            if (el.getAttribute("role") === "tab") continue;
            const pressed = lastPressed && now - lastPressed.at < 800 ? lastPressed.el.deref() : undefined;
            const pressedIt = pressed && (pressed === el || pressed.contains(el));
            if (pressedIt) squash(el);
          }
        })
      : null;
  observer?.observe(root.documentElement, { subtree: true, attributes: true, attributeFilter: TOGGLE_ATTRS, attributeOldValue: true });

  root.addEventListener("pointerdown", onDown, { passive: true });
  root.addEventListener("keydown", onKeyDown);
  root.addEventListener("keyup", onKeyUp);
  root.addEventListener("pointermove", onMove, { passive: true });
  root.documentElement.addEventListener("pointerleave", onLeaveWindow);

  uninstall = () => {
    root.removeEventListener("pointerdown", onDown);
    root.removeEventListener("keydown", onKeyDown);
    root.removeEventListener("keyup", onKeyUp);
    root.removeEventListener("pointermove", onMove);
    root.documentElement.removeEventListener("pointerleave", onLeaveWindow);
    observer?.disconnect();
    uninstall = null;
  };
  return uninstall;
}
