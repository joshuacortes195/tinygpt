// the plain math behind the kit, kept apart from the components so fast refresh stays happy

// how far the track can stretch past its end, in px
const MAX_STRETCH = 18;

// rubber band: pulls get harder the further you go, like ios scroll
export function rubberband(distance: number, limit = MAX_STRETCH): number {
  const sign = Math.sign(distance);
  const d = Math.abs(distance);
  return sign * limit * (1 - 1 / (d / (limit * 2.2) + 1));
}

// a rounded rectangle path piece, drawn the other way round so it cuts a hole
function hole(x: number, y: number, w: number, h: number, r: number): string {
  const rr = Math.min(r, w / 2, h / 2);
  return `M${x + rr} ${y}H${x + w - rr}A${rr} ${rr} 0 0 1 ${x + w} ${y + rr}V${y + h - rr}A${rr} ${rr} 0 0 1 ${x + w - rr} ${y + h}H${x + rr}A${rr} ${rr} 0 0 1 ${x} ${y + h - rr}V${y + rr}A${rr} ${rr} 0 0 1 ${x + rr} ${y}Z`;
}

// the clip path: the whole screen, minus one hole per line of the target
export function stagePath(rects: { left: number; top: number; width: number; height: number }[], vw: number, vh: number, pad = 4): string {
  const outer = `M0 0H${vw}V${vh}H0Z`;
  const cuts = rects
    .filter((r) => r.width > 0 && r.height > 0)
    .map((r) => hole(Math.round(r.left - pad), Math.round(r.top - pad / 2), Math.round(r.width + pad * 2), Math.round(r.height + pad), 8))
    .join("");
  return `path(evenodd, "${outer}${cuts}")`;
}

// where the pill sits, in px inside the host
export type Box = { left: number; top: number; width: number; height: number };

// the ease out curve, so the sampled keyframes feel like the rest of the kit
const easeOut = (t: number) => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);

// keyframes where the front edge gets there first and the back edge catches up
export function glideFrames(from: Box, to: Box, steps = 16): Keyframe[] {
  const total = 450;
  const lead = 240;
  const delay = 70;
  const trail = 380;
  const goingRight = to.left > from.left;
  // the edge in front, and the edge behind
  const fromFront = goingRight ? from.left + from.width : from.left;
  const toFront = goingRight ? to.left + to.width : to.left;
  const fromBack = goingRight ? from.left : from.left + from.width;
  const toBack = goingRight ? to.left : to.left + to.width;
  const frames: Keyframe[] = [];
  for (let i = 0; i <= steps; i++) {
    const ms = (i / steps) * total;
    const front = fromFront + (toFront - fromFront) * easeOut(ms / lead);
    const back = fromBack + (toBack - fromBack) * easeOut((ms - delay) / trail);
    const left = Math.min(front, back);
    const top = from.top + (to.top - from.top) * easeOut(ms / lead);
    const height = from.height + (to.height - from.height) * easeOut(ms / lead);
    frames.push({ offset: i / steps, left: `${left}px`, width: `${Math.abs(front - back)}px`, top: `${top}px`, height: `${height}px` });
  }
  return frames;
}
