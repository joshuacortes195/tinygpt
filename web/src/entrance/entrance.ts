import './entrance.css'
import { STEPS, TITLE } from './words'

// the way in: you're inside the model while it writes the title of a recipe. its real guesses float past,
// one gets picked and drops into the line, and the finished line lands in the dish box of the page

const SEEN = 'tinygpt-entrance'
// when each word is picked, when the line leaves for the page, and when it's all over, in ms
// the page starts showing the moment the last word is picked, so there is never an empty screen
const PICKS = [420, 960, 1480]
const LAND = 1600
const END = 2180
// whatever happens, it's gone by now
const LIMIT = 2800
// how far apart the three groups of guesses are, and how strong the depth is (same as the css)
const GAP = 900
const PERSPECTIVE = 800
const PUSH = 'cubic-bezier(0.6, 0, 0.2, 1)'
// where the last push of the camera ends
const DRIFT = 1940
const SETTLE = 'cubic-bezier(0.23, 1, 0.32, 1)'

// how far into a push, in time, the camera has covered this much of the way (the curve above, backwards)
function timeFor(distance: number): number {
  for (let u = 0; u < 1; u += 0.02) {
    if (3 * (1 - u) * u * u + u ** 3 >= distance) return 1.8 * (1 - u) ** 2 * u + 0.6 * (1 - u) * u * u + u ** 3
  }
  return 1
}

// only for a fresh visit to the front page. links to something specific, refreshes and reduced motion go straight in
export function shouldPlay(): boolean {
  try {
    const { hash, search } = window.location
    if (search || !['', '#', '#/'].includes(hash)) return false
    if (document.visibilityState === 'hidden') return false
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return false
    if (typeof document.body.animate !== 'function') return false
    if (sessionStorage.getItem(SEEN)) return false
    sessionStorage.setItem(SEEN, '1')
    return true
  } catch {
    // no storage means no way to know if it already played, so don't
    return false
  }
}

function el(className: string, parent: HTMLElement, text = '', tag = 'div'): HTMLElement {
  const node = document.createElement(tag)
  node.className = className
  node.textContent = text
  parent.append(node)
  return node
}

// starts the entrance on top of the page, and hands back a way to end it early
// the page loads underneath the whole time and never waits for this
export function playEntrance(): () => void {
  const root = document.documentElement
  const layer = document.createElement('div')
  layer.className = 'entrance'
  // screen readers and the keyboard go straight to the page
  // not inert, that would let taps fall through to the buttons it covers
  layer.setAttribute('aria-hidden', 'true')
  const timers: number[] = []
  let frame = 0
  let over = false

  // takes everything back out: layer, timers and listeners
  const cleanUp = () => {
    timers.forEach(clearTimeout)
    cancelAnimationFrame(frame)
    layer.remove()
    root.removeAttribute('data-entering')
  }

  // ends it now with a very short fade
  const skip = () => {
    if (over) return
    over = true
    stopListening()
    timers.forEach(clearTimeout)
    cancelAnimationFrame(frame)
    root.removeAttribute('data-entering')
    layer.style.pointerEvents = 'none'
    layer.animate({ opacity: [1, 0] }, { duration: 120, fill: 'forwards' })
    timers.push(window.setTimeout(cleanUp, 120))
  }

  // a tap while the page is still covered must not press the button hidden under it
  const onPointer = (event: Event) => {
    if (layer.contains(event.target as Node)) {
      const swallow = (click: Event) => {
        click.preventDefault()
        click.stopPropagation()
        done()
      }
      const done = () => {
        window.removeEventListener('click', swallow, true)
        clearTimeout(timer)
      }
      const timer = window.setTimeout(done, 400)
      window.addEventListener('click', swallow, true)
    }
    skip()
  }
  // only the page itself counts, not the little nav row settling into place
  const onScroll = (event: Event) => event.target === document && skip()
  // phones change height when the address bar moves, that's no reason to stop. turning the phone is
  const width = window.innerWidth
  const onResize = () => window.innerWidth !== width && skip()
  const onHide = () => document.visibilityState === 'hidden' && skip()
  // keys and scrolling still reach the page, they just end this too
  const events: [string, (event: Event) => void][] = [
    ['pointerdown', onPointer],
    ['keydown', skip],
    ['wheel', skip],
    ['touchmove', skip],
    ['scroll', onScroll],
    ['hashchange', skip],
    ['resize', onResize],
  ]
  const stopListening = () => {
    events.forEach(([name, run]) => window.removeEventListener(name, run, true))
    document.removeEventListener('visibilitychange', onHide)
  }

  try {
    build()
    events.forEach(([name, run]) => window.addEventListener(name, run, { capture: true, passive: true }))
    document.addEventListener('visibilitychange', onHide)
    timers.push(window.setTimeout(finish, LIMIT))
    watchFrames()
  } catch {
    // a broken entrance is no entrance
    finish()
  }
  return skip

  function finish() {
    over = true
    stopListening()
    cleanUp()
  }

  function build() {
    const height = window.innerHeight
    // phones in either direction get smaller words
    const small = Math.min(width, height) < 600

    const paper = el('entrance-paper', layer)
    const room = el('entrance-room', layer)
    const world = el('entrance-world', room)
    const note = el('entrance-note', layer, 'The model’s real guesses for what comes next')
    const line = el('entrance-line', layer)
    line.style.fontSize = `${small ? 28 : 46}px`
    const words = STEPS.map((step, i) => el('', line, (i ? ' ' : '') + step.pick, 'span'))
    root.setAttribute('data-entering', '')
    document.body.append(layer)
    // centered with real pixels, so the trip to the page starts from a known spot
    line.style.marginLeft = `${-line.offsetWidth / 2}px`
    line.style.marginTop = `${-line.offsetHeight / 2}px`

    note.animate({ opacity: [0.4, 1, 1, 0], offset: [0, 0.12, 0.88, 1] }, { duration: PICKS[2], fill: 'both' })

    // the camera rests at each group and pushes on to the next one after a pick
    const stops = [{ at: 0, z: -140 }, { at: PICKS[0], z: 0 }]
    PICKS.forEach((at, i) => {
      if (i) stops.push({ at, z: i * GAP })
    })
    stops.push({ at: DRIFT, z: STEPS.length * GAP })
    world.animate(
      stops.map((s) => ({ transform: `translateZ(${s.z}px)`, offset: s.at / (DRIFT), easing: s.at ? PUSH : 'ease-out' })),
      { duration: DRIFT, fill: 'both' },
    )

    // each group is only made shortly before it's seen, so the page underneath gets the machine first
    const made = [0, 240, 700]
    const picked: { node: HTMLElement; x: number; y: number; z: number }[] = []
    const makeGroup = (i: number) => {
      const step = STEPS[i]
      // the space each guess takes up, so none of them sit on top of each other
      const taken: { x: number; y: number; w: number; h: number }[] = []
      step.guesses.forEach(([text, chance], n) => {
        const node = el('entrance-guess', world)
        const word = el('', node, text, 'span')
        el('', node, `${(chance * 100).toFixed(1)}%`, 'small')
        const size = small ? 12 + 62 * Math.sqrt(chance) : 20 + 135 * Math.sqrt(chance)
        word.style.fontSize = `${size}px`

        // spread around the line on a spiral, some near and some far. a taken spot moves it along
        const z = ((n * 37) % 11) * -34 + 130
        const depth = PERSPECTIVE / (PERSPECTIVE - z)
        const box = { x: 0, y: 0, w: (text.length * size * 0.6 + 14) * depth, h: (size * 1.2 + 26) * depth }
        const clear = small ? 40 : 62
        let free = false
        for (let turn = 0; turn < 60 && !free; turn++) {
          const angle = n * 2.4 + i * 1.3 + 0.7 + turn * 0.35
          // first its own spot, then anywhere it fits
          const own = 0.5 + 0.5 * Math.sqrt((n + 0.5) / step.guesses.length)
          const reach = turn < 6 ? own : 0.4 + ((own + turn * 0.37) % 0.6)
          box.x = Math.cos(angle) * reach * (width / 2 - box.w / 2 - 8)
          // the caption keeps the strip at the bottom
          const up = Math.sin(angle)
          box.y = up * reach * (height * (up < 0 ? 0.44 : 0.37) - box.h / 2)
          // the middle stays free for the line itself
          free = Math.abs(box.y) > clear + box.h / 2 && taken.every((o) => Math.abs(o.x - box.x) > (o.w + box.w) / 2 || Math.abs(o.y - box.y) > (o.h + box.h) / 2)
        }
        // a full screen, so the least likely ones stay out
        if (!free && text !== step.pick) return node.remove()
        taken.push(box)
        const x = box.x / depth
        const y = box.y / depth
        node.style.transform = `translate3d(${x}px, ${y}px, ${z - i * GAP}px) translate(-50%, -50%)`

        // faint while it's far off, clear when you reach it, gone before you fly through it
        const clarity = 0.6 + (z + 210) / 850
        const near = i ? PICKS[i - 1] : 0
        const clearAt = i ? near + (PICKS[i] - near) * 0.72 : 220
        // the push carries it outwards, so it has to be gone before it touches an edge or the caption
        const room = Math.min(width / 2 / (Math.abs(x) + box.w / depth / 2), (height * (y < 0 ? 0.46 : 0.4)) / (Math.abs(y) + box.h / depth / 2))
        const way = (PERSPECTIVE - z - PERSPECTIVE / room) / GAP
        const gone = PICKS[i] + Math.min(i === 2 ? 170 : 260, Math.max(40, timeFor(way) * ((PICKS[i + 1] ?? DRIFT) - PICKS[i])))
        const from = made[i]
        const total = gone - from
        // the first group is already half there when the page opens
        const start = i ? 0 : clarity * 0.45
        node.animate(
          { opacity: [start, i ? 0.14 : start, clarity, clarity, 0], offset: [0, (Math.max(near, from) - from) / total, (clearAt - from) / total, (PICKS[i] - from) / total, 1] },
          { duration: total, fill: 'both' },
        )
        if (text === step.pick) picked[i] = { node, x, y, z }
      })
    }
    makeGroup(0)
    timers.push(window.setTimeout(makeGroup, made[1], 1), window.setTimeout(makeGroup, made[2], 2))

    // each pick lights up first, then drops from where it floats into its place in the line
    PICKS.forEach((at, i) => {
      timers.push(
        window.setTimeout(() => picked[i].node.classList.add('is-pick'), at - 170),
        window.setTimeout(() => {
          const { node, x, y, z } = picked[i]
          const depth = PERSPECTIVE / (PERSPECTIVE - z)
          const slot = words[i].getBoundingClientRect()
          const size = parseFloat((node.firstChild as HTMLElement).style.fontSize) * depth
          const scale = size / parseFloat(line.style.fontSize)
          const left = width / 2 + x * depth - (slot.width * scale) / 2 - slot.left
          const top = height * 0.46 + y * depth - (slot.height * scale) / 2 - slot.top
          node.getAnimations().forEach((a) => a.cancel())
          words[i].animate(
            [
              { transform: `translate(${left}px, ${top}px) scale(${scale})`, color: 'var(--accent)', opacity: 1 },
              { transform: 'none', color: 'var(--text)', opacity: 1 },
            ],
            { duration: 300, easing: SETTLE, fill: 'both' },
          )
        }, at),
      )
    })

    timers.push(window.setTimeout(() => reveal(paper), PICKS[2]), window.setTimeout(() => land(line), LAND), window.setTimeout(finish, END))
  }

  // the page comes through while the last word is still dropping
  function reveal(paper: HTMLElement) {
    // it can be seen now, so taps belong to it
    layer.style.pointerEvents = 'none'
    paper.animate({ opacity: [1, 0] }, { duration: 480, easing: 'ease-out', fill: 'both' })
  }

  // the line shrinks into the dish box, the last frame is the page itself
  function land(line: HTMLElement) {
    const timing = { duration: END - LAND, easing: PUSH, fill: 'both' as const }
    const box = document.querySelector<HTMLTextAreaElement>('[data-entrance-target]')
    const place = box?.getBoundingClientRect()
    // no box yet, or it holds something else: the line just leaves with the paper
    if (!box || !place || box.value !== TITLE || place.top > window.innerHeight || !place.width) {
      root.removeAttribute('data-entering')
      line.animate({ opacity: [1, 0] }, { ...timing, duration: 200 })
      return
    }
    const style = getComputedStyle(box)
    const start = line.getBoundingClientRect()
    const scale = parseFloat(style.fontSize) / parseFloat(line.style.fontSize)
    const left = place.left + parseFloat(style.borderLeftWidth) + parseFloat(style.paddingLeft) - start.left
    const top = place.top + parseFloat(style.borderTopWidth) + parseFloat(style.paddingTop) - start.top
    line.animate({ transform: ['none', `translate(${left}px, ${top}px) scale(${scale})`] }, timing)
  }

  // a machine that can't keep up gets the page instead of a slideshow
  function watchFrames() {
    let last = performance.now()
    let slow = 0
    const tick = (now: number) => {
      slow = now - last > 90 ? slow + 1 : Math.max(0, slow - 0.25)
      last = now
      if (slow >= 4) return skip()
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
  }
}
