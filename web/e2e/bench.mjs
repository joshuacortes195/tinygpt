// compares the model with and without the kv cache in a real chrome
// usage: npm run bench -- speed webgpu recipes 5     (or: speed wasm, parity webgpu, parity wasm)
import os from 'node:os'
import { chromium } from 'playwright-core'
import { createServer } from 'vite'

const [mode = 'speed', backend = 'webgpu', model = 'recipes', runs = '5'] = process.argv.slice(2)
const load = () => os.loadavg()[0].toFixed(1)

// its own little server, so nothing has to be running already
// the runtime is prepared up front, or vite finds it late and reloads the page in the middle of a run
const server = await createServer({ optimizeDeps: { include: ['onnxruntime-web/webgpu'] }, server: { port: 5199, host: '127.0.0.1' }, logLevel: 'error' })
await server.listen()
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu'] })
const page = await browser.newPage()
page.on('pageerror', (e) => console.error(e.message))
await page.goto('http://127.0.0.1:5199/e2e/bench.html')
await page.waitForFunction(() => window.ready, null, { timeout: 120000 })

const open = (name, options) =>
  page.evaluate(([m, n, o]) => window.openModel(m, n, o), [model, name, { forceBackend: backend, ...options }])
const encode = (dish) => page.evaluate((text) => window.encode(text), `${dish}\n\nIngredients:\n`)

// middle value and the spread around it
const sorted = (list) => [...list].sort((a, b) => a - b)
const median = (list) => sorted(list)[Math.floor(list.length / 2)]
const sum = (list) => list.reduce((a, b) => a + b, 0)

async function speed() {
  console.log('old', await open('old', { noCache: true }), 'new', await open('new', {}))
  const size = await page.evaluate(() => window.blockSize())
  const prompt = await encode('Chocolate Chip Cookies')
  // both sides write the exact same text, 8 tokens past the full window
  const steps = size + 8 - prompt.length
  const { ids } = await page.evaluate(([p, n]) => window.write('new', p, n), [prompt, steps])
  await page.evaluate((p) => window.write('old', p, 5), prompt)

  // the parts of a run worth looking at, as [first, last] text length
  const parts = {
    [`short text (${prompt.length} to 48 tokens)`]: [prompt.length, 48],
    [`long text (208 to 248 tokens)`]: [208, 248],
    [`whole recipe (200 new tokens)`]: [prompt.length, prompt.length + 200],
    [`past the window (over ${size} tokens)`]: [size + 1, size + 9],
  }
  const speeds = {}
  for (let run = 0; run < Number(runs); run++) {
    // take turns, and swap who goes first, so background noise hits both the same
    for (const name of run % 2 ? ['new', 'old'] : ['old', 'new']) {
      const before = load()
      const { ms } = await page.evaluate(([n, p, s, f]) => window.write(n, p, s, f), [name, prompt, steps, ids])
      for (const [part, [from, to]] of Object.entries(parts)) {
        const slice = ms.slice(from - prompt.length, to - prompt.length)
        ;((speeds[part] ??= { old: [], new: [] })[name]).push((slice.length * 1000) / sum(slice))
      }
      console.log(`run ${run + 1} ${name}: ${(sum(ms) / 1000).toFixed(1)}s, load ${before} to ${load()}`)
    }
  }
  const show = (list) => `${median(list).toFixed(1)} (${sorted(list)[0].toFixed(1)} to ${sorted(list).at(-1).toFixed(1)})`
  console.log(`\n${model} on ${backend}, tokens/sec, median and range of ${runs} runs`)
  for (const [part, s] of Object.entries(speeds)) {
    console.log(`${part}: old ${show(s.old)}, new ${show(s.new)}, ${(median(s.new) / median(s.old)).toFixed(2)}x`)
  }
}

async function parity() {
  // int8 rounds differently in the old file, so there the new file is checked against itself without its cache
  const fresh = backend === 'wasm'
  console.log('new', await open('new', {}))
  console.log('other', await open('other', fresh ? {} : { noCache: true }))
  const size = await page.evaluate(() => window.blockSize())
  const total = { same: 0, steps: 0, gap: 0 }
  for (const dish of ['Chocolate Chip Cookies', 'Chicken Noodle Soup', 'Beef Stew', 'Pizza'].slice(0, Number(runs))) {
    const prompt = await encode(dish)
    const r = await page.evaluate((a) => window.compare(...a), ['new', 'other', prompt, size + 16 - prompt.length, fresh])
    console.log(`${dish}: same token ${r.same} of ${r.steps}, largest score difference ${r.gap.toExponential(2)}`)
    total.same += r.same
    total.steps += r.steps
    total.gap = Math.max(total.gap, r.gap)
  }
  const ids = Array.from({ length: Math.min(size, 200) }, (_, i) => (i * 37) % 4000)
  const attention = await page.evaluate((a) => window.compareAttention(...a), ['new', 'other', ids])
  console.log(`\n${model} on ${backend}: same token ${total.same} of ${total.steps}, largest score difference ${total.gap.toExponential(2)}, largest attention difference ${attention.toExponential(2)}`)
  // full precision has to match every time. int8 can land on the other side of a rounding once in a long while
  if (total.same / total.steps < (fresh ? 0.995 : 1)) process.exitCode = 1
}

try {
  await (mode === 'parity' ? parity() : speed())
} finally {
  await browser.close()
  await server.close()
}
