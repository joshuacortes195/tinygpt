// records the example the site opens with: a real run with the site's own prompt and settings
// usage: node e2e/save-example.mjs recipes "Chocolate Chip Cookies"
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { chromium } from 'playwright-core'
import { createServer } from 'vite'

const [model, dish = 'Chocolate Chip Cookies'] = process.argv.slice(2)
const manifestPath = new URL('../public/models/manifest.json', import.meta.url)
const manifest = JSON.parse(readFileSync(manifestPath, 'utf-8'))
const entry = manifest.models.find((m) => m.id === model)
if (!entry) throw new Error(`${model} is not in manifest.json`)

// the runtime is prepared up front, or vite finds it late and reloads the page in the middle of a run
const server = await createServer({ optimizeDeps: { include: ['onnxruntime-web/webgpu'] }, server: { port: 5198, host: '127.0.0.1' }, logLevel: 'error' })
await server.listen()
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu'] })
try {
  const page = await browser.newPage()
  await page.goto('http://127.0.0.1:5198/e2e/bench.html')
  await page.waitForFunction(() => window.ready, null, { timeout: 120000 })
  console.log(await page.evaluate((m) => window.openModel(m, 'new', {}), model))
  const run = await page.evaluate(([e, d]) => window.record('new', e, d), [entry, dish])

  // the text and guesses in one small file, the attention maps in another that only loads with its tab
  const folder = new URL('../public/saved/', import.meta.url)
  mkdirSync(folder, { recursive: true })
  const attention = { file: `${model}-attention.bin`, layers: run.layers, heads: run.heads }
  writeFileSync(new URL(`${model}.json`, folder), JSON.stringify({ prompt: run.prompt, tokens: run.tokens, attention }))
  writeFileSync(new URL(attention.file, folder), Uint8Array.from(run.bytes))
  entry.saved_run = `saved/${model}.json`
  writeFileSync(manifestPath, JSON.stringify(manifest, null, 2))
  console.log(`${run.text}\n\n${run.tokens.length} tokens, stopped: ${run.stopped}, attention ${run.bytes.length} bytes`)
} finally {
  await browser.close()
  await server.close()
}
