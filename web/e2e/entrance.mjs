// checks the entrance in a real chrome: plays once, lands on the page, skips, stays out of the way
// usage: node e2e/entrance.mjs http://localhost:4173/
import { chromium } from 'playwright-core'

const base = process.argv[2] || 'http://localhost:4173/'
const problems = []
const check = (ok, what) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${what}`)
  if (!ok) problems.push(what)
}
const browser = await chromium.launch({ channel: 'chrome', headless: true })
const layer = '.entrance'
const ready = '[data-entrance-target]'

async function visit(options, run) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, ...options })
  const page = await context.newPage()
  page.big = []
  page.on('request', (r) => /\.onnx|\.wasm/.test(r.url()) && page.big.push(r.url()))
  page.on('pageerror', (e) => problems.push(e.message))
  await run(page)
  await context.close()
}

const phone = { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true }
const sideways = { viewport: { width: 844, height: 390 }, hasTouch: true, isMobile: true }
for (const [name, options] of [['desktop', {}], ['phone', phone], ['phone on its side', sideways]]) {
  await visit(options, async (page) => {
    await page.goto(base)
    await page.waitForSelector(layer, { state: 'attached' })
    const start = Date.now()
    const focus = await page.evaluate(() => document.activeElement?.closest('.entrance') === null)
    await page.waitForSelector(layer, { state: 'detached' })
    check(Date.now() - start < 2900, `${name}: plays and is gone after ${Date.now() - start} ms`)
    check(focus, `${name}: focus stays on the page`)
    check(await page.locator(ready).inputValue() === 'Chocolate Chip Cookies', `${name}: the title is in the box`)
    check(!(await page.evaluate(() => document.documentElement.hasAttribute('data-entering') || document.documentElement.scrollWidth > innerWidth)), `${name}: nothing left behind, no sideways scroll`)
    check(page.big.length === 0, `${name}: no model download`)
    await page.reload()
    await page.waitForSelector(ready)
    check((await page.locator(layer).count()) === 0, `${name}: a refresh does not play it again`)
  })
}

// each way out, half a second in
const ways = {
  key: (page) => page.keyboard.press('Tab'),
  click: (page) => page.mouse.click(300, 594),
  scroll: (page) => page.mouse.wheel(0, 200),
}
for (const [name, act] of Object.entries(ways)) {
  await visit({}, async (page) => {
    await page.goto(base)
    await page.waitForSelector(layer, { state: 'attached' })
    await page.waitForSelector(ready)
    await page.waitForTimeout(300)
    await act(page)
    await page.waitForTimeout(250)
    check((await page.locator(layer).count()) === 0, `${name}: skips it`)
    if (name === 'key') check(await page.evaluate(() => document.activeElement !== document.body), 'key: tab still moved the focus')
    if (name === 'scroll') check((await page.evaluate(() => scrollY)) > 0, 'scroll: the page still scrolled')
    // the click was right where the generate button is
    if (name === 'click') {
      await page.waitForTimeout(500)
      check(page.big.length === 0, 'click: did not press the hidden button')
    }
  })
}

await visit({ reducedMotion: 'reduce' }, async (page) => {
  await page.goto(base)
  await page.waitForSelector(ready)
  check((await page.locator(layer).count()) === 0, 'reduced motion: none')
})
for (const deep of ['#/compare', '#/build', '?backend=wasm']) {
  await visit({}, async (page) => {
    await page.goto(base + deep)
    await page.waitForSelector('h1')
    check((await page.locator(layer).count()) === 0, `${deep}: straight to the page`)
  })
}

// how long until the button can be used, with and without it. seen marks it as already played
const times = { with: [], without: [] }
for (let i = 0; i < 14; i++) {
  const name = i % 2 ? 'with' : 'without'
  await visit({}, async (page) => {
    if (name === 'without') await page.addInitScript(() => sessionStorage.setItem('tinygpt-entrance', '1'))
    await page.goto(base)
    await page.waitForFunction(() => document.querySelector('form button[type=submit]:not(:disabled)'), null, { polling: 'raf' })
    times[name].push(await page.evaluate(() => performance.now()))
  })
}
const middle = (list) => Math.round([...list].sort((a, b) => a - b)[3])
console.log(`usable page, median of 7: ${middle(times.with)} ms with it, ${middle(times.without)} ms without`)

await browser.close()
if (problems.length) {
  console.error(problems.join('\n'))
  process.exit(1)
}
console.log('all good')
