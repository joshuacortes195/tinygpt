import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it, vi } from 'vitest'
import { loadSavedRun, unpackAttention } from './saved'
import type { Manifest } from './types'

const publicFolder = resolve(__dirname, '../../public')
const manifest: Manifest = JSON.parse(readFileSync(resolve(publicFolder, 'models/manifest.json'), 'utf-8'))
const tokenizer = readFileSync(resolve(__dirname, '../../../shared/fixtures/tokenizer.json'), 'utf-8')

describe('unpackAttention', () => {
  it('puts the lower triangle back with rows that add up to 1', () => {
    // one layer, one head, two tokens
    const a = unpackAttention(Uint8Array.from([255, 255, 85]), 1, 1, 2)
    expect(Array.from(a.data)).toEqual([1, 0, 0.75, 0.25])
  })

  it('refuses a file of the wrong size', () => {
    expect(() => unpackAttention(new Uint8Array(4), 1, 1, 2)).toThrow('wrong size')
  })
})

describe('loadSavedRun', () => {
  it('is empty for a model without an example', async () => {
    expect(await loadSavedRun({ id: 'x', name: 'x', description: '', path: 'x' })).toBeNull()
  })

  // every example the site ships has to work in all four views
  it.each(manifest.models)('$id opens with a complete example', async (entry) => {
    const saved = resolve(publicFolder, entry.saved_run!)
    expect(existsSync(saved)).toBe(true)
    const requests: string[] = []
    vi.stubGlobal('fetch', async (url: string) => {
      requests.push(url)
      if (url.endsWith('config.json')) return new Response(JSON.stringify({ block_size: 256 }))
      if (url.endsWith('tokenizer.json')) return new Response(tokenizer)
      return new Response(readFileSync(resolve(publicFolder, 'saved', url.split('/').at(-1)!)))
    })

    const run = (await loadSavedRun(entry))!
    const written = run.tokens.filter((t) => !t.fromPrompt)
    expect(written.length).toBeGreaterThan(20)
    for (const t of written) {
      expect(t.top).toHaveLength(10)
      expect(t.top!.every((c, i) => i === 0 || c.prob <= t.top![i - 1].prob)).toBe(true)
    }
    // the attention file is big, so it waits until someone asks
    expect(requests.some((url) => url.endsWith('.bin'))).toBe(false)
    const attention = await run.model.generator.attention!(run.tokens.map((t) => t.id))
    expect(attention.size).toBe(run.tokens.length)
    vi.unstubAllGlobals()
  })
})
