import { createHash } from 'node:crypto'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import { fetchModelFile, isSaved, MissingFileError } from './download'
import type { ModelFile } from './types'

const sha = (text: string) => createHash('sha256').update(text).digest('hex')
const urls = ['https://x.test/m.part0', 'https://x.test/m.part1']
const file: ModelFile = { parts: ['m.part0', 'm.part1'], bytes: 10, sha256: sha('helloworld') }

// a small stand-in for the browser's cache storage
let saved: Map<string, ArrayBuffer>
// what the fake server has
let server: Record<string, string>
let fetched: string[]

beforeEach(() => {
  saved = new Map()
  fetched = []
  server = { [urls[0]]: 'hello', [urls[1]]: 'world' }
  vi.stubGlobal('caches', {
    open: async () => ({
      match: async (key: string) => (saved.has(key) ? new Response(saved.get(key)!.slice(0)) : undefined),
      put: async (key: string, res: Response) => void saved.set(key, await res.arrayBuffer()),
      delete: async (key: string | Request) => saved.delete(typeof key === 'string' ? key : key.url),
      keys: async () => [...saved.keys()].map((url) => ({ url })),
    }),
  })
  vi.stubGlobal('fetch', async (url: string) => {
    fetched.push(url)
    return url in server ? new Response(server[url]) : new Response('', { status: 404 })
  })
  // jsdom's blob can't be read by node's response, so use node's own
  vi.stubGlobal('Blob', globalThis.process.getBuiltinModule('node:buffer').Blob)
})
afterEach(() => vi.unstubAllGlobals())

const text = (bytes: Uint8Array) => new TextDecoder().decode(bytes)

describe('fetchModelFile', () => {
  it('joins the parts, reports progress and only downloads once', async () => {
    const progress: number[] = []
    expect(await isSaved(urls, file)).toBe(false)
    expect(text(await fetchModelFile(urls, file, (loaded) => progress.push(loaded)))).toBe('helloworld')
    expect(progress).toEqual([5, 10])
    expect(await isSaved(urls, file)).toBe(true)
    expect(text(await fetchModelFile(urls, file))).toBe('helloworld')
    expect(fetched).toEqual(urls)
  })

  it('picks up after the parts that already made it', async () => {
    delete server[urls[1]]
    await expect(fetchModelFile(urls, file)).rejects.toBeInstanceOf(MissingFileError)
    server[urls[1]] = 'world'
    expect(text(await fetchModelFile(urls, file))).toBe('helloworld')
    expect(fetched).toEqual([urls[0], urls[1], urls[1]])
  })

  it('refuses a damaged file and does not keep it', async () => {
    server[urls[1]] = 'w0rld'
    await expect(fetchModelFile(urls, file)).rejects.toThrow('one piece')
    expect(saved.size).toBe(0)
  })

  it('downloads again when the file changed, and drops the old copy', async () => {
    await fetchModelFile(urls, file)
    server[urls[1]] = 'there'
    const next = { ...file, sha256: sha('hellothere') }
    expect(await isSaved(urls, next)).toBe(false)
    expect(text(await fetchModelFile(urls, next))).toBe('hellothere')
    expect(saved.size).toBe(2)
  })

  it('works without cache storage', async () => {
    vi.stubGlobal('caches', undefined)
    expect(text(await fetchModelFile(urls, file))).toBe('helloworld')
    expect(await isSaved(urls, file)).toBe(false)
  })
})
