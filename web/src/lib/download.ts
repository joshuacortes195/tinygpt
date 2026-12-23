import type { ModelFile } from './types'

// where downloaded models are kept between visits
const STORE = 'tinygpt-models'

// thrown when a file isn't on the server, so the caller knows an older file is worth a try
export class MissingFileError extends Error {}

// storage can be missing or blocked, like in private windows. then we just download again next time
async function openStore(): Promise<Cache | null> {
  try {
    return typeof caches === 'undefined' ? null : await caches.open(STORE)
  } catch {
    return null
  }
}

// the size and checksum are part of the key, so a new version of a file never gets mixed up with a saved one
function storeKey(url: string, file: ModelFile): string {
  return `${url}?saved=${file.sha256?.slice(0, 16) ?? file.bytes}`
}

// true when every part of a file is already on this device
export async function isSaved(urls: string[], file: ModelFile): Promise<boolean> {
  const store = await openStore()
  if (!store || !urls.length) return false
  try {
    const hits = await Promise.all(urls.map((url) => store.match(storeKey(url, file))))
    return hits.every(Boolean)
  } catch {
    return false
  }
}

async function sha256(bytes: Uint8Array): Promise<string> {
  const digest = await crypto.subtle.digest('SHA-256', bytes as Uint8Array<ArrayBuffer>)
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('')
}

// gets one model file, from this device when it's saved and from the network when it isn't
// each finished part is saved right away, so a download that stops half way picks up from there
export async function fetchModelFile(
  urls: string[],
  file: ModelFile,
  onProgress?: (loaded: number, total: number) => void,
): Promise<Uint8Array> {
  const store = await openStore()
  const chunks: Uint8Array[] = []
  let loaded = 0
  const add = (chunk: Uint8Array) => {
    chunks.push(chunk)
    loaded += chunk.length
    onProgress?.(loaded, Math.max(file.bytes, loaded))
  }

  for (const url of urls) {
    const saved = await store?.match(storeKey(url, file)).catch(() => undefined)
    if (saved) {
      add(new Uint8Array(await saved.arrayBuffer()))
      continue
    }
    const res = await fetch(url)
    // some hosts answer with their home page instead of a 404
    const isPage = res.headers.get('content-type')?.includes('text/html')
    if (res.status === 404 || isPage) throw new MissingFileError(`${url} is not on the server`)
    if (!res.ok || !res.body) throw new Error(`Download failed for ${url} (${res.status})`)
    // read the response piece by piece so the progress bar can move
    const first = chunks.length
    const reader = res.body.getReader()
    for (;;) {
      const { done, value } = await reader.read()
      if (done) break
      add(value)
    }
    // a full disk only means there is nothing saved for next time
    await store?.put(storeKey(url, file), new Response(new Blob(chunks.slice(first) as Uint8Array<ArrayBuffer>[]))).catch(() => {})
  }

  // glue all the pieces together
  const out = new Uint8Array(loaded)
  let offset = 0
  for (const chunk of chunks) {
    out.set(chunk, offset)
    offset += chunk.length
  }

  // a cut off or damaged file has to go, or every later visit would load it again
  const good = loaded === file.bytes && (!file.sha256 || !globalThis.crypto?.subtle || (await sha256(out)) === file.sha256)
  if (!good) {
    await Promise.all(urls.map((url) => store?.delete(storeKey(url, file))))
    throw new Error('The model file did not arrive in one piece.')
  }
  await dropOldVersions(store, urls, file)
  return out
}

// throws out saved copies of the same file from before it changed
async function dropOldVersions(store: Cache | null, urls: string[], file: ModelFile) {
  if (!store) return
  const keep = new Set(urls.map((url) => storeKey(url, file)))
  try {
    for (const request of await store.keys()) {
      if (urls.includes(request.url.split('?')[0]) && !keep.has(request.url)) await store.delete(request)
    }
  } catch {
    // cleaning up is a bonus, the model still loads
  }
}
