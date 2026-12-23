import type { TextGenerator } from '../generator/types'
import { loadBasics, type LoadedModel } from './models'
import type { AttentionData, ManifestEntry, TokenInfo } from './types'

// the saved file: one run this model really wrote, with everything the views need
interface SavedFile {
  prompt: number[]
  // each written token as [id, chance, top guesses as id, chance, id, chance...]
  tokens: [number, number, number[]][]
  attention?: { file: string; layers: number; heads: number }
}

export interface SavedRun {
  model: LoadedModel
  tokens: TokenInfo[]
}

// the attention file only holds the lower triangle, one byte per weight, each row scaled to its own strongest token
export function unpackAttention(bytes: Uint8Array, layers: number, heads: number, size: number): AttentionData {
  if (bytes.length !== (layers * heads * size * (size + 1)) / 2) throw new Error('The saved attention file has the wrong size.')
  const data = new Float32Array(layers * heads * size * size)
  let read = 0
  for (let grid = 0; grid < layers * heads; grid++) {
    for (let row = 0; row < size; row++) {
      const start = grid * size * size + row * size
      let total = 0
      for (let col = 0; col <= row; col++) total += data[start + col] = bytes[read++]
      // back to weights that add up to 1
      for (let col = 0; col <= row; col++) data[start + col] /= total || 1
    }
  }
  return { layers, heads, size, data }
}

// reads the example that shows before anything big is downloaded, null when a model has none
export async function loadSavedRun(entry: ManifestEntry): Promise<SavedRun | null> {
  if (!entry.saved_run) return null
  const url = new URL(entry.saved_run, document.baseURI).href
  const [{ config, tokenizer }, res] = await Promise.all([loadBasics(entry), fetch(url)])
  if (!res.ok) return null
  const saved = (await res.json()) as SavedFile

  const tokens: TokenInfo[] = [
    ...saved.prompt.map((id) => ({ id, fromPrompt: true })),
    ...saved.tokens.map(([id, prob, top]) => ({
      id,
      fromPrompt: false,
      prob,
      top: Array.from({ length: top.length / 2 }, (_, i) => ({ id: top[i * 2], prob: top[i * 2 + 1] })),
    })),
  ]

  // stands in for the model so the attention view works the same, its maps come from a file
  const { attention } = saved
  const generator: TextGenerator = {
    info: null,
    load: async () => {},
    nextLogits: () => Promise.reject(new Error('A saved example can not write anything new.')),
    // fetched when the attention tab opens, not before
    attention: attention && (async () => {
      const file = await fetch(new URL(attention.file, url).href)
      if (!file.ok) throw new Error(`the saved file did not load (${file.status}).`)
      return unpackAttention(new Uint8Array(await file.arrayBuffer()), attention.layers, attention.heads, tokens.length)
    }),
    dispose: () => {},
  }
  return { model: { entry, config, tokenizer, generator }, tokens }
}
