import { EOT } from '../generator/generate'
import { MockGenerator } from '../generator/mock'
import { OnnxGenerator } from '../generator/onnx'
import type { LoadProgress, TextGenerator } from '../generator/types'
import { BPETokenizer, type TokenizerData } from '../tokenizer/tokenizer'
import { isSaved } from './download'
import { loadConfig, modelUrl } from './manifest'
import { fileUrls, hasWebGPU, planAttempts, type LoadOptions } from './plan'
import type { ManifestEntry, ModelConfig } from './types'

// everything the ui needs to use one model
export interface LoadedModel {
  entry: ManifestEntry
  config: ModelConfig
  tokenizer: BPETokenizer
  generator: TextGenerator
}

// the fake model, add ?mock=1 to the url to get it in the picker
export const MOCK_ENTRY: ManifestEntry = {
  id: 'mock',
  name: 'Mock model',
  description: 'Fake model for development. Instant and always the same.',
  path: 'mock',
}

const MOCK_STORY = ' Once upon a time there was a tiny model that only knew one story, so it told it again.'

function loadMock(): LoadedModel {
  // byte level tokenizer with no merges, so every character is its own token
  const data: TokenizerData = {
    version: 1,
    pattern: "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\p{White_Space}\\p{L}\\p{N}]+|\\p{White_Space}+",
    merges: [],
    special_tokens: { [EOT]: 256 },
  }
  const tokenizer = new BPETokenizer(data)
  const config: ModelConfig = {
    name: MOCK_ENTRY.name,
    description: MOCK_ENTRY.description,
    vocab_size: 257,
    block_size: 64,
    n_layer: 2,
    n_head: 2,
    n_embd: 0,
    params: 0,
    training_tokens: null,
    training_steps: null,
    training_seconds: null,
    final_val_loss: null,
    has_attention: true,
    files: {},
  }
  return { entry: MOCK_ENTRY, config, tokenizer, generator: new MockGenerator(257, tokenizer.encode(MOCK_STORY)) }
}

// ?backend=wasm&precision=fp32&cache=off forces a setup, handy for benchmarking
function optionsFromUrl(): LoadOptions {
  const params = new URLSearchParams(window.location.search)
  const backend = params.get('backend')
  const precision = params.get('precision')
  return {
    forceBackend: backend === 'webgpu' || backend === 'wasm' ? backend : undefined,
    forcePrecision: precision === 'fp32' || precision === 'int8' ? precision : undefined,
    noCache: params.get('cache') === 'off',
  }
}

// the small files behind a model, a few kilobytes that are fine to load up front
export interface ModelBasics {
  config: ModelConfig
  tokenizer: BPETokenizer
}

const basics = new Map<string, Promise<ModelBasics>>()

export function loadBasics(entry: ManifestEntry): Promise<ModelBasics> {
  let promise = basics.get(entry.id)
  if (!promise) {
    promise = Promise.all([
      loadConfig(entry),
      fetch(new URL('tokenizer.json', modelUrl(entry)).href).then((res) => {
        if (!res.ok) throw new Error(`Could not load the tokenizer (${res.status})`)
        return res.json() as Promise<TokenizerData>
      }),
    ]).then(([config, data]) => ({ config, tokenizer: new BPETokenizer(data) }))
    // a failed load should be retryable, so don't keep it
    promise.catch(() => basics.delete(entry.id))
    basics.set(entry.id, promise)
  }
  return promise
}

export type ModelState =
  // reading the small files, nothing big has moved
  | { status: 'preparing' }
  // waiting for the visitor. download is what pressing the button will cost, 0 when it's already on this device
  | { status: 'idle'; download: number }
  | { status: 'loading'; progress: LoadProgress | null }
  | { status: 'ready'; model: LoadedModel }
  | { status: 'error'; message: string }

const PREPARING: ModelState = { status: 'preparing' }

// one slot per model, shared by every page so a model only ever loads once
interface Slot {
  state: ModelState
  loading: Promise<LoadedModel> | null
  generator: TextGenerator | null
}
const slots = new Map<string, Slot>()
const listeners = new Set<() => void>()

function slotFor(id: string): Slot {
  let slot = slots.get(id)
  if (!slot) slots.set(id, (slot = { state: PREPARING, loading: null, generator: null }))
  return slot
}

function setState(slot: Slot, state: ModelState) {
  slot.state = state
  listeners.forEach((listener) => listener())
}

// lets a component redraw when any model moves along
export function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export const getState = (id: string): ModelState => slots.get(id)?.state ?? PREPARING

const errorText = (err: unknown) => (err instanceof Error ? err.message : String(err))

// what the first press of the button downloads, in bytes
async function downloadSize(entry: ManifestEntry, config: ModelConfig): Promise<number> {
  const file = planAttempts(config, optionsFromUrl(), await hasWebGPU())[0]?.files[0]
  if (!file) return 0
  return (await isSaved(fileUrls(file, modelUrl(entry)), file)) ? 0 : file.bytes
}

// reads the small files and works out the download size, the model itself stays on the server
export async function prepareModel(entry: ManifestEntry): Promise<void> {
  const slot = slotFor(entry.id)
  if (slot.state.status !== 'preparing') return
  try {
    const download = entry.id === MOCK_ENTRY.id ? 0 : await downloadSize(entry, (await loadBasics(entry)).config)
    // pressing the button early can beat us here
    if (slot.state.status === 'preparing') setState(slot, { status: 'idle', download })
  } catch (err) {
    if (slot.state.status === 'preparing') setState(slot, { status: 'error', message: errorText(err) })
  }
}

// downloads and starts a model, or hands back the one that is already running
export function startModel(entry: ManifestEntry): Promise<LoadedModel> {
  const slot = slotFor(entry.id)
  if (slot.loading) return slot.loading
  setState(slot, { status: 'loading', progress: null })

  // false once the visitor stopped it or it failed
  const wanted = () => slot.loading === loading
  const loading: Promise<LoadedModel> = (async () => {
    if (entry.id === MOCK_ENTRY.id) return loadMock()
    const { config, tokenizer } = await loadBasics(entry)
    // stopped before the download even began
    if (!wanted()) throw new Error('Stopped.')
    const generator = new OnnxGenerator(modelUrl(entry), config, optionsFromUrl())
    slot.generator = generator
    await generator.load((progress) => {
      if (wanted()) setState(slot, { status: 'loading', progress })
    })
    return { entry, config, tokenizer, generator }
  })()
  slot.loading = loading

  loading.then(
    (model) => {
      if (wanted()) setState(slot, { status: 'ready', model })
    },
    (err: unknown) => {
      if (!wanted()) return
      // a failed load should be retryable, so clear it out
      slot.generator?.dispose()
      slot.generator = null
      slot.loading = null
      setState(slot, { status: 'error', message: errorText(err) })
    },
  )
  return loading
}

// clears an error so the button is ready for another go
export function retryModel(entry: ManifestEntry) {
  setState(slotFor(entry.id), PREPARING)
  void prepareModel(entry)
}

// stops a download that is still going, finished parts stay saved for next time
export function cancelLoad(entry: ManifestEntry) {
  const slot = slotFor(entry.id)
  if (slot.state.status !== 'loading') return
  slot.loading = null
  slot.generator?.dispose()
  slot.generator = null
  setState(slot, PREPARING)
  void prepareModel(entry)
}
