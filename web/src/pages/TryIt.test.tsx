import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { act, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'
import type { WorkerRequest, WorkerResponse } from '../generator/messages'
import type { ManifestEntry } from '../lib/types'
import { TryIt } from './TryIt'

// a busy machine can take a while to get through a whole run
vi.setConfig({ testTimeout: 20_000 })

const tokenizer = readFileSync(resolve(__dirname, '../../../shared/fixtures/tokenizer.json'), 'utf-8')
const config = {
  block_size: 256, n_layer: 1, n_head: 1, n_embd: 8, vocab_size: 4096, params: 1000, has_attention: true,
  files: { int8: { file: 'old.onnx', bytes: 28_000_000 } },
  cached_files: { int8: { file: 'new.onnx', bytes: 27_000_000 } },
}
const saved = { prompt: [65], tokens: [[66, 0.9, [66, 0.9, 67, 0.1]]] }

// stands in for the real worker: loads when told to and always writes the same token
class FakeWorker {
  static all: FakeWorker[] = []
  sent: WorkerRequest[] = []
  closed = false
  onmessage: ((e: MessageEvent<WorkerResponse>) => void) | null = null
  onerror = null
  constructor() {
    FakeWorker.all.push(this)
  }
  answer(data: WorkerResponse) {
    this.onmessage?.({ data } as MessageEvent<WorkerResponse>)
  }
  postMessage(req: WorkerRequest) {
    this.sent.push(req)
    if (req.type !== 'run') return
    const logits = new Float32Array(4096)
    logits[90] = 50
    queueMicrotask(() => this.answer({ type: 'logits', requestId: req.requestId, logits }))
  }
  terminate() {
    this.closed = true
  }
}

let requests: string[]
// every test gets its own model id, so nothing is remembered between them
let entry: ManifestEntry
let count = 0

function open() {
  render(<TryIt models={[entry]} selectedId={entry.id} onSelect={() => {}} />)
}

beforeEach(() => {
  FakeWorker.all = []
  requests = []
  count += 1
  entry = { id: `m${count}`, name: 'Model', description: '', path: `m${count}`, format: 'recipe', saved_run: 'saved/m.json' }
  vi.stubGlobal('Worker', FakeWorker)
  vi.stubGlobal('fetch', async (url: string) => {
    requests.push(url)
    if (url.endsWith('config.json')) return new Response(JSON.stringify(config))
    if (url.endsWith('tokenizer.json')) return new Response(tokenizer)
    if (url.endsWith('m.json')) return new Response(JSON.stringify(saved))
    return new Response('', { status: 404 })
  })
})
afterEach(() => vi.unstubAllGlobals())

const button = () => screen.findByRole('button', { name: 'Generate (27 MB download)' })

describe('TryIt', () => {
  it('opens on the saved example with the size on the button, and downloads nothing big', async () => {
    open()
    expect(await screen.findByText(/A saved example this model wrote earlier/)).toBeInTheDocument()
    expect(await button()).toBeEnabled()
    // the views already work on the example
    fireEvent.click(screen.getByRole('tab', { name: 'Tokens' }))
    expect(screen.getAllByRole('listitem')).toHaveLength(2)
    fireEvent.click(screen.getByRole('tab', { name: 'Probabilities' }))
    expect(screen.getByText('Top guesses for token 1')).toBeInTheDocument()
    expect(FakeWorker.all).toHaveLength(0)
    expect(requests.some((url) => url.includes('.onnx'))).toBe(false)
  })

  it('loads on the first press, shows real progress, then writes', async () => {
    open()
    fireEvent.click(await button())
    await vi.waitFor(() => expect(FakeWorker.all[0]?.sent).toHaveLength(1))
    const worker = FakeWorker.all[0]
    const { requestId } = worker.sent[0]
    act(() => worker.answer({ type: 'progress', requestId, stage: 'download', loaded: 9_000_000, total: 27_000_000 }))
    expect(screen.getByRole('button', { name: 'Stop, 9 MB of 27 MB' })).toBeEnabled()
    await act(async () => worker.answer({ type: 'loaded', requestId, backend: 'wasm', precision: 'int8', cached: true }))
    expect(await screen.findByText(/200 tokens in .* Reached the token limit/, {}, { timeout: 5000 })).toBeInTheDocument()
    expect(screen.queryByText(/A saved example/)).not.toBeInTheDocument()
    // the second run has the model already
    expect(await screen.findByRole('button', { name: 'Generate' }, { timeout: 3000 })).toBeEnabled()
    expect(FakeWorker.all).toHaveLength(1)
  })

  it('stops a download and can start it again', async () => {
    open()
    fireEvent.click(await button())
    await vi.waitFor(() => expect(FakeWorker.all[0]?.sent).toHaveLength(1))
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    expect(FakeWorker.all[0].closed).toBe(true)
    const again = await screen.findByRole('button', { name: 'Generate (27 MB download)' }, { timeout: 3000 })
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
    fireEvent.click(again)
    await vi.waitFor(() => expect(FakeWorker.all).toHaveLength(2))
  })

  it('shows a retry when the model can not start', async () => {
    open()
    fireEvent.click(await button())
    await vi.waitFor(() => expect(FakeWorker.all[0]?.sent).toHaveLength(1))
    const { requestId } = FakeWorker.all[0].sent[0]
    await act(async () => FakeWorker.all[0].answer({ type: 'error', requestId, message: 'No memory.' }))
    expect(await screen.findByRole('alert')).toHaveTextContent('No memory.')
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(await screen.findByRole('button', { name: 'Generate (27 MB download)' }, { timeout: 3000 })).toBeEnabled()
  })
})
