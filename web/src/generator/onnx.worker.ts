// runs the model off the main thread so the page never freezes while it thinks
import * as ort from 'onnxruntime-web/webgpu'
import { fetchModelFile, MissingFileError } from '../lib/download'
import { fileUrls, hasWebGPU, planAttempts, type Attempt } from '../lib/plan'
import type { WorkerRequest, WorkerResponse } from './messages'
import { gpuOutputs, ModelRunner } from './runner'

type LoadRequest = Extract<WorkerRequest, { type: 'load' }>

let runner: ModelRunner | null = null
// requests are handled one after another, a session can't run two things at once
let queue: Promise<void> = Promise.resolve()

function send(message: WorkerResponse, transfer: Transferable[] = []) {
  ;(self as unknown as Worker).postMessage(message, transfer)
}

// downloads the best file for this attempt, an older one takes over if the new one isn't uploaded yet
async function download(attempt: Attempt, req: LoadRequest) {
  let missing: unknown = null
  for (const file of attempt.files) {
    try {
      return await fetchModelFile(fileUrls(file, req.modelUrl), file, (loaded, total) =>
        send({ type: 'progress', requestId: req.requestId, stage: 'download', loaded, total }),
      )
    } catch (err) {
      if (!(err instanceof MissingFileError)) throw err
      missing = err
    }
  }
  throw missing
}

async function load(req: LoadRequest) {
  const attempts = planAttempts(req.config, req.options, await hasWebGPU())
  if (!attempts.length) throw new Error('This browser has no backend that can run the model.')
  const { n_layer, n_head, n_embd, block_size } = req.config
  let lastError: unknown = null

  for (const attempt of attempts) {
    try {
      const bytes = await download(attempt, req)
      send({ type: 'progress', requestId: req.requestId, stage: 'start', loaded: 1, total: 1 })
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: [attempt.backend],
        graphOptimizationLevel: 'all',
        // names the file doesn't have are ignored, so this is fine for the older files too
        ...(attempt.backend === 'webgpu' ? { preferredOutputLocation: gpuOutputs(n_layer) } : {}),
      })
      const candidate = new ModelRunner(session, ort.Tensor, { heads: n_head, headDim: n_embd / n_head, blockSize: block_size })
      // two tiny steps to make sure the backend and the cache really work before we say it loaded
      await candidate.logits([0])
      await candidate.logits([0, 0])
      candidate.forget()
      runner = candidate
      const { backend, precision } = attempt
      send({ type: 'loaded', requestId: req.requestId, backend, precision, cached: candidate.cached })
      return
    } catch (err) {
      // this backend didn't work out, try the next one
      lastError = err
    }
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError))
}

async function run(req: Extract<WorkerRequest, { type: 'run' }>) {
  if (!runner) throw new Error('Model is not loaded yet.')
  const logits = await runner.logits(req.ids)
  send({ type: 'logits', requestId: req.requestId, logits }, [logits.buffer])
}

// only runs when the attention view asks, it is a lot of data
async function attention(req: Extract<WorkerRequest, { type: 'attention' }>) {
  if (!runner) throw new Error('Model is not loaded yet.')
  const result = await runner.attention(req.ids)
  send({ type: 'attention', requestId: req.requestId, attention: result }, [result.data.buffer])
}

self.onmessage = (event: MessageEvent<WorkerRequest>) => {
  const req = event.data
  queue = queue
    .then(() => (req.type === 'load' ? load(req) : req.type === 'run' ? run(req) : attention(req)))
    .catch((err: unknown) => {
      const message = err instanceof Error ? err.message : String(err)
      send({ type: 'error', requestId: req.requestId, message })
    })
}
