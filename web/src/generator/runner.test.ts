// @vitest-environment node
import { existsSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import * as ort from 'onnxruntime-web'
import { beforeAll, describe, expect, it } from 'vitest'
import { argmax } from '../lib/sampling'
import type { ModelConfig } from '../lib/types'
import { gpuOutputs, ModelRunner } from './runner'

// the tiny test model that lives in the repo, run for real on webassembly
const folder = resolve(__dirname, '../../public/models/v0-smoke')
const config: ModelConfig = JSON.parse(readFileSync(resolve(folder, 'config.json'), 'utf-8'))
const shape = { heads: config.n_head, headDim: config.n_embd / config.n_head, blockSize: config.block_size }
const prompt = [10, 200, 33, 47, 5]

async function open(file: string) {
  ort.env.wasm.numThreads = 1
  return ort.InferenceSession.create(readFileSync(resolve(folder, file)), { executionProviders: ['wasm'] })
}

// writes n tokens, always taking the top guess, and keeps the scores of every step
async function write(runner: ModelRunner, n: number) {
  const ids = [...prompt]
  const scores: Float32Array[] = []
  for (let i = 0; i < n; i++) {
    const logits = await runner.logits(ids.slice(-shape.blockSize))
    scores.push(logits)
    ids.push(argmax(logits))
  }
  return { ids, scores }
}

const largestGap = (a: Float32Array, b: Float32Array) => a.reduce((most, v, i) => Math.max(most, Math.abs(v - b[i])), 0)

describe('ModelRunner', () => {
  let plain: ort.InferenceSession
  let cached: ort.InferenceSession
  // how many tokens each cached step really ran
  let fed: number[]

  beforeAll(async () => {
    plain = await open(config.files.fp32!.file!)
    cached = await open(config.cached_files!.fp32!.file!)
    const run = cached.run.bind(cached)
    cached.run = ((feeds: Record<string, ort.Tensor>, names: string[]) => {
      fed.push(feeds.input_ids.dims[1])
      return run(feeds, names)
    }) as typeof cached.run
  })

  it('writes the same text with and without the cache, also past the context window', async () => {
    fed = []
    const steps = 80
    const old = await write(new ModelRunner(plain, ort.Tensor, shape), steps)
    const fresh = await write(new ModelRunner(cached, ort.Tensor, shape), steps)
    expect(fresh.ids).toEqual(old.ids)
    old.scores.forEach((scores, i) => expect(largestGap(scores, fresh.scores[i])).toBeLessThan(1e-3))
    // the prompt, then single tokens until the window is full, then the whole sliding window
    const single = shape.blockSize - prompt.length
    expect(fed).toEqual([prompt.length, ...Array(single).fill(1), ...Array(steps - 1 - single).fill(shape.blockSize)])
  })

  it('starts over when the text changes instead of using the wrong cache', async () => {
    fed = []
    const runner = new ModelRunner(cached, ort.Tensor, shape)
    await runner.logits([1, 2, 3, 4])
    const got = await runner.logits([1, 9, 3, 4, 5])
    const want = await new ModelRunner(plain, ort.Tensor, shape).logits([1, 9, 3, 4, 5])
    expect(fed).toEqual([4, 5])
    expect(largestGap(got, want)).toBeLessThan(1e-3)
  })

  it('gives the same attention maps from both files and keeps the cache', async () => {
    fed = []
    const ids = [...prompt, 7, 8]
    const runner = new ModelRunner(cached, ort.Tensor, shape)
    await runner.logits(ids)
    const got = await runner.attention(ids)
    const want = await new ModelRunner(plain, ort.Tensor, shape).attention(ids)
    expect(got).toMatchObject({ layers: config.n_layer, heads: config.n_head, size: ids.length })
    expect(want).toMatchObject({ layers: config.n_layer, heads: config.n_head, size: ids.length })
    expect(largestGap(got.data, want.data)).toBeLessThan(1e-4)
    // asking for attention must not throw away the work so far
    await runner.logits([...ids, 9])
    expect(fed).toEqual([ids.length, ids.length, 1])
  })

  it('starts clean after a step fails', async () => {
    const runner = new ModelRunner(cached, ort.Tensor, shape)
    await runner.logits([1, 2])
    // a token id that isn't in the vocab breaks the run
    await expect(runner.logits([1, 2, 999999])).rejects.toThrow()
    fed = []
    await runner.logits([1, 2, 3])
    expect(fed).toEqual([3])
  })

  it('frees the old cache every step', async () => {
    let disposed = 0
    const make = (total: number) => ({ dims: [1, 1, total, 1], data: new Float32Array(1), dispose: () => (disposed += 1) })
    const session = {
      inputNames: ['input_ids', 'past_key_0', 'past_value_0'],
      outputNames: ['logits', 'present_key_0', 'present_value_0', 'attention_0'],
      run: async () => ({ logits: make(1), present_key_0: make(1), present_value_0: make(1) }),
    } as unknown as ort.InferenceSession
    const runner = new ModelRunner(session, ort.Tensor, { heads: 1, headDim: 1, blockSize: 8 })
    await runner.logits([1])
    expect(disposed).toBe(0)
    await runner.logits([1, 2])
    expect(disposed).toBe(2)
    runner.forget()
    expect(disposed).toBe(4)
  })

  it('names every cache tensor that should stay on the gpu', () => {
    expect(Object.keys(gpuOutputs(config.n_layer)).sort()).toEqual(cached.outputNames.filter((n) => n.startsWith('present_')).sort())
  })

  it('has every file the config lists', () => {
    for (const file of [config.files.fp32, config.files.int8, config.cached_files?.fp32, config.cached_files?.int8]) {
      expect(existsSync(resolve(folder, file!.file!))).toBe(true)
    }
  })
})
