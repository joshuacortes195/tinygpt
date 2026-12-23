import { describe, expect, it } from 'vitest'
import { fileUrls, planAttempts } from './plan'
import type { ModelFile } from './types'

const file = (name: string): ModelFile => ({ file: name, bytes: 1 })
const old = { files: { fp32: file('old32'), int8: file('old8') } }
const both = { ...old, cached_files: { fp32: file('new32'), int8: file('new8') } }

// "webgpu new32 old32" style summary of a plan
const summary = (...args: Parameters<typeof planAttempts>) =>
  planAttempts(...args).map((a) => [a.backend, ...a.files.map((f) => f.file)].join(' '))

describe('planAttempts', () => {
  it('tries the cached files first and keeps the old ones as a stand-in', () => {
    expect(summary(both, {}, true)).toEqual(['webgpu new32 old32', 'wasm new8 old8'])
    expect(summary(both, {}, false)).toEqual(['wasm new8 old8'])
  })

  it('still runs a model that was never exported with a cache', () => {
    expect(summary(old, {}, true)).toEqual(['webgpu old32', 'wasm old8'])
  })

  it('follows the overrides from the url', () => {
    expect(summary(both, { noCache: true }, true)).toEqual(['webgpu old32', 'wasm old8'])
    expect(summary(both, { forceBackend: 'wasm', forcePrecision: 'fp32' }, true)).toEqual(['wasm new32 old32'])
    expect(summary(both, { forceBackend: 'webgpu' }, true)).toEqual(['webgpu new32 old32'])
    expect(summary(both, { forceBackend: 'webgpu' }, false)).toEqual([])
  })

  it('lists the url of every part', () => {
    expect(fileUrls({ parts: ['a.part0', 'a.part1'], bytes: 2 }, 'https://x.test/models/m/')).toEqual([
      'https://x.test/models/m/a.part0',
      'https://x.test/models/m/a.part1',
    ])
  })
})
