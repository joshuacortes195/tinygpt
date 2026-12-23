import type { ModelConfig, ModelFile } from './types'

// optional overrides, used for benchmarking one setup against another
export interface LoadOptions {
  forceBackend?: 'webgpu' | 'wasm'
  forcePrecision?: 'fp32' | 'int8'
  // true runs the older files with no kv cache
  noCache?: boolean
}

type FileSet = Pick<ModelConfig, 'files' | 'cached_files'>

// one way to run the model, plus the files to try for it in order
export interface Attempt {
  backend: 'webgpu' | 'wasm'
  precision: 'fp32' | 'int8'
  files: ModelFile[]
}

// true when this browser can actually hand us a gpu
export async function hasWebGPU(): Promise<boolean> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu
  if (!gpu) return false
  try {
    return (await gpu.requestAdapter()) !== null
  } catch {
    return false
  }
}

// gpu with full precision if we can, otherwise cpu with the small int8 file
// the page and the worker both use this, so the size on the button is the size that gets downloaded
export function planAttempts(config: FileSet, options: LoadOptions, gpuOk: boolean): Attempt[] {
  // the kv cache file comes first, the older one stands in while the new one isn't uploaded yet
  const filesFor = (precision: 'fp32' | 'int8') =>
    [options.noCache ? undefined : config.cached_files?.[precision], config.files[precision]].filter((f) => f !== undefined)

  const attempts: Attempt[] = []
  const add = (backend: Attempt['backend'], precision: Attempt['precision']) => {
    const files = filesFor(precision)
    if (files.length) attempts.push({ backend, precision, files })
  }
  if (gpuOk && options.forceBackend !== 'wasm') add('webgpu', 'fp32')
  if (options.forceBackend !== 'webgpu') add('wasm', options.forcePrecision ?? (filesFor('int8').length ? 'int8' : 'fp32'))
  return attempts
}

// the urls behind a model file, one entry unless it was split into parts
export function fileUrls(file: ModelFile, modelUrl: string): string[] {
  const names = file.parts ?? (file.file ? [file.file] : [])
  return names.map((name) => new URL(name, modelUrl).href)
}
