import type { LoadOptions } from '../lib/plan'
import type { AttentionData, Backend, ModelConfig, Precision } from '../lib/types'

// messages the page sends to the worker
export type WorkerRequest =
  | { type: 'load'; requestId: number; modelUrl: string; config: ModelConfig; options: LoadOptions }
  | { type: 'run'; requestId: number; ids: number[] }
  | { type: 'attention'; requestId: number; ids: number[] }

// messages the worker sends back
export type WorkerResponse =
  | { type: 'progress'; requestId: number; stage: 'download' | 'start'; loaded: number; total: number }
  | { type: 'loaded'; requestId: number; backend: Backend; precision: Precision; cached: boolean }
  | { type: 'logits'; requestId: number; logits: Float32Array }
  | { type: 'attention'; requestId: number; attention: AttentionData }
  | { type: 'error'; requestId: number; message: string }
