import type { InferenceSession, Tensor, TensorConstructor } from 'onnxruntime-common'
import type { AttentionData } from '../lib/types'

type Tensors = Record<string, Tensor>

// the sizes the runner needs to know to start an empty cache
export interface ModelShape {
  heads: number
  headDim: number
  // most tokens the model can see at once
  blockSize: number
}

// the saved keys and values are called past_* going in and present_* coming out
const pastNames = (session: InferenceSession) => session.inputNames.filter((name) => name.startsWith('past_'))
const presentName = (name: string) => name.replace('past_', 'present_')

// keeps the cache on the gpu between steps, only the logits come back to javascript
export function gpuOutputs(layers: number): Record<string, 'gpu-buffer'> {
  const names = Array.from({ length: layers }, (_, i) => [`present_key_${i}`, `present_value_${i}`]).flat()
  return Object.fromEntries(names.map((name) => [name, 'gpu-buffer']))
}

// runs one onnx session and remembers the work from the last step (the kv cache)
export class ModelRunner {
  private session: InferenceSession
  private Tensor: TensorConstructor
  private shape: ModelShape
  private names: string[]
  // the saved keys and values, and the exact tokens they were worked out from
  private past: Tensors | null = null
  private seen: number[] = []

  constructor(session: InferenceSession, Tensor: TensorConstructor, shape: ModelShape) {
    this.session = session
    this.Tensor = Tensor
    this.shape = shape
    this.names = pastNames(session)
  }

  // older files have no cache, those run the whole text every time
  get cached(): boolean {
    return this.names.length > 0
  }

  // scores for the token that comes after ids
  async logits(ids: number[]): Promise<Float32Array> {
    if (!this.cached) return this.copy((await this.session.run({ input_ids: this.ids(ids) }, ['logits'])).logits)

    // the cache only helps when this is the same text with more on the end
    // once the text passes the context window the front falls off, every token moves to a new position
    // and nothing saved is right anymore, so from there each step runs the whole window
    const grew = ids.length > this.seen.length && this.seen.every((id, i) => ids[i] === id)
    if (!grew) this.forget()

    const past = this.past ?? this.emptyPast()
    // a full window can only slide next, so its cache isn't worth keeping
    const keep = ids.length < this.shape.blockSize
    const outputs = keep ? ['logits', ...this.names.map(presentName)] : ['logits']
    let result: Tensors
    try {
      result = (await this.session.run({ input_ids: this.ids(ids.slice(this.seen.length)), ...past }, outputs)) as Tensors
    } catch (err) {
      // start clean next time instead of building on a step that failed
      this.forget()
      throw err
    }

    this.forget()
    if (keep) {
      // this step's output is the next step's input
      this.past = Object.fromEntries(this.names.map((name) => [name, result[presentName(name)]]))
      this.seen = [...ids]
    }
    return this.copy(result.logits)
  }

  // attention maps for the whole text, one full pass that leaves the cache alone
  async attention(ids: number[]): Promise<AttentionData> {
    if (!this.cached) {
      const { attention } = await this.session.run({ input_ids: this.ids(ids) }, ['attention'])
      // dims are [batch, layers, heads, time, time]
      const [, layers, heads, size] = attention.dims
      return { layers, heads, size, data: this.copy(attention) }
    }
    const names = this.session.outputNames.filter((name) => name.startsWith('attention_'))
    const result = await this.session.run({ input_ids: this.ids(ids), ...this.emptyPast() }, names)
    // the layers come out one by one, stack them into the flat array the page draws from
    const size = ids.length
    const perLayer = this.shape.heads * size * size
    const data = new Float32Array(names.length * perLayer)
    names.forEach((_, layer) => data.set(result[`attention_${layer}`].data as Float32Array, layer * perLayer))
    return { layers: names.length, heads: this.shape.heads, size, data }
  }

  // lets go of the cache, gpu memory isn't freed until we say so
  forget() {
    for (const tensor of Object.values(this.past ?? {})) tensor.dispose()
    this.past = null
    this.seen = []
  }

  // a cache with nothing in it, that makes the first step a normal full pass
  private emptyPast(): Tensors {
    const dims = [1, this.shape.heads, 0, this.shape.headDim]
    return Object.fromEntries(this.names.map((name) => [name, new this.Tensor('float32', new Float32Array(0), dims)]))
  }

  // onnx wants 64 bit ints for token ids
  private ids(ids: number[]): Tensor {
    return new this.Tensor('int64', BigInt64Array.from(ids, (id) => BigInt(id)), [1, ids.length])
  }

  // copy out of the runtime's memory so the buffer can be handed to the page
  private copy(tensor: Tensor): Float32Array {
    return new Float32Array(tensor.data as Float32Array)
  }
}
