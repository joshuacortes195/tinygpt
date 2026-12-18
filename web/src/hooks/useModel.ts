import { useEffect, useState } from 'react'
import type { LoadProgress } from '../generator/types'
import { getModel, type LoadedModel } from '../lib/models'
import type { ManifestEntry } from '../lib/types'

export type ModelState =
  | { status: 'idle' }
  | { status: 'loading'; progress: LoadProgress | null }
  | { status: 'ready'; model: LoadedModel }
  | { status: 'error'; message: string }

const IDLE: ModelState = { status: 'idle' }
const STARTING: ModelState = { status: 'loading', progress: null }

// loads the picked model and tells the ui how far along it is
export function useModel(entry: ManifestEntry | null, retryKey = 0): ModelState {
  // the latest answer, tagged with the model and retry it belongs to
  const [result, setResult] = useState<{ entry: ManifestEntry; retryKey: number; state: ModelState } | null>(null)

  useEffect(() => {
    if (!entry) return
    // ignore answers from a model the visitor already switched away from
    let cancelled = false
    getModel(entry, (progress) => {
      if (!cancelled) setResult({ entry, retryKey, state: { status: 'loading', progress } })
    })
      .then((model) => {
        if (!cancelled) setResult({ entry, retryKey, state: { status: 'ready', model } })
      })
      .catch((err: unknown) => {
        if (!cancelled) setResult({ entry, retryKey, state: { status: 'error', message: err instanceof Error ? err.message : String(err) } })
      })
    return () => {
      cancelled = true
    }
  }, [entry, retryKey])

  // no model picked means idle
  if (!entry) return IDLE
  // an answer for an older model or retry doesn't count, so show starting until this one reports
  if (!result || result.entry !== entry || result.retryKey !== retryKey) return STARTING
  return result.state
}
