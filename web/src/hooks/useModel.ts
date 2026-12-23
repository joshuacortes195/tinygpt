import { useEffect, useSyncExternalStore } from 'react'
import { getState, prepareModel, subscribe, type ModelState } from '../lib/models'
import type { ManifestEntry } from '../lib/types'

const NONE: ModelState = { status: 'preparing' }

// follows the picked model: how big it is, how far the download got, and when it's ready
// looking at a model never downloads it, that waits for the button
export function useModel(entry: ManifestEntry | null): ModelState {
  useEffect(() => {
    if (entry) void prepareModel(entry)
  }, [entry])
  return useSyncExternalStore(subscribe, () => (entry ? getState(entry.id) : NONE))
}
