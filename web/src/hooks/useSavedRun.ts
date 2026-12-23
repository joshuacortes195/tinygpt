import { useEffect, useState } from 'react'
import { loadSavedRun, type SavedRun } from '../lib/saved'
import type { ManifestEntry } from '../lib/types'

// the example on screen before the visitor writes anything, undefined while it's still coming in
export function useSavedRun(entry: ManifestEntry | null): SavedRun | null | undefined {
  // tagged with its model so a slow answer never shows under a different one
  const [result, setResult] = useState<{ entry: ManifestEntry; run: SavedRun | null } | null>(null)
  useEffect(() => {
    if (!entry) return
    let cancelled = false
    loadSavedRun(entry)
      // no example is fine, the page just starts empty
      .catch(() => null)
      .then((run) => {
        if (!cancelled) setResult({ entry, run })
      })
    return () => {
      cancelled = true
    }
  }, [entry])
  return result && result.entry === entry ? result.run : undefined
}
