import { useCallback, useEffect, useRef, useState } from 'react'
import { generate, type GenerateStats } from '../generator/generate'
import { cancelLoad, getState, startModel, type LoadedModel } from '../lib/models'
import type { ManifestEntry, SamplingSettings, TokenInfo } from '../lib/types'

// how a run ended, null means it broke and the error is on screen
export type RunResult = 'done' | 'stopped' | null

// loads the model if it has to, runs it, and keeps the list of tokens that are on screen
export function useGeneration(entry: ManifestEntry | null) {
  // what is on screen: the tokens and the model that wrote them
  const [output, setOutput] = useState<{ model: LoadedModel; tokens: TokenInfo[] } | null>(null)
  // loading the model first, or writing
  const [phase, setPhase] = useState<'idle' | 'loading' | 'writing'>('idle')
  const [stats, setStats] = useState<GenerateStats | null>(null)
  const [error, setError] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)

  const stop = useCallback(() => {
    abortRef.current?.abort()
    // stop also means stop downloading
    if (entry) cancelLoad(entry)
  }, [entry])

  // remembers which model the output on screen belongs to
  const [shownEntry, setShownEntry] = useState(entry)
  // switching models throws away the old output, the token ids wouldn't mean the same thing
  if (shownEntry !== entry) {
    setShownEntry(entry)
    setOutput(null)
    setStats(null)
    setError(null)
    setPhase('idle')
  }

  // a model switch stops whatever was still writing
  useEffect(() => {
    abortRef.current?.abort()
    // forget the stopped run so its stats can't land on the new model
    abortRef.current = null
  }, [entry])

  const run = useCallback(
    async (prompt: string, settings: SamplingSettings): Promise<RunResult> => {
      if (!entry) return null
      abortRef.current?.abort()
      const controller = new AbortController()
      abortRef.current = controller
      const current = () => abortRef.current === controller
      setError(null)

      let model: LoadedModel
      try {
        // the first run downloads the model, later ones already have it
        setPhase('loading')
        model = await startModel(entry)
      } catch {
        // a real failure shows up next to the model picker with a retry button
        if (current()) setPhase('idle')
        return controller.signal.aborted || getState(entry.id).status !== 'error' ? 'stopped' : null
      }
      if (controller.signal.aborted) {
        if (current()) setPhase('idle')
        return 'stopped'
      }

      // show the prompt as tokens right away
      const promptIds = model.tokenizer.encode(prompt, false)
      setOutput({ model, tokens: promptIds.map((id) => ({ id, fromPrompt: true })) })
      setStats(null)
      setPhase('writing')

      try {
        const result = await generate({
          generator: model.generator,
          tokenizer: model.tokenizer,
          prompt,
          settings,
          blockSize: model.config.block_size,
          signal: controller.signal,
          // adds each new token to the screen as it arrives
          onToken: (token) => {
            if (!controller.signal.aborted) setOutput((prev) => prev && { ...prev, tokens: [...prev.tokens, token] })
          },
        })
        if (current()) setStats(result)
        return result.stopped === 'abort' ? 'stopped' : 'done'
      } catch (err) {
        if (current()) setError(err instanceof Error ? err.message : String(err))
        return null
      } finally {
        if (current()) setPhase('idle')
      }
    },
    [entry],
  )

  return { output, phase, busy: phase !== 'idle', stats, error, run, stop }
}
