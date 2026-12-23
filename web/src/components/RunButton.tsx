import { DownloadSimpleIcon, PlayIcon, StopIcon } from '@phosphor-icons/react'
import { formatMegabytes } from '../lib/format'
import type { ModelState } from '../lib/models'
import { ProgressButton } from '../ui'

interface Props {
  label: string
  // every model this button is about to run
  states: ModelState[]
  busy: boolean
  // how much of the longest possible text is written, 0 to 1
  written: number
  className?: string
}

// the main button: says what a first run will download, fills while it works, and stops when tapped again
export function RunButton({ label, states, busy, written, className = '' }: Props) {
  const download = states.reduce((sum, s) => sum + (s.status === 'idle' ? s.download : 0), 0)
  // the bytes that have really arrived, when a model is on its way
  const loading = states.find((s) => s.status === 'loading')
  const progress = loading?.progress?.stage === 'download' ? loading.progress : null
  // full while the model starts up, then it begins again for the writing
  const fraction = !loading ? written : loading.progress?.stage === 'start' ? 1 : progress && progress.total > 0 ? progress.loaded / progress.total : 0

  return (
    <ProgressButton
      type="submit"
      data-magnetic
      className={`btn ${busy ? '' : 'btn-primary'} ${className}`}
      // the size has to be on the button before it can be pressed
      disabled={!busy && states.some((s) => s.status === 'preparing' || s.status === 'error')}
      pending={busy}
      progress={fraction}
      workingLabel={
        <span className="num inline-flex items-center gap-2 whitespace-nowrap">
          <StopIcon size={16} weight="fill" />
          {progress ? `Stop, ${formatMegabytes(progress.loaded)} of ${formatMegabytes(progress.total)}` : 'Stop'}
        </span>
      }
    >
      <span className="inline-flex items-center gap-2 whitespace-nowrap">
        {download > 0 ? <DownloadSimpleIcon size={16} weight="bold" /> : <PlayIcon size={16} weight="fill" />}
        {label}
        {download > 0 && ` (${formatMegabytes(download)} download)`}
      </span>
    </ProgressButton>
  )
}
