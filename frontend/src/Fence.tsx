import { useRef, useState, type FormEvent, type MouseEvent } from 'react'
import { post, useObjectUrl } from './api'
import type { DashboardSettings, Point } from './types'

interface FenceProps {
  settings: DashboardSettings
  media: File | null
  points: Point[]
  onChange: (points: Point[]) => void
}

export function Fence({ settings, media, points, onChange }: FenceProps) {
  const [reference, setReference] = useState<Blob | null>(null)
  const [error, setError] = useState<string>('')
  const [loading, setLoading] = useState<boolean>(false)
  const url = useObjectUrl(reference)
  const dialog = useRef<HTMLDialogElement>(null)

  async function loadFrame() {
    setLoading(true)
    setError('')
    try {
      setReference(await post<Blob>('/api/live/reference', settings, media))
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : 'Could not read a frame from this source.')
    } finally {
      setLoading(false)
    }
  }

  function addPoint(event: MouseEvent<SVGSVGElement>) {
    if (points.length >= 16) return
    const box = event.currentTarget.getBoundingClientRect()
    onChange([...points, [(event.clientX - box.left) / box.width, (event.clientY - box.top) / box.height]])
  }

  function applyCoordinates(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const value = new FormData(event.currentTarget).get('coordinates')
    if (typeof value !== 'string') {
      setError('Enter the fence points as x,y percentages.')
      return
    }
    const rows = value.trim().split('\n').filter(Boolean)
    const next: Point[] = rows.map(row => {
      const [x, y] = row.split(',').map(part => Number(part.trim()) / 100)
      return [x, y] as Point
    })
    if (next.length < 3 || next.length > 16 || next.some(pair =>
      pair.length !== 2 || pair.some(n => !Number.isFinite(n) || n < 0 || n > 1))) {
      setError('Enter 3 to 16 x,y pairs, one pair per line, as percentages from 0 to 100.')
      return
    }
    setError('')
    onChange(next)
  }

  return <section className="fence-tools" aria-label="Virtual fence editor">
    <div className="section-head">
      <h3>Virtual fence</h3>
      <span className="muted small">{points.length ? points.length + ' points' : 'Off'}</span>
    </div>
    <p className="muted small">Click 3 to 16 points in order around the area. Keep both sides visible.</p>
    <button type="button" className="secondary" onClick={loadFrame}
      disabled={loading || (settings.source === 'replay' && !media)
        || (settings.source === 'rtsp' && !settings.rtsp && !settings.rtsp_source)}>
      {loading ? 'Reading frame…' : 'Load reference frame'}
    </button>
    {url && <button type="button" className="secondary open-editor" onClick={() => dialog.current?.showModal()}>
      Open fence editor
    </button>}
    <dialog ref={dialog} aria-label="Draw the virtual fence">
      <div className="section-head"><h2>Draw the virtual fence</h2>
        <button type="button" onClick={() => dialog.current?.close()}>Done</button></div>
      <div className="fence-frame">
        {url && <img src={url} alt="Reference frame for the virtual fence" />}
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true" onClick={addPoint}>
          <polygon points={points.map(pair => pair.map(value => value * 100).join(',')).join(' ')} />
          {points.map(([x, y], i) => <circle key={i} cx={100 * x} cy={100 * y} r=".65" />)}
        </svg>
      </div>
      <div className="section-head"><p>{points.length} points</p>
        <button type="button" className="secondary" disabled={!points.length}
          onClick={() => onChange(points.slice(0, -1))}>Undo point</button></div>
    </dialog>
    {points.length > 0 && <div className="button-row">
      <button type="button" className="secondary" onClick={() => onChange(points.slice(0, -1))}>Undo point</button>
      <button type="button" className="secondary" onClick={() => onChange([])}>Clear fence</button>
    </div>}
    <details><summary>Enter coordinates</summary>
      <form onSubmit={applyCoordinates}>
        <label>Points (x,y in percent)
          <textarea key={JSON.stringify(points)} name="coordinates" rows={4}
            defaultValue={points.map(pair => pair.map(n => (n * 100).toFixed(2)).join(', ')).join('\n')} />
        </label>
        <button className="secondary">Apply coordinates</button>
      </form>
    </details>
    {error && <p role="alert" className="caution">{error}</p>}
  </section>
}
