import { useRef, useState } from 'react'
import { api, post, usePoll } from './api'
import { Decision, Sensitivity, seconds } from './Decision'
import { Fence } from './Fence'
import { defaults, FenceRules, FileInput, Journey, type JourneyStep, WatchZoneFields, zoneIsValid } from './DashboardSetup'
import type { DashboardSettings, DecisionRecord, JobState, OfflineResult, SensitivityTrace } from './types'

export type OfflineMode = 'photo' | 'video'
const finished = (data: JobState) => data.state !== 'analyzing'
export function OfflineReview({ mode, jobId, setJob }: { mode: OfflineMode; jobId?: string; setJob: (id: string) => void }) {
  const [media, setMedia] = useState<File | null>(null)
  const [settings, setSettings] = useState<DashboardSettings>({ ...defaults, source: 'replay' })
  const [pending, setPending] = useState<boolean>(false)
  const [error, setError] = useState<string>('')
  const [sample, setSample] = useState<DecisionRecord | null>(null)
  const [overlay, setOverlay] = useState<boolean>(false)
  const player = useRef<HTMLVideoElement | null>(null)
  const sampleRequest = useRef<number>(0)
  const video = mode === 'video'
  const path = jobId ? `/api/jobs/${jobId}` : null
  const [job, failure] = usePoll<JobState>(path, 600, finished)
  const running = pending || Boolean(jobId && (!job || job.state === 'analyzing'))
  const result: OfflineResult | null = job?.state === 'complete' ? job.result ?? null : null
  const decision = sample ?? result?.explanation ?? result?.last_explanation
  const decisionImageUrl = video
    ? path && typeof decision?.source_seconds === 'number' ? path + '/sample-image?at=' + decision.source_seconds : undefined
    : result?.media_url
  function update<K extends keyof DashboardSettings>(key: K, value: DashboardSettings[K]) {
    setSettings(previous => ({ ...previous, [key]: value }))
  }
  const fenceReady = settings.boundary.length === 0 || settings.boundary.length >= 3
  const boundsReady = zoneIsValid(settings)
  const canAnalyze = Boolean(media) && fenceReady && boundsReady && !running
  const reviewReady = video ? Boolean(result) : Boolean(result?.media_url)
  const journey: JourneyStep[] = [
    {title: 'Choose media', detail: media ? media.name : `Select a ${video ? 'recording' : 'photo'}.`,
      state: media ? 'done' : 'next'},
    {title: video ? 'Set a fence if needed' : 'Choose detail options', detail: !boundsReady
      ? 'Correct the watch-zone bounds.' : video
        ? settings.boundary.length >= 3 ? 'Fence crossing review is enabled.' : 'Optional for presence and detection review.'
        : 'Overlapping scans are optional for small subjects.',
      state: !boundsReady ? 'next' : video && settings.boundary.length >= 3 ? 'done' : 'optional'},
    {title: video ? 'Analyze recording' : 'Analyze image', detail: result ? 'Analysis is complete.' : 'Processing runs on this computer.',
      state: result ? 'done' : running ? 'ready' : media ? 'ready' : 'next'},
    {title: 'Inspect evidence', detail: result ? 'Open an event or decision trace.' : 'Boxes and decision details appear after analysis.',
      state: reviewReady ? 'ready' : 'next'},
  ]

  async function start() {
    setPending(true)
    setError('')
    setSample(null)
    setOverlay(false)
    ++sampleRequest.current
    try {
      const next = await post<{ id: string }>(`/api/jobs/${mode}`, settings, media)
      setJob(next.id)
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : 'Media analysis could not start.')
    } finally {
      setPending(false)
    }
  }

  async function inspectAt(time?: number, seek = false) {
    if (!path || typeof time !== 'number' || !Number.isFinite(time)) return
    if (seek && player.current) player.current.currentTime = time
    const request = ++sampleRequest.current
    try {
      const data = await api<DecisionRecord>(`${path}/sample?at=${time}`)
      if (request === sampleRequest.current) setSample(data)
    } catch (problem) {
      if (request === sampleRequest.current) setError(problem instanceof Error ? problem.message : 'The selected frame could not be loaded.')
    }
  }

  return <div className="workspace">
    <aside className="panel setup"><h2>{video ? 'Recording setup' : 'Image setup'}</h2>
      <Journey steps={journey} />
      <fieldset className="settings" disabled={running}>
        <FileInput video={video} onChange={file => { setMedia(file); update('boundary', []) }} />
        <label className="check"><input type="checkbox" checked={settings.detail}
          onChange={e => update('detail', e.target.checked)} /> Scan overlapping tiles</label>
        <WatchZoneFields bounds={settings.watch_zone} onChange={bounds => update('watch_zone', bounds)} />
        {video ? <>
          <label>Requested samples per second<input type="number" min="1" max="30" step="0.5"
            value={settings.sample_fps} onChange={e => update('sample_fps', Number(e.target.value))} /></label>
          <label>Duration cap in seconds (0 = full recording)<input type="number" min="0" max="900"
            value={settings.max_seconds} onChange={e => update('max_seconds', Number(e.target.value))} /></label>
          <Fence key={media?.name} settings={settings} media={media} points={settings.boundary}
            onChange={points => update('boundary', points)} />
          {settings.boundary.length >= 3 && <FenceRules settings={settings} update={update} />}
        </> : <label className="check"><input type="checkbox" checked={settings.probe}
          onChange={e => update('probe', e.target.checked)} /> Test sensitivity of the strongest animal box</label>}
      </fieldset>
      <button onClick={start} disabled={!canAnalyze}>
        {video ? 'Analyze recording' : 'Analyze image'}</button>
      <p className="helper-copy" role="status">{!media ? `Choose a ${video ? 'recording' : 'photo'} to begin.` :
        !fenceReady ? 'Finish the fence or clear its partial points.' :
          !boundsReady ? 'Fix the watch-zone bounds so left is before right and top is before bottom.' :
            running ? 'Analysis is running on this computer.' : 'Ready to analyze. Review the boxes and decision evidence when it finishes.'}</p>
      {(error || failure || job?.error) && <p className="caution" role="alert">{error || failure || job?.error}</p>}
    </aside>

    <section className="panel stage" aria-label="Analysis evidence">
      <div className="section-head"><h2>{video ? 'Recording evidence' : 'Image evidence'}</h2>
        {result && <a href={result.media_url} download>Download media</a>}</div>
      <div className="media-view">
        {running ? <p role="status">Analyzing on the local CPU… {(job?.progress ?? 0) > 0 ? Math.round((job?.progress ?? 0) * 100) + '%' : ''}</p>
          : result ? video ? <video ref={player} controls preload="metadata" src={result.media_url}
            onSeeked={e => inspectAt(e.currentTarget.currentTime)} />
            : <img alt={overlay ? 'Occlusion sensitivity overlay on the selected animal' : 'Annotated image'}
              src={overlay ? result.sensitivity_url : result.media_url} />
          : <p>Choose a {video ? 'recording' : 'photo'} to start.</p>}
      </div>
      {result && <div className="media-actions">
        <a href={result.activity_url} download>Activity CSV</a>
        {result.sensitivity_url && <button type="button" className="secondary" onClick={() => setOverlay(!overlay)}>
          {overlay ? 'Show detections' : 'Show sensitivity overlay'}</button>}
        {video && <button type="button" className="secondary" onClick={() => inspectAt(player.current?.currentTime)}>
          Inspect displayed time</button>}
      </div>}
      {result && !video && Boolean(result.explanation?.sensitivity) &&
        <Sensitivity trace={result.explanation?.sensitivity as SensitivityTrace} />}
      {result && video && <>
        <p className="muted">{result.frames_processed} analyzed samples · {(result.analyzed_fps ?? 0).toFixed(2)} samples/s</p>
        <h3>Fence events</h3>
        {result.fence_event_count > result.fence_events.length && <p className="muted small">
          Showing the last {result.fence_events.length} of {result.fence_event_count} events. Download the trace for all samples.
        </p>}
        {result.fence_events.length ? <ul className="timeline">{result.fence_events.map((event, i) => <li key={i}>
          <button className="timeline-row" onClick={() => inspectAt(event.source_seconds, true)}>
            <span><strong>{event.status}</strong><small>{event.label} #{event.track_id}</small></span>
            <span className="mono">{seconds(event.source_seconds)}</span>
          </button>
        </li>)}</ul> : <p className="muted small">No confirmed fence events.</p>}
        <h3>Wildlife intervals</h3>
        {result.wildlife_event_count > result.wildlife_events.length && <p className="muted small">
          Showing the last {result.wildlife_events.length} of {result.wildlife_event_count} intervals. Download the activity CSV for all samples.
        </p>}
        {result.wildlife_events.length ? <ul className="timeline">{result.wildlife_events.map(event => <li key={event.event}>
          <button className="timeline-row" onClick={() => inspectAt(event.first_seen_s, true)}>
            <span>Wildlife interval {event.event}</span>
            <span className="mono">{seconds(event.first_seen_s)} to {seconds(event.last_seen_s)}</span>
          </button>
        </li>)}</ul> : <p className="muted small">No confirmed wildlife in the watch zone.</p>}
      </>}
    </section>

    <Decision data={decision} rawUrl={result?.explanation_url} imageUrl={decisionImageUrl} />
  </div>
}
