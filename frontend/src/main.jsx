import { useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { api, post, usePoll } from './api'
import { Decision, seconds } from './Decision'
import { Fence } from './Fence'
import './styles.css'

const VIDEO = '.mp4,.mov,.avi,.webm'
const PHOTO = '.jpg,.jpeg,.png'
const tabNames = { live: 'Live monitor', photo: 'Photo review', video: 'Recording review' }
const groups = { wild_animal: 'Wildlife', livestock: 'Livestock', human: 'People' }
const finished = data => data.state !== 'analyzing'
const once = () => true

function FileInput({ video, onChange }) {
  return <label>{video ? 'Recording file' : 'Image file'}
    <input type="file" accept={video ? VIDEO : PHOTO} onChange={e => onChange(e.target.files[0])} />
  </label>
}

function FenceRules({ settings, update }) {
  return <>
    <label>Exit confirmation<select value={settings.arming} onChange={e => update('arming', e.target.value)}>
      <option value="strict">Strict</option><option value="adaptive">Adaptive</option>
    </select></label>
    <fieldset className="groups"><legend>Fence tracking groups</legend>
      {Object.entries(groups).map(([key, label]) => <label className="check" key={key}>
        <input type="checkbox" checked={settings.groups.includes(key)} onChange={e =>
          update('groups', e.target.checked ? [...settings.groups, key] : settings.groups.filter(value => value !== key))} />
        {label}
      </label>)}
    </fieldset>
  </>
}

function WatchZoneFields({ bounds, onChange }) {
  const sides = ['Left', 'Top', 'Right', 'Bottom']
  const current = bounds ?? [0, 0, 1, 1]
  return <details>
    <summary>Watch-zone bounds</summary>
    <div className="zone-fields">
      {sides.map((side, i) => <label key={side}>{side} (%)
        <input type="number" min="0" max="100" value={Math.round(current[i] * 100)}
          onChange={e => onChange(current.map((value, index) => index === i ? Number(e.target.value) / 100 : value))} />
      </label>)}
    </div>
  </details>
}

const defaults = { source: 'webcam', index: 0, profile: 'Low power', rtsp: '', detail: false,
  arming: 'strict', boundary: [], groups: ['wild_animal', 'livestock'], sample_fps: 5, max_seconds: 0, probe: false }

function StatusStrip({ live }) {
  const res = live?.resource_use
  return <dl className="metrics">
    <div><dt>Analyzed</dt><dd>{live?.analyzed ?? '—'}</dd></div>
    <div><dt>Alerts</dt><dd>{live?.alert_count ?? '—'}</dd></div>
    <div><dt>CPU · one core</dt><dd>{res?.process_cpu_pct != null ? res.process_cpu_pct.toFixed(0) + '%' : '—'}</dd></div>
    <div><dt>RAM</dt><dd>{res?.rss_mib != null ? res.rss_mib + ' MiB' : '—'}</dd></div>
  </dl>
}

function Live() {
  const [settings, setSettings] = useState(defaults)
  const [media, setMedia] = useState(null)
  const [error, setError] = useState('')
  const [pending, setPending] = useState(false)
  const [selected, setSelected] = useState(null)
  const [live, failure] = usePoll('/api/live', 800)
  const alertUrl = selected ? '/api/live/alerts/' + selected + '/explanation' : null
  const [alert, alertFailure] = usePoll(alertUrl, 1200, once)
  const running = live?.running || pending
  const update = (key, value) => setSettings(previous => ({
    ...previous, ...(key === 'source' || key === 'index' || key === 'rtsp' ? { boundary: [] } : {}), [key]: value,
  }))
  const state = live?.state ?? 'CONNECTING'
  const current = live?.last_result

  async function control(action) {
    setError('')
    setPending(true)
    try {
      await post('/api/live/' + action, action === 'start' ? settings : null,
        action === 'start' && settings.source === 'replay' ? media : null)
      if (action === 'start') setSelected(null)
    } catch (problem) {
      setError(problem.message)
    } finally {
      setPending(false)
    }
  }

  return <div className="workspace">
    <aside className="panel setup"><h2>Feed setup</h2>
      <fieldset className="settings" disabled={running}>
        <label>Source<select aria-label="Source" value={settings.source} onChange={e => update('source', e.target.value)}>
          <option value="webcam">Host webcam</option><option value="rtsp">CCTV / RTSP</option>
          <option value="replay">Replay a recording</option>
        </select></label>
        {settings.source === 'webcam' && <label>Camera index
          <input type="number" min="0" max="99" value={settings.index}
            onChange={e => update('index', Number(e.target.value))} /></label>}
        {settings.source === 'rtsp' && <label>Authorized stream URL
          <input type="password" autoComplete="off" placeholder="rtsp://camera/stream" value={settings.rtsp}
            onChange={e => update('rtsp', e.target.value)} /></label>}
        {settings.source === 'replay' && <FileInput video onChange={file => { setMedia(file); update('boundary', []) }} />}
        <label>CPU profile<select value={settings.profile} onChange={e => update('profile', e.target.value)}>
          <option>Low power</option><option>Balanced</option>
        </select></label>
        <label className="check"><input type="checkbox" checked={settings.detail}
          onChange={e => update('detail', e.target.checked)} /> Scan small subjects when budget allows</label>
        <WatchZoneFields bounds={settings.watch_zone} onChange={bounds => update('watch_zone', bounds)} />
        {!running && <Fence key={settings.source + settings.index + settings.rtsp + media?.name}
          settings={settings} media={media} points={settings.boundary} onChange={points => update('boundary', points)} />}
        {settings.boundary.length >= 3 && <FenceRules settings={settings} update={update} />}
      </fieldset>
      <div className="button-row">
        <button onClick={() => control('start')} disabled={running || !live ||
          (settings.source === 'rtsp' && !settings.rtsp) || (settings.source === 'replay' && !media) ||
          (settings.boundary.length > 0 && settings.boundary.length < 3)}>Start feed</button>
        <button className="secondary" onClick={() => control('stop')} disabled={!live?.running || pending}>Stop</button>
      </div>
      {(error || failure) && <p className="caution" role="alert">{error || failure}</p>}
    </aside>

    <section className="panel stage" aria-label="Live evidence">
      <div className="section-head"><h2>{selected ? 'Alert evidence' : 'Camera preview'}</h2>
        <span className="feed-state"><i className={running ? 'active' : ''} />{state}</span></div>
      <div className="media-view">
        {selected && alert?.sample ? <img alt="Saved image for the selected alert" src={'/api/live/alerts/' + selected + '/image'} />
          : selected ? <p>{alert ? 'This alert has no saved image.' : 'Loading alert evidence…'}</p>
          : live?.preview_url ? <img alt="Latest annotated camera frame" src={live.preview_url} />
          : <p>{running ? 'Waiting for the first camera frame.' : 'Start a feed to view detections.'}</p>}
      </div>
      {current && !selected && <p className="media-caption">{current.reason}{current.preview_source_seconds != null
        ? ' · Preview at ' + seconds(current.preview_source_seconds) : ''}</p>}
      {selected && <button className="secondary return" onClick={() => setSelected(null)}>Return to live preview</button>}
      {state === 'ERROR' && <p className="caution" role="alert">The worker could not start or read the feed. Check the source, camera permissions, and configured model.</p>}
      {activeWarning(state) && <p className="caution">Waiting for fresh frames. The preview may be stale.</p>}
      {selected && alertFailure && <p className="caution" role="alert">{alertFailure}</p>}
      <StatusStrip live={live} />
      <div className="section-head timeline-head"><h3>Recent alerts</h3>
        {live?.alerts.length > 0 && <a href="/api/live/alerts.csv" download>Download CSV</a>}</div>
      {live?.alerts.length ? <ul className="timeline">{live.alerts.map(row => <li key={row.event_id}>
        <button type="button" className={'timeline-row' + (selected === row.event_id ? ' selected' : '')}
          onClick={() => setSelected(row.event_id)}>
          <span><strong>{row.status}</strong><small>{row.reason}</small></span>
          <span className="mono">{row.source_seconds === '' ? new Date(row.timestamp_utc).toLocaleTimeString() : seconds(row.source_seconds)}</span>
        </button>
      </li>)}</ul> : <p className="muted small">No alerts recorded in this session.</p>}
    </section>

    <Decision data={selected ? alert : current?.explanation} rawUrl={alertUrl} />
  </div>
}

function activeWarning(state) {
  return state === 'RECONNECTING' || state === 'STALE'
}

function Sensitivity({ trace }) {
  if (!trace) return null
  return <details className="sensitivity">
    <summary>Detector sensitivity test</summary>
    {trace.skipped ? <p>{trace.skipped}</p> : <>
      <p>Each cell was masked separately. Darker red marks a larger score drop. Orange marks a box with no matching detection.</p>
      <p>This tests response to artificial masks. It does not establish what the model learned.</p>
      <p>Target: {trace.label} · Baseline score {trace.baseline_score.toFixed(2)}</p>
      <ol>{trace.cells.map((cell, index) => <li key={index}>Cell {index + 1} · {cell.matched_score == null
        ? 'No matching box' : 'Score ' + cell.matched_score.toFixed(2) + ' · drop ' + cell.score_drop.toFixed(2)}</li>)}</ol>
    </>}
  </details>
}

function Offline({ mode, jobId, setJob }) {
  const [media, setMedia] = useState(null)
  const [settings, setSettings] = useState({ ...defaults, source: 'replay' })
  const [pending, setPending] = useState(false)
  const [error, setError] = useState('')
  const [sample, setSample] = useState(null)
  const [overlay, setOverlay] = useState(false)
  const player = useRef(null)
  const sampleRequest = useRef(0)
  const video = mode === 'video'
  const path = jobId ? '/api/jobs/' + jobId : null
  const [job, failure] = usePoll(path, 600, finished)
  const running = pending || Boolean(jobId && (!job || job.state === 'analyzing'))
  const result = job?.state === 'complete' ? job.result : null
  const update = (key, value) => setSettings(previous => ({ ...previous, [key]: value }))

  async function start() {
    setPending(true)
    setError('')
    setSample(null)
    setOverlay(false)
    ++sampleRequest.current
    try {
      const next = await post('/api/jobs/' + mode, settings, media)
      setJob(next.id)
    } catch (problem) {
      setError(problem.message)
    } finally {
      setPending(false)
    }
  }

  async function inspectAt(time, seek = false) {
    if (!path || !Number.isFinite(time)) return
    if (seek && player.current) player.current.currentTime = time
    const request = ++sampleRequest.current
    try {
      const data = await api(path + '/sample?at=' + time)
      if (request === sampleRequest.current) setSample(data)
    } catch (problem) {
      if (request === sampleRequest.current) setError(problem.message)
    }
  }

  return <div className="workspace">
    <aside className="panel setup"><h2>{video ? 'Recording setup' : 'Image setup'}</h2>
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
      <button onClick={start} disabled={!media || running || (settings.boundary.length > 0 && settings.boundary.length < 3)}>
        {video ? 'Analyze recording' : 'Analyze image'}</button>
      {(error || failure || job?.error) && <p className="caution" role="alert">{error || failure || job.error}</p>}
    </aside>

    <section className="panel stage" aria-label="Analysis evidence">
      <div className="section-head"><h2>{video ? 'Recording evidence' : 'Image evidence'}</h2>
        {result && <a href={result.media_url} download>Download media</a>}</div>
      <div className="media-view">
        {running ? <p role="status">Analyzing on the local CPU… {job?.progress > 0 ? Math.round(job.progress * 100) + '%' : ''}</p>
          : result ? video ? <video ref={player} controls preload="metadata" src={result.media_url}
            onSeeked={e => inspectAt(e.target.currentTime)} />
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
      {result && !video && <Sensitivity trace={result.explanation?.sensitivity} />}
      {result && video && <>
        <p className="muted">{result.frames_processed} analyzed samples · {result.analyzed_fps.toFixed(2)} samples/s</p>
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

    <Decision data={sample ?? result?.explanation ?? result?.last_explanation} rawUrl={result?.explanation_url} />
  </div>
}

function App() {
  const [tab, setTab] = useState('live')
  const [jobs, setJobs] = useState({})
  return <>
    <header className="topbar">
      <div className="brand"><span className="brand-mark" aria-hidden="true"><i /></span> Wildlife Watch Zone</div>
      <nav aria-label="Dashboard sections">
        {Object.entries(tabNames).map(([key, title]) => <button key={key} type="button"
          aria-current={tab === key ? 'page' : undefined} onClick={() => setTab(key)}>{title}</button>)}
      </nav>
    </header>
    <main>
      <div className="heading"><h1>{tabNames[tab]}</h1>
        <p>{tab === 'live' ? 'Monitor a camera and review the evidence for each alert.'
          : tab === 'photo' ? 'Inspect detections, small subjects, and the evidence behind the watch-zone decision.'
            : 'Review sampled video, fence events, and the decision timeline.'}</p></div>
      {tab === 'live' ? <Live /> : <Offline key={tab} mode={tab} jobId={jobs[tab]}
        setJob={id => setJobs(previous => ({ ...previous, [tab]: id }))} />}
    </main>
  </>
}

createRoot(document.getElementById('root')).render(<App />)
