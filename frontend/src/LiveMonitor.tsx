import { useEffect, useRef, useState } from 'react'
import { post, usePoll } from './api'
import { Decision, seconds } from './Decision'
import { Fence } from './Fence'
import { CameraProfiles } from './CameraProfiles'
import { defaults, FenceRules, FileInput, Journey, type JourneyStep, WatchZoneFields, zoneIsValid } from './DashboardSetup'
import type { AlertRow, DashboardSettings, DecisionRecord, Group, LiveState, TimelineDecision } from './types'

const qualityMessages: Record<string, string> = {
  too_dark: 'The watch area is too dark for reliable detection.',
  possible_obstruction: 'The watch area has very little contrast. Check the lens or lighting.',
  possible_blur: 'The image has little sharp detail. Check focus or motion blur.',
  camera_position_changed: 'The camera may have moved. Check the fence alignment.',
  scene_changed_or_blocked: 'The view has changed. Check for an obstruction or a change in lighting.',
}
const once = (_data: DecisionRecord) => true

function StatusStrip({ live }: { live: LiveState | null }) {
  const res = live?.resource_use
  return <dl className="metrics">
    <div><dt>Analyzed</dt><dd>{live?.analyzed ?? '—'}</dd></div>
    <div><dt>Alerts</dt><dd>{live?.alert_count ?? '—'}</dd></div>
    <div><dt>CPU · one core</dt><dd>{res?.process_cpu_pct != null ? res.process_cpu_pct.toFixed(0) + '%' : '—'}</dd></div>
    <div><dt>RAM</dt><dd>{res?.rss_mib != null ? res.rss_mib + ' MiB' : '—'}</dd></div>
  </dl>
}

const groupLabels: Record<Group, string> = {
  human: 'Person', livestock: 'Livestock', wild_animal: 'Wildlife', unknown: 'Other',
}

function TrackSummary({ live }: { live: LiveState | null }) {
  const detections = live?.last_result?.preview_tracks ?? []
  const tracks = detections.filter(item => item.track_id != null && item.group !== 'unknown')
  const counts = live?.last_result?.boundary_counts ?? {}
  const fenceState = live?.last_result?.explanation?.fence_state
  return <section className="track-summary-panel" aria-label="Current tracked animals and people">
    <div className="section-head"><div><h3>Tracks in the displayed frame</h3>
      <p className="quiet">Numbered labels in the picture match these IDs.</p></div>
      <span className="track-total">{tracks.length}</span></div>
    <div className="track-roster">
      {(['human', 'livestock'] as const).map(group => {
        const items = detections.filter(item => item.group === group)
        const groupTracks = tracks.filter(item => item.group === group)
        return <div className={`track-group group-${group}`} key={group}>
          <span className="group-marker" aria-hidden="true" />
          <strong>{groupLabels[group]}</strong><span>{items.length} boxes</span>
          {groupTracks.length > 0 ? <small>{groupTracks.map(item => `#${item.track_id} ${item.fence_position ?? ''}`).join(' · ')}</small>
            : items.length > 0 ? <small>Fence tracking is off or this group is not selected.</small> : null}
        </div>
      })}
      {detections.some(item => item.group === 'wild_animal') && <div className="track-group group-wild_animal">
        <span className="group-marker" aria-hidden="true" /><strong>Wildlife</strong>
        <span>{detections.filter(item => item.group === 'wild_animal').length} boxes</span>
        <small>{tracks.filter(item => item.group === 'wild_animal').map(item => `#${item.track_id}`).join(' · ') || 'Presence detection'}</small>
      </div>}
    </div>
    {Boolean(fenceState && fenceState !== 'off') && <p className="fence-counts">
      Fence: {counts.inside ?? 0} inside · {counts.edge ?? 0} near · {counts.outside ?? 0} outside
    </p>}
  </section>
}

function plainOutcome(entry: TimelineDecision): string {
  const crossings = entry.fence_events ?? []
  if (crossings.length) return `${crossings[0].label} #${crossings[0].track_id} crossed the fence.`
  const supported = entry.detections.filter(item => item.supports_zone_rule)
  if (supported.length) {
    const first = supported[0]
    return `${first.label} detected${first.track_id != null ? ` as track #${first.track_id}` : ''} in the watch zone.`
  }
  if (entry.status === 'DEGRADED VIEW') return 'The view is too dark or unclear for reliable tracking.'
  if (entry.status === 'CAMERA OFFLINE') return 'The camera stopped sending new frames.'
  return 'No supported animal or person was confirmed in the watch zone.'
}

function DecisionTimeline({ entries, selected, onSelect }: {
  entries: TimelineDecision[]
  selected: number | null
  onSelect: (entry: TimelineDecision) => void
}) {
  if (!entries.length) return <div className="timeline-empty">
    <span className="empty-mark" aria-hidden="true">◌</span>
    <strong>Waiting for the first decision</strong>
    <p>Each analyzed frame will appear here, including frames with no detections.</p>
  </div>
  return <ol className="decision-timeline" aria-label="Analyzed frame decisions" aria-live="polite">
    {[...entries].reverse().map(entry => {
      const tracks = entry.detections.filter(item => item.track_id != null)
      const event = entry.fence_events[0]
      const title = event ? `${event.status} · ${event.label} #${event.track_id}` : entry.status
      return <li className={`decision-tick ${event ? 'has-fence-event' : ''}`} key={entry.sequence}>
        <button type="button" className={`decision-tick-button ${selected === entry.sequence ? 'selected' : ''}`}
          onClick={() => onSelect(entry)} aria-expanded={selected === entry.sequence}>
          <span className="decision-time">{typeof entry.source_seconds === 'number'
            ? seconds(entry.source_seconds) : new Date(entry.timestamp_utc).toLocaleTimeString()}</span>
          <span className="decision-tick-title">{title}</span>
          <span className="decision-copy">{plainOutcome(entry)}</span>
          <span className="timeline-track-chips">
            {tracks.slice(0, 6).map((item, index) => <i className={`track-chip group-${item.group}`} key={`${item.track_id}-${index}`}>
              {groupLabels[item.group]} #{item.track_id}
            </i>)}
            {tracks.length > 6 && <i className="more-chip">+{tracks.length - 6} more</i>}
          </span>
        </button>
        {selected === entry.sequence && <div className="timeline-expanded">
          <p><strong>Decision:</strong> {entry.reason}</p>
          {entry.fence_events.map((item, index) => <p className="event-line" key={`${item.status}-${index}`}>
            <strong>{item.status}</strong> · {item.label} #{item.track_id} · {item.evidence.rule.replaceAll('_', ' ')}
          </p>)}
          {entry.detections.length > 0 && <ul>{entry.detections.map((item, index) => <li key={`${item.track_id ?? 'box'}-${index}`}>
            {item.label}{item.track_id != null ? ` #${item.track_id}` : ''} · score {item.score.toFixed(2)} ·
            {' '}{item.fence?.position ?? (item.in_zone ? 'inside watch zone' : 'outside watch zone')}
          </li>)}</ul>}
        </div>}
      </li>
    })}
  </ol>
}

function AlertShortcut({ row, selected, onSelect }: {
  row: AlertRow; selected: boolean; onSelect: () => void
}) {
  const base = '/api/live/alerts/' + row.event_id
  return <button type="button" className={`alert-shortcut ${selected ? 'selected' : ''}`} onClick={onSelect}>
    <strong>{row.status}</strong><span>{row.reason}</span>
    <time>{typeof row.source_seconds === 'number' ? seconds(row.source_seconds) : new Date(row.timestamp_utc).toLocaleTimeString()}</time>
    {row.has_entry_evidence && row.has_exit_evidence ? <div className="alert-proof-strip" aria-label="Saved entry and exit images">
      <figure><img loading="lazy" src={base + '/entry-image'} alt="Entry proof" /><figcaption>Entry</figcaption></figure>
      <figure><img loading="lazy" src={base + '/image'} alt="Exit proof" /><figcaption>Exit</figcaption></figure>
      <span className="proof-saved">Entry + exit proof saved</span>
    </div> : row.has_entry_evidence ? <div className="alert-proof-strip" aria-label="Saved entry image">
      <figure><img loading="lazy" src={base + '/entry-image'} alt="Confirmed entry proof" /><figcaption>Inside confirmed</figcaption></figure>
      <span className="proof-saved">Image proof saved</span>
    </div> : row.has_evidence ? <div className="alert-proof-strip" aria-label="Saved alert image">
      <figure><img loading="lazy" src={base + '/image'} alt="Confirmed alert proof" /><figcaption>Alert evidence</figcaption></figure>
      <span className="proof-saved">Image proof saved</span>
    </div> : <span className="proof-missing">No image proof saved</span>}
  </button>
}

export function LiveMonitor() {
  const [settings, setSettings] = useState<DashboardSettings>(defaults)
  const [media, setMedia] = useState<File | null>(null)
  const [error, setError] = useState<string>('')
  const [pending, setPending] = useState<boolean>(false)
  const [selected, setSelected] = useState<string | null>(null)
  const [selectedDecision, setSelectedDecision] = useState<DecisionRecord | null>(null)
  const [live, failure] = usePoll<LiveState>('/api/live', 800)
  const alertUrl = selected ? '/api/live/alerts/' + selected + '/explanation' : null
  const [alert, alertFailure] = usePoll<DecisionRecord>(alertUrl, 1200, once)
  const running = Boolean(live?.running || pending)
  const timelineEntries = live?.decisions ?? []
  const delivered = live?.external_alerts
  const traceStorage = live?.trace_storage
  const [fencePulse, setFencePulse] = useState<AlertRow | null>(null)
  const [notificationPermission, setNotificationPermission] = useState<NotificationPermission | 'unsupported'>(
    () => typeof Notification === 'undefined' ? 'unsupported' : Notification.permission)
  const seenAlerts = useRef<Set<string> | null>(null)
  const pulseTimer = useRef<number | null>(null)
  useEffect(() => {
    if (!live) return
    const prior = seenAlerts.current
    seenAlerts.current = new Set(live.alerts.map(row => row.event_id))
    if (!prior) return
    const unseen = live.alerts.filter(row => !prior.has(row.event_id)
      && ['PERSON IN FENCE', 'ANIMAL EXIT', 'PERSON EXIT'].includes(row.status))
    if (!unseen.length) return
    setFencePulse(unseen[0])
    if (pulseTimer.current !== null) window.clearTimeout(pulseTimer.current)
    pulseTimer.current = window.setTimeout(() => setFencePulse(null), 5000)
    if (typeof Notification !== 'undefined' && Notification.permission === 'granted') {
      for (const alert of [...unseen].reverse()) {
        new Notification(`Fence event · ${alert.status}`, {
          body: alert.reason || 'A confirmed fence event was recorded.',
          tag: alert.event_id,
        })
      }
    }
  }, [live])
  useEffect(() => () => {
    if (pulseTimer.current !== null) window.clearTimeout(pulseTimer.current)
  }, [])
  function update<K extends keyof DashboardSettings>(key: K, value: DashboardSettings[K]) {
    setSettings(previous => ({
    ...previous, ...(key === 'source' || key === 'index' ? { boundary: [], track_detail: false } : {}), [key]: value,
    ...(key === 'boundary' && Array.isArray(value) && value.length < 3 ? { track_detail: false } : {}),
    }))
  }
  const state = live?.state ?? 'CONNECTING'
  const current = live?.last_result
  const warnings = current?.explanation.quality?.warnings ?? []
  const sourceReady = settings.source === 'webcam' ||
    (settings.source === 'rtsp' && Boolean(settings.rtsp_source || settings.rtsp.trim())) ||
    (settings.source === 'replay' && Boolean(media))
  const fenceReady = settings.boundary.length === 0 || settings.boundary.length >= 3
  const boundsReady = zoneIsValid(settings)
  const canStart = sourceReady && fenceReady && boundsReady && Boolean(live) && !running
  const startHint = !sourceReady ? settings.source === 'replay' ? 'Choose a recording file.' : 'Enter the authorized camera stream URL.'
    : !fenceReady ? 'Finish the fence or clear its partial points.'
      : !boundsReady ? 'Fix the watch-zone bounds so left is before right and top is before bottom.'
        : running ? 'Feed is running. Check the preview and recent alerts.' : 'Ready. Start the feed to see detections.'
  const journey: JourneyStep[] = [
    {title: 'Choose an input', detail: settings.source === 'webcam' ? 'Host webcam selected.' :
      settings.source === 'rtsp' ? 'CCTV / RTSP selected.' : media ? media.name : 'Select a recording file.',
    state: settings.source === 'replay' && !media ? 'next' : 'done'},
    {title: 'Set the area', detail: !boundsReady ? 'Correct the watch-zone bounds.' :
      settings.boundary.length >= 3 ? 'Fence saved for crossing alerts.' :
        'Fence is optional; the watch zone can still report presence.',
    state: !boundsReady ? 'next' : settings.boundary.length >= 3 ? 'done' : settings.boundary.length ? 'next' : 'optional'},
    {title: 'Start and check the feed', detail: live?.preview_url ? 'A camera frame is arriving.' : 'Start to check the camera connection.',
    state: live?.preview_url ? 'done' : running ? 'ready' : 'next'},
    {title: 'Review the evidence', detail: selected ? 'Alert evidence is open.' : live?.alerts?.length ? 'Select an alert to inspect its reason.' : 'Alerts and evidence appear here.',
    state: selected || live?.alerts?.length ? 'ready' : 'next'},
  ]

  async function control(action: 'start' | 'stop') {
    setError('')
    setPending(true)
    try {
      await post<{ state: string }>('/api/live/' + action, action === 'start' ? settings : null,
        action === 'start' && settings.source === 'replay' ? media : null)
      if (action === 'start') {
        setSelected(null)
        setSelectedDecision(null)
      }
    } catch (problem) {
      setError(problem instanceof Error ? problem.message : 'The feed could not be started.')
    } finally {
      setPending(false)
    }
  }

  return <div className="workspace">
    <aside className="panel setup"><h2>Feed setup</h2>
      <Journey steps={journey} />
      <fieldset className="settings" disabled={running}>
        <label>Source<select aria-label="Source" value={settings.source} onChange={e => update('source', e.target.value as DashboardSettings['source'])}>
          <option value="webcam">Host webcam</option><option value="rtsp">CCTV / RTSP</option>
          <option value="replay">Replay a recording</option>
        </select></label>
        {settings.source === 'webcam' && <label>Camera index
          <input type="number" min="0" max="99" value={settings.index}
            onChange={e => update('index', Number(e.target.value))} /></label>}
        {settings.source === 'rtsp' && !settings.rtsp_source && <label>Authorized stream URL
          <input type="password" autoComplete="off" placeholder="rtsp://camera/stream" value={settings.rtsp}
            onChange={e => update('rtsp', e.target.value)} /></label>}
        {settings.source === 'replay' && <FileInput video onChange={file => { setMedia(file); update('boundary', []) }} />}
        <label>CPU profile<select value={settings.profile} onChange={e => update('profile', e.target.value as DashboardSettings['profile'])}>
          <option>Low power</option><option>Balanced</option>
        </select></label>
        <label className="check"><input type="checkbox" checked={settings.detail}
          onChange={e => update('detail', e.target.checked)} /> Scan small subjects when budget allows</label>
        <WatchZoneFields bounds={settings.watch_zone} onChange={bounds => update('watch_zone', bounds)} />
        {!running && <Fence key={settings.source + settings.index + settings.rtsp + settings.rtsp_source + media?.name}
          settings={settings} media={media} points={settings.boundary} onChange={points => update('boundary', points)} />}
        {settings.boundary.length >= 3 && <FenceRules settings={settings} update={update} />}
        <CameraProfiles settings={settings} change={setSettings} />
      </fieldset>
      <div className="button-row">
        <button onClick={() => control('start')} disabled={!canStart}>Start feed</button>
        <button className="secondary" onClick={() => control('stop')} disabled={!live?.running || pending}>Stop</button>
      </div>
      <p className="helper-copy" role="status">{startHint}</p>
      {(error || failure) && <p className="caution" role="alert">{error || failure}</p>}
    </aside>

    <section className="panel stage" aria-label="Live evidence">
      <div className="section-head"><h2>{selected ? 'Alert evidence' : 'Camera preview'}</h2>
        <span className="feed-state"><i className={running ? 'active' : ''} />{state}</span></div>
      <div className="notification-control">
        {notificationPermission === 'granted' ? <span className="notification-enabled">Desktop alerts enabled</span>
          : notificationPermission === 'unsupported' ? <span>Desktop alerts are not supported in this browser.</span>
          : notificationPermission === 'denied' ? <span>Notifications are blocked in browser settings.</span>
            : <button type="button" className="secondary" onClick={async () => {
              if (typeof Notification !== 'undefined') setNotificationPermission(await Notification.requestPermission())
            }}>Enable desktop alerts</button>}
        <span className="notification-help">For confirmed fence entries and exits while the dashboard is open.</span>
        {delivered && typeof delivered.delivered === 'number' && <span>
          Server delivery · {delivered.delivered} acknowledged · {delivered.queued ?? 0} queued · {delivered.failed ?? 0} failed · {delivered.dropped ?? 0} dropped
        </span>}
      </div>
      <div className={`media-view ${!selected && fencePulse ? 'fence-alert-active' : ''}`}>
      {!selected && fencePulse && <div className="fence-alert-banner" role="alert" aria-live="assertive">
        <strong>FENCE EVENT CONFIRMED · {fencePulse.status}</strong>
        <span>{fencePulse.reason}</span>
      </div>}
      {selected && alert?.entry_evidence && alert.exit_evidence?.image ? <div className="proof-pair">
          <figure className="proof-card">
            <img alt={`Track ${alert.entry_evidence.track_id} at fence entry`} src={'/api/live/alerts/' + selected + '/entry-image'} />
            <figcaption><strong>Entry confirmed</strong><time>{alert.entry_evidence.source_seconds != null
              ? seconds(alert.entry_evidence.source_seconds) : new Date(alert.entry_evidence.timestamp_utc).toLocaleTimeString()}</time></figcaption>
          </figure>
          <figure className="proof-card">
            <img alt={`Track ${alert.exit_evidence.track_id ?? alert.entry_evidence.track_id} crossing out of the fence`}
              src={'/api/live/alerts/' + selected + '/image'} />
            <figcaption><strong>Exit confirmed</strong><time>{typeof alert.exit_evidence.source_seconds === 'number'
              ? seconds(alert.exit_evidence.source_seconds) : new Date(alert.exit_evidence.timestamp_utc).toLocaleTimeString()}</time></figcaption>
          </figure>
        </div>
        : selected && alert?.sample ? <img alt="Saved image for the selected alert" src={'/api/live/alerts/' + selected + '/image'} />
          : selected ? <p>{alert ? 'This alert has no saved image.' : 'Loading alert evidence…'}</p>
          : live?.preview_url ? <img alt="Latest annotated camera frame" src={live.preview_url} />
          : <p>{running ? 'Waiting for the first camera frame.' : 'Start a feed to view detections.'}</p>}
      </div>
      {current && !selected && <p className="media-caption">{current.reason}{current.preview_source_seconds != null
        ? ' · Preview at ' + seconds(current.preview_source_seconds) : ''}</p>}
      {selected && <button className="secondary return" onClick={() => setSelected(null)}>Return to live preview</button>}
      {state === 'ERROR' && <p className="caution" role="alert">The worker could not start or read the feed. Check the source, camera permissions, and configured model.</p>}
      {activeWarning(state) && <p className="caution">Waiting for fresh frames. The preview may be stale.</p>}
      {traceStorage && traceStorage.state !== 'writing' && <p className="caution" role="status">
        Timeline file writes paused. {traceStorage.omitted_decisions} samples were omitted from the file.
      </p>}
      {warnings.length > 0 && !selected && <div className="caution" role="status">
        <strong>Check camera view</strong>
        <ul className="camera-warnings">{warnings.map(warning => <li key={warning}>{qualityMessages[warning] ?? warning}</li>)}</ul>
      </div>}
      {selected && alertFailure && <p className="caution" role="alert">{alertFailure}</p>}
      <StatusStrip live={live} />
      <TrackSummary live={live} />
      <div className="section-head timeline-head"><div><h3>Decision timeline</h3>
        <p className="quiet">Frame-by-frame reasons and track changes.</p></div>
        <div className="download-actions"><a href="/api/live/decisions.jsonl" download>Full timeline</a>
          <a href="/api/live/alerts.csv" download>Alerts CSV</a></div></div>
      <details className="timeline-collapsible">
        <summary><strong>Frame decisions</strong><span>{timelineEntries.length} recent samples</span></summary>
        <div className="timeline-scroll">
          <DecisionTimeline entries={timelineEntries} selected={selectedDecision?.sequence ?? null}
            onSelect={entry => { setSelected(null); setSelectedDecision(entry) }} />
        </div>
      </details>
      {live?.alerts.length ? <div className="alert-shortcuts">
        <p className="quiet">Confirmed alerts</p>
        {live.alerts.slice(0, 6).map(row => <AlertShortcut key={row.event_id} row={row}
          selected={selected === row.event_id} onSelect={() => { setSelected(row.event_id); setSelectedDecision(null) }} />)}
      </div> : null}
    </section>

    <Decision data={selected ? alert : selectedDecision ?? current?.explanation} rawUrl={alertUrl}
      imageUrl={selected && alert?.event_id === selected && alert.sample
        ? '/api/live/alerts/' + selected + '/image' : undefined} />
  </div>
}

function activeWarning(state: string | undefined) {
  return state === 'RECONNECTING' || state === 'STALE'
}
