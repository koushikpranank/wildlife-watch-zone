const labels = { human: 'People', livestock: 'Livestock', wild_animal: 'Wildlife', unknown: 'Unmapped' }
export const readable = (text) => text?.replaceAll('_', ' ').replace(/^./, c => c.toUpperCase())
export const seconds = (time) => typeof time === 'number' ? time.toFixed(2) + ' s' : '—'
const score = (value) => Number(value).toFixed(2)
const rules = {
  strict_exit: 'An armed track had enough consecutive outside observations.',
  adaptive_outward: 'The same track moved outward after a high-scoring observation near the inside edge.',
  adaptive_decisive: 'Two inside observations and a strong overlapping box beyond the edge confirmed the exit.',
  inside_confirmation: 'The same track had enough consecutive inside observations.',
  tracking: 'The tracker updated this position.',
  visibility: 'Low brightness or contrast persisted across the required number of samples.',
  capture_unavailable: 'The capture worker stopped receiving fresh frames.',
  zone_transition: 'The watch-zone status changed to an enabled alert state.',
}

function DetectorEvidence({ sample }) {
  return <>
    <h3>Confirmation</h3>
    <p className="muted small">Model score gate {score(sample.detector_score_threshold)} · Decision threshold {score(sample.score_threshold)}</p>
    <p className="muted small">Window of {sample.window_frames} samples · A group must also appear in the current sample.</p>
    {sample.groups && <dl className="rules">
      {Object.entries(sample.groups).map(([group, data]) => <div key={group}>
        <dt>{labels[group]}</dt>
        <dd>{data.votes}/{sample.samples} votes · {data.required} needed {data.confirmed ? '· confirmed' : ''}</dd>
      </div>)}
    </dl>}
    {sample.quality && <>
      <h3>Input quality</h3>
      <p className="muted small">Brightness {sample.quality.brightness.toFixed(0)}/255 · Contrast {sample.quality.contrast.toFixed(0)} · Edge detail {sample.quality.edge_detail.toFixed(0)}</p>
      {sample.quality.degraded && <p className="caution">Visibility is degraded on this sample.</p>}
    </>}
    <h3>Processing passes</h3>
    <p className="muted small">{sample.model} · {sample.analysis?.passes?.length ?? 0} passes · Detail {readable(sample.analysis?.detail)}</p>
    {sample.analysis?.night_review && <p className="muted small">Night review {readable(sample.analysis.night_review)}</p>}
    <h3>Model detections <span className="muted small">({sample.detections?.length ?? 0})</span></h3>
    {!sample.detections?.length && <p className="muted small">The model returned no boxes at its score gate.</p>}
    {sample.detections?.length > 0 && <ol className="detections">
      {sample.detections.map((item, i) => <li key={i}>
        <details>
          <summary><span>{item.label}{item.track_id ? ' #' + item.track_id : ''}</span> <span className="mono">{score(item.score)}</span></summary>
          <p>{labels[item.group]} · {readable(item.pass)} · {item.supports_zone_rule ? 'Supports zone rule' :
            !item.in_zone ? 'Outside zone' : item.group === 'unknown' ? 'Unmapped class' : 'Below decision threshold'}</p>
          <p>Box {item.box_px.join(', ')} px{item.fence ? ' · Fence ' + item.fence.position : ''}</p>
        </details>
      </li>)}
    </ol>}
  </>
}

export function Decision({ data, rawUrl }) {
  if (!data) return <aside className="panel inspector"><h2>Decision inspector</h2>
    <p className="muted">Analyze a frame or select an alert to see the evidence behind its decision.</p></aside>
  const sample = data.sample ?? (data.groups ? data : null)
  const explanation = rules[data.rule]
  return <aside className="panel inspector" aria-label="Decision inspector">
    <div className="section-head"><h2>Decision inspector</h2>{rawUrl && <a download href={rawUrl}>Download trace</a>}</div>
    <p className="state">{data.alert ?? data.status}</p>
    <p>{data.reason}</p>
    {data.source_seconds != null && data.source_seconds !== '' && <p className="muted small">Source time {seconds(data.source_seconds)}</p>}
    {explanation && <p className="rule-callout">{explanation}</p>}
    {data.fence && <dl className="rules">
      <div><dt>Track</dt><dd>#{data.track_id} · {readable(data.fence.mode)}</dd></div>
      <div><dt>Fence position</dt><dd>{readable(data.fence.position)} · {data.fence.signed_distance_px.toFixed(1)} px</dd></div>
      <div><dt>Outside samples</dt><dd>{data.fence.outside_samples} · Score {score(data.fence.score)}</dd></div>
    </dl>}
    {sample?.fence_events?.map(event => <div className="rule-callout" key={event.status + event.track_id}>
      <strong>{event.status} · {event.label} #{event.track_id}</strong>
      <p>{rules[event.evidence.rule]}</p>
    </div>)}
    {sample && <DetectorEvidence sample={sample} />}
    <details className="trace"><summary>Full decision record</summary><pre>{JSON.stringify(data, null, 2)}</pre></details>
  </aside>
}
