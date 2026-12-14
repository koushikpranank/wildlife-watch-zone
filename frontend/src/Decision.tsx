import type { DecisionRecord, DetectionDecision, Group, SensitivityTrace } from './types'
import { VisualDecision } from './VisualDecision'

const labels: Record<Group, string> = {
  human: 'Person', livestock: 'Livestock', wild_animal: 'Wildlife', unknown: 'Other object',
}

export const readable = (text?: string | null): string => text
  ? text.replaceAll('_', ' ').replace(/^./, character => character.toUpperCase())
  : 'Not available'

export const seconds = (time?: number | null): string => typeof time === 'number' ? `${time.toFixed(2)} s` : 'Live'
const score = (value?: number | null): string => typeof value === 'number' ? value.toFixed(2) : '—'

const rules: Record<string, string> = {
  strict_exit: 'This animal was tracked inside the fence, then seen outside on enough sampled frames.',
  adaptive_outward: 'A high-confidence track moved outward after being seen near the inside edge.',
  adaptive_decisive: 'Two inside observations and a strong matching box outside the fence confirmed the crossing.',
  person_lower_edge_exit: 'The same person moved down at the bottom of the camera view. The visible lower part of their box crossed the fence.',
  inside_confirmation: 'The same track was seen inside the fence enough times to confirm it.',
  tracking: 'The tracker matched this detection to an animal seen in an earlier frame.',
  visibility: 'Low brightness or contrast continued for the required number of samples.',
  capture_unavailable: 'The camera stopped delivering fresh frames.',
  zone_transition: 'The watch-zone status changed to an enabled alert state.',
}

interface DecisionProps {
  data?: DecisionRecord | null
  rawUrl?: string | null
  imageUrl?: string
}

interface DetectorEvidenceProps {
  sample: DecisionRecord
}

function DetectionRow({ item }: { item: DetectionDecision }) {
  return <li className={`detection-row group-${item.group}`}>
    <span className="group-marker" aria-hidden="true" />
    <span className="detection-main">
      <strong>{item.label}</strong>
      <small>{labels[item.group]}{item.track_id != null ? ` · Track #${item.track_id}` : ''}</small>
    </span>
    <span className="detection-score">{score(item.score)}</span>
    <details className="detection-more">
      <summary aria-label={`Details for ${item.label}`} />
      <div className="detection-more-content">
        <p>{item.supports_zone_rule ? 'This box supported the watch-zone decision.' :
          !item.in_zone ? 'This box was outside the watch zone.' : 'This box did not meet the decision rule.'}</p>
        {item.fence && <p>Fence position: {readable(item.fence.position)}. Rule: {readable(item.fence.rule)}.</p>}
        <p>Box location: {item.box_px.join(', ')} pixels.</p>
      </div>
    </details>
  </li>
}

function DetectorEvidence({ sample }: DetectorEvidenceProps) {
  const groups = Object.entries(sample.groups ?? {}) as Array<[Group, NonNullable<DecisionRecord['groups']>[Group]]>
  return <>
    <section className="decision-section">
      <div className="section-head"><h3>Why this decision?</h3>
        <span className="quiet">{sample.detections?.length ?? 0} boxes</span></div>
      <p className="plain-reason">{sample.reason}</p>
      {typeof sample.score_threshold === 'number' && <p className="quiet">Decision score minimum: {score(sample.score_threshold)}</p>}
      {groups.length > 0 && <div className="vote-list">
        {groups.map(([group, data]) => data && <div className="vote-row" key={group}>
          <span>{labels[group]}</span>
          <span className="vote-track"><i style={{ width: `${Math.min(100, 100 * data.votes / Math.max(1, data.required))}%` }} /></span>
          <strong>{data.votes}/{data.required}</strong>
        </div>)}
      </div>}
    </section>
    {sample.quality && <section className="decision-section quality-row">
      <div className="section-head"><h3>Image quality</h3>
        <span className={sample.quality.degraded ? 'quality-flag caution' : 'quality-flag'}>
          {sample.quality.degraded ? 'Reduced visibility' : 'Usable view'}
        </span></div>
      <p className="quiet">Brightness {sample.quality.brightness.toFixed(0)}/255 · Contrast {sample.quality.contrast.toFixed(0)}</p>
    </section>}
    <section className="decision-section">
      <div className="section-head"><h3>Animals and people</h3>
        <span className="quiet">{sample.detections?.length ?? 0}</span></div>
      {sample.detections?.length ? <ol className="detection-list">
        {sample.detections.map((item, index) => <DetectionRow item={item} key={`${item.track_id ?? 'box'}-${index}`} />)}
      </ol> : <p className="empty-inline">No supported objects were detected in this sample.</p>}
    </section>
  </>
}

interface SensitivityProps {
  trace: SensitivityTrace
}

export function Sensitivity({ trace }: SensitivityProps) {
  return <details className="sensitivity">
    <summary>Detector sensitivity test</summary>
    {trace.skipped ? <p>{trace.skipped}</p> : <>
      <p>Each cell was masked separately. Darker marks show a larger score drop; empty marks show no matching box.</p>
      <p>This checks response to artificial masks. It does not show what the model learned.</p>
      <p>Target: {trace.label} · Starting score {trace.baseline_score.toFixed(2)}</p>
      <ol>{trace.cells.map((cell, index) => <li key={index}>Cell {index + 1} · {cell.matched_score == null
        ? 'No matching box' : `Score ${cell.matched_score.toFixed(2)} · drop ${cell.score_drop?.toFixed(2) ?? '—'}`}</li>)}</ol>
    </>}
  </details>
}

export function Decision({ data, rawUrl, imageUrl }: DecisionProps) {
  if (!data) return <aside className="panel inspector">
    <h2>Decision details</h2>
    <p className="empty-inline">Choose a timeline item to see the model boxes and the rule behind its result.</p>
  </aside>

  const sample = data.sample ?? data
  const explanation = typeof data.rule === 'string' ? rules[data.rule] : undefined
  return <aside className="panel inspector" aria-label="Decision details">
    <h2>Decision details</h2>
    <VisualDecision record={data} imageUrl={imageUrl} />
    {data.source_seconds != null && <p className="quiet source-time">Recording time {seconds(data.source_seconds)}</p>}
    {explanation && <p className="rule-callout">{explanation}</p>}
    {data.fence && <section className="decision-section track-summary">
      <h3>Fence track #{data.track_id ?? '—'}</h3>
      <p>{readable(data.fence.position)} · {readable(data.fence.rule)}</p>
      {typeof data.fence.signed_distance_px === 'number' && <p className="quiet">{Math.abs(data.fence.signed_distance_px).toFixed(1)} px from the fence</p>}
    </section>}
    {sample.fence_events?.map((event, index) => <div className="fence-event-callout" key={`${event.status}-${event.track_id}-${index}`}>
      <strong>{event.status} · {event.label} #{event.track_id}</strong>
      <p>{rules[event.evidence.rule] ?? readable(event.evidence.rule)}</p>
    </div>)}
    {sample.possible_fence_events?.map(event => <div className="fence-event-callout" key={event.track_id}>
      <strong>Review hint · {event.label} #{event.track_id}</strong>
      <p>The track disappeared near the fence while moving outward. The crossing is unconfirmed.</p>
    </div>)}
    <details className="decision-technical"><summary>Scores, checks and data</summary>
      <DetectorEvidence sample={sample} />
      {rawUrl && <a className="text-link" download href={rawUrl}>Download decision data</a>}
    </details>
  </aside>
}
