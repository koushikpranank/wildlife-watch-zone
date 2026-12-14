import { useRef, useState } from 'react'
import type { DecisionRecord, DetectionDecision } from './types'

const subjectName = (box: DetectionDecision) =>
  box.track_id == null ? box.label : `${box.label} #${box.track_id}`

export function VisualDecision({ record, imageUrl }: { record: DecisionRecord; imageUrl?: string }) {
  const [failedUrl, setFailedUrl] = useState<string>()
  const [zoomOpen, setZoomOpen] = useState(false)
  const dialog = useRef<HTMLDialogElement>(null)
  const sample = record.sample ?? record
  const boxes = sample.detections ?? []
  const focusedId = record.track_id ?? (record.alert ? undefined : sample.fence_events?.[0]?.track_id)
  const focus = (focusedId == null ? undefined : boxes.find(box => box.track_id === focusedId))
    ?? boxes.find(box => box.supports_zone_rule && sample.groups?.[box.group]?.confirmed)
    ?? boxes.find(box => box.supports_zone_rule)
    ?? boxes[0]
  const trackedEvent = sample.fence_events?.find(event => event.track_id === focusedId)
  const fence = record.fence ?? trackedEvent?.evidence
  const [width, height] = sample.image_size_px ?? [0, 0]
  const canDraw = width > 0 && height > 0
  const photo = imageUrl && imageUrl !== failedUrl ? imageUrl : undefined
  const zone = sample.watch_zone
  const boundary = sample.fence_outline
  const usesFence = Boolean(fence)
  const fencePoint = fence?.anchor_px ?? focus?.fence?.anchor_px
  const anchor = usesFence ? fencePoint : focus?.zone_anchor_px
  const plotted = focus ? [focus, ...boxes.filter(box => box !== focus).slice(0, 11)] : []
  const status = record.alert ?? trackedEvent?.status ?? sample.status
  const position = fence?.position ?? focus?.fence?.position
  const zoneVote = focus && sample.groups?.[focus.group]
  const detected = focus ? `${subjectName(focus)} · model score ${focus.score.toFixed(2)}`
    : 'No detection box is available for this decision.'
  const checked = !focus ? undefined : usesFence && position
    ? `The tracked point was ${position === 'edge' ? 'near the edge of' : position} the virtual fence.`
    : !focus.in_zone ? 'The bottom center of the box was outside the watch zone.'
      : !focus.supports_zone_rule ? 'The box was inside the watch zone but did not qualify for its rule.'
        : zoneVote && !zoneVote.confirmed
          ? `The box qualified. ${zoneVote.votes} of ${zoneVote.required} required sightings were counted.`
          : 'The bottom center was inside the watch zone and the box qualified.'
  const outcome = status !== sample.status && !record.alert && trackedEvent
    ? `${trackedEvent.label} #${trackedEvent.track_id} · ${trackedEvent.status.toLowerCase()}`
    : record.reason
  const zoomReady = canDraw || photo

  function visual(enlarged = false) {
    const marker = Math.min(width, height) * .046
    const point = anchor && [Math.max(0, Math.min(width, anchor[0])), Math.max(0, Math.min(height, anchor[1]))]
    return <figure className="visual-proof">
      <div className="visual-proof-frame" style={canDraw ? {
        aspectRatio: width + ' / ' + height,
        width: enlarged ? `min(100%, ${68 * width / height}vh)` : undefined,
      } : undefined}>
        {photo && <img className={canDraw ? 'visual-proof-image aligned' : 'visual-proof-image'}
          src={photo} alt="Annotated frame for this decision" onError={() => setFailedUrl(photo)} />}
        {canDraw && <svg className="visual-proof-drawing" viewBox={`0 0 ${width} ${height}`}
          role="img" aria-label={focus ? `Decision diagram highlighting ${subjectName(focus)}` : 'Decision diagram showing the watch area'}>
          {zone && <rect className="visual-zone" x={zone.left * width} y={zone.top * height}
            width={(zone.right - zone.left) * width} height={(zone.bottom - zone.top) * height} />}
          {boundary && boundary.length >= 3 && <polygon className="visual-fence"
            points={boundary.map(([x, y]) => `${x * width},${y * height}`).join(' ')} />}
          {[...plotted].reverse().map((box, i) => {
            const [left, top, right, bottom] = box.box_px
            return <rect key={i} className={box === focus ? 'visual-subject' : 'visual-other'}
              x={left} y={top} width={Math.max(0, right - left)} height={Math.max(0, bottom - top)} />
          })}
          {focus && <g transform={`translate(${Math.max(marker, Math.min(width - marker, focus.box_px[0]))},${Math.max(marker, Math.min(height - marker, focus.box_px[1]))})`}
            className="visual-box-number">
            <circle r={marker * .82} /><text fontSize={marker} dy=".34em">1</text>
          </g>}
          {point && <g transform={`translate(${point[0]},${point[1]})`} className="visual-check-point">
            <circle r={marker * .29} className="visual-anchor-dot" />
            <path d={`M 0 0 L ${point[0] + 2 * marker > width ? -marker : marker} ${point[1] + 2 * marker > height ? -marker : marker}`} />
            <g transform={`translate(${point[0] + 2 * marker > width ? -marker : marker},${point[1] + 2 * marker > height ? -marker : marker})`}>
              <circle r={marker * .82} /><text fontSize={marker} dy=".34em">2</text>
            </g>
          </g>}
        </svg>}
        {!zoomReady && <p className="visual-proof-empty">No matching image or frame diagram is available.</p>}
      </div>
      {zoomReady && <figcaption>
        <span>{photo ? 'Decision frame' : 'Frame diagram'}</span>
        {canDraw && zone && <span><i className="zone-swatch" /> Watch zone</span>}
        {canDraw && boundary && boundary.length >= 3 && <span><i className="fence-swatch" /> Virtual fence</span>}
      </figcaption>}
    </figure>
  }

  return <section className="visual-explanation" aria-label="Visual explanation">
    <div className="section-head visual-explanation-head">
      <h3>How this decision was made</h3>
      {zoomReady && <button type="button" className="secondary" onClick={() => {
        setZoomOpen(true)
        dialog.current?.showModal()
      }}>Enlarge</button>}
    </div>
    {visual()}
    <ol className="visual-steps">
      <li><span className="visual-step-number detect">1</span><div><strong>Detected</strong><p>{detected}</p></div></li>
      {checked && <li><span className="visual-step-number check-rule">2</span><div><strong>Checked {usesFence ? 'the fence' : 'the watch zone'}</strong><p>{checked}</p></div></li>}
      <li><span className="visual-step-number result">✓</span><div><strong>{status === 'CLEAR' ? 'No confirmed activity' : status}</strong><p>{outcome}</p></div></li>
    </ol>
    {zoomReady && <dialog ref={dialog} className="visual-explanation-dialog" aria-label="Enlarged decision image"
      onClose={() => setZoomOpen(false)}>
      <div className="section-head"><h2>Decision image</h2>
        <button className="secondary" onClick={() => dialog.current?.close()}>Close</button></div>
      {zoomOpen && visual(true)}
    </dialog>}
  </section>
}
