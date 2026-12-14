import type { ChangeEvent } from 'react'
import type { DashboardSettings, ZoneBounds } from './types'

type StepState = 'done' | 'ready' | 'optional' | 'next'
export interface JourneyStep { title: string; detail: string; state: StepState }

const VIDEO = '.mp4,.mov,.avi,.webm'
const PHOTO = '.jpg,.jpeg,.png'
const groups: Record<'wild_animal' | 'livestock' | 'human', string> = {
  wild_animal: 'Wildlife', livestock: 'Livestock', human: 'People',
}
export function FileInput({ video, onChange }: { video: boolean; onChange: (file: File | null) => void }) {
  return <label>{video ? 'Recording file' : 'Image file'}
    <input type="file" accept={video ? VIDEO : PHOTO} onChange={(event: ChangeEvent<HTMLInputElement>) => onChange(event.target.files?.[0] ?? null)} />
  </label>
}

export function FenceRules({ settings, update }: { settings: DashboardSettings; update: <K extends keyof DashboardSettings>(key: K, value: DashboardSettings[K]) => void }) {
  return <>
    <p className="helper-copy">A fence alert needs an animal to be tracked inside, then seen crossing out. A watch-zone alert only reports presence in an area.</p>
    <label>Exit confirmation<select value={settings.arming} onChange={e => update('arming', e.target.value as DashboardSettings['arming'])}>
      <option value="strict">Strict</option><option value="adaptive">Adaptive</option>
    </select></label>
    <fieldset className="groups"><legend>Fence tracking groups</legend>
      {(Object.entries(groups) as Array<[keyof typeof groups, string]>).map(([key, label]) => <label className="check" key={key}>
        <input type="checkbox" checked={settings.groups.includes(key)} onChange={e =>
          update('groups', e.target.checked ? [...settings.groups, key] : settings.groups.filter(value => value !== key))} />
        {label}
      </label>)}
    </fieldset>
  </>
}

export function Journey({ steps }: { steps: JourneyStep[] }) {
  return <ol className="journey" aria-label="Setup progress">
    {steps.map((step, index) => <li className={'journey-step ' + step.state} key={step.title}>
      <span className="journey-mark" aria-hidden="true">{step.state === 'done' ? '✓' : index + 1}</span>
      <span><strong>{step.title}</strong><small>{step.detail}</small></span>
      <span className="journey-status">{step.state === 'done' ? 'Done' : step.state === 'ready' ? 'Ready' :
        step.state === 'optional' ? 'Optional' : 'Next'}</span>
    </li>)}
  </ol>
}

export function ProjectFlow() {
  const stages = [
    ['01 · Input', 'Camera, CCTV, photo, or recording'],
    ['02 · Detect', 'The active COCO model finds supported animal boxes and scores'],
    ['03 · Decide', 'Check the watch area or track a fence crossing'],
    ['04 · Review', 'Show alert, image, and decision evidence'],
  ] as const
  return <section className="panel project-flow" aria-labelledby="flow-title">
    <div className="section-head"><div><p className="eyebrow">Simple project flow</p><h2 id="flow-title">From camera feed to explainable alert</h2></div>
      <span className="local-badge">Runs locally on CPU</span></div>
    <div className="flow-diagram" role="img" aria-label="Input goes to animal detection, then zone or fence decisions, then a saved alert and evidence">
      {stages.map(([title, detail], index) => <div className="flow-node" key={title}>
        <strong>{title}</strong><span>{detail}</span>
        {index < stages.length - 1 && <i aria-hidden="true">→</i>}
      </div>)}
    </div>
    <details className="flow-details"><summary>What happens inside each stage?</summary>
      <div className="flow-notes">
        <p><strong>Input:</strong> The app reads a webcam, authorized RTSP feed, or uploaded media. Live capture keeps the newest frame to limit delay.</p>
        <p><strong>Detect:</strong> The active model draws boxes and gives class scores. Optional detailed scans can inspect small or uncertain regions.</p>
        <p><strong>Decide:</strong> Watch-zone rules report presence. Fence tracking keeps animal IDs and checks whether a tracked animal crosses the boundary.</p>
        <p><strong>Review:</strong> The app shows the reason, track, timestamp, and saved image or trace. A person should review uncertain events.</p>
      </div>
    </details>
  </section>
}

export function zoneIsValid(settings: DashboardSettings): boolean {
  const [left, top, right, bottom] = settings.watch_zone ?? [0, 0, 1, 1]
  return [left, top, right, bottom].every(value => Number.isFinite(value) && value >= 0 && value <= 1)
    && left < right && top < bottom
}

export function WatchZoneFields({ bounds, onChange }: { bounds?: ZoneBounds; onChange: (bounds: ZoneBounds) => void }) {
  const sides = ['Left', 'Top', 'Right', 'Bottom']
  const current: ZoneBounds = bounds ?? [0, 0, 1, 1]
  return <details>
    <summary>Watch-zone bounds</summary>
    <div className="zone-fields">
      {sides.map((side, i) => <label key={side}>{side} (%)
        <input type="number" min="0" max="100" value={Math.round(current[i] * 100)}
          onChange={e => onChange(current.map((value, index) => index === i ? Number(e.target.value) / 100 : value) as ZoneBounds)} />
      </label>)}
    </div>
  </details>
}

export const defaults: DashboardSettings = { source: 'webcam', index: 0, profile: 'Low power', rtsp: '', detail: false,
  arming: 'strict', boundary: [], groups: ['human', 'livestock', 'wild_animal'], sample_fps: 5, max_seconds: 0, probe: false }
