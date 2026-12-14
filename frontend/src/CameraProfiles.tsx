import { useState } from 'react'
import { api, usePoll } from './api'
import type { DashboardSettings } from './types'

const storageKey = 'watch-zone-camera-profiles-v1'
const loaded = () => {
  try { return JSON.parse(localStorage.getItem(storageKey) ?? '{}') as Record<string, DashboardSettings> }
  catch { return {} }
}
const complete = () => true
interface CameraDirectory {
  profiles: Record<string, DashboardSettings>
  rtsp_sources: string[]
}

export function CameraProfiles({ settings, change }: {
  settings: DashboardSettings; change: (settings: DashboardSettings) => void
}) {
  const [legacy] = useState(loaded)
  const [updated, setUpdated] = useState<CameraDirectory>()
  const [name, setName] = useState('')
  const [message, setMessage] = useState('')
  const [saving, setSaving] = useState(false)
  const [models] = usePoll<{ profiles: string[] }>('/api/live/model-profiles', 3000, complete)
  const [directory, directoryError] = usePoll<CameraDirectory>('/api/camera-profiles', 3000, complete)
  const current = updated ?? directory
  const profiles = { ...legacy, ...current?.profiles }
  const modify = (patch: Partial<DashboardSettings>) => change({ ...settings, ...patch })
  return <details className="camera-profiles"><summary>Camera profiles and tuning</summary>
    <label>Saved profile<select value={Object.hasOwn(profiles, name) ? name : ''} onChange={e => {
      const saved = profiles[e.target.value]
      if (!saved) return
      change({ ...saved, rtsp: '' })
      setName(e.target.value)
      setMessage(saved.source === 'rtsp' && !saved.rtsp_source ? 'Profile loaded. Choose a configured stream or enter its URL.' : 'Profile loaded.')
    }}><option value="">Choose a profile</option>
      {Object.keys(profiles).sort().map(key => <option key={key} value={key}>
        {key}{Object.hasOwn(current?.profiles ?? {}, key) ? '' : ' (browser)'}
      </option>)}
    </select></label>
    {settings.source === 'rtsp' && Boolean(current?.rtsp_sources.length) &&
      <label>Configured stream<select value={settings.rtsp_source ?? ''} onChange={e =>
        modify({ rtsp_source: e.target.value || undefined, rtsp: '', boundary: [], track_detail: false })}>
        <option value="">Enter URL manually</option>
        {current?.rtsp_sources.map(source => <option key={source}>{source}</option>)}
      </select></label>}
    <label>Model<select value={settings.model_profile ?? ''} onChange={e => modify({ model_profile: e.target.value || undefined })}>
      <option value="">Server default</option>
      {(models?.profiles ?? ['COCO']).map(key => <option key={key}>{key}</option>)}
    </select></label>
    <div className="zone-fields">
      <label>Analysis FPS<input type="number" min="1" max="15" step=".5" placeholder="CPU preset"
        value={settings.live_sample_fps ?? ''} onChange={e => modify({ live_sample_fps: e.target.value === '' ? undefined : Number(e.target.value) })} /></label>
      <label>Detector score<input type="number" min=".05" max="1" step=".05" placeholder="Config default"
        value={settings.detector_confidence ?? ''} onChange={e => modify({ detector_confidence: e.target.value === '' ? undefined : Number(e.target.value) })} /></label>
      <label>Alert score<input type="number" min=".05" max="1" step=".05" placeholder="Config default"
        value={settings.accept_confidence ?? ''} onChange={e => modify({ accept_confidence: e.target.value === '' ? undefined : Number(e.target.value) })} /></label>
    </div>
    <label className="check"><input type="checkbox" checked={!!settings.track_detail} disabled={settings.boundary.length < 3}
      onChange={e => modify({ track_detail: e.target.checked })} /> Focus extra scans near uncertain fence tracks</label>
    <label>Profile name<input value={name} maxLength={80} onChange={e => setName(e.target.value)} /></label>
    <button type="button" className="secondary" disabled={!name.trim() || saving} onClick={async () => {
      setSaving(true)
      try {
        const saved = await api<CameraDirectory>('/api/camera-profiles', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Watch-Zone-Request': '1' },
          body: JSON.stringify({ name, options: { ...settings, rtsp: '' } }),
        })
        setUpdated(saved)
        setName(name.trim())
        setMessage('Profile saved on the camera computer.')
      } catch (error) {
        setMessage(error instanceof Error ? error.message : 'Could not save the profile.')
      } finally {
        setSaving(false)
      }
    }}>Save camera profile</button>
    <p role="status" className="helper-copy">{message || directoryError}</p>
  </details>
}
