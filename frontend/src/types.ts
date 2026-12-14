export type Group = 'human' | 'livestock' | 'wild_animal' | 'unknown'
export type FencePosition = 'inside' | 'edge' | 'outside'
export type Point = [number, number]
export type ZoneBounds = [number, number, number, number]

export interface FenceEvidence {
  rule: string
  mode?: string
  position?: FencePosition
  signed_distance_px?: number
  score?: number
  score_threshold?: number
  inside_samples?: number
  outside_samples?: number
  required_samples?: number
  anchor_px?: Point
  [key: string]: unknown
}

export interface DetectionDecision {
  label: string
  group: Group
  score: number
  box_px: [number, number, number, number]
  zone_anchor_px?: [number, number]
  in_zone: boolean
  supports_zone_rule: boolean
  pass?: string
  track_id?: number | null
  fence?: FenceEvidence | null
}

export interface GroupDecision {
  votes: number
  required: number
  present_now: boolean
  confirmed: boolean
}

export interface FenceEvent {
  status: string
  track_id: number
  label: string
  evidence: FenceEvidence
}

export interface DecisionRecord {
  schema_version?: number
  status: string
  reason: string
  image_size_px?: [number, number]
  watch_zone?: { left: number; top: number; right: number; bottom: number }
  fence_outline?: Point[] | null
  source_seconds?: number | null
  timestamp_utc?: string
  sequence?: number
  score_threshold?: number
  detector_score_threshold?: number
  window_frames?: number
  samples?: number
  groups?: Partial<Record<Group, GroupDecision>>
  detections: DetectionDecision[]
  fence_events?: FenceEvent[]
  possible_fence_events?: Array<{ track_id: number; label: string; gap_s: number }>
  quality?: {
    brightness: number
    contrast: number
    edge_detail: number
    degraded: boolean
    warnings?: string[]
  }
  analysis?: {
    detail?: string
    passes?: Array<{ type: string; region_px?: number[]; input_size?: number }>
    night_review?: string
  }
  model?: string
  rule?: string
  alert?: string
  fence?: FenceEvidence
  track_id?: number | null
  event_id?: string
  entry_evidence?: {
    image: string
    track_id: number
    timestamp_utc: string
    source_seconds: number | null
    sequence?: number
    score?: number
    position?: FencePosition
  }
  exit_evidence?: {
    image: string | null
    track_id: number | null
    timestamp_utc: string
    source_seconds: number | null | ''
  }
  sample?: DecisionRecord
  [key: string]: unknown
}

export interface TimelineDecision extends DecisionRecord {
  sequence: number
  timestamp_utc: string
  detections: DetectionDecision[]
  fence_events: FenceEvent[]
}

export interface AlertRow {
  event_id: string
  status: string
  reason: string
  timestamp_utc: string
  source_seconds: number | ''
  track_id: number | ''
  has_evidence?: boolean
  has_entry_evidence?: boolean
  has_exit_evidence?: boolean
}

export interface LiveState {
  state: string
  running: boolean
  source?: string
  captured?: number
  analyzed?: number
  skipped?: number
  alert_count?: number
  alerts: AlertRow[]
  external_alerts?: { delivered?: number; failed?: number; dropped?: number; queued?: number }
  trace_storage?: { state: 'writing' | 'limit_reached' | 'write_error'; omitted_decisions: number }
  decisions?: TimelineDecision[]
  preview_url?: string | null
  last_result?: {
    reason: string
    status: string
    source_seconds: number | null
    preview_source_seconds: number | null
    preview_counts: Partial<Record<Group, number>>
    preview_tracks: Array<{
      group: Group
      label: string
      track_id?: number | null
      score: number
      fence_position?: FencePosition
      in_zone: boolean
    }>
    boundary_counts: Partial<Record<FencePosition | 'people_inside', number>>
    frame_to_result_ms: number
    explanation: DecisionRecord
  }
  resource_use?: { process_cpu_pct?: number; rss_mib?: number }
  error?: string
}

export interface DashboardSettings {
  source: 'webcam' | 'rtsp' | 'replay'
  index: number
  profile: 'Low power' | 'Balanced'
  live_sample_fps?: number
  detector_confidence?: number
  accept_confidence?: number
  model_profile?: string
  track_detail?: boolean
  rtsp: string
  rtsp_source?: string
  detail: boolean
  arming: 'strict' | 'adaptive'
  boundary: Point[]
  groups: Array<'human' | 'livestock' | 'wild_animal'>
  sample_fps: number
  max_seconds: number
  probe: boolean
  watch_zone?: ZoneBounds
}

export interface OfflineResult {
  state?: string
  media_url?: string
  activity_url?: string
  explanation_url?: string
  sensitivity_url?: string
  status?: string
  reason?: string
  frames_processed?: number
  analyzed_fps?: number
  video_mime?: string
  explanation?: DecisionRecord
  last_explanation?: DecisionRecord
  fence_events: Array<FenceEvent & { source_seconds: number }>
  fence_event_count: number
  wildlife_events: Array<{ event: number; first_seen_s: number; last_seen_s: number; person_seen: boolean }>
  wildlife_event_count: number
}

export interface JobState {
  id?: string
  state: 'analyzing' | 'complete' | 'error'
  progress?: number
  error?: string
  result?: OfflineResult
}

export interface SensitivityTrace {
  skipped?: string
  label: string
  baseline_score: number
  cells: Array<{ matched_score: number | null; score_drop: number | null }>
}
