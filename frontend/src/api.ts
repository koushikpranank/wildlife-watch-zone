import { useEffect, useState } from 'react'
import type { DashboardSettings, JobState } from './types'

interface ApiResponse<T> {
  path: string
  data: T
}

export async function api<T = unknown>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, options)
  if (!response.ok) {
    const data: { detail?: unknown } = await response.json().catch(() => ({}))
    throw new Error(typeof data.detail === 'string' ? data.detail : 'The dashboard request failed.')
  }
  return (response.headers.get('content-type')?.includes('image/')
    ? response.blob() : response.json()) as Promise<T>
}

export function post<T = unknown>(path: string, settings?: DashboardSettings | null, media?: File | null): Promise<T> {
  const body = new FormData()
  if (settings) body.set('payload', JSON.stringify(settings))
  if (media) body.set('media', media)
  return api<T>(path, { method: 'POST', body, headers: { 'x-watch-zone-request': '1' } })
}

export function usePoll<T = unknown>(path: string | null, delay: number, completed?: (data: T) => boolean) {
  const [response, setResponse] = useState<ApiResponse<T> | null>(null)
  const [failure, setFailure] = useState('')
  useEffect(() => {
    if (!path) return
    const pollPath = path
    const controller = new AbortController()
    let timer: number | undefined
    async function refresh() {
      try {
        const data = await api<T>(pollPath, { signal: controller.signal, cache: 'no-store' })
        if (controller.signal.aborted) return
        setResponse({ path: pollPath, data })
        setFailure('')
        if (completed?.(data)) return
      } catch (error) {
        if (controller.signal.aborted) return
        setFailure(error instanceof Error ? error.message : 'The dashboard request failed.')
      }
      timer = window.setTimeout(refresh, delay)
    }
    refresh()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [path, delay, completed])
  return [response?.path === path ? response.data : null, failure] as const
}

export function useObjectUrl(blob: Blob | null | undefined): string {
  const [url, setUrl] = useState<string>('')
  useEffect(() => {
    const next = blob ? URL.createObjectURL(blob) : ''
    setUrl(next)
    return () => { if (next) URL.revokeObjectURL(next) }
  }, [blob])
  return url
}
