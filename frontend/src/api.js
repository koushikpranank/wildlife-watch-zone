import { useEffect, useState } from 'react'

export async function api(path, options) {
  const response = await fetch(path, options)
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw new Error(typeof data.detail === 'string' ? data.detail : 'The dashboard request failed.')
  }
  return response.headers.get('content-type')?.includes('image/') ? response.blob() : response.json()
}

export function post(path, settings, media) {
  const body = new FormData()
  if (settings) body.set('payload', JSON.stringify(settings))
  if (media) body.set('media', media)
  return api(path, { method: 'POST', body, headers: { 'x-watch-zone-request': '1' } })
}

export function usePoll(path, delay, completed) {
  const [response, setResponse] = useState(null)
  const [failure, setFailure] = useState('')
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    let timer
    async function refresh() {
      try {
        const data = await api(path, { signal: controller.signal, cache: 'no-store' })
        if (controller.signal.aborted) return
        setResponse({ path, data })
        setFailure('')
        if (completed?.(data)) return
      } catch (error) {
        if (controller.signal.aborted) return
        setFailure(error.message)
      }
      timer = window.setTimeout(refresh, delay)
    }
    refresh()
    return () => {
      controller.abort()
      window.clearTimeout(timer)
    }
  }, [path, delay, completed])
  return [response?.path === path ? response.data : null, failure]
}

export function useObjectUrl(blob) {
  const [url, setUrl] = useState('')
  useEffect(() => {
    const next = blob ? URL.createObjectURL(blob) : ''
    setUrl(next)
    return () => { if (next) URL.revokeObjectURL(next) }
  }, [blob])
  return url
}
