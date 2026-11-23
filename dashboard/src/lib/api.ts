import type { RunEvent, RunMeta, WorkspaceFile } from '../types'

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(path, { ...init, headers: { 'Content-Type': 'application/json', ...(init?.headers ?? {}) } })
  } catch {
    throw new ApiError(0, 'Cannot reach the dashboard server. Is dashboard_server.py running?')
  }
  const body = await res.json().catch(() => ({}))
  if (!res.ok) throw new ApiError(res.status, (body as { error?: string }).error ?? `HTTP ${res.status}`)
  return body as T
}

export const api = {
  health: () => request<{ ok: boolean; workspace: string }>('/api/health'),
  runs: () => request<{ runs: RunMeta[] }>('/api/runs').then((r) => r.runs),
  run: (id: string) => request<RunMeta>(`/api/runs/${encodeURIComponent(id)}`),
  startRun: (description: string, clearWorkspace: boolean) =>
    request<RunMeta>('/api/runs', { method: 'POST', body: JSON.stringify({ description, clear_workspace: clearWorkspace }) }),
  sendInput: (id: string, text: string) =>
    request<{ ok: boolean }>(`/api/runs/${encodeURIComponent(id)}/input`, { method: 'POST', body: JSON.stringify({ text }) }),
  sendMessage: (id: string, text: string) =>
    request<{ ok: boolean }>(`/api/runs/${encodeURIComponent(id)}/message`, { method: 'POST', body: JSON.stringify({ text }) }),
  cancel: (id: string) => request<{ ok: boolean }>(`/api/runs/${encodeURIComponent(id)}/cancel`, { method: 'POST', body: '{}' }),
  events: (id: string, after: number) =>
    request<{ events: RunEvent[]; alive: boolean }>(`/api/runs/${encodeURIComponent(id)}/events?format=json&after=${after}`),
  files: (runId?: string | null) =>
    request<{ files: WorkspaceFile[]; workspace: string }>(`/api/files${runId ? `?run=${encodeURIComponent(runId)}` : ''}`),
  fileContent: (path: string) =>
    request<{ path: string; size: number; binary: boolean; truncated: boolean; content: string | null }>(
      `/api/files/content?path=${encodeURIComponent(path)}`),
  clearWorkspace: () => request<{ ok: boolean }>('/api/workspace/clear', { method: 'POST', body: '{}' }),
}

export const fileDownloadUrl = (path: string) => `/api/files/raw?download=1&path=${encodeURIComponent(path)}`
export const fileRawUrl = (path: string) => `/api/files/raw?path=${encodeURIComponent(path)}`
export const zipUrl = '/api/download'
