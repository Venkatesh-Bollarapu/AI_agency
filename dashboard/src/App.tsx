import {
  Activity, Bot, CheckCircle2, FlaskConical, FolderTree, LayoutDashboard, Menu, Plus, Square, Trophy, Wifi, WifiOff, X, XCircle,
} from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { ActivityFeed } from './components/ActivityFeed'
import { AgentsPanel } from './components/AgentsPanel'
import { CompletionView } from './components/CompletionView'
import { FileExplorer } from './components/FileExplorer'
import { InputPanel, PlanSummary } from './components/InputPanel'
import { NewRun } from './components/NewRun'
import { NowPanel } from './components/NowPanel'
import { ProgressPanel } from './components/ProgressPanel'
import { TestingPanel } from './components/TestingPanel'
import { Panel, RunStatusBadge } from './components/ui'
import { useNow } from './hooks/useNow'
import { useRunStream, type ConnectionState } from './hooks/useRunStream'
import { api } from './lib/api'
import { clock, duration } from './lib/format'
import type { RunMeta } from './types'

type View = 'overview' | 'agents' | 'activity' | 'files' | 'testing' | 'summary'

const NAV: { key: View; label: string; icon: typeof Activity }[] = [
  { key: 'overview', label: 'Overview', icon: LayoutDashboard },
  { key: 'agents', label: 'Agents', icon: Bot },
  { key: 'activity', label: 'Activity', icon: Activity },
  { key: 'files', label: 'Files', icon: FolderTree },
  { key: 'testing', label: 'Testing & Debugging', icon: FlaskConical },
  { key: 'summary', label: 'Completion', icon: Trophy },
]

interface Toast { id: number; text: string; tone: 'ok' | 'bad' }

function readHash(): { runId: string | null; view: View } {
  const [, run, view] = window.location.hash.replace(/^#\/?/, '').split('/')
  const v = NAV.some((n) => n.key === view) ? (view as View) : 'overview'
  return { runId: window.location.hash.startsWith('#/run/') && run ? decodeURIComponent(run) : null, view: v }
}

function ConnectionPill({ c }: { c: ConnectionState }) {
  const map: Record<ConnectionState, [string, string]> = {
    connecting: ['Connecting…', 'text-ink-300'], live: ['Live', 'text-emerald-300'], reconnecting: ['Reconnecting…', 'text-amber-300'],
    offline: ['Offline', 'text-red-300'], closed: ['Run ended', 'text-ink-400'],
  }
  const [label, cls] = map[c]
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border border-ink-700 bg-ink-850 px-2.5 py-1 text-xs ${cls}`}>
      {c === 'offline' || c === 'reconnecting' ? <WifiOff size={12} /> : <Wifi size={12} />}{label}
    </span>
  )
}

export default function App() {
  const initial = readHash()
  const [runId, setRunId] = useState<string | null>(initial.runId)
  const [view, setView] = useState<View>(initial.view)
  const [runs, setRuns] = useState<RunMeta[]>([])
  const [menuOpen, setMenuOpen] = useState(false)
  const [toasts, setToasts] = useState<Toast[]>([])
  const [confirmCancel, setConfirmCancel] = useState(false)
  const now = useNow(1000)
  const stream = useRunStream(runId)
  const { state } = stream

  const toast = useCallback((text: string, tone: 'ok' | 'bad' = 'ok') => {
    const id = Date.now() + Math.random()
    setToasts((t) => [...t, { id, text, tone }])
    setTimeout(() => setToasts((t) => t.filter((x) => x.id !== id)), 5000)
  }, [])

  // Keep URL in sync (so refresh restores the same run + view).
  useEffect(() => {
    const hash = runId ? `#/run/${encodeURIComponent(runId)}/${view}` : '#/'
    if (window.location.hash !== hash) window.history.replaceState(null, '', hash)
  }, [runId, view])
  useEffect(() => {
    const onHash = () => { const h = readHash(); setRunId(h.runId); setView(h.view) }
    window.addEventListener('hashchange', onHash)
    return () => window.removeEventListener('hashchange', onHash)
  }, [])

  // Run history (and auto-open an active run on first load).
  const firstLoad = useRef(true)
  useEffect(() => {
    let stop = false
    const load = () => api.runs().then((r) => {
      if (stop) return
      setRuns(r)
      if (firstLoad.current) {
        firstLoad.current = false
        const active = r.find((x) => x.alive)
        if (!readHash().runId && active) setRunId(active.run_id)
      }
    }).catch(() => undefined)
    load()
    const id = setInterval(load, 5000)
    return () => { stop = true; clearInterval(id) }
  }, [])

  // Notifications for real state changes.
  const lastFinal = useRef<string | null>(null)
  useEffect(() => {
    const key = state.final ? `${runId}:${state.final.at}` : null
    if (key && key !== lastFinal.current && now - (state.final?.at ?? 0) < 30) {
      toast(state.final!.status === 'delivered' ? 'Project completed successfully.' : `Run ended: ${state.final!.status}. ${state.final!.message}`,
        state.final!.status === 'delivered' ? 'ok' : 'bad')
    }
    lastFinal.current = key
  }, [state.final, runId, now, toast])
  const lastConn = useRef<ConnectionState>('connecting')
  useEffect(() => {
    if (stream.connection === 'offline' && lastConn.current !== 'offline') toast('Lost connection to the dashboard server. Retrying…', 'bad')
    if (stream.connection === 'live' && lastConn.current === 'offline') toast('Reconnected. Missed events were replayed.', 'ok')
    lastConn.current = stream.connection
  }, [stream.connection, toast])

  const meta = runs.find((r) => r.run_id === runId)
  const status = state.final ? state.final.status : state.pendingInput ? 'waiting'
    : stream.processAlive === false && meta?.status && meta.status !== 'running' ? meta.status : 'running'
  const title = state.plan?.project_name ?? meta?.project_name ?? state.description ?? meta?.description ?? 'Project'
  const elapsed = state.startedAt ? (state.final?.at ?? now) - state.startedAt : null
  const alive = stream.processAlive !== false && !state.final

  const openRun = (id: string | null) => { setRunId(id); setView('overview'); setMenuOpen(false) }
  const cancel = async () => {
    setConfirmCancel(false)
    if (!runId) return
    try { await api.cancel(runId); toast('Cancelling the run…') } catch (e) { toast((e as Error).message, 'bad') }
  }

  const sidebar = (
    <nav className="flex h-full flex-col gap-1 p-3">
      <div className="mb-3 flex items-center gap-2.5 px-2 py-1">
        <div className="grid size-8 place-items-center rounded-lg bg-gradient-to-br from-brand-500 to-cyanx-400 shadow-lg shadow-brand-500/30">
          <Bot size={17} className="text-white" />
        </div>
        <div className="leading-tight"><div className="text-sm font-semibold">AI Workforce</div><div className="text-[11px] text-ink-400">Builder dashboard</div></div>
        <button className="ml-auto text-ink-400 lg:hidden" onClick={() => setMenuOpen(false)} aria-label="Close menu"><X size={18} /></button>
      </div>
      <button className="btn btn-primary mb-3 w-full" onClick={() => openRun(null)}><Plus size={15} />New project</button>
      {runId && NAV.map((n) => {
        const Icon = n.icon
        const disabled = n.key === 'summary' && !state.final
        const badge = n.key === 'testing' ? state.suites.filter((s) => s.status === 'failed').length
          : n.key === 'files' ? Object.keys(state.files).length : 0
        return (
          <button key={n.key} disabled={disabled} onClick={() => { setView(n.key); setMenuOpen(false) }}
            className={`flex items-center gap-2.5 rounded-lg px-2.5 py-2 text-sm transition disabled:opacity-35 ${view === n.key ? 'bg-brand-500/15 text-brand-300' : 'text-ink-300 hover:bg-ink-800 hover:text-ink-100'}`}>
            <Icon size={16} />{n.label}
            {badge > 0 && <span className={`ml-auto rounded-full px-1.5 text-[10px] ${n.key === 'testing' ? 'bg-red-500/20 text-red-300' : 'bg-ink-700 text-ink-300'}`}>{badge}</span>}
          </button>
        )
      })}
      <div className="mt-5 px-2 text-[10px] font-semibold uppercase tracking-[0.14em] text-ink-500">Run history</div>
      <div className="min-h-0 flex-1 overflow-auto">
        {runs.length === 0 && <div className="px-2 py-2 text-xs text-ink-500">No runs yet.</div>}
        {runs.map((r) => (
          <button key={r.run_id} onClick={() => openRun(r.run_id)}
            className={`mt-1 w-full rounded-lg px-2.5 py-2 text-left transition ${r.run_id === runId ? 'bg-ink-800' : 'hover:bg-ink-800/60'}`}>
            <div className="flex items-center gap-1.5">
              {r.alive ? <span className="size-1.5 rounded-full bg-cyan-400 animate-pulse-soft" />
                : r.status === 'delivered' ? <CheckCircle2 size={12} className="text-emerald-400" /> : <XCircle size={12} className="text-ink-500" />}
              <span className="truncate text-xs font-medium text-ink-200">{r.project_name ?? r.description ?? r.run_id}</span>
            </div>
            <div className="mt-0.5 pl-3 text-[10px] text-ink-500">{r.started_at ? new Date(r.started_at * 1000).toLocaleString() : ''} · {r.alive ? 'running' : r.status}</div>
          </button>
        ))}
      </div>
    </nav>
  )

  return (
    <div className="flex h-full">
      <aside className="hidden w-64 shrink-0 border-r border-ink-700 bg-ink-950/60 lg:block">{sidebar}</aside>
      {menuOpen && (
        <div className="fixed inset-0 z-40 lg:hidden" onClick={() => setMenuOpen(false)}>
          <div className="absolute inset-0 bg-black/60" />
          <aside className="absolute inset-y-0 left-0 w-72 border-r border-ink-700 bg-ink-900" onClick={(e) => e.stopPropagation()}>{sidebar}</aside>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex items-center gap-3 border-b border-ink-700 bg-ink-900/85 px-4 py-2.5 backdrop-blur">
          <button className="text-ink-300 lg:hidden" onClick={() => setMenuOpen(true)} aria-label="Open menu"><Menu size={20} /></button>
          {runId ? (
            <>
              <div className="min-w-0 flex-1">
                <div className="truncate text-sm font-semibold text-ink-100">{title}</div>
                <div className="text-[11px] text-ink-400">Run {runId} · started {clock(state.startedAt)} · elapsed <span className="tabular-nums">{duration(elapsed)}</span></div>
              </div>
              <RunStatusBadge status={status} />
              <span className="hidden sm:inline-flex"><ConnectionPill c={stream.connection} /></span>
              {alive && <button className="btn btn-danger" onClick={() => setConfirmCancel(true)}><Square size={13} />Cancel</button>}
            </>
          ) : <div className="flex-1 text-sm font-semibold text-ink-100">New project</div>}
        </header>

        <main className="min-h-0 flex-1 overflow-auto p-3 sm:p-5">
          {!runId ? <NewRun onStarted={(id) => { openRun(id); toast('Run started. Watching the agents live.') }} onToast={toast} />
            : (
              <div className="mx-auto grid max-w-[1500px] gap-4">
                {view === 'overview' && (
                  <>
                    {state.final && (
                      <div className="flex flex-col items-start gap-3 rounded-xl border border-ink-700 bg-ink-850 px-4 py-3 text-sm sm:flex-row sm:items-center">
                        <RunStatusBadge status={state.final.status} /><span className="min-w-0 flex-1 text-ink-300">{state.final.message}</span>
                        <button className="btn" onClick={() => setView('summary')}><Trophy size={14} />View completion report</button>
                      </div>
                    )}
                    <NowPanel runId={runId} state={state} now={now} connection={stream.connection} processAlive={stream.processAlive}
                      lastHeartbeatAt={stream.lastHeartbeatAt} reconnectAttempts={stream.reconnectAttempts} onToast={toast} />
                    {state.pendingInput && <InputPanel runId={runId} pending={state.pendingInput} plan={state.plan} planVersion={state.planVersion} onToast={toast} />}
                    <ProgressPanel state={state} now={now} />
                    <div className="grid gap-4 xl:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
                      <AgentsPanel state={state} now={now} compact />
                      <ActivityFeed state={state} />
                    </div>
                    {state.plan && state.planApproved && (
                      <Panel title="Approved plan"><div className="p-4"><PlanSummary plan={state.plan} /></div></Panel>
                    )}
                  </>
                )}
                {view === 'agents' && <AgentsPanel state={state} now={now} />}
                {view === 'activity' && <ActivityFeed state={state} height="h-[calc(100vh-190px)] min-h-[420px]" initialFilter="all" />}
                {view === 'files' && <FileExplorer state={state} runId={runId} now={now} tall />}
                {view === 'testing' && <TestingPanel state={state} now={now} />}
                {view === 'summary' && (state.final
                  ? <CompletionView state={state} onViewSource={() => setView('files')} />
                  : <Panel title="Completion"><div className="p-6 text-sm text-ink-400">The completion report appears when the backend confirms the run has finished.</div></Panel>)}
              </div>
            )}
        </main>
      </div>

      {confirmCancel && (
        <div className="fixed inset-0 z-50 grid place-items-center bg-black/60 p-4" onClick={() => setConfirmCancel(false)}>
          <div className="panel w-full max-w-sm p-5 animate-in" onClick={(e) => e.stopPropagation()}>
            <h3 className="text-base font-semibold">Cancel this run?</h3>
            <p className="mt-2 text-sm text-ink-400">The agents stop immediately. Files already written stay in the workspace. A cancelled run cannot be resumed; start a new one to continue.</p>
            <div className="mt-4 flex justify-end gap-2">
              <button className="btn" onClick={() => setConfirmCancel(false)}>Keep running</button>
              <button className="btn border-red-500/50 bg-red-500/15 text-red-200 hover:bg-red-500/25" onClick={() => void cancel()}>Cancel run</button>
            </div>
          </div>
        </div>
      )}

      <div className="pointer-events-none fixed right-4 bottom-4 z-50 grid w-[min(380px,calc(100vw-2rem))] gap-2">
        {toasts.map((t) => (
          <div key={t.id} className={`pointer-events-auto flex items-start gap-2 rounded-lg border px-3 py-2.5 text-sm shadow-xl animate-in ${t.tone === 'ok' ? 'border-emerald-500/40 bg-ink-850 text-emerald-100' : 'border-red-500/40 bg-ink-850 text-red-100'}`}>
            {t.tone === 'ok' ? <CheckCircle2 size={16} className="mt-0.5 shrink-0 text-emerald-400" /> : <XCircle size={16} className="mt-0.5 shrink-0 text-red-400" />}
            <span>{t.text}</span>
          </div>
        ))}
      </div>
    </div>
  )
}
