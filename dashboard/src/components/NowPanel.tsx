import { Activity, AlertTriangle, Ban, Cpu, HeartPulse, Hourglass, Send, WifiOff } from 'lucide-react'
import { useState } from 'react'
import type { ConnectionState } from '../hooks/useRunStream'
import { api } from '../lib/api'
import { clock, duration } from '../lib/format'
import type { RunState } from '../lib/runState'
import { ActivityBar } from './ui'

interface Props {
  runId: string
  state: RunState
  now: number
  connection: ConnectionState
  processAlive: boolean | null
  lastHeartbeatAt: number | null
  reconnectAttempts: number
  onToast: (msg: string, tone?: 'ok' | 'bad') => void
}

export function NowPanel({ runId, state, now, connection, processAlive, lastHeartbeatAt, reconnectAttempts, onToast }: Props) {
  const [message, setMessage] = useState('')
  const finished = Boolean(state.final)
  const running = !finished && processAlive !== false
  const p = state.provider
  const task = state.currentTask
  const quietFor = state.lastEventAt ? now - state.lastEventAt : 0
  const waitingForUser = Boolean(state.pendingInput)

  const send = async () => {
    const text = message.trim()
    if (!text) return
    try {
      await api.sendMessage(runId, text)
      setMessage('')
      onToast('Message sent. The active agent reads it on its next step.', 'ok')
    } catch (e) {
      onToast((e as Error).message, 'bad')
    }
  }

  return (
    <section className={`panel overflow-hidden ${running && !waitingForUser ? 'border-brand-500/40 shadow-[0_0_0_1px_rgba(124,108,255,.15),0_12px_40px_-12px_rgba(124,108,255,.35)]' : ''}`}>
      {/* connection problems first: they explain everything else */}
      {(connection === 'reconnecting' || connection === 'offline') && (
        <div className="flex items-center gap-2 border-b border-red-500/30 bg-red-500/10 px-4 py-2 text-sm text-red-200">
          <WifiOff size={15} />
          {connection === 'offline'
            ? `Connection to the dashboard server lost. Retrying (attempt ${reconnectAttempts})… Progress shown may be out of date.`
            : 'Connection interrupted. Reconnecting and replaying missed events…'}
        </div>
      )}

      <div className="flex flex-col gap-3 p-4">
        <div className="flex items-start gap-3">
          <div className={`mt-0.5 grid size-9 shrink-0 place-items-center rounded-lg ${running ? 'bg-brand-500/15 text-brand-300' : 'bg-ink-800 text-ink-400'}`}>
            {running && !waitingForUser ? <Activity size={18} className="animate-pulse-soft" /> : waitingForUser ? <Hourglass size={18} /> : <Cpu size={18} />}
          </div>
          <div className="min-w-0 flex-1">
            <div className="text-[11px] font-semibold uppercase tracking-[0.12em] text-ink-400">
              {finished ? 'Run finished' : waitingForUser ? 'Waiting for you' : running ? 'Working now' : processAlive === false ? 'Backend process stopped' : 'Starting…'}
            </div>
            <div className="mt-0.5 truncate text-base font-semibold text-ink-100" title={task?.text}>
              {finished ? state.final?.message : waitingForUser ? 'Your input is needed to continue' : task?.text ?? 'Starting the AI workforce…'}
            </div>
            {!finished && task && (
              <div className="mt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-ink-400">
                <span>Agent: <b className="font-medium text-ink-200">{task.agent ?? 'System'}</b></span>
                <span>Started {clock(task.since)}</span>
                <span className="tabular-nums">Elapsed <b className="font-medium text-ink-200">{duration(now - task.since)}</b></span>
              </div>
            )}
          </div>
        </div>

        {running && !waitingForUser && <ActivityBar />}

        {/* AI provider status: real llm_request / provider_* events */}
        {!finished && p.waiting && (
          <div className="rounded-lg border border-amber-500/30 bg-amber-500/5 px-3 py-2 text-sm">
            <div className="flex items-center gap-2 text-amber-200">
              <Hourglass size={14} className="animate-pulse-soft" />
              Waiting for the AI provider{p.label ? ` (${p.label})` : ''}
              <span className="ml-auto tabular-nums text-amber-300/80">{p.since ? duration(now - p.since) : ''}</span>
            </div>
            {p.switches > 0 && (
              <div className="mt-1 text-xs text-amber-200/70">
                {p.switches} model(s) busy or rate limited during this request, switching automatically. Latest: {p.lastIssue}
              </div>
            )}
            {p.wait && (
              <div className="mt-1 text-xs font-medium text-amber-200">
                AI provider rate limit reached on every model. Waiting before retry: attempt {p.wait.attempt} of {p.wait.max}
                {p.wait.until > now ? `, retrying in ${Math.ceil(p.wait.until - now)}s` : ', retrying now'}.
              </div>
            )}
          </div>
        )}
        {!finished && !p.waiting && p.lastModel && (
          <div className="text-xs text-ink-400">Last AI response: <span className="text-ink-300">{p.lastModel}</span>{p.lastSeconds != null && ` in ${p.lastSeconds}s`}</div>
        )}

        {state.blocked && (
          <div className="flex gap-2 rounded-lg border border-orange-500/30 bg-orange-500/10 px-3 py-2 text-sm text-orange-200">
            <Ban size={15} className="mt-0.5 shrink-0" />
            <div><b>Blocked:</b> {state.blocked.reason}</div>
          </div>
        )}
        {finished && state.final?.error && (
          <pre className="max-h-48 overflow-auto rounded-lg border border-red-500/30 bg-red-500/5 p-3 font-mono text-xs whitespace-pre-wrap text-red-200">{state.final.error}</pre>
        )}

        {/* Quiet period note: explicitly NOT progress */}
        {running && !waitingForUser && quietFor > 15 && (
          <div className="flex items-center gap-2 text-xs text-ink-400">
            <AlertTriangle size={13} className="text-ink-500" />
            No new backend event for {duration(quietFor)}. The last step is still in progress
            {p.waiting ? ' (waiting on the AI provider)' : ''}. This is a waiting time, not progress.
          </div>
        )}

        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-ink-500">
          <span className="inline-flex items-center gap-1">
            <HeartPulse size={12} className={connection === 'live' ? 'text-emerald-400' : connection === 'closed' ? 'text-ink-500' : 'text-red-400'} />
            Server heartbeat {lastHeartbeatAt ? `${Math.max(0, Math.round(now - lastHeartbeatAt))}s ago` : 'pending'}
          </span>
          <span>Backend process: {processAlive == null ? 'unknown' : processAlive ? 'running' : 'stopped'}</span>
          {state.lastEventAt && <span>Last event {clock(state.lastEventAt)}</span>}
        </div>

        {running && (
          <form className="flex gap-2" onSubmit={(e) => { e.preventDefault(); void send() }}>
            <input
              value={message}
              onChange={(e) => setMessage(e.target.value)}
              placeholder="Message the active agent, e.g. “use a dark color scheme”"
              className="min-w-0 flex-1 rounded-lg border border-ink-600 bg-ink-900 px-3 py-1.5 text-sm outline-none placeholder:text-ink-500 focus:border-brand-500"
            />
            <button className="btn" disabled={!message.trim()} type="submit"><Send size={14} />Send</button>
          </form>
        )}
      </div>
    </section>
  )
}
