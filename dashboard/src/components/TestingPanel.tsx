import { Ban, CheckCircle2, ChevronDown, FlaskConical, Loader2, RefreshCw, Wrench, XCircle } from 'lucide-react'
import { useState } from 'react'
import { clock, duration } from '../lib/format'
import type { RunState } from '../lib/runState'
import type { TestResult, TestSuiteRun } from '../types'
import { Empty, Panel, ProgressBar } from './ui'

function ResultRow({ r }: { r: TestResult }) {
  const [open, setOpen] = useState(!r.passed)
  const detail = r.details || r.reason || r.evidence || r.fix
  return (
    <li className="rounded-md px-2 py-1 hover:bg-ink-800/60">
      <button className="flex w-full items-start gap-2 text-left" onClick={() => setOpen(!open)} disabled={!detail}>
        {r.passed ? <CheckCircle2 size={14} className="mt-0.5 shrink-0 text-emerald-400" /> : <XCircle size={14} className="mt-0.5 shrink-0 text-red-400" />}
        <span className={`min-w-0 flex-1 text-sm ${r.passed ? 'text-ink-200' : 'text-red-100'}`}>{r.name}</span>
        {detail && <ChevronDown size={13} className={`mt-0.5 shrink-0 text-ink-500 transition ${open ? 'rotate-180' : ''}`} />}
      </button>
      {open && detail && (
        <div className="mt-1 ml-6 grid gap-1 text-xs animate-in">
          {r.details && <pre className="max-h-48 overflow-auto rounded border border-ink-700 bg-ink-950 p-2 font-mono text-[11px] whitespace-pre-wrap text-ink-300">{r.details}</pre>}
          {r.reason && <div className="text-ink-300"><b className="text-ink-400">Reason:</b> {r.reason}</div>}
          {r.evidence && <div className="text-ink-400"><b>Evidence:</b> {r.evidence}</div>}
          {!r.passed && r.fix && <div className="text-amber-200"><b>Fix:</b> {r.fix}</div>}
        </div>
      )}
    </li>
  )
}

function Suite({ suite, now, defaultOpen }: { suite: TestSuiteRun; now: number; defaultOpen: boolean }) {
  const [open, setOpen] = useState(defaultOpen)
  const passed = suite.results.filter((r) => r.passed).length
  const total = suite.results.length
  return (
    <div className={`rounded-lg border ${suite.status === 'failed' ? 'border-red-500/30' : suite.status === 'passed' ? 'border-emerald-500/25' : 'border-cyan-500/40'} bg-ink-900/60`}>
      <button className="flex w-full items-center gap-2 px-3 py-2.5 text-left" onClick={() => setOpen(!open)}>
        {suite.status === 'running' ? <Loader2 size={15} className="animate-spin text-cyan-300" />
          : suite.status === 'passed' ? <CheckCircle2 size={15} className="text-emerald-400" /> : <XCircle size={15} className="text-red-400" />}
        <span className="min-w-0 flex-1 truncate text-sm font-medium text-ink-100">{suite.suite}</span>
        <span className="text-xs tabular-nums text-ink-400">{total ? `${passed}/${total} passed` : suite.status === 'running' ? 'running…' : 'no results'}</span>
        <span className="hidden text-xs tabular-nums text-ink-500 sm:inline">{clock(suite.startedAt)} · {duration((suite.finishedAt ?? now) - suite.startedAt)}</span>
        <ChevronDown size={14} className={`text-ink-500 transition ${open ? 'rotate-180' : ''}`} />
      </button>
      {open && (
        <div className="border-t border-ink-700/70 px-2 py-2 animate-in">
          {suite.status === 'running' && suite.progress.length > 0 && (
            <div className="mb-2 flex items-center gap-2 px-2 text-xs text-cyan-200"><Loader2 size={12} className="animate-spin" />{suite.progress[suite.progress.length - 1].message}</div>
          )}
          {total > 0 && <div className="px-2 pb-2"><ProgressBar value={(100 * passed) / total} tone={passed === total ? 'ok' : 'bad'} /></div>}
          <ul className="grid gap-0.5">{suite.results.map((r, i) => <ResultRow key={i} r={r} />)}</ul>
        </div>
      )}
    </div>
  )
}

export function TestingPanel({ state, now }: { state: RunState; now: number }) {
  const suites = [...state.suites].reverse()
  const all = state.suites.flatMap((s) => (s.status === 'running' ? [] : s.results))
  const passed = all.filter((r) => r.passed).length
  const failed = all.length - passed
  const running = state.suites.filter((s) => s.status === 'running')
  const v = state.verification

  return (
    <div className="grid gap-4">
      <Panel title="Testing & verification" icon={<FlaskConical size={14} />}
        right={<span className="text-xs text-ink-400">{state.suites.length} test runs</span>}>
        <div className="grid grid-cols-2 gap-2 p-3 sm:grid-cols-4">
          {[
            ['Running now', running.length ? running.map((s) => s.suite).join(', ') : 'nothing', 'text-cyan-300'],
            ['Checks passed', passed, 'text-emerald-300'],
            ['Checks failed', failed, failed ? 'text-red-300' : 'text-ink-300'],
            ['Final verification', state.final?.status === 'delivered' ? 'passed' : v ? `${v.status} (round ${v.round}${v.max ? `/${v.max}` : ''})` : 'not started',
              v?.status === 'passed' || state.final?.status === 'delivered' ? 'text-emerald-300' : v?.status === 'blocked' ? 'text-orange-300' : 'text-ink-200'],
          ].map(([label, value, cls]) => (
            <div key={label as string} className="rounded-lg border border-ink-700 bg-ink-900/60 px-3 py-2">
              <div className="text-[10px] uppercase tracking-wider text-ink-500">{label}</div>
              <div className={`truncate text-sm font-semibold ${cls}`} title={String(value)}>{value}</div>
            </div>
          ))}
        </div>
        {state.blocked && (
          <div className="mx-3 mb-3 flex gap-2 rounded-lg border border-orange-500/30 bg-orange-500/10 px-3 py-2 text-sm text-orange-200">
            <Ban size={15} className="mt-0.5 shrink-0" /><div><b>Blocked:</b> {state.blocked.reason}</div>
          </div>
        )}
        <div className="grid gap-2 px-3 pb-3">
          {suites.length ? suites.map((s, i) => <Suite key={s.key} suite={s} now={now} defaultOpen={i === 0 || s.status !== 'passed' && i < 3} />)
            : <Empty icon={<FlaskConical size={22} />} title="No tests have run yet">Tests start after the developers finish: the reviewer checks each agent, then the app is installed, built, started and click-tested in a real browser.</Empty>}
        </div>
      </Panel>

      <Panel title="Debugging & repairs" icon={<Wrench size={14} />} right={<span className="text-xs text-ink-400">{state.repairs.length} repair rounds</span>}>
        <div className="grid gap-2 p-3">
          {state.repairs.length ? [...state.repairs].reverse().map((r) => (
            <div key={r.key} className="rounded-lg border border-rose-500/25 bg-ink-900/60 p-3">
              <div className="flex flex-wrap items-center gap-2 text-sm">
                <RefreshCw size={14} className="text-rose-300" />
                <b className="text-ink-100">{r.agent}</b>
                <span className="text-ink-400">repair {r.attempt ?? '?'}{r.max ? ` of ${r.max}` : ''}</span>
                {r.newApproach && <span className="chip border-amber-500/40 text-amber-200">fresh approach after a repeat failure</span>}
                <span className="ml-auto text-xs text-ink-500">{clock(r.at)}</span>
              </div>
              {r.failures.length > 0 && (
                <ul className="mt-2 list-disc space-y-0.5 pl-5 text-xs text-red-200/90">{r.failures.slice(0, 12).map((f, i) => <li key={i} className="break-words">{f}</li>)}</ul>
              )}
              <div className="mt-2 text-xs text-ink-400">
                Files changed during this repair: {r.files.length ? <span className="font-mono text-ink-200">{r.files.join(', ')}</span> : 'none yet'}
              </div>
            </div>
          )) : <Empty icon={<Wrench size={22} />} title="No repairs needed so far">When a check fails, the fix attempt, its target problems and the files it changed are listed here.</Empty>}
        </div>
      </Panel>
    </div>
  )
}
