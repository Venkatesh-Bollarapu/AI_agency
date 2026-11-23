import { Check, Gauge } from 'lucide-react'
import { duration } from '../lib/format'
import { STAGES, taskProgress, type RunState } from '../lib/runState'
import { Panel, ProgressBar } from './ui'

export function ProgressPanel({ state, now }: { state: RunState; now: number }) {
  const tp = taskProgress(state)
  const visited = new Set(state.stageVisits.map((v) => v.stage))
  const time = (key: string) => state.stageVisits.filter((v) => v.stage === key)
    .reduce((sum, v) => sum + ((v.endedAt ?? (state.final ? state.final.at : now)) - v.startedAt), 0)
  const elapsed = state.startedAt ? (state.final?.at ?? now) - state.startedAt : null
  const pct = tp.total ? (100 * tp.completed) / tp.total : 0

  return (
    <Panel title="Progress" icon={<Gauge size={14} />} right={<span className="text-xs tabular-nums text-ink-400">Total {duration(elapsed)}</span>}>
      <div className="grid gap-4 p-4">
        <ol className="grid grid-cols-4 gap-1.5 sm:grid-cols-8">
          {STAGES.map((st) => {
            const current = state.stage === st.key && !state.final
            const done = visited.has(st.key) && !current
            return (
              <li key={st.key} className="min-w-0">
                <div className={`h-1.5 rounded-full ${current ? 'bg-cyanx-400 animate-pulse-soft' : done ? 'bg-emerald-400' : 'bg-ink-700'}`} />
                <div className={`mt-1.5 flex items-center gap-1 truncate text-[11px] ${current ? 'font-semibold text-cyan-300' : done ? 'text-ink-300' : 'text-ink-500'}`}>
                  {done && <Check size={11} className="shrink-0 text-emerald-400" />}{st.label}
                </div>
                <div className="text-[10px] tabular-nums text-ink-500">{visited.has(st.key) ? duration(time(st.key)) : ''}</div>
              </li>
            )
          })}
        </ol>

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-5">
          {[
            ['Planned tasks', tp.total, 'text-ink-100'],
            ['Verified done', tp.completed, 'text-emerald-300'],
            ['Failing', tp.failed, 'text-red-300'],
            ['Remaining', tp.remaining, 'text-amber-200'],
            ['Active agent', state.activeAgent ?? (state.final ? 'none' : 'n/a'), 'text-cyan-300'],
          ].map(([label, value, cls]) => (
            <div key={label as string} className="rounded-lg border border-ink-700 bg-ink-900/60 px-3 py-2">
              <div className="text-[10px] uppercase tracking-wider text-ink-500">{label}</div>
              <div className={`truncate text-lg font-semibold tabular-nums ${cls}`} title={String(value)}>{value}</div>
            </div>
          ))}
        </div>

        <div>
          <ProgressBar value={pct} tone={tp.failed && !tp.completed ? 'bad' : 'brand'} />
          <div className="mt-1.5 text-xs text-ink-400">
            {tp.total === 0 ? 'Task counts appear once the plan is generated.'
              : tp.verified ? `${tp.completed} of ${tp.total} plan tasks verified by the latest QA review (${Math.round(pct)}%).`
                : 'No task is counted as done until the QA review verifies it against the real files.'}
            {state.verification && ` · Verification round ${state.verification.round}${state.verification.max ? ` of ${state.verification.max}` : ''}: ${state.verification.status}`}
          </div>
        </div>
      </div>
    </Panel>
  )
}
