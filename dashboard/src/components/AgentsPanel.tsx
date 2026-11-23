import { Bot, Bug, ChevronDown, ClipboardList, Container, FlaskConical, ShieldCheck, Users } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { clock, duration } from '../lib/format'
import type { RunState } from '../lib/runState'
import type { AgentState } from '../types'
import { Panel, StatusBadge } from './ui'

const ROLE: Record<AgentState['role'], { icon: ReactNode; title: string; color: string }> = {
  planner: { icon: <ClipboardList size={16} />, title: 'Project manager / planner', color: 'from-violet-500 to-indigo-500' },
  architect: { icon: <Users size={16} />, title: 'Picks the specialist team', color: 'from-sky-500 to-cyan-500' },
  developer: { icon: <Bot size={16} />, title: 'Developer agent', color: 'from-fuchsia-500 to-pink-500' },
  evaluator: { icon: <ShieldCheck size={16} />, title: 'Code reviewer / evaluator', color: 'from-emerald-500 to-teal-500' },
  tester: { icon: <FlaskConical size={16} />, title: 'Runs the app & browser tests', color: 'from-amber-500 to-orange-500' },
  debugger: { icon: <Bug size={16} />, title: 'Debugging & repair engineer', color: 'from-rose-500 to-red-500' },
  devops: { icon: <Container size={16} />, title: 'Docker & final end-to-end test', color: 'from-blue-500 to-indigo-500' },
}

function AgentCard({ agent, active, now }: { agent: AgentState; active: boolean; now: number }) {
  const [open, setOpen] = useState(false)
  const role = ROLE[agent.role]
  const busy = agent.status === 'working' || agent.status === 'waiting'
  return (
    <article className={`rounded-xl border bg-ink-850 p-3.5 transition ${active ? 'border-cyan-400/60 shadow-[0_0_0_1px_rgba(34,211,238,.25),0_10px_30px_-10px_rgba(34,211,238,.35)]' : 'border-ink-700'}`}>
      <div className="flex items-start gap-3">
        <div className={`grid size-9 shrink-0 place-items-center rounded-lg bg-gradient-to-br text-white ${role.color} ${active ? 'animate-pulse-soft' : ''}`}>{role.icon}</div>
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2">
            <h3 className="truncate text-sm font-semibold text-ink-100">{agent.name}</h3>
            {active && <span className="rounded bg-cyan-400/15 px-1.5 text-[10px] font-semibold uppercase text-cyan-300">active</span>}
          </div>
          <div className="text-[11px] text-ink-500">{role.title}</div>
        </div>
        <StatusBadge status={agent.status} />
      </div>

      <dl className="mt-3 grid gap-1.5 text-xs">
        <div className="flex gap-2"><dt className="w-20 shrink-0 text-ink-500">{busy ? 'Current task' : 'Last task'}</dt><dd className="min-w-0 truncate text-ink-200" title={agent.task ?? ''}>{agent.task ?? '—'}</dd></div>
        <div className="flex gap-2"><dt className="w-20 shrink-0 text-ink-500">Duration</dt>
          <dd className="tabular-nums text-ink-200">{busy && agent.taskStartedAt ? duration(now - agent.taskStartedAt) : '—'}
            {agent.waitingFor && <span className="ml-2 text-amber-300">waiting for {agent.waitingFor}</span>}</dd></div>
        <div className="flex gap-2"><dt className="w-20 shrink-0 text-ink-500">Latest</dt><dd className="min-w-0 truncate text-ink-300" title={agent.latest ?? ''}>{agent.latest ?? 'No activity yet'}</dd></div>
      </dl>

      <div className="mt-3 flex items-center gap-3 text-[11px]">
        <span className="text-emerald-300">{agent.completed.length} done</span>
        <span className={agent.errors.length ? 'text-red-300' : 'text-ink-500'}>{agent.errors.length} error{agent.errors.length === 1 ? '' : 's'}</span>
        {agent.filesWritten > 0 && <span className="text-ink-400">{agent.filesWritten} file writes</span>}
        {(agent.completed.length > 0 || agent.errors.length > 0) && (
          <button onClick={() => setOpen(!open)} className="ml-auto inline-flex items-center gap-0.5 text-ink-400 hover:text-ink-200">
            Details <ChevronDown size={12} className={open ? 'rotate-180 transition' : 'transition'} />
          </button>
        )}
      </div>
      {open && (
        <div className="mt-2 grid gap-2 border-t border-ink-700 pt-2 text-xs animate-in">
          {agent.completed.length > 0 && (
            <ul className="space-y-0.5 text-ink-300">{agent.completed.slice(-12).map((c, i) => <li key={i}>✓ {c}</li>)}</ul>
          )}
          {agent.errors.map((e, i) => (
            <div key={i} className="rounded border border-red-500/20 bg-red-500/5 p-2 text-red-200">
              <div>{clock(e.at)} · {e.message}</div>
              {e.details && <pre className="mt-1 max-h-32 overflow-auto font-mono text-[11px] whitespace-pre-wrap text-red-200/80">{e.details}</pre>}
            </div>
          ))}
        </div>
      )}
    </article>
  )
}

export function AgentsPanel({ state, now, compact = false }: { state: RunState; now: number; compact?: boolean }) {
  const agents = state.agentOrder.map((n) => state.agents[n]).filter(Boolean)
  const shown = compact ? agents.filter((a) => a.status !== 'idle' || a.completed.length || a.errors.length) : agents
  return (
    <Panel title="Agents" icon={<Bot size={14} />} right={<span className="text-xs text-ink-400">{agents.filter((a) => a.status === 'working' || a.status === 'waiting').length} busy · {agents.length} total</span>}>
      <div className={`grid gap-3 p-3 ${compact ? 'grid-cols-1 2xl:grid-cols-2' : 'sm:grid-cols-2 xl:grid-cols-3'}`}>
        {(shown.length ? shown : agents.slice(0, 2)).map((a) => <AgentCard key={a.name} agent={a} active={state.activeAgent === a.name} now={now} />)}
      </div>
    </Panel>
  )
}
