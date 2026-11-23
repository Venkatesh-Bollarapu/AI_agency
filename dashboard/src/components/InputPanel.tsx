import { Check, History, MessageSquareText, X } from 'lucide-react'
import { useState } from 'react'
import { api } from '../lib/api'
import type { Plan, PendingInput } from '../types'

interface Props {
  runId: string
  pending: PendingInput
  plan: Plan | null
  planVersion: number | null
  onToast: (msg: string, tone?: 'ok' | 'bad') => void
}

export function PlanSummary({ plan }: { plan: Plan }) {
  return (
    <div className="grid gap-4 text-sm">
      <div>
        <div className="text-lg font-semibold text-ink-100">{plan.project_name}</div>
        <p className="mt-1 text-ink-300">{plan.objective}</p>
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <div>
          <h4 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-ink-400">Features</h4>
          <ul className="list-disc space-y-1 pl-5 text-ink-200">{plan.features.map((f) => <li key={f}>{f}</li>)}</ul>
        </div>
        <div>
          <h4 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-ink-400">Deliverables</h4>
          <ul className="list-disc space-y-1 pl-5 text-ink-200">{plan.deliverables.map((f) => <li key={f}>{f}</li>)}</ul>
        </div>
      </div>
      <div>
        <h4 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-ink-400">Technology</h4>
        <div className="flex flex-wrap gap-1.5">
          {Object.entries(plan.technical_stack ?? {}).flatMap(([area, items]) =>
            (items ?? []).map((t) => <span key={area + t} className="chip"><span className="text-ink-500">{area}</span>{t}</span>))}
        </div>
      </div>
      <div>
        <h4 className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-ink-400">Tasks ({plan.tasks.length})</h4>
        <ol className="space-y-1.5">
          {plan.tasks.map((t) => (
            <li key={t.task_id} className="flex gap-2 rounded-lg bg-ink-900/60 px-3 py-2">
              <span className="font-mono text-xs text-brand-300">{t.task_id}</span>
              <div className="min-w-0"><div className="font-medium text-ink-100">{t.title}</div><div className="text-xs text-ink-400">{t.description}</div></div>
            </li>
          ))}
        </ol>
      </div>
    </div>
  )
}

export function InputPanel({ runId, pending, plan, planVersion, onToast }: Props) {
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)

  const send = async (value: string) => {
    setBusy(true)
    try {
      await api.sendInput(runId, value)
      setText('')
    } catch (e) {
      onToast((e as Error).message, 'bad')
    } finally {
      setBusy(false)
    }
  }

  const question = pending.kind === 'question' ? String(pending.context?.question ?? pending.prompt) : null

  return (
    <section className="panel animate-in overflow-hidden border-amber-500/50 shadow-[0_0_0_4px_rgba(245,158,11,.07)]">
      <h2 className="panel-title text-amber-300"><MessageSquareText size={14} />
        {pending.kind === 'plan_approval' ? `Approve the plan${planVersion ? ` (v${planVersion})` : ''}` : 'The planner needs your answer'}
      </h2>
      <div className="grid gap-4 p-4">
        {pending.kind === 'plan_approval' && plan && <PlanSummary plan={plan} />}
        {question && <div className="text-base font-medium text-ink-100">{question}</div>}
        {pending.kind !== 'plan_approval' && pending.kind !== 'question' && <div className="text-ink-200">{pending.prompt}</div>}

        <form className="flex flex-col gap-2 sm:flex-row" onSubmit={(e) => { e.preventDefault(); if (text.trim()) void send(text.trim()) }}>
          {pending.kind === 'plan_approval' && (
            <button type="button" disabled={busy} className="btn btn-primary bg-emerald-600 hover:bg-emerald-500" onClick={() => void send('approve')}>
              <Check size={15} />Approve plan
            </button>
          )}
          <input
            value={text}
            onChange={(e) => setText(e.target.value)}
            autoFocus
            placeholder={pending.kind === 'plan_approval' ? 'Or describe what to change…' : 'Type your answer…'}
            className="min-w-0 flex-1 rounded-lg border border-ink-600 bg-ink-900 px-3 py-2 text-sm outline-none placeholder:text-ink-500 focus:border-brand-500"
          />
          <button className="btn" type="submit" disabled={busy || !text.trim()}>
            {pending.kind === 'plan_approval' ? 'Request changes' : 'Answer'}
          </button>
          {pending.kind === 'question' && <button type="button" className="btn" disabled={busy} onClick={() => void send('skip')}>Skip</button>}
        </form>
        {pending.kind === 'plan_approval' && (
          <div className="flex gap-3 text-xs text-ink-400">
            <button className="inline-flex items-center gap-1 hover:text-ink-200" onClick={() => void send('history')}><History size={12} />Show version history (in the log)</button>
            <button className="inline-flex items-center gap-1 hover:text-red-300" onClick={() => void send('cancel')}><X size={12} />Cancel planning</button>
          </div>
        )}
      </div>
    </section>
  )
}
