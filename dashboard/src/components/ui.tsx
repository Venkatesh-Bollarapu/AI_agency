import {
  AlertTriangle, Ban, CheckCircle2, CircleDashed, Clock, Loader2, PauseCircle, XCircle,
} from 'lucide-react'
import type { ReactNode } from 'react'
import type { AgentStatus } from '../types'

export function Panel({ title, icon, right, children, className = '' }: {
  title?: ReactNode; icon?: ReactNode; right?: ReactNode; children: ReactNode; className?: string
}) {
  return (
    <section className={`panel flex min-w-0 flex-col ${className}`}>
      {title && (
        <h2 className="panel-title">
          {icon}
          <span className="truncate">{title}</span>
          {right && <span className="ml-auto normal-case tracking-normal">{right}</span>}
        </h2>
      )}
      {children}
    </section>
  )
}

const STATUS_STYLE: Record<AgentStatus, { label: string; cls: string; icon: ReactNode }> = {
  idle: { label: 'Idle', cls: 'text-ink-400 border-ink-600 bg-ink-800', icon: <CircleDashed size={12} /> },
  working: { label: 'Working', cls: 'text-cyan-300 border-cyan-500/40 bg-cyan-500/10', icon: <Loader2 size={12} className="animate-spin" /> },
  waiting: { label: 'Waiting', cls: 'text-amber-300 border-amber-500/40 bg-amber-500/10', icon: <PauseCircle size={12} /> },
  completed: { label: 'Completed', cls: 'text-emerald-300 border-emerald-500/40 bg-emerald-500/10', icon: <CheckCircle2 size={12} /> },
  failed: { label: 'Failed', cls: 'text-red-300 border-red-500/40 bg-red-500/10', icon: <XCircle size={12} /> },
  blocked: { label: 'Blocked', cls: 'text-orange-300 border-orange-500/40 bg-orange-500/10', icon: <Ban size={12} /> },
}

export function StatusBadge({ status }: { status: AgentStatus }) {
  const s = STATUS_STYLE[status]
  return (
    <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[11px] font-medium ${s.cls}`}>
      {s.icon}{s.label}
    </span>
  )
}

export const FINAL_LABEL: Record<string, { label: string; cls: string; icon: ReactNode }> = {
  delivered: { label: 'Completed Successfully', cls: 'text-emerald-300 border-emerald-500/40 bg-emerald-500/10', icon: <CheckCircle2 size={14} /> },
  partial: { label: 'Partially Completed', cls: 'text-amber-300 border-amber-500/40 bg-amber-500/10', icon: <AlertTriangle size={14} /> },
  blocked: { label: 'Blocked', cls: 'text-orange-300 border-orange-500/40 bg-orange-500/10', icon: <Ban size={14} /> },
  failed: { label: 'Failed', cls: 'text-red-300 border-red-500/40 bg-red-500/10', icon: <XCircle size={14} /> },
  cancelled: { label: 'Cancelled', cls: 'text-ink-300 border-ink-500 bg-ink-800', icon: <XCircle size={14} /> },
  interrupted: { label: 'Interrupted', cls: 'text-orange-300 border-orange-500/40 bg-orange-500/10', icon: <AlertTriangle size={14} /> },
  running: { label: 'Running', cls: 'text-cyan-300 border-cyan-500/40 bg-cyan-500/10', icon: <Loader2 size={14} className="animate-spin" /> },
  waiting: { label: 'Waiting for you', cls: 'text-amber-300 border-amber-500/40 bg-amber-500/10', icon: <Clock size={14} /> },
}

export function RunStatusBadge({ status }: { status: string }) {
  const s = FINAL_LABEL[status] ?? FINAL_LABEL.failed
  return (
    <span className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-semibold ${s.cls}`}>
      {s.icon}{s.label}
    </span>
  )
}

export function Empty({ icon, title, children }: { icon?: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center gap-2 px-6 py-10 text-center text-sm text-ink-400">
      {icon && <div className="text-ink-500">{icon}</div>}
      <div className="font-medium text-ink-300">{title}</div>
      {children && <div className="max-w-sm">{children}</div>}
    </div>
  )
}

export function ProgressBar({ value, tone = 'brand' }: { value: number; tone?: 'brand' | 'ok' | 'bad' }) {
  const color = tone === 'ok' ? 'bg-emerald-400' : tone === 'bad' ? 'bg-red-400' : 'bg-gradient-to-r from-brand-500 to-cyanx-400'
  return (
    <div className="h-1.5 w-full overflow-hidden rounded-full bg-ink-700">
      <div className={`h-full rounded-full transition-all duration-500 ${color}`} style={{ width: `${Math.max(0, Math.min(100, value))}%` }} />
    </div>
  )
}

/** Indeterminate bar: shown only while the backend is actually running. */
export function ActivityBar() {
  return (
    <div className="relative h-1 w-full overflow-hidden rounded-full bg-ink-700">
      <div className="absolute inset-y-0 w-1/3 rounded-full bg-gradient-to-r from-brand-500 to-cyanx-400 animate-slide" />
    </div>
  )
}
