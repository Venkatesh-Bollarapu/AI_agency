import {
  AlertTriangle, Ban, Bot, Brain, CheckCircle2, ChevronRight, CircleDot, ClipboardList, Container, FileEdit,
  FilePlus2, FileX2, FlaskConical, Hourglass, MessageSquare, RefreshCw, Terminal, Wrench, XCircle, Zap,
} from 'lucide-react'
import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { clock } from '../lib/format'
import type { RunState } from '../lib/runState'
import type { FeedItem } from '../types'
import { Panel } from './ui'

type Filter = 'key' | 'all' | 'files' | 'tests' | 'provider' | 'raw'

const FILTERS: [Filter, string][] = [['key', 'Key events'], ['all', 'Everything'], ['files', 'Files'], ['tests', 'Tests'], ['provider', 'AI provider'], ['raw', 'Raw log']]

const TEST_TYPES = /^(test_|evaluation_|verification_|requirements_|repair_)/
const PROVIDER_TYPES = /^(provider_|llm_)/
const NOISY = new Set(['agent_thinking', 'tool_call', 'llm_response', 'provider_rate_limited', 'provider_retry'])

function icon(item: FeedItem): ReactNode {
  const t = item.type
  if (t === 'file_created') return <FilePlus2 size={14} className="text-emerald-400" />
  if (t === 'file_modified') return <FileEdit size={14} className="text-sky-400" />
  if (t === 'file_deleted') return <FileX2 size={14} className="text-amber-400" />
  if (t === 'agent_thinking') return <Brain size={14} className="text-violet-300" />
  if (t === 'tool_call') return <Wrench size={14} className="text-ink-400" />
  if (t === 'command_finished') return <Terminal size={14} className={item.tone === 'bad' ? 'text-red-400' : 'text-emerald-400'} />
  if (t.startsWith('provider_wait')) return <Hourglass size={14} className="text-amber-300" />
  if (t === 'provider_failed' || t.endsWith('blocked')) return <Ban size={14} className="text-orange-400" />
  if (t.startsWith('provider_') || t === 'llm_response') return <Zap size={14} className="text-amber-300" />
  if (t === 'repair_started') return <RefreshCw size={14} className="text-rose-300" />
  if (t.startsWith('test_') || t.startsWith('verification_') || t.startsWith('evaluation_') || t === 'requirements_reviewed')
    return item.tone === 'bad' ? <XCircle size={14} className="text-red-400" /> : item.tone === 'ok' ? <CheckCircle2 size={14} className="text-emerald-400" /> : <FlaskConical size={14} className="text-cyan-300" />
  if (t.startsWith('docker')) return <Container size={14} className="text-blue-300" />
  if (t.startsWith('plan') || t === 'requirements_analyzed') return <ClipboardList size={14} className="text-violet-300" />
  if (t.startsWith('input') || t.startsWith('user_') || t === 'agent_message') return <MessageSquare size={14} className="text-amber-200" />
  if (t === 'agent_started' || t === 'team_assembled' || t === 'agent_registered') return <Bot size={14} className="text-cyan-300" />
  if (item.tone === 'bad') return <XCircle size={14} className="text-red-400" />
  if (item.tone === 'warn') return <AlertTriangle size={14} className="text-amber-300" />
  if (item.tone === 'ok') return <CheckCircle2 size={14} className="text-emerald-400" />
  return <CircleDot size={14} className="text-ink-400" />
}

const TONE: Record<FeedItem['tone'], string> = {
  ok: 'text-ink-100', bad: 'text-red-200', warn: 'text-amber-100', info: 'text-ink-200', dim: 'text-ink-400', user: 'text-amber-200',
}

function Row({ item }: { item: FeedItem }) {
  const [open, setOpen] = useState(false)
  const label = item.type === 'file_created' ? `Created: ${item.filePath}` : item.type === 'file_modified' ? `Modified: ${item.filePath}`
    : item.type === 'file_deleted' ? `Deleted: ${item.filePath}` : item.message
  return (
    <div className="group animate-in">
      <div className={`flex items-start gap-2 rounded px-2 py-[3px] hover:bg-ink-800/70 ${item.details ? 'cursor-pointer' : ''}`} onClick={() => item.details && setOpen(!open)}>
        <span className="shrink-0 pt-px font-mono text-[11px] tabular-nums text-ink-500">[{clock(item.at)}]</span>
        <span className="shrink-0 pt-0.5">{icon(item)}</span>
        <span className={`min-w-0 flex-1 break-words ${TONE[item.tone]}`}>
          {item.agent && !['System', 'You'].includes(item.agent) && !label.startsWith(item.agent) && (
            <span className="mr-1.5 text-[11px] font-semibold text-cyan-300/80">{item.agent}</span>
          )}
          {label}
        </span>
        {item.details && <ChevronRight size={13} className={`mt-0.5 shrink-0 text-ink-500 transition ${open ? 'rotate-90' : ''}`} />}
      </div>
      {open && item.details && (
        <pre className="mx-2 mb-1 ml-[5.5rem] max-h-60 overflow-auto rounded border border-ink-700 bg-ink-950 p-2 font-mono text-[11px] whitespace-pre-wrap text-ink-300">{item.details}</pre>
      )}
    </div>
  )
}

export function ActivityFeed({ state, height = 'h-[460px]', initialFilter = 'key' }: { state: RunState; height?: string; initialFilter?: Filter }) {
  const [filter, setFilter] = useState<Filter>(initialFilter)
  const [follow, setFollow] = useState(true)
  const box = useRef<HTMLDivElement>(null)

  const items = useMemo(() => {
    const f = state.feed
    switch (filter) {
      case 'key': return f.filter((i) => !NOISY.has(i.type) || i.tone === 'bad')
      case 'files': return f.filter((i) => i.type.startsWith('file_'))
      case 'tests': return f.filter((i) => TEST_TYPES.test(i.type) || i.type === 'command_finished')
      case 'provider': return f.filter((i) => PROVIDER_TYPES.test(i.type))
      default: return f
    }
  }, [state.feed, filter])

  const count = filter === 'raw' ? state.log.length : items.length
  useEffect(() => {
    if (follow && box.current) box.current.scrollTop = box.current.scrollHeight
  }, [count, follow, filter])

  return (
    <Panel
      title="Live activity" icon={<Terminal size={14} />}
      right={<span className="text-xs text-ink-500">{count} {filter === 'raw' ? 'lines' : 'events'}</span>}
    >
      <div className="flex flex-wrap gap-1 border-b border-ink-700 px-3 py-2">
        {FILTERS.map(([key, label]) => (
          <button key={key} onClick={() => setFilter(key)}
            className={`rounded-md px-2 py-1 text-xs transition ${filter === key ? 'bg-brand-500/20 text-brand-300' : 'text-ink-400 hover:bg-ink-800 hover:text-ink-200'}`}>{label}</button>
        ))}
        <label className="ml-auto flex items-center gap-1.5 text-xs text-ink-400">
          <input type="checkbox" checked={follow} onChange={(e) => setFollow(e.target.checked)} className="accent-brand-500" /> Follow
        </label>
      </div>
      <div
        ref={box}
        onScroll={(e) => {
          const el = e.currentTarget
          const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 40
          if (atBottom !== follow) setFollow(atBottom)
        }}
        className={`${height} overflow-auto bg-ink-950/70 px-1 py-2 font-mono text-[12.5px] leading-relaxed`}
      >
        {filter === 'raw'
          ? state.log.length
            ? state.log.map((l) => (
              <div key={l.id} className="flex gap-2 px-2 whitespace-pre-wrap break-words text-ink-300">
                <span className="shrink-0 text-ink-600">{clock(l.at)}</span><span>{l.text}</span>
              </div>))
            : <div className="px-3 py-6 text-center text-ink-500">No terminal output yet.</div>
          : items.length
            ? items.map((i) => <Row key={i.id} item={i} />)
            : <div className="px-3 py-6 text-center text-ink-500">No {filter === 'key' || filter === 'all' ? '' : filter} events yet.</div>}
      </div>
    </Panel>
  )
}
