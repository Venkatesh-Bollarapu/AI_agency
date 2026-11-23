// Pure reducer: everything the dashboard shows is derived from real backend events.
// Replaying the same events always produces the same state (refresh-safe).

import type {
  AgentState, FeedItem, FileChange, FinalState, PendingInput, Plan, ProviderState, RepairRound,
  RunEvent, TestResult, TestSuiteRun,
} from '../types'

export const STAGES = [
  { key: 'planning', label: 'Planning' },
  { key: 'team', label: 'Team assembly' },
  { key: 'development', label: 'Development' },
  { key: 'review', label: 'Review' },
  { key: 'testing', label: 'Testing' },
  { key: 'debugging', label: 'Debugging' },
  { key: 'packaging', label: 'Packaging' },
  { key: 'done', label: 'Completion' },
] as const

export interface StageVisit { stage: string; startedAt: number; endedAt: number | null }

export interface RunState {
  lastEventId: number
  startedAt: number | null
  lastEventAt: number | null
  description: string | null
  stage: string | null
  stageVisits: StageVisit[]
  plan: Plan | null
  planVersion: number | null
  planApproved: boolean
  pendingInput: PendingInput | null
  agents: Record<string, AgentState>
  agentOrder: string[]
  activeAgent: string | null
  currentTask: { agent: string | null; text: string; since: number } | null
  provider: ProviderState
  files: Record<string, FileChange>
  suites: TestSuiteRun[]
  repairs: RepairRound[]
  verification: { round: number; max: number | null; status: string } | null
  requirements: TestResult[]
  blocked: { reason: string; at: number } | null
  final: FinalState | null
  feed: FeedItem[]
  log: { id: number; at: number; text: string }[]
}

const FIXED_AGENTS: [string, AgentState['role']][] = [
  ['Planner', 'planner'],
  ['Workforce Architect', 'architect'],
  ['QA Evaluator', 'evaluator'],
  ['Testing Engineer', 'tester'],
  ['Completion Engineer', 'debugger'],
  ['DevOps Engineer', 'devops'],
]

function newAgent(name: string, role: AgentState['role']): AgentState {
  return {
    name, role, status: 'idle', task: null, taskStartedAt: null, latest: null, latestAt: null,
    completed: [], errors: [], filesWritten: 0, waitingFor: null,
  }
}

export function initialState(): RunState {
  const agents: Record<string, AgentState> = {}
  FIXED_AGENTS.forEach(([n, r]) => (agents[n] = newAgent(n, r)))
  return {
    lastEventId: 0, startedAt: null, lastEventAt: null, description: null, stage: null, stageVisits: [],
    plan: null, planVersion: null, planApproved: false, pendingInput: null,
    agents, agentOrder: FIXED_AGENTS.map(([n]) => n), activeAgent: null, currentTask: null,
    provider: { waiting: false, label: null, since: null, switches: 0, lastModel: null, lastSeconds: null, wait: null, lastIssue: null },
    files: {}, suites: [], repairs: [], verification: null, requirements: [], blocked: null, final: null,
    feed: [], log: [],
  }
}

const IGNORE_AGENT = new Set(['System', 'You'])
const MAX_FEED = 2500
const MAX_LOG = 4000

function ensureAgent(s: RunState, name: string | null): AgentState | null {
  if (!name || IGNORE_AGENT.has(name)) return null
  if (!s.agents[name]) {
    s.agents[name] = newAgent(name, 'developer')
    // Developers are shown after the Workforce Architect.
    const idx = s.agentOrder.indexOf('Workforce Architect') + 1
    const devCount = s.agentOrder.filter((n) => s.agents[n]?.role === 'developer').length
    s.agentOrder.splice(idx + devCount, 0, name)
  }
  return s.agents[name]
}

function activate(s: RunState, name: string | null, task: string | null, at: number) {
  const agent = ensureAgent(s, name)
  if (!agent) return
  if (s.activeAgent && s.activeAgent !== name) {
    const prev = s.agents[s.activeAgent]
    if (prev && (prev.status === 'working' || prev.status === 'waiting')) {
      prev.status = 'idle'
      prev.waitingFor = null
    }
  }
  s.activeAgent = name
  if (agent.status !== 'blocked' || task) agent.status = 'working'
  agent.waitingFor = null
  if (task) {
    agent.task = task
    agent.taskStartedAt = at
    s.currentTask = { agent: name, text: task, since: at }
  } else if (!agent.taskStartedAt) {
    agent.taskStartedAt = at
  }
}

const str = (v: unknown): string | null => (typeof v === 'string' ? v : v == null ? null : String(v))
const num = (v: unknown): number | null => (typeof v === 'number' && isFinite(v) ? v : null)
const arr = (v: unknown): string[] => (Array.isArray(v) ? v.map(String) : [])

function feed(s: RunState, e: RunEvent, tone: FeedItem['tone'], message?: string, details?: string | null) {
  s.feed.push({
    id: e.event_id, at: e.timestamp, type: e.event_type, agent: e.agent_name,
    message: message ?? e.message ?? e.event_type, tone, details: details ?? e.error_details ?? null,
    filePath: e.file_path,
  })
  if (s.feed.length > MAX_FEED) s.feed.splice(0, s.feed.length - MAX_FEED)
}

function suiteFor(s: RunState, e: RunEvent, suite: string): TestSuiteRun {
  const open = [...s.suites].reverse().find((t) => t.suite === suite && t.status === 'running')
  if (open) return open
  const created: TestSuiteRun = {
    key: `${suite}#${e.event_id}`, suite, agent: e.agent_name, startedAt: e.timestamp, finishedAt: null,
    status: 'running', results: [], progress: [],
  }
  s.suites.push(created)
  return created
}

export function applyEvent(s: RunState, e: RunEvent): void {
  if (e.event_id <= s.lastEventId) return // duplicate (replay / reconnect)
  s.lastEventId = e.event_id
  s.lastEventAt = e.timestamp
  const d = e.data ?? {}
  const agentName = e.agent_name
  const agent = ['file_created', 'file_modified', 'file_deleted', 'log'].includes(e.event_type) ? null : ensureAgent(s, agentName)
  if (agent && e.message && e.event_type !== 'log' && e.event_type !== 'llm_request' && e.event_type !== 'llm_response') {
    agent.latest = e.message
    agent.latestAt = e.timestamp
  }

  switch (e.event_type) {
    case 'log':
      s.log.push({ id: e.event_id, at: e.timestamp, text: e.message ?? '' })
      if (s.log.length > MAX_LOG) s.log.splice(0, s.log.length - MAX_LOG)
      return

    case 'run_started':
      s.startedAt = e.timestamp
      s.description = str(d.description)
      feed(s, e, 'ok')
      return

    case 'stage_changed': {
      const stage = e.stage ?? str(d.stage)
      if (!stage) return
      const last = s.stageVisits[s.stageVisits.length - 1]
      if (last && last.stage !== stage && last.endedAt == null) last.endedAt = e.timestamp
      if (!last || last.stage !== stage) s.stageVisits.push({ stage, startedAt: e.timestamp, endedAt: stage === 'done' ? e.timestamp : null })
      s.stage = stage
      feed(s, e, 'info', `Stage: ${e.message ?? stage}`)
      return
    }

    case 'agent_started':
    case 'task_started':
      activate(s, agentName, e.message ?? str(d.task), e.timestamp)
      feed(s, e, 'info')
      return

    case 'agent_thinking':
      activate(s, agentName, null, e.timestamp)
      if (agent) {
        agent.task = agent.task ?? 'Deciding the next step'
        s.currentTask = { agent: agentName, text: e.message ?? 'Thinking', since: e.timestamp }
      }
      feed(s, e, 'dim')
      return

    case 'agent_message':
      feed(s, e, 'info', `${agentName}: ${e.message}`)
      return

    case 'requirements_analyzed':
      if (agent) agent.completed.push(e.message ?? 'Requirements analyzed')
      feed(s, e, 'ok')
      return

    case 'plan_generated':
      s.plan = (d.plan as Plan) ?? s.plan
      s.planVersion = num(d.version)
      if (agent) agent.completed.push(e.message ?? 'Plan generated')
      feed(s, e, 'ok')
      return

    case 'input_required': {
      const kind = str(d.kind) ?? 'other'
      s.pendingInput = kind === 'description' ? null : {
        kind, prompt: e.message ?? '', options: arr(d.options),
        context: (d.context as Record<string, unknown>) ?? null, eventId: e.event_id, at: e.timestamp,
      }
      if (agent && kind !== 'description') {
        agent.status = 'waiting'
        agent.waitingFor = 'your input'
      }
      if (kind !== 'description') {
        const q = kind === 'question' ? str((d.context as Record<string, unknown> | null)?.question) : null
        feed(s, e, 'warn', kind === 'plan_approval' ? 'Waiting for you to approve the plan'
          : q ? `Question for you: ${q}` : 'Waiting for your input')
      }
      return
    }

    case 'input_received':
      s.pendingInput = null
      if (agent) { agent.status = 'working'; agent.waitingFor = null }
      if (str(d.kind) !== 'description') feed(s, e, 'user', `You answered: ${e.message || '(empty)'}`)
      return

    case 'plan_approved':
      s.planApproved = true
      s.plan = (d.plan as Plan) ?? s.plan
      feed(s, e, 'ok')
      return

    case 'team_assembled':
      arr(d.roles).forEach((r) => ensureAgent(s, r))
      if (agent) agent.completed.push(e.message ?? 'Team assembled')
      feed(s, e, 'ok')
      return

    case 'agent_registered':
      if (agent) { agent.task = str(d.task); agent.status = 'idle' }
      if (s.agents['Workforce Architect']) s.agents['Workforce Architect'].completed.push(`Specified ${agentName}`)
      feed(s, e, 'ok')
      return

    case 'tool_call': {
      activate(s, agentName, null, e.timestamp)
      if (agent) s.currentTask = { agent: agentName, text: e.message ?? 'Using a tool', since: e.timestamp }
      feed(s, e, 'dim', `${e.message}`)
      return
    }

    case 'command_finished':
      if (e.status === 'failed' && agent) agent.errors.push({ at: e.timestamp, message: e.message ?? 'Command failed', details: e.error_details })
      feed(s, e, e.status === 'failed' ? 'bad' : 'ok')
      return

    case 'file_created':
    case 'file_modified':
    case 'file_deleted': {
      const path = e.file_path ?? ''
      const prev = s.files[path]
      const status = e.event_type === 'file_deleted' ? 'deleted'
        : prev?.status === 'created' || (!prev && e.event_type === 'file_created') ? 'created' : 'modified'
      s.files[path] = { path, status, agent: agentName, at: e.timestamp, size: num(d.size) ?? undefined, changes: (prev?.changes ?? 0) + 1 }
      if (agentName && s.agents[agentName] && e.event_type !== 'file_deleted') s.agents[agentName].filesWritten++
      const repair = s.repairs[s.repairs.length - 1]
      if (repair && s.stage === 'debugging' && !repair.files.includes(path)) repair.files.push(path)
      feed(s, e, e.event_type === 'file_deleted' ? 'warn' : 'ok')
      return
    }

    case 'llm_request':
      s.provider = { ...s.provider, waiting: true, label: str(d.label), since: e.timestamp, switches: 0, wait: null, lastIssue: null }
      if (agent && agent.status !== 'blocked') { agent.status = 'waiting'; agent.waitingFor = 'AI provider' }
      return

    case 'llm_response':
      s.provider = { ...s.provider, waiting: false, lastModel: str(d.model), lastSeconds: num(d.seconds), wait: null }
      if (agent && agent.status === 'waiting' && agent.waitingFor === 'AI provider') { agent.status = 'working'; agent.waitingFor = null }
      if ((num(d.skipped_models) ?? 0) > 0) feed(s, e, 'dim', `${e.message} (after skipping ${d.skipped_models} busy model(s))`)
      return

    case 'provider_rate_limited':
    case 'provider_retry':
      s.provider = { ...s.provider, switches: s.provider.switches + 1, lastIssue: e.message }
      feed(s, e, 'warn')
      return

    case 'provider_wait': {
      const seconds = num(d.wait_seconds) ?? 0
      s.provider = {
        ...s.provider, waiting: true, lastIssue: e.message,
        wait: { attempt: num(d.attempt) ?? 0, max: num(d.max_attempts) ?? 0, seconds, until: e.timestamp + seconds },
      }
      feed(s, e, 'warn')
      return
    }

    case 'provider_failed':
      s.provider = { ...s.provider, waiting: false, lastIssue: e.message }
      if (agent) { agent.status = 'blocked'; agent.errors.push({ at: e.timestamp, message: e.message ?? 'Provider failed', details: e.error_details }) }
      s.blocked = { reason: `${e.message} ${e.error_details ?? ''}`.trim(), at: e.timestamp }
      feed(s, e, 'bad')
      return

    case 'evaluation_started':
      activate(s, agentName, e.message, e.timestamp)
      suiteFor(s, e, `${str(d.target) ?? 'Agent'} evaluation`)
      feed(s, e, 'info')
      return

    case 'evaluation_finished': {
      const suite = suiteFor(s, e, str(d.suite) ?? `${str(d.target)} evaluation`)
      suite.results = e.test_results ?? []
      suite.status = e.status === 'passed' ? 'passed' : 'failed'
      suite.finishedAt = e.timestamp
      if (agent) agent.completed.push(e.message ?? 'Evaluation')
      feed(s, e, e.status === 'passed' ? 'ok' : 'bad')
      return
    }

    case 'test_started':
    case 'test_progress': {
      activate(s, agentName, e.event_type === 'test_started' ? e.message : null, e.timestamp)
      const suite = suiteFor(s, e, str(d.suite) ?? 'Tests')
      if (e.event_type === 'test_progress') {
        suite.progress.push({ at: e.timestamp, message: e.message ?? '' })
        s.currentTask = { agent: agentName, text: e.message ?? '', since: e.timestamp }
      }
      feed(s, e, 'info')
      return
    }

    case 'test_result': {
      const suite = suiteFor(s, e, str(d.suite) ?? 'Tests')
      for (const r of e.test_results ?? []) suite.results.push(r)
      if (e.status === 'failed' && agent) agent.errors.push({ at: e.timestamp, message: e.message ?? 'Test failed', details: e.error_details })
      feed(s, e, e.status === 'passed' ? 'ok' : 'bad')
      return
    }

    case 'test_finished':
    case 'requirements_reviewed': {
      const suite = suiteFor(s, e, str(d.suite) ?? 'Tests')
      if (e.test_results) suite.results = e.test_results
      suite.status = e.status === 'passed' ? 'passed' : 'failed'
      suite.finishedAt = e.timestamp
      if (e.event_type === 'requirements_reviewed') s.requirements = e.test_results ?? []
      if (agent) agent.completed.push(e.message ?? 'Test run')
      feed(s, e, e.status === 'passed' ? 'ok' : 'bad')
      return
    }

    case 'verification_round_started':
      s.verification = { round: num(d.round) ?? 0, max: num(d.max_rounds) || null, status: 'running' }
      activate(s, agentName, e.message, e.timestamp)
      feed(s, e, 'info')
      return

    case 'verification_passed':
      if (s.verification) s.verification.status = 'passed'
      if (agent) { agent.status = 'completed'; agent.completed.push(e.message ?? 'Verified') }
      feed(s, e, 'ok')
      return

    case 'verification_failed':
      if (s.verification) s.verification.status = 'failed'
      feed(s, e, 'bad', e.message ?? undefined, arr(d.problems).join('\n') || null)
      return

    case 'verification_error':
      feed(s, e, 'warn')
      return

    case 'verification_blocked':
    case 'agent_blocked':
      if (agent) { agent.status = 'blocked'; agent.errors.push({ at: e.timestamp, message: e.message ?? 'Blocked', details: e.error_details }) }
      if (e.event_type === 'verification_blocked') {
        if (s.verification) s.verification.status = 'blocked'
        s.blocked = { reason: e.message ?? 'Blocked', at: e.timestamp }
      }
      feed(s, e, 'bad')
      return

    case 'repair_started': {
      activate(s, agentName, e.message, e.timestamp)
      s.repairs.push({
        key: `repair#${e.event_id}`, agent: agentName ?? 'Agent', attempt: num(d.attempt), max: num(d.max_attempts),
        at: e.timestamp, failures: arr(d.failures), files: [], newApproach: Boolean(d.new_approach), message: e.message ?? '',
      })
      feed(s, e, 'warn')
      return
    }

    case 'agent_finished':
      if (agent) { agent.status = 'completed'; agent.completed.push(e.message ?? 'Finished'); agent.waitingFor = null }
      if (s.activeAgent === agentName) s.activeAgent = null
      feed(s, e, 'ok')
      return

    case 'agent_failed':
      if (agent) { agent.status = 'failed'; agent.errors.push({ at: e.timestamp, message: e.message ?? 'Failed', details: e.error_details }) }
      feed(s, e, 'bad')
      return

    case 'docker_files_written':
      if (agent) agent.completed.push(e.message ?? 'Docker files written')
      feed(s, e, 'ok', e.message ?? undefined, arr(d.files).join('\n') || null)
      return

    case 'docker_unavailable':
      feed(s, e, 'warn')
      return

    case 'user_message_sent':
      feed(s, e, 'user', `You → team: ${e.message}`)
      return

    case 'user_message_received':
      feed(s, e, 'ok')
      return

    case 'run_finished': {
      const status = str(d.final_status) ?? e.status ?? 'failed'
      s.final = {
        status, message: e.message ?? '', at: e.timestamp, outstanding: arr(d.outstanding), error: e.error_details,
        projectName: str(d.project_name) ?? s.plan?.project_name ?? null,
        description: str(d.description) ?? s.plan?.objective ?? s.description,
      }
      s.pendingInput = null
      s.provider = { ...s.provider, waiting: false, wait: null }
      const last = s.stageVisits[s.stageVisits.length - 1]
      if (last && last.endedAt == null) last.endedAt = e.timestamp
      if (status === 'blocked') s.blocked = s.blocked ?? { reason: e.message ?? 'Blocked', at: e.timestamp }
      Object.values(s.agents).forEach((a) => { if (a.status === 'working' || a.status === 'waiting') { a.status = 'idle'; a.waitingFor = null } })
      s.activeAgent = null
      feed(s, e, status === 'delivered' ? 'ok' : status === 'cancelled' ? 'warn' : 'bad')
      return
    }

    default:
      if (e.message) feed(s, e, e.status === 'failed' ? 'bad' : 'info')
  }
}

export function reduceEvents(state: RunState, events: RunEvent[]): RunState {
  if (!events.length) return state
  // structuredClone keeps the reducer pure while letting applyEvent mutate a draft.
  const next = structuredClone(state)
  for (const e of events) applyEvent(next, e)
  return next
}

/** Task progress from the latest QA review of plan tasks (never from timers). */
export function taskProgress(s: RunState) {
  const total = s.plan?.tasks.length ?? 0
  const latest = new Map<string, boolean>()
  for (const r of s.requirements) if (r.task_id) latest.set(r.task_id, r.passed)
  const completed = [...latest.values()].filter(Boolean).length
  const failed = [...latest.values()].filter((v) => !v).length
  return { total, completed, failed, remaining: Math.max(0, total - completed), verified: latest.size > 0 }
}
