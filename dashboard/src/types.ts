// Shapes of the data sent by dashboard_server.py

export interface RunEvent {
  event_id: number
  run_id: string
  project_id: string
  timestamp: number // seconds since epoch
  event_type: string
  agent_name: string | null
  task_id: string | null
  stage: string | null
  status: string | null
  message: string | null
  file_path: string | null
  error_details: string | null
  test_results: TestResult[] | null
  data: Record<string, unknown> | null
}

export interface TestResult {
  name: string
  passed: boolean
  details?: string
  evidence?: string
  reason?: string
  fix?: string
  task_id?: string | null
  kind?: string
}

export interface Heartbeat {
  server_time: number
  alive: boolean
  last_event_age: number
  events: number
}

export interface RunMeta {
  run_id: string
  project_id?: string
  description?: string
  started_at?: number
  finished_at?: number
  status?: string
  summary?: string
  project_name?: string
  exit_code?: number
  alive?: boolean
  events?: number
  workspace?: string
}

export interface PlanTask {
  task_id: string
  title: string
  description: string
  required_skills?: string[]
  dependencies?: string[]
}

export interface Plan {
  project_name: string
  objective: string
  features: string[]
  technical_stack: Record<string, string[]>
  tasks: PlanTask[]
  deliverables: string[]
  dependencies?: string[]
}

export interface WorkspaceFile {
  path: string
  size: number
  mtime: number
  status: 'created' | 'modified' | 'existing'
}

export type AgentStatus = 'idle' | 'working' | 'waiting' | 'completed' | 'failed' | 'blocked'

export interface AgentState {
  name: string
  role: 'planner' | 'architect' | 'developer' | 'evaluator' | 'tester' | 'debugger' | 'devops'
  status: AgentStatus
  task: string | null
  taskStartedAt: number | null
  latest: string | null
  latestAt: number | null
  completed: string[]
  errors: { at: number; message: string; details?: string | null }[]
  filesWritten: number
  waitingFor: string | null
}

export interface TestSuiteRun {
  key: string
  suite: string
  agent: string | null
  startedAt: number
  finishedAt: number | null
  status: 'running' | 'passed' | 'failed'
  results: TestResult[]
  progress: { at: number; message: string }[]
}

export interface RepairRound {
  key: string
  agent: string
  attempt: number | null
  max: number | null
  at: number
  failures: string[]
  files: string[]
  newApproach: boolean
  message: string
}

export interface FileChange {
  path: string
  status: 'created' | 'modified' | 'deleted'
  agent: string | null
  at: number
  size?: number
  changes: number
}

export interface PendingInput {
  kind: string
  prompt: string
  options: string[]
  context: Record<string, unknown> | null
  eventId: number
  at: number
}

export interface ProviderState {
  waiting: boolean
  label: string | null
  since: number | null
  switches: number
  lastModel: string | null
  lastSeconds: number | null
  wait: { attempt: number; max: number; seconds: number; until: number } | null
  lastIssue: string | null
}

export interface FinalState {
  status: string // delivered | partial | blocked | failed | cancelled
  message: string
  at: number
  outstanding: string[]
  error: string | null
  projectName: string | null
  description: string | null
}

export interface FeedItem {
  id: number
  at: number
  type: string
  agent: string | null
  message: string
  tone: 'ok' | 'bad' | 'warn' | 'info' | 'dim' | 'user'
  details: string | null
  filePath: string | null
}
