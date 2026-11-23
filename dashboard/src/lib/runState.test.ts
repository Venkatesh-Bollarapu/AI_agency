import { describe, expect, it } from 'vitest'
import type { RunEvent } from '../types'
import { initialState, reduceEvents, taskProgress } from './runState'

let id = 0
function ev(event_type: string, extra: Partial<RunEvent> = {}): RunEvent {
  id += 1
  return {
    event_id: id, run_id: 'r1', project_id: 'r1', timestamp: 1000 + id, event_type,
    agent_name: null, task_id: null, stage: null, status: null, message: null, file_path: null,
    error_details: null, test_results: null, data: null, ...extra,
  }
}

const plan = {
  project_name: 'Demo', objective: 'demo', features: ['a'], technical_stack: { frontend: ['HTML'] }, deliverables: ['index.html'],
  tasks: [
    { task_id: 'T1', title: 'one', description: '' },
    { task_id: 'T2', title: 'two', description: '' },
    { task_id: 'T3', title: 'three', description: '' },
  ],
}

describe('runState reducer', () => {
  it('ignores duplicate and out-of-order events (replay safety)', () => {
    id = 0
    const a = ev('run_started', { message: 'Project request received', data: { description: 'x' } })
    const b = ev('file_created', { file_path: 'index.html', agent_name: 'Frontend Developer' })
    let s = reduceEvents(initialState(), [a, b])
    s = reduceEvents(s, [a, b]) // replayed after reconnect
    expect(s.feed).toHaveLength(2)
    expect(s.files['index.html'].changes).toBe(1)
    expect(s.lastEventId).toBe(2)
  })

  it('tracks provider waiting, rate limits and the retry attempt numbers', () => {
    id = 0
    let s = reduceEvents(initialState(), [
      ev('agent_thinking', { agent_name: 'Frontend Developer' }),
      ev('llm_request', { agent_name: 'Frontend Developer', data: { label: 'Worker model' } }),
      ev('provider_rate_limited', { agent_name: 'Frontend Developer', message: 'gemini is rate limited' }),
      ev('provider_wait', { agent_name: 'Frontend Developer', message: 'waiting', data: { attempt: 2, max_attempts: 3, wait_seconds: 30 } }),
    ])
    expect(s.provider.waiting).toBe(true)
    expect(s.provider.switches).toBe(1)
    expect(s.provider.wait).toMatchObject({ attempt: 2, max: 3 })
    expect(s.agents['Frontend Developer'].status).toBe('waiting')
    s = reduceEvents(s, [ev('llm_response', { agent_name: 'Frontend Developer', data: { model: 'gpt-oss', seconds: 2 } })])
    expect(s.provider.waiting).toBe(false)
    expect(s.agents['Frontend Developer'].status).toBe('working')
  })

  it('exhausted provider retries block the run with the real reason', () => {
    id = 0
    const s = reduceEvents(initialState(), [
      ev('provider_failed', { agent_name: 'Planner', message: 'Execution paused: provider request limit exceeded.', error_details: '429 x40' }),
    ])
    expect(s.agents.Planner.status).toBe('blocked')
    expect(s.blocked?.reason).toContain('provider request limit exceeded')
  })

  it('counts tasks as done only from QA-verified results, never from timers', () => {
    id = 0
    let s = reduceEvents(initialState(), [ev('plan_generated', { agent_name: 'Planner', data: { plan, version: 1 } })])
    expect(taskProgress(s)).toMatchObject({ total: 3, completed: 0, remaining: 3, verified: false })
    s = reduceEvents(s, [ev('requirements_reviewed', {
      agent_name: 'QA Evaluator', status: 'failed', data: { suite: 'Plan requirements review' },
      test_results: [
        { name: 'Task T1: one', passed: true, task_id: 'T1' },
        { name: 'Task T2: two', passed: false, task_id: 'T2' },
        { name: 'Feature: a', passed: true, task_id: null },
      ],
    })])
    expect(taskProgress(s)).toMatchObject({ total: 3, completed: 1, failed: 1, remaining: 2, verified: true })
  })

  it('only reports success when the backend final status is delivered', () => {
    id = 0
    const partial = reduceEvents(initialState(), [
      ev('run_finished', { status: 'partial', message: 'Final test still failing', data: { final_status: 'partial', outstanding: ['GET /api failed'] } }),
    ])
    expect(partial.final?.status).toBe('partial')
    expect(partial.final?.outstanding).toEqual(['GET /api failed'])
    const blocked = reduceEvents(initialState(), [ev('run_finished', { status: 'blocked', message: 'Repair limit reached', data: { final_status: 'blocked' } })])
    expect(blocked.final?.status).toBe('blocked')
    expect(blocked.blocked?.reason).toBe('Repair limit reached')
  })

  it('records test suites, repairs and the files changed during a repair', () => {
    id = 0
    const s = reduceEvents(initialState(), [
      ev('test_started', { agent_name: 'Testing Engineer', data: { suite: 'Runtime & browser test' } }),
      ev('test_result', { agent_name: 'Testing Engineer', status: 'failed', error_details: 'JS error', test_results: [{ name: 'Browser click', passed: false }], data: { suite: 'Runtime & browser test' } }),
      ev('test_finished', { agent_name: 'Testing Engineer', status: 'failed', test_results: [{ name: 'Browser click', passed: false }], data: { suite: 'Runtime & browser test' } }),
      ev('stage_changed', { stage: 'debugging' }),
      ev('repair_started', { agent_name: 'Completion Engineer', data: { attempt: 1, max_attempts: 5, failures: ['Browser click'] } }),
      ev('file_modified', { agent_name: 'Completion Engineer', file_path: 'app.js' }),
    ])
    expect(s.suites).toHaveLength(1)
    expect(s.suites[0].status).toBe('failed')
    expect(s.repairs[0]).toMatchObject({ attempt: 1, max: 5, files: ['app.js'] })
    expect(s.agents['Testing Engineer'].errors).toHaveLength(1)
  })

  it('shows a pending plan approval and clears it when answered', () => {
    id = 0
    let s = reduceEvents(initialState(), [ev('input_required', { agent_name: 'Planner', message: 'Your response:', data: { kind: 'plan_approval', options: ['approve'] } })])
    expect(s.pendingInput?.kind).toBe('plan_approval')
    expect(s.agents.Planner.status).toBe('waiting')
    s = reduceEvents(s, [ev('input_received', { agent_name: 'Planner', message: 'approve', data: { kind: 'plan_approval' } })])
    expect(s.pendingInput).toBeNull()
  })
})
