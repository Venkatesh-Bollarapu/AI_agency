import { useEffect, useRef, useState } from 'react'
import { initialState, reduceEvents, type RunState } from '../lib/runState'
import type { Heartbeat, RunEvent } from '../types'

export type ConnectionState = 'connecting' | 'live' | 'reconnecting' | 'offline' | 'closed'

export interface StreamInfo {
  state: RunState
  connection: ConnectionState
  lastHeartbeat: Heartbeat | null
  lastHeartbeatAt: number | null // client time (s)
  processAlive: boolean | null
  reconnectAttempts: number
}

const STALE_AFTER = 10_000 // no heartbeat/event for this long -> reconnect
const FLUSH_MS = 120

/**
 * Subscribes to /api/runs/:id/events (SSE). Replays from event 0 on mount, then
 * reconnects with ?after=<last id> after any drop, so nothing is lost or duplicated.
 * Heartbeats only update connection info; they never change run progress.
 */
export function useRunStream(runId: string | null): StreamInfo {
  const [state, setState] = useState<RunState>(initialState)
  const [connection, setConnection] = useState<ConnectionState>('connecting')
  const [beat, setBeat] = useState<{ hb: Heartbeat | null; at: number | null }>({ hb: null, at: null })
  const [attempts, setAttempts] = useState(0)

  const lastId = useRef(0)
  const buffer = useRef<RunEvent[]>([])
  const lastSignal = useRef(0)

  useEffect(() => {
    setState(initialState())
    setBeat({ hb: null, at: null })
    setAttempts(0)
    lastId.current = 0
    buffer.current = []
    if (!runId) {
      setConnection('closed')
      return
    }

    let source: EventSource | null = null
    let retryTimer: ReturnType<typeof setTimeout> | null = null
    let disposed = false
    let failures = 0
    let finished = false

    const flushTimer = setInterval(() => {
      if (!buffer.current.length) return
      const batch = buffer.current
      buffer.current = []
      setState((prev) => reduceEvents(prev, batch))
    }, FLUSH_MS)

    const connect = () => {
      if (disposed) return
      setConnection(failures ? 'reconnecting' : 'connecting')
      lastSignal.current = Date.now() // give the new connection a full STALE_AFTER window
      source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events?after=${lastId.current}`)
      source.onopen = () => {
        failures = 0
        setAttempts(0)
        lastSignal.current = Date.now()
        setConnection('live')
      }
      source.addEventListener('run', (msg) => {
        lastSignal.current = Date.now()
        const event = JSON.parse((msg as MessageEvent).data) as RunEvent
        if (event.event_id <= lastId.current) return // duplicate
        lastId.current = event.event_id
        if (event.event_type === 'run_finished') finished = true
        buffer.current.push(event)
      })
      source.addEventListener('heartbeat', (msg) => {
        lastSignal.current = Date.now()
        const hb = JSON.parse((msg as MessageEvent).data) as Heartbeat
        setBeat({ hb, at: Date.now() / 1000 })
        setConnection('live')
        if (finished && !hb.alive && hb.events <= lastId.current) {
          // Run is over and everything is delivered: stop streaming.
          source?.close()
          setConnection('closed')
        }
      })
      source.onerror = () => {
        source?.close()
        if (disposed) return
        failures += 1
        setAttempts(failures)
        setConnection(failures >= 3 ? 'offline' : 'reconnecting')
        const delay = Math.min(1000 * 2 ** (failures - 1), 15000)
        retryTimer = setTimeout(connect, delay)
      }
    }

    // Watchdog: a silently dead connection (no heartbeat) is forced to reconnect.
    const watchdog = setInterval(() => {
      if (!source || source.readyState === EventSource.CLOSED) return
      if (Date.now() - lastSignal.current > STALE_AFTER) {
        source.close()
        failures += 1
        setAttempts(failures)
        setConnection(failures >= 3 ? 'offline' : 'reconnecting')
        lastSignal.current = Date.now()
        connect()
      }
    }, 2000)

    connect()
    return () => {
      disposed = true
      source?.close()
      if (retryTimer) clearTimeout(retryTimer)
      clearInterval(flushTimer)
      clearInterval(watchdog)
    }
  }, [runId])

  return {
    state,
    connection,
    lastHeartbeat: beat.hb,
    lastHeartbeatAt: beat.at,
    processAlive: beat.hb ? beat.hb.alive : null,
    reconnectAttempts: attempts,
  }
}
