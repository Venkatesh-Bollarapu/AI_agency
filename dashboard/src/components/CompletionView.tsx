import { AlertTriangle, CheckCircle2, Code2, Download, FileText, PlayCircle, Users, XCircle } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { api, zipUrl } from '../lib/api'
import { clock, duration } from '../lib/format'
import type { RunState } from '../lib/runState'
import type { WorkspaceFile } from '../types'
import { Panel, RunStatusBadge } from './ui'

function runInstructions(files: WorkspaceFile[]): { title: string; cmd: string }[] {
  const has = (p: RegExp) => files.some((f) => p.test(f.path))
  const out: { title: string; cmd: string }[] = []
  if (has(/^docker-compose\.ya?ml$/)) out.push({ title: 'With Docker (see DOCKER.md)', cmd: 'docker compose up --build' })
  const pkgs = files.filter((f) => /(^|\/)package\.json$/.test(f.path)).map((f) => f.path.replace(/\/?package\.json$/, '') || '.')
  for (const dir of pkgs) out.push({ title: `Node project in ${dir}`, cmd: `${dir !== '.' ? `cd ${dir} && ` : ''}npm install && npm start   # or: npm run dev` })
  const reqs = files.filter((f) => /(^|\/)requirements\.txt$/.test(f.path)).map((f) => f.path.replace(/\/?requirements\.txt$/, '') || '.')
  for (const dir of reqs) out.push({ title: `Python project in ${dir}`, cmd: `${dir !== '.' ? `cd ${dir} && ` : ''}pip install -r requirements.txt` })
  if (!pkgs.length && !reqs.length && has(/(^|\/)index\.html$/)) {
    const idx = files.find((f) => /(^|\/)index\.html$/.test(f.path))!
    out.push({ title: 'Static site', cmd: `Open ${idx.path} in a browser   (or: python -m http.server 8000)` })
  }
  if (has(/^README\.md$/i)) out.push({ title: 'Project notes', cmd: 'See README.md in the project' })
  return out
}

export function CompletionView({ state, onViewSource }: { state: RunState; onViewSource: () => void }) {
  const [files, setFiles] = useState<WorkspaceFile[]>([])
  const final = state.final
  useEffect(() => {
    if (final) api.files().then((r) => setFiles(r.files)).catch(() => setFiles([]))
  }, [final])

  const latestSuites = useMemo(() => {
    const map = new Map<string, (typeof state.suites)[number]>()
    for (const s of state.suites) if (s.status !== 'running') map.set(s.suite, s)
    return [...map.values()]
  }, [state.suites])

  if (!final) return null
  const ok = final.status === 'delivered'
  const created = Object.values(state.files).filter((f) => f.status === 'created').length
  const modified = Object.values(state.files).filter((f) => f.status === 'modified').length
  const involved = Object.values(state.agents).filter((a) => a.completed.length || a.errors.length || a.filesWritten)
  const total = state.startedAt ? final.at - state.startedAt : null
  const plan = state.plan

  return (
    <div className="grid gap-4 animate-in">
      <section className={`panel overflow-hidden ${ok ? 'border-emerald-500/40' : 'border-amber-500/40'}`}>
        <div className={`flex flex-wrap items-center gap-4 p-5 ${ok ? 'bg-gradient-to-r from-emerald-500/15 to-cyan-500/5' : 'bg-gradient-to-r from-amber-500/10 to-transparent'}`}>
          <div className={`grid size-12 place-items-center rounded-xl ${ok ? 'bg-emerald-500/20 text-emerald-300' : 'bg-amber-500/15 text-amber-300'}`}>
            {ok ? <CheckCircle2 size={26} /> : final.status === 'failed' ? <XCircle size={26} /> : <AlertTriangle size={26} />}
          </div>
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <h1 className="text-xl font-semibold text-ink-100">{final.projectName ?? plan?.project_name ?? 'Project'}</h1>
              <RunStatusBadge status={final.status} />
            </div>
            <p className="mt-1 text-sm text-ink-300">{final.description ?? state.description}</p>
            <p className="mt-1 text-xs text-ink-400">{final.message}</p>
          </div>
          <div className="flex flex-wrap gap-2">
            <a href={zipUrl} className="btn btn-primary"><Download size={15} />Download project</a>
            <button className="btn" onClick={onViewSource}><Code2 size={15} />View source code</button>
          </div>
        </div>
        <div className="grid grid-cols-2 gap-2 border-t border-ink-700 p-4 sm:grid-cols-5">
          {[
            ['Development time', duration(total)],
            ['Agents involved', involved.length],
            ['Files created', created],
            ['Files modified', modified],
            ['Finished at', clock(final.at)],
          ].map(([k, v]) => (
            <div key={k as string} className="rounded-lg border border-ink-700 bg-ink-900/60 px-3 py-2">
              <div className="text-[10px] uppercase tracking-wider text-ink-500">{k}</div>
              <div className="text-lg font-semibold tabular-nums text-ink-100">{v}</div>
            </div>
          ))}
        </div>
      </section>

      {(final.outstanding.length > 0 || final.error || !ok) && (
        <Panel title="Outstanding issues & warnings" icon={<AlertTriangle size={14} />}>
          <div className="grid gap-2 p-4 text-sm">
            {!ok && <div className="text-amber-200">This project is <b>not</b> marked as completed successfully. Final status reported by the backend: <b>{final.status}</b>.</div>}
            {final.outstanding.length > 0 && <ul className="list-disc space-y-1 pl-5 text-red-200/90">{final.outstanding.map((o, i) => <li key={i} className="break-words">{o}</li>)}</ul>}
            {final.error && <pre className="max-h-60 overflow-auto rounded border border-red-500/30 bg-red-500/5 p-2 font-mono text-xs whitespace-pre-wrap text-red-200">{final.error}</pre>}
            {state.feed.some((f) => f.type === 'docker_unavailable') && (
              <div className="text-ink-300">Docker was not installed on this machine, so the containers were not run. A clean-install test was used instead.</div>
            )}
          </div>
        </Panel>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <Panel title="Test results" icon={<CheckCircle2 size={14} />}>
          <ul className="grid gap-1.5 p-4 text-sm">
            {latestSuites.length ? latestSuites.map((s) => {
              const p = s.results.filter((r) => r.passed).length
              return (
                <li key={s.key} className="flex items-center gap-2">
                  {s.status === 'passed' ? <CheckCircle2 size={14} className="text-emerald-400" /> : <XCircle size={14} className="text-red-400" />}
                  <span className="min-w-0 flex-1 truncate text-ink-200">{s.suite}</span>
                  <span className="tabular-nums text-ink-400">{p}/{s.results.length}</span>
                </li>
              )
            }) : <li className="text-ink-400">No tests ran in this run.</li>}
          </ul>
        </Panel>
        <Panel title="Run instructions" icon={<PlayCircle size={14} />}>
          <div className="grid gap-3 p-4">
            {runInstructions(files).map((r) => (
              <div key={r.title}>
                <div className="text-xs text-ink-400">{r.title}</div>
                <code className="mt-1 block rounded border border-ink-700 bg-ink-950 px-3 py-2 font-mono text-xs text-ink-100">{r.cmd}</code>
              </div>
            ))}
            {!files.length && <div className="text-sm text-ink-400">No files in the workspace.</div>}
          </div>
        </Panel>
        <Panel title="Agents involved" icon={<Users size={14} />}>
          <ul className="grid gap-1 p-4 text-sm">
            {involved.map((a) => (
              <li key={a.name} className="flex gap-2"><span className="flex-1 text-ink-200">{a.name}</span>
                <span className="text-xs text-emerald-300">{a.completed.length} done</span>
                <span className={`text-xs ${a.errors.length ? 'text-red-300' : 'text-ink-500'}`}>{a.errors.length} errors</span></li>
            ))}
          </ul>
        </Panel>
        <Panel title={`All files (${files.length})`} icon={<FileText size={14} />}>
          <ul className="max-h-72 overflow-auto p-3 font-mono text-xs">
            {files.map((f) => (
              <li key={f.path} className="flex gap-2 px-1 py-0.5">
                <span className={`w-3 font-bold ${f.status === 'created' ? 'text-emerald-400' : f.status === 'modified' ? 'text-amber-300' : 'text-ink-600'}`}>{f.status === 'created' ? 'A' : f.status === 'modified' ? 'M' : '·'}</span>
                <span className="truncate text-ink-300">{f.path}</span>
              </li>
            ))}
          </ul>
        </Panel>
      </div>
    </div>
  )
}
