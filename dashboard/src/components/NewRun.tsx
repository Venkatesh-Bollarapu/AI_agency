import { AlertTriangle, Bot, FlaskConical, Loader2, Rocket, ShieldCheck, Sparkles, Trash2 } from 'lucide-react'
import { useEffect, useState } from 'react'
import { api } from '../lib/api'

const EXAMPLES = [
  'A food delivery homepage with a menu section, cart and contact form (plain HTML/CSS/JS)',
  'A todo list app with add, complete and delete, saved in localStorage',
  'An expense tracker with categories and a monthly summary chart',
  'A portfolio website with projects grid and a working contact form',
]

export function NewRun({ onStarted, onToast }: { onStarted: (runId: string) => void; onToast: (m: string, tone?: 'ok' | 'bad') => void }) {
  const [text, setText] = useState('')
  const [busy, setBusy] = useState(false)
  const [workspaceFiles, setWorkspaceFiles] = useState<number | null>(null)
  const [clear, setClear] = useState(true)
  const [serverError, setServerError] = useState<string | null>(null)

  useEffect(() => {
    api.files().then((r) => { setWorkspaceFiles(r.files.length); setServerError(null) })
      .catch((e: Error) => setServerError(e.message))
  }, [])

  const start = async () => {
    if (text.trim().length < 3) return
    setBusy(true)
    try {
      const run = await api.startRun(text.trim(), Boolean(workspaceFiles) && clear)
      onStarted(run.run_id)
    } catch (e) {
      onToast((e as Error).message, 'bad')
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="mx-auto w-full max-w-3xl px-1 py-6 sm:py-12">
      <div className="text-center">
        <div className="mx-auto mb-4 inline-flex items-center gap-2 rounded-full border border-brand-500/30 bg-brand-500/10 px-3 py-1 text-xs text-brand-300">
          <Sparkles size={13} /> Multi-agent software development
        </div>
        <h1 className="text-3xl font-semibold tracking-tight text-ink-100 sm:text-4xl">
          What should your <span className="bg-gradient-to-r from-brand-300 to-cyanx-400 bg-clip-text text-transparent">AI workforce</span> build?
        </h1>
        <p className="mx-auto mt-3 max-w-xl text-sm text-ink-400">
          A planner drafts the plan with you, developer agents write the code, a reviewer and a browser test verify it,
          and repairs continue (within safe limits) until it works. Every step streams here live.
        </p>
      </div>

      {serverError && (
        <div className="mt-6 flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 px-3 py-2 text-sm text-red-200">
          <AlertTriangle size={15} /> {serverError}
        </div>
      )}

      <div className="panel mt-8 p-3 shadow-2xl shadow-black/40">
        <textarea
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) void start() }}
          rows={4}
          placeholder="Describe the software you want to build…"
          className="w-full resize-y bg-transparent px-2 py-1 text-[15px] text-ink-100 outline-none placeholder:text-ink-500"
        />
        <div className="flex flex-wrap items-center gap-3 border-t border-ink-700 px-1 pt-3">
          {workspaceFiles ? (
            <label className="flex items-center gap-2 text-xs text-ink-300">
              <input type="checkbox" checked={clear} onChange={(e) => setClear(e.target.checked)} className="accent-brand-500" />
              <Trash2 size={13} className="text-ink-400" />
              Clear the workspace first ({workspaceFiles} files from a previous project)
            </label>
          ) : <span className="text-xs text-ink-500">Workspace is empty.</span>}
          <button onClick={() => void start()} disabled={busy || text.trim().length < 3 || Boolean(serverError)} className="btn btn-primary ml-auto px-4 py-2">
            {busy ? <Loader2 size={15} className="animate-spin" /> : <Rocket size={15} />} Start building
          </button>
        </div>
      </div>

      <div className="mt-4 flex flex-wrap justify-center gap-2">
        {EXAMPLES.map((e) => (
          <button key={e} onClick={() => setText(e)} className="rounded-full border border-ink-700 bg-ink-850 px-3 py-1 text-xs text-ink-400 transition hover:border-brand-500/50 hover:text-ink-200">
            {e.split(' (')[0]}
          </button>
        ))}
      </div>

      <div className="mt-10 grid gap-3 sm:grid-cols-3">
        {[
          [<Bot key="b" size={16} />, 'Watch agents work', 'Every file write, command and model call shows up as it happens.'],
          [<FlaskConical key="f" size={16} />, 'Real verification', 'Install, build, run, and click every button in a headless browser.'],
          [<ShieldCheck key="s" size={16} />, 'Honest status', 'Completed only when verification passes; otherwise partial or blocked, with reasons.'],
        ].map(([icon, title, text]) => (
          <div key={title as string} className="rounded-xl border border-ink-700 bg-ink-850/60 p-4">
            <div className="flex items-center gap-2 text-sm font-medium text-ink-100"><span className="text-brand-300">{icon}</span>{title}</div>
            <p className="mt-1 text-xs text-ink-400">{text}</p>
          </div>
        ))}
      </div>
    </div>
  )
}
