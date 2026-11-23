import { ChevronDown, ChevronRight, Download, File, FileCode2, Folder, FolderOpen, FolderTree, Package, RefreshCw } from 'lucide-react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, fileDownloadUrl, fileRawUrl, zipUrl } from '../lib/api'
import { bytes, clock } from '../lib/format'
import { highlight } from '../lib/highlight'
import type { RunState } from '../lib/runState'
import type { WorkspaceFile } from '../types'
import { Empty, Panel } from './ui'

interface Node { name: string; path: string; dir: boolean; children: Node[]; file?: WorkspaceFile }

function buildTree(files: WorkspaceFile[]): Node {
  const root: Node = { name: '', path: '', dir: true, children: [] }
  for (const f of files) {
    const parts = f.path.split('/')
    let node = root
    parts.forEach((part, i) => {
      const path = parts.slice(0, i + 1).join('/')
      const last = i === parts.length - 1
      let child = node.children.find((c) => c.name === part)
      if (!child) {
        child = { name: part, path, dir: !last, children: [], file: last ? f : undefined }
        node.children.push(child)
      }
      node = child
    })
  }
  const sort = (n: Node) => {
    n.children.sort((a, b) => Number(b.dir) - Number(a.dir) || a.name.localeCompare(b.name))
    n.children.forEach(sort)
  }
  sort(root)
  return root
}

const BADGE: Record<string, string> = { created: 'text-emerald-400', modified: 'text-amber-300' }

export function FileExplorer({ state, runId, now, tall = false }: { state: RunState; runId: string | null; now: number; tall?: boolean }) {
  const [files, setFiles] = useState<WorkspaceFile[]>([])
  const [error, setError] = useState<string | null>(null)
  const [closed, setClosed] = useState<Set<string>>(new Set())
  const [selected, setSelected] = useState<string | null>(null)
  const [content, setContent] = useState<{ path: string; text: string | null; binary: boolean; truncated: boolean; size: number } | null>(null)
  const [loadingFile, setLoadingFile] = useState(false)
  const fileEvents = Object.keys(state.files).length + Object.values(state.files).reduce((s, f) => s + f.changes, 0)

  const refresh = useCallback(async () => {
    try {
      const r = await api.files(runId)
      setFiles(r.files)
      setError(null)
    } catch (e) {
      setError((e as Error).message)
    }
  }, [runId])

  // Reload the tree whenever the backend reports a real file change (debounced).
  useEffect(() => {
    const t = setTimeout(() => void refresh(), 400)
    return () => clearTimeout(t)
  }, [fileEvents, refresh])

  const openFile = useCallback(async (path: string) => {
    setSelected(path)
    setLoadingFile(true)
    try {
      const r = await api.fileContent(path)
      setContent({ path, text: r.content, binary: r.binary, truncated: r.truncated, size: r.size })
    } catch (e) {
      setContent({ path, text: `Could not load file: ${(e as Error).message}`, binary: false, truncated: false, size: 0 })
    } finally {
      setLoadingFile(false)
    }
  }, [])

  // If the open file changes on disk, reload it.
  const selectedChange = selected ? state.files[selected]?.at : undefined
  useEffect(() => {
    if (selected && selectedChange) void openFile(selected)
  }, [selectedChange, selected, openFile])

  const tree = useMemo(() => buildTree(files), [files])
  const recent = useMemo(() => Object.values(state.files).sort((a, b) => b.at - a.at).slice(0, 40), [state.files])
  const html = useMemo(() => (content?.text != null ? highlight(content.text, content.path) : ''), [content])
  const lines = content?.text ? content.text.split('\n').length : 0

  const toggle = (path: string) => setClosed((prev) => {
    const next = new Set(prev)
    if (next.has(path)) next.delete(path)
    else next.add(path)
    return next
  })

  const render = (node: Node, depth: number) => node.children.map((child) => {
    const change = state.files[child.path]
    const fresh = change && now - change.at < 8
    const isOpen = !closed.has(child.path)
    if (child.dir) {
      return (
        <div key={child.path}>
          <button onClick={() => toggle(child.path)} className="flex w-full items-center gap-1 rounded px-1 py-[3px] text-left text-ink-300 hover:bg-ink-800" style={{ paddingLeft: 4 + depth * 12 }}>
            {isOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
            {isOpen ? <FolderOpen size={14} className="text-sky-300" /> : <Folder size={14} className="text-sky-300" />}
            <span className="truncate">{child.name}</span>
          </button>
          {isOpen && render(child, depth + 1)}
        </div>
      )
    }
    const status = child.file?.status
    return (
      <button key={child.path} onClick={() => void openFile(child.path)} title={child.path}
        className={`flex w-full items-center gap-1.5 rounded px-1 py-[3px] text-left hover:bg-ink-800 ${selected === child.path ? 'bg-brand-500/15 text-ink-100' : 'text-ink-300'} ${fresh ? 'bg-emerald-500/10' : ''}`}
        style={{ paddingLeft: 20 + depth * 12 }}>
        <FileCode2 size={13} className="shrink-0 text-ink-500" />
        <span className="truncate">{child.name}</span>
        {status && status !== 'existing' && <span className={`ml-auto text-[10px] font-bold ${BADGE[status]}`}>{status === 'created' ? 'A' : 'M'}</span>}
      </button>
    )
  })

  const created = files.filter((f) => f.status === 'created').length
  const modified = files.filter((f) => f.status === 'modified').length

  return (
    <Panel title="Files" icon={<FolderTree size={14} />}
      right={<span className="flex items-center gap-2 text-xs">
        <span className="text-emerald-400">{created} created</span><span className="text-amber-300">{modified} modified</span>
        <button onClick={() => void refresh()} className="text-ink-400 hover:text-ink-100" title="Refresh"><RefreshCw size={13} /></button>
        <a href={zipUrl} className="btn py-0.5 text-xs"><Package size={13} />ZIP</a>
      </span>}>
      {error && <div className="border-b border-red-500/30 bg-red-500/10 px-3 py-1.5 text-xs text-red-200">{error}</div>}
      <div className={`grid min-h-0 md:grid-cols-[260px_1fr] ${tall ? 'h-[calc(100vh-150px)] min-h-[520px]' : 'h-[520px]'}`}>
        <div className="flex min-h-0 flex-col border-b border-ink-700 md:border-r md:border-b-0">
          <div className="min-h-0 flex-1 overflow-auto p-1.5 text-[13px]">
            {files.length ? render(tree, 0) : <Empty icon={<File size={22} />} title="No files yet">Files appear here the moment an agent writes them.</Empty>}
          </div>
          {recent.length > 0 && (
            <div className="max-h-44 shrink-0 overflow-auto border-t border-ink-700 p-1.5 text-xs">
              <div className="px-1 pb-1 text-[10px] font-semibold uppercase tracking-wider text-ink-500">Recent changes</div>
              {recent.map((f) => (
                <button key={f.path} onClick={() => void openFile(f.path)} className="flex w-full items-center gap-2 rounded px-1 py-0.5 text-left hover:bg-ink-800">
                  <span className={`w-3 font-bold ${f.status === 'created' ? 'text-emerald-400' : f.status === 'deleted' ? 'text-red-400' : 'text-amber-300'}`}>{f.status[0].toUpperCase()}</span>
                  <span className="min-w-0 flex-1 truncate text-ink-300">{f.path}</span>
                  <span className="shrink-0 tabular-nums text-ink-500">{clock(f.at)}</span>
                </button>
              ))}
            </div>
          )}
        </div>
        <div className="flex min-h-0 min-w-0 flex-col">
          {selected ? (
            <>
              <div className="flex items-center gap-2 border-b border-ink-700 px-3 py-2 text-xs">
                <FileCode2 size={13} className="text-ink-400" />
                <span className="min-w-0 truncate font-mono text-ink-200">{selected}</span>
                <span className="text-ink-500">{bytes(content?.size)}{lines ? ` · ${lines} lines` : ''}</span>
                {state.files[selected] && <span className="text-ink-500">· last change {clock(state.files[selected].at)} by {state.files[selected].agent ?? 'agent'}</span>}
                <a href={fileDownloadUrl(selected)} className="btn ml-auto py-0.5 text-xs"><Download size={13} />Download</a>
              </div>
              <div className="min-h-0 flex-1 overflow-auto bg-ink-950/70">
                {loadingFile && !content ? <div className="p-4 text-sm text-ink-400">Loading…</div>
                  : content?.binary ? (
                    /\.(png|jpe?g|gif|svg|webp|ico)$/i.test(selected)
                      ? <img src={fileRawUrl(selected)} alt={selected} className="m-4 max-w-[90%] rounded border border-ink-700" />
                      : <Empty title="Binary file">Use Download to inspect it.</Empty>
                  ) : (
                    <div className="flex font-mono text-[12.5px] leading-[1.55]">
                      <pre className="shrink-0 select-none border-r border-ink-800 px-3 py-3 text-right text-ink-600">{Array.from({ length: lines }, (_, i) => i + 1).join('\n')}</pre>
                      <pre className="min-w-0 flex-1 overflow-visible px-4 py-3"><code className="hljs" dangerouslySetInnerHTML={{ __html: html }} /></pre>
                    </div>
                  )}
                {content?.truncated && <div className="px-4 pb-3 text-xs text-amber-300">Preview truncated at 1 MB. Download the file to see all of it.</div>}
              </div>
            </>
          ) : (
            <Empty icon={<FileCode2 size={24} />} title="Select a file to inspect it">Every file shown here exists on disk in the workspace. Nothing is simulated.</Empty>
          )}
        </div>
      </div>
    </Panel>
  )
}
