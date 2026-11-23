import hljs from 'highlight.js/lib/core'
import bash from 'highlight.js/lib/languages/bash'
import css from 'highlight.js/lib/languages/css'
import dockerfile from 'highlight.js/lib/languages/dockerfile'
import ini from 'highlight.js/lib/languages/ini'
import javascript from 'highlight.js/lib/languages/javascript'
import json from 'highlight.js/lib/languages/json'
import markdown from 'highlight.js/lib/languages/markdown'
import nginx from 'highlight.js/lib/languages/nginx'
import python from 'highlight.js/lib/languages/python'
import sql from 'highlight.js/lib/languages/sql'
import typescript from 'highlight.js/lib/languages/typescript'
import xml from 'highlight.js/lib/languages/xml'
import yaml from 'highlight.js/lib/languages/yaml'
import 'highlight.js/styles/github-dark.css'

const LANGS = { bash, css, dockerfile, ini, javascript, json, markdown, nginx, python, sql, typescript, xml, yaml }
Object.entries(LANGS).forEach(([name, lang]) => hljs.registerLanguage(name, lang))

const BY_EXT: Record<string, string> = {
  js: 'javascript', jsx: 'javascript', mjs: 'javascript', cjs: 'javascript', ts: 'typescript', tsx: 'typescript',
  html: 'xml', htm: 'xml', xml: 'xml', svg: 'xml', vue: 'xml', css: 'css', scss: 'css', json: 'json', md: 'markdown',
  py: 'python', sh: 'bash', yml: 'yaml', yaml: 'yaml', sql: 'sql', toml: 'ini', ini: 'ini', env: 'ini', conf: 'nginx',
}

export function languageFor(path: string): string | null {
  const name = path.split('/').pop()?.toLowerCase() ?? ''
  if (name === 'dockerfile') return 'dockerfile'
  if (name === 'nginx.conf') return 'nginx'
  const ext = name.includes('.') ? name.split('.').pop()! : ''
  return BY_EXT[ext] ?? null
}

/** Returns highlighted HTML (escaped by highlight.js). */
export function highlight(code: string, path: string): string {
  const lang = languageFor(path)
  if (lang && code.length < 400_000) return hljs.highlight(code, { language: lang, ignoreIllegals: true }).value
  return code.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' })[c]!)
}
