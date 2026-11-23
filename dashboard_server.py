"""AI Workforce Builder - dashboard API + event streaming server.

    python dashboard_server.py          -> http://127.0.0.1:8765

What it does (the agent orchestration in main.py is unchanged):
  * POST /api/runs starts `main.py` as a child process with AWB_EVENTS=1.
  * Every structured event the backend prints (events.py) is parsed, numbered
    (event_id), persisted to runs/<run_id>/events.jsonl and streamed over SSE.
  * Plain stdout lines are kept as `log` events (the raw terminal).
  * A file watcher diffs the workspace every second and emits real
    file_created / file_modified / file_deleted events.
  * Heartbeats are sent separately (SSE event "heartbeat") and are never stored
    as progress.
  * Refresh / reconnect replays from the last seen event_id: no gaps, no duplicates.

Standard library only.
"""

import io
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from config import WORKSPACE  # noqa: E402
from events import PREFIX  # noqa: E402

RUNS_DIR = os.path.join(ROOT, "runs")
DIST_DIR = os.path.join(ROOT, "dashboard", "dist")
NOTES_FILE = os.path.join(ROOT, ".ui_notes.txt")
HOST = os.getenv("DASHBOARD_HOST", "127.0.0.1")
PORT = int(os.getenv("DASHBOARD_PORT", "8765"))
HEARTBEAT_SECONDS = 3
WATCH_IGNORE = {"node_modules", ".git", "__pycache__", "venv", ".venv", "dist", "build", ".next",
                ".agents", ".claude", ".cursor", ".devin", "coverage", ".cache", ".qa"}
os.makedirs(RUNS_DIR, exist_ok=True)
os.makedirs(WORKSPACE, exist_ok=True)


def now():
    return time.time()


def _snapshot():
    """{relative_path: (mtime, size)} for every workspace file (dependency folders excluded)."""
    files = {}
    for root, dirs, names in os.walk(WORKSPACE):
        dirs[:] = [d for d in dirs if d not in WATCH_IGNORE]
        for name in names:
            path = os.path.join(root, name)
            try:
                st = os.stat(path)
            except OSError:
                continue
            files[os.path.relpath(path, WORKSPACE).replace("\\", "/")] = (st.st_mtime, st.st_size)
    return files


class Run:
    def __init__(self, run_id, meta=None):
        self.run_id = run_id
        self.dir = os.path.join(RUNS_DIR, run_id)
        self.events_path = os.path.join(self.dir, "events.jsonl")
        self.meta_path = os.path.join(self.dir, "meta.json")
        self.meta = meta or {}
        self.events = []
        self.cond = threading.Condition()
        self.proc = None
        self.agent = None
        self.finished_event_seen = False
        self.cancelled = False
        self.raw_tail = []
        self.created, self.modified = set(), set()
        if os.path.exists(self.events_path):
            with open(self.events_path, encoding="utf-8") as handle:
                for line in handle:
                    try:
                        self.events.append(json.loads(line))
                    except ValueError:
                        continue
            for e in self.events:
                if e.get("event_type") == "file_created":
                    self.created.add(e.get("file_path"))
                elif e.get("event_type") == "file_modified":
                    self.modified.add(e.get("file_path"))

    # ---------------- persistence ----------------
    def save_meta(self, **updates):
        self.meta.update(updates)
        os.makedirs(self.dir, exist_ok=True)
        tmp = self.meta_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.meta, handle, indent=1)
        os.replace(tmp, self.meta_path)

    def add(self, event):
        """Number, persist and broadcast one event."""
        with self.cond:
            event = dict(event)
            event["event_id"] = len(self.events) + 1
            event.setdefault("timestamp", now())
            event.setdefault("run_id", self.run_id)
            event.setdefault("project_id", self.meta.get("project_id", self.run_id))
            for key in ("agent_name", "task_id", "status", "message", "file_path",
                        "error_details", "test_results", "stage", "data"):
                event.setdefault(key, None)
            self.events.append(event)
            with open(self.events_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, default=str) + "\n")
            self.cond.notify_all()
        etype = event.get("event_type")
        if event.get("agent_name") and etype not in ("file_created", "file_modified", "file_deleted", "log"):
            self.agent = event["agent_name"]
        if etype == "run_finished":
            self.finished_event_seen = True
            self.save_meta(status=event.get("status") or "finished", finished_at=event["timestamp"],
                           summary=event.get("message"))
        if etype == "plan_approved" and event.get("data"):
            plan = (event["data"] or {}).get("plan") or {}
            self.save_meta(project_name=plan.get("project_name"))
        return event

    @property
    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    # ---------------- process ----------------
    def start(self, description):
        env = {**os.environ, "AWB_EVENTS": "1", "AWB_RUN_ID": self.run_id,
               "AWB_PROJECT_ID": self.meta.get("project_id", self.run_id),
               "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        open(NOTES_FILE, "w", encoding="utf-8").close()
        self.add({"event_type": "run_started", "agent_name": "System", "status": "ok",
                  "message": "Project request received", "data": {"description": description}})
        self.proc = subprocess.Popen(
            [sys.executable, "-u", os.path.join(ROOT, "main.py")], cwd=ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        self.save_meta(pid=self.proc.pid)
        self.baseline = _snapshot()
        threading.Thread(target=self._read_output, daemon=True).start()
        threading.Thread(target=self._watch_files, daemon=True).start()

    def send_input(self, text):
        if not self.alive:
            raise RuntimeError("This run is not running.")
        self.proc.stdin.write((text.replace("\n", " ") + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def cancel(self):
        if not self.alive:
            return False
        self.cancelled = True
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.proc.pid)], capture_output=True)
        else:
            self.proc.kill()
        return True

    def _read_output(self):
        for raw in iter(self.proc.stdout.readline, b""):
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            marker = line.find(PREFIX)
            if marker >= 0:
                before = line[:marker].strip()
                if before:
                    self._log(before)
                try:
                    payload = json.loads(line[marker + len(PREFIX):].strip())
                except ValueError:
                    self._log(line)
                    continue
                payload["source"] = "backend"
                self.add(payload)
                if payload.get("event_type") == "input_required":
                    kind = (payload.get("data") or {}).get("kind")
                    if kind == "description":
                        # The description was given when the run was started.
                        self.send_input(self.meta.get("description", ""))
            elif line.strip():
                self._log(line)
        code = self.proc.wait()
        self.save_meta(exit_code=code)
        if self.cancelled:
            self.add({"event_type": "run_finished", "agent_name": "System", "status": "cancelled",
                      "message": "Run cancelled by the user. Files written so far were kept.",
                      "data": {"final_status": "cancelled"}})
        elif not self.finished_event_seen:
            tail = "\n".join(self.raw_tail[-40:])
            self.add({"event_type": "run_finished", "agent_name": "System", "status": "failed",
                      "message": f"The backend process stopped unexpectedly (exit code {code}).",
                      "error_details": tail, "data": {"final_status": "failed", "exit_code": code}})

    def _log(self, line):
        self.raw_tail.append(line)
        del self.raw_tail[:-200]
        self.add({"event_type": "log", "message": line[:2000], "agent_name": None, "status": None})

    def _watch_files(self):
        previous = self.baseline
        while True:
            alive = self.alive
            time.sleep(1.0)
            current = _snapshot()
            for path, (mtime, size) in current.items():
                if path not in previous:
                    kind = "file_created" if path not in self.baseline else "file_modified"
                elif previous[path] != (mtime, size):
                    kind = "file_modified" if path in self.baseline or path in self.created else "file_modified"
                else:
                    continue
                if kind == "file_created":
                    self.created.add(path)
                elif path not in self.created:
                    self.modified.add(path)
                self.add({"event_type": kind, "agent_name": self.agent, "status": "ok",
                          "file_path": path, "message": f"{'Created' if kind == 'file_created' else 'Modified'}: {path}",
                          "data": {"size": size, "source": "filesystem"}})
            for path in previous:
                if path not in current:
                    self.add({"event_type": "file_deleted", "agent_name": self.agent, "status": "ok",
                              "file_path": path, "message": f"Deleted: {path}",
                              "data": {"source": "filesystem"}})
            previous = current
            if not alive:
                return


class Registry:
    def __init__(self):
        self.lock = threading.Lock()
        self.runs = {}
        self.active = None
        for run_id in sorted(os.listdir(RUNS_DIR)):
            meta_path = os.path.join(RUNS_DIR, run_id, "meta.json")
            if not os.path.exists(meta_path):
                continue
            try:
                meta = json.load(open(meta_path, encoding="utf-8"))
            except ValueError:
                continue
            run = Run(run_id, meta)
            if meta.get("status") == "running":
                # The server restarted while this run was going; the process is gone.
                run.add({"event_type": "run_finished", "agent_name": "System", "status": "failed",
                         "message": "The dashboard server restarted while this run was active, so the "
                                    "run was interrupted. Files written so far are kept.",
                         "data": {"final_status": "interrupted"}})
                run.save_meta(status="interrupted")
            self.runs[run_id] = run

    def get(self, run_id):
        return self.runs.get(run_id)

    def start(self, description, clear_workspace=False):
        with self.lock:
            if self.active and self.active.alive:
                raise RuntimeError("A run is already in progress. Wait for it or cancel it first.")
            if clear_workspace:
                clear_workspace_files()
            run_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
            run = Run(run_id)
            run.save_meta(run_id=run_id, project_id=run_id, description=description,
                          started_at=now(), status="running", workspace=WORKSPACE)
            self.runs[run_id] = run
            self.active = run
        run.start(description)
        return run

    def listing(self):
        items = [dict(r.meta, events=len(r.events), alive=r.alive) for r in self.runs.values()]
        return sorted(items, key=lambda m: m.get("started_at", 0), reverse=True)


def clear_workspace_files():
    for name in os.listdir(WORKSPACE):
        path = os.path.join(WORKSPACE, name)
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            try:
                os.remove(path)
            except OSError:
                pass


REGISTRY = Registry()


def _safe(rel):
    path = os.path.abspath(os.path.join(WORKSPACE, rel or ""))
    if os.path.commonpath([path, os.path.abspath(WORKSPACE)]) != os.path.abspath(WORKSPACE):
        raise PermissionError("Path is outside the workspace.")
    return path


def _file_listing(run):
    created = run.created if run else set()
    modified = run.modified if run else set()
    out = []
    for path, (mtime, size) in sorted(_snapshot().items()):
        status = "created" if path in created else "modified" if path in modified else "existing"
        out.append({"path": path, "size": size, "mtime": mtime, "status": status})
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    # ---------------- helpers ----------------
    def send(self, code, body=None, ctype="application/json", headers=None):
        if isinstance(body, (dict, list)) or body is None:
            data = json.dumps(body if body is not None else {}, default=str).encode("utf-8")
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}") if length else {}

    def error(self, code, message):
        self.send(code, {"error": message})

    # ---------------- routing ----------------
    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        parts = [unquote(p) for p in url.path.strip("/").split("/") if p]
        try:
            if parts[:2] == ["api", "health"]:
                return self.send(200, {"ok": True, "time": now(), "workspace": WORKSPACE})
            if parts == ["api", "runs"]:
                return self.send(200, {"runs": REGISTRY.listing()})
            if parts == ["api", "runs", "active"]:
                run = REGISTRY.active
                return self.send(200, {"run": dict(run.meta, alive=run.alive) if run else None})
            if len(parts) >= 3 and parts[:2] == ["api", "runs"]:
                run = REGISTRY.get(parts[2])
                if not run:
                    return self.error(404, "Run not found.")
                if len(parts) == 3:
                    return self.send(200, dict(run.meta, alive=run.alive, events=len(run.events)))
                if parts[3] == "events":
                    after = int(q.get("after", [self.headers.get("Last-Event-ID") or "0"])[0] or 0)
                    if q.get("format", [""])[0] == "json":
                        return self.send(200, {"events": run.events[after:], "alive": run.alive})
                    return self.stream(run, after)
            if parts == ["api", "files"]:
                run = REGISTRY.get(q.get("run", [""])[0]) or REGISTRY.active
                return self.send(200, {"files": _file_listing(run), "workspace": WORKSPACE})
            if parts == ["api", "files", "content"]:
                path = _safe(q.get("path", [""])[0])
                if not os.path.isfile(path):
                    return self.error(404, "File not found.")
                size = os.path.getsize(path)
                with open(path, "rb") as handle:
                    raw = handle.read(1_000_000)
                binary = b"\x00" in raw[:4000]
                return self.send(200, {"path": q.get("path", [""])[0], "size": size, "binary": binary,
                                       "truncated": size > len(raw),
                                       "content": None if binary else raw.decode("utf-8", "replace")})
            if parts == ["api", "files", "raw"]:
                rel = q.get("path", [""])[0]
                path = _safe(rel)
                if not os.path.isfile(path):
                    return self.error(404, "File not found.")
                with open(path, "rb") as handle:
                    data = handle.read()
                headers = {}
                if q.get("download"):
                    headers["Content-Disposition"] = f'attachment; filename="{os.path.basename(path)}"'
                return self.send(200, data, mimetypes.guess_type(path)[0] or "application/octet-stream", headers)
            if parts == ["api", "download"]:
                buffer = io.BytesIO()
                with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
                    for rel in _snapshot():
                        archive.write(os.path.join(WORKSPACE, rel), rel)
                return self.send(200, buffer.getvalue(), "application/zip",
                                 {"Content-Disposition": 'attachment; filename="project.zip"'})
            return self.static(url.path)
        except PermissionError as exc:
            return self.error(403, str(exc))
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return
        except Exception as exc:
            return self.error(500, f"{type(exc).__name__}: {exc}")

    def do_POST(self):
        parts = [p for p in urlparse(self.path).path.strip("/").split("/") if p]
        try:
            body = self.body()
            if parts == ["api", "runs"]:
                description = str(body.get("description", "")).strip()
                if len(description) < 3:
                    return self.error(400, "Describe the project you want to build.")
                run = REGISTRY.start(description, bool(body.get("clear_workspace")))
                return self.send(201, dict(run.meta, alive=True))
            if parts == ["api", "workspace", "clear"]:
                if REGISTRY.active and REGISTRY.active.alive:
                    return self.error(409, "Cannot clear the workspace while a run is active.")
                clear_workspace_files()
                return self.send(200, {"ok": True})
            if len(parts) == 4 and parts[:2] == ["api", "runs"]:
                run = REGISTRY.get(parts[2])
                if not run:
                    return self.error(404, "Run not found.")
                if parts[3] == "input":
                    run.send_input(str(body.get("text", "")))
                    return self.send(200, {"ok": True})
                if parts[3] == "message":
                    text = str(body.get("text", "")).strip()
                    if not text:
                        return self.error(400, "Empty message.")
                    if not run.alive:
                        return self.error(409, "This run is not running.")
                    with open(NOTES_FILE, "a", encoding="utf-8") as handle:
                        handle.write(text + "\n")
                    run.add({"event_type": "user_message_sent", "agent_name": "You", "status": "ok",
                             "message": text})
                    return self.send(200, {"ok": True})
                if parts[3] == "cancel":
                    return self.send(200, {"ok": run.cancel()})
            return self.error(404, "Unknown endpoint.")
        except RuntimeError as exc:
            return self.error(409, str(exc))
        except Exception as exc:
            return self.error(500, f"{type(exc).__name__}: {exc}")

    # ---------------- SSE ----------------
    def stream(self, run, after):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        sent = after
        last_beat = 0
        try:
            self.wfile.write(b"retry: 2000\n\n")
            while True:
                with run.cond:
                    if sent >= len(run.events):
                        run.cond.wait(timeout=1.0)
                    batch = run.events[sent:]
                for event in batch:
                    data = json.dumps(event, default=str)
                    self.wfile.write(f"id: {event['event_id']}\nevent: run\ndata: {data}\n\n".encode("utf-8"))
                    sent = event["event_id"]
                if batch:
                    self.wfile.flush()
                if now() - last_beat >= HEARTBEAT_SECONDS:
                    last = run.events[-1]["timestamp"] if run.events else now()
                    beat = {"server_time": now(), "alive": run.alive, "last_event_age": now() - last,
                            "events": len(run.events)}
                    self.wfile.write(f"event: heartbeat\ndata: {json.dumps(beat)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    last_beat = now()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return

    # ---------------- static dashboard ----------------
    def static(self, path):
        if not os.path.isdir(DIST_DIR):
            return self.send(200, "<h2>Dashboard not built yet.</h2><p>Run <code>npm install</code> and "
                                  "<code>npm run build</code> in the <code>dashboard</code> folder.</p>",
                             "text/html; charset=utf-8")
        rel = path.lstrip("/") or "index.html"
        full = os.path.abspath(os.path.join(DIST_DIR, rel))
        if not full.startswith(os.path.abspath(DIST_DIR)) or not os.path.isfile(full):
            full = os.path.join(DIST_DIR, "index.html")  # SPA fallback
        with open(full, "rb") as handle:
            data = handle.read()
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        return self.send(200, data, ctype)


def main():
    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("text/css", ".css")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    server.daemon_threads = True
    url = f"http://{HOST}:{PORT}"
    print(f"AI Workforce Builder dashboard: {url}  (workspace: {WORKSPACE})  Ctrl+C to stop")
    if os.getenv("DASHBOARD_NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        if REGISTRY.active:
            REGISTRY.active.cancel()


if __name__ == "__main__":
    main()
