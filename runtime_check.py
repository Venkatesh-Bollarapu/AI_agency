"""Run the generated project for real and test it in a headless browser.

Steps: install deps -> build -> start backend -> smoke-test GET API routes ->
start/serve frontend -> open in headless Edge/Chromium -> fill inputs -> click
every button/link -> record JS errors, failed requests, blank pages and dead
buttons. Returns a list of concrete problems plus a short report.
"""

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from config import WORKSPACE
import events as ev

SUITE = "Runtime & browser test"

SKIP_DIRS = {"node_modules", ".git", "dist", "build", ".next", "venv", ".venv", "__pycache__",
             ".qa", ".agents", ".claude", ".cursor", ".devin", "coverage"}
FRONTEND_DEPS = {"vite", "react-scripts", "next", "vue", "svelte", "@angular/core", "parcel"}
BACKEND_DEPS = {"express", "fastify", "koa", "@hapi/hapi", "restify", "@nestjs/core", "http-server"}
MAX_CLICKS = 40


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _port_open(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _run(cmd, cwd, timeout):
    try:
        r = subprocess.run(cmd, cwd=cwd, shell=True, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout,
                           env={**os.environ, "CI": "1", "BROWSER": "none"})
        return r.returncode, (r.stdout + "\n" + r.stderr)[-3000:]
    except subprocess.TimeoutExpired:
        return -1, f"timed out after {timeout}s"


def _kill(proc):
    if proc and proc.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
        else:
            proc.kill()


def _http_get(url, timeout=8):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, r.headers.get("content-type", ""), r.read(2000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("content-type", ""), ""
    except Exception as e:  # connection refused, timeout ...
        return None, "", str(e)


def _rel(path):
    return os.path.relpath(path, WORKSPACE).replace("\\", "/") or "."


# ------------------------------------------------------------------
# Project discovery
# ------------------------------------------------------------------

def _find_node_projects():
    projects = []
    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if "package.json" in files:
            try:
                with open(os.path.join(root, "package.json"), encoding="utf-8") as f:
                    pkg = json.load(f)
            except (OSError, ValueError):
                continue
            deps = set((pkg.get("dependencies") or {}) | (pkg.get("devDependencies") or {}))
            scripts = pkg.get("scripts") or {}
            kind = "frontend" if deps & FRONTEND_DEPS else (
                "backend" if deps & BACKEND_DEPS or any(
                    os.path.exists(os.path.join(root, n)) for n in
                    ("server.js", "app.js", "src/server.js", "src/index.js", "index.js")) else "other")
            projects.append({"dir": root, "pkg": pkg, "deps": deps, "scripts": scripts, "kind": kind})
    return projects


def _find_python_backend():
    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in ("app.py", "main.py", "server.py", "run.py"):
            if name in files:
                text = open(os.path.join(root, name), encoding="utf-8", errors="replace").read()
                if re.search(r"\b(Flask|FastAPI)\s*\(", text):
                    return root, name, ("fastapi" if "FastAPI(" in text else "flask")
    return None


def _find_static_index():
    best = None
    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        if "index.html" in files:
            depth = _rel(root).count("/")
            if best is None or depth < best[0]:
                best = (depth, root)
    return best[1] if best else None


# ------------------------------------------------------------------
# Servers
# ------------------------------------------------------------------

def _start(cmd, cwd, port, log_name):
    os.makedirs(os.path.join(WORKSPACE, ".qa"), exist_ok=True)
    log_path = os.path.join(WORKSPACE, ".qa", log_name)
    log = open(log_path, "w", encoding="utf-8", errors="replace")
    env = {**os.environ, "PORT": str(port), "NODE_ENV": "development", "BROWSER": "none", "CI": "1"}
    proc = subprocess.Popen(cmd, cwd=cwd, shell=True, stdout=log, stderr=subprocess.STDOUT, env=env)
    return proc, log_path


def _wait_for_server(proc, log_path, preferred_port, timeout=40):
    """Return the port the server listens on, or None."""
    deadline = time.time() + timeout
    candidates = [preferred_port, 3000, 5000, 8000, 8080, 4000, 3001, 5173, 5001]
    while time.time() < deadline:
        if proc.poll() is not None:
            return None
        try:
            text = open(log_path, encoding="utf-8", errors="replace").read()
        except OSError:
            text = ""
        for m in re.findall(r"(?:localhost|127\.0\.0\.1|0\.0\.0\.0|port)\D{0,3}(\d{4,5})", text, re.I):
            if _port_open(int(m)):
                return int(m)
        if _port_open(preferred_port):
            return preferred_port
        time.sleep(1)
    for port in candidates:
        if _port_open(port):
            return port
    return None


def _log_tail(log_path, n=15):
    try:
        lines = open(log_path, encoding="utf-8", errors="replace").read().strip().splitlines()
        return "\n".join(lines[-n:])
    except OSError:
        return ""


def _backend_command(project):
    scripts = project["scripts"]
    if "start" in scripts:
        return "npm start"
    if "dev" in scripts:
        return "npm run dev"
    for name in ("server.js", "app.js", "index.js", "src/server.js", "src/index.js", "src/app.js"):
        if os.path.exists(os.path.join(project["dir"], name)):
            return f"node {name}"
    main = project["pkg"].get("main")
    return f"node {main}" if main else None


def _get_routes(directory):
    routes = set()
    for root, dirs, files in os.walk(directory):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for name in files:
            if not name.endswith((".js", ".ts", ".mjs", ".cjs", ".py")):
                continue
            text = open(os.path.join(root, name), encoding="utf-8", errors="replace").read()
            routes.update(re.findall(r"\.get\(\s*['\"`](/[^'\"`:*]*)['\"`]", text))
            routes.update(re.findall(r"@\w+\.get\(\s*['\"](/[^'\"{}<]*)['\"]", text))
    return sorted(r for r in routes if len(r) < 80)[:25]


# ------------------------------------------------------------------
# Browser test
# ------------------------------------------------------------------

def _browser_test(url, problems, report):
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        problems.append("Browser test skipped: playwright is not installed (pip install playwright).")
        return

    with sync_playwright() as p:
        browser = None
        for kwargs in ({"channel": "msedge"}, {"channel": "chrome"}, {}):
            try:
                browser = p.chromium.launch(headless=True, **kwargs)
                break
            except Exception:
                continue
        if browser is None:
            problems.append("Browser test skipped: no Chromium/Edge/Chrome available "
                            "(run: python -m playwright install chromium).")
            return

        page = browser.new_page()
        page.set_default_timeout(5000)
        errors = []
        page.on("pageerror", lambda e: errors.append(f"JavaScript error: {e}"))
        page.on("console", lambda m: errors.append(f"Console error: {m.text}")
                if m.type == "error" and "Failed to load resource" not in m.text else None)
        page.on("requestfailed", lambda r: errors.append(
            f"Request failed: {r.method} {r.url} ({r.failure})")
            if "favicon" not in r.url else None)
        page.on("response", lambda r: errors.append(f"HTTP {r.status} from {r.request.method} {r.url}")
                if r.status >= 400 and "favicon" not in r.url else None)
        page.on("dialog", lambda d: d.accept())
        requests = []
        page.on("request", lambda r: requests.append(r.url))

        def fill_inputs():
            for field in page.query_selector_all("input, textarea, select"):
                try:
                    if not field.is_visible() or not field.is_enabled():
                        continue
                    tag = field.evaluate("e => e.tagName.toLowerCase()")
                    kind = (field.get_attribute("type") or "text").lower()
                    if tag == "select":
                        options = field.query_selector_all("option")
                        if len(options) > 1:
                            field.select_option(index=1)
                    elif kind in ("checkbox", "radio"):
                        field.check()
                    elif kind in ("submit", "button", "hidden", "file", "image", "reset"):
                        continue
                    else:
                        value = {"email": "test@example.com", "number": "1", "tel": "5551234567",
                                 "password": "Password123!", "date": "2030-01-01",
                                 "url": "https://example.com"}.get(kind, "Test User 123 Main St")
                        field.fill(value)
                except Exception:
                    continue

        def clickables():
            return page.query_selector_all(
                "button, [role=button], input[type=submit], input[type=button], a[href]")

        def label_of(el):
            try:
                text = (el.inner_text() or el.get_attribute("value") or
                        el.get_attribute("aria-label") or el.get_attribute("href") or "").strip()
                return re.sub(r"\s+", " ", text)[:50] or "(unlabelled element)"
            except Exception:
                return "(element)"

        try:
            page.goto(url, wait_until="networkidle", timeout=20000)
        except Exception as exc:
            problems.append(f"Browser could not open {url}: {exc}")
            browser.close()
            return

        body = page.inner_text("body").strip() if page.query_selector("body") else ""
        if len(body) < 20:
            problems.append(f"The page at {url} renders blank or almost empty "
                            f"(visible text: {body[:80]!r}). The UI does not render.")
        if errors:
            problems.extend(f"On page load: {e}" for e in dict.fromkeys(errors))
            errors.clear()

        os.makedirs(os.path.join(WORKSPACE, ".qa"), exist_ok=True)
        try:
            page.screenshot(path=os.path.join(WORKSPACE, ".qa", "home.png"), full_page=True)
        except Exception:
            pass

        def snapshot():
            # Text, input values and markup: a button that only clears an input or toggles a
            # class still counts as "doing something".
            try:
                return (page.url, page.evaluate(
                    "() => document.body.innerText + '|' + [...document.querySelectorAll('input,textarea,select')]"
                    ".map(e => e.value + ':' + e.checked).join(',') + '|' + document.body.innerHTML"))
            except Exception:
                return (page.url, "")

        def click_index(i):
            items = clickables()
            if i >= len(items):
                return False
            items[i].click(timeout=3000)
            page.wait_for_timeout(700)
            return True

        total = min(len(clickables()), MAX_CLICKS)
        report.append(f"Browser: opened {url}, {total} clickable elements found.")
        dead = []
        suspects = []      # (index, name): no visible effect on the first click
        effective = []     # indexes of buttons that visibly changed the page
        for index in range(total):
            elements = clickables()
            if index >= len(elements):
                break
            element = elements[index]
            try:
                if not element.is_visible() or not element.is_enabled():
                    continue
            except Exception:
                continue
            name = label_of(element)
            href = element.get_attribute("href") or ""
            if href.startswith(("mailto:", "tel:")) or (href.startswith("http") and url.split("/")[2] not in href):
                continue
            fill_inputs()
            tag = element.evaluate("e => e.tagName.toLowerCase()")
            before = snapshot()
            requests.clear()
            try:
                element.click(timeout=3000)
                page.wait_for_timeout(900)
            except Exception as exc:
                problems.append(f"Clicking '{name}' failed: {str(exc).splitlines()[0][:150]}")
                continue
            had_error = bool(errors)
            for err in dict.fromkeys(errors):
                problems.append(f"After clicking '{name}': {err}")
            errors.clear()
            after = snapshot()
            if after == before and not requests and tag != "a" and not had_error:
                suspects.append((index, name))
            elif after != before and page.url == before[0]:
                effective.append(index)
            if page.url != before[0]:
                try:
                    page.goto(url, wait_until="networkidle", timeout=15000)
                except Exception:
                    pass

        # A button can legitimately do nothing in the current state (e.g. "Reset" when the
        # counter is already 0). Re-test each suspect after another button changed the page.
        for index, name in suspects:
            confirmed = True
            for other in [i for i in effective if i != index][:3]:
                try:
                    page.goto(url, wait_until="networkidle", timeout=15000)
                    fill_inputs()
                    click_index(other)
                    before = snapshot()
                    requests.clear()
                    if not click_index(index):
                        break
                    if snapshot() != before or requests:
                        confirmed = False
                        break
                except Exception:
                    continue
            if confirmed:
                dead.append(name)
        errors.clear()  # errors from the re-test clicks were already reported in the main pass
        if dead:
            problems.append("These buttons do nothing when clicked (no page change and no request): "
                            + ", ".join(f"'{d}'" for d in dict.fromkeys(dead)))
        browser.close()


# ------------------------------------------------------------------
# Main entry
# ------------------------------------------------------------------

def _step(results, name, passed, detail=""):
    """Record one real test step and stream it to the dashboard immediately."""
    results.append({"name": name, "passed": passed, "details": detail[:1500]})
    ev.emit("test_result", f"{'PASS' if passed else 'FAIL'}: {name}", agent="Testing Engineer",
            status="passed" if passed else "failed", suite=SUITE,
            error_details=None if passed else detail[:1500],
            test_results=[{"name": name, "passed": passed, "details": detail[:1500]}])


def runtime_checks():
    """Run the project and stream every step as an event. Returns (problems, report_lines)."""
    ev.emit("test_started", "Running the app: install, build, start servers, browser click-through",
            agent="Testing Engineer", status="running", suite=SUITE)
    results = []
    problems, report = _runtime_checks(results)
    covered = {r["details"] for r in results}
    for problem in problems:
        if problem[:1500] not in covered:
            results.append({"name": problem.splitlines()[0][:200], "passed": False, "details": problem[:1500]})
    ev.emit("test_finished",
            f"Runtime test: {sum(r['passed'] for r in results)}/{len(results)} steps passed",
            agent="Testing Engineer", status="passed" if not problems else "failed", suite=SUITE,
            test_results=results)
    return problems, report


def _runtime_checks(results):
    problems, report, processes = [], [], []
    if not os.path.isdir(WORKSPACE) or not os.listdir(WORKSPACE):
        _step(results, "Workspace has files", False, "Nothing to run: the workspace is empty.")
        return ["Nothing to run: the workspace is empty."], report
    npm = shutil.which("npm")
    try:
        projects = _find_node_projects()
        backend_url = None
        frontend_url = None

        # 1. Install + build
        for proj in projects:
            where = _rel(proj["dir"])
            if npm and not os.path.isdir(os.path.join(proj["dir"], "node_modules")):
                ev.emit("test_progress", f"npm install in {where}...", agent="Testing Engineer",
                        status="running", suite=SUITE)
                code, out = _run("npm install --no-audit --no-fund", proj["dir"], 600)
                if code != 0:
                    problems.append(f"'npm install' failed in {where}:\n{out[-800:]}")
                    _step(results, f"npm install ({where})", False, problems[-1])
                    continue
                _step(results, f"npm install ({where})", True)
            if "build" in proj["scripts"] and proj["kind"] == "frontend":
                ev.emit("test_progress", f"npm run build in {where}...", agent="Testing Engineer",
                        status="running", suite=SUITE)
                code, out = _run("npm run build", proj["dir"], 300)
                report.append(f"{where}: npm run build -> exit {code}")
                if code != 0:
                    problems.append(f"'npm run build' failed in {where} (code does not compile):\n"
                                    f"{out[-1200:]}")
                    _step(results, f"npm run build ({where})", False, problems[-1])
                else:
                    _step(results, f"npm run build ({where})", True)

        # 2. Backend
        for proj in [p for p in projects if p["kind"] == "backend"]:
            cmd = _backend_command(proj)
            if not cmd:
                problems.append(f"{_rel(proj['dir'])}: no start script or server file to run the backend.")
                continue
            port = _free_port()
            proc, log = _start(cmd, proj["dir"], port, "backend.log")
            processes.append(proc)
            ev.emit("test_progress", f"Starting backend: {cmd}", agent="Testing Engineer",
                    status="running", suite=SUITE)
            found = _wait_for_server(proc, log, port)
            if not found:
                problems.append(f"Backend in {_rel(proj['dir'])} did not start with '{cmd}'. "
                                f"Last output:\n{_log_tail(log)}")
                _step(results, f"Backend starts ({cmd})", False, problems[-1])
                continue
            backend_url = f"http://localhost:{found}"
            report.append(f"Backend started: '{cmd}' on {backend_url}")
            _step(results, f"Backend starts ({cmd})", True, backend_url)
            for route in _get_routes(proj["dir"]):
                status, _, body = _http_get(backend_url + route)
                if status is None or status >= 500:
                    problems.append(f"GET {route} on the backend failed: "
                                    f"{status or 'no response'} {body[:200]}")
                    _step(results, f"GET {route}", False, problems[-1])
                else:
                    report.append(f"GET {route} -> {status}")
                    _step(results, f"GET {route}", True, f"HTTP {status}")
            break

        py = _find_python_backend() if backend_url is None else None
        if py:
            root, name, kind = py
            port = _free_port()
            cmd = (f'"{sys.executable}" -m uvicorn {name[:-3]}:app --port {port}' if kind == "fastapi"
                   else f'"{sys.executable}" {name}')
            proc, log = _start(cmd, root, port, "backend.log")
            processes.append(proc)
            found = _wait_for_server(proc, log, port)
            if found:
                backend_url = f"http://localhost:{found}"
                report.append(f"Python backend started on {backend_url}")
            else:
                problems.append(f"Python backend '{cmd}' did not start:\n{_log_tail(log)}")

        # 3. Frontend
        front = next((p for p in projects if p["kind"] == "frontend"), None)
        if front:
            port = _free_port()
            cmd = (f"npx vite --port {port} --strictPort --host 127.0.0.1" if "vite" in front["deps"]
                   else "npm run dev" if "dev" in front["scripts"] else "npm start")
            proc, log = _start(cmd, front["dir"], port, "frontend.log")
            processes.append(proc)
            found = _wait_for_server(proc, log, port, timeout=60)
            if found:
                frontend_url = f"http://localhost:{found}"
            else:
                problems.append(f"Frontend dev server did not start with '{cmd}':\n{_log_tail(log)}")
        elif backend_url:
            status, ctype, _ = _http_get(backend_url + "/")
            if status and status < 400 and "html" in ctype:
                frontend_url = backend_url + "/"
        if not frontend_url:
            static_dir = _find_static_index()
            if static_dir:
                port = _free_port()
                proc, log = _start(f'"{sys.executable}" -m http.server {port} --bind 127.0.0.1',
                                   static_dir, port, "static.log")
                processes.append(proc)
                if _wait_for_server(proc, log, port, timeout=15):
                    frontend_url = f"http://localhost:{port}/"

        # 4. Browser
        if frontend_url:
            report.append(f"Frontend URL: {frontend_url}")
            ev.emit("test_progress", f"Opening {frontend_url} in a headless browser and clicking every "
                    "button...", agent="Testing Engineer", status="running", suite=SUITE)
            before = len(problems)
            _browser_test(frontend_url, problems, report)
            browser_problems = problems[before:]
            clicked = next((r for r in report if r.startswith("Browser: opened")), "Browser test")
            for problem in browser_problems:
                _step(results, problem.splitlines()[0][:200], False, problem)
            if not browser_problems:
                _step(results, "Browser: page loads, inputs filled, every button/link works", True, clicked)
        elif not projects and not py:
            report.append("No runnable app found (no package.json, Python web app, or index.html).")
    finally:
        for proc in processes:
            _kill(proc)

    return list(dict.fromkeys(problems))[:40], report


if __name__ == "__main__":
    found, lines = runtime_checks()
    print("\n".join(lines))
    print("\nPROBLEMS:" if found else "\nNo runtime problems found.")
    for item in found:
        print(" -", item)
