"""Structured progress events for the dashboard.

Backend modules call ``emit(...)`` at real moments (an LLM request starts, a file
is written, a test fails, ...). When the run is launched by dashboard_server.py
(env AWB_EVENTS=1) each event is written to stdout as one line:

    @@AWB_EVENT@@ {"event_type": "...", "message": "...", ...}

The server parses these lines, numbers them, persists them and streams them to
the browser. In plain CLI mode (no AWB_EVENTS) emit() does nothing, so the
terminal output is unchanged.
"""

import json
import os
import sys
import threading
import time

PREFIX = "@@AWB_EVENT@@"
_lock = threading.Lock()
_context = {"agent": None, "task_id": None, "stage": None}


def enabled():
    return os.getenv("AWB_EVENTS") == "1"


def set_context(**values):
    """Remember the active agent / task / stage so later events inherit them."""
    _context.update({k: v for k, v in values.items()})


def get_context(key):
    return _context.get(key)


def emit(event_type, message="", *, agent=None, status=None, task_id=None, file_path=None,
         error_details=None, test_results=None, **data):
    if not enabled():
        return
    payload = {
        "timestamp": time.time(),
        "run_id": os.getenv("AWB_RUN_ID"),
        "project_id": os.getenv("AWB_PROJECT_ID") or os.getenv("AWB_RUN_ID"),
        "event_type": event_type,
        "agent_name": agent if agent is not None else _context.get("agent"),
        "task_id": task_id if task_id is not None else _context.get("task_id"),
        "stage": data.pop("stage", None) or _context.get("stage"),
        "status": status,
        "message": message,
        "file_path": file_path,
        "error_details": error_details,
        "test_results": test_results,
        "data": data or None,
    }
    line = PREFIX + " " + json.dumps(payload, default=str)
    with _lock:
        try:
            sys.stdout.write("\n" + line + "\n")
            sys.stdout.flush()
        except (OSError, ValueError):
            pass


def stage(name, message=""):
    """Enter a workflow stage: planning, team, development, review, testing, debugging, packaging, done."""
    set_context(stage=name)
    emit("stage_changed", message or name, status="active", stage=name)


def ask(prompt, *, kind, options=None, context=None):
    """input() that also tells the dashboard exactly what is being asked."""
    emit("input_required", prompt.strip(), status="waiting", kind=kind, options=options or [],
         context=context)
    answer = input(prompt)
    emit("input_received", answer.strip(), status="ok", kind=kind)
    return answer
