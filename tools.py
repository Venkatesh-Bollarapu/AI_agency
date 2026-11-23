from config import WORKSPACE
import events as _ev
from langchain_core.tools import BaseToolkit, tool

from langchain_community.tools import DuckDuckGoSearchRun
from langchain_community.agent_toolkits import FileManagementToolkit

import os
import re
import subprocess


# ============================================================
# WORKSPACE
# ============================================================



# ============================================================
# FILE TOOLS
# ============================================================

file_toolkit = FileManagementToolkit(
    root_dir=WORKSPACE
)

file_tools = file_toolkit.get_tools()


# ============================================================
# WEB SEARCH
# ============================================================

web_search_tool = DuckDuckGoSearchRun()


# ============================================================
# CALCULATOR TOOLS
# ============================================================

@tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b


@tool
def sub(a: float, b: float) -> float:
    """Subtract the second number from the first number."""
    return a - b


@tool
def mult(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b


@tool
def div(a: float, b: float) -> float:
    """Divide the first number by the second number."""

    if b == 0:
        raise ValueError("Cannot divide by zero.")

    return a / b


class CalculatorToolkit(BaseToolkit):

    def get_tools(self):
        return [
            add,
            sub,
            mult,
            div
        ]


calculator_toolkit = CalculatorToolkit()

calculator_tools = calculator_toolkit.get_tools()


# ============================================================
# COMMAND EXECUTION TOOL
# ============================================================

def _kill_tree(proc):
    """Kill a shell process and everything it started (Windows and POSIX)."""
    if proc.poll() is not None and os.name != "nt":
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        import signal
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()


def _run_with_hard_timeout(command, timeout):
    """Like subprocess.run, but output goes to temp files (so an orphaned background
    process can never block us on an open pipe) and the whole process tree is killed
    on timeout. Raises subprocess.TimeoutExpired with partial output."""
    import tempfile
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        kwargs = {"start_new_session": True} if os.name != "nt" else {
            "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        proc = subprocess.Popen(
            command, shell=True, cwd=WORKSPACE, stdout=out, stderr=err, stdin=subprocess.DEVNULL,
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}, **kwargs,
        )

        def read(handle):
            handle.seek(0)
            return handle.read().decode("utf-8", "replace")

        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            raise subprocess.TimeoutExpired(command, timeout, output=read(out) + read(err))
        return subprocess.CompletedProcess(command, code, read(out), read(err))


@tool
def run_command(command: str) -> str:
    """
    Execute a development/testing shell command inside the workspace.

    Use this tool for commands such as:

    - npm install
    - npm run build
    - npm test
    - pytest
    - python file.py
    - node server.js
    - curl API endpoints

    The command runs with ./workspace as its working directory.

    The tool returns:
    - command
    - exit code
    - stdout
    - stderr

    Do NOT use dangerous commands.
    """

    # --------------------------------------------------------
    # Basic safety checks
    # --------------------------------------------------------

    dangerous_patterns = [
        "rm -rf /",
        "rm -rf /*",
        "sudo ",
        "shutdown ",
        "reboot ",
        "mkfs",
        ":(){:|:&};:",
        "chmod -R 777 /",
        "dd if=",
        "curl | sh",
        "curl|sh",
        "wget | sh",
        "wget|sh"
    ]

    normalized = command.lower().replace(" ", "")

    for pattern in dangerous_patterns:

        if pattern.replace(" ", "") in normalized:

            return (
                "COMMAND BLOCKED FOR SAFETY.\n"
                f"Blocked command: {command}"
            )


    # --------------------------------------------------------
    # Execute command
    # --------------------------------------------------------

    timeout = 300 if re.search(r"\b(install|ci|build|pip)\b", command, re.I) else 120

    try:

        result = _run_with_hard_timeout(command, timeout)


        stdout = result.stdout

        stderr = result.stderr


        # Prevent enormous model context
        MAX_OUTPUT = 6000


        if len(stdout) > MAX_OUTPUT:

            stdout = (
                stdout[:MAX_OUTPUT]
                + "\n...[stdout truncated]"
            )


        if len(stderr) > MAX_OUTPUT:

            stderr = (
                stderr[:MAX_OUTPUT]
                + "\n...[stderr truncated]"
            )


        _ev.emit("command_finished",
                 f"Command {'succeeded' if result.returncode == 0 else f'failed (exit {result.returncode})'}: "
                 f"{command[:120]}",
                 status="ok" if result.returncode == 0 else "failed", command=command[:300],
                 exit_code=result.returncode,
                 error_details=None if result.returncode == 0 else (stderr or stdout)[-1500:])

        return (
            f"COMMAND:\n{command}\n\n"

            f"RETURN CODE:\n{result.returncode}\n\n"

            f"STDOUT:\n{stdout}\n\n"

            f"STDERR:\n{stderr}"
        )


    except subprocess.TimeoutExpired as exc:

        partial = (exc.output or "")[-2000:] if isinstance(exc.output, str) else ""
        _ev.emit("command_finished", f"Command timed out after {timeout}s and was stopped: {command[:120]}",
                 status="failed", command=command[:300], exit_code=None,
                 error_details=f"Timed out after {timeout} seconds; the process tree was killed.\n{partial}")
        return (
            f"COMMAND:\n{command}\n\n"
            f"RESULT:\nCOMMAND TIMED OUT AFTER {timeout} SECONDS AND WAS KILLED (including child processes).\n"
            f"OUTPUT BEFORE TIMEOUT:\n{partial}\n\n"
            "Do not start servers in the foreground or with '&'. To test a server, write a small script "
            "(e.g. test_server.js / test_server.py) that starts it, calls the endpoints, then stops it "
            "and exits, and run that script."
        )


    except Exception as e:

        return (
            f"COMMAND:\n{command}\n\n"
            f"EXECUTION ERROR:\n{str(e)}"
        )


# ============================================================
# FINAL TOOL LIST
# ============================================================

tools = (
    file_tools
    + calculator_tools
    + [
        web_search_tool,
        run_command
    ]
)