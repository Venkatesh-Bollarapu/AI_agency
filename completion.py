"""Strict project-level completion check.

After all workers finish, the whole APPROVED PLAN is checked, not just each
worker's own criteria:

1. Deterministic checks (no LLM): required parts exist, code parses, HTML
   references resolve, no stub/TODO code.
2. Strict LLM review of every feature, task and deliverable in the plan.
3. Anything missing is handed to a "Completion Engineer" worker and re-checked.
"""

import json
import os
import re
import shutil
import subprocess
import time

from pydantic import BaseModel, Field

from config import WORKSPACE
import events as ev

MAX_COMPLETION_ROUNDS = 6  # safeguard against endless repair loops (env MAX_COMPLETION_ROUNDS; 0 = no limit)
MAX_REVIEW_ERRORS = 3      # consecutive review crashes (e.g. provider outage) before the run is blocked
LAST_OUTCOME = {}          # {"status": "complete"|"blocked"|"partial", "reason": ..., "failures": [...]}

_SKIP_DIRS = {
    ".git", ".venv", "venv", "__pycache__", "node_modules", "dist", "build", ".next", "out",
    ".agents", ".claude", ".cursor", ".devin", ".github", ".vscode", "coverage", "generated",
    ".prisma", ".cache",
}
_FRONTEND_EXT = {".html", ".jsx", ".tsx", ".vue", ".svelte"}
_STUB_PATTERN = re.compile(
    r"//\s*TODO|#\s*TODO|/\*\s*TODO|not\s+implemented|implement\s+(?:this|me|later)|"
    r"lorem ipsum|your code here|placeholder function",
    re.I,
)


class RequirementResult(BaseModel):
    requirement: str = Field(description="The requirement being checked, copied exactly")
    passed: bool = Field(description="True only if fully implemented and wired up")
    evidence: str = Field(description="Exact file paths / code that prove the verdict")
    fix_instruction: str = Field(description="Concrete fix if failed, empty if passed")


class ProjectEvaluation(BaseModel):
    results: list[RequirementResult]


# ------------------------------------------------------------------
# Deterministic checks
# ------------------------------------------------------------------

def _workspace_files():
    found = []
    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for name in files:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, WORKSPACE).replace("\\", "/")
            if rel.endswith((".d.ts", ".min.js", ".map")) or "prisma/client" in rel:
                continue
            found.append((rel, path))
    return found


def _read(path, limit=400_000):
    try:
        if os.path.getsize(path) > limit:
            return None
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return None


def deterministic_checks(project_plan):
    """Return a list of concrete problems found without using an LLM."""
    problems = []
    files = _workspace_files()
    if not files:
        return ["The workspace is empty: nothing was built."]

    stack = {k.lower(): v for k, v in (project_plan.get("technical_stack") or {}).items()}
    exts = {os.path.splitext(rel)[1].lower() for rel, _ in files}

    if "frontend" in stack and not exts & _FRONTEND_EXT:
        problems.append(
            "The plan has a frontend (" + ", ".join(map(str, stack["frontend"])) + ") but the "
            "workspace contains no frontend files (.html/.jsx/.tsx/.vue). Build the full frontend UI."
        )
    if "backend" in stack:
        server_like = [r for r, _ in files if r.endswith((".js", ".ts", ".mjs", ".cjs", ".py"))
                       and not r.endswith((".config.js", ".config.ts"))]
        if not server_like:
            problems.append("The plan has a backend but no backend source files exist.")

    node = shutil.which("node")
    python = shutil.which("python") or shutil.which("py")
    for rel, path in files:
        ext = os.path.splitext(rel)[1].lower()
        text = _read(path)
        if text is None:
            continue

        if ext == ".json" and not rel.endswith(("tsconfig.json", "jsconfig.json")):
            try:
                json.loads(text)
            except ValueError as exc:
                problems.append(f"{rel}: invalid JSON ({exc}).")

        elif ext in (".js", ".cjs", ".mjs") and node and "import " not in text[:2000] \
                and "<" not in text[:200]:
            # node --check only understands plain JS (not JSX / ES module syntax in .js reliably)
            result = subprocess.run([node, "--check", path], capture_output=True, text=True,
                                    encoding="utf-8", errors="replace", timeout=30)
            if result.returncode != 0:
                first = (result.stderr.strip().splitlines() or ["syntax error"])
                problems.append(f"{rel}: JavaScript syntax error: {' '.join(first[:4])[:300]}")

        elif ext == ".py" and python:
            result = subprocess.run([python, "-m", "py_compile", path], capture_output=True,
                                    text=True, encoding="utf-8", errors="replace", timeout=30)
            if result.returncode != 0:
                problems.append(f"{rel}: Python syntax error: {result.stderr.strip()[:300]}")

        elif ext == ".html":
            base = os.path.dirname(path)
            for ref in re.findall(r'(?:src|href)\s*=\s*["\']([^"\'#?]+)', text, re.I):
                if re.match(r"^(?:[a-z]+:|//|/api|mailto:|tel:|\{)", ref, re.I):
                    continue
                target = os.path.join(WORKSPACE, ref.lstrip("/")) if ref.startswith("/") \
                    else os.path.join(base, ref)
                candidates = [target, os.path.join(base, "public", ref.lstrip("/"))]
                if not any(os.path.exists(c) for c in candidates):
                    problems.append(f"{rel}: references '{ref}', which does not exist.")

        if ext in {".js", ".jsx", ".ts", ".tsx", ".py", ".vue", ".html"}:
            stub = _STUB_PATTERN.search(text)
            if stub:
                line = text[:stub.start()].count("\n") + 1
                problems.append(f"{rel}:{line}: unfinished code ('{stub.group(0)}'). Implement it.")

    return problems[:40]


# ------------------------------------------------------------------
# Strict LLM review against the whole plan
# ------------------------------------------------------------------

def plan_requirements(project_plan):
    reqs = []
    for feature in project_plan.get("features", []):
        reqs.append(f"Feature: {feature}")
    for task in project_plan.get("tasks", []):
        reqs.append(f"Task {task.get('task_id', '')}: {task.get('title', '')} - "
                    f"{task.get('description', '')}")
    for deliverable in project_plan.get("deliverables", []):
        reqs.append(f"Deliverable: {deliverable}")
    return reqs


STRICT_PROMPT = """You are a STRICT final reviewer deciding whether a software project is COMPLETE.
Check the actual workspace against EVERY requirement of the approved plan.

APPROVED PROJECT PLAN:
{plan}

REQUIREMENTS (return exactly one result per requirement, copied exactly, same order):
{requirements}

AUTOMATIC CHECK FINDINGS (already verified problems):
{auto_findings}

WORKSPACE EVIDENCE:
{evidence}

STRICT RULES:
- passed=true ONLY if the requirement is fully implemented in real code AND wired up end to end
  (e.g. a UI feature needs the page/component, its logic, and the connection to the API/data).
- Mark FAILED if: the file is missing, the code is a stub/placeholder/TODO, it is only described in
  the README, the frontend for a feature is missing, the feature exists in backend only (or frontend
  only) when the plan needs both, or the evidence does not clearly prove it.
- A backend alone NEVER satisfies a frontend/UI requirement.
- Testing/verification tasks pass only if a real test or check script exists in the workspace.
- When in doubt, FAIL it and give a concrete fix_instruction naming the files to create or change.
- Evidence must cite real file paths that appear in the workspace evidence.

Return ONLY JSON: {{"results": [{{"requirement": "...", "passed": true/false, "evidence": "...", "fix_instruction": "..."}}]}}
"""


def strict_project_review(project_plan, auto_findings, *, model, get_evidence, generate):
    requirements = plan_requirements(project_plan)
    if not requirements:
        return []

    def validator(result):
        returned = [r.requirement for r in result.results]
        if len(returned) != len(requirements):
            raise ValueError(f"Expected {len(requirements)} results, got {len(returned)}. "
                             "Return one result per requirement, copied exactly.")

    from langchain_core.prompts import PromptTemplate
    prompt = PromptTemplate(
        template=STRICT_PROMPT + "\n{format_instructions}",
        input_variables=["plan", "requirements", "auto_findings", "evidence", "format_instructions"],
    )
    evaluation = generate(
        prompt,
        {
            "plan": json.dumps(project_plan, indent=1)[:12000],
            "requirements": json.dumps(requirements, indent=1),
            "auto_findings": "\n".join(f"- {p}" for p in auto_findings) or "None",
            "evidence": get_evidence(),
        },
        ProjectEvaluation,
        validator=validator,
        label="Strict project review",
    )
    # Map results back by position so slightly re-worded requirements still line up.
    failures = []
    results = []
    for requirement, result in zip(requirements, evaluation.results):
        status = "PASS" if result.passed else "FAIL"
        print(f"[{status}] {requirement[:150]}")
        task = re.match(r"Task (\S+):", requirement)
        results.append({"name": requirement, "passed": result.passed, "evidence": result.evidence,
                        "fix": result.fix_instruction, "task_id": task.group(1) if task else None,
                        "kind": requirement.split(":", 1)[0].split(" ")[0].lower()})
        if not result.passed:
            failures.append({"requirement": requirement, "evidence": result.evidence,
                             "fix": result.fix_instruction})
    passed = sum(1 for r in results if r["passed"])
    ev.emit("requirements_reviewed", f"Plan requirements: {passed}/{len(results)} verified",
            agent="QA Evaluator", status="passed" if not failures else "failed",
            test_results=results, suite="Plan requirements review")
    return failures


# ------------------------------------------------------------------
# Completion loop
# ------------------------------------------------------------------

def completion_stack(project_plan):
    return {
        "role": "Completion Engineer",
        "input": "Finish every part of the approved project plan that is missing, broken, or "
                 "incomplete, as listed in the review findings.",
        "output": "A complete, working project in the workspace that satisfies every feature, task "
                  "and deliverable of the approved plan.",
        "tools": ["read_file", "write_file", "list_directory", "file_search", "run_command"],
        "evaluation_criteria": plan_requirements(project_plan),
        "system_prompt": "",
    }


def completion_message(project_plan, auto_findings, review_failures, round_number):
    lines = [
        f"PROJECT COMPLETION ROUND {round_number}",
        "",
        "The project is NOT complete. Fix every item below in the existing workspace.",
        "List the workspace first, read existing files, keep what works, and build what is missing.",
        "Write complete, working code (no placeholders, no TODOs). Make the frontend call the backend",
        "API where the plan has both. Verify with short commands that exit on their own.",
        "The project is tested for real: dependencies installed, 'npm run build' run, the backend",
        "started (it must read the PORT env variable), GET API routes called, and the UI opened in a",
        "headless browser where every input is filled and every button/link clicked. Every button",
        "must do something, and there must be no JavaScript errors or failed requests.",
        "",
        "APPROVED PROJECT PLAN:",
        json.dumps(project_plan, indent=1)[:12000],
        "",
    ]
    if auto_findings:
        lines.append("AUTOMATIC CHECK FAILURES:")
        lines += [f"- {p}" for p in auto_findings]
        lines.append("")
    if review_failures:
        lines.append("MISSING OR INCOMPLETE REQUIREMENTS:")
        for i, f in enumerate(review_failures, 1):
            lines.append(f"{i}. {f['requirement']}\n   Evidence: {f['evidence']}\n   Fix: {f['fix']}")
    return "\n".join(lines)


def _review_round(project_plan, model, get_evidence, generate):
    """One full check: static + runtime + strict review. Returns (auto_findings, review_failures)."""
    ev.emit("test_started", "Static checks: files, syntax, HTML links, unfinished code",
            agent="Testing Engineer", status="running", suite="Static checks")
    auto_findings = deterministic_checks(project_plan)
    ev.emit("test_finished",
            "Static checks passed" if not auto_findings else f"Static checks: {len(auto_findings)} problem(s)",
            agent="Testing Engineer", status="passed" if not auto_findings else "failed",
            suite="Static checks",
            test_results=[{"name": f, "passed": False} for f in auto_findings]
            or [{"name": "Files, syntax, links and stubs", "passed": True}])
    print("\nRunning the project (install, build, start servers, browser click-through)...")
    try:
        from runtime_check import runtime_checks
        runtime_problems, runtime_report = runtime_checks()
    except Exception as exc:  # never let the tester crash the run
        runtime_problems, runtime_report = [f"Runtime test could not run: {exc}"], []
    for line in runtime_report:
        print("  ", line)
    auto_findings += [f"RUNTIME: {problem}" for problem in runtime_problems]
    if auto_findings:
        print("\nAutomatic checks found problems:")
        for problem in auto_findings:
            print(" -", problem)
    else:
        print("\nAutomatic checks passed.")

    print("\nReviewing every plan requirement:")
    ev.emit("test_started", "Strict review of every feature, task and deliverable",
            agent="QA Evaluator", status="running", suite="Plan requirements review")
    review_failures = strict_project_review(
        project_plan, auto_findings, model=model, get_evidence=get_evidence, generate=generate,
    )
    return auto_findings, review_failures


def run_project_completion(project_plan, *, model, get_evidence, generate, build_agent, run_worker,
                           extra_findings=None):
    """Check the whole plan strictly and keep repairing until it is complete.

    MAX_COMPLETION_ROUNDS = 0 (default) means no round limit; stop any time with Ctrl+C.
    Errors (model outages, tool crashes) pause and retry instead of ending the run.
    If the same failures repeat, a fresh Completion Engineer takes over.
    """
    global LAST_OUTCOME
    limit = int(os.getenv("MAX_COMPLETION_ROUNDS", MAX_COMPLETION_ROUNDS) or 0)
    review_errors = 0
    completion_agent = None
    previous_signature = None
    repeats = 0
    round_number = 0

    if extra_findings:
        # Problems from the final end-to-end test: repair them before re-checking.
        stack = completion_stack(project_plan)
        completion_agent = {"role": stack["role"], "stack": stack, "agent": build_agent(stack)}
        ev.stage("debugging", "Fixing problems found by the final end-to-end test")
        ev.set_context(agent="Completion Engineer")
        ev.emit("repair_started", f"Fixing {len(extra_findings)} problem(s) from the final test",
                agent="Completion Engineer", status="working", failures=extra_findings[:20])
        try:
            run_worker(completion_agent, completion_message(project_plan, extra_findings, [], 0)
                       + "\n\nThese failed in a CLEAN install (fresh copy, no node_modules) or inside "
                         "Docker. Make sure every dependency is listed in package.json / "
                         "requirements.txt and the app does not rely on files outside the project.")
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"\n[Repair error] {str(exc)[:300]}")

    while True:
        round_number += 1
        print("\n" + "=" * 70)
        print(f"STRICT PROJECT COMPLETION CHECK - round {round_number}"
              + (f"/{limit}" if limit else " (continues until everything passes; Ctrl+C to stop)"))
        print("=" * 70)
        ev.stage("testing", f"Whole-project verification, round {round_number}")
        ev.set_context(agent="Testing Engineer")
        ev.emit("verification_round_started",
                f"Verification round {round_number}" + (f" of {limit}" if limit else ""),
                agent="Testing Engineer", status="running", round=round_number, max_rounds=limit)

        try:
            auto_findings, review_failures = _review_round(project_plan, model, get_evidence, generate)
            review_errors = 0
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            review_errors += 1
            print(f"\n[Review error] {str(exc)[:300]}\nRetrying in 30s...")
            if review_errors >= MAX_REVIEW_ERRORS:
                LAST_OUTCOME = {"status": "blocked", "failures": [],
                                "reason": f"Verification failed {review_errors} times in a row: {str(exc)[:300]}"}
                ev.emit("verification_blocked", LAST_OUTCOME["reason"], agent="Testing Engineer",
                        status="blocked", error_details=str(exc))
                return False
            ev.emit("verification_error", f"Verification crashed; retrying in 30s "
                    f"(attempt {review_errors} of {MAX_REVIEW_ERRORS})", agent="Testing Engineer",
                    status="retrying", error_details=str(exc)[:1000])
            time.sleep(30)
            round_number -= 1
            continue

        if not auto_findings and not review_failures:
            print("\n[COMPLETE] Every requirement of the approved plan is implemented and the app runs.")
            LAST_OUTCOME = {"status": "complete", "reason": "All checks passed.", "failures": []}
            ev.emit("verification_passed", "Every requirement verified and the app runs in the browser",
                    agent="Testing Engineer", status="passed", round=round_number)
            return True

        print(f"\n[INCOMPLETE] {len(auto_findings)} automatic problem(s), "
              f"{len(review_failures)} unmet requirement(s). Sending them back for repair.")
        unmet = auto_findings + [f["requirement"] for f in review_failures]
        ev.emit("verification_failed",
                f"{len(auto_findings)} automatic problem(s), {len(review_failures)} unmet requirement(s)",
                agent="Testing Engineer", status="failed", round=round_number, problems=unmet[:40])
        if limit and round_number >= limit:
            print("\n[NOT COMPLETE] Round limit reached (MAX_COMPLETION_ROUNDS). Unmet items are listed above.")
            LAST_OUTCOME = {"status": "blocked", "failures": unmet[:40],
                            "reason": f"Repair limit reached: {limit} verification rounds and "
                                      f"{len(unmet)} problem(s) remain."}
            ev.emit("verification_blocked", LAST_OUTCOME["reason"], agent="Testing Engineer",
                    status="blocked", problems=unmet[:40])
            return False

        # Same failures as last round -> the current worker is stuck; start a fresh one.
        signature = tuple(sorted(auto_findings)) + tuple(sorted(f["requirement"] for f in review_failures))
        repeats = repeats + 1 if signature == previous_signature else 0
        previous_signature = signature
        stuck_note = ""
        if completion_agent is None or repeats >= 1:
            if completion_agent is not None:
                print("\nSame problems as last round: starting a fresh Completion Engineer "
                      "with a different approach.")
                stuck_note = ("\n\nIMPORTANT: a previous attempt did NOT fix these items. Do not repeat it. "
                              "Read the failing files again, find the real root cause, and rewrite "
                              "the broken parts if needed.")
            stack = completion_stack(project_plan)
            completion_agent = {"role": stack["role"], "stack": stack, "agent": build_agent(stack)}
            repeats = 0

        message = completion_message(project_plan, auto_findings, review_failures, round_number) + stuck_note
        ev.stage("debugging", f"Fixing round {round_number} problems")
        ev.set_context(agent="Completion Engineer")
        ev.emit("repair_started",
                f"Fixing {len(unmet)} problem(s) (repair round {round_number}"
                + (f" of {limit - 1})" if limit else ")")
                + (" with a fresh approach" if stuck_note else ""),
                agent="Completion Engineer", status="working", attempt=round_number,
                max_attempts=(limit - 1) if limit else None, failures=unmet[:40],
                new_approach=bool(stuck_note))
        try:
            run_worker(completion_agent, message)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            # Model outage or tool crash: files written so far are kept; check again next round.
            print(f"\n[Repair error] {str(exc)[:300]}\nContinuing in 30s...")
            time.sleep(30)
