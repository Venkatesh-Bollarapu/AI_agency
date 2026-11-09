"""
main.py
=======
AI Workforce Builder — main orchestration entry point.

Responsibilities
----------------
1. Load the approved ProjectPlan from the architecture planner.
2. Generate the minimum set of worker roles using the workforce architect.
3. Assign each role a detailed specification (input, output, tools, criteria).
4. Execute workers in task-dependency order derived from the ProjectPlan DAG.
5. Evaluate each worker's output against its criteria using actual workspace files.
6. Repair and re-evaluate up to MAX_REPAIR_ATTEMPTS times.
7. Report final pass/fail status honestly for every agent.

Design principles
-----------------
* Single source of truth for schemas  → imported from schemas.py
* Single rate-limit handler           → imported from rate_limiter.py
* All tunable constants               → imported from config.py
* Deterministic termination           → Python-level tool budget + recursion limit
* Honest evaluation                   → workspace files only; never invent evidence
* Task-dependency ordering            → topological sort of ProjectPlan.tasks
"""

from __future__ import annotations

import json
import os
import re
from typing import Annotated, TypedDict

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError

from architecture.architecture_plan import main as planner_main
from config import (
    MAX_EVIDENCE_CHARS,
    MAX_EVIDENCE_FILE_SIZE,
    MAX_GENERATION_ATTEMPTS,
    MAX_REPAIR_ATTEMPTS,
    MAX_TOOL_CALLS,
    MAX_WORKER_STEPS,
    WORKER_MODEL,
    WORKSPACE,
)
from rate_limiter import invoke_with_rate_limit_retry
from schemas import CriterionResult, EvaluationResult, ListRoles, Role
from tools import tools

from dotenv import load_dotenv

load_dotenv()


# ============================================================
# MODELS
# ============================================================

# Orchestration model: used for role generation, spec generation, evaluation.
model = ChatGroq(model=WORKER_MODEL, temperature=0, max_tokens=4096)

# Worker model: bound with tools per-agent in agent_builder.
agent_model = ChatGroq(model=WORKER_MODEL, temperature=0, max_tokens=4096)


# ============================================================
# TOOL REGISTRY
# ============================================================

available_tools = tools

TOOL_REGISTRY = {tool.name: tool for tool in available_tools}


def get_tool_descriptions() -> list[dict]:
    return [
        {"name": tool.name, "description": tool.description}
        for tool in available_tools
    ]


# ============================================================
# PROJECT PLAN HELPERS
# ============================================================


def normalize_project_plan(project_plan) -> dict:
    """Accept a Pydantic ProjectPlan or dict and return a plain dict."""
    if hasattr(project_plan, "model_dump"):
        project_plan = project_plan.model_dump()
    if not isinstance(project_plan, dict):
        raise TypeError("The approved project plan must be a dict or Pydantic model.")
    return project_plan


def format_project_plan(project_plan) -> str:
    return json.dumps(
        normalize_project_plan(project_plan),
        indent=2,
        ensure_ascii=False,
        default=str,
    )


# ============================================================
# ROBUST JSON EXTRACTOR
# Strips markdown code fences and conversational preambles before
# handing raw text to JsonOutputParser, so the parser sees clean JSON.
# ============================================================

_JSON_FENCE_RE = re.compile(
    r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE
)
_OUTER_OBJ_RE  = re.compile(r"\{[\s\S]*\}", re.DOTALL)
_OUTER_ARR_RE  = re.compile(r"\[[\s\S]*\]", re.DOTALL)


def extract_json(text: str) -> str:
    """
    Extract the first JSON object or array from text, discarding
    markdown fences, preambles, and postambles.

    Returns the raw JSON string.  Raises ValueError if none is found.
    """
    # 1. Try to find content inside a ```json ... ``` block.
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1).strip()

    # 2. Try to find a bare JSON object.
    obj_match = _OUTER_OBJ_RE.search(text)
    if obj_match:
        return obj_match.group(0)

    # 3. Try to find a bare JSON array.
    arr_match = _OUTER_ARR_RE.search(text)
    if arr_match:
        return arr_match.group(0)

    raise ValueError("No JSON object or array found in LLM response.")


def response_to_text(response) -> str:
    """Convert a LangChain model response to a plain string."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                parts.append(str(part))
        return "\n".join(parts)
    return str(content)


# ============================================================
# GENERATE & VALIDATE OUTPUT
# Wraps the LLM call, robust JSON extraction, Pydantic validation,
# and optional business-rule validation in a single retry loop.
# ============================================================


def generate_validated_output(
    prompt_text: str,
    schema,
    *,
    validator=None,
    max_attempts: int = MAX_GENERATION_ATTEMPTS,
    label: str = "LLM output",
):
    """
    Invoke the orchestration model, extract JSON, validate the schema,
    and optionally apply a business-rule validator.

    On validation failure:
    - Only the specific error message and the schema format instructions
      are sent to the model, NOT the entire previous raw output.
      This keeps correction prompts small and avoids TPM spikes.

    Parameters
    ----------
    prompt_text:  Complete formatted prompt string.
    schema:       Pydantic model class.
    validator:    Optional callable(validated_output) → raises ValueError.
    max_attempts: Maximum generation + correction attempts.
    label:        Short label used in log output.

    Returns
    -------
    A validated instance of ``schema``.

    Raises
    ------
    RuntimeError after all attempts fail.
    """
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")

    parser = JsonOutputParser(pydantic_object=schema)
    format_instructions = parser.get_format_instructions()

    base_messages = [HumanMessage(content=prompt_text)]
    correction_feedback: str | None = None
    last_error: str = ""

    for attempt in range(1, max_attempts + 1):
        messages = list(base_messages)
        if correction_feedback:
            messages.append(HumanMessage(content=correction_feedback))

        print(f"\n[{label}] Generation attempt {attempt}/{max_attempts}")

        # Rate-limit errors propagate from here (invoke_with_rate_limit_retry
        # already retries them internally).  Other exceptions (auth, model not
        # found) propagate immediately.
        response = invoke_with_rate_limit_retry(model, messages, label=label)
        raw_output = response_to_text(response)

        try:
            json_text = extract_json(raw_output)
            parsed    = parser.parse(json_text)
            validated = schema.model_validate(parsed)

            if validator is not None:
                validator(validated)

            print(f"[{label}] Output passed validation.")
            return validated

        except (
            OutputParserException,
            ValidationError,
            ValueError,
            TypeError,
            json.JSONDecodeError,
        ) as exc:
            last_error = str(exc)
            print(f"[{label}] Validation failed (attempt {attempt}): {last_error}")

            if attempt == max_attempts:
                break

            # Send only the error and schema — NOT the full previous response.
            # This avoids doubling the prompt size on every retry.
            correction_feedback = (
                f"Your previous response did not satisfy the required format.\n\n"
                f"VALIDATION ERROR:\n{last_error}\n\n"
                f"Return ONLY a complete JSON object matching this schema:\n"
                f"{format_instructions}\n\n"
                f"Do not include explanations, Markdown, or extra fields."
            )

    raise RuntimeError(
        f"{label} failed validation after {max_attempts} attempts. "
        f"Last error: {last_error}"
    )


# ============================================================
# ROLE-LIST VALIDATOR
# ============================================================


def validate_role_list(role_list: ListRoles, project_plan: dict | None = None) -> None:
    if not role_list.roles:
        raise ValueError("The roles list cannot be empty.")

    cleaned = [name.strip() for name in role_list.roles]
    if any(not name for name in cleaned):
        raise ValueError("Role names cannot be empty or whitespace-only.")

    if len(cleaned) != len(set(name.casefold() for name in cleaned)):
        raise ValueError("The roles list contains duplicate role names.")

    # Prevent collapsing multi-tier projects onto 1 single overloaded agent
    if project_plan:
        tasks = project_plan.get("tasks", [])
        tech = project_plan.get("technical_stack", {})
        has_fe = bool(tech.get("frontend"))
        has_be = bool(tech.get("backend"))
        if len(tasks) >= 4 and has_fe and has_be and len(cleaned) < 2:
            raise ValueError(
                "This project contains both frontend and backend tasks. "
                "Divide the work between at least 2 specialized roles "
                "(e.g. Frontend Developer, Backend Developer), not a single role."
            )


# ============================================================
# STEP 1: ROLES GENERATOR
# ============================================================


def roles_generator(project_plan: dict, available_tools: list[dict]) -> dict:
    """Ask the workforce architect for the minimum set of roles."""
    plan_text = format_project_plan(project_plan)

    prompt_text = (
        "You are the workforce architect of a software development agency.\n\n"
        "Your task is to design an effective multi-agent software development team "
        "to complete the APPROVED PROJECT PLAN below.\n\n"
        "APPROVED PROJECT PLAN (SOURCE OF TRUTH):\n"
        f"{plan_text}\n\n"
        "AVAILABLE TOOLS:\n"
        f"{json.dumps(available_tools, indent=2)}\n\n"
        "Rules:\n"
        "1. Derive responsibilities only from the approved plan.\n"
        "2. Divide the planned tasks across specialized developer roles so each agent has a focused, achievable scope.\n"
        "3. For full-stack applications with both frontend and backend components, create at least a Frontend Developer and a Backend Developer. If there are documentation or QA tasks, include a Technical Writer or QA Engineer.\n"
        "4. Do NOT assign the entire project to a single role (e.g. do NOT return just one 'Full-Stack Developer' for multi-part projects).\n"
        "5. Every role must have a distinct responsibility and own a specific subset of the planned tasks.\n"
        "6. Return role names only, with no explanations.\n\n"
        f"{JsonOutputParser(pydantic_object=ListRoles).get_format_instructions()}"
    )

    result = generate_validated_output(
        prompt_text,
        ListRoles,
        validator=lambda rl: validate_role_list(rl, project_plan),
        label="Workforce role selection",
    )
    return result.model_dump()


# ============================================================
# AGENT SPECIFICATION VALIDATOR
# ============================================================


def validate_agent_stack(stack: Role) -> None:
    for field_name in ("input", "output"):
        value = getattr(stack, field_name)
        if not value.strip():
            raise ValueError(f"The '{field_name}' field cannot be empty.")

    if not stack.evaluation_criteria:
        raise ValueError("At least one evaluation criterion is required.")

    if any(not c.strip() for c in stack.evaluation_criteria):
        raise ValueError("Evaluation criteria cannot contain empty strings.")

    if len(stack.tools) != len(set(stack.tools)):
        raise ValueError("The tools list contains duplicate tool names.")

    unknown = [name for name in stack.tools if name not in TOOL_REGISTRY]
    if unknown:
        available = sorted(TOOL_REGISTRY.keys())
        raise ValueError(
            f"Unknown tool name(s): {unknown}. "
            f"Use only: {available}"
        )

    # task_ids, if provided, should reference valid task IDs.
    # Actual cross-reference with the plan is done in full_community.


# ============================================================
# STEP 2: AGENT SPECIFICATION GENERATOR
# ============================================================


def agent_stack_generator(
    role: str,
    project_plan: dict,
    available_tools: list[dict],
) -> dict:
    """Generate input/output/tools/criteria/task_ids for one worker role."""
    plan_text = format_project_plan(project_plan)

    # List planned task IDs so the model can correctly associate them.
    task_summary = "\n".join(
        f"  {t['task_id']}: {t['title']}"
        for t in project_plan.get("tasks", [])
    )

    prompt_text = (
        "You are an expert AI workforce architect designing ONE worker agent.\n\n"
        "APPROVED PROJECT PLAN (SOURCE OF TRUTH):\n"
        f"{plan_text}\n\n"
        "PLANNED TASK IDs (for task_ids field):\n"
        f"{task_summary}\n\n"
        "AGENT ROLE:\n"
        f"{role}\n\n"
        "AVAILABLE TOOLS:\n"
        f"{json.dumps(available_tools, indent=2)}\n\n"
        "Create a practical specification with exactly these fields:\n"
        "  - role           (must equal the AGENT ROLE above, copied exactly)\n"
        "  - task_ids       (list of task IDs from the plan this agent owns)\n"
        "  - input          (requirements and responsibilities)\n"
        "  - output         (concrete deliverables: files, endpoints, tests)\n"
        "  - tools          (exact names from AVAILABLE TOOLS only)\n"
        "  - evaluation_criteria (observable, file-verifiable criteria)\n\n"
        "RULES:\n"
        "1. The agent must produce actual artifacts required by its tasks.\n"
        "2. input describes which planned tasks this agent owns.\n"
        "3. output describes concrete deliverables, not summaries.\n"
        "4. Do not assign the entire project to every agent.\n"
        "5. Do not invent features absent from the plan.\n"
        "6. Keep this agent's responsibility distinct from other roles.\n"
        "7. Use only exact tool names from AVAILABLE TOOLS.\n"
        "8. Prefer the minimum tools needed. An empty list is allowed.\n"
        "9. Evaluation criteria must be specific and independently verifiable.\n"
        "10. Do not include criteria belonging exclusively to another role.\n"
        "11. Do NOT generate a system_prompt field.\n"
        "12. The 'role' field must exactly match the AGENT ROLE string above.\n\n"
        f"{JsonOutputParser(pydantic_object=Role).get_format_instructions()}"
    )

    validated_stack = generate_validated_output(
        prompt_text,
        Role,
        validator=validate_agent_stack,
        label=f"{role} specification",
    )

    return validated_stack.model_dump()


# ============================================================
# RESOLVE TOOLS
# ============================================================


def resolve_tools(tool_names: list[str]) -> list:
    """Resolve validated tool names to LangChain tool objects."""
    resolved = []
    unknown  = []
    for name in tool_names:
        tool = TOOL_REGISTRY.get(name)
        if tool is None:
            unknown.append(name)
        else:
            resolved.append(tool)
    if unknown:
        raise ValueError(f"Cannot build worker. Unknown tool names: {unknown}")
    return resolved


# ============================================================
# AGENT STATE
# tool_call_count and last_tool_call_key enable Python-level
# termination controls independent of the system prompt.
# ============================================================


class AgentState(TypedDict):
    messages:          Annotated[list, add_messages]
    tool_call_count:   int
    last_tool_call_key: str   # "{tool_name}::{args_json}" of previous call
    npm_install_count: int


# ============================================================
# AGENT BUILDER
# Assembles the LangGraph graph for one worker with:
#   - Hard tool-call budget (MAX_TOOL_CALLS)
#   - Duplicate tool-call detection & interception
#   - Explicit recursion_limit passed at invoke time
# ============================================================

_SYSTEM_PROMPT_RULES = """
WORKING RULES:

1. Treat the task message as your single source of truth.
2. Use available tools to create, read, modify, and inspect files.
3. Actually perform the work. Do not describe it without doing it.
4. The evaluation criteria are your completion checklist.
5. Verify each criterion with actual tool results before finishing.
6. Never claim that something was created unless you actually created it.
7. Never invent tool results, file contents, or test outcomes.
8. Inspect files after modifying them to confirm changes.
9. Keep files, imports, paths, and dependencies consistent.
10. If a tool fails, investigate the error and retry if appropriate.
11. Report limitations honestly rather than claiming completion.
12. Do not claim work belonging to another agent's role.
13. STOPPING: When all required files are created and criteria are met,
    provide a brief final summary and DO NOT call any further tools.
    You have a limited tool budget; use it efficiently.
14. Never start a background server. Use build/test commands instead.
15. CREATING IMAGES AND MEDIA ASSETS:
    - Never write fake plain-text into .jpg, .png, or .gif files using write_file
      (e.g. do not call write_file with 'placeholder image' into a .jpg file).
    - To create local image files on disk, ALWAYS use the `create_image` tool:
        create_image(filepath='assets/hero.jpg', width=1200, height=600, title='Food Delivery')
        create_image(filepath='assets/restaurant1.jpg', width=400, height=300, title='Burger Place')
    - For vector graphics, write valid .svg XML files using `write_file` (e.g. assets/icon.svg).
    - Alternatively, in HTML/CSS you may use standard placeholder URLs
      (e.g. https://placehold.co/600x400/png?text=Hero or Unsplash URLs).
    - Every local asset referenced in your code (e.g. <img src="assets/...">)
      MUST actually exist on disk as a valid file. Never leave referenced images missing.
16. PROJECT STRUCTURE & AVOIDING PACKAGE INSTALL LOOPS:
    - Write code files directly! Create package.json, index.html, src/App.js, server.js using write_file.
    - Never run `npx create-react-app` or heavy generators (they hang or fail).
    - Do NOT run `npm install` multiple times. Focus your steps on writing actual source code files.
    - Keep mock data JSON concise (e.g. 3-5 clean entries) to prevent JSON syntax issues.
"""


def agent_builder(agent_stack: dict):
    """
    Build and compile a LangGraph agent graph for one worker role.

    Termination controls (Python-level, not prompt-level):
    - tool_call_count >= MAX_TOOL_CALLS: route to END, not tools.
    - Identical repeated tool call: inject a ToolMessage telling the
      model to proceed without repeating, then route back to agent.
    """
    role   = agent_stack["role"]
    system = (
        f"You are the {role}.\n\n"
        f"YOUR ASSIGNED RESPONSIBILITIES:\n{agent_stack['input']}\n\n"
        f"EXPECTED OUTPUT:\n{agent_stack['output']}\n\n"
        f"YOUR EVALUATION CRITERIA:\n"
        f"{json.dumps(agent_stack.get('evaluation_criteria', []), indent=2)}\n\n"
        f"TOOLS ASSIGNED TO YOU:\n"
        f"{json.dumps(agent_stack.get('tools', []), indent=2)}"
        + _SYSTEM_PROMPT_RULES
    )

    tool_names  = agent_stack.get("tools", [])
    real_tools  = resolve_tools(tool_names)

    if real_tools:
        worker_model = agent_model.bind_tools(real_tools)
        tool_node    = ToolNode(real_tools)
    else:
        worker_model = agent_model
        tool_node    = None

    # -- Agent node --
    def call_model(state: AgentState) -> dict:
        messages_with_system = [SystemMessage(content=system)] + state["messages"]
        response = invoke_with_rate_limit_retry(
            worker_model, messages_with_system, label=f"{role} worker"
        )
        print(f"\n========== {role}: MODEL RESPONSE ==========")
        print(response)
        return {"messages": [response]}

    # -- Routing: enforce tool budget and detect duplicate calls --
    def should_continue(state: AgentState):
        last_message = state["messages"][-1]

        # No tool calls requested → agent is done.
        if not getattr(last_message, "tool_calls", None):
            return END

        # Hard budget: prevent infinite loops.
        if state["tool_call_count"] >= MAX_TOOL_CALLS:
            print(
                f"\n[{role}] Tool call budget ({MAX_TOOL_CALLS}) exhausted. "
                "Routing to END."
            )
            return END

        return "tools"

    # -- Tool guard: intercept duplicate calls before execution --
    def tool_guard(state: AgentState) -> dict:
        """
        Called instead of the raw ToolNode.  Increments the counter,
        detects duplicate calls, and either executes normally or injects
        a blocking ToolMessage.
        """
        last_message = state["messages"][-1]
        tool_calls   = getattr(last_message, "tool_calls", [])

        new_count = state["tool_call_count"] + len(tool_calls)
        npm_count = state.get("npm_install_count", 0)

        # Check for duplicate: compare first tool call against last key.
        if tool_calls:
            tc  = tool_calls[0]
            key = f"{tc['name']}::{json.dumps(tc.get('args', {}), sort_keys=True)}"

            # 1. Duplicate tool call interception
            if key == state["last_tool_call_key"]:
                print(
                    f"\n[{role}] Duplicate tool call detected: {tc['name']}. "
                    "Blocking and instructing agent to proceed."
                )
                block_msg = ToolMessage(
                    tool_call_id=tc["id"],
                    content=(
                        "DUPLICATE TOOL CALL BLOCKED. "
                        f"You just called '{tc['name']}' with identical arguments. "
                        "The result is the same as before. "
                        "Analyze the previous result and either proceed to the next "
                        "step or provide your final summary without calling tools again."
                    ),
                )
                return {
                    "messages": [block_msg],
                    "tool_call_count": new_count,
                    "last_tool_call_key": key,
                    "npm_install_count": npm_count,
                }

            # 2. Repeated npm install loop interception
            if tc["name"] == "run_command":
                cmd = str(tc.get("args", {}).get("command", "")).lower().strip()
                if "npm install" in cmd or "npm i " in cmd or cmd == "npm i":
                    if npm_count >= 1:
                        print(f"\n[{role}] Repeated npm install intercepted. Directing agent to write code files.")
                        block_msg = ToolMessage(
                            tool_call_id=tc["id"],
                            content=(
                                "COMMAND NOT NEEDED: You have already run npm install. "
                                "Do NOT run npm install repeatedly with different package flags. "
                                "Proceed directly to creating your application source code files "
                                "(e.g. index.html, src/App.js, server.js, etc.) using write_file."
                            ),
                        )
                        return {
                            "messages": [block_msg],
                            "tool_call_count": new_count,
                            "last_tool_call_key": key,
                            "npm_install_count": npm_count + 1,
                        }
                    npm_count += 1

            last_key = key
        else:
            last_key = state["last_tool_call_key"]

        # Execute normally via ToolNode.
        tool_result = tool_node.invoke(state)
        return {
            "messages": tool_result.get("messages", []),
            "tool_call_count": new_count,
            "last_tool_call_key": last_key,
            "npm_install_count": npm_count,
        }

    # -- Build graph --
    graph = StateGraph(AgentState)
    graph.add_node("agent", call_model)

    if real_tools:
        graph.add_node("tools", tool_guard)
        graph.add_edge(START, "agent")
        graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
        graph.add_edge("tools", "agent")
    else:
        graph.add_edge(START, "agent")
        graph.add_edge("agent", END)

    return graph.compile()


# ============================================================
# WORKSPACE EVIDENCE (scoped & token-capped)
# ============================================================

_IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__",
    "node_modules", "dist", "build", ".next",
}

# Text-based source and config files whose contents are read into evidence
_ALLOWED_EXTENSIONS = {
    # Web / Frontend
    ".html", ".htm", ".css", ".scss", ".sass", ".less",
    ".js", ".jsx", ".ts", ".tsx", ".vue", ".svelte", ".svg",
    # Backend / General Languages
    ".py", ".java", ".go", ".rs", ".c", ".cpp", ".h", ".cs", ".php", ".rb",
    # Data / Config / Shell / Docs
    ".json", ".json5", ".yaml", ".yml", ".toml", ".xml", ".ini",
    ".sql", ".prisma", ".graphql", ".gql", ".proto",
    ".md", ".txt", ".sh", ".bash", ".csv",
}

# Binary and media asset extensions inspected for validity without dumping raw bytes
_BINARY_ASSET_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".ico", ".bmp", ".pdf",
}


def get_workspace_evidence(
    max_chars:     int = MAX_EVIDENCE_CHARS,
    max_file_chars: int = MAX_EVIDENCE_FILE_SIZE,
) -> str:
    """
    Collect workspace evidence for the evaluator.

    Returns a compact evidence block containing:
    1. A file-tree overview (all files, with sizes).
    2. Inspection of binary/media assets (validating image magic bytes vs fake plain-text).
    3. Content previews of each relevant text source file, capped per file and in total.

    The total character budget is kept within max_chars to prevent
    TPM spikes when evidence is included in evaluation prompts.
    """
    if not os.path.isdir(WORKSPACE):
        return "[WORKSPACE DIRECTORY DOES NOT EXIST]"

    # --- Build file tree and sort files into text vs binary ---
    tree_lines = []
    text_file_paths = []
    binary_file_paths = []

    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = sorted(d for d in dirs if d not in _IGNORED_DIRS)
        for filename in sorted(files):
            path = os.path.join(root, filename)
            ext  = os.path.splitext(filename)[1].lower()
            try:
                size = os.path.getsize(path)
            except OSError:
                size = 0
            rel = os.path.relpath(path, WORKSPACE)
            tree_lines.append(f"  {rel}  ({size:,} bytes)")

            if ext in _ALLOWED_EXTENSIONS:
                text_file_paths.append((path, rel))
            elif ext in _BINARY_ASSET_EXTENSIONS:
                binary_file_paths.append((path, rel, ext, size))

    if not tree_lines:
        return "[NO FILES IN WORKSPACE]"

    header = "WORKSPACE FILE TREE:\n" + "\n".join(tree_lines)
    evidence = [header]
    total = len(header)

    # --- Inspect binary/media assets (report validity, size, format) ---
    if binary_file_paths:
        asset_lines = ["\nMEDIA & BINARY ASSETS STATUS:"]
        for path, rel, ext, size in binary_file_paths:
            if size == 0:
                asset_lines.append(f"  - {rel}: [EMPTY FILE (0 bytes) - FAILED / INCOMPLETE]")
                continue

            try:
                with open(path, "rb") as bf:
                    head = bf.read(64)

                fmt = ext.lstrip(".").upper()
                is_valid = False
                if ext in {".jpg", ".jpeg"} and head.startswith(b"\xff\xd8\xff"):
                    is_valid = True
                elif ext == ".png" and head.startswith(b"\x89PNG\r\n\x1a\n"):
                    is_valid = True
                elif ext == ".gif" and head.startswith((b"GIF87a", b"GIF89a")):
                    is_valid = True
                elif ext == ".webp" and head.startswith(b"RIFF") and b"WEBP" in head[:16]:
                    is_valid = True
                elif ext == ".bmp" and head.startswith(b"BM"):
                    is_valid = True
                elif ext == ".ico" and head.startswith(b"\x00\x00\x01\x00"):
                    is_valid = True
                elif ext == ".pdf" and head.startswith(b"%PDF"):
                    is_valid = True

                if is_valid:
                    asset_lines.append(f"  - {rel}: [VALID {fmt} ASSET ({size:,} bytes)]")
                else:
                    # Check if model wrote plain text into the binary file
                    try:
                        text_preview = head.decode("utf-8", errors="strict").strip().replace("\n", " ")
                        asset_lines.append(
                            f"  - {rel}: [CORRUPT / FAKE ASSET - contains plain text ({size:,} bytes): "
                            f"'{text_preview[:60]}' instead of valid {fmt} binary data]"
                        )
                    except UnicodeDecodeError:
                        asset_lines.append(f"  - {rel}: [BINARY DATA ({size:,} bytes)]")

            except Exception as exc:
                asset_lines.append(f"  - {rel}: [ERROR READING ASSET: {exc}]")

        asset_block = "\n".join(asset_lines)
        evidence.append(asset_block)
        total += len(asset_block)

    # --- Collect text file contents ---
    for path, rel in text_file_paths:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                content = f.read(max_file_chars)
        except Exception as exc:
            content = f"[Could not read file: {exc}]"

        block = f"\n===== FILE: {rel} =====\n{content}\n"
        if total + len(block) > max_chars:
            evidence.append("\n[Evidence truncated: character limit reached.]")
            break
        evidence.append(block)
        total += len(block)

    return "\n".join(evidence)


# ============================================================
# CRITERION NORMALIZER for robust evaluator output matching
# ============================================================


def _normalize_criterion(text: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation for fuzzy matching."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# EVALUATOR
# ============================================================


def validate_evaluator_output(
    evaluation: EvaluationResult,
    expected_criteria: list[str],
) -> None:
    """
    Validate that the evaluator returned exactly one result per criterion.

    Matching is done after text normalization to tolerate minor whitespace
    or punctuation differences produced by the LLM, without accepting
    structurally wrong or missing criterion evaluations.
    """
    if not evaluation.results:
        raise ValueError("Evaluator returned an empty results list.")

    returned = [item.criterion for item in evaluation.results]
    if len(returned) != len(set(_normalize_criterion(r) for r in returned)):
        raise ValueError("Evaluator returned duplicate criteria.")

    if len(returned) != len(expected_criteria):
        raise ValueError(
            f"Expected {len(expected_criteria)} criteria results but got {len(returned)}."
        )

    expected_norm = {_normalize_criterion(c): c for c in expected_criteria}
    returned_norm = {_normalize_criterion(r): r for r in returned}

    missing = set(expected_norm.keys()) - set(returned_norm.keys())
    extra   = set(returned_norm.keys()) - set(expected_norm.keys())

    if missing or extra:
        raise ValueError(
            f"Criteria mismatch.\n"
            f"  Missing: {sorted(expected_norm[k] for k in missing)}\n"
            f"  Unexpected: {sorted(returned_norm[k] for k in extra)}\n"
            f"Copy every expected criterion exactly."
        )


def evaluate_agent(specification: dict, project_plan: dict):
    """
    Evaluate an agent's output against its criteria using workspace evidence.
    Returns an EvaluationResult or None if no criteria are defined.
    """
    stack    = specification["stack"]
    criteria = stack.get("evaluation_criteria", [])
    if not criteria:
        print("[WARNING] No evaluation criteria found.")
        return None

    prompt_text = (
        "You are an independent software quality evaluator.\n"
        "Evaluate the actual work in the workspace against this agent's criteria.\n\n"
        "APPROVED PROJECT PLAN (SOURCE OF TRUTH):\n"
        f"{format_project_plan(project_plan)}\n\n"
        "AGENT ROLE:\n"
        f"{specification['role']}\n\n"
        "AGENT ASSIGNED INPUT:\n"
        f"{stack['input']}\n\n"
        "EXPECTED OUTPUT:\n"
        f"{stack['output']}\n\n"
        "EVALUATION CRITERIA (return exactly one result for each, "
        "copying each criterion text exactly):\n"
        f"{json.dumps(criteria, indent=2)}\n\n"
        "ACTUAL WORKSPACE EVIDENCE:\n"
        f"{get_workspace_evidence()}\n\n"
        "RULES:\n"
        "1. Evaluate every criterion individually.\n"
        "2. Copy each criterion text exactly as supplied; do not rewrite it.\n"
        "3. Judge only concrete workspace evidence, not worker claims.\n"
        "4. If evidence is missing or insufficient, mark the criterion failed.\n"
        "5. Never invent files, code, test results, or API responses.\n"
        "6. For failed criteria, provide a concrete fix_instruction.\n"
        "7. For passed criteria, set fix_instruction to an empty string.\n"
        "8. overall_passed is informational; the application decides pass/fail.\n\n"
        f"{JsonOutputParser(pydantic_object=EvaluationResult).get_format_instructions()}"
    )

    return generate_validated_output(
        prompt_text,
        EvaluationResult,
        validator=lambda result: validate_evaluator_output(result, criteria),
        label=f"{specification['role']} evaluation",
    )


# ============================================================
# DETERMINISTIC EVALUATION VALIDATION
# ============================================================


def validate_evaluation(
    evaluation: EvaluationResult | None,
    expected_criteria: list[str],
) -> dict:
    """
    Apply Python-level deterministic pass/fail logic.
    Returns a dict with keys: passed, reason, failed_results.
    """
    if evaluation is None:
        return {
            "passed": False,
            "reason": "Evaluator returned no result.",
            "failed_results": [],
        }

    results  = evaluation.results
    n_exp    = len(expected_criteria)
    n_ret    = len(results)

    if n_ret != n_exp:
        return {
            "passed": False,
            "reason": f"Expected {n_exp} results but evaluator returned {n_ret}.",
            "failed_results": [],
        }

    # Normalize returned criterion text to map back to expected criteria.
    exp_norm_map = {_normalize_criterion(c): c for c in expected_criteria}
    ret_norm     = [_normalize_criterion(r.criterion) for r in results]

    missing = set(exp_norm_map.keys()) - set(ret_norm)
    extra   = set(ret_norm) - set(exp_norm_map.keys())
    if missing or extra:
        return {
            "passed": False,
            "reason": (
                f"Criteria mismatch. "
                f"Missing: {sorted(exp_norm_map[k] for k in missing)}; "
                f"unexpected: {sorted(r for r in extra)}"
            ),
            "failed_results": [],
        }

    failed_results = [r for r in results if not r.passed]
    if failed_results:
        return {
            "passed": False,
            "reason": "One or more evaluation criteria failed.",
            "failed_results": failed_results,
        }

    return {"passed": True, "reason": "All evaluation criteria passed.", "failed_results": []}


# ============================================================
# REPAIR FEEDBACK BUILDER
# ============================================================


def build_repair_feedback(
    agent: dict,
    project_plan: dict,
    validation: dict,
    attempt: int,
) -> str:
    stack    = agent["stack"]
    failures = "\n".join(
        f"\n--- FAILURE {i} ---\n"
        f"CRITERION: {r.criterion}\n"
        f"EVIDENCE: {r.evidence}\n"
        f"REASON: {r.reason}\n"
        f"REPAIR DIRECTION: {r.fix_instruction}"
        for i, r in enumerate(validation.get("failed_results", []), start=1)
    )

    return (
        f"REPAIR ATTEMPT {attempt}\n\n"
        "The previous implementation did not satisfy all required criteria.\n"
        "Repair YOUR existing implementation; do not restart the project.\n"
        "Inspect the workspace first, preserve working functionality, and "
        "change only what is necessary.\n\n"
        f"APPROVED PROJECT PLAN (SOURCE OF TRUTH):\n{format_project_plan(project_plan)}\n\n"
        f"YOUR ROLE:\n{agent['role']}\n\n"
        f"YOUR ASSIGNED INPUT:\n{stack['input']}\n\n"
        f"YOUR EXPECTED OUTPUT:\n{stack['output']}\n\n"
        f"FAILED CRITERIA:\n{failures}\n\n"
        "REPAIR INSTRUCTIONS:\n"
        "1. Inspect the current workspace before changing anything.\n"
        "2. Identify the actual cause of each failure.\n"
        "3. Repair the existing implementation using your tools.\n"
        "4. Do not remove functionality that already works.\n"
        "5. Inspect modified files and verify the failed criteria again.\n"
        "6. Stay within your assigned responsibilities and the approved plan.\n"
        "7. Never claim a repair succeeded unless you performed and verified it.\n"
    )


# ============================================================
# WORKER RUNNER
# ============================================================


def build_initial_worker_message(agent: dict, project_plan: dict) -> str:
    stack = agent["stack"]
    return (
        "You are beginning your assigned work.\n\n"
        f"APPROVED PROJECT PLAN (SOURCE OF TRUTH):\n{format_project_plan(project_plan)}\n\n"
        f"YOUR ROLE:\n{agent['role']}\n\n"
        f"YOUR ASSIGNED RESPONSIBILITIES:\n{stack['input']}\n\n"
        f"EXPECTED OUTPUT:\n{stack['output']}\n\n"
        f"YOUR EVALUATION CRITERIA:\n"
        f"{json.dumps(stack.get('evaluation_criteria', []), indent=2)}\n\n"
        "Complete only your assigned responsibilities. Follow the approved technology "
        "stack, features, tasks, dependencies, and deliverables. Inspect the workspace "
        "before making changes, create or modify the actual required artifacts, and "
        "verify your work with your available tools. Do not invent requirements or claim "
        "unperformed work."
    )


def run_worker(agent: dict, message: str) -> dict:
    """Invoke the agent graph with rate-limit and recursion-limit protections."""
    from langgraph.errors import GraphRecursionError

    print("\n========== WORKER EXECUTION ==========")
    try:
        result = agent["agent"].invoke(
            {
                "messages":           [HumanMessage(content=message)],
                "tool_call_count":    0,
                "last_tool_call_key": "",
                "npm_install_count":  0,
            },
            config={"recursion_limit": MAX_WORKER_STEPS},
        )
    except GraphRecursionError:
        print(
            f"\n[{agent['role']}] Recursion limit ({MAX_WORKER_STEPS}) reached. "
            "Proceeding to evaluation with current workspace state."
        )
        result = {"messages": []}

    agent["result"] = result
    return result


# ============================================================
# EVALUATION + REPAIR LOOP
# ============================================================


def run_evaluation_loop(
    agent: dict,
    project_plan: dict,
    max_attempts: int = MAX_REPAIR_ATTEMPTS,
) -> dict:
    project_plan = normalize_project_plan(project_plan)
    sep = "=" * 70
    print(f"\n{sep}\nSTARTING WORKER LOOP: {agent['role']}\n{sep}")

    run_worker(agent, build_initial_worker_message(agent, project_plan))

    for attempt in range(1, max_attempts + 1):
        print(f"\n{sep}\nEVALUATION ATTEMPT {attempt}/{max_attempts}\n{sep}")

        evaluation = evaluate_agent(agent, project_plan)
        agent["evaluation"] = evaluation

        validation = validate_evaluation(
            evaluation,
            agent["stack"].get("evaluation_criteria", []),
        )
        agent["validation"] = validation

        # Print results
        print("\n========== EVALUATION RESULTS ==========")
        if evaluation:
            for result in evaluation.results:
                status = "PASS" if result.passed else "FAIL"
                print(f"\n[{status}] {result.criterion}")
                print("Evidence:", result.evidence)
                print("Reason:", result.reason)
                if not result.passed:
                    print("Fix:", result.fix_instruction)

        if validation["passed"]:
            print("\n[PASS] Agent passed all evaluation criteria.")
            agent["final_status"] = "passed"
            agent["attempts"]     = attempt
            return agent

        print("\n[FAIL] Agent did not pass evaluation.")
        if attempt >= max_attempts:
            print("Maximum repair attempts reached.")
            agent["final_status"] = "failed"
            agent["attempts"]     = attempt
            return agent

        repair_feedback      = build_repair_feedback(agent, project_plan, validation, attempt + 1)
        agent["repair_feedback"] = repair_feedback
        print("\n========== REPAIR WORKER ==========")
        run_worker(agent, repair_feedback)

    agent["final_status"] = "failed"
    agent["attempts"]     = max_attempts
    return agent


# ============================================================
# TOPOLOGICAL SORT (task-dependency ordering)
# ============================================================


def topological_sort_tasks(tasks: list[dict]) -> list[str]:
    """
    Return task IDs sorted by their dependency graph (Kahn's algorithm).
    Tasks with no dependencies come first.  Circular dependencies are
    already rejected by the planner, so none are expected here.
    """
    id_to_deps: dict[str, list[str]] = {
        t["task_id"]: list(t.get("dependencies", []))
        for t in tasks
    }
    in_degree: dict[str, int] = {tid: 0 for tid in id_to_deps}
    for deps in id_to_deps.values():
        for dep in deps:
            if dep in in_degree:
                in_degree[dep] = in_degree.get(dep, 0)  # ensure key exists
    # Build reverse: dep → dependents
    dependents: dict[str, list[str]] = {tid: [] for tid in id_to_deps}
    for tid, deps in id_to_deps.items():
        for dep in deps:
            if dep in dependents:
                dependents[dep].append(tid)
            in_degree[tid] = in_degree.get(tid, 0) + 0  # already counted below

    # Recount in-degrees correctly.
    in_degree = {tid: 0 for tid in id_to_deps}
    for tid, deps in id_to_deps.items():
        for dep in deps:
            in_degree[tid] += 1

    queue  = [tid for tid, deg in in_degree.items() if deg == 0]
    sorted_ids: list[str] = []

    while queue:
        queue.sort()          # deterministic ordering among same-level tasks
        node = queue.pop(0)
        sorted_ids.append(node)
        for dependent in dependents.get(node, []):
            in_degree[dependent] -= 1
            if in_degree[dependent] == 0:
                queue.append(dependent)

    # Any task not in the sorted list (shouldn't happen post-planner validation)
    # is appended at the end.
    remaining = [tid for tid in id_to_deps if tid not in sorted_ids]
    return sorted_ids + remaining


def order_agents_by_task_dependencies(
    agents: list[dict],
    project_plan: dict,
) -> list[dict]:
    """
    Return agents ordered so that agents whose task_ids appear earlier in
    the topological sort run before agents whose tasks depend on them.

    Agents with no task_ids (or unrecognized IDs) are placed last.
    """
    tasks         = project_plan.get("tasks", [])
    sorted_task_ids = topological_sort_tasks(tasks)
    task_rank     = {tid: rank for rank, tid in enumerate(sorted_task_ids)}

    def agent_min_rank(agent: dict) -> int:
        stack    = agent.get("stack", {})
        task_ids = stack.get("task_ids", [])
        if not task_ids:
            return len(sorted_task_ids)  # place last
        return min(task_rank.get(tid, len(sorted_task_ids)) for tid in task_ids)

    return sorted(agents, key=agent_min_rank)


# ============================================================
# BUILD COMPLETE WORKFORCE
# ============================================================


def full_community(project_plan: dict, available_tools: list) -> list[dict]:
    project_plan     = normalize_project_plan(project_plan)
    tool_descriptions = get_tool_descriptions()

    roles_result = roles_generator(project_plan, tool_descriptions)
    role_names   = roles_result["roles"]

    if not role_names:
        raise ValueError("The workforce architect returned no roles for the approved plan.")

    print("\nROLES REQUIRED:")
    for role in role_names:
        print(" -", role)

    agents = []
    for role in role_names:
        print(f"\nGenerating specification for: {role}")
        stack       = agent_stack_generator(role, project_plan, tool_descriptions)
        agent_graph = agent_builder(stack)
        agents.append({"role": role, "stack": stack, "agent": agent_graph})

    return agents


# ============================================================
# ENTRY POINT
# ============================================================


if __name__ == "__main__":
    description = input("\nDescribe the software you want to build: ").strip()
    if not description:
        raise SystemExit("Project description cannot be empty.")

    # Planner handles clarification, planning, revisions, and approval.
    approved_plan = planner_main(description)
    if approved_plan is None:
        print("\nProject planning was cancelled. No workforce was created.")
        raise SystemExit(0)

    project_plan = normalize_project_plan(approved_plan)

    sep = "=" * 70
    print(f"\n{sep}\nAPPROVED PROJECT PLAN PASSED TO WORKFORCE\n{sep}")
    print(format_project_plan(project_plan))

    agents = full_community(project_plan, available_tools)

    # Order agents according to the ProjectPlan task dependency graph.
    agents = order_agents_by_task_dependencies(agents, project_plan)

    print(f"\n{sep}\nWORKFORCE GENERATED ({len(agents)} agents, dependency-ordered)\n{sep}")
    for agent in agents:
        print(f"\nROLE:  {agent['role']}")
        print(f"TASKS: {agent['stack'].get('task_ids', [])}")
        print(f"TOOLS: {agent['stack']['tools']}")
        print(f"INPUT: {agent['stack']['input'][:120]}...")

    for agent in agents:
        print(f"\n{sep}")
        run_evaluation_loop(agent, project_plan, max_attempts=MAX_REPAIR_ATTEMPTS)
        print(f"\n{sep}")
        status = agent.get("final_status", "unknown")
        icon   = "[PASS]" if status == "passed" else "[FAIL]"
        print(f"{icon} {agent['role']} — status: {status.upper()}")
        print(f"Attempts: {agent.get('attempts', 0)}")
        print(sep)
