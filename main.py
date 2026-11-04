from typing import TypedDict, Annotated
import os
import json

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
)

from langgraph.graph import (
    StateGraph,
    START,
    END,
)

from langgraph.prebuilt import (
    ToolNode,
    tools_condition,
)

from langgraph.graph.message import add_messages

from tools import tools

from schemas import ListRoles,Role,EvaluationResult,CriterionResult

from config import (
    WORKSPACE,
    MAX_WORKER_STEPS,
    MAX_REPAIR_ATTEMPTS,
    MAX_EVIDENCE_FILE_SIZE
)


# ============================================================
# 2. MODELS
# ============================================================

model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=4096,
)


agent_model = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    max_tokens=4096,
)


# ============================================================
# 3. TOOL REGISTRY
# ============================================================

available_tools = tools


TOOL_REGISTRY = {
    tool.name: tool
    for tool in available_tools
}


def get_tool_descriptions():

    return [
        {
            "name": tool.name,
            "description": tool.description,
        }
        for tool in available_tools
    ]


def resolve_tools(tool_names):

    resolved = []

    for name in tool_names:

        tool = TOOL_REGISTRY.get(name)

        if tool is None:

            print(
                f"[WARNING] Generated tool "
                f"'{name}' does not exist."
            )

            continue

        resolved.append(tool)

    return resolved


# ============================================================
# 4. ROLE GENERATOR
# ============================================================

def roles_generator(
    query,
    available_tools
):

    parser = JsonOutputParser(
        pydantic_object=ListRoles
    )

    prompt = PromptTemplate(

        template="""
You are the CEO/Project Architect of a software
development agency.

Your job is to decide the MINIMUM developer roles
required to accomplish the user's requirement.

USER REQUIREMENT:
{query}

AVAILABLE TOOLS:
{available_tools}

Rules:

1. Create only genuinely necessary roles.
2. Prefer one capable agent when one agent can do the work.
3. Every role must have a clearly different responsibility.
4. Do not create roles merely because they sound useful.
5. Use practical software-development roles.
6. Return only the required role names.

Examples of possible roles:

- Software Developer
- Frontend Developer
- Backend Developer
- Database Developer
- DevOps Engineer
- Tester
- Researcher
- Code Reviewer

Do NOT automatically create all of them.

{format_instructions}
""",

        input_variables=[
            "query",
            "available_tools"
        ],

        partial_variables={
            "format_instructions":
                parser.get_format_instructions()
        }
    )

    chain = prompt | model | parser

    result = chain.invoke(
        {
            "query": query,
            "available_tools": get_tool_descriptions(),
        }
    )

    # JsonOutputParser returns a dict.
    if not isinstance(result, dict):

        raise ValueError(
            "Role generator returned an unexpected "
            f"type: {type(result)}"
        )

    roles = result.get("roles")

    if not isinstance(roles, list):

        raise ValueError(
            "Role generator did not return "
            "a valid 'roles' list."
        )

    if not roles:

        raise ValueError(
            "Role generator returned an empty "
            "role list."
        )

    return roles


# ============================================================
# 5. AGENT SPECIFICATION GENERATOR
# ============================================================

def agent_stack_generator(
    role,
    query,
    available_tools
):

    parser = JsonOutputParser(
        pydantic_object=Role
    )

    prompt = PromptTemplate(

        template="""
You are an expert AI workforce architect.

Design ONE reliable software worker agent.

USER REQUIREMENT:
{query}

AGENT ROLE:
{role}

AVAILABLE TOOLS:
{available_tools}

Create a complete agent specification.

IMPORTANT RULES:

1. The agent must actually DO the assigned work.

2. The output field must describe the concrete
   deliverable the agent must produce.

3. Do not claim that the work has already been completed.
   This specification is created BEFORE execution.

4. Use only exact tool names from AVAILABLE TOOLS.

5. Do not invent tools.

6. Select only tools genuinely required.

7. The system_prompt must be consistent with
   the selected tools.

8. The system_prompt must tell the worker:
   - what it is responsible for
   - what work it must perform
   - which tools to use
   - how to verify its work
   - how to handle failures
   - what it must deliver
   - what it must not falsely claim

9. The evaluation_criteria must be specific,
   observable and testable.

10. Each evaluation criterion must describe
    something that should be TRUE after execution.

11. Avoid vague criteria such as:
    "The code is good."
    "The website looks professional."
    "The implementation is high quality."

12. Prefer concrete criteria such as:
    "The required HTML file exists."
    "The API endpoint exists."
    "The required field exists in the database schema."
    "The build command completes successfully."

13. Criteria must belong to THIS agent's responsibility.

14. Do not create criteria for another agent's work.

15. The output describes REQUIRED work,
    not completed work.

BAD OUTPUT:

"The implementation includes index.html
and style.css and is fully functional."

GOOD OUTPUT:

"The agent must create the required homepage
implementation and verify the generated files."

16. The worker must use evaluation_criteria
    as its completion checklist.

17. The worker should verify applicable criteria
    using available tools before finishing.

18. Do not create unnecessary functionality.

{format_instructions}
""",

        input_variables=[
            "query",
            "role",
            "available_tools"
        ],

        partial_variables={
            "format_instructions":
                parser.get_format_instructions()
        }
    )

    chain = prompt | model | parser

    result = chain.invoke(
        {
            "query": query,
            "role": role,
            "available_tools": available_tools,
        }
    )

    # JsonOutputParser returns a dict.
    if not isinstance(result, dict):

        raise ValueError(
            "Agent specification generator "
            "returned an unexpected type: "
            f"{type(result)}"
        )

    required_fields = [
        "role",
        "input",
        "output",
        "tools",
        "evaluation_criteria",
        "system_prompt",
    ]

    missing = [
        field
        for field in required_fields
        if field not in result
    ]

    if missing:

        raise ValueError(
            "Agent specification is missing fields: "
            f"{missing}"
        )

    return result


# ============================================================
# 6. WORKER STATE
# ============================================================

class AgentState(TypedDict):

    messages: Annotated[
        list,
        add_messages
    ]

    steps: int

    stopped_by_limit: bool


# ============================================================
# 7. WORKER RULES
# ============================================================

WORKER_RULES = """
You are a software-development worker.

Your job is to actually complete the assigned task.

Rules:

1. Understand the requirement and your assigned role.

2. Use tools to actually perform the work.

3. Treat the evaluation criteria as your completion checklist.

4. Never claim that something exists unless you actually created
   or verified it.

5. Never invent tool results, files, tests, API responses,
   or runtime behavior.

6. Keep files, imports, paths, dependencies and references consistent.

7. If a tool fails, investigate and fix the problem when possible.

8. Verify the important evaluation criteria using actual evidence
   before finishing.

9. Do not repeatedly inspect or rewrite things that are already correct.

10. Do not perform unnecessary work.

11. Once the required work and necessary verification are complete,
    stop calling tools.

12. Your final response must describe only work that was actually done
    and verification that was actually performed.
"""


# ============================================================
# 8. AGENT BUILDER
# ============================================================

def agent_builder(agent_stack):

    generated_prompt = agent_stack[
        "system_prompt"
    ]

    system_prompt = (
        generated_prompt
        + "\n\n"
        + WORKER_RULES
    )

    tool_names = agent_stack.get(
        "tools",
        []
    )

    real_tools = resolve_tools(
        tool_names
    )

    if real_tools:

        worker_model = agent_model.bind_tools(
            real_tools
        )

    else:

        print(
            "[WARNING] This agent has no valid tools."
        )

        worker_model = agent_model

    # --------------------------------------------------------
    # MODEL NODE
    # --------------------------------------------------------

    def call_model(
        state: AgentState
    ):

        current_steps = state.get(
            "steps",
            0
        )

        # Hard safety stop.
        # Prevents endless:
        #
        # agent -> tool -> agent -> tool
        #

        if current_steps >= MAX_WORKER_STEPS:

            print(
                "\n[WORKER] Maximum worker step limit reached."
            )

            return {
                "messages": [
                    AIMessage(
                        content=(
                            "Worker safety limit reached. "
                            "Stopping tool execution so the "
                            "evaluator can inspect the current work."
                        )
                    )
                ],
                "steps": current_steps,
                "stopped_by_limit": True,
            }

        messages = state.get(
            "messages",
            []
        )

        messages_with_system = [
            SystemMessage(
                content=system_prompt
            )
        ] + messages

        response = worker_model.invoke(
            messages_with_system
        )

        return {
            "messages": [
                response
            ],
            "steps": current_steps + 1,
            "stopped_by_limit": False,
        }

    # --------------------------------------------------------
    # GRAPH
    # --------------------------------------------------------

    graph = StateGraph(
        AgentState
    )

    graph.add_node(
        "agent",
        call_model
    )

    graph.add_edge(
        START,
        "agent"
    )

    if real_tools:

        graph.add_node(
            "tools",
            ToolNode(real_tools)
        )

        graph.add_conditional_edges(
            "agent",
            tools_condition,
            {
                "tools": "tools",
                END: END,
            }
        )

        graph.add_edge(
            "tools",
            "agent"
        )

    else:

        graph.add_edge(
            "agent",
            END
        )

    return graph.compile()


# ============================================================
# 9. WORKSPACE EVIDENCE
# ============================================================

IGNORED_DIRECTORIES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    "node_modules",
    "dist",
    "build",
    ".next",
    ".cache",
}


def get_workspace_evidence():

    evidence = []

    if not os.path.exists(
        WORKSPACE
    ):

        return "[WORKSPACE DOES NOT EXIST]"

    for root, dirs, files in os.walk(
        WORKSPACE
    ):

        # Prevent huge irrelevant directories
        # from entering the evaluator prompt.
        dirs[:] = [
            directory
            for directory in dirs
            if directory not in IGNORED_DIRECTORIES
        ]

        for filename in files:

            path = os.path.join(
                root,
                filename
            )

            evidence.append(
                f"\n===== FILE: {path} ====="
            )

            try:

                file_size = os.path.getsize(
                    path
                )

                if (
                    file_size
                    > MAX_EVIDENCE_FILE_SIZE
                ):

                    evidence.append(
                        "[FILE SKIPPED: too large]"
                    )

                    continue

                with open(
                    path,
                    "r",
                    encoding="utf-8",
                    errors="replace"
                ) as file:

                    content = file.read()

                evidence.append(
                    content
                )

            except Exception as e:

                evidence.append(
                    f"[Could not read file: {e}]"
                )

    if not evidence:

        return "[WORKSPACE IS EMPTY]"

    return "\n".join(
        evidence
    )


# ============================================================
# 10. EVALUATOR
# ============================================================

def evaluate_agent(
    specification,
    query
):

    stack = specification[
        "stack"
    ]

    criteria = stack.get(
        "evaluation_criteria",
        []
    )

    if not criteria:

        print(
            "[WARNING] Agent has no evaluation criteria."
        )

        return None

    parser = JsonOutputParser(
        pydantic_object=EvaluationResult
    )

    prompt = PromptTemplate(

        template="""
You are an independent software evaluator.

You are NOT the worker.

Your job is to determine whether the actual work
satisfies the worker's evaluation criteria.

ORIGINAL REQUIREMENT:
{query}

AGENT ROLE:
{role}

EXPECTED OUTPUT:
{output}

EVALUATION CRITERIA:
{criteria}

ACTUAL WORKSPACE EVIDENCE:
{workspace_evidence}

Rules:

1. Evaluate EVERY criterion.

2. Return exactly one result for every criterion.

3. Use actual workspace evidence.

4. Do not trust the worker's claims as proof.

5. If concrete evidence proves a criterion is satisfied,
   mark it passed.

6. If evidence shows it is not satisfied,
   mark it failed.

7. If there is insufficient evidence,
   mark it failed.

8. Never invent evidence.

9. The evidence field must contain concrete evidence.

10. The reason field must explain the decision.

11. If a criterion fails, provide a practical
    fix_instruction for the worker.

12. overall_passed is true ONLY when every criterion passes.

{format_instructions}
""",

        input_variables=[
            "query",
            "role",
            "output",
            "criteria",
            "workspace_evidence"
        ],

        partial_variables={
            "format_instructions":
                parser.get_format_instructions()
        }
    )

    chain = prompt | model | parser

    result = chain.invoke(
        {
            "query": query,
            "role": specification["role"],
            "output": stack["output"],
            "criteria": json.dumps(
                criteria,
                indent=2
            ),
            "workspace_evidence":
                get_workspace_evidence(),
        }
    )

    # JsonOutputParser returns dict.
    if not isinstance(result, dict):

        raise ValueError(
            "Evaluator returned an unexpected "
            f"type: {type(result)}"
        )

    if "results" not in result:

        raise ValueError(
            "Evaluator response does not contain "
            "'results'."
        )

    return result


# ============================================================
# 11. VALIDATE EVALUATION
# ============================================================

def validate_evaluation(
    agent,
    evaluation
):

    if not evaluation:

        return False

    expected = set(
        agent["stack"][
            "evaluation_criteria"
        ]
    )

    actual_results = evaluation.get(
        "results",
        []
    )

    if not isinstance(
        actual_results,
        list
    ):

        print(
            "[VALIDATION] Evaluator results "
            "is not a list."
        )

        return False

    actual = {
        item.get("criterion")
        for item in actual_results
        if isinstance(item, dict)
    }

    # Make sure evaluator checked exactly
    # the criteria generated for this agent.
    if actual != expected:

        print(
            "[VALIDATION] Evaluator criteria "
            "do not exactly match the generated criteria."
        )

        print(
            "Expected:",
            expected
        )

        print(
            "Actual:",
            actual
        )

        return False

    # Controller, not the LLM, decides success.
    all_passed = all(
        item.get("passed") is True
        for item in actual_results
    )

    return all_passed


# ============================================================
# 12. BUILD REPAIR FEEDBACK
# ============================================================

def build_repair_feedback(
    agent,
    evaluation,
    query
):

    failed_results = [
        item
        for item in evaluation.get(
            "results",
            []
        )
        if not item.get("passed", False)
    ]

    lines = [

        "Your previous implementation was evaluated.",

        "Some evaluation criteria failed.",

        "",

        "Original requirement:",

        query,

        "",

        "Your role:",

        agent["role"],

        "",

        "Fix the failed criteria below.",

    ]

    for index, result in enumerate(
        failed_results,
        start=1
    ):

        lines.extend(
            [

                "",

                f"FAILED CRITERION {index}:",

                result.get(
                    "criterion",
                    ""
                ),

                "",

                "Evidence:",

                result.get(
                    "evidence",
                    ""
                ),

                "",

                "Reason:",

                result.get(
                    "reason",
                    ""
                ),

                "",

                "Fix instruction:",

                result.get(
                    "fix_instruction",
                    ""
                ),

            ]
        )

    lines.extend(
        [

            "",

            "Use the available tools to make the fixes.",

            "Do not merely describe the fix.",

            "After fixing the work, verify the affected criteria.",

            "Do not claim success without actual evidence.",
        ]
    )

    return "\n".join(
        lines
    )


# ============================================================
# 13. RUN WORKER
# ============================================================

def run_worker(
    agent,
    message
):

    print(
        "\n========== WORKER EXECUTION =========="
    )

    result = agent["agent"].invoke(
        {
            "messages": [
                HumanMessage(
                    content=message
                )
            ],
            "steps": 0,
            "stopped_by_limit": False,
        },
        config={"recursion_limit": 50}
    )

    agent["result"] = result

    if result.get(
        "stopped_by_limit",
        False
    ):

        print(
            "[WORKER] Safety limit reached."
        )

    return result


# ============================================================
# 14. EVALUATION + REPAIR LOOP
# ============================================================

def run_evaluation_loop(
    agent,
    query
):

    # --------------------------------------------------------
    # INITIAL IMPLEMENTATION
    # --------------------------------------------------------

    run_worker(
        agent,
        query
    )

    # --------------------------------------------------------
    # EVALUATE / REPAIR
    # --------------------------------------------------------

    for attempt in range(
        1,
        MAX_REPAIR_ATTEMPTS + 1
    ):

        print(
            f"\n========== "
            f"EVALUATION ATTEMPT {attempt} "
            f"=========="
        )

        evaluation = evaluate_agent(
            agent,
            query
        )

        agent["evaluation"] = evaluation

        if evaluation is None:

            print(
                "[EVALUATION] No evaluation returned."
            )

            if attempt == MAX_REPAIR_ATTEMPTS:

                agent["final_status"] = "failed"
                agent["attempts"] = attempt

                return None

            continue

        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        for result in evaluation.get(
            "results",
            []
        ):

            status = (
                "PASS"
                if result.get("passed")
                else "FAIL"
            )

            print(
                f"\n[{status}] "
                f"{result.get('criterion')}"
            )

            print(
                "Evidence:",
                result.get("evidence")
            )

            print(
                "Reason:",
                result.get("reason")
            )

        # ----------------------------------------------------
        # CHECK SUCCESS
        # ----------------------------------------------------

        passed = validate_evaluation(
            agent,
            evaluation
        )

        if passed:

            agent["final_status"] = "passed"
            agent["attempts"] = attempt

            print(
                "\n========== WORKER PASSED =========="
            )

            return evaluation

        # ----------------------------------------------------
        # LAST ATTEMPT
        # ----------------------------------------------------

        if attempt == MAX_REPAIR_ATTEMPTS:

            agent["final_status"] = "failed"
            agent["attempts"] = attempt

            print(
                "\n========== WORKER FAILED =========="
            )

            return evaluation

        # ----------------------------------------------------
        # REPAIR
        # ----------------------------------------------------

        repair_feedback = build_repair_feedback(
            agent,
            evaluation,
            query
        )

        agent["repair_feedback"] = (
            repair_feedback
        )

        print(
            "\n========== REPAIR =========="
        )

        print(
            repair_feedback
        )

        run_worker(
            agent,
            repair_feedback
        )

    agent["final_status"] = "failed"
    agent["attempts"] = MAX_REPAIR_ATTEMPTS

    return agent.get(
        "evaluation"
    )


# ============================================================
# 15. BUILD COMPLETE WORKFORCE
# ============================================================

def full_community(
    query,
    available_tools
):

    print(
        "\n========== ROLE GENERATION =========="
    )

    role_names = roles_generator(
        query,
        available_tools
    )

    print(
        "\nROLES REQUIRED:"
    )

    for role in role_names:

        print(
            " -",
            role
        )

    agents = []

    for role in role_names:

        print(
            f"\n========== "
            f"GENERATING SPECIFICATION: {role} "
            f"=========="
        )

        stack = agent_stack_generator(
            role,
            query,
            get_tool_descriptions()
        )

        print(
            "\nGenerated specification:"
        )

        print(
            json.dumps(
                stack,
                indent=2
            )
        )

        agent = agent_builder(
            stack
        )

        specification = {

            "role": role,

            "stack": stack,

            "agent": agent,
        }

        agents.append(
            specification
        )

    return agents


# ============================================================
# 16. MAIN
# ============================================================

if __name__ == "__main__":

    query = input(
        "\nEnter client requirement: "
    ).strip()

    if not query:

        print(
            "Requirement cannot be empty."
        )

        raise SystemExit(1)

    # --------------------------------------------------------
    # CREATE WORKFORCE
    # --------------------------------------------------------

    agents = full_community(
        query,
        available_tools
    )

    print(
        "\n==================================="
    )

    print(
        "WORKFORCE GENERATED"
    )

    print(
        "==================================="
    )

    # --------------------------------------------------------
    # DISPLAY WORKFORCE
    # --------------------------------------------------------

    for index, agent in enumerate(
        agents,
        start=1
    ):

        stack = agent["stack"]

        print(
            f"\nAGENT {index}"
        )

        print(
            "ROLE:",
            agent["role"]
        )

        print(
            "TOOLS:",
            stack["tools"]
        )

        print(
            "OUTPUT:",
            stack["output"]
        )

        print(
            "EVALUATION CRITERIA:"
        )

        for criterion in stack[
            "evaluation_criteria"
        ]:

            print(
                " -",
                criterion
            )

    # --------------------------------------------------------
    # RUN WORKFORCE
    # --------------------------------------------------------

    for agent in agents:

        run_evaluation_loop(
            agent,
            query
        )

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    print(
        "\n==================================="
    )

    print(
        "FINAL RESULTS"
    )

    print(
        "==================================="
    )

    for agent in agents:

        print(
            f"\nROLE: {agent['role']}"
        )

        print(
            "STATUS:",
            agent.get(
                "final_status",
                "unknown"
            )
        )

        print(
            "ATTEMPTS:",
            agent.get(
                "attempts",
                0
            )
        )