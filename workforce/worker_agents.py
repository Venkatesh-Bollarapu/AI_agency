from typing import TypedDict, Annotated
import os
import json

from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.graph.message import add_messages

from pydantic import BaseModel, Field

from tools import tools
from architecture.architecture_plan import main as planner_main

from dotenv import load_dotenv


load_dotenv()


# ============================================================
# CONFIGURATION
# ============================================================

MAX_REPAIR_ATTEMPTS = 3


# ============================================================
# 1. SCHEMAS
# ============================================================


class Role(BaseModel):

    role: str = Field(
        description="Short and specific name of the agent role"
    )

    input: str = Field(
        description="What information or requirements this agent receives"
    )

    output: str = Field(
        description=(
            "The actual work product this agent must produce or modify. "
            "The output must describe the completed artifact, files, code, "
            "configuration, API, tests, or other deliverable."
        )
    )

    tools: list[str] = Field(
        description=(
            "Exact names of tools this agent needs to perform its work. "
            "Use only tools from the available tools list."
        )
    )

    evaluation_criteria: list[str] = Field(
        description=(
            "Specific, observable criteria that must be satisfied for "
            "this agent's work to be considered successful."
        )
    )

    system_prompt: str = Field(
        description=(
            "Complete operational instructions for the agent. "
            "The instructions must be consistent with the selected tools "
            "and evaluation criteria."
        )
    )


class ListRoles(BaseModel):

    roles: list[str] = Field(
        description="List of minimum roles required to accomplish the task"
    )


class CriterionResult(BaseModel):

    criterion: str = Field(
        description=(
            "The EXACT evaluation criterion being checked. "
            "It must match the provided criterion exactly."
        )
    )

    passed: bool = Field(
        description="Whether this criterion is satisfied"
    )

    evidence: str = Field(
        description="Concrete evidence used to evaluate the criterion"
    )

    reason: str = Field(
        description="Explanation of why the criterion passed or failed"
    )

    fix_instruction: str = Field(
        description=(
            "If the criterion failed, provide a concrete instruction "
            "describing what the worker should inspect or repair. "
            "If passed, return an empty string."
        )
    )


class EvaluationResult(BaseModel):

    results: list[CriterionResult] = Field(
        description="Exactly one result for every evaluation criterion"
    )

    overall_passed: bool = Field(
        description=(
            "This field is informational only. The application will "
            "calculate the final pass/fail decision itself."
        )
    )


# ============================================================
# 2. MODELS
# ============================================================


from model_requests import make_chat_model

model = make_chat_model("worker", max_tokens=4096)


agent_model = make_chat_model("worker", max_tokens=4096)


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


# ============================================================
# 4. PROJECT PLAN HELPERS + ROLE GENERATOR
# ============================================================


def normalize_project_plan(project_plan):
    """Accept a Pydantic ProjectPlan or dictionary and return a dict."""
    if hasattr(project_plan, "model_dump"):
        project_plan = project_plan.model_dump()
    if not isinstance(project_plan, dict):
        raise TypeError("The approved project plan must be a dict or Pydantic model.")
    return project_plan


def format_project_plan(project_plan):
    return json.dumps(normalize_project_plan(project_plan), indent=2, ensure_ascii=False, default=str)


def roles_generator(project_plan, available_tools):
    parser = JsonOutputParser(pydantic_object=ListRoles)
    plan_text = format_project_plan(project_plan)

    prompt = PromptTemplate(
        template="""
You are the workforce architect of a software development agency.

Your task is to decide the MINIMUM distinct developer roles required to
complete the APPROVED PROJECT PLAN below.

APPROVED PROJECT PLAN (SOURCE OF TRUTH):
{project_plan}

AVAILABLE TOOLS:
{available_tools}

Rules:
1. Derive responsibilities only from the approved plan.
2. Create only roles that are genuinely necessary.
3. Prefer fewer capable roles over unnecessary specialization.
4. Every role must have a distinct responsibility.
5. Cover the planned tasks and deliverables; do not invent features.
6. Do not use the original user description as an alternative source of requirements.
7. Return role names only, with no explanations.

{format_instructions}
""",
        input_variables=["project_plan", "available_tools"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    chain = prompt | model | parser
    return chain.invoke({
        "project_plan": plan_text,
        "available_tools": json.dumps(available_tools, indent=2)
    })



# 5. AGENT SPECIFICATION GENERATOR
# ============================================================


def agent_stack_generator(role, project_plan, available_tools):
    parser = JsonOutputParser(pydantic_object=Role)
    plan_text = format_project_plan(project_plan)

    prompt = PromptTemplate(
        template="""
You are an expert AI workforce architect designing ONE worker agent.

APPROVED PROJECT PLAN (SOURCE OF TRUTH):
{project_plan}

AGENT ROLE:
{role}

AVAILABLE TOOLS:
{available_tools}

Create a complete, practical specification for this role.

RULES:
1. The agent must perform real work and produce the artifacts required by its responsibility.
2. The input field must describe exactly which parts of the approved plan this agent owns.
3. The output field must describe concrete deliverables, not merely a summary.
4. Do not assign the entire project to every agent.
5. Do not invent features, technologies, requirements, or deliverables absent from the plan.
6. Keep the agent's responsibility distinct from other roles.
7. Select only exact tool names from AVAILABLE TOOLS. Never invent tool names.
8. Every tool required by system_prompt must appear in the tools list.
9. Prefer the minimum tools needed to complete and verify the work.
10. Create specific, observable, independently verifiable evaluation criteria for THIS agent only.
11. Do not include criteria belonging exclusively to another role.
12. The system_prompt must explain the agent's responsibility, assigned work, tools, validation, error handling, and final reporting.
13. Instruct the worker to inspect existing files before modifying them where relevant, verify its work, and never claim an action it did not perform.
14. Describe work in future/required-work language because the worker has not executed yet.
15. Preserve consistency with the approved plan, including its technology stack and deliverables.

{format_instructions}
""",
        input_variables=["project_plan", "role", "available_tools"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    chain = prompt | model | parser
    result = chain.invoke({
        "project_plan": plan_text,
        "role": role,
        "available_tools": json.dumps(available_tools, indent=2)
    })
    return result



# 6. RESOLVE TOOLS
# ============================================================


def resolve_tools(tool_names):

    resolved = []

    for name in tool_names:

        tool = TOOL_REGISTRY.get(name)

        if tool is None:

            print(
                f"[WARNING] Tool '{name}' does not exist."
            )

            continue

        resolved.append(tool)

    return resolved


# ============================================================
# 7. AGENT STATE
# ============================================================


class AgentState(TypedDict):

    messages: Annotated[
        list,
        add_messages
    ]


# ============================================================
# 8. BUILD ACTUAL AGENT
# ============================================================


def agent_builder(agent_stack):

    generated_prompt = agent_stack["system_prompt"]

    worker_rules = """
You are a software developer responsible for actually completing
the assigned task.

IMPORTANT WORKING RULES:

1. Treat the approved project plan included in your task message as the single source of truth.

2. Understand your assigned role and assigned responsibilities before taking action.

3. Use available tools whenever the task requires creating,
   reading, modifying, searching, or inspecting files.

4. Actually perform the requested work.
   Do not merely describe what should be done.

5. Treat the evaluation criteria as your completion checklist.

6. Verify every criterion that can be verified with your tools.

7. Use actual tool results as evidence.

8. Never assume that something passed simply because
   you intended to implement it.

9. Never claim that something was created unless you actually
   created it.

10. Never claim that something was verified unless you actually
    verified it.

11. Inspect important files after modifying them.

12. Keep files, imports, paths, dependencies, and references consistent.

13. If you discover an error, fix it before finishing.

14. Do not create unnecessary functionality.

15. If a tool fails, investigate and retry when possible.

16. If a required capability is unavailable, report the limitation
    instead of pretending the task was completed.

17. Never invent tool results, file contents, test results,
    API responses, or runtime behavior.

18. Do not claim work belonging to another agent.

19. Continue working until the assigned task is actually complete.

20. The evaluation criteria are a completion checklist.
    They are NOT instructions to simply claim that the criteria passed.

21. Before finishing, inspect your work and verify the criteria
    using actual evidence whenever possible.
"""

    system_prompt = (
        generated_prompt
        + "\n\n"
        + worker_rules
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

        worker_model = agent_model


    def call_model(state):

        messages = state["messages"]

        messages_with_system = [
            SystemMessage(
                content=system_prompt
            )
        ] + messages

        response = worker_model.invoke(
            messages_with_system
        )

        print("\n========== MODEL RESPONSE ==========")
        print(response)

        return {
            "messages": [response]
        }


    graph = StateGraph(
        AgentState
    )


    graph.add_node(
        "agent",
        call_model
    )


    if real_tools:

        tool_node = ToolNode(
            real_tools
        )

        graph.add_node(
            "tools",
            tool_node
        )

        graph.add_edge(
            START,
            "agent"
        )

        graph.add_conditional_edges(

            "agent",

            tools_condition,

            {
                "tools": "tools",
                END: END
            }
        )

        graph.add_edge(
            "tools",
            "agent"
        )

    else:

        graph.add_edge(
            START,
            "agent"
        )

        graph.add_edge(
            "agent",
            END
        )


    return graph.compile()


# ============================================================
# 9. WORKSPACE EVIDENCE
# ============================================================


def get_workspace_evidence(max_chars=30000, max_file_chars=5000):
    evidence = []
    total_chars = 0
    ignored_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules", "dist", "build", ".next"}
    allowed_extensions = {
        ".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css", ".json",
        ".md", ".txt", ".yml", ".yaml", ".toml", ".ini", ".sql", ".sh"
    }

    if not os.path.isdir("./workspace"):
        return "[WORKSPACE DIRECTORY DOES NOT EXIST]"

    for root, dirs, files in os.walk("./workspace"):
        dirs[:] = [d for d in dirs if d not in ignored_dirs]
        for filename in sorted(files):
            path = os.path.join(root, filename)
            if os.path.splitext(filename)[1].lower() not in allowed_extensions:
                continue
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as f:
                    content = f.read(max_file_chars)
                block = f"\n===== FILE: {path} =====\n{content}\n"
            except Exception as exc:
                block = f"\n===== FILE: {path} =====\n[Could not read file: {exc}]\n"

            if total_chars + len(block) > max_chars:
                evidence.append("[Evidence truncated: workspace evidence character limit reached.]")
                return "\n".join(evidence)
            evidence.append(block)
            total_chars += len(block)

    return "\n".join(evidence) if evidence else "[NO RELEVANT WORKSPACE FILES FOUND]"



# 10. EVALUATOR
# ============================================================


def evaluate_agent(specification, project_plan):
    stack = specification["stack"]
    criteria = stack.get("evaluation_criteria", [])
    if not criteria:
        print("[WARNING] No evaluation criteria found.")
        return None

    parser = JsonOutputParser(pydantic_object=EvaluationResult)
    prompt = PromptTemplate(
        template="""
You are an independent software quality evaluator.
Evaluate the actual work in the workspace against this agent's responsibilities.

APPROVED PROJECT PLAN (SOURCE OF TRUTH):
{project_plan}

AGENT ROLE:
{role}

AGENT ASSIGNED INPUT:
{assigned_input}

EXPECTED OUTPUT:
{output}

EVALUATION CRITERIA (return exactly one result for each, copying each criterion exactly):
{criteria}

ACTUAL WORKSPACE EVIDENCE:
{workspace_evidence}

Rules:
1. Evaluate every criterion individually and return exactly one result per criterion.
2. Copy each criterion exactly; do not rewrite it.
3. Judge only concrete workspace evidence, not worker claims.
4. If evidence is missing or insufficient, mark the criterion failed.
5. Never invent files, code, test results, runtime behavior, or API responses.
6. For failed criteria, provide a concrete fix_instruction. For passed criteria, use an empty fix_instruction.
7. Evaluate only this agent's responsibilities.
8. overall_passed is informational; the application calculates the final decision.

{format_instructions}
""",
        input_variables=["project_plan", "role", "assigned_input", "output", "criteria", "workspace_evidence"],
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )
    chain = prompt | model | parser
    return chain.invoke({
        "project_plan": format_project_plan(project_plan),
        "role": specification["role"],
        "assigned_input": stack["input"],
        "output": stack["output"],
        "criteria": json.dumps(criteria, indent=2),
        "workspace_evidence": get_workspace_evidence()
    })



# 11. DETERMINISTIC EVALUATION VALIDATION
# ============================================================


def validate_evaluation(evaluation, expected_criteria):
    if evaluation is None:
        return {"passed": False, "reason": "Evaluator returned no result.", "failed_results": []}

    results = evaluation.results
    if len(results) != len(expected_criteria):
        return {
            "passed": False,
            "reason": f"Expected {len(expected_criteria)} results but evaluator returned {len(results)}.",
            "failed_results": []
        }

    returned = [result.criterion for result in results]
    if len(returned) != len(set(returned)):
        return {"passed": False, "reason": "Evaluator returned duplicate criteria.", "failed_results": []}

    expected_set = set(expected_criteria)
    returned_set = set(returned)
    missing = expected_set - returned_set
    extra = returned_set - expected_set
    if missing or extra:
        return {
            "passed": False,
            "reason": f"Criteria mismatch. Missing: {sorted(missing)}; unexpected: {sorted(extra)}",
            "failed_results": []
        }

    failed_results = [result for result in results if not result.passed]
    if failed_results:
        return {"passed": False, "reason": "One or more evaluation criteria failed.", "failed_results": failed_results}
    return {"passed": True, "reason": "All evaluation criteria passed.", "failed_results": []}



# 12. BUILD REPAIR FEEDBACK
# ============================================================


def build_repair_feedback(agent, project_plan, validation, attempt):
    feedback = [
        f"""REPAIR ATTEMPT {attempt}

The previous implementation did not satisfy all required criteria.
Repair YOUR existing implementation; do not restart the project.
Inspect the workspace first, preserve working functionality, and change only what is necessary.

APPROVED PROJECT PLAN (SOURCE OF TRUTH):
{format_project_plan(project_plan)}

YOUR ROLE:
{agent['role']}

YOUR ASSIGNED INPUT:
{agent['stack']['input']}

YOUR EXPECTED OUTPUT:
{agent['stack']['output']}

FAILED CRITERIA:
"""
    ]

    for index, result in enumerate(validation.get("failed_results", []), start=1):
        feedback.append(
            f"""
--- FAILURE {index} ---
CRITERION: {result.criterion}
EVIDENCE: {result.evidence}
REASON: {result.reason}
REPAIR DIRECTION: {result.fix_instruction}
"""
        )

    feedback.append("""
REPAIR INSTRUCTIONS:
1. Inspect the current workspace before changing anything.
2. Identify the actual cause of each failure.
3. Repair the existing implementation using your tools.
4. Do not remove functionality that already works.
5. Inspect modified files and verify the failed criteria again.
6. Stay within your assigned responsibilities and the approved plan.
7. Never claim a repair succeeded unless you performed and verified it.
""")
    return "\n".join(feedback)



# 13. RUN WORKER
# ============================================================


def run_worker(
    agent,
    message
):

    print(
        "\n========== WORKER EXECUTION =========="
    )


    result = agent["agent"].invoke({

        "messages": [

            HumanMessage(
                content=message
            )

        ]
    })


    agent["result"] = result


    return result


# ============================================================
# 14. COMPLETE EVALUATION + REPAIR LOOP
# ============================================================


def build_initial_worker_message(agent, project_plan):
    stack = agent["stack"]
    return f"""You are beginning your assigned work.

APPROVED PROJECT PLAN (SOURCE OF TRUTH):
{format_project_plan(project_plan)}

YOUR ROLE:
{agent['role']}

YOUR ASSIGNED RESPONSIBILITIES:
{stack['input']}

EXPECTED OUTPUT:
{stack['output']}

YOUR EVALUATION CRITERIA:
{json.dumps(stack.get('evaluation_criteria', []), indent=2)}

Complete only your assigned responsibilities. Follow the approved technology stack,
features, tasks, dependencies, and deliverables. Inspect the workspace before making
changes, create or modify the actual required artifacts, and verify your work with
your available tools. Do not invent requirements or claim unperformed work.
"""


def run_evaluation_loop(agent, project_plan, max_attempts=MAX_REPAIR_ATTEMPTS):
    project_plan = normalize_project_plan(project_plan)
    print("\n" + "=" * 70)
    print(f"STARTING WORKER LOOP: {agent['role']}")
    print("=" * 70)

    run_worker(agent, build_initial_worker_message(agent, project_plan))

    for attempt in range(1, max_attempts + 1):
        print("\n" + "=" * 70)
        print(f"EVALUATION ATTEMPT {attempt}/{max_attempts}")
        print("=" * 70)

        evaluation = evaluate_agent(agent, project_plan)
        agent["evaluation"] = evaluation
        validation = validate_evaluation(evaluation, agent["stack"].get("evaluation_criteria", []))
        agent["validation"] = validation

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
            agent["attempts"] = attempt
            return agent

        print("\n[FAIL] Agent did not pass evaluation.")
        if attempt >= max_attempts:
            print("Maximum repair attempts reached.")
            agent["final_status"] = "failed"
            agent["attempts"] = attempt
            return agent

        repair_feedback = build_repair_feedback(agent, project_plan, validation, attempt + 1)
        agent["repair_feedback"] = repair_feedback
        print("\n========== REPAIR WORKER ==========")
        run_worker(agent, repair_feedback)

    agent["final_status"] = "failed"
    agent["attempts"] = max_attempts
    return agent



# 15. BUILD COMPLETE WORKFORCE
# ============================================================


def full_community(project_plan, available_tools):
    project_plan = normalize_project_plan(project_plan)
    tool_descriptions = get_tool_descriptions()

    roles_result = roles_generator(project_plan, tool_descriptions)
    role_names = roles_result["roles"]

    if not role_names:
        raise ValueError("The workforce architect returned no roles for the approved plan.")

    print("\nROLES REQUIRED:")
    for role in role_names:
        print(" -", role)

    agents = []
    for role in role_names:
        print(f"\nGenerating specification for: {role}")
        stack = agent_stack_generator(role, project_plan, tool_descriptions)
        agent_graph = agent_builder(stack)
        agents.append({"role": role, "stack": stack, "agent": agent_graph})

    return agents



# 16. RUN PLANNER, GET APPROVAL, THEN BUILD WORKFORCE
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

    # Convert once; from this point onward the approved plan is the source of truth.
    project_plan = normalize_project_plan(approved_plan)

    print("\n" + "=" * 70)
    print("APPROVED PROJECT PLAN PASSED TO WORKFORCE")
    print("=" * 70)
    print(format_project_plan(project_plan))

    agents = full_community(project_plan, available_tools)

    print("\n" + "=" * 70)
    print("WORKFORCE GENERATED")
    print("=" * 70)

    for agent in agents:
        print("\n" + "=" * 70)
        print("ROLE:", agent["role"])
        print("TOOLS:", agent["stack"]["tools"])
        print("ASSIGNED INPUT:", agent["stack"]["input"])
        print("EXPECTED OUTPUT:", agent["stack"]["output"])
        print("EVALUATION CRITERIA:")
        for criterion in agent["stack"]["evaluation_criteria"]:
            print(" -", criterion)

        run_evaluation_loop(agent, project_plan, max_attempts=MAX_REPAIR_ATTEMPTS)

        print("\n" + "=" * 70)
        if agent.get("final_status") == "passed":
            print(f"[PASS] {agent['role']} completed its assigned work.")
        else:
            print(f"[FAIL] {agent['role']} could not pass evaluation.")
        print("Attempts:", agent.get("attempts", 0))
        print("=" * 70)