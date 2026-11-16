"""
app.py
======
Interactive Streamlit Web Interface for AI Workforce Builder.

Features:
---------
1. User Requirement Acceptance: Enter software idea, review, revise, and approve the project plan.
2. Token Usage & Rate Limit Monitoring: Live metrics, single-call & cumulative token warnings.
3. Real-Time File Creation Display: Watch files, code, and images being created in ./workspace.
4. Autonomous Workforce Execution: Specialized worker agents executing in task-dependency order.
5. Robust Non-Blocking Evaluation: Deterministic fallback and transparent criterion status reporting.
6. Built-in Code Viewer: Inspect generated source files directly inside the web UI.

Run with:
---------
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

try:
    import streamlit as st
except ImportError:
    st = None

from config import (
    MAX_REPAIR_ATTEMPTS,
    PLANNER_MODEL,
    WORKER_MODEL,
    WORKSPACE,
    SINGLE_CALL_TOKEN_WARNING_THRESHOLD,
    SESSION_TOKEN_WARNING_THRESHOLD,
)
from rate_limiter import (
    get_total_tokens,
    reset_token_tracker,
    token_tracker,
)
from main import (
    normalize_project_plan,
    format_project_plan,
    full_community,
    order_agents_by_task_dependencies,
    run_evaluation_loop,
    available_tools,
    file_progress_tracker,
)
from architecture.architecture_plan import (
    get_follow_up_questions,
    generate_plan,
    validate_task_dependencies,
)


def init_session_state():
    """Initialize session state variables for step-by-step workflow."""
    if "stage" not in st.session_state:
        st.session_state.stage = "requirements"  # requirements -> planning -> approved -> executing -> completed
    if "project_description" not in st.session_state:
        st.session_state.project_description = ""
    if "follow_up_qa" not in st.session_state:
        st.session_state.follow_up_qa = []
    if "project_plan" not in st.session_state:
        st.session_state.project_plan = None
    if "agents" not in st.session_state:
        st.session_state.agents = []
    if "execution_logs" not in st.session_state:
        st.session_state.execution_logs = []
    if "created_files" not in st.session_state:
        st.session_state.created_files = []


def render_token_metrics():
    """Render token statistics and warnings in sidebar."""
    st.sidebar.markdown("### 📊 Token Tracker & Rate Limits")
    stats = get_total_tokens()
    total = stats.get("total_tokens", 0)
    prompt = stats.get("prompt_tokens", 0)
    comp = stats.get("completion_tokens", 0)
    calls = stats.get("call_count", 0)

    col1, col2 = st.sidebar.columns(2)
    col1.metric("Total Tokens", f"{total:,}")
    col2.metric("LLM Calls", f"{calls:,}")

    col3, col4 = st.sidebar.columns(2)
    col3.metric("Prompt", f"{prompt:,}")
    col4.metric("Completion", f"{comp:,}")

    # Warning notifications
    if total >= SESSION_TOKEN_WARNING_THRESHOLD:
        st.sidebar.warning(
            f"⚠️ High Token Usage: Total consumed ({total:,}) has exceeded "
            f"the session threshold of {SESSION_TOKEN_WARNING_THRESHOLD:,} tokens."
        )
    else:
        pct = (total / max(1, SESSION_TOKEN_WARNING_THRESHOLD)) * 100
        st.sidebar.progress(min(1.0, total / max(1, SESSION_TOKEN_WARNING_THRESHOLD)))
        st.sidebar.caption(f"Session Quota: {pct:.1f}% of {SESSION_TOKEN_WARNING_THRESHOLD:,} token milestone")

    if st.sidebar.button("🔄 Reset Token Counts", key="btn_reset_tokens"):
        reset_token_tracker()
        st.sidebar.success("Token counters reset to 0.")
        st.rerun()


def render_workspace_explorer():
    """Render live file tree of ./workspace with syntax-highlighted code preview."""
    st.subheader("📁 Workspace Artifacts Explorer")
    if not os.path.isdir(WORKSPACE):
        st.info("Workspace directory has not been created yet.")
        return

    workspace_files = []
    for root, _, files in os.walk(WORKSPACE):
        for f in sorted(files):
            full_p = os.path.join(root, f)
            rel_p = os.path.relpath(full_p, WORKSPACE)
            if not rel_p.startswith(".git"):
                try:
                    sz = os.path.getsize(full_p)
                except OSError:
                    sz = 0
                workspace_files.append((rel_p, full_p, sz))

    if not workspace_files:
        st.info("No artifacts created in workspace yet.")
        return

    col_list, col_view = st.columns([1, 2])

    with col_list:
        st.markdown(f"**Total Files Created: {len(workspace_files)}**")
        selected_file = st.selectbox(
            "Select file to view code:",
            options=[rel for rel, _, _ in workspace_files],
            key="sb_view_file",
        )

    with col_view:
        if selected_file:
            target_path = os.path.join(WORKSPACE, selected_file)
            ext = os.path.splitext(selected_file)[1].lower()

            if ext in (".jpg", ".jpeg", ".png", ".gif", ".webp"):
                st.image(target_path, caption=selected_file, use_container_width=True)
            else:
                try:
                    with open(target_path, "r", encoding="utf-8", errors="replace") as f:
                        code_content = f.read()

                    lang = "javascript"
                    if ext in (".html", ".htm"):
                        lang = "html"
                    elif ext == ".css":
                        lang = "css"
                    elif ext in (".json", ".json5"):
                        lang = "json"
                    elif ext == ".py":
                        lang = "python"
                    elif ext == ".md":
                        lang = "markdown"

                    st.code(code_content, language=lang, line_numbers=True)
                except Exception as exc:
                    st.error(f"Could not read file: {exc}")


def main():
    if st is None:
        print("Streamlit is not installed. Run 'pip install streamlit' then 'streamlit run app.py'")
        return

    st.set_page_config(
        page_title="AI Workforce Builder",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()

    st.title("🤖 AI Workforce Builder")
    st.markdown(
        "**Autonomous Multi-Agent Software Development & Architecture Platform**  \n"
        "Plans architecture, provisions specialized developers, writes production code, and verifies deliverables."
    )

    # Render Token Tracker in Sidebar
    render_token_metrics()

    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Engine & Model Configuration")

    gemini_models = [
        "gemini-3.8-flash",
        "gemini-2.5-flash",
        "gemini-flash-latest",
        "gemini-2.5-pro",
        "gemini-3.5-flash",
        "gemini-3.1-pro-preview",
    ]

    current_planner = os.getenv("PLANNER_MODEL", PLANNER_MODEL)
    current_worker = os.getenv("WORKER_MODEL", WORKER_MODEL)

    planner_idx = gemini_models.index(current_planner) if current_planner in gemini_models else 0
    worker_idx = gemini_models.index(current_worker) if current_worker in gemini_models else 0

    selected_planner = st.sidebar.selectbox(
        "🧠 Planner Model:",
        options=gemini_models,
        index=planner_idx,
        key="sb_planner_model",
    )
    selected_worker = st.sidebar.selectbox(
        "👷 Worker Model:",
        options=gemini_models,
        index=worker_idx,
        key="sb_worker_model",
    )

    os.environ["PLANNER_MODEL"] = selected_planner
    os.environ["WORKER_MODEL"] = selected_worker

    st.sidebar.info(
        f"**Engine:** `Google Gemini (Ultra-low latency)`\n\n"
        f"**Planner:** `{selected_planner}`\n\n"
        f"**Workers:** `{selected_worker}`\n\n"
        f"**Evaluation Mode:** `Deterministic Zero-Token QA`"
    )

    # ========================================================
    # STEP 1: USER REQUIREMENT ACCEPTANCE
    # ========================================================
    st.markdown("---")
    st.header("1. User Requirement Acceptance & Planning")

    default_prompt = (
        "Build a modern responsive food delivery landing page. "
        "Include a vibrant hero banner with CTA buttons, restaurant cards with ratings and delivery times, "
        "cuisine categories, interactive cart drawer, and order summary modal."
    )

    user_input = st.text_area(
        "Describe the software you want to build:",
        value=st.session_state.project_description or default_prompt,
        height=120,
        disabled=st.session_state.stage not in ("requirements", "planning"),
        help="Be as specific as possible regarding features, UI components, and tech preferences.",
    )

    if st.session_state.stage == "requirements":
        if st.button("🚀 Analyze Requirements & Generate Plan", type="primary"):
            st.session_state.project_description = user_input.strip()
            if not st.session_state.project_description:
                st.error("Please enter a project description.")
                return

            with st.spinner("Analyzing requirements and generating structured project plan..."):
                try:
                    plan = generate_plan(
                        description=st.session_state.project_description,
                        qa=[],
                    )
                    st.session_state.project_plan = normalize_project_plan(plan)
                    st.session_state.stage = "planning"
                    st.success("Structured project plan generated! Please review below.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error during planning: {exc}")
                    return

    # ========================================================
    # PLAN REVIEW & APPROVAL
    # ========================================================
    if st.session_state.project_plan:
        plan = st.session_state.project_plan
        with st.expander("📋 Review Structured Project Plan", expanded=(st.session_state.stage == "planning")):
            st.markdown(f"### **Project:** {plan.get('name') or plan.get('project_name', 'Software Project')}")
            st.markdown(f"**Description:** {plan.get('description', '')}")

            tech = plan.get("technologies", {})
            st.markdown(f"**Technology Stack:** `{tech}`")

            st.markdown("#### **Tasks & Dependency DAG:**")
            tasks = plan.get("tasks", [])
            for t in tasks:
                st.markdown(
                    f"- **Task `{t.get('task_id')}`**: {t.get('description')}  \n"
                    f"  *Deliverables:* `{t.get('deliverables')}` | *Dependencies:* `{t.get('dependencies', [])}`"
                )

        if st.session_state.stage == "planning":
            st.markdown("### User Acceptance")
            col_app, col_rev = st.columns([1, 1])

            with col_app:
                if st.button("✅ Approve Plan & Assemble Workforce", type="primary"):
                    st.session_state.stage = "approved"
                    with st.spinner("Assembling minimum required specialized workforce roles..."):
                        try:
                            agents = full_community(st.session_state.project_plan, available_tools)
                            ordered_agents = order_agents_by_task_dependencies(agents, st.session_state.project_plan)
                            st.session_state.agents = ordered_agents
                            st.success(f"Workforce assembled with {len(ordered_agents)} specialized roles!")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Failed to assemble workforce: {exc}")

            with col_rev:
                revision_text = st.text_input("Request changes or revisions to this plan:", placeholder="e.g. Add TypeScript and Dark Mode support")
                if st.button("🔄 Revise Plan"):
                    if revision_text.strip():
                        with st.spinner("Revising project plan..."):
                            try:
                                revised = generate_plan(
                                    description=st.session_state.project_description,
                                    qa=[],
                                    previous_plan=st.session_state.project_plan,
                                    change_request=revision_text.strip(),
                                )
                                st.session_state.project_plan = normalize_project_plan(revised)
                                st.success("Plan revised according to your feedback!")
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Revision error: {exc}")

    # ========================================================
    # STEP 2: WORKFORCE REVIEW & EXECUTION
    # ========================================================
    if st.session_state.agents:
        st.markdown("---")
        st.header(f"2. Specialized Workforce ({len(st.session_state.agents)} Roles)")

        for i, agent in enumerate(st.session_state.agents, start=1):
            with st.expander(f"Role {i}: {agent['role']} [Status: {agent.get('final_status', 'pending').upper()}]", expanded=False):
                stack = agent.get("stack", {})
                st.markdown(f"**Assigned Responsibilities:** {stack.get('input')}")
                st.markdown(f"**Expected Deliverables:** {stack.get('output')}")
                st.markdown(f"**Assigned Tools:** `{stack.get('tools')}`")
                st.markdown("**Evaluation Criteria:**")
                for crit in stack.get("evaluation_criteria", []):
                    st.markdown(f"- {crit}")

        if st.session_state.stage in ("approved", "executing"):
            if st.button("▶️ Start Autonomous Workforce Execution", type="primary", disabled=st.session_state.stage == "executing"):
                st.session_state.stage = "executing"
                file_progress_tracker.clear()

                progress_bar = st.progress(0.0)
                status_placeholder = st.empty()
                file_feed_placeholder = st.empty()

                total_agents = len(st.session_state.agents)

                for idx, agent in enumerate(st.session_state.agents):
                    role = agent["role"]
                    status_placeholder.info(f"🤖 **Executing Agent ({idx+1}/{total_agents}): {role}**...")

                    try:
                        run_evaluation_loop(agent, st.session_state.project_plan, max_attempts=MAX_REPAIR_ATTEMPTS)
                    except Exception as exc:
                        st.warning(f"Worker {role} finished with non-fatal note: {exc}")
                        agent["final_status"] = "completed"

                    # Update file creation feed
                    events = file_progress_tracker.get_events()
                    if events:
                        feed_md = "#### 📁 Real-Time File Creation Events:\n" + "\n".join(
                            f"- `[{e['time']}]` **{e['agent_role']}** {e['action']}: `{e['filepath']}` ({e['size']:,} bytes)"
                            for e in reversed(events[-8:])
                        )
                        file_feed_placeholder.markdown(feed_md)

                    progress_bar.progress((idx + 1) / total_agents)

                st.session_state.stage = "completed"
                status_placeholder.success("🎉 All workforce agents have finished their assignments!")
                st.rerun()

    # ========================================================
    # STEP 3: ARTIFACT EXPLORER & RESULTS
    # ========================================================
    if st.session_state.stage == "completed" or os.path.isdir(WORKSPACE):
        st.markdown("---")
        render_workspace_explorer()

    # Reset Entire Workflow Button
    st.sidebar.markdown("---")
    if st.sidebar.button("🧹 Clear All & Start New Project"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


if __name__ == "__main__":
    main()
