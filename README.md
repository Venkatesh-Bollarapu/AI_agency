# 🤖 AI Workforce Builder

### Building an AI-powered software development workforce using specialized AI agents.

AI Workforce Builder is an ongoing project that explores the idea of automating software development through a team of specialized AI agents.

Instead of relying on a single AI agent to handle an entire software development task, the system is designed around specialized workers with distinct responsibilities, assigned tools, expected deliverables and evaluation criteria.

The goal is to develop a system where AI agents can understand project requirements, plan development tasks, organize a suitable workforce, execute assigned work and validate the generated artifacts.

**Project Status:** 🚧 Currently Under Development

---

## Run the dashboard (web UI)

Requirements: the Python venv below, Node.js 20+ (for building the dashboard once), and for
FreeLLMAPI the desktop app must be running.

```powershell
# one-time: build the dashboard
cd dashboard
npm install
npm run build
cd ..

# start the server (opens http://127.0.0.1:8765)
.\venv\Scripts\python.exe dashboard_server.py
```

Or double-click `start_dashboard.bat` (it builds the dashboard on first use).

Frontend development with hot reload: run `dashboard_server.py`, then `npm run dev` in
`dashboard/` (Vite proxies `/api` to port 8765). Tests: `npm test` in `dashboard/`.

### How the live updates work

1. `events.py` - backend modules call `emit(...)` at real moments (LLM request started/answered,
   model rate limited, provider wait "attempt N of M", agent started, tool call, command exit code,
   test step result, repair round, step limit reached, final status). With `AWB_EVENTS=1` each
   event is printed as one `@@AWB_EVENT@@ {json}` line; in plain CLI mode nothing changes.
2. `dashboard_server.py` starts `main.py` for each run, parses those lines, numbers them
   (`event_id`), saves them to `runs/<run_id>/events.jsonl`, and streams them over Server-Sent
   Events. A file watcher diffs the workspace every second and emits real `file_created` /
   `file_modified` / `file_deleted` events. Questions and plan approval arrive as
   `input_required` events and are answered through `POST /api/runs/<id>/input`.
3. The React dashboard (`dashboard/`) replays all events on load and reconnects with
   `?after=<last event_id>`, so refreshes and network drops lose nothing and never duplicate.
   Heartbeats are a separate SSE event and only drive the connection indicator.

Safeguards: completion repair rounds are capped (`MAX_COMPLETION_ROUNDS`, default 6), final
delivery rounds are capped (`MAX_DELIVERY_ROUNDS`, default 3), workers have a step limit
(`MAX_WORKER_STEPS`), and provider waits have a retry limit. Hitting any limit ends the run as
**Blocked** with the reason; nothing is reported as completed unless verification passed.

API: `GET /api/runs`, `POST /api/runs {description, clear_workspace}`, `GET /api/runs/<id>`,
`GET /api/runs/<id>/events` (SSE, or `?format=json`), `POST /api/runs/<id>/input|message|cancel`,
`GET /api/files`, `GET /api/files/content?path=`, `GET /api/files/raw?path=&download=1`,
`GET /api/download` (ZIP), `POST /api/workspace/clear`.

## Run the CLI

Extract the ZIP into its own folder. Setup and the CLI workflow were verified
with Python 3.12. Use your existing Groq API key.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
read -rsp 'Groq API key: ' GROQ_API_KEY
echo
export GROQ_API_KEY
python main.py
```

On Windows (PowerShell):

```powershell
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe main.py
```

A `.env` file next to `main.py` can also supply `GROQ_API_KEY`.

### Rate limits / failover

Every LLM call goes through `model_requests.make_chat_model`, which rotates
across several Groq models (each has its own quota) and, optionally, a
FreeLLMAPI proxy. On a 429 the next model is used immediately; the run only
waits when every model is cooling down. To add FreeLLMAPI, set in `.env`:

```
FREELLMAPI_API_KEY=freellmapi-...
FREELLMAPI_BASE_URL=http://127.0.0.1:31415/v1   # desktop app; Docker default is :3001
FREELLMAPI_MODEL=gpt-oss-120b,kilo-auto,free-router,auto
LLM_PROVIDER_ORDER=freellmapi,groq
```

Each `FREELLMAPI_MODEL` entry is tried in order, then Groq. The FreeLLMAPI
desktop app must be open for its models to be used; if it is closed the
project falls back to Groq automatically. Replies that are cut off or wrap
their JSON in extra text are retried on another model or cleaned up.
The planner uses GPT-OSS 120B. Workforce and evaluation calls use GPT-OSS 20B.
Generated files go into this copy's `workspace/` directory.
Temporary rate limits are retried. When a worker request exceeds Groq's size
limit, the worker retries with less tool history. Groq account quotas apply.

## 🎯 Vision

The long-term vision is to build an AI-powered software development workforce capable of handling software projects through coordinated AI agents.

The intended workflow is:

1. Understand the user's software requirements.
2. Generate a structured project plan.
3. Break the project into smaller development tasks.
4. Identify the minimum specialized developer roles required.
5. Dynamically create and configure AI workers.
6. Execute tasks using assigned tools.
7. Evaluate generated artifacts against predefined criteria.
8. Repair incomplete or incorrect implementations.

---

## 🏗️ Architecture

The project explores an architecture consisting of the following components:

### 1. Project Planning Agent

An LLM-powered planning module that converts user requirements into structured software development plans.

Implemented capabilities:

- Identifies important requirement ambiguities.
- Generates relevant follow-up questions.
- Produces structured project plans.
- Decomposes projects into individual tasks.
- Identifies task dependencies.
- Validates task IDs and dependency relationships.
- Supports project plan revisions and version restoration.

Project plans are structured and validated using Pydantic models.

### 2. Workforce Role Selection

A role-selection component that analyzes the approved project plan and identifies the minimum developer roles required.

The objective is to avoid unnecessary specialization while ensuring that all planned development tasks are covered.

### 3. Dynamic Worker Specification

Each selected role receives an independently generated specification containing:

- Assigned responsibilities and inputs.
- Expected deliverables.
- Required tools.
- Evaluation criteria.

Pydantic validation ensures that worker specifications contain the required fields and reference available tools.

### 4. Tool-Enabled AI Workers

Workers are constructed using LangGraph and LangChain.

Each worker receives a role-specific system prompt and only the tools assigned to that role.

Available tool categories include:

- File and directory operations.
- Web search.
- Calculator operations.
- Development and testing command execution.

LangGraph's `StateGraph`, `ToolNode` and conditional routing support the agent-tool execution cycle.

### 5. Evaluation and Repair Mechanism

An evaluation component is designed to assess worker output against its assigned evaluation criteria.

Implemented components include:

- Workspace evidence collection.
- Independent evaluation of individual criteria.
- Structured evaluation results.
- Deterministic validation of evaluation responses.
- Generation of repair instructions for failed criteria.
- Configurable repair-attempt limits.

The evaluation process emphasizes actual workspace evidence rather than relying solely on an agent's completion claims.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Agent Framework | LangGraph |
| LLM Framework | LangChain |
| LLM Provider | Groq |
| Models | GPT-OSS-20B, GPT-OSS-120B |
| Structured Outputs | Pydantic |
| Output Processing | JSON Output Parser |
| Tool Integration | LangChain Tools, ToolNode |
| Environment Management | Python-dotenv |

---

## 📂 Project Structure

```text
AI_workforce_builder/
│
├── architecture/
│   ├── architecture_plan.py
│   └── project_schema.py
│
├── workforce/
│
├── main.py
├── tools.py
├── schemas.py
├── eval.py
├── config.py
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## ⚙️ Current Implementation

The current development includes:

- LLM-based project planning.
- Requirement clarification.
- Structured task decomposition.
- Task dependency validation.
- Project plan version management.
- Dynamic developer-role selection logic.
- Structured worker specification generation.
- Tool assignment and validation.
- LangGraph-based tool-enabled worker construction.
- Workspace evidence collection.
- Independent evaluation and repair logic.
- Groq rate-limit retry handling.

The project is still evolving, and the complete end-to-end autonomous software development workflow has not yet been finalized.

---

## 🚧 Future Development

The next development stages focus on:

- Completing the master-agent orchestration layer.
- Integrating project planning with workforce generation and execution.
- Improving coordination and dependencies between workers.
- Strengthening execution reliability and error recovery.
- Improving workspace isolation and command-execution security.
- Adding comprehensive testing and execution monitoring.
- Developing a user-friendly interface.

---

## 💡 Motivation

The motivation behind this project is to explore how specialized AI agents can collaborate to perform complex software engineering tasks.

Rather than treating AI as just a coding assistant, this project explores the possibility of building an AI workforce where different agents take responsibility for planning, development and quality evaluation.

It is also an opportunity to understand the engineering challenges involved in building reliable, stateful and tool-enabled multi-agent systems.

---

## 👨‍💻 Developer

**Venkatesh Bollarapu**

Computer Science Undergraduate | Agentic AI | Generative AI | Machine Learning

- GitHub: https://github.com/Venkatesh-Bollarapu
- Project Repository: https://github.com/Venkatesh-Bollarapu/AI_workforce_builder

---

⭐ This project is actively under development. Contributions, suggestions and feedback are welcome.

### Strict completion check

After the workers finish, `completion.py` checks the whole approved plan:

1. Static checks: frontend/backend files exist, JS/Python/JSON parse, HTML links resolve, no TODO stubs.
2. Runtime test (`runtime_check.py`): `npm install`, `npm run build`, starts the backend
   (with `PORT`), calls its GET routes, starts/serves the frontend and opens it in headless
   Edge/Chrome via Playwright. Every input is filled and every button/link clicked; JS errors,
   failed requests, blank pages and dead buttons are reported. Screenshot and server logs go to
   `workspace/.qa/`.
3. A strict LLM review of every feature, task and deliverable.

Failures go to a "Completion Engineer" worker and are re-checked (up to 3 rounds).
If no Edge/Chrome is installed, run `python -m playwright install chromium` once.

### Docker + final end-to-end test

When the completion check passes, `dockerize.py` writes a `Dockerfile` per service,
`docker-compose.yml`, `.dockerignore`, an nginx config (for React/Vite frontends) and `DOCKER.md`.
Then the delivery is tested end to end:

- With Docker installed: `docker compose build` + `up`, then the browser click-through runs
  against the containers.
- Without Docker: a clean-install test copies the project to a fresh folder (no `node_modules`),
  installs, builds, starts and click-tests it, the same steps the Dockerfile performs.

Anything that fails goes back to the repair loop. The project is only marked **DELIVERED**
after this final test passes.
