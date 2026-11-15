# 🤖 AI Workforce Builder

### Building an AI-powered software development workforce using specialized AI agents.

AI Workforce Builder is an ongoing project that explores the idea of automating software development through a team of specialized AI agents.

Instead of relying on a single AI agent to handle an entire software development task, the system is designed around specialized workers with distinct responsibilities, assigned tools, expected deliverables and evaluation criteria.

The goal is to develop a system where AI agents can understand project requirements, plan development tasks, organize a suitable workforce, execute assigned work and validate the generated artifacts.

**Project Status:** 🚧 Currently Under Development

---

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
