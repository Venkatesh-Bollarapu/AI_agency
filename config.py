import os
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# WORKSPACE
# ============================================================

WORKSPACE = "./workspace"

os.makedirs(WORKSPACE, exist_ok=True)


# ============================================================
# GROQ MODELS
# Planner uses openai/gpt-oss-120b for high-quality project planning.
# Worker/evaluator models use openai/gpt-oss-20b to stay within TPM.
# Override either via environment variables or .env file.
# ============================================================

PLANNER_MODEL = os.getenv("PLANNER_MODEL", "openai/gpt-oss-120b")
WORKER_MODEL  = os.getenv("WORKER_MODEL",  "openai/gpt-oss-20b")


# ============================================================
# RATE-LIMIT RETRIES
# MAX_RATE_LIMIT_RETRIES: how many 429 retries are attempted
#   before giving up.
# MAX_RATE_LIMIT_DELAY: ceiling for the computed wait (seconds).
# RATE_LIMIT_FALLBACK_DELAY: base for exponential back-off when
#   response headers provide no reset time.
# ============================================================

MAX_RATE_LIMIT_RETRIES   = 6
MAX_RATE_LIMIT_DELAY     = 60   # honour Groq's full reset window
RATE_LIMIT_FALLBACK_DELAY = 2   # 2, 4, 8, 16, 32, 60 s


# ============================================================
# GENERATION / VALIDATION
# MAX_GENERATION_ATTEMPTS: schema-correction retries for planner
#   and role/spec generators.
# ============================================================

MAX_GENERATION_ATTEMPTS = 3


# ============================================================
# WORKER AGENT EXECUTION
# MAX_WORKER_STEPS:  LangGraph recursion_limit per agent run.
# MAX_TOOL_CALLS:    Hard Python-level tool-call budget per run.
#   When this budget is exhausted the routing function sends the
#   agent to END rather than back to the tool node.
# ============================================================

MAX_WORKER_STEPS = 25
MAX_TOOL_CALLS   = 20


# ============================================================
# REPAIR LOOP
# ============================================================

MAX_REPAIR_ATTEMPTS = 3


# ============================================================
# WORKSPACE EVIDENCE (fed to the evaluator)
# MAX_EVIDENCE_CHARS:    Total character budget for evidence.
# MAX_EVIDENCE_FILE_SIZE: Characters read per file.
# ============================================================

MAX_EVIDENCE_CHARS     = 8_000
MAX_EVIDENCE_FILE_SIZE = 1_500


# ============================================================
# COMMAND EXECUTION (run_command tool)
# ============================================================

COMMAND_TIMEOUT_SECONDS = 30

# Commands that start persistent / blocking processes.
# If an agent calls run_command with any of these patterns, the
# tool rejects the call with an informative error rather than
# hanging until timeout.
BLOCKING_COMMAND_PATTERNS = [
    "npm start",
    "npm run dev",
    "npm run serve",
    "node server",
    "python -m http.server",
    "python manage.py runserver",
    "flask run",
    "uvicorn",
    "gunicorn",
    "nodemon",
    "yarn start",
    "yarn dev",
    "create-react-app",
    "npx create-react-app",
    "npm init react-app",
]