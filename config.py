import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ============================================================
# WORKSPACE
# ============================================================

WORKSPACE = "./workspace"

os.makedirs(WORKSPACE, exist_ok=True)


# ============================================================
# LLM MODELS & FACTORY (GEMINI & GROQ)
# ============================================================

# Normalize environment keys
if os.getenv("GOOGLE_GEMINI_KEY") and not os.getenv("GOOGLE_API_KEY"):
    os.environ["GOOGLE_API_KEY"] = os.getenv("GOOGLE_GEMINI_KEY").strip()

PLANNER_MODEL = os.getenv("PLANNER_MODEL", "gemini-3.8-flash")
WORKER_MODEL  = os.getenv("WORKER_MODEL",  "gemini-3.8-flash")

# Evaluation settings (Option 3 & 5: Zero-token deterministic QA & capped tokens)
USE_DETERMINISTIC_EVALUATOR = os.getenv("USE_DETERMINISTIC_EVALUATOR", "true").lower() in ("true", "1", "yes")
EVAL_MAX_TOKENS = int(os.getenv("EVAL_MAX_TOKENS", "1024"))


def get_llm_model(model_name: str, temperature: float = 0, max_tokens: int | None = None):
    """
    Factory that returns the appropriate Chat model (Google Gemini or Groq)
    based on the model name and available credentials.
    """
    model_lower = str(model_name).lower().strip()

    # Google Gemini Models (e.g. gemini-3.8-flash, gemini-2.5-flash, gemini-2.5-pro)
    if "gemini" in model_lower:
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError:
            raise ImportError(
                "langchain-google-genai is required for Gemini models. "
                "Install it with: pip install langchain-google-genai"
            )

        api_key = (
            os.getenv("GOOGLE_API_KEY", "").strip()
            or os.getenv("GOOGLE_GEMINI_KEY", "").strip()
        )
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key

        kwargs = {
            "model": model_name,
            "temperature": temperature,
        }
        if api_key:
            kwargs["google_api_key"] = api_key
        if max_tokens:
            kwargs["max_output_tokens"] = max_tokens
        return ChatGoogleGenerativeAI(**kwargs)

    # Groq Models (e.g. openai/gpt-oss-120b, openai/gpt-oss-20b, llama...)
    try:
        from langchain_groq import ChatGroq
    except ImportError:
        raise ImportError(
            "langchain-groq is required for Groq models. "
            "Install it with: pip install langchain-groq"
        )

    kwargs = {
        "model": model_name,
        "temperature": temperature,
    }
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    return ChatGroq(**kwargs)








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
# TOKEN TRACKING & WARNINGS
# SINGLE_CALL_TOKEN_WARNING_THRESHOLD: Warn when a single call
#   consumes more than this number of tokens.
# SESSION_TOKEN_WARNING_THRESHOLD: Warn when cumulative session
#   tokens exceed this number.
# LOW_REMAINING_TOKEN_PERCENT: Warn when remaining TPM quota
#   drops below this percentage in response headers.
# ============================================================

SINGLE_CALL_TOKEN_WARNING_THRESHOLD = int(
    os.getenv("SINGLE_CALL_TOKEN_WARNING_THRESHOLD", "3000")
)
SESSION_TOKEN_WARNING_THRESHOLD = int(
    os.getenv("SESSION_TOKEN_WARNING_THRESHOLD", "50000")
)
LOW_REMAINING_TOKEN_PERCENT = float(
    os.getenv("LOW_REMAINING_TOKEN_PERCENT", "20.0")
)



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
# Scoped and token-capped to prevent TPM spikes
# ============================================================

MAX_EVIDENCE_CHARS     = int(os.getenv("MAX_EVIDENCE_CHARS", "4000"))
MAX_EVIDENCE_FILE_SIZE = int(os.getenv("MAX_EVIDENCE_FILE_SIZE", "1000"))
PROACTIVE_RATE_LIMIT_PAUSE = float(os.getenv("PROACTIVE_RATE_LIMIT_PAUSE", "1.5"))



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