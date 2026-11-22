"""Resilient LLM access with automatic failover across models and providers.

Every Groq model has its *own* per-minute and per-day quota, so when one model
hits a rate limit we immediately switch to the next model (or to an optional
OpenAI-compatible provider such as a self-hosted FreeLLMAPI proxy) instead of
failing. Only when every backend is cooling down do we wait, and only when
every backend is permanently unavailable (bad key, daily quota on all of them)
do we give up.

Configuration (all optional, via environment or .env):

    GROQ_API_KEY            Groq key (required unless only FREELLMAPI is used)
    GROQ_PLANNER_MODELS     comma list, default: gpt-oss-120b, qwen3.8-27b, gpt-oss-20b
    GROQ_WORKER_MODELS      comma list, default: gpt-oss-20b, qwen3.8-27b, gpt-oss-120b
    FREELLMAPI_API_KEY      unified key from the FreeLLMAPI dashboard
    FREELLMAPI_BASE_URL     default: http://localhost:3001/v1
    FREELLMAPI_MODEL        "discover" (default: every usable proxy model) or a comma list
    LLM_PROVIDER_ORDER      default: "freellmapi,groq" (freellmapi skipped if no key)
"""

import os
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable

import config  # noqa: F401  (loads .env before keys are read)
import events as _ev


MAX_RATE_LIMIT_RETRIES = 40          # how many times we may *wait* for quota
RATE_LIMIT_FALLBACK_DELAY = 2
MAX_RATE_LIMIT_DELAY = 60            # longest single wait for per-minute limits
DAILY_LIMIT_COOLDOWN = 15 * 60       # skip a daily-exhausted backend this long
CONNECTION_COOLDOWN = 20
SERVER_ERROR_COOLDOWN = 5

DEFAULT_PLANNER_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
DEFAULT_WORKER_MODELS = ["openai/gpt-oss-20b", "qwen/qwen3.8-27b", "openai/gpt-oss-120b"]


class ModelRequestError(RuntimeError):
    """A provider request could not be completed."""


# ------------------------------------------------------------------
# Shared backend state (shared by every model object in the process)
# ------------------------------------------------------------------

_cooldown_until = {}   # backend key -> unix time it may be used again
_daily_exhausted = {}  # backend key -> True if cooldown is due to a daily quota
_disabled = {}         # backend key -> reason (bad key, model removed, ...)
_conn_failures = {}    # backend key -> consecutive connection failures
_sticky_choice = {}    # model group -> key of the last backend that answered
MIN_BUSY_COOLDOWN = 20 # rest a busy model at least this long before retrying it


def _status_error_types():
    types = []
    try:
        from groq import APIStatusError as GroqStatus
        types.append(GroqStatus)
    except ImportError:
        pass
    try:
        from openai import APIStatusError as OpenAIStatus
        types.append(OpenAIStatus)
    except ImportError:
        pass
    return tuple(types)


def _connection_error_types():
    types = []
    try:
        from groq import APIConnectionError as GroqConn
        types.append(GroqConn)
    except ImportError:
        pass
    try:
        from openai import APIConnectionError as OpenAIConn
        types.append(OpenAIConn)
    except ImportError:
        pass
    try:
        import httpx
        types.extend([httpx.TimeoutException, httpx.ConnectError])
    except ImportError:
        pass
    return tuple(types)


STATUS_ERRORS = _status_error_types()
CONNECTION_ERRORS = _connection_error_types()


def _parse_duration(value):
    """Parse '1.5', '690ms', '2s', '1m26.4s' into seconds."""
    text = str(value).strip().lower()
    try:
        return float(text)
    except ValueError:
        pass
    parts = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", text)
    if not parts:
        return None
    scale = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
    return sum(float(n) * scale[u] for n, u in parts)


def get_rate_limit_wait_seconds(exc, attempt, cap=MAX_RATE_LIMIT_DELAY):
    """Use the provider's retry/reset headers when available; otherwise back off."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {}) or {}

    retry_after = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after:
        seconds = _parse_duration(retry_after)
        if seconds is None:
            try:
                reset_at = parsedate_to_datetime(retry_after)
                if reset_at.tzinfo is None:
                    reset_at = reset_at.replace(tzinfo=timezone.utc)
                seconds = (reset_at - datetime.now(timezone.utc)).total_seconds()
            except (TypeError, ValueError, OverflowError):
                seconds = None
        if seconds is not None:
            return max(0.1, min(seconds, cap))

    for header in ("x-ratelimit-reset-tokens", "x-ratelimit-reset-requests"):
        if headers.get(header):
            seconds = _parse_duration(headers[header])
            if seconds is not None:
                return max(0.1, min(seconds, cap))

    hint = re.search(
        r"(?:try again in|reset ~?|reset in ~?)\s*((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)",
        str(exc).lower(),
    )
    if hint:
        seconds = _parse_duration(hint[1])
        if seconds is not None:
            return max(0.1, min(seconds, cap))

    return min(RATE_LIMIT_FALLBACK_DELAY * (2 ** (attempt - 1)), cap)


# ------------------------------------------------------------------
# Backends
# ------------------------------------------------------------------

class Backend:
    def __init__(self, key, name, llm, uses_tools=False):
        self.key = key      # shared quota identity, e.g. "groq:openai/gpt-oss-20b"
        self.name = name    # human-friendly label
        self.llm = llm
        self.uses_tools = uses_tools

    @property
    def tool_key(self):
        return self.key + "#tools" if self.uses_tools else self.key

    def bind_tools(self, tools, **kwargs):
        return Backend(self.key, self.name, self.llm.bind_tools(tools, **kwargs), True)


# Preferred FreeLLMAPI models (fast, good at code + tool calls). Any other usable
# model the proxy reports is appended after these when FREELLMAPI_MODEL=discover.
FREELLMAPI_PREFERRED = [
    "gemini-3-flash-preview", "gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.8-flash",
    "gemini-3.7-flash", "qwen3.6-27b", "qwen3.8-27b", "gpt-oss-120b", "llama-3.3-70b",
    "qwen3.5-397b", "deepseek-v4-flash", "kilo-auto", "free-router", "minimax-m3",
    "nemotron-3-ultra-550b", "qwen3-next-80b-a3b-instruct", "gemma-4-31b",
    "nemotron-3.5-lightning", "gpt-oss-20b", "mistral-small-3.2-24b", "glm-4.5-flash",
    "gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemma-4-26b-a4b", "glm-4.7-flash",
]
# Skip tiny / special-purpose models that write poor code or can't follow schemas.
_SKIP_MODEL = re.compile(
    r"(?:^|[-_.])(?:0\.\d+b|[1-9]b|1[0-4]b)(?:$|[-_.])|guard|embed|translate|vision|-vl|vl-|"
    r"robotics|whisper|tts|ocr|parse|safety|^auto$|^fusion$|^claude-",
    re.I,
)


def _discover_freellmapi_models(base_url, api_key):
    """Ask the proxy which models are usable right now (have a key, big enough context)."""
    import json
    import urllib.request
    try:
        request = urllib.request.Request(
            base_url.rstrip("/") + "/models", headers={"Authorization": f"Bearer {api_key}"}
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            data = json.load(response).get("data", [])
    except Exception as exc:  # proxy closed, network, ...
        print(f"[LLM] Could not list FreeLLMAPI models ({type(exc).__name__}); "
              "using the preferred list.", flush=True)
        return list(FREELLMAPI_PREFERRED)

    usable = []
    for model in data:
        model_id = model.get("id", "")
        context = model.get("context_window") or model.get("context_length") or 0
        if not model.get("available", True) or _SKIP_MODEL.search(model_id):
            continue
        if context and context < 32000:
            continue
        if ("tools" not in (model.get("supported_parameters") or [])
                and model_id not in FREELLMAPI_PREFERRED):
            continue
        usable.append(model_id)
    ordered = [m for m in FREELLMAPI_PREFERRED if m in usable]
    ordered += [m for m in usable if m not in ordered]
    return ordered


def _env_list(name, default):
    raw = os.getenv(name, "").strip()
    return [m.strip() for m in raw.split(",") if m.strip()] if raw else list(default)


def _groq_backends(models, max_tokens, timeout, temperature):
    if not os.getenv("GROQ_API_KEY", "").strip():
        return []
    from langchain_groq import ChatGroq
    backends = []
    for model_name in models:
        llm = ChatGroq(
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=0,
            timeout=timeout,
        )
        backends.append(Backend(f"groq:{model_name}", f"Groq {model_name}", llm))
    return backends


_DISCOVERED = None


def _freellmapi_backends(max_tokens, timeout, temperature):
    api_key = os.getenv("FREELLMAPI_API_KEY", "").strip()
    if not api_key:
        return []
    try:
        from langchain_openai import ChatOpenAI
    except ImportError:
        print("[LLM] FREELLMAPI_API_KEY is set but langchain-openai is not installed.")
        return []
    base_url = os.getenv("FREELLMAPI_BASE_URL", "http://localhost:3001/v1").strip()
    model_names = _env_list("FREELLMAPI_MODEL", ["discover"])
    if [m.lower() for m in model_names] in (["discover"], ["*"]):
        global _DISCOVERED
        if _DISCOVERED is None:
            _DISCOVERED = _discover_freellmapi_models(base_url, api_key)
            print(f"[LLM] FreeLLMAPI: {len(_DISCOVERED)} models available for failover.",
                  flush=True)
        model_names = _DISCOVERED
    backends = []
    for model_name in model_names:
        llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max(max_tokens, 8192),  # reasoning models need room
            max_retries=0,
            timeout=max(timeout, 60),
        )
        backends.append(Backend(f"freellmapi:{model_name}", f"FreeLLMAPI {model_name}", llm))
    return backends


def make_chat_model(role="worker", *, max_tokens=4096, timeout=45, temperature=0):
    """Create a chat model that fails over across every configured backend.

    role: "planner" (strongest model first) or "worker" (fast model first).
    """
    groq_models = _env_list(
        "GROQ_PLANNER_MODELS" if role == "planner" else "GROQ_WORKER_MODELS",
        DEFAULT_PLANNER_MODELS if role == "planner" else DEFAULT_WORKER_MODELS,
    )
    providers = {
        "groq": lambda: _groq_backends(groq_models, max_tokens, timeout, temperature),
        "freellmapi": lambda: _freellmapi_backends(max_tokens, timeout, temperature),
    }
    order = _env_list("LLM_PROVIDER_ORDER", ["freellmapi", "groq"])
    backends = []
    for provider in order:
        if provider.lower() in providers:
            backends.extend(providers[provider.lower()]())
    if not backends:
        raise ModelRequestError(
            "No LLM provider configured. Set GROQ_API_KEY and/or FREELLMAPI_API_KEY in .env."
        )
    return ResilientChatModel(backends)


class ResilientChatModel(Runnable):
    """Runnable chat model that rotates across backends on rate limits/outages."""

    def __init__(self, backends, label="LLM request", sticky=True):
        self.backends = backends
        self.label = label
        self.sticky = sticky  # reuse the last model that worked instead of restarting at the top

    def bind_tools(self, tools, **kwargs):
        return ResilientChatModel([b.bind_tools(tools, **kwargs) for b in self.backends], self.label)

    def rotated(self, offset):
        """Same backends, but starting from a different one (for retries)."""
        if not self.backends:
            return self
        k = offset % len(self.backends)
        return ResilientChatModel(self.backends[k:] + self.backends[:k], self.label, sticky=k == 0)

    def invoke(self, input, config=None, **kwargs):
        if hasattr(input, "to_messages"):
            messages = input.to_messages()
        elif isinstance(input, str):
            messages = [HumanMessage(content=input)]
        else:
            messages = list(input)
        return invoke_with_rate_limit_retry(self, messages, label=self.label)


def json_only_response(message):
    """If a reply wraps its JSON in extra prose, keep only the largest JSON object."""
    import json
    content = message.content if isinstance(message.content, str) else str(message.content)
    stripped = content.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*|\s*```$", "", stripped)
    try:
        json.loads(stripped)
        return message
    except (ValueError, TypeError):
        pass
    if stripped.startswith("{"):
        # Broken/truncated JSON: don't pull out a nested fragment.
        return message
    decoder = json.JSONDecoder()
    best = None
    index = content.find("{")
    while index != -1:
        try:
            obj, end = decoder.raw_decode(content, index)
            if isinstance(obj, dict) and (best is None or end - index > best[0]):
                best = (end - index, content[index:end])
            index = content.find("{", end)
        except ValueError:
            index = content.find("{", index + 1)
    if best is None:
        return message
    return message.model_copy(update={"content": best[1]})


# ------------------------------------------------------------------
# History shrinking (for request-too-large errors)
# ------------------------------------------------------------------

def _compact_tool_results(messages):
    return [
        message.model_copy(update={"content": message.content[:1700] + "\n[Tool output shortened]"})
        if isinstance(message, ToolMessage) and isinstance(message.content, str)
        and len(message.content) > 1700 else message
        for message in messages
    ]


def _drop_oldest_tool_exchange(messages):
    """Shorten history without leaving unmatched tool-call IDs."""
    start = next((
        index for index, message in enumerate(messages)
        if isinstance(message, AIMessage) and message.tool_calls
    ), None)
    if start is None:
        return None
    end = start + 1
    while end < len(messages) and isinstance(messages[end], ToolMessage):
        end += 1
    if any(isinstance(message, AIMessage) and message.tool_calls for message in messages[end:]):
        return messages[:start] + messages[end:]
    # A single large write_file argument can exceed the budget by itself.
    # Preserve a short result rather than replaying the original file content.
    outcomes = [
        f"{reply.name or 'Tool'}: {str(reply.content)[:250]}"
        for reply in messages[start+1:end]
    ][:3]
    summary = HumanMessage(content="Prior tool results:\n" + "\n".join(outcomes))
    return messages[:start] + [summary] + messages[end:]


# ------------------------------------------------------------------
# Core request loop
# ------------------------------------------------------------------

def _is_daily_limit(detail):
    return bool(re.search(
        r"per day|\b(?:tpd|rpd)\b|insufficient_quota|quota exceeded|daily", detail
    ))


def invoke_with_rate_limit_retry(llm, messages, *, label="LLM request",
                                 max_retries=MAX_RATE_LIMIT_RETRIES):
    """Invoke `llm`, failing over across backends; reports each step as a dashboard event."""
    started = time.time()
    _ev.emit("llm_request", f"Waiting for the AI provider ({label})", status="waiting", label=label)
    try:
        response, backend_name, skipped = _invoke(llm, messages, label=label, max_retries=max_retries)
    except ModelRequestError as exc:
        paused = "rate limit" in str(exc).lower() or "quota" in str(exc).lower()
        _ev.emit("provider_failed",
                 "Execution paused: provider request limit exceeded." if paused
                 else "AI provider request failed.",
                 status="failed", error_details=str(exc), label=label)
        raise
    _ev.emit("llm_response", f"{backend_name} answered in {time.time() - started:.1f}s",
             status="ok", label=label, model=backend_name, seconds=round(time.time() - started, 1),
             skipped_models=len(skipped))
    return response


def _invoke(llm, messages, *, label, max_retries):
    sticky_group = None
    if isinstance(llm, ResilientChatModel):
        backends = llm.backends
        if llm.sticky:
            sticky_group = tuple(b.tool_key for b in backends)
    else:
        backends = [Backend(f"single:{id(llm)}", type(llm).__name__, llm)]

    current = _compact_tool_results(messages)
    skip_this_request = set()   # backends that can't serve this particular request
    too_large = set()           # backends that rejected the request size
    waits = 0
    last_used = None
    skipped = []   # models passed over during this request (for one summary line)
    last_error = "no backend available"
    truncated_response = None

    while True:
        now = time.time()
        usable = [b for b in backends
                  if b.key not in _disabled and b.tool_key not in _disabled]
        candidates = [
            b for b in usable
            if b.key not in skip_this_request and b.key not in too_large
            and _cooldown_until.get(b.key, 0) <= now
        ]

        if not candidates:
            if not usable:
                reasons = "; ".join(f"{k}: {v}" for k, v in _disabled.items())
                raise ModelRequestError(f"{label}: all LLM backends unavailable ({reasons}).")

            cooling = [b for b in usable if b.key not in skip_this_request and b.key not in too_large]
            if not cooling and too_large:
                smaller = _drop_oldest_tool_exchange(current)
                if smaller is None:
                    raise ModelRequestError(
                        f"{label}: request is too large for every backend even with a short "
                        "history. Existing workspace files were saved."
                    )
                current = smaller
                too_large.clear()
                continue
            if not cooling and truncated_response is not None:
                return truncated_response, "truncated reply", skipped
            if not cooling:
                raise ModelRequestError(f"{label}: every backend failed this request ({last_error}).")

            if all(_daily_exhausted.get(b.key) for b in cooling):
                raise ModelRequestError(
                    f"{label}: daily quota is exhausted on every backend. Add "
                    "FREELLMAPI_API_KEY (or another Groq model) to .env, or try again later."
                )
            if waits >= max_retries:
                raise ModelRequestError(f"{label}: rate limit persisted after {waits} waits.")

            wait = min(_cooldown_until.get(b.key, 0) for b in cooling) - now
            wait = max(0.5, min(wait, MAX_RATE_LIMIT_DELAY))
            waits += 1
            _ev.emit("provider_wait",
                     f"AI provider rate limit reached on every available model. Waiting {wait:.0f}s "
                     f"before retry. Attempt {waits} of {max_retries}.",
                     status="waiting", label=label, attempt=waits, max_attempts=max_retries,
                     wait_seconds=round(wait, 1))
            print(f"[{label}] All models are rate limited. Waiting {wait:.1f}s for quota...",
                  flush=True)
            time.sleep(wait + 0.25)
            continue

        backend = candidates[0]
        if sticky_group is not None:
            preferred = _sticky_choice.get(sticky_group)
            backend = next((b for b in candidates if b.key == preferred), backend)
        last_used = backend.key

        try:
            response = backend.llm.invoke(current)
            _daily_exhausted.pop(backend.key, None)
            _conn_failures.pop(backend.key, None)
            _conn_failures.pop("provider:" + backend.key.split(":", 1)[0], None)
            finish = (getattr(response, "response_metadata", {}) or {}).get("finish_reason")
            if finish == "length" and not getattr(response, "tool_calls", None):
                # Output was cut off at max_tokens; another model may finish it.
                print(f"[{label}] {backend.name}: reply was cut off; trying another model.",
                      flush=True)
                _ev.emit("provider_retry", f"{backend.name} reply was cut off; retrying with another model",
                         status="retrying", label=label, model=backend.name, reason="truncated")
                truncated_response = response
                skip_this_request.add(backend.key)
                continue
            if sticky_group is not None:
                _sticky_choice[sticky_group] = backend.key
            if skipped:
                print(f"[{label}] Answered by {backend.name} "
                      f"(skipped {len(skipped)} busy/slow model(s)).", flush=True)
            return response, backend.name, skipped

        except STATUS_ERRORS as exc:
            status = getattr(exc, "status_code", None)
            detail = str(exc).lower()
            last_error = f"{backend.name}: HTTP {status}"

            if ("lacks tool-calling" in detail or "does not support tools" in detail
                    or "tool use is not supported" in detail):
                if backend.uses_tools:
                    _disabled[backend.tool_key] = "no tool-calling support"
                else:
                    skip_this_request.add(backend.key)
                continue

            if status == 429:
                if _is_daily_limit(detail):
                    wait = get_rate_limit_wait_seconds(exc, 1, cap=24 * 3600)
                    _cooldown_until[backend.key] = time.time() + max(wait, DAILY_LIMIT_COOLDOWN)
                    _daily_exhausted[backend.key] = True
                    print(f"[{label}] {backend.name}: daily quota used up.", flush=True)
                    _ev.emit("provider_rate_limited", f"{backend.name}: daily quota used up; switching model",
                             status="retrying", label=label, model=backend.name, scope="daily")
                else:
                    wait = max(get_rate_limit_wait_seconds(exc, waits + 1), MIN_BUSY_COOLDOWN)
                    _cooldown_until[backend.key] = time.time() + wait
                    skipped.append(backend.name)
                    _ev.emit("provider_rate_limited",
                             f"{backend.name} is rate limited (cooling {wait:.0f}s); trying the next model "
                             f"(switch {len(skipped)})",
                             status="retrying", label=label, model=backend.name, cooldown=round(wait),
                             switches=len(skipped))
                continue

            if status == 413 or "request too large" in detail or "context length" in detail \
                    or "maximum context" in detail:
                too_large.add(backend.key)
                skipped.append(backend.name)
                _ev.emit("provider_retry", f"{backend.name}: request too large; trying a bigger model",
                         status="retrying", label=label, model=backend.name, reason="too_large")
                continue

            if status in (401, 403):
                _disabled[backend.key] = f"HTTP {status} (check API key / model access)"
                print(f"[{label}] {backend.name}: access denied, disabling.", flush=True)
                continue

            if status == 404 or "decommissioned" in detail or "does not exist" in detail \
                    or "model_not_found" in detail:
                if backend.key.startswith("freellmapi:") and status != 404:
                    # The proxy can report a temporary routing gap this way.
                    _cooldown_until[backend.key] = time.time() + 300
                else:
                    _disabled[backend.key] = "model not available"
                    print(f"[{label}] {backend.name}: model unavailable, skipping it.",
                          flush=True)
                continue

            if status is not None and status >= 500:
                _cooldown_until[backend.key] = time.time() + SERVER_ERROR_COOLDOWN * 6
                skipped.append(backend.name)
                _ev.emit("provider_retry", f"{backend.name}: provider error {status}; trying another model",
                         status="retrying", label=label, model=backend.name, reason=f"http_{status}")
                continue

            if status == 400 and ("tool_use_failed" in detail or "failed to call a function" in detail
                                  or "output_parse_failed" in detail
                                  or "json_validate_failed" in detail):
                # The model produced a malformed tool call; another model may do better.
                skip_this_request.add(backend.key)
                continue

            # Unknown client error: let another backend try this request.
            print(f"[{label}] {backend.name}: HTTP {status}; trying another model.", flush=True)
            last_error = f"{backend.name}: HTTP {status}: {str(exc)[:200]}"
            skip_this_request.add(backend.key)
            continue

        except CONNECTION_ERRORS as exc:
            last_error = f"{backend.name}: connection error"
            timed_out = "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower()
            provider = backend.key.split(":", 1)[0]
            # A refused connection means the whole provider (e.g. the FreeLLMAPI app)
            # is down, so skip all of its models at once. A timeout is per-model.
            group_key = backend.key if timed_out else f"provider:{provider}"
            failures = _conn_failures.get(group_key, 0) + 1
            _conn_failures[group_key] = failures
            cooldown = min(CONNECTION_COOLDOWN * 2 ** (failures - 1), 300)
            if timed_out:
                cooldown = max(cooldown, 180)  # a model that hung once will likely hang again
            affected = [backend] if timed_out else [b for b in backends if b.key.startswith(provider + ":")]
            for b in affected:
                _cooldown_until[b.key] = time.time() + cooldown
            if timed_out:
                skipped.append(backend.name)
                _ev.emit("provider_retry", f"{backend.name} timed out; trying another model",
                         status="retrying", label=label, model=backend.name, reason="timeout")
            else:
                _ev.emit("provider_retry", f"Cannot connect to {provider}; using other providers "
                         f"for {cooldown}s", status="retrying", label=label, reason="connection")
                print(f"[{label}] {provider}: cannot connect ({type(exc).__name__}); "
                      f"using other providers for {cooldown}s.", flush=True)
            if not any(b.key not in _disabled and b.key != backend.key for b in backends):
                raise ModelRequestError(f"{label}: cannot reach {backend.name}.") from None
            continue
