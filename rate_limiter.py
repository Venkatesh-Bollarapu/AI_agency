"""
rate_limiter.py
===============
Shared Groq rate-limit handler and token usage monitor used by every
module in the project.

Responsibilities:
-----------------
1. Transparently retry on HTTP 429 (Groq RateLimitError) with smart
   wait-time calculation from Groq response headers or exponential back-off.
2. Transparently retry on Groq 400 'tool_use_failed' with corrective reminders.
3. Calculate and track total tokens (prompt, completion, and total) for
   every LLM call as well as cumulative session totals.
4. Issue real-time warnings to the user when:
   - A single call exceeds the configured token threshold.
   - Cumulative session tokens cross warning milestones.
   - Groq response headers indicate remaining TPM quota is critically low.
   - Groq token rate limits (TPM) are triggered.

Usage:
------
    from rate_limiter import (
        invoke_with_rate_limit_retry,
        get_total_tokens,
        print_token_summary,
        reset_token_tracker,
    )

    response = invoke_with_rate_limit_retry(llm, messages, label="Planner")
    stats = get_total_tokens()
    print_token_summary()
"""

import re
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

try:
    from groq import RateLimitError, BadRequestError
except ImportError:
    class RateLimitError(Exception):
        pass

    class BadRequestError(Exception):
        pass

try:
    from google.api_core.exceptions import (
        ResourceExhausted,
        ServiceUnavailable,
        InternalServerError,
        DeadlineExceeded,
    )
except ImportError:
    class ResourceExhausted(Exception):
        pass

    class ServiceUnavailable(Exception):
        pass

    class InternalServerError(Exception):
        pass

    class DeadlineExceeded(Exception):
        pass

try:
    from langchain_core.messages import HumanMessage
except ImportError:
    class HumanMessage:
        def __init__(self, content):
            self.content = content

try:
    from config import (
        MAX_RATE_LIMIT_RETRIES,
        MAX_RATE_LIMIT_DELAY,
        RATE_LIMIT_FALLBACK_DELAY,
        SINGLE_CALL_TOKEN_WARNING_THRESHOLD,
        SESSION_TOKEN_WARNING_THRESHOLD,
        LOW_REMAINING_TOKEN_PERCENT,
        PROACTIVE_RATE_LIMIT_PAUSE,
    )
except ImportError:
    MAX_RATE_LIMIT_RETRIES = 6
    MAX_RATE_LIMIT_DELAY = 60
    RATE_LIMIT_FALLBACK_DELAY = 2
    SINGLE_CALL_TOKEN_WARNING_THRESHOLD = 3000
    SESSION_TOKEN_WARNING_THRESHOLD = 50000
    LOW_REMAINING_TOKEN_PERCENT = 20.0
    PROACTIVE_RATE_LIMIT_PAUSE = 1.5


# ============================================================
# TOKEN CALCULATION & TRACKING
# ============================================================

def estimate_tokens_from_messages(messages) -> int:
    """
    Fallback token estimator based on message character count (~4 chars/token).
    Used when the LLM provider returns no usage metadata.
    """
    total_chars = 0
    if isinstance(messages, list):
        for msg in messages:
            content = getattr(msg, "content", "")
            if isinstance(content, str):
                total_chars += len(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and "text" in part:
                        total_chars += len(part["text"])
                    else:
                        total_chars += len(str(part))
            else:
                total_chars += len(str(content))
    elif isinstance(messages, str):
        total_chars = len(messages)
    return max(1, total_chars // 4)


def estimate_tokens_from_text(text: str) -> int:
    """Fallback token estimator for output text (~4 chars/token)."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def extract_token_counts(response, messages=None) -> tuple[int, int, int]:
    """
    Extract (prompt_tokens, completion_tokens, total_tokens) from an LLM response.
    Checks LangChain `usage_metadata`, vendor `response_metadata` (Groq/OpenAI/Gemini),
    and falls back to character estimation if metadata is absent.
    """
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0

    # 1. LangChain standard usage_metadata (LangChain >= 0.2)
    usage_metadata = getattr(response, "usage_metadata", None)
    if isinstance(usage_metadata, dict) and usage_metadata:
        prompt_tokens = usage_metadata.get("input_tokens") or 0
        completion_tokens = usage_metadata.get("output_tokens") or 0
        total_tokens = usage_metadata.get("total_tokens") or (prompt_tokens + completion_tokens)

    # 2. Provider response_metadata (Groq, OpenAI, Google)
    if total_tokens == 0:
        response_metadata = getattr(response, "response_metadata", {}) or {}
        token_usage = (
            response_metadata.get("token_usage")
            or response_metadata.get("usage")
            or response_metadata.get("usage_metadata")
            or {}
        )
        if isinstance(token_usage, dict):
            prompt_tokens = (
                token_usage.get("prompt_tokens")
                or token_usage.get("input_tokens")
                or 0
            )
            completion_tokens = (
                token_usage.get("completion_tokens")
                or token_usage.get("output_tokens")
                or 0
            )
            total_tokens = (
                token_usage.get("total_tokens")
                or (prompt_tokens + completion_tokens)
            )

    # 3. Fallback to estimation if provider did not report token counts
    if total_tokens == 0:
        if messages:
            prompt_tokens = estimate_tokens_from_messages(messages)
        content = getattr(response, "content", "")
        if isinstance(content, str):
            completion_tokens = estimate_tokens_from_text(content)
        total_tokens = prompt_tokens + completion_tokens

    return int(prompt_tokens), int(completion_tokens), int(total_tokens)


class TokenTracker:
    """
    Thread-safe tracker for LLM token consumption across the application.
    Tracks prompt, completion, and total tokens, and issues warnings
    when usage exceeds configured thresholds or approaches TPM limits.
    """

    def __init__(
        self,
        single_call_threshold: int = SINGLE_CALL_TOKEN_WARNING_THRESHOLD,
        session_threshold: int = SESSION_TOKEN_WARNING_THRESHOLD,
        low_remaining_percent: float = LOW_REMAINING_TOKEN_PERCENT,
    ):
        self._lock = threading.Lock()
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        self.total_tokens: int = 0
        self.call_count: int = 0
        self.single_call_threshold = single_call_threshold
        self.session_threshold = session_threshold
        self.low_remaining_percent = low_remaining_percent
        self._warned_milestones: set[int] = set()

    def record_usage(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int | None = None,
        *,
        label: str = "LLM call",
        custom_threshold: int | None = None,
    ) -> dict:
        """
        Record token usage for a single call, print log and issue warnings if needed.
        """
        prompt_tokens = max(0, int(prompt_tokens or 0))
        completion_tokens = max(0, int(completion_tokens or 0))
        call_total = (
            total_tokens
            if total_tokens is not None and total_tokens > 0
            else (prompt_tokens + completion_tokens)
        )

        with self._lock:
            self.prompt_tokens += prompt_tokens
            self.completion_tokens += completion_tokens
            self.total_tokens += call_total
            self.call_count += 1
            current_total = self.total_tokens
            current_prompts = self.prompt_tokens
            current_completions = self.completion_tokens
            count = self.call_count

        # Regular token log for user visibility
        print(
            f"[{label}] Tokens: +{call_total:,} "
            f"(Prompt: {prompt_tokens:,}, Completion: {completion_tokens:,}) | "
            f"Session Total: {current_total:,}",
            flush=True,
        )

        # 1. Single call token warning
        effective_threshold = (
            custom_threshold if custom_threshold is not None else self.single_call_threshold
        )
        if effective_threshold > 0 and call_total >= effective_threshold:
            print(
                f"\n⚠️  [TOKEN WARNING] High token usage on '{label}'!\n"
                f"   This call consumed {call_total:,} tokens "
                f"(Prompt: {prompt_tokens:,}, Completion: {completion_tokens:,}).\n"
                f"   Exceeds single-call warning threshold of {effective_threshold:,} tokens.\n"
                f"   Total tokens used so far in session: {current_total:,} across {count} calls.",
                flush=True,
            )

        # 2. Cumulative session token warning (triggers at multiples of session_threshold)
        if self.session_threshold > 0 and current_total >= self.session_threshold:
            milestone = current_total // self.session_threshold
            if milestone > 0 and milestone not in self._warned_milestones:
                self._warned_milestones.add(milestone)
                print(
                    f"\n⚠️  [TOKEN WARNING] High cumulative token usage!\n"
                    f"   Session token consumption has reached {current_total:,} tokens "
                    f"(Prompt: {current_prompts:,}, Completion: {current_completions:,}) "
                    f"across {count} calls.\n"
                    f"   Warning milestone: {milestone * self.session_threshold:,} tokens reached. "
                    f"Please monitor your API quota and rate limits.",
                    flush=True,
                )

        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": call_total,
            "session_total_tokens": current_total,
        }

    def check_header_warnings(self, headers: dict, label: str = "LLM call"):
        """Inspect provider rate limit headers for token warnings."""
        if not headers or not isinstance(headers, dict):
            return
        remaining_raw = (
            headers.get("x-ratelimit-remaining-tokens")
            or headers.get("X-RateLimit-Remaining-Tokens")
        )
        limit_raw = (
            headers.get("x-ratelimit-limit-tokens")
            or headers.get("X-RateLimit-Limit-Tokens")
        )
        if remaining_raw and limit_raw:
            try:
                remaining = int(float(remaining_raw))
                limit = int(float(limit_raw))
                if limit > 0:
                    pct = (remaining / limit) * 100.0
                    if pct <= self.low_remaining_percent:
                        print(
                            f"\n⚠️  [TOKEN WARNING] Remaining TPM quota is critically low on '{label}'!\n"
                            f"   {remaining:,} of {limit:,} tokens remaining ({pct:.1f}% remaining).\n"
                            f"   Proactively pausing for {PROACTIVE_RATE_LIMIT_PAUSE:.1f}s to allow quota replenishment...",
                            flush=True,
                        )
                        time.sleep(PROACTIVE_RATE_LIMIT_PAUSE)
            except (ValueError, TypeError):
                pass

    def get_total_tokens(self) -> dict:
        """Return dictionary of cumulative prompt, completion, and total tokens."""
        with self._lock:
            return {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
                "call_count": self.call_count,
            }

    def get_summary(self) -> str:
        """Return human-readable summary string of token usage."""
        with self._lock:
            return (
                f"Total Tokens: {self.total_tokens:,} "
                f"(Prompt: {self.prompt_tokens:,}, Completion: {self.completion_tokens:,}) "
                f"across {self.call_count} calls"
            )

    def print_summary(self):
        """Print a nicely formatted token usage report."""
        with self._lock:
            total = self.total_tokens
            prompt = self.prompt_tokens
            comp = self.completion_tokens
            calls = self.call_count

        sep = "=" * 55
        print(f"\n{sep}")
        print("                 TOKEN USAGE REPORT")
        print(sep)
        print(f" Total Tokens Consumed:   {total:,}")
        print(f" Prompt (Input) Tokens:   {prompt:,}")
        print(f" Completion (Output):     {comp:,}")
        print(f" Total LLM Invocations:   {calls:,}")
        if calls > 0:
            print(f" Average Tokens / Call:   {total // calls:,}")
        if total >= self.session_threshold:
            print(f" ⚠️  Notice: Exceeded session threshold of {self.session_threshold:,} tokens")
        print(f"{sep}\n", flush=True)

    def reset(self):
        """Reset all counters and warned milestones to zero."""
        with self._lock:
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.total_tokens = 0
            self.call_count = 0
            self._warned_milestones.clear()


# Global tracker instance shared across all modules
token_tracker = TokenTracker()


def get_total_tokens() -> dict:
    """Return dictionary with prompt_tokens, completion_tokens, total_tokens, and call_count."""
    return token_tracker.get_total_tokens()


def get_token_tracker() -> TokenTracker:
    """Return the global TokenTracker instance."""
    return token_tracker


def reset_token_tracker():
    """Reset the global token tracker counters."""
    token_tracker.reset()


def print_token_summary():
    """Print a formatted report of total tokens consumed."""
    token_tracker.print_summary()


# ============================================================
# INTERNAL: compute wait time from Groq response headers
# ============================================================

def _parse_duration_string(value: str) -> float | None:
    """
    Convert a Groq duration string such as '1.234s', '500ms', '2m'
    to a float number of seconds.  Returns None if unparseable.
    """
    match = re.fullmatch(
        r"\s*(\d+(?:\.\d+)?)\s*(ms|s|m)\s*",
        str(value),
        re.IGNORECASE,
    )
    if not match:
        return None
    value_num = float(match.group(1))
    unit = match.group(2).lower()
    if unit == "ms":
        return value_num / 1000.0
    if unit == "m":
        return value_num * 60.0
    return value_num  # "s"


def get_rate_limit_wait_seconds(exc: RateLimitError, attempt: int) -> float:
    """
    Determine how long to wait after a 429 error.

    Priority order:
    1. ``retry-after`` response header (numeric seconds, duration string,
       or HTTP-date string).
    2. ``x-ratelimit-reset-tokens`` response header.
    3. Exponential back-off: RATE_LIMIT_FALLBACK_DELAY * 2^(attempt-1),
       capped at MAX_RATE_LIMIT_DELAY.

    The returned value is always between 0.1 and MAX_RATE_LIMIT_DELAY.
    """
    response = getattr(exc, "response", None)
    headers  = getattr(response, "headers", {}) or {}

    # -- 1. retry-after --
    retry_after_raw = headers.get("retry-after") or headers.get("Retry-After")
    if retry_after_raw:
        # Try plain float first (seconds).
        try:
            seconds = float(retry_after_raw)
            return max(0.1, min(seconds, MAX_RATE_LIMIT_DELAY))
        except (TypeError, ValueError):
            pass

        # Try Groq duration strings like "1.234s", "500ms".
        seconds = _parse_duration_string(retry_after_raw)
        if seconds is not None:
            return max(0.1, min(seconds, MAX_RATE_LIMIT_DELAY))

        # Try HTTP-date format ("Mon, 02 Jan 2006 15:04:05 GMT").
        try:
            reset_at = parsedate_to_datetime(retry_after_raw)
            if reset_at.tzinfo is None:
                reset_at = reset_at.replace(tzinfo=timezone.utc)
            seconds = (reset_at - datetime.now(timezone.utc)).total_seconds()
            return max(0.1, min(seconds, MAX_RATE_LIMIT_DELAY))
        except (TypeError, ValueError, OverflowError):
            pass

    # -- 2. x-ratelimit-reset-tokens --
    reset_tokens = headers.get("x-ratelimit-reset-tokens")
    if reset_tokens:
        seconds = _parse_duration_string(reset_tokens)
        if seconds is not None:
            return max(0.1, min(seconds, MAX_RATE_LIMIT_DELAY))

    # -- 3. Exponential back-off --
    return min(
        RATE_LIMIT_FALLBACK_DELAY * (2 ** (attempt - 1)),
        MAX_RATE_LIMIT_DELAY,
    )


# ============================================================
# PUBLIC: invoke with automatic 429 retries, 400 tool-repair,
# and token usage calculation and warnings
# ============================================================

def invoke_with_rate_limit_retry(
    llm,
    messages,
    *,
    label: str = "LLM request",
    max_retries: int = MAX_RATE_LIMIT_RETRIES,
    token_warning_threshold: int | None = None,
    allow_immediate_fallback: bool = False,
):
    """
    Invoke ``llm.invoke(messages)`` and retry transparently on:
    1. Groq 429 (RateLimitError): waits computed reset time, warns user, and retries.
       If allow_immediate_fallback is True, raises immediately without waiting 60s.
    2. Groq 400 (BadRequestError with 'tool_use_failed'): model generated
       corrupt JSON in tool arguments; appends a formatting reminder and retries.

    Calculates total tokens on every successful invocation, records cumulative
    usage, and issues warnings when token count thresholds are exceeded or
    remaining TPM quota is low.

    All other hard exceptions propagate immediately.
    """
    curr_messages = list(messages)
    tool_use_retries = 0
    max_tool_use_retries = 3

    for attempt in range(1, max_retries + 2):
        try:
            response = llm.invoke(curr_messages)

            # 1. Extract and calculate tokens
            prompt_tokens, completion_tokens, call_tokens = extract_token_counts(
                response, curr_messages
            )

            # 2. Record usage and issue warnings if thresholds are exceeded
            token_tracker.record_usage(
                prompt_tokens,
                completion_tokens,
                call_tokens,
                label=label,
                custom_threshold=token_warning_threshold,
            )

            # 3. Check response headers for remaining token warnings
            resp_metadata = getattr(response, "response_metadata", {}) or {}
            resp_headers = resp_metadata.get("headers") if isinstance(resp_metadata, dict) else None
            if isinstance(resp_headers, dict):
                token_tracker.check_header_warnings(resp_headers, label=label)

            return response

        except (
            RateLimitError,
            ResourceExhausted,
            ServiceUnavailable,
            InternalServerError,
            DeadlineExceeded,
        ) as exc:
            if allow_immediate_fallback or max_retries <= 0:
                print(
                    f"\n⚠️  [{label}] Rate limit or transient error hit ({exc.__class__.__name__}). Immediate fallback active (0s wait).",
                    flush=True,
                )
                raise

            if attempt > max_retries:
                raise

            if isinstance(exc, RateLimitError):
                wait = get_rate_limit_wait_seconds(exc, attempt)
                exc_response = getattr(exc, "response", None)
                exc_headers = getattr(exc_response, "headers", {}) or {}
                if isinstance(exc_headers, dict):
                    token_tracker.check_header_warnings(exc_headers, label=label)
            else:
                wait = min(RATE_LIMIT_FALLBACK_DELAY * (2 ** (attempt - 1)), MAX_RATE_LIMIT_DELAY)

            err_str = str(exc)
            tpm_info = ""
            if "tokens per minute" in err_str.lower() or "tpm" in err_str.lower() or "quota" in err_str.lower():
                tpm_info = " (Quota/TPM limit exceeded)"

            print(
                f"\n⚠️  [{label}] LLM request paused ({exc.__class__.__name__}){tpm_info} "
                f"(retry {attempt}/{max_retries}). "
                f"Waiting {wait:.2f} s...",
                flush=True,
            )
            time.sleep(wait)

        except BadRequestError as exc:
            err_str = str(exc)
            # Detect tool argument JSON parse failure from Groq
            if "tool_use_failed" in err_str or "Failed to parse tool call arguments" in err_str:
                tool_use_retries += 1
                if tool_use_retries > max_tool_use_retries:
                    print(
                        f"\n[{label}] Exceeded maximum tool_use_failed retries ({max_tool_use_retries}). Re-raising."
                    )
                    raise

                print(
                    f"\n[{label}] Groq 400 tool_use_failed detected (malformed tool call arguments). "
                    f"Retrying with corrective reminder ({tool_use_retries}/{max_tool_use_retries})...",
                    flush=True,
                )
                curr_messages.append(
                    HumanMessage(
                        content=(
                            "SYSTEM REMINDER: Your previous tool call failed because its arguments "
                            "were not valid JSON or contained unescaped characters. "
                            "Call the tool again with clean, concise, and strictly valid JSON arguments. "
                            "Do not include conversational text or unescaped quotes inside tool arguments."
                        )
                    )
                )
                time.sleep(1.0)
            else:
                # Other 400 bad request errors are not recoverable via tool reminder
                raise
