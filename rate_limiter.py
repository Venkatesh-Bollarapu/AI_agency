"""
rate_limiter.py
===============
Shared Groq rate-limit handler used by every module in the project.

Usage
-----
    from rate_limiter import invoke_with_rate_limit_retry

    response = invoke_with_rate_limit_retry(llm, messages, label="My call")

The function transparently retries on HTTP 429 (Groq RateLimitError),
waits the duration indicated by Groq's response headers when available,
and falls back to exponential back-off otherwise.

All other exceptions are allowed to propagate immediately so that
authentication failures, invalid model names, and other hard errors
are never silently retried.
"""

import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

from groq import RateLimitError, BadRequestError
from langchain_core.messages import HumanMessage

from config import (
    MAX_RATE_LIMIT_RETRIES,
    MAX_RATE_LIMIT_DELAY,
    RATE_LIMIT_FALLBACK_DELAY,
)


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
# PUBLIC: invoke with automatic 429 retries and 400 tool-repair
# ============================================================

def invoke_with_rate_limit_retry(
    llm,
    messages,
    *,
    label: str = "LLM request",
    max_retries: int = MAX_RATE_LIMIT_RETRIES,
):
    """
    Invoke ``llm.invoke(messages)`` and retry transparently on:
    1. Groq 429 (RateLimitError): waits computed reset time and retries.
    2. Groq 400 (BadRequestError with 'tool_use_failed'): model generated
       corrupt JSON in tool arguments; appends a formatting reminder and retries.

    All other hard exceptions propagate immediately.
    """
    curr_messages = list(messages)
    tool_use_retries = 0
    max_tool_use_retries = 3

    for attempt in range(1, max_retries + 2):
        try:
            return llm.invoke(curr_messages)

        except RateLimitError as exc:
            if attempt > max_retries:
                raise

            wait = get_rate_limit_wait_seconds(exc, attempt)
            print(
                f"\n[{label}] Groq rate limit hit "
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
                    print(f"\n[{label}] Exceeded maximum tool_use_failed retries ({max_tool_use_retries}). Re-raising.")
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
