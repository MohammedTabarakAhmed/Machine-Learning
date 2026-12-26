"""Small, dependency-light helpers for demo input and request limits."""

from __future__ import annotations

import os
import threading
import time
from collections.abc import MutableMapping
from datetime import datetime

MAX_INPUT_LENGTH = 500
SESSION_REQUESTS_PER_HOUR = 10
_global_lock = threading.Lock()
_global_day = ""
_global_count = 0


class InputError(ValueError):
    """User input was empty, malformed, or over the allowed length."""


class RateLimitError(RuntimeError):
    """The session or process-wide demo request limit has been reached."""


def clean_text(value: str, max_length: int = MAX_INPUT_LENGTH) -> str:
    text = "".join(char for char in str(value) if char.isprintable()).strip()
    if not text:
        raise InputError("Enter a value before submitting.")
    if len(text) > max_length:
        raise InputError(f"Input must be {max_length} characters or fewer.")
    return text


def parse_number(value: object, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{label} must be a number.") from exc
    if not (number == number and abs(number) != float("inf")):
        raise InputError(f"{label} must be a finite number.")
    return number


def _daily_cap() -> int:
    try:
        return max(0, int(os.getenv("MAX_DAILY_REQUESTS", "200")))
    except ValueError as exc:
        raise ValueError("MAX_DAILY_REQUESTS must be a non-negative integer.") from exc


def record_request(session_state: MutableMapping[str, object], now: float | None = None) -> None:
    """Enforce 10 requests/hour per session and an in-memory per-process daily cap."""
    global _global_day, _global_count
    current = time.time() if now is None else now
    recent = [float(item) for item in session_state.get("demo_request_times", []) if current - float(item) < 3600]  # type: ignore[union-attr]
    if len(recent) >= SESSION_REQUESTS_PER_HOUR:
        raise RateLimitError("This session has reached 10 model requests per hour. Please try again later.")
    day = datetime.fromtimestamp(current).date().isoformat()
    with _global_lock:
        if day != _global_day:
            _global_day, _global_count = day, 0
        if _global_count >= _daily_cap():
            raise RateLimitError("The demo has reached its daily request limit. Please try again tomorrow.")
        _global_count += 1
    recent.append(current)
    session_state["demo_request_times"] = recent


def demo_enabled() -> bool:
    return os.getenv("DEMO_ENABLED", "true").strip().lower() not in {"false", "0", "no", "off"}
