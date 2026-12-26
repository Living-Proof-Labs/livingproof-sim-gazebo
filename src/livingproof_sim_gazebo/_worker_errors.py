# SPDX-License-Identifier: Apache-2.0
"""Finite allowlist of shareable Gazebo robot worker failure categories."""

from __future__ import annotations

import builtins
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

DEFAULT_WORKER_ERROR_CATEGORY = "worker_error"

STATIC_WORKER_ERROR_CATEGORIES: frozenset[str] = frozenset(
    {
        "screencast_no_image",
        "server_run_failed",
        "step_incomplete",
        "unknown_command",
        "worker_callback_error",
        "worker_command_too_large",
        DEFAULT_WORKER_ERROR_CATEGORY,
    }
)

SAFE_WORKER_EXCEPTION_NAMES: frozenset[str] = frozenset(
    {
        "ArithmeticError",
        "AssertionError",
        "AttributeError",
        "EOFError",
        "FloatingPointError",
        "ImportError",
        "IndexError",
        "KeyError",
        "LookupError",
        "MemoryError",
        "ModuleNotFoundError",
        "NameError",
        "NotImplementedError",
        "OSError",
        "OverflowError",
        "RuntimeError",
        "TimeoutError",
        "TypeError",
        "ValueError",
        "ZeroDivisionError",
    }
)

SAFE_WORKER_ERROR_CATEGORIES: frozenset[str] = STATIC_WORKER_ERROR_CATEGORIES | {
    f"{prefix}:{exc_name}"
    for prefix in ("worker_callback_error", "worker_error")
    for exc_name in SAFE_WORKER_EXCEPTION_NAMES
}


def worker_exception_category(prefix: str, exc: BaseException) -> str:
    """Map an exception instance to a bounded, shareable worker error category."""
    if type(prefix) is not str or prefix not in (
        "worker_callback_error",
        "worker_error",
    ):
        return DEFAULT_WORKER_ERROR_CATEGORY
    exc_type = type(exc)
    exc_name = exc_type.__name__
    exc_module = exc_type.__module__
    if (
        type(exc_module) is str
        and exc_module == "builtins"
        and type(exc_name) is str
        and exc_name in SAFE_WORKER_EXCEPTION_NAMES
        and getattr(builtins, exc_name, None) is exc_type
    ):
        return f"{prefix}:{exc_name}"
    return prefix


def normalize_worker_error_category(
    value: Any, *, fallback: str = DEFAULT_WORKER_ERROR_CATEGORY
) -> str:
    """Return ``value`` if it is in the finite allowlist, else ``fallback``."""
    safe_fallback = (
        fallback
        if type(fallback) is str and fallback in SAFE_WORKER_ERROR_CATEGORIES
        else DEFAULT_WORKER_ERROR_CATEGORY
    )
    if type(value) is str and value in SAFE_WORKER_ERROR_CATEGORIES:
        return value
    return safe_fallback


def safe_worker_error_category(payload: Mapping[str, Any]) -> str:
    """Extract an allowlisted category from ``payload['category']`` only.

    Never falls back to ``payload['error']`` so arbitrary diagnostic tokens
    cannot cross the shareable evidence boundary.
    """
    return normalize_worker_error_category(payload.get("category"))


def _token_preview(token: str) -> str:
    return token if len(token) <= 64 else f"{token[:64]}..."


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant: {_token_preview(token)}")


def _parse_finite_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float: {_token_preview(token)}")
    return value


def strict_json_loads(text: str) -> Any:
    """Parse JSON while rejecting non-finite constants, float overflow, and excess depth."""
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            parse_float=_parse_finite_float,
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded") from exc


def is_valid_entity(entity: Any) -> bool:
    """Return True when ``entity`` is a non-null, non-bool Gazebo entity handle."""
    return (
        entity is not None
        and not isinstance(entity, bool)
        and (not isinstance(entity, int) or entity > 0)
        and bool(entity)
    )


def signal_process_group(proc: Any, sig: int, *, fallback_kill: bool = False) -> bool:
    """Signal a worker's dedicated process group when it is still unreaped and a leader.

    Returns True when a signal was sent (via ``os.killpg`` or ``proc.kill``).
    """
    if getattr(proc, "returncode", None) is not None:
        return False
    pid = getattr(proc, "pid", None)
    if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, sig)
                return True
        except OSError:
            pass
    if fallback_kill:
        try:
            proc.kill()
        except OSError:
            return False
        return True
    return False


def read_tail_text(path: Path, *, max_bytes: int = 4096, limit: int = 1000) -> str:
    """Read at most ``max_bytes`` from the end of ``path`` and return the last ``limit`` chars."""
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - max_bytes), os.SEEK_SET)
            data = fh.read(max_bytes)
    except OSError:
        return ""
    return "" if limit <= 0 else data.decode("utf-8", errors="replace")[-limit:]
