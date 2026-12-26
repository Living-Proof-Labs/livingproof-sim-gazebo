# SPDX-License-Identifier: Apache-2.0
"""Finite allowlist of shareable Gazebo robot worker failure categories."""

from __future__ import annotations

import builtins
from collections.abc import Mapping
from typing import Any

DEFAULT_WORKER_ERROR_CATEGORY = "worker_error"

STATIC_WORKER_ERROR_CATEGORIES: frozenset[str] = frozenset(
    {
        "screencast_no_image",
        "server_run_failed",
        "step_incomplete",
        "unknown_command",
        "worker_callback_error",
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
