# SPDX-License-Identifier: Apache-2.0
"""Finite allowlist of shareable Gazebo robot worker failure categories."""

from __future__ import annotations

import builtins
import errno
import json
import math
import os
import selectors
import signal
import stat
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IEND = b"\x00\x00\x00\x00IEND\xaeB`\x82"


def linux_pdeathsig_command(argv: list[str]) -> list[str]:
    """Wrap argv in an isolated single-threaded PR_SET_PDEATHSIG(SIGKILL) trampoline on Linux."""
    if sys.platform != "linux":
        return list(argv)
    # Run PR_SET_PDEATHSIG in a fresh isolated single-threaded process before
    # execvp rather than via preexec_fn after gz.sim/gz.transport spawn threads.
    trampoline = (
        "import ctypes, os, signal, sys\n"
        "parent_pid = int(sys.argv[1])\n"
        "argv = sys.argv[2:]\n"
        "try:\n"
        "    libc = ctypes.CDLL('libc.so.6')\n"
        "    prctl = libc.prctl\n"
        "    prctl.argtypes = (\n"
        "        ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong,\n"
        "        ctypes.c_ulong, ctypes.c_ulong,\n"
        "    )\n"
        "    prctl.restype = ctypes.c_int\n"
        "    prctl(1, int(signal.SIGKILL), 0, 0, 0)\n"
        "except (ImportError, OSError, AttributeError):\n"
        "    pass\n"
        "if os.getppid() != parent_pid:\n"
        "    os._exit(1)\n"
        "os.execvp(argv[0], argv)\n"
    )
    return [sys.executable, "-I", "-c", trampoline, str(os.getpid()), *argv]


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


def _no_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"duplicate JSON key: {_token_preview(key)!r}")
        obj[key] = value
    return obj


def strict_json_loads(text: str) -> Any:
    """Parse JSON while rejecting non-finite constants, duplicate keys, float overflow, and excess depth."""
    try:
        return json.loads(
            text,
            object_pairs_hook=_no_duplicate_json_keys,
            parse_constant=_reject_json_constant,
            parse_float=_parse_finite_float,
        )
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeded") from exc


def read_regular_file_text(path: Path) -> str:
    """Read UTF-8 text from a regular file without blocking on FIFOs or reading devices."""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    owned = True
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        fh = os.fdopen(fd, "r", encoding="utf-8")
        owned = False
        with fh:
            return fh.read()
    finally:
        if owned:
            with suppress(OSError):
                os.close(fd)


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


_UMASK_LOCK = threading.Lock()


def _current_umask() -> int:
    try:
        for line in Path("/proc/self/status").read_text(encoding="ascii").splitlines():
            if line.startswith("Umask:"):
                return int(line.split(":", 1)[1].strip(), 8)
    except (OSError, ValueError):
        pass
    with _UMASK_LOCK:
        old = os.umask(0o077)
        os.umask(old)
    return old


def _target_file_mode(target: Path) -> int:
    try:
        st = os.lstat(target)
    except OSError:
        return 0o666 & ~_current_umask()
    if stat.S_ISREG(st.st_mode):
        return stat.S_IMODE(st.st_mode) & 0o777
    return 0o666 & ~_current_umask()


MAX_WAIT_SLICE = 2_000_000.0


def _write_nonblocking_with_deadline(
    raw_fd: int, data: bytes, target: Path, deadline: float
) -> None:
    view = memoryview(data)
    selector_cls = getattr(selectors, "PollSelector", selectors.SelectSelector)
    while view:
        remaining = deadline - time.monotonic()
        if not (remaining > 0):
            raise TimeoutError(f"timed out writing to {target}")
        try:
            written = os.write(raw_fd, view)
        except InterruptedError:
            continue
        except BlockingIOError:
            with selector_cls() as sel:
                sel.register(raw_fd, selectors.EVENT_WRITE)
                remaining = deadline - time.monotonic()
                if not (remaining > 0):
                    raise TimeoutError(f"timed out writing to {target}") from None
                wait_s = min(remaining, MAX_WAIT_SLICE)
                if not sel.select(wait_s) and (
                    wait_s == remaining or not (deadline > time.monotonic())
                ):
                    raise TimeoutError(f"timed out writing to {target}") from None
            continue
        if written == 0:
            raise OSError(errno.EIO, f"short write to {target}")
        view = view[written:]


def write_atomic_bytes(
    target: Path, data: bytes, *, deadline: float | None = None
) -> None:
    """Atomically write ``data`` to ``target``, preserving regular-file mode.

    Existing non-symlink character devices (such as ``/dev/null``) and FIFOs
    are written directly so non-root callers succeed and device nodes are never
    replaced with regular files. When ``deadline`` (``time.monotonic()``) is
    provided, an already-expired deadline fails before writing any file and
    special-file writes keep ``O_NONBLOCK`` set and fail with ``TimeoutError``
    if a connected reader stalls past ``deadline``.
    """
    if deadline is not None and not (deadline > time.monotonic()):
        raise TimeoutError(f"timed out writing to {target}")
    try:
        st = os.lstat(target)
    except OSError:
        st = None
    if st is not None and (stat.S_ISCHR(st.st_mode) or stat.S_ISFIFO(st.st_mode)):
        flags = (
            os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )
        raw_fd = os.open(target, flags)
        try:
            fst = os.fstat(raw_fd)
            if not (stat.S_ISCHR(fst.st_mode) or stat.S_ISFIFO(fst.st_mode)):
                raise OSError(f"{target} changed file type during write")
            if deadline is not None and hasattr(os, "O_NONBLOCK"):
                _write_nonblocking_with_deadline(raw_fd, data, target, deadline)
                return
            if fcntl is not None and hasattr(os, "O_NONBLOCK"):
                cur_flags = fcntl.fcntl(raw_fd, fcntl.F_GETFL)
                fcntl.fcntl(raw_fd, fcntl.F_SETFL, cur_flags & ~os.O_NONBLOCK)
            with open(raw_fd, "wb", closefd=False) as fh:
                fh.write(data)
            return
        finally:
            with suppress(OSError):
                os.close(raw_fd)
    if st is not None and stat.S_ISLNK(st.st_mode):
        try:
            target_st = os.stat(target)
        except OSError:
            target_st = None
        if target_st is not None and stat.S_ISDIR(target_st.st_mode):
            raise IsADirectoryError(
                errno.EISDIR, os.strerror(errno.EISDIR), str(target)
            )
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = _target_file_mode(target)
    block_sigs = (
        {signal.SIGINT, signal.SIGTERM} if hasattr(signal, "pthread_sigmask") else None
    )
    tmp_path: Path | None = None
    raw_path: str | None = None
    fd: int | None = None
    try:
        prev_mask = None
        if block_sigs is not None:
            prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, block_sigs)
        try:
            fd, raw_path = tempfile.mkstemp(
                dir=target.parent,
                prefix=f".{target.name}.",
                suffix=".tmp",
            )
            tmp_path = Path(raw_path)
            raw_path = None
        except BaseException:
            if fd is not None:
                with suppress(OSError):
                    os.close(fd)
                fd = None
            if tmp_path is not None:
                with suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
                tmp_path = None
            elif raw_path is not None:
                with suppress(OSError):
                    os.unlink(raw_path)
                raw_path = None
            raise
        finally:
            if prev_mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)
        with open(fd, "wb", closefd=False) as tmp_file:
            tmp_file.write(data)
            if hasattr(os, "fchmod"):
                os.fchmod(tmp_file.fileno(), mode)
            else:
                os.chmod(tmp_path, mode)
            tmp_file.flush()
            if hasattr(os, "fsync"):
                os.fsync(tmp_file.fileno())
        prev_mask = None
        if block_sigs is not None:
            prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, block_sigs)
        try:
            try:
                os.close(fd)
            finally:
                fd = None
            os.replace(tmp_path, target)
            tmp_path = None
            if hasattr(os, "O_DIRECTORY") and hasattr(os, "fsync"):
                dir_fd: int | None = None
                try:
                    dir_fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
                    os.fsync(dir_fd)
                except OSError:
                    pass
                finally:
                    if dir_fd is not None:
                        with suppress(OSError):
                            os.close(dir_fd)
        except BaseException:
            if tmp_path is not None:
                with suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
                tmp_path = None
            raise
        finally:
            if prev_mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)
    finally:
        if fd is not None or tmp_path is not None:
            prev_mask = None
            if block_sigs is not None:
                prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, block_sigs)
            try:
                if fd is not None:
                    with suppress(OSError):
                        os.close(fd)
                if tmp_path is not None:
                    with suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
            finally:
                if prev_mask is not None:
                    signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)
