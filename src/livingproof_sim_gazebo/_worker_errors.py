# SPDX-License-Identifier: Apache-2.0
"""Finite allowlist of shareable Gazebo robot worker failure categories."""

from __future__ import annotations

import builtins
import errno
import io
import json
import math
import os
import selectors
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager, suppress
from decimal import Decimal
from pathlib import Path
from typing import Any, NoReturn

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IEND = b"\x00\x00\x00\x00IEND\xaeB`\x82"
MAX_JSON_FILE_BYTES = 16 * 1024 * 1024
MAX_PNG_DECOMPRESSED_BYTES = 64 * 1024 * 1024
_PNG_VALID_BIT_DEPTHS: dict[int, frozenset[int]] = {
    0: frozenset({1, 2, 4, 8, 16}),
    2: frozenset({8, 16}),
    3: frozenset({1, 2, 4, 8}),
    4: frozenset({8, 16}),
    6: frozenset({8, 16}),
}
_PNG_CHANNELS: dict[int, int] = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
_CRITICAL_PNG_CHUNKS = frozenset({b"IHDR", b"PLTE", b"IDAT", b"IEND"})
_ADAM7_PASSES = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


class WorkerStdoutLimitError(ValueError):
    """Raised when a worker process emits more stdout bytes than allowed."""


def linux_pdeathsig_command(
    argv: list[str], *, unblock_signals: Iterable[int] = ()
) -> list[str]:
    """Wrap argv in an isolated single-threaded PR_SET_PDEATHSIG(SIGKILL) trampoline on Linux.

    When ``unblock_signals`` is non-empty, those signals are unblocked right
    before ``os.execvp`` without disturbing ``SIG_IGN`` dispositions (using a
    minimal unblock-only trampoline on non-Linux POSIX).
    """
    unblock = tuple(sorted({int(sig) for sig in unblock_signals}))
    unblock_snippet = ""
    if unblock:
        unblock_repr = repr(unblock)
        unblock_snippet = (
            f"_unblock = {unblock_repr}\n"
            "if int(signal.SIGINT) in _unblock and "
            "signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:\n"
            "    signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
            "if hasattr(signal, 'pthread_sigmask'):\n"
            "    signal.pthread_sigmask(signal.SIG_UNBLOCK, _unblock)\n"
        )
    if sys.platform != "linux":
        if not unblock or not hasattr(signal, "pthread_sigmask"):
            return list(argv)
        trampoline = (
            "import os, signal, sys\n"
            "argv = sys.argv[1:]\n"
            f"{unblock_snippet}"
            "os.execvp(argv[0], argv)\n"
        )
        return [sys.executable, "-I", "-c", trampoline, *argv]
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
        f"{unblock_snippet}"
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


def _png_passes(
    width: int, height: int, bpp_bits: int, interlace: int
) -> tuple[list[tuple[int, int]], int]:
    if interlace == 0:
        stride = 1 + (width * bpp_bits + 7) // 8
        total = height * stride
        return [(total, stride)], total
    passes: list[tuple[int, int]] = []
    total = 0
    for x0, y0, dx, dy in _ADAM7_PASSES:
        pw = (width - x0 + dx - 1) // dx
        ph = (height - y0 + dy - 1) // dy
        if pw > 0 and ph > 0:
            stride = 1 + (pw * bpp_bits + 7) // 8
            pass_len = ph * stride
            passes.append((pass_len, stride))
            total += pass_len
    return passes, total


def _check_png_filter_bytes(
    data: bytes,
    passes: list[tuple[int, int]],
    pass_idx: int,
    pass_pos: int,
) -> tuple[bool, int, int]:
    offset = 0
    total = len(data)
    while offset < total:
        if pass_idx >= len(passes):
            return False, pass_idx, pass_pos
        pass_len, stride = passes[pass_idx]
        take = min(total - offset, pass_len - pass_pos)
        idx = (-pass_pos) % stride
        while idx < take:
            if data[offset + idx] > 4:
                return False, pass_idx, pass_pos
            idx += stride
        offset += take
        pass_pos += take
        if pass_pos == pass_len:
            pass_idx += 1
            pass_pos = 0
    return True, pass_idx, pass_pos


def classify_png(
    frame_bytes: bytes,
    *,
    max_bytes: int | None = None,
    expected_size: tuple[int, int] | None = None,
) -> str:
    """Return 'valid', 'incomplete', or 'invalid' for PNG bytes with strict chunk and zlib checks."""
    if not frame_bytes:
        return "incomplete"
    if len(frame_bytes) < len(PNG_SIGNATURE):
        return "incomplete" if PNG_SIGNATURE.startswith(frame_bytes) else "invalid"
    if frame_bytes[: len(PNG_SIGNATURE)] != PNG_SIGNATURE:
        return "invalid"
    total = len(frame_bytes)
    if max_bytes is not None and total > max_bytes:
        return "invalid"
    offset = len(PNG_SIGNATURE)
    saw_ihdr = False
    saw_plte = False
    saw_idat = False
    idat_ended = False
    bit_depth = 0
    color_type = -1
    passes: list[tuple[int, int]] = []
    expected_raw_len = 0
    raw_len = 0
    pass_idx = 0
    pass_pos = 0
    decomp = zlib.decompressobj()
    while offset < total:
        if total - offset < 8:
            return "incomplete"
        length = struct.unpack(">I", frame_bytes[offset : offset + 4])[0]
        chunk_type = bytes(frame_bytes[offset + 4 : offset + 8])
        if length > 0x7FFFFFFF or not all(
            65 <= b <= 90 or 97 <= b <= 122 for b in chunk_type
        ):
            return "invalid"
        if chunk_type[2] & 0x20:
            return "invalid"
        if (chunk_type[0] & 0x20) == 0 and chunk_type not in _CRITICAL_PNG_CHUNKS:
            return "invalid"
        if max_bytes is not None and offset + 12 + length > max_bytes:
            return "invalid"
        if not saw_ihdr and chunk_type != b"IHDR":
            return "invalid"
        if chunk_type == b"IHDR":
            if saw_ihdr or length != 13:
                return "invalid"
        elif chunk_type == b"IEND":
            if length != 0:
                return "invalid"
        elif chunk_type == b"PLTE":
            if (
                saw_plte
                or saw_idat
                or color_type in (0, 4)
                or length == 0
                or length % 3 != 0
                or length > 3 * 256
                or (color_type == 3 and length > 3 * (1 << bit_depth))
            ):
                return "invalid"
        elif chunk_type == b"IDAT":
            if idat_ended or (color_type == 3 and not saw_plte):
                return "invalid"
        elif saw_idat:
            idat_ended = True
        chunk_end = offset + 12 + length
        if total < chunk_end:
            return "incomplete"
        data_start = offset + 8
        data_end = data_start + length
        expected_crc = struct.unpack(">I", frame_bytes[data_end:chunk_end])[0]
        actual_crc = (
            zlib.crc32(memoryview(frame_bytes)[offset + 4 : data_end]) & 0xFFFFFFFF
        )
        if actual_crc != expected_crc:
            return "invalid"
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", frame_bytes[data_start:data_end]
            )
            if (
                width == 0
                or height == 0
                or width > 0x7FFFFFFF
                or height > 0x7FFFFFFF
                or (expected_size is not None and (width, height) != expected_size)
                or color_type not in _PNG_VALID_BIT_DEPTHS
                or bit_depth not in _PNG_VALID_BIT_DEPTHS[color_type]
                or comp != 0
                or filt != 0
                or interlace not in (0, 1)
            ):
                return "invalid"
            passes, expected_raw_len = _png_passes(
                width, height, _PNG_CHANNELS[color_type] * bit_depth, interlace
            )
            if expected_raw_len > MAX_PNG_DECOMPRESSED_BYTES:
                return "invalid"
            saw_ihdr = True
        elif chunk_type == b"PLTE":
            saw_plte = True
        elif chunk_type == b"IDAT":
            saw_idat = True
            pending = frame_bytes[data_start:data_end]
            try:
                while pending:
                    if decomp.eof:
                        return "invalid"
                    remaining = expected_raw_len - raw_len
                    out = decomp.decompress(pending, remaining + 1)
                    if len(out) > remaining:
                        return "invalid"
                    if out:
                        ok, pass_idx, pass_pos = _check_png_filter_bytes(
                            out, passes, pass_idx, pass_pos
                        )
                        if not ok:
                            return "invalid"
                        raw_len += len(out)
                    pending = decomp.unconsumed_tail
                    if decomp.eof and (pending or decomp.unused_data):
                        return "invalid"
            except zlib.error:
                return "invalid"
        elif chunk_type == b"IEND":
            if (
                not saw_idat
                or (color_type == 3 and not saw_plte)
                or chunk_end != total
                or frame_bytes[offset:chunk_end] != PNG_IEND
            ):
                return "invalid"
            try:
                tail = decomp.flush()
            except zlib.error:
                return "invalid"
            if tail:
                if len(tail) > expected_raw_len - raw_len:
                    return "invalid"
                ok, pass_idx, pass_pos = _check_png_filter_bytes(
                    tail, passes, pass_idx, pass_pos
                )
                if not ok:
                    return "invalid"
                raw_len += len(tail)
            if not decomp.eof or decomp.unused_data or raw_len != expected_raw_len:
                return "invalid"
            return "valid"
        offset = chunk_end
    return "incomplete"


def read_regular_file_bytes(
    path: Path, *, max_bytes: int, follow_symlinks: bool = False
) -> bytes:
    """Read bounded bytes from a regular file without blocking on FIFOs or reading devices."""
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a non-negative integer")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
    if not follow_symlinks:
        flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    owned = True
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        fh = os.fdopen(fd, "rb")
        owned = False
        with fh:
            data = fh.read(max_bytes + 1)
    finally:
        if owned:
            with suppress(OSError):
                os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"file exceeds maximum size ({max_bytes} bytes)")
    return data


def read_regular_file_text(path: Path, *, max_bytes: int = MAX_JSON_FILE_BYTES) -> str:
    """Read bounded UTF-8 text from a non-symlink regular file without blocking on FIFOs."""
    return read_regular_file_bytes(
        path, max_bytes=max_bytes, follow_symlinks=False
    ).decode("utf-8")


def is_valid_entity(entity: Any) -> bool:
    """Return True when ``entity`` is a non-null, non-bool, non-float Gazebo entity handle."""
    if entity is None or isinstance(entity, (bool, float, Decimal)):
        return False
    if isinstance(entity, int):
        return int.__index__(entity) > 0
    return bool(entity)


def signal_process_group(proc: Any, sig: int, *, fallback_kill: bool = False) -> bool:
    """Signal a worker's dedicated process group when it is still unreaped and a leader.

    Returns True when a signal was sent (via ``os.killpg`` or ``proc.kill`` /
    ``proc.send_signal``).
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
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.send_signal(sig)
        except OSError:
            return False
        return True
    return False


def strip_split_utf8_prefix(prefix_bytes: bytes, tail_bytes: bytes) -> bytes:
    """Drop leading continuation bytes of a valid UTF-8 sequence split before tail_bytes."""
    if not prefix_bytes or not tail_bytes:
        return tail_bytes
    max_back = min(3, len(prefix_bytes))
    for back in range(1, max_back + 1):
        for rem in range(1, min(4 - back, len(tail_bytes)) + 1):
            try:
                decoded = (prefix_bytes[-back:] + tail_bytes[:rem]).decode("utf-8")
            except UnicodeDecodeError:
                continue
            if len(decoded) == 1:
                return tail_bytes[rem:]
    return tail_bytes


def read_tail_text(path: Path, *, max_bytes: int = 4096, limit: int = 1000) -> str:
    """Read at most ``max_bytes`` from the end of regular file ``path`` and return last ``limit`` chars."""
    if type(max_bytes) is not int or type(limit) is not int:
        raise ValueError("max_bytes and limit must be integers")
    if max_bytes <= 0 or limit <= 0:
        return ""
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return ""
    owned = True
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return ""
        fh = os.fdopen(fd, "rb")
        owned = False
        with fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            start = max(0, size - max_bytes)
            prefix_start = max(0, start - 3)
            fh.seek(prefix_start, os.SEEK_SET)
            prefix = fh.read(start - prefix_start)
            data = fh.read(max_bytes)
    except OSError:
        return ""
    finally:
        if owned:
            with suppress(OSError):
                os.close(fd)
    if prefix:
        data = strip_split_utf8_prefix(prefix, data)
    return data.decode("utf-8", errors="replace")[-limit:]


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
        try:
            return old
        finally:
            os.umask(old)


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


@contextmanager
def mask_stop_signals() -> Iterator[frozenset[int]]:
    """Block SIGINT/SIGTERM while spawning, killing, or reaping a child process.

    Yields the subset of ``{SIGINT, SIGTERM}`` that was not already blocked
    before entering this context so callers can pass it to
    ``linux_pdeathsig_command(..., unblock_signals=...)``.
    """
    if not hasattr(signal, "pthread_sigmask"):
        yield frozenset()
        return
    sigs = {signal.SIGINT, signal.SIGTERM}
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, sigs)
    try:
        newly_blocked = (
            frozenset()
            if old_mask is None
            else frozenset(int(sig) for sig in sigs if sig not in old_mask)
        )
        yield newly_blocked
    finally:
        if old_mask is not None:
            with suppress(OSError, ValueError):
                signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)


def read_bounded_worker_stdout(
    proc: subprocess.Popen[Any],
    timeout_s: float,
    max_bytes: int,
    *,
    label: str = "worker",
) -> bytes | str:
    """Read worker stdout up to ``max_bytes`` within ``timeout_s`` using ``MAX_WAIT_SLICE`` slices.

    Returns raw ``bytes`` when ``proc.stdout`` exposes a POSIX file descriptor;
    falls back to sliced ``proc.communicate()`` for non-fd test doubles.
    """
    if type(max_bytes) is not int or max_bytes < 0:
        raise ValueError("max_bytes must be a non-negative integer")
    if type(timeout_s) not in (int, float):
        raise ValueError("timeout_s must be a finite number")
    try:
        timeout_finite = math.isfinite(timeout_s)
    except OverflowError as exc:
        raise ValueError("timeout_s must be a finite number") from exc
    if not timeout_finite:
        raise ValueError("timeout_s must be a finite number")
    stdout_stream = getattr(proc, "stdout", None)
    fd: int | None = None
    if stdout_stream is not None:
        with suppress(
            AttributeError, OSError, ValueError, TypeError, io.UnsupportedOperation
        ):
            raw_fd = stdout_stream.fileno()
            if type(raw_fd) is int and raw_fd >= 0:
                fd = raw_fd
    proc_args = getattr(proc, "args", label)
    if timeout_s <= 0:
        raise subprocess.TimeoutExpired(proc_args, timeout_s)
    if fd is None:
        if timeout_s <= MAX_WAIT_SLICE:
            try:
                stdout, _stderr = proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                raise subprocess.TimeoutExpired(proc_args, timeout_s) from None
        else:
            deadline = time.monotonic() + timeout_s
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise subprocess.TimeoutExpired(proc_args, timeout_s)
                slice_timeout = min(left, MAX_WAIT_SLICE)
                try:
                    stdout, _stderr = proc.communicate(timeout=slice_timeout)
                    break
                except subprocess.TimeoutExpired:
                    if slice_timeout == left or time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(proc_args, timeout_s) from None
        if stdout is None:
            raise ValueError(f"{label} stdout was unavailable")
        size = (
            len(stdout)
            if isinstance(stdout, (bytes, bytearray))
            else len(stdout.encode("utf-8"))
        )
        if size > max_bytes:
            raise WorkerStdoutLimitError(f"{label} stdout exceeded size limit")
        return stdout

    deadline = time.monotonic() + timeout_s
    buf = bytearray()
    selector_cls = getattr(selectors, "PollSelector", selectors.SelectSelector)
    with selector_cls() as selector:
        selector.register(fd, selectors.EVENT_READ)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc_args, timeout_s)
            slice_timeout = min(remaining, MAX_WAIT_SLICE)
            events = selector.select(timeout=slice_timeout)
            if not events:
                if slice_timeout == remaining or time.monotonic() >= deadline:
                    raise subprocess.TimeoutExpired(proc_args, timeout_s)
                continue
            try:
                chunk = os.read(fd, min(65536, max_bytes + 1 - len(buf)))
            except BlockingIOError:
                continue
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise WorkerStdoutLimitError(f"{label} stdout exceeded size limit")
    while True:
        remaining = max(0.0, deadline - time.monotonic())
        slice_timeout = min(remaining, MAX_WAIT_SLICE)
        try:
            proc.wait(timeout=slice_timeout)
            break
        except subprocess.TimeoutExpired:
            if slice_timeout == remaining or time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(proc_args, timeout_s) from None
    return bytes(buf)


def split_ascii_lines(text: str) -> list[str]:
    """Split text strictly on LF (stripping trailing CR), avoiding Unicode line separators."""
    if not text:
        return []
    parts = text.split("\n")
    if parts and parts[-1] == "":
        parts.pop()
    return [part.removesuffix("\r") for part in parts]


def exit_after_stdout_flush(*, suppress_stdout_error: bool = False) -> NoReturn:
    """Flush stdio and exit cleanly without racing C++ static destructors.

    Similar to _robot_worker._finish_with_screencast(): gz-transport13 background
    threads can race with C++ static destructors after Python atexit on short
    runs (SIGABRT: "terminate called without an active exception") even after
    JSON output is complete. Only call this on clean normal return. Single-shot
    workers leave sys.stdout.flush() unsuppressed so truncated JSON cannot exit 0;
    streaming IPC workers (which flush every reply inline) pass
    ``suppress_stdout_error=True`` so a late broken pipe does not fall through
    to normal shutdown destructors.
    """
    if suppress_stdout_error:
        with suppress(OSError):
            sys.stdout.flush()
    else:
        sys.stdout.flush()
    with suppress(OSError):
        sys.stderr.flush()
    os._exit(0)
