# SPDX-License-Identifier: Apache-2.0
"""Bounded, headless native Gazebo physics."""

import argparse
import hashlib
import json
import math
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time
from contextlib import suppress
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from livingproof_common.versioning import Consumer, current_version

from livingproof_sim_gazebo._worker_errors import (
    WorkerStdoutLimitError,
    linux_pdeathsig_command,
    mask_stop_signals,
    read_bounded_worker_stdout,
    read_tail_text,
    signal_process_group,
    strict_json_loads,
    strip_split_utf8_prefix,
    write_atomic_bytes,
)
from livingproof_sim_gazebo._worker_errors import (
    split_ascii_lines as _split_ascii_lines,
)

MAX_WORKER_STDOUT_BYTES = 16 * 1024 * 1024
_EVIDENCE_KEYS = frozenset(
    {
        "world_sha256",
        "steps",
        "timestep_seconds",
        "simulation_time_seconds",
        "trajectory",
    }
)
_HEX_LOWER = frozenset("0123456789abcdef")


def _is_real_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _validate_evidence(
    evidence: object,
    expected_steps: int,
    expected_world_sha256: str | None = None,
) -> bool:
    """Return True when ``evidence`` matches the schema emitted by ``_worker.py``."""
    if not isinstance(evidence, dict) or set(evidence.keys()) != _EVIDENCE_KEYS:
        return False
    digest = evidence["world_sha256"]
    if not isinstance(digest, str) or len(digest) != 64:
        return False
    if any(ch not in _HEX_LOWER for ch in digest):
        return False
    if expected_world_sha256 is not None and digest != expected_world_sha256:
        return False
    steps = evidence["steps"]
    if isinstance(steps, bool) or not isinstance(steps, int) or steps != expected_steps:
        return False
    dt = evidence["timestep_seconds"]
    sim_t = evidence["simulation_time_seconds"]
    if not (_is_real_number(dt) and dt > 0 and _is_real_number(sim_t) and sim_t > 0):
        return False
    if not math.isclose(dt, 0.001, rel_tol=0.0, abs_tol=1e-12):
        return False
    if not math.isclose(sim_t, steps * dt, rel_tol=1e-12, abs_tol=1e-12):
        return False
    trajectory = evidence["trajectory"]
    if not isinstance(trajectory, list) or len(trajectory) != expected_steps:
        return False
    for idx, sample in enumerate(trajectory, start=1):
        if not isinstance(sample, dict) or set(sample.keys()) != {"step", "z_m"}:
            return False
        step = sample["step"]
        if isinstance(step, bool) or not isinstance(step, int) or step != idx:
            return False
        if not _is_real_number(sample["z_m"]):
            return False
    return True


def identity(timeout=10):
    display, package, source = current_version(
        Consumer("livingproof-sim-gazebo", Path(__file__).parent)
    )
    try:
        common = version("livingproof-common")
    except PackageNotFoundError:
        common = "unavailable"
    raw_bytes = subprocess.run(
        ["gz", "sim", "--version"],
        capture_output=True,
        text=False,
        timeout=timeout,
        check=True,
    ).stdout
    raw_stdout = raw_bytes.decode("utf-8", errors="strict")
    lines = _split_ascii_lines(raw_stdout)
    if not lines or not lines[0].strip():
        raise ValueError("'gz sim --version' produced no version output")
    engine = lines[0].strip()
    if not engine.startswith("Gazebo Sim, version 8."):
        raise ValueError(f"expected Gazebo Sim 8, got {engine}")
    return {
        "version": display,
        "package_version": package,
        "provenance": source,
        "livingproof_common": common,
        "engine": engine,
    }


def positive_int(value):
    try:
        n = int(value)
        if 0 < n <= 100000:
            return n
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(
        "expected an integer from 1 to 100000, for example 1000"
    )


def positive_time(value):
    try:
        n = float(value)
        if math.isfinite(n) and n > 0:
            return n
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected finite positive seconds, for example 60")


def parser():
    parser = argparse.ArgumentParser(
        prog="livingproof-sim-gazebo",
        description="Run the built-in falling-sphere world in Gazebo Harmonic without a display.",
        epilog=(
            "Exit codes: 0 success, 2 invalid input or Gazebo failure, "
            "124 timeout, 130 interrupted, 143 terminated. "
            "Example: livingproof-sim-gazebo --steps 1000 --output artifacts/trajectory.json. "
            "Engine execution does not prove robot capability."
        ),
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="print package, provenance, and native engine versions as JSON and exit",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="run without a viewer (the default and only mode)",
    )
    parser.add_argument(
        "--steps",
        type=positive_int,
        default=1000,
        help="positive integer from 1 to 100000 (default: 1000)",
    )
    parser.add_argument(
        "--timeout",
        type=positive_time,
        default=60.0,
        help=(
            "finite positive wall deadline in seconds covering the 10s-capped identity check, "
            "worker run, optional render capture, and evidence write; shutdown cleanup may add "
            "up to 7s for the physics worker or 14s for render capture (default: 60.0)"
        ),
    )
    parser.add_argument(
        "--output", type=Path, help="write trajectory JSON to this path"
    )
    parser.add_argument(
        "--render-output",
        type=Path,
        help="capture a finite headless OGRE2 PNG at this path",
    )
    return parser


def main():
    args = parser().parse_args()

    def _probe_identity(timeout: float) -> tuple[dict[str, str] | None, int]:
        terminated = False
        unwinding = False
        prev_sigterm = None
        prev_sigint = None
        installed_sigterm = False
        installed_sigint = False

        def _handle_sigterm(number, _frame):
            nonlocal terminated, unwinding
            if not unwinding:
                terminated = True
                unwinding = True
                raise KeyboardInterrupt(number)

        def _handle_sigint(number, _frame):
            nonlocal unwinding
            if not unwinding:
                unwinding = True
                raise KeyboardInterrupt(number)

        try:
            try:
                with mask_stop_signals():
                    current_term = signal.getsignal(signal.SIGTERM)
                    if current_term is not signal.SIG_IGN and current_term is not None:
                        prev_sigterm = current_term
                        signal.signal(signal.SIGTERM, _handle_sigterm)
                        installed_sigterm = True
                    current_int = signal.getsignal(signal.SIGINT)
                    if current_int is not signal.SIG_IGN and current_int is not None:
                        prev_sigint = current_int
                        signal.signal(signal.SIGINT, _handle_sigint)
                        installed_sigint = True
                result = identity(min(10, timeout))
                with mask_stop_signals():
                    unwinding = True
                return result, 0
            except subprocess.TimeoutExpired:
                if timeout >= 10:
                    print(
                        "Deadline expired while checking Gazebo (10s check limit). "
                        "Check why 'gz sim --version' hung and retry.",
                        file=sys.stderr,
                    )
                else:
                    next_timeout = max(120, math.ceil(timeout) * 2)
                    print(
                        f"Deadline expired while checking Gazebo (timeout {timeout:g}s); "
                        f"try --timeout {next_timeout}.",
                        file=sys.stderr,
                    )
                return None, 124
            except subprocess.CalledProcessError as exc:
                detail = str(exc).rstrip(".")
                stderr_raw = exc.stderr
                if isinstance(stderr_raw, (bytes, bytearray)):
                    raw_bytes = bytes(stderr_raw)
                    tail_bytes = raw_bytes[-512:]
                    if len(raw_bytes) > 512:
                        start = len(raw_bytes) - 512
                        tail_bytes = strip_split_utf8_prefix(
                            raw_bytes[max(0, start - 3) : start], tail_bytes
                        )
                    stderr_tail = tail_bytes.decode("utf-8", errors="replace").strip()
                elif isinstance(stderr_raw, str):
                    stderr_tail = stderr_raw[-512:].strip()
                else:
                    stderr_tail = ""
                stderr_tail = stderr_tail.rstrip(". \t\r\n")
                if stderr_tail:
                    detail = f"{detail}: {stderr_tail}"
                print(
                    f"Gazebo Harmonic is unavailable: {detail}. Install Gazebo Sim 8 and retry.",
                    file=sys.stderr,
                )
                return None, 2
            except (OSError, subprocess.SubprocessError, IndexError, ValueError) as exc:
                print(
                    f"Gazebo Harmonic is unavailable: {str(exc).rstrip('.')}. Install Gazebo Sim 8 and retry.",
                    file=sys.stderr,
                )
                return None, 2
        except KeyboardInterrupt:
            unwinding = True
            return None, 143 if terminated else 130
        finally:
            unwinding = True
            with mask_stop_signals():
                if installed_sigterm:
                    signal.signal(signal.SIGTERM, prev_sigterm)
                if installed_sigint:
                    signal.signal(signal.SIGINT, prev_sigint)

    if args.version:
        metadata, rc = _probe_identity(args.timeout)
        if rc != 0:
            return rc
        print(json.dumps(metadata))
        return 0
    if args.output and args.render_output:
        try:
            collision = args.output.resolve() == args.render_output.resolve()
            if not collision:
                try:
                    collision = os.path.samefile(args.output, args.render_output)
                except FileNotFoundError:
                    pass
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"Cannot resolve output paths: {exc}", file=sys.stderr)
            return 2
        if collision:
            print(
                "--output and --render-output must name different files. "
                "Try --output artifacts/trajectory.json --render-output artifacts/frame.png.",
                file=sys.stderr,
            )
            return 2

    def _check_output_target(path: Path, prefix: str, dir_message: str) -> str | None:
        if "\x00" in os.fspath(path):
            return f"{prefix}: embedded null character in path."
        try:
            is_dir = path.is_dir()
        except (OSError, ValueError) as exc:
            return f"{prefix}: {exc}"
        if is_dir:
            return f"{prefix}: {dir_message}"
        for parent in (path.parent, *path.parent.parents):
            try:
                pst = os.stat(parent)
            except FileNotFoundError as exc:
                if parent == Path("."):
                    return (
                        f"{prefix}: current working directory does not exist ({exc})."
                    )
                try:
                    lst = os.lstat(parent)
                except (OSError, ValueError):
                    continue
                if stat.S_ISLNK(lst.st_mode):
                    return f"{prefix}: parent path {parent} is a broken symlink."
                continue
            except (OSError, ValueError) as exc:
                return f"{prefix}: {exc}"
            if not stat.S_ISDIR(pst.st_mode):
                return f"{prefix}: parent path {parent} is not a directory."
            break
        return None

    if args.output:
        error = _check_output_target(
            args.output,
            f"Cannot write evidence to {args.output}",
            "path is a directory.",
        )
        if error is not None:
            print(error, file=sys.stderr)
            return 2
    if args.render_output:
        error = _check_output_target(
            args.render_output,
            "Headless camera capture failed",
            f"{args.render_output} is a directory.",
        )
        if error is not None:
            print(error, file=sys.stderr)
            return 2
    started = time.monotonic()
    metadata, rc = _probe_identity(args.timeout)
    if rc != 0:
        return rc
    world = Path(__file__).parent / "models/falling.sdf"
    remaining = args.timeout - (time.monotonic() - started)
    if remaining <= 0:
        next_timeout = max(120, math.ceil(args.timeout) * 2)
        print(
            f"Deadline expired before Gazebo started (timeout {args.timeout:g}s); "
            f"try --timeout {next_timeout}.",
            file=sys.stderr,
        )
        return 124
    env = dict(os.environ)
    if not env.get("GZ_IP"):
        env["GZ_IP"] = "127.0.0.1"
    if not env.get("GZ_PARTITION"):
        import uuid

        env["GZ_PARTITION"] = f"livingproof_demo_{uuid.uuid4().hex}"

    class Stopped(Exception):
        def __init__(self, number):
            self.number = number

    spawning = False
    cleaning_up = False
    stopped_signal = None

    def stop(number, _frame):
        nonlocal cleaning_up, stopped_signal
        if spawning:
            if stopped_signal is None:
                stopped_signal = number
            return
        if cleaning_up:
            return
        cleaning_up = True
        raise Stopped(number)

    def _ignore_signals():
        while True:
            try:
                for number in old:
                    signal.signal(number, signal.SIG_IGN)
                break
            except Stopped:
                continue

    process = None
    stderr_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    stderr_file = None
    stderr_path: Path | None = None

    def _close_streams():
        if process is not None:
            for stream_name in ("stdout", "stderr"):
                stream = getattr(process, stream_name, None)
                if stream is not None and not getattr(stream, "closed", True):
                    with suppress(OSError):
                        stream.close()
        if stderr_file is not None and not stderr_file.closed:
            with suppress(OSError):
                stderr_file.close()

    old = {}
    bad_output_exc: WorkerStdoutLimitError | UnicodeError | None = None
    pre_kill_rc: int | None = None
    timed_out = False
    stopped = False
    try:
        with mask_stop_signals():
            for number in (signal.SIGINT, signal.SIGTERM):
                prev_handler = signal.getsignal(number)
                if prev_handler is signal.SIG_IGN or prev_handler is None:
                    continue
                signal.signal(number, stop)
                old[number] = prev_handler
        try:
            stderr_tmp_dir = tempfile.TemporaryDirectory(prefix="gazebo-cli-")
            stderr_path = Path(stderr_tmp_dir.name) / "stderr.log"
            stderr_file = stderr_path.open("wb")
        except OSError as exc:
            print(
                f"Gazebo worker could not be started: {exc}. "
                "Check TMPDIR, directory permissions, and free disk space, then retry.",
                file=sys.stderr,
            )
            return 2
        spawning = True
        try:
            with mask_stop_signals() as newly_blocked:
                process = subprocess.Popen(
                    linux_pdeathsig_command(
                        [
                            sys.executable,
                            "-m",
                            "livingproof_sim_gazebo._worker",
                            str(world),
                            str(args.steps),
                        ],
                        unblock_signals=newly_blocked,
                    ),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=stderr_file,
                    text=False,
                    env=env,
                    start_new_session=True,
                )
        except (OSError, ValueError, TypeError) as exc:
            if stopped_signal is not None:
                raise Stopped(stopped_signal) from None
            print(
                f"Gazebo worker could not be started: {exc}. "
                "Check sys.executable, environment, process limits, and permissions, then retry.",
                file=sys.stderr,
            )
            return 2
        except BaseException:
            if stopped_signal is not None:
                raise Stopped(stopped_signal) from None
            raise
        finally:
            spawning = False
        if stopped_signal is not None:
            raise Stopped(stopped_signal)
        deadline = started + args.timeout
        left = deadline - time.monotonic()
        if left <= 0:
            cleaning_up = True
            raise subprocess.TimeoutExpired(process.args, args.timeout)
        raw_stdout = read_bounded_worker_stdout(
            process, left, MAX_WORKER_STDOUT_BYTES, label="worker"
        )
        if isinstance(raw_stdout, (bytes, bytearray)):
            stdout = raw_stdout.decode("utf-8", errors="strict")
        else:
            raw_stdout.encode("utf-8", errors="strict")
            stdout = raw_stdout
        cleaning_up = True
    except BaseException as exc:
        cleaning_up = True
        _ignore_signals()
        if process is not None:
            if isinstance(exc, (WorkerStdoutLimitError, UnicodeError)):
                pre_kill_rc = getattr(process, "returncode", None)
                if pre_kill_rc is None and callable(getattr(process, "poll", None)):
                    with suppress(OSError, ValueError):
                        pre_kill_rc = process.poll()
            stdout_stream = getattr(process, "stdout", None)
            if stdout_stream is not None and not getattr(stdout_stream, "closed", True):
                with suppress(OSError):
                    stdout_stream.close()
            if pre_kill_rc is None:
                signal_process_group(process, signal.SIGTERM, fallback_kill=True)
            try:
                process.wait(timeout=2)
            except (subprocess.TimeoutExpired, OSError, ValueError):
                signal_process_group(process, signal.SIGKILL, fallback_kill=True)
                with suppress(subprocess.TimeoutExpired, OSError, ValueError):
                    process.wait(timeout=5)
        if isinstance(exc, Stopped):
            stopped = True
            return 128 + exc.number
        if isinstance(exc, subprocess.TimeoutExpired):
            timed_out = True
        elif isinstance(exc, (WorkerStdoutLimitError, UnicodeError)):
            bad_output_exc = exc
        else:
            raise
    finally:
        cleaning_up = True
        try:
            _ignore_signals()
            _close_streams()
            if (
                process is not None
                and not stopped
                and (bad_output_exc is None or pre_kill_rc)
                and (process.returncode or pre_kill_rc or timed_out)
            ):
                stderr_tail = (
                    read_tail_text(stderr_path, max_bytes=2000, limit=2000).strip()
                    if stderr_path is not None
                    else ""
                )
            else:
                stderr_tail = ""
            if stderr_tmp_dir is not None:
                with suppress(OSError):
                    stderr_tmp_dir.cleanup()
        finally:
            with mask_stop_signals():
                for number, handler in old.items():
                    signal.signal(number, handler)
    if timed_out:
        next_timeout = max(120, math.ceil(args.timeout) * 2)
        detail = f"\nGazebo stderr:\n{stderr_tail}" if stderr_tail else ""
        print(
            f"Gazebo exceeded {args.timeout:g}s. Try --timeout {next_timeout}.{detail}",
            file=sys.stderr,
        )
        return 124

    def _split_gazebo_log(text: str) -> tuple[str, str]:
        head, log_sep, log_tail = text.partition("Gazebo log:\n")
        head = head.rstrip()
        sep = "" if head.endswith(".") else "."
        detail = f"\nGazebo log:\n{log_tail}" if log_sep and log_tail.strip() else ""
        return f"{head}{sep}", detail

    def _format_worker_failure(rc: int, stderr_text: str) -> str:
        detail = f": {stderr_text}" if stderr_text else "."
        if rc < 0:
            if stderr_text:
                hint = (
                    f"The worker was terminated by signal {-rc}. "
                    "Check available memory and stderr above, then retry."
                )
            else:
                hint = (
                    f"The worker was terminated by signal {-rc}. "
                    "Check available memory and retry."
                )
        elif stderr_text:
            hint = (
                "Check Gazebo stderr above and verify Gazebo Sim 8 and its "
                "Python bindings are working, then retry."
            )
        else:
            hint = (
                "Verify Gazebo Sim 8 and its Python bindings are working, then retry."
            )
        return f"Gazebo worker failed (exit {rc}){detail}\n{hint}"

    if bad_output_exc is not None:
        if pre_kill_rc:
            print(_format_worker_failure(pre_kill_rc, stderr_tail), file=sys.stderr)
        else:
            hint = (
                "Check that Gazebo Sim 8 and its plugins do not write excessive "
                "output to stdout, then retry."
                if isinstance(bad_output_exc, WorkerStdoutLimitError)
                else "Check that Gazebo Sim 8 and its Python bindings emit valid UTF-8 output, then retry."
            )
            print(
                f"Gazebo returned invalid evidence (worker output unreadable or exceeded limit: {bad_output_exc}). "
                f"{hint}",
                file=sys.stderr,
            )
        return 2
    if process.returncode:
        print(_format_worker_failure(process.returncode, stderr_tail), file=sys.stderr)
        return 2
    lines = [line for line in _split_ascii_lines(stdout) if line.strip(" \t\r")]
    if not lines:
        print(
            "Gazebo returned invalid evidence (worker produced no JSON output). "
            "Check that Gazebo Sim 8 and its Python bindings are installed and retry.",
            file=sys.stderr,
        )
        return 2
    try:
        evidence = strict_json_loads(lines[-1])
    except ValueError as exc:
        print(
            f"Gazebo returned invalid evidence (malformed JSON from worker: {exc}). "
            "Check that Gazebo Sim 8 and its Python bindings produce clean JSON output, then retry.",
            file=sys.stderr,
        )
        return 2
    try:
        expected_world_sha256 = hashlib.sha256(world.read_bytes()).hexdigest()
    except OSError as exc:
        print(f"Cannot read bundled world model {world}: {exc}", file=sys.stderr)
        return 2
    if not _validate_evidence(evidence, args.steps, expected_world_sha256):
        print(
            "Gazebo returned invalid evidence (failed schema, step count, timestep/time, "
            "trajectory, or world digest validation). Check that Gazebo Sim 8 and the bundled "
            "world model match this package version, then retry.",
            file=sys.stderr,
        )
        return 2
    evidence.update(metadata)
    render_note = ""
    if args.render_output:
        from .render import RenderInterrupted, capture

        try:
            render_sha256 = capture(args.render_output, started + args.timeout)
        except RenderInterrupted as exc:
            return 128 + exc.number
        except TimeoutError as exc:
            next_timeout = max(120, math.ceil(args.timeout) * 2)
            head_with_sep, detail = _split_gazebo_log(str(exc))
            print(
                f"Headless camera capture timed out: {head_with_sep} "
                f"Try --timeout {next_timeout}.{detail}",
                file=sys.stderr,
            )
            return 124
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            head_with_sep, detail = _split_gazebo_log(str(exc))

            def _collapse_leading_double_slash(path: str) -> str:
                if path.startswith("//") and not path.startswith("///"):
                    return path[1:]
                return path

            def _norm_path(
                raw: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            ) -> tuple[str, str]:
                text = os.fsdecode(raw).replace("\\", "/")
                if os.path.isabs(text):
                    return (
                        "abs",
                        _collapse_leading_double_slash(os.path.normpath(text)),
                    )
                try:
                    full = os.path.abspath(text)
                except OSError:
                    return ("rel", os.path.normpath(text))
                return (
                    "abs",
                    _collapse_leading_double_slash(os.path.normpath(full)),
                )

            def _lexical_prefixes(
                raw: str | bytes | os.PathLike[str] | os.PathLike[bytes],
            ) -> set[tuple[str, str]]:
                text = os.fsdecode(raw).replace("\\", "/")
                is_abs = os.path.isabs(text)
                if not is_abs:
                    try:
                        cwd = os.getcwd().replace("\\", "/")
                    except OSError:
                        parts = [
                            part for part in text.split("/") if part and part != "."
                        ]
                        return {
                            ("rel", os.path.normpath("/".join(parts[: idx + 1])))
                            for idx in range(len(parts))
                        }
                    text = f"{cwd}/{text}"
                parts = [part for part in text.split("/") if part and part != "."]
                return {
                    (
                        "abs",
                        _collapse_leading_double_slash(
                            os.path.normpath("/" + "/".join(parts[: idx + 1]))
                        ),
                    )
                    for idx in range(len(parts))
                }

            has_path_filename = isinstance(exc, OSError) and isinstance(
                exc.filename, (str, bytes, os.PathLike)
            )
            exc_filename = (
                os.fsdecode(exc.filename).replace("\\", "/")
                if has_path_filename
                else None
            )
            exc_filename_norm = _norm_path(exc.filename) if has_path_filename else None
            render_output_norm = _norm_path(args.render_output)
            render_output_prefixes = _lexical_prefixes(args.render_output)
            is_render_output_ancestor = exc_filename_norm is not None and (
                exc_filename_norm in render_output_prefixes
                or (
                    exc_filename_norm[0] == render_output_norm[0]
                    and exc_filename_norm[1] != "."
                    and render_output_norm[1].startswith(
                        exc_filename_norm[1]
                        if exc_filename_norm[1].endswith("/")
                        else f"{exc_filename_norm[1]}/"
                    )
                )
            )
            is_render_sdf_read_error = head_with_sep.startswith(
                "cannot read models/render.sdf:"
            ) or (
                isinstance(exc, OSError)
                and exc.errno is not None
                and head_with_sep.startswith(
                    f"[Errno {exc.errno}] cannot read models/render.sdf:"
                )
            )
            if (
                "omit --render-output for physics-only runs." in head_with_sep
                and head_with_sep.startswith(
                    (
                        "camera output was not a PNG ",
                        "Gazebo stopped before producing a camera image. ",
                        "Gazebo camera topic subscriber stopped repeatedly. ",
                    )
                )
            ):
                hint = ""
            elif is_render_sdf_read_error or (
                exc_filename is not None
                and (
                    exc_filename == "models/render.sdf"
                    or exc_filename.endswith("/models/render.sdf")
                )
                and exc_filename_norm != render_output_norm
                and not is_render_output_ancestor
            ):
                hint = " Check the installed package files (models/render.sdf), then retry."
            elif head_with_sep.startswith("cannot prepare temporary render directory:"):
                hint = " Check TMPDIR permissions and free space, then retry."
            elif head_with_sep.startswith("cannot open null device:"):
                hint = " Check access to the system null device, then retry."
            else:
                hint = (
                    " Check OGRE2/EGL libraries and --render-output permissions, "
                    "or omit --render-output for physics-only runs."
                )
            print(
                f"Headless camera capture failed: {head_with_sep}{hint}{detail}",
                file=sys.stderr,
            )
            return 2
        render_note = f" Note: render output {args.render_output} was already written."
        try:
            evidence["render_output"] = str(args.render_output)
            evidence["render_sha256"] = render_sha256
            evidence["render_world_sha256"] = hashlib.sha256(
                (Path(__file__).parent / "models/render.sdf").read_bytes()
            ).hexdigest()
        except OSError as exc:
            exc_text = str(exc)
            sep = "" if exc_text.endswith(".") else "."
            print(
                f"Headless camera capture failed: {exc_text}{sep}{render_note} "
                "Check the installed package files (models/render.sdf), then retry.",
                file=sys.stderr,
            )
            return 2
        evidence["renderer"] = "OGRE2 with EGL; LIBGL_ALWAYS_SOFTWARE=1"
        evidence["render_run"] = "separate finite camera simulation"

    try:
        summary_json = json.dumps(
            {k: v for k, v in evidence.items() if k != "trajectory"},
            allow_nan=False,
        )
        full_json = (
            json.dumps(evidence, indent=2, allow_nan=False) + "\n"
            if args.output
            else None
        )
    except (ValueError, RecursionError) as exc:
        print(
            f"Gazebo returned invalid evidence (could not serialize evidence JSON: {exc}). "
            f"Check that Gazebo Sim 8 and its Python bindings produce finite JSON-serializable evidence, then retry.{render_note}",
            file=sys.stderr,
        )
        return 2
    if args.output and full_json is not None:

        class _WriteStopped(Exception):
            def __init__(self, number: int):
                self.number = number

        cleaning_up_write = False

        def _stop_write(number: int, _frame: object) -> None:
            nonlocal cleaning_up_write
            if cleaning_up_write:
                return
            cleaning_up_write = True
            raise _WriteStopped(number)

        old_write_handlers = {}

        def _ignore_write_signals() -> None:
            while True:
                try:
                    for number in old_write_handlers:
                        signal.signal(number, signal.SIG_IGN)
                    break
                except _WriteStopped:
                    continue

        try:
            with mask_stop_signals():
                for number in (signal.SIGINT, signal.SIGTERM):
                    prev_handler = signal.getsignal(number)
                    if prev_handler is signal.SIG_IGN or prev_handler is None:
                        continue
                    signal.signal(number, _stop_write)
                    old_write_handlers[number] = prev_handler
            write_atomic_bytes(
                args.output,
                full_json.encode("utf-8"),
                deadline=started + args.timeout,
            )
            cleaning_up_write = True
        except _WriteStopped as exc:
            cleaning_up_write = True
            _ignore_write_signals()
            return 128 + exc.number
        except TimeoutError:
            cleaning_up_write = True
            _ignore_write_signals()
            next_timeout = max(120, math.ceil(args.timeout) * 2)
            print(
                f"Gazebo exceeded {args.timeout:g}s while writing evidence to {args.output}. "
                f"Try --timeout {next_timeout}.{render_note}",
                file=sys.stderr,
            )
            return 124
        except OSError as exc:
            cleaning_up_write = True
            _ignore_write_signals()
            exc_text = str(exc)
            sep = "" if exc_text.endswith(".") else "."
            print(
                f"Cannot write evidence to {args.output}: {exc_text}{sep}{render_note} "
                "Check the output path, directory permissions, and free disk space, then retry.",
                file=sys.stderr,
            )
            return 2
        finally:
            cleaning_up_write = True
            _ignore_write_signals()
            with mask_stop_signals():
                for number, handler in old_write_handlers.items():
                    signal.signal(number, handler)
    print(summary_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
