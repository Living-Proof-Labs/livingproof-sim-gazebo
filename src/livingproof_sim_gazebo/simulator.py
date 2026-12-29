# SPDX-License-Identifier: Apache-2.0
"""Gazebo implementation of the livingproof-sim simulator contract.

The caller passes the world spec and optionally an MJCF robot model. This
module builds the world through the declared realization, translates any
robot model to SDF, and steps the scene in a fresh Gazebo server process. It
does not fetch a world, substitute a spec it cannot build, or know any robot
maker.
"""

from __future__ import annotations

import copy
import errno
import io
import json
import math
import numbers
import os
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from livingproof_sim import (
    ContractValidationError,
    EndTrial,
    validate_setup,
    validate_targets,
    validate_trial,
    validate_values,
)
from livingproof_sim.contract import (
    DEFAULT_CONTROL_DT_S,
    DEFAULT_LOOP_STEPS,
    RobotController,
    SimulationObservation,
)

from livingproof_sim_gazebo import mjcf_to_sdf, realization, screencast
from livingproof_sim_gazebo._worker_errors import (
    MAX_JSON_FILE_BYTES,
    MAX_WAIT_SLICE,
    _write_nonblocking_with_deadline,
)
from livingproof_sim_gazebo._worker_errors import (
    linux_pdeathsig_command as _linux_pdeathsig_command,
)
from livingproof_sim_gazebo._worker_errors import (
    mask_stop_signals as _mask_stop_signals,
)
from livingproof_sim_gazebo._worker_errors import (
    read_bounded_worker_stdout as _shared_read_bounded_worker_stdout,
)
from livingproof_sim_gazebo._worker_errors import (
    read_regular_file_text as _read_regular_file_text,
)
from livingproof_sim_gazebo._worker_errors import (
    read_tail_text as _read_tail_text,
)
from livingproof_sim_gazebo._worker_errors import (
    safe_worker_error_category as _safe_worker_error_category,
)
from livingproof_sim_gazebo._worker_errors import (
    signal_process_group as _signal_process_group,
)
from livingproof_sim_gazebo._worker_errors import (
    split_ascii_lines as _split_ascii_lines,
)
from livingproof_sim_gazebo._worker_errors import (
    strict_json_loads as _strict_json_loads,
)

MAX_IPC_LINE_BYTES = 16 * 1024 * 1024
"""Maximum size in bytes of one line-delimited JSON IPC message from _robot_worker."""

PROBE = "probe"
"""Name reported for the realization's probe sphere, the body a run without a robot observes."""

WORKER_TIMEOUT_S = 600.0
"""Wall-clock limit for one Gazebo server process."""

STEP_TIMEOUT_S = 120.0
"""Wall-clock limit for one robot control step response from the worker."""

ABORT_WAIT_TIMEOUT_S = 10.0
"""Exit timeout after abort(), covering cast.abort()'s bounded echo teardown without stalling on finish() waits."""

CONTROL_WRITE_TIMEOUT_S = 2.0
"""Deadline for writing short abort/stop IPC commands to a worker stdin pipe."""

CLOSE_WAIT_TIMEOUT_S = (
    max(
        screencast.FRAME_WAIT_S,
        screencast.FIRST_FRAME_WAIT_S,
        screencast.FIRST_FRAME_TOTAL_WAIT_S,
    )
    + 15.0
)
"""Graceful exit timeout on close(), exceeding screencast finish() fallback waits and echo teardown."""


def _validate_timeout_s(timeout_s: float) -> float:
    if type(timeout_s) not in (int, float):
        raise ValueError("timeout_s must be a non-negative finite number")
    try:
        wait_s = float(timeout_s)
    except OverflowError as exc:
        raise ValueError("timeout_s must be a non-negative finite number") from exc
    if not math.isfinite(wait_s) or wait_s < 0.0:
        raise ValueError("timeout_s must be a non-negative finite number")
    return wait_s


def _write_stdin_line(stdin: Any, data: bytes, timeout_s: float) -> None:
    """Write ``data`` to worker stdin with a deadline when backed by a POSIX pipe."""
    wait_s = _validate_timeout_s(timeout_s)
    if getattr(stdin, "closed", False):
        raise OSError(errno.EBADF, "worker stdin closed")
    fd: int | None = None
    with suppress(
        AttributeError, OSError, ValueError, TypeError, io.UnsupportedOperation
    ):
        raw_fd = stdin.fileno()
        if type(raw_fd) is int and raw_fd >= 0:
            fd = raw_fd
    if getattr(stdin, "closed", False):
        raise OSError(errno.EBADF, "worker stdin closed")
    if fd is None or fcntl is None or not hasattr(os, "O_NONBLOCK"):
        try:
            stdin.write(data)
            stdin.flush()
        except ValueError as exc:
            raise OSError(errno.EBADF, "worker stdin closed") from exc
        return
    cur_flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    fcntl.fcntl(fd, fcntl.F_SETFL, cur_flags | os.O_NONBLOCK)
    try:
        _write_nonblocking_with_deadline(
            fd, data, Path("worker-stdin"), time.monotonic() + wait_s
        )
    finally:
        with suppress(OSError):
            fcntl.fcntl(fd, fcntl.F_SETFL, cur_flags)


def _transport_env(
    prefix: str, extra: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Build a subprocess env isolated to loopback and a unique Gazebo partition."""
    env = dict(os.environ)
    if not env.get("GZ_IP"):
        env["GZ_IP"] = "127.0.0.1"
    if not env.get("GZ_PARTITION"):
        env["GZ_PARTITION"] = f"livingproof_{prefix}_{uuid.uuid4().hex}"
    if extra:
        env.update(extra)
    return env


def _kill_process_group(
    proc: subprocess.Popen[bytes], *, fallback_kill: bool = True
) -> bool:
    """Kill a worker's dedicated process group (detached helpers like gz topic use PR_SET_PDEATHSIG and explicit teardown).

    Returns True when a SIGKILL signal was sent (via ``killpg`` or ``proc.kill``).
    """
    return _signal_process_group(proc, signal.SIGKILL, fallback_kill=fallback_kill)


class UnsupportedSetup(ValueError):
    """The setup config asks for something this simulator does not build yet.

    ``key`` names the setup config key that was refused.
    """

    def __init__(self, key: str, message: str) -> None:
        self.key = key
        super().__init__(f"UNSUPPORTED: gazebo: {key}: {message}")


class _ReadTimeout(Exception):
    pass


class _ReadIOError(Exception):
    pass


class _InvalidJSON(Exception):
    pass


class _RobotWorkerSession:
    """Line-delimited JSON session talking to ``_robot_worker``."""

    def __init__(self, proc: subprocess.Popen[bytes], stderr_path: Path) -> None:
        self._proc = proc
        self._stderr_path = stderr_path
        self._killed = False
        self._aborted = False
        self._close_timed_out = False
        self._wait_failed = False
        self._stdout_buf = bytearray()
        self.returncode: int | None = None
        self.last_stderr: str = ""
        self.last_error_category: str | None = None

    def _stderr_tail(self) -> str:
        return _read_tail_text(self._stderr_path)

    def _abort_and_wait(self) -> int | None:
        with _mask_stop_signals():
            killed = False
            with suppress(OSError):
                killed = _kill_process_group(self._proc, fallback_kill=False)
            if killed:
                self._killed = True
            rc = self.returncode
            try:
                rc = self._proc.wait(timeout=5)
            except (subprocess.TimeoutExpired, OSError):
                pass
            self.returncode = rc
        self.last_stderr = self._stderr_tail().strip()
        return rc

    def _wait_for_error_exit(self) -> int | None:
        stdin = getattr(self._proc, "stdin", None)
        if stdin is not None and not getattr(stdin, "closed", True):
            with suppress(OSError, ValueError):
                stdin.close()
        rc = self.returncode
        if rc is None and not self._killed:
            try:
                rc = self._proc.wait(timeout=ABORT_WAIT_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                return self._abort_and_wait()
            except OSError:
                rc = self.returncode
        self.returncode = rc
        self.last_stderr = self._stderr_tail().strip()
        return rc

    def _decode_ipc_line(self, raw_line: bytes) -> str:
        try:
            return raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise _InvalidJSON("stdout contains invalid UTF-8") from exc

    def _read_stdout_line(self, timeout_s: float | None = None) -> str | None:
        wait_s = STEP_TIMEOUT_S if timeout_s is None else _validate_timeout_s(timeout_s)
        nl = self._stdout_buf.find(b"\n")
        if nl != -1:
            if nl >= MAX_IPC_LINE_BYTES:
                raise _ReadIOError("line too large")
            raw_line = bytes(self._stdout_buf[: nl + 1])
            del self._stdout_buf[: nl + 1]
            return self._decode_ipc_line(raw_line)
        if len(self._stdout_buf) >= MAX_IPC_LINE_BYTES:
            raise _ReadIOError("line too large")

        stdout = self._proc.stdout
        assert stdout is not None
        try:
            fd = stdout.fileno()
        except (AttributeError, OSError, ValueError) as exc:
            raise _ReadIOError("stdout has no valid fd") from exc

        deadline = time.monotonic() + wait_s
        selector_cls = getattr(selectors, "PollSelector", selectors.SelectSelector)
        try:
            with selector_cls() as selector:
                selector.register(fd, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise _ReadTimeout
                    slice_timeout = min(remaining, MAX_WAIT_SLICE)
                    events = selector.select(timeout=slice_timeout)
                    if not events:
                        if slice_timeout == remaining or time.monotonic() >= deadline:
                            raise _ReadTimeout
                        continue
                    try:
                        chunk = os.read(fd, 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        if not self._stdout_buf:
                            return None
                        raw_line = bytes(self._stdout_buf)
                        self._stdout_buf.clear()
                        return self._decode_ipc_line(raw_line)
                    prev_len = len(self._stdout_buf)
                    self._stdout_buf.extend(chunk)
                    nl = self._stdout_buf.find(b"\n", prev_len)
                    if nl != -1:
                        if nl >= MAX_IPC_LINE_BYTES:
                            raise _ReadIOError("line too large")
                        raw_line = bytes(self._stdout_buf[: nl + 1])
                        del self._stdout_buf[: nl + 1]
                        return self._decode_ipc_line(raw_line)
                    if len(self._stdout_buf) >= MAX_IPC_LINE_BYTES:
                        raise _ReadIOError("line too large")
        except (OSError, ValueError) as exc:
            raise _ReadIOError("stdout read failed") from exc

    def read_observation(self, *, timeout_s: float | None = None) -> dict[str, Any]:
        assert self._proc.stdout is not None
        wait_s = STEP_TIMEOUT_S if timeout_s is None else timeout_s
        try:
            line = self._read_stdout_line(timeout_s=timeout_s)
        except _ReadTimeout:
            with _mask_stop_signals():
                killed = False
                with suppress(OSError):
                    killed = _kill_process_group(self._proc)
                if killed:
                    self._killed = True
                with suppress(subprocess.TimeoutExpired, OSError):
                    self.returncode = self._proc.wait(timeout=5)
            self.last_stderr = self._stderr_tail().strip()
            raise RuntimeError(
                f"Gazebo robot worker timed out after {wait_s:g}s "
                "(category=worker_timeout)"
            ) from None
        except _InvalidJSON:
            self._abort_and_wait()
            raise RuntimeError(
                "Gazebo robot worker emitted invalid JSON (category=invalid_json)"
            ) from None
        except _ReadIOError:
            rc = self._abort_and_wait()
            raise RuntimeError(
                f"Gazebo robot worker I/O failed (category=worker_io_error, rc={rc})"
            ) from None
        if line is None:
            rc = self._abort_and_wait()
            raise RuntimeError(
                f"Gazebo robot worker exited unexpectedly "
                f"(category=worker_exit, rc={rc})"
            )

        try:
            payload = _strict_json_loads(line)
        except ValueError:
            self._abort_and_wait()
            raise RuntimeError(
                "Gazebo robot worker emitted invalid JSON (category=invalid_json)"
            ) from None
        if not isinstance(payload, dict):
            self._abort_and_wait()
            raise RuntimeError(  # noqa: TRY004 -- preserve worker RuntimeError contract
                "Gazebo robot worker emitted invalid JSON (category=invalid_json)"
            )
        ok_val = payload.get("ok")
        if ok_val is False:
            self._wait_for_error_exit()
            tail = self.last_stderr
            err_val = payload.get("error")
            raw_error = err_val.strip()[-1000:] if isinstance(err_val, str) else ""
            if tail and raw_error:
                self.last_stderr = f"{tail}\n{raw_error}"
            else:
                self.last_stderr = tail or raw_error
            category = _safe_worker_error_category(payload)
            self.last_error_category = category
            raise RuntimeError(f"Gazebo robot worker error (category={category})")
        if ok_val is not True:
            self._abort_and_wait()
            self.last_error_category = "worker_error"
            raise RuntimeError("Gazebo robot worker error (category=worker_error)")
        if "values" not in payload or not isinstance(payload["values"], dict):
            self._abort_and_wait()
            raise RuntimeError(
                "Gazebo robot worker emitted invalid JSON (category=invalid_json)"
            )
        return payload["values"]

    def _read_error_category(self, timeout_s: float = 1.0) -> str | None:
        stdout = getattr(self._proc, "stdout", None)
        if stdout is None or getattr(stdout, "closed", True):
            return None
        with suppress(_ReadTimeout, _ReadIOError, _InvalidJSON, OSError, ValueError):
            line = self._read_stdout_line(timeout_s=timeout_s)
            if line is not None:
                payload = _strict_json_loads(line)
                if isinstance(payload, dict) and payload.get("ok") is False:
                    return _safe_worker_error_category(payload)
        return None

    def step(self, targets: dict[str, float]) -> dict[str, Any]:
        assert self._proc.stdin is not None
        encoded = (
            json.dumps({"cmd": "step", "targets": targets}, allow_nan=False) + "\n"
        ).encode("utf-8")
        if len(encoded) > MAX_IPC_LINE_BYTES:
            raise ValueError(
                f"step command exceeds maximum IPC line size ({MAX_IPC_LINE_BYTES} bytes)"
            )
        deadline = time.monotonic() + STEP_TIMEOUT_S
        try:
            _write_stdin_line(
                self._proc.stdin, encoded, max(0.0, deadline - time.monotonic())
            )
        except TimeoutError:
            with _mask_stop_signals():
                killed = False
                with suppress(OSError):
                    killed = _kill_process_group(self._proc)
                if killed:
                    self._killed = True
                with suppress(subprocess.TimeoutExpired, OSError):
                    self.returncode = self._proc.wait(timeout=5)
            self.last_stderr = self._stderr_tail().strip()
            raise RuntimeError(
                f"Gazebo robot worker timed out after {STEP_TIMEOUT_S:.0f}s "
                "(category=worker_timeout)"
            ) from None
        except OSError:
            if not getattr(self, "_aborted", False):
                category = self._read_error_category(timeout_s=1.0)
                if category is not None:
                    self._wait_for_error_exit()
                    self.last_error_category = category
                    raise RuntimeError(
                        f"Gazebo robot worker error (category={category})"
                    ) from None
            rc = self._abort_and_wait()
            raise RuntimeError(
                f"Gazebo robot worker exited unexpectedly "
                f"(category=worker_pipe_closed, rc={rc})"
            ) from None
        remaining = max(0.0, deadline - time.monotonic())
        if remaining == 0.0:
            try:
                return self.read_observation(timeout_s=0.0)
            except RuntimeError as exc:
                if "timed out after 0s (category=worker_timeout)" in str(exc):
                    raise RuntimeError(
                        f"Gazebo robot worker timed out after {STEP_TIMEOUT_S:.0f}s "
                        "(category=worker_timeout)"
                    ) from None
                raise
        return self.read_observation(timeout_s=remaining)

    def abort(self) -> None:
        self._aborted = True
        stdin = getattr(self._proc, "stdin", None)
        if stdin is not None and not getattr(stdin, "closed", True):
            if not self._killed:
                with suppress(OSError, TimeoutError):
                    _write_stdin_line(
                        stdin, b'{"cmd": "abort"}\n', CONTROL_WRITE_TIMEOUT_S
                    )
            with suppress(OSError):
                stdin.close()

    def close(self) -> None:
        try:
            try:
                stdin = getattr(self._proc, "stdin", None)
                if stdin is not None and not getattr(stdin, "closed", True):
                    if not getattr(self, "_aborted", False) and not self._killed:
                        with suppress(OSError, TimeoutError):
                            _write_stdin_line(
                                stdin, b'{"cmd": "stop"}\n', CONTROL_WRITE_TIMEOUT_S
                            )
                    with suppress(OSError):
                        stdin.close()
                if self._killed:
                    if self.returncode is None:
                        try:
                            self.returncode = self._proc.wait(timeout=1)
                        except (subprocess.TimeoutExpired, OSError):
                            self._wait_failed = True
                else:
                    wait_timeout = (
                        ABORT_WAIT_TIMEOUT_S
                        if getattr(self, "_aborted", False)
                        else CLOSE_WAIT_TIMEOUT_S
                    )
                    try:
                        self.returncode = self._proc.wait(timeout=wait_timeout)
                    except subprocess.TimeoutExpired:
                        self._close_timed_out = True
                        with _mask_stop_signals():
                            killed = False
                            with suppress(OSError):
                                killed = _kill_process_group(self._proc)
                            if killed:
                                self._killed = True
                            with suppress(subprocess.TimeoutExpired, OSError):
                                self.returncode = self._proc.wait(timeout=5)
                    except OSError:
                        self._wait_failed = True
            except BaseException:
                with _mask_stop_signals():
                    if not self._killed and self.returncode is None:
                        killed = False
                        with suppress(OSError):
                            killed = _kill_process_group(self._proc)
                        if killed:
                            self._killed = True
                    if self.returncode is None:
                        with suppress(subprocess.TimeoutExpired, OSError):
                            self.returncode = self._proc.wait(timeout=5)
                raise
            if self.returncode != 0:
                if (
                    not getattr(self, "_aborted", False)
                    and not self._killed
                    and not self._close_timed_out
                    and self.returncode is not None
                ):
                    category = self._read_error_category(timeout_s=1.0)
                    if category is not None:
                        self.last_error_category = category
                self.last_stderr = self._stderr_tail().strip()
        finally:
            with _mask_stop_signals():
                for stream_name in ("stdin", "stdout", "stderr"):
                    stream = getattr(self._proc, stream_name, None)
                    if stream is not None and not getattr(stream, "closed", True):
                        with suppress(OSError):
                            stream.close()


@contextmanager
def _open_robot_session(
    sdf: str, meta: dict[str, Any]
) -> Iterator[_RobotWorkerSession]:
    encoded_meta = json.dumps(meta, allow_nan=False)
    if len(encoded_meta.encode("utf-8")) > MAX_JSON_FILE_BYTES:
        raise ValueError(f"robot trial metadata exceeds {MAX_JSON_FILE_BYTES} bytes.")
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    stderr_file = None
    try:
        try:
            tmp_dir = tempfile.TemporaryDirectory(prefix="gazebo-robot-trial-")
            tmp_path = Path(tmp_dir.name)
            sdf_path = tmp_path / "world.sdf"
            meta_path = tmp_path / "meta.json"
            sdf_path.write_text(sdf, encoding="utf-8")
            meta_path.write_text(encoded_meta, encoding="utf-8")
            stderr_path = tmp_path / "worker.log"
            if meta.get("screencast"):
                extra_env = {"DISPLAY": ""}
                if not os.environ.get("LIBGL_ALWAYS_SOFTWARE"):
                    extra_env["LIBGL_ALWAYS_SOFTWARE"] = "1"
                env = _transport_env("screencast", extra_env)
            else:
                env = _transport_env("robot")
            stderr_file = stderr_path.open("w", encoding="utf-8")
        except (OSError, ValueError, TypeError):
            raise RuntimeError(
                "Gazebo robot worker setup failed (category=worker_setup_error)"
            ) from None
        proc = None
        try:
            with _mask_stop_signals() as newly_blocked:
                try:
                    proc = subprocess.Popen(
                        _linux_pdeathsig_command(
                            [
                                sys.executable,
                                "-m",
                                "livingproof_sim_gazebo._robot_worker",
                                str(sdf_path),
                                str(meta_path),
                            ],
                            unblock_signals=newly_blocked,
                        ),
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=stderr_file,
                        text=False,
                        env=env,
                        start_new_session=True,
                    )
                except (OSError, ValueError, TypeError):
                    raise RuntimeError(
                        "Gazebo robot worker could not be started "
                        "(category=worker_launch_error)"
                    ) from None
                session = _RobotWorkerSession(proc, stderr_path)
        except BaseException:
            if proc is not None:
                with _mask_stop_signals():
                    with suppress(OSError):
                        _kill_process_group(proc)
                    with suppress(subprocess.TimeoutExpired, OSError, ValueError):
                        proc.wait(timeout=5)
                    for stream_name in ("stdin", "stdout", "stderr"):
                        stream = getattr(proc, stream_name, None)
                        if stream is not None and not getattr(stream, "closed", True):
                            with suppress(OSError):
                                stream.close()
            raise
        aborted = True
        try:
            yield session
            aborted = False
        except BaseException:
            session.abort()
            raise
        finally:
            if aborted:
                session._aborted = True
            session.close()
    finally:
        with _mask_stop_signals():
            if stderr_file is not None:
                with suppress(OSError):
                    stderr_file.close()
            if tmp_dir is not None:
                with suppress(OSError):
                    tmp_dir.cleanup()


class GazeboSimulator:
    """Physics simulator registered as ``gazebo`` under ``livingproof.sims``.

    Implements both ``Simulator`` (open-loop probe runs when no ``robot_model``
    is supplied) and ``ControlledSimulator`` (``run_with_robot`` calling
    ``robot.control`` once per control period on a translated MJCF robot model).
    It never grades, never names a scenario, and never ends a trial on a
    scenario condition.
    """

    def __init__(self) -> None:
        self._ready = False
        self._world: tuple[dict[str, Any], str, str, str] | None = None
        self._validated_world: tuple[dict[str, Any], dict[str, Any], str] | None = None
        self._extension: dict[str, Any] | None = None
        self._sdf: str | None = None
        self._geometry: list[dict[str, Any]] = []
        self._gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
        self._radius = 0.0
        self._start_probe: list[float] = [0.0, 0.0, 0.0]
        self._start_name: str | None = None
        self._robot_model: dict[str, Any] | None = None
        self._setup_has_robot_model = False
        self._translated: mjcf_to_sdf.TranslatedRobot | None = None
        self._timestep = 0.0
        self._control_dt_s = DEFAULT_CONTROL_DT_S
        self._period_steps = 1
        self._media_dir: Path | None = None

    def setup(self, config: dict[str, Any]) -> None:
        """Translate ``config['world']`` (and optional ``robot_model``) to SDF.

        The config is first checked with livingproof-sim's ``validate_setup``, so an
        unknown key raises ``ContractValidationError``. A refused config leaves the
        earlier setup in place. Gazebo is not started here.
        """
        if not isinstance(config, Mapping):
            raise TypeError("setup config must be a mapping.")
        config = _snapshot_mappings(config)
        validate_setup(config)
        world_req = _world_request(config.get("world"))
        robot_model = _copy_robot_model(config.get("robot_model"))
        start = config.get("start")
        media_dir = screencast.media_dir(config.get("media_dir"))
        self._install(world_req, robot_model, start)
        self._setup_has_robot_model = robot_model is not None
        self._media_dir = media_dir

    def _install(
        self,
        world_req: tuple[dict[str, Any], str, str, str],
        robot_model: dict[str, Any] | None,
        start: str | None,
        *,
        validated: tuple[dict[str, Any], dict[str, Any], str] | None = None,
    ) -> None:
        if validated is not None:
            clean_spec, clean_extension, digest = validated
        else:
            spec, world_id, world_version, digest = world_req
            extension = realization.accept(
                spec, sha256=digest, world_id=world_id, content_version=world_version
            )
            clean_spec, clean_extension = realization._validate_and_snapshot(
                spec, extension
            )
        start_pose = _start_pose(clean_spec, start)
        timestep = float(clean_extension["physics"]["max_step_size"])
        gravity = tuple(float(v) for v in clean_extension["physics"]["gravity"])
        if robot_model is not None:
            translated = mjcf_to_sdf.translate_robot(robot_model, start_pose=start_pose)
            world_geom_names = {
                name
                for item in clean_spec["geometry"]
                for name in (
                    (
                        item["name"],
                        *(
                            step["name"]
                            for step in realization.stepped_ramp_steps(item)
                        ),
                    )
                    if realization.is_stepped_ramp(item)
                    else (item["name"],)
                )
            }
            for col in translated.colliders:
                if col["name"] in world_geom_names:
                    raise ContractValidationError(
                        f"robot collider name {col['name']!r} collides with world geometry.",
                        key="robot_model",
                    )
            raw_control_dt_s = robot_model["control_dt_s"]
            if (
                not realization._finite_number(raw_control_dt_s)
                or raw_control_dt_s <= 0.0
            ):
                raise ValueError(
                    f"control period {realization._safe_repr(raw_control_dt_s)} s "
                    "must be a finite positive number."
                )
            control_dt_s = float(raw_control_dt_s)
            period_steps = _period_steps(control_dt_s, timestep)
            sdf = realization._to_sdf_validated(
                clean_spec,
                clean_extension,
                probe=None,
                robot_sdf=translated.sdf,
                sha256=digest,
            )
            probe_start = [0.0, 0.0, 0.0]
        else:
            translated = None
            control_dt_s = DEFAULT_CONTROL_DT_S
            period_steps = _period_steps(control_dt_s, timestep)
            probe_start = realization.probe_start(
                clean_spec, clean_extension, start=start
            )
            sdf = realization._to_sdf_validated(
                clean_spec, clean_extension, probe=probe_start, sha256=digest
            )

        self._world = world_req
        self._validated_world = (clean_spec, clean_extension, digest)
        self._extension = copy.deepcopy(clean_extension)
        self._sdf = sdf
        self._geometry = copy.deepcopy(clean_spec["geometry"])
        self._gravity = (gravity[0], gravity[1], gravity[2])
        self._radius = float(clean_extension["probe"]["radius"])
        self._start_probe = probe_start
        self._start_name = start
        self._robot_model = robot_model
        self._translated = translated
        self._timestep = timestep
        self._control_dt_s = control_dt_s
        self._period_steps = period_steps
        self._ready = True

    def run(self, trial: dict[str, Any]) -> list[SimulationObservation]:
        """Step the world for ``trial['steps']`` control periods. No robot is called."""
        if not self._ready:
            raise RuntimeError("Simulator.setup() must be called before run().")
        if not isinstance(trial, Mapping):
            raise TypeError("trial must be a mapping.")
        trial = _snapshot_mappings(trial)
        validate_trial(trial)
        steps = _validate_steps(trial.get("steps", DEFAULT_LOOP_STEPS))
        if self._translated is not None:
            return self._execute_robot(steps, {}, None, trial)
        _validate_time_span(steps, self._period_steps, self._timestep)
        samples = _worker(self._sdf, steps, self._period_steps) if steps else []
        observations = []
        for step, position in enumerate([self._start_probe, *samples]):
            if not all(math.isfinite(value) for value in position):
                raise RuntimeError(f"non-finite probe state at control period {step}.")
            values: dict[str, Any] = {
                "base_pose": {
                    "position": [float(value) for value in position],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": _contacts(position, self._radius, self._geometry),
            }
            validate_values(values)
            time_s = round(step * self._period_steps * self._timestep, 9)
            observations.append(
                SimulationObservation(step=step, time_s=time_s, values=values)
            )
        return observations

    def run_with_robot(
        self, trial: dict[str, Any], robot: RobotController
    ) -> list[SimulationObservation]:
        """Step the world, calling ``robot.control`` once per control period."""
        if not self._ready:
            raise RuntimeError(
                "Simulator.setup() must be called before run_with_robot()."
            )
        if not isinstance(robot, RobotController):
            raise TypeError("robot must have model() and control(sensors, command).")
        if not isinstance(trial, Mapping):
            raise TypeError("trial must be a mapping.")
        trial = _snapshot_mappings(trial)
        validate_trial(trial)
        steps = _validate_steps(trial.get("steps", DEFAULT_LOOP_STEPS))
        raw_command = trial.get("command")
        command = {} if raw_command is None else raw_command
        if not isinstance(command, Mapping):
            raise TypeError("trial 'command' must be a mapping.")
        command_copy = copy.deepcopy(command)
        if not self._setup_has_robot_model:
            try:
                described = robot.model().to_config()
            except Exception as exc:
                raise TypeError(
                    "robot.model().to_config() must return the robot_model mapping."
                ) from exc
            if not isinstance(described, Mapping):
                _check_robots_own_model(described)
            described_snapshot = _snapshot_mappings(described)
            _check_robots_own_model(described_snapshot)
            own = _copy_robot_model(described_snapshot)
            if not _strict_equal(own, self._robot_model):
                assert self._world is not None
                self._install(
                    self._world,
                    own,
                    self._start_name,
                    validated=self._validated_world,
                )
        return self._execute_robot(steps, command_copy, robot, trial)

    def _execute_robot(
        self,
        steps: int,
        command: dict[str, Any],
        robot: RobotController | None,
        trial: dict[str, Any] | None = None,
    ) -> list[SimulationObservation]:
        _validate_time_span(steps, self._period_steps, self._timestep)
        assert self._sdf is not None and self._translated is not None
        meta = {
            "model_name": self._translated.model_name,
            "base_body": self._translated.base_body,
            "joints": list(self._translated.joints),
            "actuators": list(self._translated.actuators),
            "sensors": list(self._translated.sensors),
            "colliders": list(self._translated.colliders),
            "geometry": self._geometry,
            "gravity": list(self._gravity),
            "period_steps": self._period_steps,
            "timestep": self._timestep,
            "initial_joint_positions": dict(self._translated.initial_joint_positions),
            "initial_actuator_targets": dict(self._translated.initial_actuator_targets),
            "initial_link_states": copy.deepcopy(self._translated.initial_link_states),
        }
        observations: list[SimulationObservation] = []
        cast_name = (
            screencast.file_name(trial or {}) if self._media_dir is not None else None
        )
        sdf = self._sdf
        result_path: Path | None = None
        session_tmp: tempfile.TemporaryDirectory[str] | None = None
        try:
            if cast_name is not None:
                try:
                    session_tmp = tempfile.TemporaryDirectory(
                        prefix="gazebo-screencast-"
                    )
                    base0 = self._translated.initial_link_states[
                        self._translated.base_body
                    ]["pos"]
                    frames_dir = Path(session_tmp.name) / "frames"
                    frames_dir.mkdir()
                except (OSError, ValueError, TypeError):
                    raise RuntimeError(
                        "Gazebo screencast setup failed "
                        "(category=screencast_setup_error)"
                    ) from None
                sdf = screencast.add_camera(
                    sdf,
                    (float(base0[0]), float(base0[1]), float(base0[2])),
                    str(frames_dir),
                )
                assert self._media_dir is not None
                result_path = Path(session_tmp.name) / "media.json"
                meta["screencast"] = {
                    "media_dir": str(self._media_dir),
                    "file_name": cast_name,
                    "result_path": str(result_path),
                    "period_s": self._period_steps * self._timestep,
                    "frames_dir": str(frames_dir),
                }
            observations = self._robot_loop(sdf, meta, steps, command, robot)
            if cast_name is not None and result_path is not None and observations:
                reference = _read_media_result(result_path)
                if not _validate_media_reference(reference, expected_path=cast_name):
                    raise RuntimeError(
                        "Gazebo robot worker did not emit valid media metadata "
                        "(category=invalid_media_metadata)"
                    )
                last = observations[-1]
                updated_values = {**last.values, "media": [reference]}
                validate_values(updated_values)
                observations[-1] = SimulationObservation(
                    step=last.step,
                    time_s=last.time_s,
                    values=updated_values,
                )
        finally:
            if session_tmp is not None:
                with _mask_stop_signals(), suppress(OSError):
                    session_tmp.cleanup()
        return observations

    def _robot_loop(
        self,
        sdf: str,
        meta: dict[str, Any],
        steps: int,
        command: dict[str, Any],
        robot: RobotController | None,
    ) -> list[SimulationObservation]:
        observations: list[SimulationObservation] = []
        with _open_robot_session(sdf, meta) as session:
            values0 = session.read_observation()
            if "media" in values0:
                raise RuntimeError(
                    "Gazebo robot worker emitted unexpected media metadata "
                    "(category=invalid_media_metadata)"
                )
            validate_values(values0)
            observations.append(
                SimulationObservation(step=0, time_s=0.0, values=values0)
            )
            for tick in range(1, steps + 1):
                targets: dict[str, float] = {}
                if robot is not None:
                    sensors_in = copy.deepcopy(observations[-1].values)
                    try:
                        raw_returned = robot.control(sensors_in, copy.deepcopy(command))
                    except EndTrial:
                        break
                    returned = {} if raw_returned is None else raw_returned
                    if not isinstance(returned, Mapping):
                        raise TypeError(
                            "robot.control() must return a mapping of actuator targets."
                        )
                    targets_raw: dict[str, Any] = {}
                    raw_targets = (
                        list(dict.items(returned))
                        if isinstance(returned, dict)
                        else list(dict(returned).items())
                    )
                    for k, v in raw_targets:
                        if type(k) is not str:
                            raise ContractValidationError(
                                f"actuator target name must be a plain string, got {type(k).__name__}",
                                key=str.__str__(k) if isinstance(k, str) else None,
                            )
                        if isinstance(v, Decimal) and type(v) is not Decimal:
                            if not Decimal.is_finite(v):
                                v = Decimal("NaN")
                            else:
                                is_neg = Decimal.is_signed(v)
                                try:
                                    f_val = Decimal.__float__(v)
                                except ValueError:
                                    v = Decimal("NaN")
                                else:
                                    v = (
                                        f_val
                                        if math.isfinite(f_val)
                                        else Decimal("-1E+400" if is_neg else "1E+400")
                                    )
                        elif (
                            isinstance(v, int)
                            and not isinstance(v, bool)
                            and type(v) is not int
                        ):
                            raw_int = int.__index__(v)
                            try:
                                v = float(raw_int)
                            except OverflowError:
                                v = -(10**400) if raw_int < 0 else 10**400
                        elif isinstance(v, float) and type(v) is not float:
                            v = float.__float__(v)
                        elif isinstance(v, Fraction) and type(v) is not Fraction:
                            try:
                                num = int.__index__(
                                    Fraction._numerator.__get__(v, Fraction)
                                )
                                den = int.__index__(
                                    Fraction._denominator.__get__(v, Fraction)
                                )
                                v = float(Fraction(num, den))
                            except OverflowError:
                                v = -(10**400) if (num < 0) != (den < 0) else 10**400
                            except (
                                AttributeError,
                                TypeError,
                                ValueError,
                                ZeroDivisionError,
                            ):
                                v = Decimal("NaN")
                        elif (
                            isinstance(v, numbers.Real)
                            and not isinstance(v, bool)
                            and type(v) not in (int, float)
                        ):
                            try:
                                v = float(v)
                            except OverflowError:
                                try:
                                    is_neg = bool(v < 0)
                                except (ArithmeticError, TypeError, ValueError):
                                    is_neg = False
                                v = -(10**400) if is_neg else 10**400
                            except (TypeError, ValueError):
                                v = Decimal("NaN")
                        targets_raw[k] = v
                    validate_targets(targets_raw, self._robot_model)
                    targets = {k: float(v) for k, v in targets_raw.items()}
                values = session.step(targets)
                if "media" in values:
                    raise RuntimeError(
                        "Gazebo robot worker emitted unexpected media metadata "
                        "(category=invalid_media_metadata)"
                    )
                validate_values(values)
                time_s = round(tick * self._period_steps * self._timestep, 9)
                observations.append(
                    SimulationObservation(step=tick, time_s=time_s, values=values)
                )
        rc = getattr(session, "returncode", None)
        killed = bool(getattr(session, "_killed", False))
        close_timed_out = bool(getattr(session, "_close_timed_out", False))
        wait_failed = bool(getattr(session, "_wait_failed", False))
        context = " while finishing screencast" if meta.get("screencast") else ""
        if killed or close_timed_out:
            detail = f" (rc={rc})" if rc is not None else ""
            reason = (
                "was force-killed after timeout"
                if killed
                else "timed out during shutdown (force-kill not confirmed)"
            )
            raise RuntimeError(
                f"Gazebo robot worker {reason}{detail}{context} "
                "(category=worker_timeout)"
            )
        if wait_failed and rc is None:
            raise RuntimeError(
                f"Gazebo robot worker exit status could not be confirmed{context} "
                "(category=worker_exit)"
            )
        if rc not in (None, 0):
            category = getattr(session, "last_error_category", None) or "worker_exit"
            raise RuntimeError(
                f"Gazebo robot worker exited with rc={rc}{context} "
                f"(category={category})"
            )
        return observations

    def stop(self) -> None:
        """Release the translated world. A second call does nothing."""
        self._ready = False
        self._world = None
        self._validated_world = None
        self._extension = None
        self._sdf = None
        self._geometry = []
        self._robot_model = None
        self._setup_has_robot_model = False
        self._translated = None
        self._start_name = None
        self._media_dir = None


def _snapshot_mappings(value: Any) -> Any:
    """Recursively snapshot container objects into plain objects."""
    memo: dict[int, Any] = {}
    keepalive: list[Any] = []
    stack_pos: dict[int, int] = {}
    active_tuple_positions: list[int] = []

    def _walk(item: Any, depth: int) -> Any:
        if isinstance(item, Mapping):
            obj_id = id(item)
            if obj_id in memo:
                if (
                    obj_id in stack_pos
                    and active_tuple_positions
                    and stack_pos[obj_id] <= active_tuple_positions[-1]
                ):
                    raise ValueError("cyclic container cannot be snapshotted")
                return memo[obj_id]
            keepalive.append(item)
            raw_items = (
                list(dict.items(item))
                if isinstance(item, dict)
                else list(dict(item).items())
            )
            out: dict[Any, Any] = {}
            memo[obj_id] = out
            stack_pos[obj_id] = depth
            try:
                for k, v in raw_items:
                    if isinstance(k, str) and type(k) is not str:
                        raise ValueError("mapping keys must be plain strings")
                    snap_k = (
                        _walk(k, depth + 1) if isinstance(k, (tuple, frozenset)) else k
                    )
                    if isinstance(snap_k, (tuple, frozenset)):
                        key_stack = [snap_k]
                        while key_stack:
                            cur = key_stack.pop()
                            elems = (
                                tuple.__iter__(cur)
                                if isinstance(cur, tuple)
                                else frozenset.__iter__(cur)
                            )
                            for elem in elems:
                                if isinstance(elem, str) and type(elem) is not str:
                                    raise ValueError(
                                        "mapping keys must be plain strings"
                                    )
                                if isinstance(elem, (tuple, frozenset)):
                                    key_stack.append(elem)
                    try:
                        collides = snap_k in out
                    except TypeError as exc:
                        raise ValueError(
                            "mapping key is not hashable after snapshotting"
                        ) from exc
                    if collides:
                        raise ValueError("mapping keys collide after snapshotting")
                    out[snap_k] = _walk(v, depth + 1)
            finally:
                stack_pos.pop(obj_id, None)
            return out
        if isinstance(item, list):
            obj_id = id(item)
            if obj_id in memo:
                if (
                    obj_id in stack_pos
                    and active_tuple_positions
                    and stack_pos[obj_id] <= active_tuple_positions[-1]
                ):
                    raise ValueError("cyclic container cannot be snapshotted")
                return memo[obj_id]
            keepalive.append(item)
            items = list(list.__iter__(item))
            out_list: list[Any] = []
            memo[obj_id] = out_list
            stack_pos[obj_id] = depth
            try:
                out_list.extend(_walk(elem, depth + 1) for elem in items)
            finally:
                stack_pos.pop(obj_id, None)
            return out_list
        if isinstance(item, deque):
            obj_id = id(item)
            if obj_id in memo:
                if (
                    obj_id in stack_pos
                    and active_tuple_positions
                    and stack_pos[obj_id] <= active_tuple_positions[-1]
                ):
                    raise ValueError("cyclic container cannot be snapshotted")
                return memo[obj_id]
            keepalive.append(item)
            items = list(deque.__iter__(item))
            out_deque: deque[Any] = deque(maxlen=deque.maxlen.__get__(item))
            memo[obj_id] = out_deque
            stack_pos[obj_id] = depth
            try:
                out_deque.extend(_walk(elem, depth + 1) for elem in items)
            finally:
                stack_pos.pop(obj_id, None)
            return out_deque
        if isinstance(item, tuple):
            obj_id = id(item)
            if obj_id in memo:
                return memo[obj_id]
            if obj_id in stack_pos:
                raise ValueError("cyclic container cannot be snapshotted")
            keepalive.append(item)
            stack_pos[obj_id] = depth
            active_tuple_positions.append(depth)
            try:
                snap = tuple(_walk(elem, depth + 1) for elem in tuple.__iter__(item))
            finally:
                active_tuple_positions.pop()
                stack_pos.pop(obj_id, None)
            memo[obj_id] = snap
            return snap
        if isinstance(item, frozenset):
            obj_id = id(item)
            if obj_id in memo:
                return memo[obj_id]
            if obj_id in stack_pos:
                raise ValueError("cyclic container cannot be snapshotted")
            keepalive.append(item)
            stack_pos[obj_id] = depth
            active_tuple_positions.append(depth)
            try:
                try:
                    snap_fs = frozenset(
                        _walk(elem, depth + 1) for elem in frozenset.__iter__(item)
                    )
                except TypeError as exc:
                    raise ValueError(
                        "frozenset element is not hashable after snapshotting"
                    ) from exc
            finally:
                active_tuple_positions.pop()
                stack_pos.pop(obj_id, None)
            memo[obj_id] = snap_fs
            return snap_fs
        if isinstance(item, bytearray):
            return bytearray(bytearray.__getitem__(item, slice(None)))
        if isinstance(item, set):
            return set.copy(item)
        return item

    try:
        return _walk(value, 0)
    except RecursionError as exc:
        raise ValueError("container nesting depth exceeded") from exc


def _strict_key(key: Any) -> tuple[bool, Any]:
    """Return ``(True, tagged_key)`` for exact JSON/tuple key types, else ``(False, None)``."""
    t = type(key)
    if t is str:
        return True, (str, str.__str__(key))
    if t is bool:
        return True, (bool, key)
    if t is int:
        return True, (int, int.__index__(key))
    if t is float:
        if not math.isfinite(key):
            return False, None
        return True, (float, float(key))
    if t is Decimal:
        if not Decimal.is_finite(key):
            return False, None
        return True, (Decimal, key)
    if key is None:
        return True, (type(None), None)
    if t is tuple:
        parts = []
        for elem in tuple.__iter__(key):
            ok, tagged = _strict_key(elem)
            if not ok:
                return False, None
            parts.append(tagged)
        return True, (tuple, tuple(parts))
    return False, None


def _strict_equal(left: Any, right: Any) -> bool:
    """Compare JSON-like structures with exact types for both keys and values."""
    if type(left) is not type(right):
        return False
    t = type(left)
    try:
        if t is dict:
            left_items = list(dict.items(left))
            right_items = list(dict.items(right))
            if len(left_items) != len(right_items):
                return False
            right_map: dict[Any, Any] = {}
            for rk, rv in right_items:
                ok, tagged = _strict_key(rk)
                if not ok or tagged in right_map:
                    return False
                right_map[tagged] = rv
            for lk, lv in left_items:
                ok, tagged = _strict_key(lk)
                if not ok or tagged not in right_map:
                    return False
                if not _strict_equal(lv, right_map[tagged]):
                    return False
            return True
        if t is list:
            return len(left) == len(right) and all(
                _strict_equal(a, b) for a, b in zip(left, right, strict=True)
            )
        if t is tuple:
            return len(left) == len(right) and all(
                _strict_equal(a, b) for a, b in zip(left, right, strict=True)
            )
        if t is bool:
            return left is right
        if t is int:
            return int.__eq__(left, right)
        if t is float:
            return float.__eq__(left, right)
        if t is str:
            return str.__eq__(left, right)
        if t is Decimal:
            if not Decimal.is_finite(left) or not Decimal.is_finite(right):
                return False
            return Decimal.__eq__(left, right)
        if t is Fraction:
            return int.__eq__(left._numerator, right._numerator) and int.__eq__(
                left._denominator, right._denominator
            )
        if isinstance(left, (str, int, float, Decimal, Fraction, Mapping, list, tuple)):
            return False
        return bool(left == right)
    except RecursionError:
        return False


def _copy_robot_model(robot_model: Any) -> dict[str, Any] | None:
    if robot_model is None:
        return None
    if not isinstance(robot_model, Mapping):
        raise TypeError("robot_model must be a mapping.")
    raw_model = (
        dict(dict.items(robot_model))
        if isinstance(robot_model, dict)
        else dict(robot_model)
    )
    copied = copy.deepcopy(raw_model)
    if isinstance(copied.get("actuators"), tuple):
        copied["actuators"] = list(copied["actuators"])
    if isinstance(copied.get("sensors"), tuple):
        copied["sensors"] = list(copied["sensors"])
    return copied


def _check_robots_own_model(described: Any) -> None:
    if not isinstance(described, Mapping):
        raise ContractValidationError(
            "robot.model().to_config() must return the robot_model mapping.",
            key="robot_model",
        )
    validate_setup(
        {
            "trial": "robot-model-check",
            "world": None,
            "robot": None,
            "robot_model": described,
        }
    )


def _start_pose(
    spec: dict[str, Any], start: str | None
) -> tuple[float, float, float] | tuple[float, float, float, float] | None:
    if start is None:
        return None
    if type(start) is not str:
        raise ContractValidationError(
            f"world {realization._safe_repr(spec.get('id'))} has no pose place named "
            f"{realization._safe_repr(start)}.",
            key="start",
        )
    places = spec.get("places", [])
    if not isinstance(places, list):
        raise ContractValidationError(
            f"world {realization._safe_repr(spec.get('id'))} places must be a list.",
            key="start",
        )
    for place in places:
        if not isinstance(place, dict):
            continue
        place_name = place.get("name")
        if type(place_name) is str and place_name == start:
            place_type = place.get("type")
            if type(place_type) is not str or place_type != "pose":
                raise ContractValidationError(
                    f"world place {realization._safe_repr(start)} is not a pose place.",
                    key="start",
                )
            pos_vals = realization._safe_vec(place.get("position"), 3, exact=True)
            raw_yaw = place.get("yaw_deg", 0.0)
            yaw = (
                realization._safe_float(raw_yaw)
                if realization._number(raw_yaw)
                else None
            )
            if pos_vals is None:
                raise ContractValidationError(
                    f"world place {realization._safe_repr(start)} has invalid position.",
                    key="start",
                )
            if yaw is None:
                raise ContractValidationError(
                    f"world place {realization._safe_repr(start)} has invalid yaw_deg.",
                    key="start",
                )
            if pos_vals[2] != 0.0:
                return (pos_vals[0], pos_vals[1], pos_vals[2], yaw)
            return (pos_vals[0], pos_vals[1], yaw)
    raise ContractValidationError(
        f"world {realization._safe_repr(spec.get('id'))} has no pose place named "
        f"{realization._safe_repr(start)}.",
        key="start",
    )


def _world_request(world: Any) -> tuple[dict[str, Any], str, str, str]:
    """The contract's ``world`` value, as the realization consumes it.

    An id and version alone are refused: this simulator never opens or fetches a world.
    """
    world_dict = (
        dict(dict.items(world))
        if isinstance(world, dict)
        else (dict(world) if isinstance(world, Mapping) else None)
    )
    if world_dict is None or "spec" not in world_dict or "sha256" not in world_dict:
        raise ValueError(
            "setup config 'world' must include the parsed world spec as 'spec' and the "
            "sha256 of the file the caller parsed as 'sha256'. This simulator does not "
            "fetch or substitute a world."
        )
    spec = world_dict["spec"]
    if not isinstance(spec, Mapping):
        raise TypeError("world 'spec' must be the parsed world document.")
    spec = copy.deepcopy(
        dict(dict.items(spec)) if isinstance(spec, dict) else dict(spec)
    )
    world_id = world_dict.get("id", spec.get("id"))
    world_version = world_dict.get("version", spec.get("content_version"))
    return spec, world_id, world_version, world_dict["sha256"]


def _validate_steps(steps: Any) -> int:
    if type(steps) is not int or steps < 0:
        raise ValueError("trial 'steps' must be a non-negative integer.")
    if steps > realization.MAX_UINT64:
        raise ValueError(
            f"trial 'steps' {realization._safe_repr(steps)} exceeds uint64 limit "
            f"({realization.MAX_UINT64})."
        )
    return steps


def _validate_time_span(steps: int, period_steps: int, timestep: float) -> None:
    total_steps = steps * period_steps
    if total_steps > realization.MAX_UINT64:
        raise ValueError(
            "trial 'steps' times realized steps per control period exceeds uint64 "
            f"limit ({realization.MAX_UINT64})."
        )
    if steps == 0:
        return
    try:
        total_time = total_steps * timestep
        rounded_time = round(total_time, 9)
        is_finite = math.isfinite(total_time) and math.isfinite(rounded_time)
    except OverflowError as exc:
        raise ValueError(
            f"trial duration for {steps} steps is not finite float seconds."
        ) from exc
    if not is_finite:
        raise ValueError(
            f"trial duration for {steps} steps is not finite float seconds."
        )


def _period_steps(control_dt_s: float, timestep: float) -> int:
    dt_text = realization._safe_repr(control_dt_s)
    ts_text = realization._safe_repr(timestep)
    if not realization._finite_number(control_dt_s) or not realization._finite_number(
        timestep
    ):
        raise ValueError(
            f"control period {dt_text} s and realized timestep {ts_text} s "
            "must be finite positive numbers."
        )
    if control_dt_s <= 0.0 or timestep <= 0.0:
        raise ValueError(
            f"control period {dt_text} s and realized timestep {ts_text} s "
            "must be finite positive numbers."
        )
    try:
        ratio = control_dt_s / timestep
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError(
            f"control period {dt_text} s is not a finite positive multiple of "
            f"the realized timestep {ts_text} s."
        ) from exc
    if not math.isfinite(ratio):
        raise ValueError(
            f"control period {dt_text} s is not a finite positive multiple of "
            f"the realized timestep {ts_text} s."
        )
    count = round(ratio)
    if count < 1 or count > realization.MAX_UINT64:
        raise ValueError(
            f"control period {dt_text} s is not a uint64 positive multiple of "
            f"the realized timestep {ts_text} s."
        )
    try:
        reconstructed = count * timestep
    except OverflowError as exc:
        raise ValueError(
            f"control period {dt_text} s is not a finite positive multiple of "
            f"the realized timestep {ts_text} s."
        ) from exc
    if not math.isfinite(reconstructed) or not math.isclose(
        reconstructed, control_dt_s, rel_tol=1e-9, abs_tol=0.0
    ):
        raise ValueError(
            f"control period {dt_text} s is not a positive multiple of the "
            f"realized timestep {ts_text} s."
        )
    return count


def _read_media_result(path: Path) -> dict[str, Any] | None:
    """The worker's media reference, or None when it recorded no frame."""
    try:
        data = _strict_json_loads(
            _read_regular_file_text(path, max_bytes=MAX_JSON_FILE_BYTES)
        )
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


_MEDIA_REF_KEYS = frozenset(
    {
        "role",
        "path",
        "media_type",
        "codec",
        "sha256",
        "bytes",
        "width",
        "height",
        "frames",
        "duration_s",
    }
)
_HEX_LOWER = frozenset("0123456789abcdef")


def _validate_media_reference(
    reference: dict[str, Any] | None, *, expected_path: str
) -> bool:
    """Return True only when reference matches screencast.Encoder.finish() output."""
    if not isinstance(reference, dict):
        return False
    # Reads raw dict storage directly via dict.items(); runtime _read_media_result()
    # always supplies an exact dict via _strict_json_loads(), while set(reference)
    # also catches overridden __iter__ returning spoofed keys.
    raw_items = list(dict.items(reference))
    if (
        len(raw_items) != len(_MEDIA_REF_KEYS)
        or not all(type(key) is str for key, _ in raw_items)
        or {key for key, _ in raw_items} != _MEDIA_REF_KEYS
        or set(reference) != _MEDIA_REF_KEYS
    ):
        return False
    snapshot = dict(raw_items)
    role = snapshot["role"]
    path = snapshot["path"]
    media_type = snapshot["media_type"]
    codec = snapshot["codec"]
    sha256 = snapshot["sha256"]
    if (
        type(role) is not str
        or role != "video"
        or type(path) is not str
        or path != expected_path
        or type(media_type) is not str
        or media_type != screencast.MEDIA_TYPE
        or type(codec) is not str
        or codec != screencast.CODEC
        or type(sha256) is not str
        or len(sha256) != 64
        or any(ch not in _HEX_LOWER for ch in sha256)
    ):
        return False
    size = snapshot["bytes"]
    width = snapshot["width"]
    height = snapshot["height"]
    frames = snapshot["frames"]
    duration_s = snapshot["duration_s"]
    if type(size) is not int or size <= 0:
        return False
    if type(width) is not int or width != screencast.WIDTH:
        return False
    if type(height) is not int or height != screencast.HEIGHT:
        return False
    if type(frames) is not int or frames < 1:
        return False
    if type(duration_s) not in (int, float):
        return False
    try:
        duration_f = float(duration_s)
    except OverflowError:
        return False
    return math.isfinite(duration_f) and duration_f >= 0.0


_PROBE_CONTACT_TOL = 1e-6


def _point_box_within_probe_tol(
    centre: list[float], prim: dict[str, Any], radius: float, tol: float
) -> tuple[bool, float]:
    """Exact Fraction check for ``radius - signed_distance(centre, prim) >= -tol``."""
    p_vals = realization._safe_vec(centre, 3, exact=True)
    c_vals = realization._safe_vec(prim["centre"], 3, exact=True)
    s_vals = realization._safe_vec(prim["size"], 3, exact=True)
    quat = prim.get("quat", realization._IDENTITY_QUAT)
    q_vals = realization._safe_vec(quat, 4, exact=True)
    radius_f = realization._safe_float(radius) if realization._number(radius) else None
    tol_f_val = realization._safe_float(tol) if realization._number(tol) else None
    if (
        radius_f is None
        or radius_f < 0.0
        or tol_f_val is None
        or p_vals is None
        or c_vals is None
        or s_vals is None
        or q_vals is None
    ):
        return (False, math.nan)
    if any(s < 0.0 for s in s_vals):
        return (False, math.nan)
    margins = realization._point_box_margins_fraction(
        (Fraction(p_vals[0]), Fraction(p_vals[1]), Fraction(p_vals[2])),  # type: ignore[arg-type]
        c_vals,  # type: ignore[arg-type]
        s_vals,  # type: ignore[arg-type]
        q_vals,  # type: ignore[arg-type]
    )
    rad_f = Fraction(radius_f)
    tol_f = Fraction(tol_f_val)
    if all(m >= 0 for m in margins):
        depth_f = rad_f + min(margins)
        if depth_f < -tol_f:
            return (False, math.nan)
        try:
            depth = float(depth_f)
        except OverflowError:
            return (False, math.nan)
        return (True, max(0.0, depth)) if math.isfinite(depth) else (False, math.nan)
    excess = tuple(max(Fraction(0), -m) for m in margins)
    dist_sq = excess[0] * excess[0] + excess[1] * excess[1] + excess[2] * excess[2]
    threshold = rad_f + tol_f
    if threshold < 0 or dist_sq > threshold * threshold:
        return (False, math.nan)
    if rad_f <= 0 or dist_sq >= rad_f * rad_f:
        return (True, 0.0)
    nonzero = [e for e in excess if e > 0]
    if len(nonzero) == 1:
        depth_f = rad_f - nonzero[0]
    else:
        rad_sq = rad_f * rad_f
        denom_approx = 1.0 + math.sqrt(float(dist_sq / rad_sq))
        depth_f = (rad_sq - dist_sq) / (rad_f * Fraction(denom_approx))
    try:
        depth = float(depth_f)
    except OverflowError:
        return (False, math.nan)
    return (True, max(0.0, depth)) if math.isfinite(depth) else (False, math.nan)


def _contacts(
    centre: list[float], radius: float, geometry: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Probe contacts with world geometry, from the sampled centre and world spec.

    Depth is the sphere's penetration into the solid (0 when only touching). The pair is
    sorted. Stepped ramps report the deepest contact under the ramp's declared name.
    """
    found = []
    radius_f = realization._safe_float(radius) if realization._number(radius) else None
    if radius_f is None or radius_f < 0.0:
        return found
    for item in geometry:
        best_depth: float | None = None
        for prim in realization.geometry_primitives([item]):
            distance, dist_err = realization._point_box_signed_distance_with_err(
                centre, prim
            )
            if not math.isfinite(distance):
                continue
            depth = radius_f - distance
            err_depth = abs(realization._two_sum_err(radius_f, -distance))
            depth_err = (
                dist_err + err_depth
                if math.isfinite(dist_err) and math.isfinite(err_depth)
                else math.inf
            )
            depth_guard = 4.0 * depth_err + 4.0 * sys.float_info.min
            sum_tol = depth + _PROBE_CONTACT_TOL
            err_sum_tol = abs(realization._two_sum_err(depth, _PROBE_CONTACT_TOL))
            tol_err = (
                depth_err + err_sum_tol
                if math.isfinite(depth_err) and math.isfinite(err_sum_tol)
                else math.inf
            )
            guard = max(
                1e-9 * max(_PROBE_CONTACT_TOL, abs(radius_f), abs(distance))
                + 4.0 * sys.float_info.min,
                4.0 * tol_err + 4.0 * sys.float_info.min,
            )
            if (
                not math.isfinite(depth)
                or not math.isfinite(sum_tol)
                or not math.isfinite(depth_guard)
                or not math.isfinite(guard)
                or abs(sum_tol) <= guard
                or (
                    depth_err > 0.0
                    and (
                        abs(depth) <= depth_guard
                        or (depth > 0.0 and 4.0 * depth_err > 1e-10 * depth)
                    )
                )
                or 0.0 < abs(radius_f) < sys.float_info.min
                or 0.0 < abs(distance) < sys.float_info.min
            ):
                hit, exact_depth = _point_box_within_probe_tol(
                    centre, prim, radius_f, _PROBE_CONTACT_TOL
                )
                if (
                    hit
                    and math.isfinite(exact_depth)
                    and (best_depth is None or exact_depth > best_depth)
                ):
                    best_depth = exact_depth
                continue
            if depth >= -_PROBE_CONTACT_TOL and (
                best_depth is None or depth > best_depth
            ):
                best_depth = depth
        if best_depth is not None:
            geom_a, geom_b = sorted((PROBE, item["name"]))
            found.append(
                {"geom_a": geom_a, "geom_b": geom_b, "depth": max(0.0, best_depth)}
            )
    found.sort(key=lambda item: (item["geom_a"], item["geom_b"], item["depth"]))
    return found


def _read_bounded_worker_stdout(
    proc: subprocess.Popen[Any], timeout_s: float, max_bytes: int
) -> str:
    """Read trial worker stdout up to ``max_bytes`` within ``timeout_s``."""
    raw = _shared_read_bounded_worker_stdout(
        proc, timeout_s, max_bytes, label="trial worker"
    )
    return raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw


def _worker(sdf: str, periods: int, period_steps: int) -> list[list[float]]:
    request = json.dumps(
        {"periods": periods, "period_steps": period_steps}, allow_nan=False
    )
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        try:
            tmp_dir = tempfile.TemporaryDirectory(prefix="gazebo-trial-")
            path = Path(tmp_dir.name) / "world.sdf"
            path.write_text(sdf, encoding="utf-8")
            env = _transport_env("trial")
        except (OSError, ValueError, TypeError):
            raise RuntimeError(
                "Gazebo trial worker setup failed (category=trial_worker_setup_error)"
            ) from None
        proc = None
        try:
            try:
                with _mask_stop_signals() as newly_blocked:
                    try:
                        proc = subprocess.Popen(
                            _linux_pdeathsig_command(
                                [
                                    sys.executable,
                                    "-m",
                                    "livingproof_sim_gazebo._trial_worker",
                                    str(path),
                                    request,
                                ],
                                unblock_signals=newly_blocked,
                            ),
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            text=False,
                            env=env,
                            start_new_session=True,
                        )
                    except (OSError, ValueError, TypeError):
                        raise RuntimeError(
                            "Gazebo trial worker could not be started "
                            "(category=trial_worker_launch_error)"
                        ) from None
                raw_stdout = _shared_read_bounded_worker_stdout(
                    proc, WORKER_TIMEOUT_S, MAX_IPC_LINE_BYTES, label="trial worker"
                )
            except subprocess.TimeoutExpired:
                if proc is not None:
                    with _mask_stop_signals():
                        with suppress(OSError):
                            _kill_process_group(proc)
                        with suppress(
                            subprocess.TimeoutExpired, OSError, ValueError, UnicodeError
                        ):
                            proc.wait(timeout=5)
                raise RuntimeError(
                    f"Gazebo trial worker timed out after {WORKER_TIMEOUT_S:.0f}s "
                    "(category=trial_worker_timeout)"
                ) from None
            except (OSError, ValueError, UnicodeError):
                if proc is not None:
                    with _mask_stop_signals():
                        with suppress(OSError):
                            _kill_process_group(proc)
                        with suppress(
                            subprocess.TimeoutExpired, OSError, ValueError, UnicodeError
                        ):
                            proc.wait(timeout=5)
                raise RuntimeError(
                    "Gazebo trial worker I/O failed (category=trial_worker_io_error)"
                ) from None
            except BaseException:
                if proc is not None:
                    with _mask_stop_signals():
                        with suppress(OSError):
                            _kill_process_group(proc)
                        with suppress(
                            subprocess.TimeoutExpired, OSError, ValueError, UnicodeError
                        ):
                            proc.wait(timeout=5)
                raise
        finally:
            if proc is not None:
                with _mask_stop_signals():
                    for stream_name in ("stdout", "stderr"):
                        stream = getattr(proc, stream_name, None)
                        if stream is not None and not getattr(stream, "closed", True):
                            with suppress(OSError):
                                stream.close()
    finally:
        with _mask_stop_signals():
            if tmp_dir is not None:
                with suppress(OSError):
                    tmp_dir.cleanup()
    if proc.returncode != 0:
        raise RuntimeError(
            f"Gazebo trial worker failed "
            f"(category=trial_worker_exit, rc={proc.returncode})"
        )
    if isinstance(raw_stdout, (bytes, bytearray)):
        try:
            stdout = raw_stdout.decode("utf-8")
        except UnicodeDecodeError:
            raise RuntimeError(
                "Gazebo trial worker I/O failed (category=trial_worker_io_error)"
            ) from None
    else:
        stdout = raw_stdout
    lines = [line for line in _split_ascii_lines(stdout) if line.strip(" \t")]
    if not lines:
        raise RuntimeError(
            f"Gazebo trial worker returned no output "
            f"(category=trial_worker_no_output, rc={proc.returncode})"
        )
    try:
        data = _strict_json_loads(lines[-1])
    except ValueError:
        raise RuntimeError(
            "Gazebo trial worker returned invalid JSON "
            "(category=trial_worker_invalid_json)"
        ) from None
    if not isinstance(data, dict) or not isinstance(data.get("samples"), list):
        raise RuntimeError(  # noqa: TRY004 -- preserve worker RuntimeError contract
            "Gazebo trial worker returned invalid JSON payload "
            "(category=trial_worker_invalid_json)"
        )
    samples = data["samples"]
    if len(samples) != periods:
        raise RuntimeError(
            f"expected {periods} samples, got {len(samples)} "
            "(category=trial_worker_invalid_json)"
        )
    for sample in samples:
        valid_sample = isinstance(sample, list) and len(sample) == 3
        if valid_sample:
            for v in sample:
                if not isinstance(v, (int, float)) or isinstance(v, bool):
                    valid_sample = False
                    break
                try:
                    if not math.isfinite(v):
                        valid_sample = False
                        break
                except OverflowError:
                    valid_sample = False
                    break
        if not valid_sample:
            raise RuntimeError(
                "Gazebo trial worker returned invalid sample entry "
                "(category=trial_worker_invalid_json)"
            )
    return samples
