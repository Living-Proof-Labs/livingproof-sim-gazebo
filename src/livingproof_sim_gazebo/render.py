# SPDX-License-Identifier: Apache-2.0
"""Capture one Gazebo camera frame through a finite headless OGRE2 run."""

import hashlib
import os
import signal
import subprocess
import tempfile
import time
import uuid
from contextlib import ExitStack, suppress
from pathlib import Path
from xml.sax.saxutils import escape

from livingproof_sim_gazebo._worker_errors import (
    PNG_IEND as _PNG_IEND,  # noqa: F401 -- retained for tests
)
from livingproof_sim_gazebo._worker_errors import (
    PNG_SIGNATURE as _PNG_SIGNATURE,  # noqa: F401 -- retained for tests
)
from livingproof_sim_gazebo._worker_errors import (
    classify_png,
    linux_pdeathsig_command,
    mask_stop_signals,
    read_regular_file_bytes,
    read_tail_text,
    signal_process_group,
    write_atomic_bytes,
)

MAX_RENDER_PNG_BYTES = 16 * 1024 * 1024
RENDER_SIZE = (320, 240)


class RenderInterrupted(Exception):
    def __init__(self, number):
        self.number = number


def _sleep_until(duration: float, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if not (remaining > 0):
        return
    time.sleep(min(duration, remaining))


def _classify_png(
    frame_bytes: bytes,
    *,
    max_bytes: int | None = None,
    expected_size: tuple[int, int] | None = None,
) -> str:
    """Return 'valid', 'incomplete', or 'invalid' with strict PNG chunk and zlib checks."""
    return classify_png(frame_bytes, max_bytes=max_bytes, expected_size=expected_size)


def _try_read_complete_frame(
    frames: Path, output: Path, deadline: float, *, allow_wait: bool = True
) -> str | None:
    """Scan rendered PNGs, returning the digest when valid or None while incomplete."""
    waited = False
    while True:
        images = sorted(frames.glob("*.png"))
        saw_invalid_png = False
        saw_incomplete_png = False
        saw_non_empty = False
        for image in images:
            if not (deadline > time.monotonic()):
                raise TimeoutError(
                    "Gazebo camera did not produce a frame before the deadline"
                )
            try:
                frame_bytes = read_regular_file_bytes(
                    image, max_bytes=MAX_RENDER_PNG_BYTES, follow_symlinks=False
                )
            except ValueError:
                saw_non_empty = True
                saw_invalid_png = True
                continue
            except OSError:
                continue
            if not frame_bytes:
                continue
            saw_non_empty = True
            state = _classify_png(
                frame_bytes,
                max_bytes=MAX_RENDER_PNG_BYTES,
                expected_size=RENDER_SIZE,
            )
            if state == "valid":
                if not (deadline > time.monotonic()):
                    raise TimeoutError(
                        "Gazebo camera did not produce a frame before the deadline"
                    )
                write_atomic_bytes(output, frame_bytes, deadline=deadline)
                return hashlib.sha256(frame_bytes).hexdigest()
            if state == "incomplete":
                saw_incomplete_png = True
            else:
                saw_invalid_png = True
        if not saw_non_empty:
            return None
        if allow_wait and not waited:
            # ImageSaver writes synchronously; wait briefly for the write to finish.
            waited = True
            _sleep_until(0.2, deadline)
            continue
        if saw_invalid_png and not saw_incomplete_png:
            raise RuntimeError(
                f"camera output was not a PNG (must be a valid {RENDER_SIZE[0]}x{RENDER_SIZE[1]} "
                f"PNG up to {MAX_RENDER_PNG_BYTES} bytes). Check OGRE2/EGL rendering or omit "
                "--render-output for physics-only runs."
            )
        return None


def capture(output: Path, deadline: float) -> str:
    try:
        template = (Path(__file__).parent / "models/render.sdf").read_text(
            encoding="utf-8"
        )
    except OSError as exc:
        if exc.errno is not None and exc.strerror is not None:
            raise OSError(
                exc.errno,
                f"cannot read models/render.sdf: {exc.strerror}",
                exc.filename,
            ) from exc
        raise OSError(f"cannot read models/render.sdf: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"cannot read models/render.sdf: {exc}") from exc
    topic = "/world/falling/model/camera/link/camera_link/sensor/camera/image"
    if not (deadline > time.monotonic()):
        raise TimeoutError("Gazebo camera did not produce a frame before the deadline")
    processes = []
    spawning = False
    cleaning_up = False
    stopped_signal = None
    max_topic_restarts = 5

    def interrupt(number, _frame):
        nonlocal cleaning_up, stopped_signal
        if spawning:
            if stopped_signal is None:
                stopped_signal = number
            return
        if cleaning_up:
            return
        cleaning_up = True
        raise RenderInterrupted(number)

    def _spawn_tracked(factory, replace_index=None):
        nonlocal spawning
        spawning = True
        try:
            with mask_stop_signals() as newly_blocked:
                proc = factory(newly_blocked)
                if replace_index is None:
                    processes.append(proc)
                else:
                    processes[replace_index] = proc
        except BaseException:
            if stopped_signal is not None:
                raise RenderInterrupted(stopped_signal) from None
            raise
        finally:
            spawning = False
        if stopped_signal is not None:
            raise RenderInterrupted(stopped_signal)

    previous = {}
    tmp_dir = None
    try:
        with mask_stop_signals():
            for number in (signal.SIGINT, signal.SIGTERM):
                prev_handler = signal.getsignal(number)
                if prev_handler is signal.SIG_IGN or prev_handler is None:
                    continue
                previous_handler = prev_handler
                signal.signal(number, interrupt)
                previous[number] = previous_handler
            try:
                tmp_dir = tempfile.TemporaryDirectory(prefix="gazebo-render-")
            except OSError as exc:
                raise OSError(
                    f"cannot prepare temporary render directory: {exc}"
                ) from exc
        root = Path(tmp_dir.name)
        frames = root / "frames"
        try:
            frames.mkdir()
            frames_text = str(frames)
            frames_text.encode("utf-8")
            if any(
                (ord(ch) < 0x20 and ch not in "\t\n\r") or ch in ("\ufffe", "\uffff")
                for ch in frames_text
            ):
                raise ValueError("path contains XML-invalid control characters")
            world = root / "render.sdf"
            world.write_text(
                template.replace("__FRAME_DIRECTORY__", escape(frames_text)),
                encoding="utf-8",
            )
        except (OSError, UnicodeEncodeError, ValueError) as exc:
            raise OSError(f"cannot prepare temporary render directory: {exc}") from exc
        env = {
            **os.environ,
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "DISPLAY": "",
        }
        if not env.get("GZ_PARTITION"):
            env["GZ_PARTITION"] = "livingproof_" + uuid.uuid4().hex
        if not env.get("GZ_IP"):
            env["GZ_IP"] = "127.0.0.1"
        home = env.get("HOME", "")
        if not home or not os.path.isdir(home) or not os.access(home, os.W_OK):
            env["HOME"] = str(root)
            env["XDG_CACHE_HOME"] = str(root)
        else:
            cache_home = env.get("XDG_CACHE_HOME", "")
            if cache_home and (
                not os.path.isdir(cache_home) or not os.access(cache_home, os.W_OK)
            ):
                env["XDG_CACHE_HOME"] = str(root)
        try:

            def _close_quietly(fh) -> None:
                with mask_stop_signals(), suppress(OSError):
                    fh.close()

            with ExitStack() as stack:
                try:
                    with mask_stop_signals():
                        log = (root / "server.log").open(
                            "w+", encoding="utf-8", errors="replace"
                        )
                        stack.callback(_close_quietly, log)
                except OSError as exc:
                    raise OSError(
                        f"cannot prepare temporary render directory: {exc}"
                    ) from exc
                try:
                    with mask_stop_signals():
                        null = Path(os.devnull).open(  # noqa: SIM115 -- closed via callback
                            "w", encoding="utf-8"
                        )
                        stack.callback(_close_quietly, null)
                except OSError as exc:
                    raise OSError(f"cannot open null device: {exc}") from exc
                try:
                    _spawn_tracked(
                        lambda newly_blocked: subprocess.Popen(
                            linux_pdeathsig_command(
                                [
                                    "gz",
                                    "sim",
                                    "-s",
                                    "-r",
                                    "--headless-rendering",
                                    "--iterations",
                                    "1000",
                                    str(world),
                                ],
                                unblock_signals=newly_blocked,
                            ),
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=log,
                            env=env,
                            start_new_session=True,
                        )
                    )

                    def subscribe(newly_blocked):
                        return subprocess.Popen(
                            linux_pdeathsig_command(
                                ["gz", "topic", "-e", "-t", topic],
                                unblock_signals=newly_blocked,
                            ),
                            stdin=subprocess.DEVNULL,
                            stdout=null,
                            stderr=log,
                            env=env,
                            start_new_session=True,
                        )

                    _spawn_tracked(subscribe)
                    topic_restarts = 0

                    def _augment_frame_timeout(exc: TimeoutError) -> TimeoutError:
                        log.flush()
                        tail = read_tail_text(root / "server.log").strip()
                        if tail and "before the deadline" in str(exc):
                            return TimeoutError(
                                "Gazebo camera did not produce a frame before the deadline.\n"
                                f"Gazebo log:\n{tail}"
                            )
                        return exc

                    while deadline > time.monotonic():
                        try:
                            digest = _try_read_complete_frame(frames, output, deadline)
                        except TimeoutError as exc:
                            cleaning_up = True
                            raise _augment_frame_timeout(exc) from None
                        if digest is not None:
                            cleaning_up = True
                            return digest
                        if processes[0].poll() is not None:
                            try:
                                digest = _try_read_complete_frame(
                                    frames, output, deadline, allow_wait=False
                                )
                            except TimeoutError as exc:
                                cleaning_up = True
                                raise _augment_frame_timeout(exc) from None
                            if digest is not None:
                                cleaning_up = True
                                return digest
                            log.flush()
                            tail = read_tail_text(root / "server.log").strip()
                            cleaning_up = True
                            detail = f"\nGazebo log:\n{tail}" if tail else ""
                            raise RuntimeError(
                                "Gazebo stopped before producing a camera image. "
                                "Check OGRE2/EGL libraries (LIBGL_ALWAYS_SOFTWARE=1) or omit "
                                f"--render-output for physics-only runs.{detail}"
                            )
                        if processes[1].poll() is not None:
                            topic_restarts += 1
                            if topic_restarts > max_topic_restarts:
                                log.flush()
                                tail = read_tail_text(root / "server.log").strip()
                                cleaning_up = True
                                detail = f"\nGazebo log:\n{tail}" if tail else ""
                                raise RuntimeError(
                                    "Gazebo camera topic subscriber stopped repeatedly. "
                                    "Check Gazebo Transport (GZ_IP/GZ_PARTITION) and OGRE2/EGL "
                                    f"rendering, or omit --render-output for physics-only runs.{detail}"
                                )
                            _spawn_tracked(subscribe, replace_index=1)
                            _sleep_until(min(0.1 * topic_restarts, 0.5), deadline)
                            continue
                        _sleep_until(0.1, deadline)
                    log.flush()
                    tail = read_tail_text(root / "server.log").strip()
                    cleaning_up = True
                    msg = "Gazebo camera did not produce a frame before the deadline"
                    if tail:
                        msg += f".\nGazebo log:\n{tail}"
                    raise TimeoutError(msg)
                finally:
                    cleaning_up = True
                    with mask_stop_signals():
                        while True:
                            try:
                                for number in previous:
                                    signal.signal(number, signal.SIG_IGN)
                                break
                            except RenderInterrupted:
                                continue
                        for process in processes:
                            with suppress(OSError):
                                signal_process_group(
                                    process, signal.SIGTERM, fallback_kill=True
                                )
                        for process in processes:
                            try:
                                process.wait(timeout=2)
                            except (subprocess.TimeoutExpired, OSError, ValueError):
                                try:
                                    sent = signal_process_group(
                                        process, signal.SIGKILL, fallback_kill=True
                                    )
                                except OSError:
                                    sent = False
                                if (
                                    not sent
                                    and getattr(process, "returncode", None) is None
                                    and hasattr(process, "kill")
                                ):
                                    with suppress(OSError):
                                        process.kill()
                                with suppress(
                                    subprocess.TimeoutExpired, OSError, ValueError
                                ):
                                    process.wait(timeout=5)
        finally:
            pass
    finally:
        cleaning_up = True
        if tmp_dir is not None:
            with mask_stop_signals(), suppress(OSError):
                tmp_dir.cleanup()
        with mask_stop_signals():
            for number, handler in previous.items():
                signal.signal(number, handler)
