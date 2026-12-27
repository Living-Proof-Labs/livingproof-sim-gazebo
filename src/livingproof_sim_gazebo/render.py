# SPDX-License-Identifier: Apache-2.0
"""Capture one Gazebo camera frame through a finite headless OGRE2 run."""

import hashlib
import os
import signal
import struct
import subprocess
import tempfile
import time
import uuid
import zlib
from contextlib import suppress
from pathlib import Path
from xml.sax.saxutils import escape

from livingproof_sim_gazebo._worker_errors import (
    PNG_IEND as _PNG_IEND,
)
from livingproof_sim_gazebo._worker_errors import (
    PNG_SIGNATURE as _PNG_SIGNATURE,
)
from livingproof_sim_gazebo._worker_errors import (
    linux_pdeathsig_command,
    read_tail_text,
    signal_process_group,
    write_atomic_bytes,
)


class RenderInterrupted(Exception):
    def __init__(self, number):
        self.number = number


def _sleep_until(duration: float, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if not (remaining > 0):
        return
    time.sleep(min(duration, remaining))


def _classify_png(frame_bytes: bytes) -> str:
    """Return 'valid', 'incomplete', or 'invalid' by validating PNG chunk structure and CRCs."""
    if not frame_bytes:
        return "incomplete"
    if len(frame_bytes) < len(_PNG_SIGNATURE):
        return "incomplete" if _PNG_SIGNATURE.startswith(frame_bytes) else "invalid"
    if frame_bytes[: len(_PNG_SIGNATURE)] != _PNG_SIGNATURE:
        return "invalid"
    offset = len(_PNG_SIGNATURE)
    total = len(frame_bytes)
    saw_ihdr = False
    saw_idat = False
    while offset < total:
        if total - offset < 8:
            return "incomplete"
        length = struct.unpack(">I", frame_bytes[offset : offset + 4])[0]
        chunk_type = frame_bytes[offset + 4 : offset + 8]
        if length > 0x7FFFFFFF or not all(
            65 <= b <= 90 or 97 <= b <= 122 for b in chunk_type
        ):
            return "invalid"
        if not saw_ihdr and chunk_type != b"IHDR":
            return "invalid"
        if chunk_type == b"IHDR":
            if saw_ihdr or length != 13:
                return "invalid"
        elif chunk_type == b"IEND" and length != 0:
            return "invalid"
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
            width, height = struct.unpack(
                ">II", frame_bytes[data_start : data_start + 8]
            )
            if width == 0 or height == 0:
                return "invalid"
            saw_ihdr = True
        elif chunk_type == b"IDAT":
            saw_idat = True
        elif chunk_type == b"IEND":
            if (
                saw_idat
                and chunk_end == total
                and frame_bytes[offset:chunk_end] == _PNG_IEND
            ):
                return "valid"
            return "invalid"
        offset = chunk_end
    return "incomplete"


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
            try:
                frame_bytes = image.read_bytes()
            except OSError:
                continue
            if not frame_bytes:
                continue
            saw_non_empty = True
            state = _classify_png(frame_bytes)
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
            raise RuntimeError("camera output was not a PNG")
        return None


def capture(output: Path, deadline: float) -> str:
    template = (Path(__file__).parent / "models/render.sdf").read_text(encoding="utf-8")
    topic = "/world/falling/model/camera/link/camera_link/sensor/camera/image"
    if not (deadline > time.monotonic()):
        raise TimeoutError("Gazebo camera did not produce a frame before the deadline")
    with tempfile.TemporaryDirectory(prefix="gazebo-render-") as temporary:
        root = Path(temporary)
        frames = root / "frames"
        frames.mkdir()
        world = root / "render.sdf"
        world.write_text(
            template.replace("__FRAME_DIRECTORY__", escape(str(frames))),
            encoding="utf-8",
        )
        env = {
            **os.environ,
            "LIBGL_ALWAYS_SOFTWARE": "1",
            "DISPLAY": "",
            "GZ_PARTITION": "livingproof_" + uuid.uuid4().hex,
        }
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
        processes = []
        spawning = False
        stopped_signal = None
        max_topic_restarts = 5

        def interrupt(number, _frame):
            nonlocal stopped_signal
            if spawning:
                if stopped_signal is None:
                    stopped_signal = number
                return
            raise RenderInterrupted(number)

        def _spawn_tracked(factory, replace_index=None):
            nonlocal spawning
            spawning = True
            try:
                proc = factory()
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
        try:
            for number in (signal.SIGINT, signal.SIGTERM):
                previous[number] = signal.signal(number, interrupt)
            with (
                (root / "server.log").open(
                    "w+", encoding="utf-8", errors="replace"
                ) as log,
                open(os.devnull, "w", encoding="utf-8") as null,
            ):
                try:
                    _spawn_tracked(
                        lambda: subprocess.Popen(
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
                                ]
                            ),
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=log,
                            env=env,
                            start_new_session=True,
                        )
                    )

                    def subscribe():
                        return subprocess.Popen(
                            linux_pdeathsig_command(["gz", "topic", "-e", "-t", topic]),
                            stdin=subprocess.DEVNULL,
                            stdout=null,
                            stderr=log,
                            env=env,
                            start_new_session=True,
                        )

                    _spawn_tracked(subscribe)
                    topic_restarts = 0
                    while deadline > time.monotonic():
                        digest = _try_read_complete_frame(frames, output, deadline)
                        if digest is not None:
                            return digest
                        if processes[0].poll() is not None:
                            digest = _try_read_complete_frame(
                                frames, output, deadline, allow_wait=False
                            )
                            if digest is not None:
                                return digest
                            log.flush()
                            raise RuntimeError(
                                "Gazebo stopped before producing a camera image: "
                                + read_tail_text(root / "server.log")
                            )
                        if processes[1].poll() is not None:
                            topic_restarts += 1
                            if topic_restarts > max_topic_restarts:
                                log.flush()
                                raise RuntimeError(
                                    "Gazebo camera topic subscriber stopped repeatedly: "
                                    + read_tail_text(root / "server.log")
                                )
                            _spawn_tracked(subscribe, replace_index=1)
                            _sleep_until(min(0.1 * topic_restarts, 0.5), deadline)
                            continue
                        _sleep_until(0.1, deadline)
                    raise TimeoutError(
                        "Gazebo camera did not produce a frame before the deadline"
                    )
                finally:
                    while True:
                        try:
                            for number in previous:
                                signal.signal(number, signal.SIG_IGN)
                            break
                        except RenderInterrupted:
                            continue
                    for process in processes:
                        signal_process_group(process, signal.SIGTERM)
                    for process in processes:
                        try:
                            process.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            signal_process_group(process, signal.SIGKILL)
                            with suppress(subprocess.TimeoutExpired, OSError):
                                process.wait(timeout=5)
                        except OSError:
                            pass
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
