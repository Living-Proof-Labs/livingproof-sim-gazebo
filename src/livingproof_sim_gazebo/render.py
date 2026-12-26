# SPDX-License-Identifier: Apache-2.0
"""Capture one Gazebo camera frame through a finite headless OGRE2 run."""

import os
import signal
import subprocess
import tempfile
import time
import uuid
from contextlib import suppress
from pathlib import Path
from xml.sax.saxutils import escape

from livingproof_sim_gazebo._worker_errors import read_tail_text, signal_process_group

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_PNG_IEND = b"\x00\x00\x00\x00IEND\xaeB`\x82"


class RenderInterrupted(Exception):
    def __init__(self, number):
        self.number = number


def capture(output: Path, deadline: float):
    template = (Path(__file__).parent / "models/render.sdf").read_text(encoding="utf-8")
    topic = "/world/falling/model/camera/link/camera_link/sensor/camera/image"
    if time.monotonic() >= deadline:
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
        processes = []

        def interrupt(number, _frame):
            raise RenderInterrupted(number)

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
                processes.append(
                    subprocess.Popen(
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
                        stdout=log,
                        stderr=log,
                        env=env,
                        start_new_session=True,
                    )
                )

                def subscribe():
                    return subprocess.Popen(
                        ["gz", "topic", "-e", "-t", topic],
                        stdout=null,
                        stderr=log,
                        env=env,
                        start_new_session=True,
                    )

                processes.append(subscribe())
                while time.monotonic() < deadline:
                    if processes[1].poll() is not None:
                        processes[1] = subscribe()
                    images = sorted(frames.glob("*.png"))
                    image_ready = False
                    if images:
                        with suppress(OSError):
                            image_ready = images[0].stat().st_size > 0
                    if image_ready:
                        # ImageSaver writes synchronously; wait briefly for the write to finish.
                        time.sleep(0.2)
                        try:
                            frame_bytes = images[0].read_bytes()
                        except OSError:
                            frame_bytes = None
                        if frame_bytes is not None and len(frame_bytes) >= 8:
                            if frame_bytes[:8] != _PNG_SIGNATURE:
                                raise RuntimeError("camera output was not a PNG")
                            if frame_bytes.endswith(_PNG_IEND):
                                output.parent.mkdir(parents=True, exist_ok=True)
                                tmp_path = None
                                try:
                                    with tempfile.NamedTemporaryFile(
                                        dir=output.parent,
                                        prefix=f".{output.name}.",
                                        suffix=".tmp",
                                        delete=False,
                                    ) as tmp_file:
                                        tmp_path = Path(tmp_file.name)
                                        tmp_file.write(frame_bytes)
                                    os.replace(tmp_path, output)
                                    tmp_path = None
                                finally:
                                    if tmp_path is not None:
                                        with suppress(OSError):
                                            tmp_path.unlink(missing_ok=True)
                                return
                    if processes[0].poll() is not None:
                        log.flush()
                        raise RuntimeError(
                            "Gazebo stopped before producing a camera image: "
                            + read_tail_text(root / "server.log")
                        )
                    time.sleep(0.1)
                raise TimeoutError(
                    "Gazebo camera did not produce a frame before the deadline"
                )
        finally:
            try:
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
