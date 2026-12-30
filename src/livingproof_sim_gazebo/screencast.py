# SPDX-License-Identifier: Apache-2.0
"""Optional trial screencast: headless Gazebo camera frames encoded as a WebM (VP9) video.

The simulator records a screencast only when its setup config names a `media_dir`.
The trial world then gets a camera sensor rendered by OGRE2 (software rendering is
fine, no GPU needed) and the robot worker moves that camera to follow the robot's
base, reads the camera images over Gazebo Transport and encodes them.

Frames are stamped with the worker's `sim_time_s` when available (falling back to
nominal `tick * period_s`, rather than the camera header stamp; when Gazebo
Transport misses, `_capture()` prefers the newest valid fresh PNG before falling
back to the newest valid previously saved PNG), so the video tracks simulation
speed whatever the control period. The parameters match the MuJoCo screencast
and the livingproof-reporter video contract: 640x480, 25 fps, VP9, yuv420p,
`video/webm`.

Encoding needs PyAV, which is in the optional `media` extra
(`livingproof-sim-gazebo[media]`) and ships in the livingproof image. It is imported
only when media is requested.
"""

from __future__ import annotations

import errno
import hashlib
import io
import itertools
import math
import os
import re
import secrets
import signal
import stat
import tempfile
import threading
import time
from collections import UserString
from collections.abc import Sequence
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from livingproof_sim_gazebo._worker_errors import (
    PNG_IEND,  # noqa: F401 -- retained for tests
    PNG_SIGNATURE,  # noqa: F401 -- retained for tests
    classify_png,
    mask_stop_signals,
    read_regular_file_bytes,
    read_tail_text,
)
from livingproof_sim_gazebo.realization import _safe_repr

MAX_SAVED_PNG_BYTES = 16 * 1024 * 1024
FPS = 25
WIDTH = 640
HEIGHT = 480
MEDIA_TYPE = "video/webm"
CODEC = "vp9"
_ENCODER = "libvpx-vp9"
_ENCODER_OPTIONS = {
    "deadline": "realtime",
    "cpu-used": "8",
    "row-mt": "1",
    "crf": "34",
    "b": "0",
}
_TIME_BASE = Fraction(1, 1000)
_SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_UNSAFE_RUN = re.compile(r"[^A-Za-z0-9._-]+")
_STEM_CHARS = 100

CAMERA_MODEL = "livingproof_screencast_camera"
CAMERA_TOPIC = "/livingproof/screencast/camera"
WORLD_PLUGINS = (
    '    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">'
    "<render_engine>ogre2</render_engine></plugin>\n"
    '    <plugin filename="gz-sim-user-commands-system" '
    'name="gz::sim::systems::UserCommands"/>'
)
CAMERA_SDF = (
    f'    <model name="{CAMERA_MODEL}"><static>true</static>'
    '<pose>-3.5 -3.5 2 0 0.3 0.785</pose><link name="link">'
    '<sensor name="camera" type="camera"><always_on>true</always_on>'
    f"<update_rate>{FPS}</update_rate><topic>{CAMERA_TOPIC}</topic>"
    "<camera><horizontal_fov>1.2</horizontal_fov>"
    f"<image><width>{WIDTH}</width><height>{HEIGHT}</height><format>R8G8B8</format></image>"
    "<clip><near>0.05</near><far>100</far></clip></camera></sensor></link></model>"
)
# Fixed-azimuth tracking view (distance, azimuth and elevation), matching the
# diagonal MuJoCo tracking camera (livingproof-sim-mujoco screencast defaults).
TRACK_DISTANCE = 3.5
TRACK_AZIMUTH_DEG = 135.0
TRACK_ELEVATION_DEG = -20.0
FRAME_WAIT_S = 5.0
"""Longest wait for the renderer to deliver the frame of the current simulation time."""
# The first rendered frame compiles OGRE2 shaders and loads meshes, which on a
# cold software-rendering CI runner can take far longer than later frames.
FIRST_FRAME_WAIT_S = 45.0
# Before any frame is recorded, each control step waits at most this long, and
# the waits across steps add up to at most FIRST_FRAME_TOTAL_WAIT_S. The sensor
# renders on later steps, so waiting longer within one step does not help.
FIRST_FRAME_STEP_WAIT_S = 2.0
FIRST_FRAME_TOTAL_WAIT_S = 30.0

MISSING_ENCODER = (
    "trial media was requested (setup config 'media_dir') but PyAV is not installed. "
    "Install livingproof-sim-gazebo[media] to record the screencast, or turn media off "
    "(livingproof-verifier --no-media, or leave 'media_dir' out of the setup config)."
)


def require_encoder() -> Any:
    """Return the `av` module, or raise a RuntimeError naming the `media` extra."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError(MISSING_ENCODER) from exc
    return av


def media_dir(raw: Any) -> Path | None:
    """The setup config's `media_dir`: `None` (no media) or an existing directory."""
    if raw is None:
        return None
    try:
        raw_path = os.fspath(raw)
    except TypeError as exc:
        raise ValueError("setup config 'media_dir' must be a directory path.") from exc
    if type(raw_path) is not str or not raw_path:
        raise ValueError("setup config 'media_dir' must be a directory path.")
    if "\x00" in raw_path:
        raise ValueError("setup config 'media_dir' must not contain NUL bytes.")
    path = Path(raw_path)
    if not path.is_dir():
        raise ValueError(
            f"setup config 'media_dir' {_safe_repr(raw)} is not a directory."
        )
    require_encoder()
    return path


def file_name(trial: Any) -> str:
    """A plain file name in `media_dir` for the trial's screencast, never a path."""
    name = str(trial.get("name", "trial"))
    if _SAFE_NAME.fullmatch(name):
        return f"{name}.webm"
    stem = _UNSAFE_RUN.sub("-", name)[:_STEM_CHARS].strip("._-") or "trial"
    digest = hashlib.sha256(name.encode("utf-8", errors="surrogatepass")).hexdigest()[
        :8
    ]
    return f"{stem}-{digest}.webm"


def add_camera(
    sdf: str,
    start: tuple[float, float, float] | None = None,
    save_dir: str | None = None,
) -> str:
    """Return the world SDF with the screencast camera and its rendering systems.

    With ``start`` (the robot base position at step 0) the camera starts in its
    tracking pose, so the first rendered image already shows the robot.
    """
    marker = '    <plugin filename="gz-sim-contact-system"'
    missing = [
        f"{label} (indentation mismatch)"
        if label != "</world>" and label in sdf
        else label
        for label, needle in ((marker.strip(), marker), ("</world>", "</world>"))
        if needle not in sdf
    ]
    if missing:
        raise RuntimeError(
            "cannot add the screencast camera to this world SDF "
            f"(missing {', '.join(missing)}; pass a Gazebo world SDF from realization translation)."
        )
    sdf = sdf.replace(marker, WORLD_PLUGINS + "\n" + marker, 1)
    camera = CAMERA_SDF
    if save_dir is not None:
        if type(save_dir) is not str:
            raise TypeError(f"save_dir must be a str, got {type(save_dir).__name__}")
        if any(
            (ord(ch) < 0x20 and ch not in "\t\n\r") or ch in ("\ufffe", "\uffff")
            for ch in save_dir
        ):
            raise ValueError("save_dir contains XML-invalid control characters")
        try:
            save_dir.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"save_dir is not valid UTF-8: {exc}") from exc
        # Also write each rendered frame as PNG. If Gazebo Transport delivers no
        # image to the worker, the recorder reads these files instead.
        save = '<save enabled="true"><path>' + xml_escape(save_dir) + "</path></save>"
        camera = camera.replace("</clip>", "</clip>" + save, 1)
    if start is not None:
        coords: list[float] = []
        valid_start = (
            isinstance(start, Sequence)
            and not isinstance(
                start, (str, UserString, bytes, bytearray, memoryview, range)
            )
            and len(start) == 3
        )
        if valid_start:
            raw_start = tuple(itertools.islice(start, 4))
            valid_start = len(raw_start) == 3
            if valid_start:
                for v in raw_start:
                    if type(v) not in (int, float):
                        valid_start = False
                        break
                    try:
                        fv = float(v)
                    except OverflowError:
                        valid_start = False
                        break
                    if not math.isfinite(fv):
                        valid_start = False
                        break
                    coords.append(fv)
        if not valid_start:
            raise ValueError(
                f"screencast camera start must be 3 finite numbers, got {_safe_repr(start)}"
            )
        pose = tracking_pose((coords[0], coords[1], coords[2]))
        x, y, z, qw, qx, qy, qz = pose
        roll, pitch, yaw = _rpy(qw, qx, qy, qz)
        camera = camera.replace(
            "<pose>-3.5 -3.5 2 0 0.3 0.785</pose>",
            f"<pose>{x:.6f} {y:.6f} {z:.6f} {roll:.6f} {pitch:.6f} {yaw:.6f}</pose>",
        )
    return sdf.replace("</world>", camera + "\n  </world>", 1)


def _rpy(w: float, x: float, y: float, z: float) -> tuple[float, float, float]:
    """Roll, pitch, yaw of a quaternion (SDF pose angles)."""
    from livingproof_sim_gazebo.mjcf_to_sdf import quat_to_rpy

    return quat_to_rpy((w, x, y, z))


def tracking_pose(
    target: tuple[float, float, float],
    azimuth_deg: float = TRACK_AZIMUTH_DEG,
    elevation_deg: float = TRACK_ELEVATION_DEG,
    distance: float = TRACK_DISTANCE,
) -> tuple[float, float, float, float, float, float, float]:
    """Camera position and orientation (x, y, z, qw, qx, qy, qz) looking at `target`."""
    azimuth = math.radians(azimuth_deg)
    elevation = math.radians(elevation_deg)
    # The camera sits opposite its viewing direction; negative elevation puts it above.
    cx = target[0] - distance * math.cos(elevation) * math.cos(azimuth)
    cy = target[1] - distance * math.cos(elevation) * math.sin(azimuth)
    cz = target[2] - distance * math.sin(elevation)
    yaw = azimuth
    pitch = -elevation
    cy_, sy_ = math.cos(yaw / 2), math.sin(yaw / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    return (cx, cy, cz, cy_ * cp, -sy_ * sp, cy_ * sp, sy_ * cp)


_PARTIAL_PREFIX = ".lp-sc-"
_PARTIAL_SUFFIX = ".partial"
_PARTIAL_RANDOM_BYTES = 6
_PARTIAL_NAME_BYTES = len(
    f"{_PARTIAL_PREFIX}{'0' * (_PARTIAL_RANDOM_BYTES * 2)}{_PARTIAL_SUFFIX}".encode()
)
_DEFAULT_NAME_MAX = 255
_SUPPORTS_DIR_FD = (
    hasattr(os, "O_DIRECTORY")
    and os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks
    and os.unlink in os.supports_dir_fd
    and os.rename in os.supports_dir_fd
)


def _dir_name_max(dir_fd: int | None) -> int | None:
    if dir_fd is None or not hasattr(os, "fpathconf"):
        return _DEFAULT_NAME_MAX
    try:
        value = os.fpathconf(dir_fd, "PC_NAME_MAX")
    except (OSError, ValueError):
        return _DEFAULT_NAME_MAX
    return value if value > 0 else None


def _validate_output_name(name: str, *, max_bytes: int | None = None) -> str:
    if (
        type(name) is not str
        or not name
        or name in (".", "..")
        or "\x00" in name
        or os.sep in name
        or (os.altsep is not None and os.altsep in name)
        or os.path.isabs(name)
    ):
        raise ValueError(
            f"screencast output name must be a plain filename, got {_safe_repr(name)}"
        )
    try:
        encoded = name.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(
            f"screencast output name must be valid UTF-8, got {_safe_repr(name)}"
        ) from exc
    if max_bytes is not None and len(encoded) > max_bytes:
        raise ValueError(
            f"screencast output name exceeds filesystem NAME_MAX ({max_bytes} bytes): "
            f"{len(encoded)} bytes"
        )
    return name


def unlink_regular_if_matches(
    path: Path,
    expected_stat: tuple[int, int] | None = None,
    *,
    expected_dir_stat: tuple[int, int] | None = None,
    expected_dir_lstat: tuple[int, int] | None = None,
) -> bool:
    """Unlink a regular file only if it is not a symlink and matches ``expected_stat``."""
    name = path.name
    if not name or name in (".", ".."):
        return False
    if _SUPPORTS_DIR_FD:
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
        try:
            parent_fd = os.open(path.parent, dir_flags)
        except OSError:
            return False
        try:
            if expected_dir_stat is not None:
                try:
                    dir_st = os.fstat(parent_fd)
                except OSError:
                    return False
                if (dir_st.st_dev, dir_st.st_ino) != expected_dir_stat:
                    return False
            if expected_dir_lstat is not None:
                try:
                    dir_lstat = os.lstat(path.parent)
                except OSError:
                    return False
                if (dir_lstat.st_dev, dir_lstat.st_ino) != expected_dir_lstat:
                    return False
            try:
                st = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
            except OSError:
                return False
            if not stat.S_ISREG(st.st_mode):
                return False
            if expected_stat is not None and (st.st_dev, st.st_ino) != expected_stat:
                return False
            try:
                os.unlink(name, dir_fd=parent_fd)
            except FileNotFoundError:
                return False
            return True
        finally:
            with suppress(OSError):
                os.close(parent_fd)
    if expected_dir_lstat is not None:
        try:
            dir_lstat = os.lstat(path.parent)
        except OSError:
            return False
        if (dir_lstat.st_dev, dir_lstat.st_ino) != expected_dir_lstat:
            return False
    if expected_dir_stat is not None:
        try:
            dir_st = os.stat(path.parent)
        except OSError:
            return False
        if (
            not stat.S_ISDIR(dir_st.st_mode)
            or (dir_st.st_dev, dir_st.st_ino) != expected_dir_stat
        ):
            return False
    try:
        st = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    if expected_stat is not None and (st.st_dev, st.st_ino) != expected_stat:
        return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def _fsync_dir(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    with suppress(OSError):
        dir_fd = os.open(directory, flags)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)


class Encoder:
    """Encode RGB frames into a partial WebM, then move it to its final name."""

    def __init__(self, directory: Path, name: str) -> None:
        _validate_output_name(name)
        av = require_encoder()
        self._av = av
        self._directory = directory
        self.name = name
        self.frames = 0
        self._last_pts = -1
        self._dir_fd: int | None = None
        self._dir_stat: tuple[int, int] | None = None
        self._dir_lstat: tuple[int, int] | None = None
        self._partial_name: str | None = None
        self._partial_fh: Any = None
        self._partial: Path | None = None
        self._owns_partial = False
        self._partial_stat: tuple[int, int] | None = None
        self._promoted_path: Path | None = None
        self._promoted_stat: tuple[int, int] | None = None
        self._container = None
        self._stream = None
        self._close_failed = False

        fd: int | None = None
        partial_name: str | None = None
        raw_partial: str | None = None
        try:
            if _SUPPORTS_DIR_FD:
                dir_flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0)
                with mask_stop_signals():
                    self._dir_fd = os.open(directory, dir_flags)
                dir_st = os.fstat(self._dir_fd)
                dir_stat = (dir_st.st_dev, dir_st.st_ino)
                dir_lstat = os.lstat(directory)
                if stat.S_ISLNK(dir_lstat.st_mode):
                    resolved_st = os.stat(directory)
                    if (resolved_st.st_dev, resolved_st.st_ino) != dir_stat:
                        raise OSError("screencast directory was replaced")
                elif (dir_lstat.st_dev, dir_lstat.st_ino) != dir_stat:
                    raise OSError("screencast directory was replaced")
                self._dir_stat = dir_stat
                self._dir_lstat = (dir_lstat.st_dev, dir_lstat.st_ino)
                name_max = _dir_name_max(self._dir_fd)
                _validate_output_name(name, max_bytes=name_max)
                if name_max is not None and name_max < _PARTIAL_NAME_BYTES:
                    raise ValueError(
                        f"screencast directory NAME_MAX ({name_max} bytes) is too small "
                        f"for partial files ({_PARTIAL_NAME_BYTES} bytes)"
                    )
                create_flags = (
                    os.O_RDWR
                    | os.O_CREAT
                    | os.O_EXCL
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_CLOEXEC", 0)
                )
                for _ in range(64):
                    candidate = (
                        f"{_PARTIAL_PREFIX}"
                        f"{secrets.token_hex(_PARTIAL_RANDOM_BYTES)}"
                        f"{_PARTIAL_SUFFIX}"
                    )
                    try:
                        with mask_stop_signals():
                            fd = os.open(
                                candidate, create_flags, 0o600, dir_fd=self._dir_fd
                            )
                            partial_name = candidate
                            raw_partial = str(directory / candidate)
                        break
                    except FileExistsError:
                        continue
                else:
                    raise FileExistsError(
                        errno.EEXIST,
                        "could not create a unique screencast partial file",
                    )
            else:
                dir_st = os.stat(directory)
                if not stat.S_ISDIR(dir_st.st_mode):
                    raise OSError("screencast directory is not a directory")
                dir_stat = (dir_st.st_dev, dir_st.st_ino)
                dir_lstat = os.lstat(directory)
                if stat.S_ISLNK(dir_lstat.st_mode):
                    resolved_st = os.stat(directory)
                    if (resolved_st.st_dev, resolved_st.st_ino) != dir_stat:
                        raise OSError("screencast directory was replaced")
                elif (dir_lstat.st_dev, dir_lstat.st_ino) != dir_stat:
                    raise OSError("screencast directory was replaced")
                self._dir_stat = dir_stat
                self._dir_lstat = (dir_lstat.st_dev, dir_lstat.st_ino)
                _validate_output_name(name, max_bytes=_DEFAULT_NAME_MAX)
                with mask_stop_signals():
                    fd, raw_partial = tempfile.mkstemp(
                        dir=directory, prefix=_PARTIAL_PREFIX, suffix=_PARTIAL_SUFFIX
                    )
                    partial_name = Path(raw_partial).name
            with mask_stop_signals():
                st = os.fstat(fd)
                self._partial_name = partial_name
                self._partial = Path(raw_partial)
                self._partial_stat = (st.st_dev, st.st_ino)
                self._owns_partial = True
                self._partial_fh = os.fdopen(fd, "w+b")
                fd = None
        except BaseException:
            with mask_stop_signals():
                fd_stat: tuple[int, int] | None = None
                if self._partial_fh is not None:
                    self._close_partial_fh()
                elif fd is not None:
                    with suppress(OSError):
                        st = os.fstat(fd)
                        if stat.S_ISREG(st.st_mode):
                            fd_stat = (st.st_dev, st.st_ino)
                    with suppress(OSError):
                        os.close(fd)
                if self._owns_partial:
                    with suppress(OSError):
                        self._unlink_owned_partial()
                elif fd_stat is not None:
                    if partial_name is not None and self._dir_fd is not None:
                        with suppress(OSError):
                            cur = os.stat(
                                partial_name, dir_fd=self._dir_fd, follow_symlinks=False
                            )
                            if (
                                stat.S_ISREG(cur.st_mode)
                                and (cur.st_dev, cur.st_ino) == fd_stat
                            ):
                                os.unlink(partial_name, dir_fd=self._dir_fd)
                    elif raw_partial is not None:
                        with suppress(OSError):
                            if self._directory_matches_pinned():
                                cur = os.lstat(raw_partial)
                                if (
                                    stat.S_ISREG(cur.st_mode)
                                    and (cur.st_dev, cur.st_ino) == fd_stat
                                ):
                                    os.unlink(raw_partial)
                self._clear_partial()
                self._close_dir_fd()
            raise
        try:
            self._container = av.open(self._partial_fh, mode="w", format="webm")
            stream = self._container.add_stream(_ENCODER, rate=FPS)
            stream.width = WIDTH
            stream.height = HEIGHT
            stream.pix_fmt = "yuv420p"
            stream.codec_context.time_base = _TIME_BASE
            stream.options = dict(_ENCODER_OPTIONS)
            self._stream = stream
        except Exception as exc:
            with mask_stop_signals():
                self.abort()
            raise RuntimeError(
                f"cannot start the trial screencast: {exc}. "
                "Check PyAV and libvpx installation (livingproof-sim-gazebo[media]) or disable media recording."
            ) from exc
        except BaseException:
            with mask_stop_signals():
                self.abort()
            raise

    def _clear_partial(self) -> None:
        self._partial = None
        self._partial_name = None
        self._owns_partial = False
        self._partial_stat = None

    def _close_partial_fh(self) -> None:
        fh = getattr(self, "_partial_fh", None)
        self._partial_fh = None
        if fh is not None and not getattr(fh, "closed", True):
            with suppress(OSError, ValueError):
                fh.close()

    def _close_dir_fd(self) -> None:
        dir_fd = getattr(self, "_dir_fd", None)
        self._dir_fd = None
        if dir_fd is not None:
            with suppress(OSError):
                os.close(dir_fd)

    def _owned_partial_matches(self) -> bool:
        partial = self._partial
        if partial is None or not getattr(self, "_owns_partial", True):
            return False
        dir_fd = getattr(self, "_dir_fd", None)
        partial_name = getattr(self, "_partial_name", None)
        try:
            if dir_fd is not None and partial_name is not None and _SUPPORTS_DIR_FD:
                st = os.stat(partial_name, dir_fd=dir_fd, follow_symlinks=False)
            else:
                if not self._directory_matches_pinned():
                    return False
                st = os.lstat(partial)
        except OSError:
            return False
        if not stat.S_ISREG(st.st_mode):
            return False
        expected = getattr(self, "_partial_stat", None)
        return expected is None or (st.st_dev, st.st_ino) == expected

    def _unlink_owned_partial(self) -> None:
        partial = self._partial
        if partial is None or not getattr(self, "_owns_partial", True):
            return
        dir_fd = getattr(self, "_dir_fd", None)
        partial_name = getattr(self, "_partial_name", None)
        if dir_fd is not None and partial_name is not None and _SUPPORTS_DIR_FD:
            if not self._owned_partial_matches():
                return
            with suppress(FileNotFoundError):
                os.unlink(partial_name, dir_fd=dir_fd)
            return
        if not self._directory_matches_pinned():
            return
        if (
            isinstance(partial, (str, os.PathLike))
            and not self._owned_partial_matches()
        ):
            return
        if isinstance(partial, str):
            Path(partial).unlink(missing_ok=True)
            return
        partial.unlink(missing_ok=True)

    def _open_partial_for_read(self) -> Any:
        partial = self._partial
        if partial is None:
            raise OSError("screencast partial file is missing")
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        dir_fd = getattr(self, "_dir_fd", None)
        partial_name = getattr(self, "_partial_name", None)
        if dir_fd is not None and partial_name is not None and _SUPPORTS_DIR_FD:
            fd = os.open(partial_name, flags, dir_fd=dir_fd)
        else:
            fd = os.open(partial, flags)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise OSError("screencast partial file is not a regular file")
            expected = getattr(self, "_partial_stat", None)
            if expected is not None and (st.st_dev, st.st_ino) != expected:
                raise OSError("screencast partial file was replaced")
            return os.fdopen(fd, "rb")
        except BaseException:
            with suppress(OSError):
                os.close(fd)
            raise

    def due(self, time_s: float) -> bool:
        return time_s + 1e-9 >= self.frames / FPS

    def encode(self, rgb: bytes, time_s: float) -> None:
        max_pts = (1 << 63) - 1
        try:
            if type(time_s) not in (int, float):
                raise ValueError(
                    f"screencast frame time_s must be finite, got {_safe_repr(time_s)}"
                )
            try:
                ftime = float(time_s)
                scaled = ftime * 1000.0
            except OverflowError as exc:
                raise ValueError(
                    f"screencast frame time_s must be finite, got {_safe_repr(time_s)}"
                ) from exc
            if not math.isfinite(ftime) or not math.isfinite(scaled) or ftime < 0.0:
                raise ValueError(
                    f"screencast frame time_s must be finite and non-negative, got {_safe_repr(time_s)}"
                )
            pts = round(scaled)
            if pts > max_pts:
                raise ValueError(
                    f"screencast frame time_s exceeds int64 PTS range: {_safe_repr(time_s)}"
                )
            if len(rgb) != WIDTH * HEIGHT * 3:
                raise ValueError(
                    f"screencast RGB frame must be {WIDTH * HEIGHT * 3} bytes, got {len(rgb)}"
                )
            if pts <= self._last_pts:
                if self._last_pts >= max_pts:
                    raise ValueError(
                        f"screencast frame time_s exceeds int64 PTS range: {_safe_repr(time_s)}"
                    )
                pts = self._last_pts + 1
            frame = self._av.VideoFrame(WIDTH, HEIGHT, "rgb24")
            frame.planes[0].update(rgb)
            frame.pts = pts
            frame.time_base = _TIME_BASE
            for packet in self._stream.encode(frame):
                self._container.mux(packet)
        except BaseException:
            self._close_failed = True
            raise
        self.frames += 1
        self._last_pts = pts

    def _close(self) -> None:
        container, self._container = self._container, None
        if container is None:
            return
        try:
            if self._stream is not None:
                for packet in self._stream.encode():
                    container.mux(packet)
        except BaseException:
            self._close_failed = True
            raise
        finally:
            try:
                container.close()
            except BaseException:
                self._close_failed = True
                raise

    def _directory_matches_pinned(self) -> bool:
        expected_dir = getattr(self, "_dir_stat", None)
        expected_lstat = getattr(self, "_dir_lstat", None)
        if expected_dir is None and expected_lstat is None:
            return True
        try:
            if expected_lstat is not None:
                cur_lstat = os.lstat(self._directory)
                if (cur_lstat.st_dev, cur_lstat.st_ino) != expected_lstat:
                    return False
            if expected_dir is not None:
                cur_st = os.stat(self._directory)
                if (
                    not stat.S_ISDIR(cur_st.st_mode)
                    or (cur_st.st_dev, cur_st.st_ino) != expected_dir
                ):
                    return False
        except OSError:
            return False
        return True

    def _target_matches_stat(
        self,
        target: Path,
        expected_stat: tuple[int, int] | None,
        *,
        dir_fd: int | None = None,
    ) -> bool:
        try:
            if dir_fd is not None and _SUPPORTS_DIR_FD:
                st = os.stat(self.name, dir_fd=dir_fd, follow_symlinks=False)
            else:
                st = os.lstat(target)
        except OSError:
            return False
        if not stat.S_ISREG(st.st_mode):
            return False
        return expected_stat is None or (st.st_dev, st.st_ino) == expected_stat

    def _unlink_target_if_matches(
        self, dir_fd: int | None, expected_stat: tuple[int, int] | None
    ) -> None:
        if expected_stat is None or dir_fd is None or not _SUPPORTS_DIR_FD:
            return
        if not self._target_matches_stat(
            self._directory / self.name, expected_stat, dir_fd=dir_fd
        ):
            return
        with suppress(OSError):
            os.unlink(self.name, dir_fd=dir_fd)

    def _promote_partial(self) -> None:
        target = self._directory / self.name
        dir_fd = getattr(self, "_dir_fd", None)
        partial_name = getattr(self, "_partial_name", None)
        promoted_stat = getattr(self, "_partial_stat", None)
        prev_mask = None
        if hasattr(signal, "pthread_sigmask"):
            prev_mask = signal.pthread_sigmask(
                signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM}
            )
        try:
            if not self._directory_matches_pinned():
                raise OSError("screencast directory was replaced")
            if not self._owned_partial_matches():
                raise OSError("screencast partial file was replaced")
            if dir_fd is not None and partial_name is not None and _SUPPORTS_DIR_FD:
                os.replace(
                    partial_name, self.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd
                )
            else:
                os.replace(self._partial, target)
            self._clear_partial()
            if dir_fd is not None:
                with suppress(OSError):
                    os.fsync(dir_fd)
            if not self._target_matches_stat(target, promoted_stat, dir_fd=dir_fd):
                raise OSError("screencast output file was replaced")
            if not self._directory_matches_pinned():
                self._unlink_target_if_matches(dir_fd, promoted_stat)
                raise OSError("screencast directory was replaced")
            if dir_fd is None:
                _fsync_dir(self._directory)
            if not self._directory_matches_pinned():
                self._unlink_target_if_matches(dir_fd, promoted_stat)
                raise OSError("screencast directory was replaced")
            if not self._target_matches_stat(target, promoted_stat, dir_fd=None):
                self._unlink_target_if_matches(dir_fd, promoted_stat)
                raise OSError("screencast output file was replaced")
            self._promoted_path = target
            self._promoted_stat = promoted_stat
        finally:
            if prev_mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)

    def finish(self) -> dict[str, Any] | None:
        """Close the file; return its media reference, or None when no frame was encoded."""
        self._promoted_path: Path | None = None
        self._promoted_stat: tuple[int, int] | None = None
        try:
            try:
                self._close()
                if getattr(self, "_close_failed", False):
                    self._close_partial_fh()
                    with suppress(OSError):
                        self._unlink_owned_partial()
                    raise RuntimeError("screencast encoder failed to close")
                if not self.frames:
                    self._close_partial_fh()
                    with suppress(OSError):
                        self._unlink_owned_partial()
                    return None
                hasher = hashlib.sha256()
                size = 0
                fh = getattr(self, "_partial_fh", None)
                if fh is not None and not getattr(fh, "closed", True):
                    with fh:
                        self._partial_fh = None
                        fh.flush()
                        with suppress(OSError):
                            os.fsync(fh.fileno())
                        st = os.fstat(fh.fileno())
                        if not stat.S_ISREG(st.st_mode):
                            raise OSError(
                                "screencast partial file is not a regular file"
                            )
                        expected = getattr(self, "_partial_stat", None)
                        if expected is not None and (st.st_dev, st.st_ino) != expected:
                            raise OSError("screencast partial file was replaced")
                        fh.seek(0)
                        while chunk := fh.read(65536):
                            hasher.update(chunk)
                            size += len(chunk)
                else:
                    with self._open_partial_for_read() as rf:
                        while chunk := rf.read(65536):
                            hasher.update(chunk)
                            size += len(chunk)
                        with suppress(OSError):
                            os.fsync(rf.fileno())
                digest = hasher.hexdigest()
                self._promote_partial()
            except BaseException:
                with mask_stop_signals():
                    self._close_failed = True
                    self._close_partial_fh()
                    with suppress(OSError):
                        self._unlink_owned_partial()
                raise
        finally:
            with mask_stop_signals():
                self._close_partial_fh()
                self._close_dir_fd()
        return {
            "role": "video",
            "path": self.name,
            "media_type": MEDIA_TYPE,
            "codec": CODEC,
            "sha256": digest,
            "bytes": size,
            "width": WIDTH,
            "height": HEIGHT,
            "frames": self.frames,
            "duration_s": round(max(self._last_pts, 0) / 1000, 3),
        }

    def abort(self) -> None:
        """Close after a failure, keeping any frames already recorded."""
        # Best effort: the trial's own error is the one to report.
        closed = False
        flushed = True
        with mask_stop_signals():
            try:
                try:
                    with suppress(Exception):
                        self._close()
                        closed = True
                    should_promote = (
                        closed
                        and self.frames
                        and not getattr(self, "_close_failed", False)
                    )
                    fh = getattr(self, "_partial_fh", None)
                    if (
                        should_promote
                        and fh is not None
                        and not getattr(fh, "closed", True)
                    ):
                        try:
                            fh.flush()
                        except Exception:  # noqa: BLE001 -- best-effort abort; skip promotion if flush fails
                            flushed = False
                        else:
                            with suppress(OSError):
                                os.fsync(fh.fileno())
                    self._close_partial_fh()
                    if should_promote and flushed:
                        with suppress(Exception):
                            if self._owned_partial_matches():
                                self._promote_partial()
                finally:
                    self._close_partial_fh()
                    with suppress(OSError):
                        self._unlink_owned_partial()
            finally:
                self._close_dir_fd()


class CameraFeed:
    """Latest camera image from Gazebo Transport, with its simulation stamp."""

    def __init__(self, topic: str = CAMERA_TOPIC) -> None:
        from gz.msgs10 import image_pb2
        from gz.transport13 import Node

        Image = image_pb2.Image
        rgb_int8 = getattr(image_pb2, "RGB_INT8", None)
        if rgb_int8 is None:
            rgb_int8 = getattr(
                getattr(image_pb2, "PixelFormatType", None), "RGB_INT8", None
            )

        self._lock = threading.Lock()
        self._latest: tuple[float, bytes] | None = None
        self._count = 0
        self._topic = topic
        self._node = Node()
        expected_bytes = WIDTH * HEIGHT * 3

        def cb(msg: Any) -> None:
            sec = msg.header.stamp.sec
            nsec = msg.header.stamp.nsec
            if (
                isinstance(sec, bool)
                or isinstance(nsec, bool)
                or not isinstance(sec, int)
                or not isinstance(nsec, int)
                or nsec < 0
                or nsec >= 1_000_000_000
            ):
                return
            try:
                stamp = sec + nsec * 1e-9
            except OverflowError:
                return
            if not math.isfinite(stamp) or stamp < 0.0:
                return
            width = getattr(msg, "width", 0)
            height = getattr(msg, "height", 0)
            if width != WIDTH or height != HEIGHT:
                return
            pixel_format = getattr(msg, "pixel_format_type", 0)
            if rgb_int8 is not None and (
                isinstance(pixel_format, bool) or pixel_format != rgb_int8
            ):
                return
            raw = msg.data
            if hasattr(raw, "__len__") and len(raw) != expected_bytes:
                return
            data = bytes(raw)
            if len(data) != expected_bytes:
                return
            with self._lock:
                if self._latest is not None and stamp < self._latest[0]:
                    return
                self._latest = (stamp, data)
                self._count += 1

        self._cb = cb
        if not self._node.subscribe(Image, topic, cb):
            self._node = None
            self._cb = None
            raise RuntimeError(
                f"cannot subscribe to the screencast camera topic {topic}. "
                "Check Gazebo Transport settings (GZ_IP and GZ_PARTITION) and retry."
            )

    def close(self) -> None:
        """Unsubscribe from Gazebo Transport and break the callback reference cycle."""
        node, self._node = getattr(self, "_node", None), None
        self._cb = None
        if node is not None:
            unsub = getattr(node, "unsubscribe", None)
            if callable(unsub):
                with suppress(Exception):
                    unsub(getattr(self, "_topic", CAMERA_TOPIC))

    def latest(self) -> tuple[float, bytes] | None:
        with self._lock:
            return self._latest

    def count(self) -> int:
        with self._lock:
            return self._count

    def wait_new(self, before: int, timeout: float = FRAME_WAIT_S):
        """Wait for an image published after the feed had received ``before`` images."""
        deadline = time.monotonic() + timeout
        while self.count() <= before:
            remaining = deadline - time.monotonic()
            if not (remaining > 0):
                return None
            time.sleep(min(0.005, remaining))
        return self.latest()

    def wait_after(self, count_marker: float, timeout: float = FRAME_WAIT_S):
        """Wait for an image stamped at or after `count_marker` (simulation seconds)."""
        deadline = time.monotonic() + timeout
        while True:
            latest = self.latest()
            if latest is not None and latest[0] + 1e-6 >= count_marker:
                return latest
            remaining = deadline - time.monotonic()
            if not (remaining > 0):
                return None
            time.sleep(min(0.005, remaining))


class CameraMover:
    """Move the screencast camera through the world's set_pose service."""

    def __init__(self, world_name: str) -> None:
        from gz.transport13 import Node

        self._node = Node()
        self._service = f"/world/{world_name}/set_pose"

    def move(self, pose: tuple[float, ...]) -> bool:
        from gz.msgs10.boolean_pb2 import Boolean
        from gz.msgs10.pose_pb2 import Pose

        req = Pose()
        req.name = CAMERA_MODEL
        req.position.x, req.position.y, req.position.z = pose[0], pose[1], pose[2]
        (
            req.orientation.w,
            req.orientation.x,
            req.orientation.y,
            req.orientation.z,
        ) = pose[3], pose[4], pose[5], pose[6]
        executed, response = self._node.request(self._service, req, Pose, Boolean, 1000)
        return bool(executed and response is not None and response.data)

    def close(self) -> None:
        self._node = None


def saved_frames(directory: Path) -> list[Path]:
    """PNG frames the screencast camera has written, oldest first."""
    frames: list[tuple[int, Path]] = []
    for path in directory.glob("*.png"):
        try:
            st = path.stat(follow_symlinks=False)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and st.st_size > 0:
            frames.append((st.st_mtime_ns, path))
    frames.sort(key=lambda item: (item[0], item[1].name))
    return [path for _, path in frames]


def read_saved_frame(path: Path) -> bytes | None:
    """RGB bytes of a saved camera PNG, or None if it is incomplete."""
    av = require_encoder()

    try:
        raw_png = read_regular_file_bytes(
            path, max_bytes=MAX_SAVED_PNG_BYTES, follow_symlinks=False
        )
    except (OSError, ValueError):
        return None
    if (
        classify_png(
            raw_png, max_bytes=MAX_SAVED_PNG_BYTES, expected_size=(WIDTH, HEIGHT)
        )
        != "valid"
    ):
        return None
    try:
        with av.open(io.BytesIO(raw_png), format="png_pipe") as container:
            if not container.streams.video:
                return None
            frame = next(container.decode(video=0))
            if frame.width != WIDTH or frame.height != HEIGHT:
                return None
            rf = frame.reformat(format="rgb24")
            if rf.width != WIDTH or rf.height != HEIGHT:
                return None
            plane = rf.planes[0]
            row_bytes = WIDTH * 3
            raw = bytes(plane)
            if plane.line_size == row_bytes:
                data = raw
            elif plane.line_size > row_bytes and len(raw) >= plane.line_size * HEIGHT:
                data = b"".join(
                    raw[y * plane.line_size : y * plane.line_size + row_bytes]
                    for y in range(HEIGHT)
                )
            else:
                return None
    except (
        IndexError,
        OSError,
        ValueError,
        StopIteration,
        RuntimeError,
        av.error.FFmpegError,
    ):
        return None
    if len(data) != WIDTH * HEIGHT * 3:
        return None
    return data


def wait_saved_frame(
    directory: Path, before: set[Path], timeout: float = FRAME_WAIT_S
) -> bytes | None:
    """Wait for a PNG written after the frames in before and return its RGB bytes."""
    deadline = time.monotonic() + timeout
    while True:
        fresh = [path for path in saved_frames(directory) if path not in before]
        for path in reversed(fresh):
            data = read_saved_frame(path)
            if data is not None:
                return data
        remaining = deadline - time.monotonic()
        if not (remaining > 0):
            return None
        time.sleep(min(0.02, remaining))


def _log_excerpt(text: str) -> str:
    """Last log lines plus lines reporting errors, warnings, EGL or GL state."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    keys = ("err", "fail", "egl", "exception", "wrn", "warn", "gl_")
    flagged = [line for line in lines if any(key in line.lower() for key in keys)]
    chosen = flagged[-6:]
    for line in lines[-15:]:
        if line not in chosen:
            chosen.append(line)
    return " | ".join(chosen)[-1500:]


def diagnostics(
    frames_dir: Path | None,
    *,
    transport_count: int | None = None,
    mover_ok: int | None = None,
    mover_failed: int | None = None,
) -> str:
    """Rendering diagnostics for a missing screencast image."""
    import os

    parts: list[str] = []
    home = os.environ.get("HOME", "")
    parts.append(f"uid={os.getuid()} home={home or '(unset)'}")
    if home:
        parts.append("home_writable=" + str(os.access(home, os.W_OK)))
    parts.append(
        "GZ_IP="
        + (os.environ.get("GZ_IP") or "(unset)")
        + " GZ_PARTITION="
        + (os.environ.get("GZ_PARTITION") or "(unset)")
    )
    if transport_count is not None:
        parts.append(f"transport_count={transport_count}")
    if mover_ok is not None or mover_failed is not None:
        parts.append(f"mover_ok={mover_ok} mover_failed={mover_failed}")
    if frames_dir is not None:
        try:
            names = sorted(path.name for path in frames_dir.iterdir())
        except OSError as exc:
            names = [f"unreadable: {exc}"]
        parts.append(f"saved_frames={names[:8]} count={len(names)}")
    logs: list[Path] = []
    if home:
        logs.extend(sorted(Path(home).glob(".gz/rendering/*.log"))[:3])
        logs.extend(sorted(Path(home).glob(".gz/*.log"))[:3])
    for log in logs:
        text = read_tail_text(log, max_bytes=65536, limit=65536)
        if not text:
            continue
        excerpt = _log_excerpt(text)
        if excerpt:
            parts.append(f"{log.name}: " + excerpt)
    return "; ".join(parts)


def frame_wait_timeout(*, first_frame: bool, transport_missed: bool) -> float:
    """Wall-clock seconds to wait for a screencast frame."""
    if first_frame:
        return FIRST_FRAME_STEP_WAIT_S
    if transport_missed:
        return 0.2
    return FRAME_WAIT_S
