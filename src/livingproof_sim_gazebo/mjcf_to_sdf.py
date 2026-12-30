# SPDX-License-Identifier: Apache-2.0
"""Translate a caller-supplied MJCF robot model into SDF 1.9 for Gazebo.

This module knows only the generic MJCF XML structure (defaults, includes,
bodies, inertial blocks, joints, geoms, sites, actuators, sensors, keyframes)
and the livingproof-sim robot_model schema. It never imports livingproof_robot
or any robot package.
"""

from __future__ import annotations

import errno
import hashlib
import itertools
import math
import os
import re
import stat
import sys
import warnings
import xml.etree.ElementTree as ET
from collections import UserString
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape
from xml.sax.saxutils import quoteattr

from livingproof_sim import ContractValidationError

from livingproof_sim_gazebo._worker_errors import (
    MAX_JSON_FILE_BYTES,
    read_regular_file_bytes,
)
from livingproof_sim_gazebo.realization import _number, _safe_repr

ROBOT_MODEL_NAME = "robot"
_EPS = 1e-12
_XML_WS = " \t\r\n"
_XML_WS_SPLIT_RE = re.compile(r"[ \t\r\n]+")
_STRICT_INT_RE = re.compile(r"^[+-]?[0-9]+\Z", re.ASCII)
_STRICT_FLOAT_RE = re.compile(
    r"^(?:[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[+-]?(?:inf(?:inity)?|nan))\Z",
    re.ASCII | re.IGNORECASE,
)


def _parse_strict_int(text: str) -> int:
    stripped = text.strip(_XML_WS)
    if not _STRICT_INT_RE.fullmatch(stripped):
        raise ValueError(f"invalid MJCF integer literal: {text!r}")
    sign = ""
    digits = stripped
    if digits[0] in "+-":
        sign = digits[0]
        digits = digits[1:]
    digits = digits.lstrip("0") or "0"
    try:
        return int(sign + digits)
    except ValueError as exc:
        raise ValueError(f"invalid MJCF integer literal: {text[:40]!r}") from exc


def _parse_strict_float(text: str) -> float:
    stripped = text.strip(_XML_WS)
    if not _STRICT_FLOAT_RE.fullmatch(stripped):
        raise ValueError(f"invalid MJCF float literal: {text!r}")
    return float(stripped)


@dataclass(frozen=True)
class TranslatedRobot:
    """SDF XML fragment and runtime metadata for one translated MJCF robot."""

    sdf: str
    base_body: str
    model_name: str
    base_pose: tuple[float, float, float, float, float, float, float]
    joints: tuple[dict[str, Any], ...]
    actuators: tuple[dict[str, Any], ...]
    sensors: tuple[dict[str, Any], ...]
    colliders: tuple[dict[str, Any], ...]
    initial_joint_positions: dict[str, float]
    initial_link_states: dict[str, dict[str, Any]]
    initial_actuator_targets: dict[str, float]


def _floats(text: str | None, expected: int | None = None) -> list[float]:
    if text is None:
        if expected is not None:
            raise ValueError(f"expected {expected} numbers, got 0: {text!r}")
        return []
    stripped = text.strip(_XML_WS)
    values = (
        [_parse_strict_float(tok) for tok in _XML_WS_SPLIT_RE.split(stripped)]
        if stripped
        else []
    )
    if expected is not None and len(values) != expected:
        raise ValueError(f"expected {expected} numbers, got {len(values)}: {text!r}")
    return values


def quat_normalize(
    q: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    w, x, y, z = q
    if not all(math.isfinite(v) for v in (w, x, y, z)):
        return (math.nan, math.nan, math.nan, math.nan)
    scale = max(abs(w), abs(x), abs(y), abs(z))
    if scale == 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    sw, sx, sy, sz = w / scale, x / scale, y / scale, z / scale
    norm_scaled = math.hypot(sw, sx, sy, sz)
    return (sw / norm_scaled, sx / norm_scaled, sy / norm_scaled, sz / norm_scaled)


def quat_mul(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def quat_conj(
    q: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (q[0], -q[1], -q[2], -q[3])


def quat_rotate(
    q: tuple[float, float, float, float], v: tuple[float, float, float]
) -> tuple[float, float, float]:
    w, x, y, z = quat_normalize(q)
    vx, vy, vz = v
    max_abs = max(abs(vx), abs(vy), abs(vz))
    scale = 1.0
    if max_abs > 0.25 * sys.float_info.max and math.isfinite(max_abs):
        # Exact power-of-two downscale keeps (2*y)*vz - (2*z)*vy finite without rounding.
        vx *= 0.25
        vy *= 0.25
        vz *= 0.25
        scale = 4.0
    if math.isfinite(max_abs):
        tx = (2.0 * y) * vz - (2.0 * z) * vy
        ty = (2.0 * z) * vx - (2.0 * x) * vz
        tz = (2.0 * x) * vy - (2.0 * y) * vx
    else:
        tx = 2.0 * (y * vz - z * vy)
        ty = 2.0 * (z * vx - x * vz)
        tz = 2.0 * (x * vy - y * vx)
    rx = vx + w * tx + (y * tz - z * ty)
    ry = vy + w * ty + (z * tx - x * tz)
    rz = vz + w * tz + (x * ty - y * tx)
    if scale != 1.0:
        return (rx * scale, ry * scale, rz * scale)
    return (rx, ry, rz)


def quat_from_yaw(yaw_rad: float) -> tuple[float, float, float, float]:
    half = 0.5 * yaw_rad
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _normalize_vec3(
    v: tuple[float, float, float],
) -> tuple[float, float, float] | None:
    vx, vy, vz = v
    if not all(math.isfinite(c) for c in (vx, vy, vz)):
        return None
    scale = max(abs(vx), abs(vy), abs(vz))
    if scale == 0.0:
        return (0.0, 0.0, 0.0)
    sx, sy, sz = vx / scale, vy / scale, vz / scale
    norm_scaled = math.hypot(sx, sy, sz)
    return (sx / norm_scaled, sy / norm_scaled, sz / norm_scaled)


def quat_from_axis_angle(
    axis: tuple[float, float, float], angle_rad: float
) -> tuple[float, float, float, float]:
    if not math.isfinite(angle_rad):
        return (math.nan, math.nan, math.nan, math.nan)
    unit = _normalize_vec3(axis)
    if unit is None:
        return (math.nan, math.nan, math.nan, math.nan)
    ux, uy, uz = unit
    if ux == 0.0 and uy == 0.0 and uz == 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    half = 0.5 * angle_rad
    s = math.sin(half)
    return quat_normalize((math.cos(half), ux * s, uy * s, uz * s))


def quat_to_rpy(q: tuple[float, float, float, float]) -> tuple[float, float, float]:
    w, x, y, z = quat_normalize(q)
    if not all(math.isfinite(v) for v in (w, x, y, z)):
        return (math.nan, math.nan, math.nan)
    sinp = 2.0 * (w * y - z * x)
    # Near pitch = ±90 deg, roll and yaw terms collapse to rounding noise, so
    # fix roll = 0 and solve the combined yaw ∓ roll angle directly.
    if abs(sinp) >= 1.0 - 1e-14:
        pitch = math.copysign(0.5 * math.pi, sinp)
        yaw = math.atan2(2.0 * (w * z - x * y), (w * w + y * y) - (x * x + z * z))
        return (0.0, pitch, yaw)

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return (roll, pitch, yaw)


def _quat_from_z_to(
    direction: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    unit = _normalize_vec3(direction)
    if unit is None:
        return (math.nan, math.nan, math.nan, math.nan)
    dx, dy, dz = unit
    if dx == 0.0 and dy == 0.0 and dz >= 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    if dz < 0.0:
        if dx == 0.0 and dy == 0.0:
            return (0.0, 1.0, 0.0, 0.0)
        h = math.hypot(dx, dy)
        return quat_normalize((h / (1.0 - dz), -dy / h, dx / h, 0.0))
    return quat_normalize((1.0 + dz, -dy, dx, 0.0))


_EULER_AXES = "xyzXYZ"


def _parse_eulerseq(raw: str | None) -> str:
    """Validate MJCF ``<compiler eulerseq>`` (default ``xyz``)."""
    if raw is None:
        return "xyz"
    if len(raw) != 3 or any(c not in _EULER_AXES for c in raw):
        raise ValueError(
            "MJCF compiler eulerseq must be exactly 3 characters from "
            f"'x', 'y', 'z', 'X', 'Y', 'Z', got {raw!r}."
        )
    return raw


def _quat_from_euler(
    angles: tuple[float, float, float], eulerseq: str
) -> tuple[float, float, float, float]:
    """MuJoCo euler convention: a lowercase axis is intrinsic (post-multiply),
    an uppercase axis is extrinsic (pre-multiply), applied per character in order."""
    if not all(math.isfinite(a) for a in angles):
        return (math.nan, math.nan, math.nan, math.nan)
    quat = (1.0, 0.0, 0.0, 0.0)
    for axis, angle in zip(eulerseq, angles, strict=True):
        half = 0.5 * angle
        c, sn = math.cos(half), math.sin(half)
        if axis in "xX":
            rot = (c, sn, 0.0, 0.0)
        elif axis in "yY":
            rot = (c, 0.0, sn, 0.0)
        else:
            rot = (c, 0.0, 0.0, sn)
        if axis.islower():
            quat = quat_mul(quat, rot)
        else:
            quat = quat_mul(rot, quat)
    return quat_normalize(quat)


def _unit_vec3(v: tuple[float, float, float]) -> tuple[float, float, float] | None:
    """Normalize a finite vector, or None when it is non-finite or (near) zero."""
    unit = _normalize_vec3(v)
    if unit is None or unit == (0.0, 0.0, 0.0):
        return None
    return unit


def _quat_from_xyaxes(values: list[float]) -> tuple[float, float, float, float]:
    """MuJoCo ``xyaxes``: Gram-Schmidt the x and y axes, z = x cross y."""
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"MJCF xyaxes requires 6 finite numbers, got {values!r}.")
    x = _unit_vec3((values[0], values[1], values[2]))
    if x is None:
        raise ValueError(f"MJCF xyaxes x axis is zero, got {values!r}.")
    y_unit = _unit_vec3((values[3], values[4], values[5]))
    if y_unit is None:
        raise ValueError(f"MJCF xyaxes y axis is zero, got {values!r}.")
    dot = y_unit[0] * x[0] + y_unit[1] * x[1] + y_unit[2] * x[2]
    y_perp = (
        y_unit[0] - dot * x[0],
        y_unit[1] - dot * x[1],
        y_unit[2] - dot * x[2],
    )
    if math.hypot(*y_perp) < _EPS:
        raise ValueError(
            f"MJCF xyaxes y axis is parallel to the x axis, got {values!r}."
        )
    y = _unit_vec3(y_perp)
    if y is None:
        raise ValueError(
            f"MJCF xyaxes y axis is parallel to the x axis, got {values!r}."
        )
    z = (
        x[1] * y[2] - x[2] * y[1],
        x[2] * y[0] - x[0] * y[2],
        x[0] * y[1] - x[1] * y[0],
    )
    # Rotation matrix with columns x, y, z (Shepperd's method).
    m00, m10, m20 = x
    m01, m11, m21 = y
    m02, m12, m22 = z
    trace = m00 + m11 + m22
    if trace > 0.0:
        sq = math.sqrt(trace + 1.0) * 2.0
        q = (0.25 * sq, (m21 - m12) / sq, (m02 - m20) / sq, (m10 - m01) / sq)
    elif m00 > m11 and m00 > m22:
        sq = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = ((m21 - m12) / sq, 0.25 * sq, (m01 + m10) / sq, (m02 + m20) / sq)
    elif m11 > m22:
        sq = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = ((m02 - m20) / sq, (m01 + m10) / sq, 0.25 * sq, (m12 + m21) / sq)
    else:
        sq = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = ((m10 - m01) / sq, (m02 + m20) / sq, (m12 + m21) / sq, 0.25 * sq)
    return quat_normalize(q)


_ORIENTATION_ATTRS = ("quat", "euler", "axisangle", "xyaxes", "zaxis")


def _quat_from_attrs(
    attrs: dict[str, str], angle_deg: bool, eulerseq: str = "xyz"
) -> tuple[float, float, float, float]:
    present = [key for key in _ORIENTATION_ATTRS if key in attrs]
    if len(present) > 1:
        raise ValueError(
            f"MJCF element specifies conflicting orientation attributes: "
            f"{', '.join(present)}."
        )
    if "quat" in attrs:
        w, x, y, z = _floats(attrs["quat"], 4)
        if (
            all(math.isfinite(v) for v in (w, x, y, z))
            and max(abs(w), abs(x), abs(y), abs(z)) == 0.0
        ):
            raise ValueError("MJCF quat cannot be all zeros.")
        return quat_normalize((w, x, y, z))
    if "euler" in attrs:
        ex, ey, ez = _floats(attrs["euler"], 3)
        if angle_deg:
            ex, ey, ez = math.radians(ex), math.radians(ey), math.radians(ez)
        return _quat_from_euler((ex, ey, ez), eulerseq)
    if "axisangle" in attrs:
        ax, ay, az, ang = _floats(attrs["axisangle"], 4)
        if not all(math.isfinite(v) for v in (ax, ay, az, ang)):
            return (math.nan, math.nan, math.nan, math.nan)
        if ax == 0.0 and ay == 0.0 and az == 0.0:
            raise ValueError("MJCF axisangle axis cannot be zero.")
        if angle_deg:
            ang = math.radians(ang)
        return quat_from_axis_angle((ax, ay, az), ang)
    if "xyaxes" in attrs:
        return _quat_from_xyaxes(_floats(attrs["xyaxes"], 6))
    if "zaxis" in attrs:
        zx, zy, zz = _floats(attrs["zaxis"], 3)
        if all(math.isfinite(v) for v in (zx, zy, zz)) and (
            zx == 0.0 and zy == 0.0 and zz == 0.0
        ):
            raise ValueError("MJCF zaxis cannot be zero.")
        return _quat_from_z_to((zx, zy, zz))
    return (1.0, 0.0, 0.0, 0.0)


def _pose_str(
    pos: tuple[float, float, float], quat: tuple[float, float, float, float]
) -> str:
    r, p, y = quat_to_rpy(quat)
    return " ".join(repr(float(v)) for v in (pos[0], pos[1], pos[2], r, p, y))


_MAX_INCLUDE_DEPTH = 32
_MAX_INCLUDE_FILES = 128
_MAX_EXPANDED_ELEMENTS = 100_000


_SUPPORTS_INCLUDE_DIR_FD = (
    os.open in os.supports_dir_fd
    and os.stat in os.supports_dir_fd
    and os.stat in os.supports_follow_symlinks
    and hasattr(os, "O_NOFOLLOW")
    and hasattr(os, "O_DIRECTORY")
)


def _split_include_path(
    base_dir: Path, rel: str, rel_path: Path
) -> tuple[Path, list[str], str | None]:
    """Split an MJCF <include> path without collapsing trailing '/' or '/.'."""
    sep_pat = r"[/\\]+" if os.sep == "\\" else r"/+"
    if rel_path.is_absolute():
        anchor = Path(rel_path.anchor)
        tail = rel[len(rel_path.anchor) :]
    else:
        anchor = base_dir
        tail = rel
    has_trailing_sep = tail.endswith("/") or (os.sep != "/" and tail.endswith(os.sep))
    raw_parts = [p for p in re.split(sep_pat, tail) if p]
    if has_trailing_sep or not raw_parts:
        return anchor, raw_parts, None
    return anchor, raw_parts[:-1], raw_parts[-1]


def _open_include_no_symlink(
    base_dir: Path, rel: str, rel_path: Path, raw_inc: Path
) -> int:
    """Open an MJCF <include> file without following symlinks in any component of rel."""
    anchor, dir_parts, final_part = _split_include_path(base_dir, rel, rel_path)
    if not dir_parts and final_part is None:
        raise OSError(errno.EISDIR, os.strerror(errno.EISDIR), str(raw_inc))
    cloexec = getattr(os, "O_CLOEXEC", 0)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | cloexec
    step_flags = dir_flags | os.O_NOFOLLOW
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | nonblock | cloexec
    cur_fd: int | None = os.open(anchor, dir_flags)
    try:
        for part in dir_parts:
            try:
                next_fd = os.open(part, step_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno == errno.ENOTDIR:
                    try:
                        part_st = os.stat(part, dir_fd=cur_fd, follow_symlinks=False)
                    except OSError:
                        raise exc from None
                    if stat.S_ISLNK(part_st.st_mode):
                        raise OSError(
                            errno.ELOOP, os.strerror(errno.ELOOP), str(raw_inc)
                        ) from exc
                raise
            old_fd = cur_fd
            cur_fd = next_fd
            os.close(old_fd)
        if final_part is None or final_part in (".", ".."):
            raise OSError(errno.EISDIR, os.strerror(errno.EISDIR), str(raw_inc))
        return os.open(final_part, file_flags, dir_fd=cur_fd)
    finally:
        if cur_fd is not None:
            try:
                os.close(cur_fd)
            except OSError:
                pass


def _expand_includes(
    element: ET.Element,
    base_dir: Path,
    _active: frozenset[Path] = frozenset(),
    _depth: int = 0,
    _state: dict[str, int] | None = None,
) -> None:
    """Replace <include file="..."/> children in-place with included children."""
    if _state is None:
        _state = {"files": 0, "elements": sum(1 for _ in element.iter())}
        if _state["elements"] > _MAX_EXPANDED_ELEMENTS:
            raise ValueError(
                f"MJCF expanded XML element count exceeds limit ({_MAX_EXPANDED_ELEMENTS})."
            )
    stack: list[tuple[Any, ...]] = [("visit", element, 0, base_dir, _active, _depth)]
    while stack:
        frame = stack.pop()
        if frame[0] == "splice":
            _, parent, idx, inc_child, inc_root, p_base, p_active, p_depth = frame
            parent.remove(inc_child)
            inc_children = list(inc_root)
            for offset, inc_child_el in enumerate(inc_children):
                parent.insert(idx + offset, inc_child_el)
            stack.append(
                ("visit", parent, idx + len(inc_children), p_base, p_active, p_depth)
            )
            continue
        _, cur_el, i, cur_base, cur_active, cur_depth = frame
        while i < len(cur_el):
            child = cur_el[i]
            if child.tag == "include":
                extra_attrs = sorted(set(child.attrib) - {"file"})
                if extra_attrs:
                    raise ValueError(
                        f"<include> element has unsupported attribute(s): {', '.join(extra_attrs)}."
                    )
                if len(child) > 0:
                    raise ValueError("<include> element cannot have child elements.")
                if child.text and child.text.strip(_XML_WS):
                    raise ValueError("<include> element cannot contain text.")
                rel = child.get("file")
                if not rel:
                    raise ValueError("<include> element missing file attribute.")
                if cur_depth + 1 > _MAX_INCLUDE_DEPTH:
                    raise ValueError(
                        f"MJCF include nesting exceeds limit ({_MAX_INCLUDE_DEPTH}): {rel!r}"
                    )
                if _state["files"] + 1 > _MAX_INCLUDE_FILES:
                    raise ValueError(
                        f"MJCF include count exceeds limit ({_MAX_INCLUDE_FILES}): {rel!r}"
                    )
                _state["files"] += 1
                rel_path = Path(rel)
                raw_inc = rel_path if rel_path.is_absolute() else cur_base / rel_path
                if _SUPPORTS_INCLUDE_DIR_FD:
                    inc_fd = _open_include_no_symlink(cur_base, rel, rel_path, raw_inc)
                    owned = True
                    try:
                        st = os.fstat(inc_fd)
                        if not stat.S_ISREG(st.st_mode):
                            raise OSError(
                                errno.EINVAL, "not a regular file", str(raw_inc)
                            )
                        inc_path = raw_inc.resolve()
                        try:
                            resolved_st = os.stat(inc_path)
                        except FileNotFoundError as exc:
                            raise OSError(
                                errno.ELOOP, os.strerror(errno.ELOOP), str(raw_inc)
                            ) from exc
                        if (resolved_st.st_dev, resolved_st.st_ino) != (
                            st.st_dev,
                            st.st_ino,
                        ):
                            raise OSError(
                                errno.ELOOP, os.strerror(errno.ELOOP), str(raw_inc)
                            )
                        if inc_path in cur_active:
                            raise ValueError(f"MJCF include cycle detected: {rel!r}")
                        fh = os.fdopen(inc_fd, "rb")
                        owned = False
                        with fh:
                            inc_bytes = fh.read(MAX_JSON_FILE_BYTES + 1)
                    finally:
                        if owned:
                            try:
                                os.close(inc_fd)
                            except OSError:
                                pass
                    if len(inc_bytes) > MAX_JSON_FILE_BYTES:
                        raise ValueError(
                            f"file exceeds maximum size ({MAX_JSON_FILE_BYTES} bytes)"
                        )
                else:
                    cur, dir_parts, final_part = _split_include_path(
                        cur_base, rel, rel_path
                    )
                    for part in dir_parts:
                        cur = cur / part
                        try:
                            st = os.lstat(cur)
                        except FileNotFoundError:
                            raise FileNotFoundError(
                                errno.ENOENT,
                                f"MJCF include file not found: {rel!r}",
                                str(raw_inc),
                            ) from None
                        if stat.S_ISLNK(st.st_mode):
                            raise OSError(
                                errno.ELOOP, os.strerror(errno.ELOOP), str(raw_inc)
                            )
                        if not stat.S_ISDIR(st.st_mode):
                            raise NotADirectoryError(
                                errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(raw_inc)
                            )
                    if final_part is None or final_part in (".", ".."):
                        raise OSError(
                            errno.EISDIR, os.strerror(errno.EISDIR), str(raw_inc)
                        )
                    cur = cur / final_part
                    try:
                        final_st = os.lstat(cur)
                    except FileNotFoundError:
                        raise FileNotFoundError(
                            errno.ENOENT,
                            f"MJCF include file not found: {rel!r}",
                            str(raw_inc),
                        ) from None
                    if stat.S_ISLNK(final_st.st_mode):
                        raise OSError(
                            errno.ELOOP, os.strerror(errno.ELOOP), str(raw_inc)
                        )
                    inc_path = raw_inc.resolve()
                    if inc_path in cur_active:
                        raise ValueError(f"MJCF include cycle detected: {rel!r}")
                    inc_bytes = read_regular_file_bytes(
                        raw_inc, max_bytes=MAX_JSON_FILE_BYTES, follow_symlinks=False
                    )
                inc_root = ET.fromstring(inc_bytes)
                if inc_root.tag not in ("mujoco", "mujocoinclude"):
                    raise ValueError(
                        f"MJCF include file {rel!r} must have root tag <mujoco> or "
                        f"<mujocoinclude>, got <{inc_root.tag}>."
                    )
                _state["elements"] += sum(1 for _ in inc_root.iter()) - 2
                if _state["elements"] > _MAX_EXPANDED_ELEMENTS:
                    raise ValueError(
                        "MJCF expanded XML element count exceeds limit "
                        f"({_MAX_EXPANDED_ELEMENTS})."
                    )
                stack.append(
                    (
                        "splice",
                        cur_el,
                        i,
                        child,
                        inc_root,
                        cur_base,
                        cur_active,
                        cur_depth,
                    )
                )
                stack.append(
                    (
                        "visit",
                        inc_root,
                        0,
                        inc_path.parent,
                        cur_active | {inc_path},
                        cur_depth + 1,
                    )
                )
                break
            if len(child) > 0:
                stack.append(("visit", cur_el, i + 1, cur_base, cur_active, cur_depth))
                stack.append(("visit", child, 0, cur_base, cur_active, cur_depth))
                break
            i += 1


_GEOM_NO_FROMTO_TAG = "#geom_no_fromto"
_SITE_NO_FROMTO_TAG = "#site_no_fromto"
_ACTUATOR_DEFAULT_TAGS = ("general", "motor", "position", "velocity")
_NON_JOINT_ACTUATOR_TRANSMISSION_ATTRS = (
    "tendon",
    "site",
    "refsite",
    "slidersite",
    "cranklength",
    "body",
    "jointinparent",
)
_KNOWN_ACTUATOR_TAGS = frozenset(
    {
        "general",
        "motor",
        "position",
        "velocity",
        "intvelocity",
        "orientation",
        "pid",
        "damper",
        "cylinder",
        "muscle",
        "adhesion",
        "dcmotor",
        "plugin",
    }
)


def _validate_default_general_attrs(entry_attrs: dict[str, str]) -> None:
    """Validate <default><general> schema attributes before shortcut reset."""
    if "timeconst" in entry_attrs:
        raise ValueError(
            "MJCF <default><general> attribute 'timeconst' is not part of the "
            "general actuator schema."
        )
    if "dynprm" in entry_attrs:
        raw_dynprm = entry_attrs["dynprm"]
        try:
            vals = _floats(raw_dynprm)
        except ValueError as exc:
            raise ValueError(
                f"MJCF <default><general> has invalid dynprm={raw_dynprm!r}: {exc}"
            ) from exc
        if not (1 <= len(vals) <= 10) or not all(math.isfinite(v) for v in vals):
            raise ValueError(
                f"MJCF <default><general> requires 1 to 10 finite dynprm values, "
                f"got {raw_dynprm!r}."
            )


def _update_attrs(dst: dict[str, str], src: dict[str, str]) -> None:
    """Update attributes, letting child range and orientation modes override inherited ones."""
    has_ctrl = "ctrlrange" in src
    has_inh = "inheritrange" in src
    if has_ctrl and not has_inh:
        dst.pop("inheritrange", None)
    elif has_inh and not has_ctrl:
        dst.pop("ctrlrange", None)
    src_orients = [key for key in _ORIENTATION_ATTRS if key in src]
    if len(src_orients) > 1:
        raise ValueError(
            f"MJCF element specifies conflicting orientation attributes: "
            f"{', '.join(src_orients)}."
        )
    if "fromto" in src:
        if "pos" in src or src_orients:
            raise ValueError(
                "MJCF element cannot combine fromto with pos or orientation attributes."
            )
        dst.pop("pos", None)
        for key in _ORIENTATION_ATTRS:
            dst.pop(key, None)
    else:
        if "pos" in src or src_orients:
            dst.pop("fromto", None)
        if len(src_orients) == 1:
            for key in _ORIENTATION_ATTRS:
                if key != src_orients[0]:
                    dst.pop(key, None)
    dst.update(src)


def _collect_defaults_with_hierarchy(
    root: ET.Element,
) -> tuple[
    dict[str, dict[str, dict[str, str]]],
    dict[str, dict[str, dict[str, str]]],
    dict[str, str],
    dict[str, list[tuple[str, dict[str, str]]]],
    dict[str, tuple[list[tuple[str, dict[str, str], int]], dict[int, int] | None]],
]:
    """Build resolved defaults, per-class own attributes, parent links, ordered actuator entries, and block-scoped history."""
    own_by_class: dict[str, dict[str, dict[str, str]]] = {"": {}}
    actuator_entries_by_class: dict[str, list[tuple[str, dict[str, str]]]] = {"": []}
    tag_history_by_class: dict[str, list[tuple[str, dict[str, str], int]]] = {"": []}
    parent_block_cutoff: dict[str, dict[int, int]] = {}
    parents: dict[str, str] = {}
    all_parent_edges: dict[str, set[str]] = {}
    next_block_id = 0

    def _can_reach(start: str, target: str) -> bool:
        stack = [start]
        seen: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur == target:
                return True
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(all_parent_edges.get(cur, ()))
        return False

    def _enter_default(
        node: ET.Element, parent_cls: str | None
    ) -> tuple[ET.Element, str | None, int, int, str]:
        nonlocal next_block_id
        cls = node.get("class", "")
        if parent_cls is not None and not cls:
            raise ValueError(
                "Nested MJCF <default> element must specify a non-empty class attribute."
            )
        if cls != "" and parent_cls is not None:
            if _can_reach(parent_cls, cls):
                raise ValueError(f"MJCF default class cycle involving {cls!r}.")
            all_parent_edges.setdefault(cls, set()).add(parent_cls)
            if cls not in parents:
                parents[cls] = parent_cls
        block_id = next_block_id
        next_block_id += 1
        own_by_class.setdefault(cls, {})
        actuator_entries_by_class.setdefault(cls, [])
        tag_history_by_class.setdefault(cls, [])
        return (node, parent_cls, 0, block_id, cls)

    for top_node in root.findall("default"):
        top_parent = None if top_node.get("class", "") == "" else ""
        default_stack: list[tuple[ET.Element, str | None, int, int, str]] = [
            _enter_default(top_node, top_parent)
        ]
        while default_stack:
            node, parent_cls, idx, block_id, cls = default_stack.pop()
            own = own_by_class[cls]
            act_entries = actuator_entries_by_class[cls]
            hist = tag_history_by_class[cls]
            while idx < len(node):
                child = node[idx]
                if child.tag == "default":
                    child_cls = child.get("class", "")
                    if child_cls != "" and (
                        child_cls not in parents or parents[child_cls] == cls
                    ):
                        parent_block_cutoff.setdefault(child_cls, {}).setdefault(
                            block_id, len(hist)
                        )
                    default_stack.append((node, parent_cls, idx + 1, block_id, cls))
                    default_stack.append(_enter_default(child, cls))
                    break
                attrib_copy = dict(child.attrib)
                if child.tag == "general":
                    _validate_default_general_attrs(attrib_copy)
                _update_attrs(own.setdefault(child.tag, {}), attrib_copy)
                hist.append((child.tag, attrib_copy, block_id))
                if child.tag in _ACTUATOR_DEFAULT_TAGS:
                    act_entries.append((child.tag, attrib_copy))
                idx += 1

    def _class_chain(cls: str) -> list[str]:
        chain: list[str] = []
        cur: str | None = cls
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            if cur in parents:
                parent = parents[cur]
                if parent == cur:
                    raise ValueError(f"MJCF default class cycle involving {cur!r}.")
                cur = parent
            elif cur != "":
                cur = ""
            else:
                cur = None
        return chain

    resolved: dict[str, dict[str, dict[str, str]]] = {}
    for cls in own_by_class:
        merged: dict[str, dict[str, str]] = {}
        chain = _class_chain(cls)
        # Walk root -> leaf; when supplying a parent to a direct child, skip entries
        # written later inside that same <default> block after the child was declared,
        # while still letting separate later top-level/parent-only redeclared blocks propagate.
        for pos in range(len(chain) - 1, -1, -1):
            level = chain[pos]
            child_level = chain[pos - 1] if pos > 0 else None
            cutoffs = (
                parent_block_cutoff.get(child_level)
                if child_level is not None
                else None
            )
            for idx, (tag, entry_attrs, blk) in enumerate(
                tag_history_by_class.get(level, ())
            ):
                if cutoffs is not None and blk in cutoffs and idx >= cutoffs[blk]:
                    continue
                _update_attrs(merged.setdefault(tag, {}), entry_attrs)
                if tag == "geom":
                    non_fromto = {k: v for k, v in entry_attrs.items() if k != "fromto"}
                    _update_attrs(
                        merged.setdefault(_GEOM_NO_FROMTO_TAG, {}), non_fromto
                    )
                elif tag == "site":
                    non_fromto = {k: v for k, v in entry_attrs.items() if k != "fromto"}
                    _update_attrs(
                        merged.setdefault(_SITE_NO_FROMTO_TAG, {}), non_fromto
                    )
        resolved[cls] = merged

    scoped_history = {
        cls: (tag_history_by_class.get(cls, []), parent_block_cutoff.get(cls))
        for cls in own_by_class
    }
    return resolved, own_by_class, parents, actuator_entries_by_class, scoped_history


def _collect_defaults(
    root: ET.Element,
) -> dict[str, dict[str, dict[str, str]]]:
    """Build class_name -> tag -> merged attributes from all <default> trees."""
    resolved, _own, _parents, _act_entries, _hist = _collect_defaults_with_hierarchy(
        root
    )
    return resolved


def _merged_attrs(
    element: ET.Element,
    tag: str,
    defaults: dict[str, dict[str, dict[str, str]]],
    active_class: str,
) -> dict[str, str]:
    cls = element.get("class") or active_class
    if cls and cls not in defaults:
        raise ValueError(f"Unknown MJCF default class {cls!r}.")
    base = dict(defaults.get(cls or "", {}).get(tag, {}))
    _update_attrs(base, element.attrib)
    return base


def _actuator_attrs(
    element: ET.Element,
    defaults: dict[str, dict[str, dict[str, str]]],
    own_by_class: dict[str, dict[str, dict[str, str]]] | None = None,
    parents: dict[str, str] | None = None,
    actuator_entries_by_class: dict[str, list[tuple[str, dict[str, str]]]]
    | None = None,
    scoped_history: dict[
        str, tuple[list[tuple[str, dict[str, str], int]], dict[int, int] | None]
    ]
    | None = None,
) -> dict[str, str]:
    cls = element.get("class") or ""
    if cls and cls not in defaults:
        raise ValueError(f"Unknown MJCF default class {cls!r}.")
    base: dict[str, str] = {}
    is_shortcut = element.tag in ("motor", "position", "velocity")

    def _merge_default_actuator(tag: str, entry_attrs: dict[str, str]) -> None:
        if tag == "general":
            _validate_default_general_attrs(entry_attrs)
        if tag == "general" and is_shortcut:
            overridden = (
                ("biastype", "gaintype", "dyntype", "dynprm")
                if element.tag == "motor"
                else ("biastype", "gaintype")
            )
            filtered = {k: v for k, v in entry_attrs.items() if k not in overridden}
            _update_attrs(base, filtered)
        else:
            _update_attrs(base, entry_attrs)

    if own_by_class is not None and parents is not None and is_shortcut:
        # Walk root -> leaf so a child <general> overrides a parent <motor>/<position>/<velocity>
        # without sibling shortcut tags leaking into one another within the same class.
        chain: list[str] = []
        cur: str | None = cls
        seen: set[str] = set()
        while cur is not None and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            if cur in parents:
                cur = parents[cur]
            elif cur != "":
                cur = ""
            else:
                cur = None
        for pos in range(len(chain) - 1, -1, -1):
            level = chain[pos]
            child_level = chain[pos - 1] if pos > 0 else None
            if scoped_history is not None:
                level_hist, _unused = scoped_history.get(level, ([], None))
                cutoffs = (
                    scoped_history.get(child_level, ([], None))[1]
                    if child_level is not None
                    else None
                )
                for idx, (tag, entry_attrs, blk) in enumerate(level_hist):
                    if cutoffs is not None and blk in cutoffs and idx >= cutoffs[blk]:
                        continue
                    if tag in ("general", element.tag):
                        _merge_default_actuator(tag, entry_attrs)
            elif actuator_entries_by_class is not None:
                # Replay <general> and this shortcut tag in document order within each class.
                for tag, entry_attrs in actuator_entries_by_class.get(level, ()):
                    if tag in ("general", element.tag):
                        _merge_default_actuator(tag, entry_attrs)
            else:
                level_own = own_by_class.get(level, {})
                _merge_default_actuator("general", level_own.get("general", {}))
                _merge_default_actuator(element.tag, level_own.get(element.tag, {}))
    else:
        cls_defaults = defaults.get(cls, {})
        if is_shortcut:
            # In MuJoCo, <motor>, <position>, and <velocity> are shortcuts for <general>.
            _merge_default_actuator("general", cls_defaults.get("general", {}))
        _merge_default_actuator(element.tag, cls_defaults.get(element.tag, {}))
    _update_attrs(base, element.attrib)
    return base


def _inertial_pose(
    body_el: ET.Element, angle_deg: bool, eulerseq: str = "xyz"
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    inertial = body_el.find("inertial")
    if inertial is None:
        return (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    attrs = inertial.attrib
    pos_list = _floats(attrs.get("pos"), 3) if "pos" in attrs else [0.0, 0.0, 0.0]
    pos = (pos_list[0], pos_list[1], pos_list[2])
    if not all(math.isfinite(v) for v in pos):
        raise ValueError(f"MJCF inertial requires finite pos, got {pos!r}.")
    quat = _quat_from_attrs(attrs, angle_deg, eulerseq)
    if not all(math.isfinite(v) for v in quat):
        raise ValueError(f"MJCF inertial requires finite orientation, got {quat!r}.")
    return pos, quat


def _rot_matrix_to_quat(
    m00: float,
    m01: float,
    m02: float,
    m10: float,
    m11: float,
    m12: float,
    m20: float,
    m21: float,
    m22: float,
) -> tuple[float, float, float, float]:
    """Convert a proper 3x3 rotation matrix to a normalized (w, x, y, z) quaternion."""
    trace = m00 + m11 + m22
    if trace > 0.0:
        sq = math.sqrt(trace + 1.0) * 2.0
        q = (0.25 * sq, (m21 - m12) / sq, (m02 - m20) / sq, (m10 - m01) / sq)
    elif m00 > m11 and m00 > m22:
        sq = math.sqrt(1.0 + m00 - m11 - m22) * 2.0
        q = ((m21 - m12) / sq, 0.25 * sq, (m01 + m10) / sq, (m02 + m20) / sq)
    elif m11 > m22:
        sq = math.sqrt(1.0 + m11 - m00 - m22) * 2.0
        q = ((m02 - m20) / sq, (m01 + m10) / sq, 0.25 * sq, (m12 + m21) / sq)
    else:
        sq = math.sqrt(1.0 + m22 - m00 - m11) * 2.0
        q = ((m10 - m01) / sq, (m02 + m20) / sq, (m12 + m21) / sq, 0.25 * sq)
    return quat_normalize(q)


def _principal_axes_quat(
    ixx: float, iyy: float, izz: float, ixy: float, ixz: float, iyz: float
) -> tuple[float, float, float, float]:
    """Return right-handed principal-axes quaternion for a symmetric 3x3 inertia tensor.

    Eigenvalues are sorted descending using MuJoCo's ``mju_eig3`` swap-and-negate
    convention for ``body_iquat`` / ``ximat`` (verified against MuJoCo 3.17.0 and 4.2.0).
    """
    if ixy == 0.0 and ixz == 0.0 and iyz == 0.0:
        if ixx >= iyy >= izz:
            return (1.0, 0.0, 0.0, 0.0)
        eigvals = [ixx, iyy, izz]
        v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    else:
        scale = max(abs(ixx), abs(iyy), abs(izz), abs(ixy), abs(ixz), abs(iyz))
        if not math.isfinite(scale) or scale == 0.0:
            return (1.0, 0.0, 0.0, 0.0)
        a = [
            [ixx / scale, ixy / scale, ixz / scale],
            [ixy / scale, iyy / scale, iyz / scale],
            [ixz / scale, iyz / scale, izz / scale],
        ]
        v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        tol = 1e-15
        for _ in range(50):
            # Pick largest off-diagonal entry (p, q).
            p, q = 0, 1
            max_off = abs(a[0][1])
            if abs(a[0][2]) > max_off:
                p, q, max_off = 0, 2, abs(a[0][2])
            if abs(a[1][2]) > max_off:
                p, q, max_off = 1, 2, abs(a[1][2])
            if max_off <= tol:
                break
            diff = a[q][q] - a[p][p]
            if abs(a[p][q]) < abs(diff) * 1e-16:
                t = a[p][q] / diff
            else:
                phi = diff / (2.0 * a[p][q])
                t = 1.0 / (abs(phi) + math.hypot(1.0, phi))
                if phi < 0.0:
                    t = -t
            c = 1.0 / math.hypot(1.0, t)
            s = t * c
            app, aqq, apq = a[p][p], a[q][q], a[p][q]
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = a[q][p] = 0.0
            for r in range(3):
                if r != p and r != q:
                    arp, arq = a[r][p], a[r][q]
                    a[r][p] = a[p][r] = c * arp - s * arq
                    a[r][q] = a[q][r] = s * arp + c * arq
            for r in range(3):
                vrp, vrq = v[r][p], v[r][q]
                v[r][p] = c * vrp - s * vrq
                v[r][q] = s * vrp + c * vrq
        eigvals = [a[0][0], a[1][1], a[2][2]]
    # Bubble-sort pairs (0, 1), (1, 2), (0, 1), negating the column moved right
    # on each swap so det stays +1 and principal-axis signs match mju_eig3.
    cols = [[v[r][k] for r in range(3)] for k in range(3)]
    for i, j in ((0, 1), (1, 2), (0, 1)):
        if eigvals[i] < eigvals[j]:
            eigvals[i], eigvals[j] = eigvals[j], eigvals[i]
            cols[i], cols[j] = cols[j], [-c for c in cols[i]]
    return _rot_matrix_to_quat(
        cols[0][0],
        cols[1][0],
        cols[2][0],
        cols[0][1],
        cols[1][1],
        cols[2][1],
        cols[0][2],
        cols[1][2],
        cols[2][2],
    )


def _inertial_sdf(
    body_el: ET.Element,
    angle_deg: bool,
    eulerseq: str = "xyz",
    *,
    pose: tuple[tuple[float, float, float], tuple[float, float, float, float]]
    | None = None,
) -> str:
    inertial = body_el.find("inertial")
    if inertial is None:
        return (
            "<inertial><mass>0.001</mass><inertia>"
            "<ixx>1e-6</ixx><iyy>1e-6</iyy><izz>1e-6</izz>"
            "<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
        )
    attrs = inertial.attrib
    mass = _parse_strict_float(attrs.get("mass", "0.001"))
    if not math.isfinite(mass) or mass < 0.0:
        raise ValueError(
            f"MJCF inertial requires finite non-negative mass, got {mass!r}."
        )
    if mass == 0.0:
        mass = 1e-4
    pos, quat = (
        pose if pose is not None else _inertial_pose(body_el, angle_deg, eulerseq)
    )
    if "diaginertia" in attrs and "fullinertia" in attrs:
        raise ValueError(
            "MJCF inertial cannot specify both 'diaginertia' and 'fullinertia'."
        )
    if "diaginertia" in attrs:
        ixx, iyy, izz = _floats(attrs["diaginertia"], 3)
        ixy = ixz = iyz = 0.0
        if not all(math.isfinite(v) for v in (ixx, iyy, izz)):
            raise ValueError(
                f"MJCF inertial requires finite inertia values, got "
                f"{(ixx, iyy, izz, ixy, ixz, iyz)!r}."
            )
        if ixx <= 0.0 or iyy <= 0.0 or izz <= 0.0:
            raise ValueError(
                f"MJCF inertial diaginertia requires strictly positive values, got "
                f"{(ixx, iyy, izz)!r}."
            )
        a, b, c = Fraction(ixx), Fraction(iyy), Fraction(izz)
        if a + b < c or a + c < b or b + c < a:
            raise ValueError(
                f"MJCF inertial diaginertia must satisfy the triangle inequality, got "
                f"{(ixx, iyy, izz)!r}."
            )
    elif "fullinertia" in attrs:
        ixx, iyy, izz, ixy, ixz, iyz = _floats(attrs["fullinertia"], 6)
        if not all(math.isfinite(v) for v in (ixx, iyy, izz, ixy, ixz, iyz)):
            raise ValueError(
                f"MJCF inertial requires finite inertia values, got "
                f"{(ixx, iyy, izz, ixy, ixz, iyz)!r}."
            )
        if ixx <= 0.0 or iyy <= 0.0 or izz <= 0.0:
            raise ValueError(
                f"MJCF inertial fullinertia requires positive diagonal values, got "
                f"{(ixx, iyy, izz, ixy, ixz, iyz)!r}."
            )
        a, b, c = Fraction(ixx), Fraction(iyy), Fraction(izz)
        d, e, f = Fraction(ixy), Fraction(ixz), Fraction(iyz)
        minor2 = a * b - d * d
        minor3 = a * (b * c - f * f) - d * (d * c - f * e) + e * (d * f - b * e)
        if minor2 <= 0 or minor3 <= 0:
            raise ValueError(
                f"MJCF inertial fullinertia must be positive definite, got "
                f"{(ixx, iyy, izz, ixy, ixz, iyz)!r}."
            )
        # Triangle inequality on eigenvalues <=> M = tr(I)*I - 2*I is positive semidefinite
        # <=> all seven principal minors (1x1, 2x2, and 3x3 determinant) are non-negative.
        ma = b + c - a
        mb = a + c - b
        mc = a + b - c
        m_ab = ma * mb - 4 * d * d
        m_ac = ma * mc - 4 * e * e
        m_bc = mb * mc - 4 * f * f
        m_det = (
            ma * mb * mc
            - 4 * ma * f * f
            - 4 * mb * e * e
            - 4 * mc * d * d
            - 16 * d * e * f
        )
        if ma < 0 or mb < 0 or mc < 0 or m_ab < 0 or m_ac < 0 or m_bc < 0 or m_det < 0:
            raise ValueError(
                f"MJCF inertial fullinertia must satisfy the triangle inequality, got "
                f"{(ixx, iyy, izz, ixy, ixz, iyz)!r}."
            )
        # Express fullinertia in the body frame and clear inertial orientation attrs
        # (upstream MuJoCo rejects combining fullinertia with them; retained here for compatibility).
        quat = (1.0, 0.0, 0.0, 0.0)
    else:
        ixx = iyy = izz = max(1e-6, mass * 1e-3)
        ixy = ixz = iyz = 0.0
    return (
        f"<inertial><pose>{_pose_str(pos, quat)}</pose>"
        f"<mass>{mass!r}</mass><inertia>"
        f"<ixx>{ixx!r}</ixx><iyy>{iyy!r}</iyy><izz>{izz!r}</izz>"
        f"<ixy>{ixy!r}</ixy><ixz>{ixz!r}</ixz><iyz>{iyz!r}</iyz>"
        "</inertia></inertial>"
    )


def _fromto_pose(
    fromto_raw: str, label: str
) -> tuple[tuple[float, float, float], tuple[float, float, float, float], float]:
    """Return (midpoint, quat, length) for an MJCF 6-float fromto attribute."""
    x1, y1, z1, x2, y2, z2 = _floats(fromto_raw, 6)
    pos = (
        0.5 * s if math.isfinite(s := x1 + x2) else 0.5 * x1 + 0.5 * x2,
        0.5 * s if math.isfinite(s := y1 + y2) else 0.5 * y1 + 0.5 * y2,
        0.5 * s if math.isfinite(s := z1 + z2) else 0.5 * z1 + 0.5 * z2,
    )
    if not all(math.isfinite(v) for v in pos):
        raise ValueError(f"{label} has non-finite fromto midpoint {pos!r}.")
    dx, dy, dz = x2 - x1, y2 - y1, z2 - z1
    length = math.hypot(dx, dy, dz)
    quat = _quat_from_z_to((dx, dy, dz))
    return pos, quat, length


def _parse_sensor_cutoff(
    s_attrs: dict[str, str], stype: str, sname: str
) -> float | None:
    """Validate optional MJCF sensor cutoff; return positive float or None when disabled."""
    cutoff_raw = s_attrs.get("cutoff")
    if cutoff_raw is None:
        return None
    try:
        cutoff = _parse_strict_float(cutoff_raw)
    except (OverflowError, ValueError) as exc:
        raise ValueError(
            f"MJCF {stype} sensor {sname!r} requires finite cutoff, got {cutoff_raw!r}."
        ) from exc
    if not math.isfinite(cutoff):
        raise ValueError(
            f"MJCF {stype} sensor {sname!r} requires finite cutoff, got {cutoff_raw!r}."
        )
    return cutoff if cutoff > 0.0 else None


def _geom_spec(
    geom_el: ET.Element,
    defaults: dict[str, dict[str, dict[str, str]]],
    active_class: str,
    angle_deg: bool,
    fallback_name: str,
    pair_attrs: dict[str, str] | None = None,
    eulerseq: str = "xyz",
    world_excluded: bool = False,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Return (is_collidable, sdf_collision_xml, collider_metadata) for one MJCF geom."""
    attrs = _merged_attrs(geom_el, "geom", defaults, active_class)
    gtype = attrs.get("type", "sphere")
    if gtype not in ("sphere", "box", "cylinder", "capsule"):
        return False, "", None
    geom_cls = geom_el.get("class") or active_class
    if (
        "fromto" in defaults.get(geom_cls or "", {}).get("geom", {})
        and gtype not in ("capsule", "cylinder")
        and "fromto" not in geom_el.attrib
    ):
        attrs = _merged_attrs(geom_el, _GEOM_NO_FROMTO_TAG, defaults, active_class)
    contype = _parse_strict_int(attrs.get("contype", "1"))
    conaffinity = _parse_strict_int(attrs.get("conaffinity", "1"))
    # Match livingproof-sim-mujoco (#406 / PR #412): world geoms carry bits 0 and 1
    # (contype=3, conaffinity=3) and robot geoms with contype="0" conaffinity="0"
    # are given conaffinity=2, so supported primitives collide with the world iff
    # 0/0, sharing bit 0 or bit 1, or referenced by an external <contact><pair>
    # (which overrides bitmask filtering and <contact><exclude> in MuJoCo), while
    # <self_collide>false</self_collide> prevents robot self-collision.
    # Disjoint non-zero masks without an external <pair> stay non-collidable, and
    # bodies named in <contact><exclude body1="world" .../> stay non-collidable
    # unless overridden by an external <contact><pair>.
    collidable = (pair_attrs is not None) or (
        not world_excluded
        and ((contype == 0 and conaffinity == 0) or bool((contype | conaffinity) & 3))
    )
    if not collidable:
        return False, "", None
    name = attrs.get("name") or fallback_name

    use_fromto = "fromto" in attrs
    if use_fromto and gtype not in ("capsule", "cylinder"):
        if "fromto" in geom_el.attrib:
            return False, "", None
        use_fromto = False
    if use_fromto:
        pos, quat, length = _fromto_pose(attrs["fromto"], f"MJCF {gtype} geom {name!r}")
        sizes = _floats(attrs.get("size"))
        if "size" in attrs and not sizes:
            raise ValueError(
                f"MJCF {gtype} geom {name!r} has empty size {attrs.get('size')!r}."
            )
        if len(sizes) > 3:
            raise ValueError(
                f"MJCF {gtype} geom {name!r} requires at most 3 finite size values, got {sizes!r}."
            )
        if not sizes:
            raise ValueError(
                f"MJCF {gtype} geom {name!r} requires a radius size value."
            )
        radius = sizes[0]
    else:
        pos_l = _floats(attrs.get("pos"), 3) if "pos" in attrs else [0.0, 0.0, 0.0]
        pos = (pos_l[0], pos_l[1], pos_l[2])
        if not all(math.isfinite(v) for v in pos):
            raise ValueError(
                f"MJCF {gtype} geom {name!r} requires finite pos, got {pos!r}."
            )
        quat = _quat_from_attrs(attrs, angle_deg, eulerseq)
        if not all(math.isfinite(v) for v in quat):
            raise ValueError(
                f"MJCF {gtype} geom {name!r} requires finite orientation, got {quat!r}."
            )
        sizes = _floats(attrs.get("size"))
        if "size" in attrs and not sizes:
            raise ValueError(
                f"MJCF {gtype} geom {name!r} has empty size {attrs.get('size')!r}."
            )
        if len(sizes) > 3:
            raise ValueError(
                f"MJCF {gtype} geom {name!r} requires at most 3 finite size values, got {sizes!r}."
            )
        if gtype in ("cylinder", "capsule") and len(sizes) < 2:
            raise ValueError(
                f"MJCF {gtype} geom {name!r} requires 2 size values (radius, half-length) "
                "when fromto is omitted."
            )
        if gtype == "sphere" and not sizes:
            raise ValueError(f"MJCF sphere geom {name!r} requires a radius size value.")
        radius = sizes[0] if sizes else 0.0
        length = (2.0 * sizes[1]) if len(sizes) >= 2 else 0.0

    if gtype == "sphere":
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError(
                f"MJCF sphere geom {name!r} requires a finite positive radius, got {radius!r}."
            )
        geom_xml = f"<geometry><sphere><radius>{radius!r}</radius></sphere></geometry>"
        params: dict[str, Any] = {"radius": radius}
    elif gtype == "box":
        if len(sizes) < 3:
            raise ValueError(f"MJCF box geom {name!r} requires 3 size values.")
        sx, sy, sz = 2.0 * sizes[0], 2.0 * sizes[1], 2.0 * sizes[2]
        if not all(math.isfinite(v) and v > 0.0 for v in (sx, sy, sz)):
            raise ValueError(
                f"MJCF box geom {name!r} requires finite positive sizes, got {(sx, sy, sz)!r}."
            )
        geom_xml = f"<geometry><box><size>{sx!r} {sy!r} {sz!r}</size></box></geometry>"
        params = {"size": [sx, sy, sz]}
    elif gtype == "cylinder":
        if not (
            math.isfinite(radius)
            and radius > 0.0
            and math.isfinite(length)
            and length > 0.0
        ):
            raise ValueError(
                f"MJCF cylinder geom {name!r} requires finite positive radius and length, "
                f"got radius={radius!r}, length={length!r}."
            )
        geom_xml = (
            f"<geometry><cylinder><radius>{radius!r}</radius>"
            f"<length>{length!r}</length></cylinder></geometry>"
        )
        params = {"radius": radius, "length": length}
    elif gtype == "capsule":
        if not (
            math.isfinite(radius)
            and radius > 0.0
            and math.isfinite(length)
            and length > 0.0
        ):
            raise ValueError(
                f"MJCF capsule geom {name!r} requires finite positive radius and length, "
                f"got radius={radius!r}, length={length!r}."
            )
        geom_xml = (
            f"<geometry><capsule><radius>{radius!r}</radius>"
            f"<length>{length!r}</length></capsule></geometry>"
        )
        params = {"radius": radius, "length": length}
    if not all(math.isfinite(v) for v in sizes):
        raise ValueError(
            f"MJCF {gtype} geom {name!r} requires at most 3 finite size values, got {sizes!r}."
        )

    pair_mu = _pair_friction_mu(pair_attrs, name) if pair_attrs else None
    geom_friction = _floats(attrs.get("friction"))
    if "friction" in attrs and not geom_friction:
        raise ValueError(
            f"MJCF {gtype} geom {name!r} has empty friction {attrs.get('friction')!r}."
        )
    if len(geom_friction) > 3 or not all(
        math.isfinite(v) and v >= 0.0 for v in geom_friction
    ):
        raise ValueError(
            f"MJCF {gtype} geom {name!r} requires at most 3 finite non-negative friction "
            f"values, got {geom_friction!r}."
        )
    if pair_mu is not None:
        mu, mu2 = pair_mu
    elif pair_attrs is not None:
        mu = 1.0
        mu2 = 1.0
    elif geom_friction:
        mu = geom_friction[0]
        mu2 = geom_friction[0]
    else:
        mu = 1.0
        mu2 = 1.0
    if not (math.isfinite(mu) and mu >= 0.0 and math.isfinite(mu2) and mu2 >= 0.0):
        raise ValueError(
            f"MJCF {gtype} geom {name!r} requires finite non-negative friction, "
            f"got {(mu, mu2)!r}."
        )
    pose_xml = f"<pose>{_pose_str(pos, quat)}</pose>"
    surface_xml = (
        f"<surface><friction><ode><mu>{mu!r}</mu><mu2>{mu2!r}</mu2></ode></friction>"
        "<contact><ode><kp>1e6</kp><kd>100.0</kd><max_vel>0.01</max_vel>"
        "<min_depth>0.0005</min_depth></ode></contact></surface>"
    )
    collision_xml = f"<collision name={quoteattr(name)}>{pose_xml}{geom_xml}{surface_xml}</collision>"
    meta = {
        "name": name,
        "shape": gtype,
        "local_pos": list(pos),
        "local_quat": list(quat),
        "params": params,
    }
    return collidable, collision_xml, meta


def _parse_site_frame_spec(
    site_el: ET.Element,
    sname: str,
    link: str | None,
    defaults: dict[str, dict[str, dict[str, str]]],
    active_class: str,
    angle_deg: bool,
    eulerseq: str,
) -> dict[str, Any]:
    """Parse an MJCF <site> element into a sensor frame specification."""
    s_attrs = _merged_attrs(site_el, "site", defaults, active_class)
    use_site_fromto = "fromto" in s_attrs
    if use_site_fromto:
        site_type = s_attrs.get("type")
        if site_type is not None and site_type not in (
            "capsule",
            "cylinder",
            "box",
            "ellipsoid",
        ):
            if "fromto" in site_el.attrib:
                raise ValueError(
                    f"MJCF site {sname!r} with type {site_type!r} cannot use fromto."
                )
            s_attrs = _merged_attrs(
                site_el, _SITE_NO_FROMTO_TAG, defaults, active_class
            )
            use_site_fromto = False
    if use_site_fromto:
        site_type = s_attrs.get("type") or "capsule"
        s_pos_t, s_quat, s_length = _fromto_pose(
            s_attrs["fromto"], f"MJCF {site_type} site {sname!r}"
        )
        if not math.isfinite(s_length) or s_length <= 0.0:
            raise ValueError(
                f"MJCF {site_type} site {sname!r} requires finite positive "
                f"fromto length, got {s_length!r}."
            )
        s_pos = list(s_pos_t)
    else:
        s_pos = _floats(s_attrs.get("pos"), 3) if "pos" in s_attrs else [0.0, 0.0, 0.0]
        if not all(math.isfinite(v) for v in s_pos):
            raise ValueError(
                f"MJCF site {sname!r} requires finite pos, got {tuple(s_pos)!r}."
            )
        s_quat = _quat_from_attrs(s_attrs, angle_deg, eulerseq)
        if not all(math.isfinite(v) for v in s_quat):
            raise ValueError(
                f"MJCF site {sname!r} requires finite orientation, got {s_quat!r}."
            )
    return {
        "link": link,
        "local_pos": s_pos,
        "local_quat": list(s_quat),
    }


def _pair_friction_mu(
    attrs: dict[str, str], geom_name: str
) -> tuple[float, float] | None:
    if "friction" not in attrs:
        return None
    pair_friction = _floats(attrs.get("friction"))
    if not pair_friction:
        raise ValueError(
            f"MJCF contact pair for geom {geom_name!r} has empty friction "
            f"{attrs.get('friction')!r}."
        )
    if len(pair_friction) > 5 or not all(
        math.isfinite(v) and v >= 0.0 for v in pair_friction
    ):
        raise ValueError(
            f"MJCF contact pair for geom {geom_name!r} requires at most 5 finite "
            f"non-negative friction values, got {pair_friction!r}."
        )
    mu = pair_friction[0]
    mu2 = pair_friction[1] if len(pair_friction) >= 2 else pair_friction[0]
    return (mu, mu2)


def _collect_external_pair_overrides(
    root: ET.Element,
    defaults: dict[str, dict[str, dict[str, str]]],
    robot_geom_names: set[str],
    non_robot_dynamic_geom_names: set[str] | frozenset[str] = frozenset(),
    all_geom_names: set[str] | frozenset[str] = frozenset(),
) -> dict[str, dict[str, str]]:
    """Return robot geom name -> merged <pair> attributes for pairs with world geoms.

    Supported primitive robot geoms (including contype="0" conaffinity="0") are
    opted into world collisions with <self_collide>false</self_collide> to match
    livingproof-sim-mujoco. External <contact><pair geom1="..." geom2="..."/>
    entries against worldbody geoms, static non-robot body geoms, or undeclared
    scene geoms (for example G1 feet against a "floor" plane) still supply
    contact overrides such as friction. Pairs between two robot geoms are
    self-collision pairs, and pairs against geoms inside non-robot dynamic
    (jointed) <body> subtrees are not world pairs; neither promotes a robot
    geom into world collisions or overrides world friction. Conflicting
    explicit friction overrides for the same robot geom fail loudly. Direct
    callers should pass ``all_geom_names`` (including worldbody and static
    non-robot geom names) for full verbatim matching before whitespace stripping.
    """
    known_geom_names = all_geom_names | robot_geom_names | non_robot_dynamic_geom_names
    overrides: dict[str, dict[str, str]] = {}
    friction_by_geom: dict[str, tuple[float, float]] = {}
    for contact_block in root.findall("contact"):
        for pair_el in contact_block.findall("pair"):
            attrs = _merged_attrs(pair_el, "pair", defaults, "")
            raw1 = attrs.get("geom1")
            raw2 = attrs.get("geom2")
            if raw1 is None or raw2 is None:
                continue
            geom1 = raw1 if raw1 in known_geom_names else raw1.strip(_XML_WS)
            geom2 = raw2 if raw2 in known_geom_names else raw2.strip(_XML_WS)
            if not geom1 or not geom2:
                continue
            g1_robot = geom1 in robot_geom_names
            g2_robot = geom2 in robot_geom_names
            if g1_robot == g2_robot:
                continue
            robot_geom = geom1 if g1_robot else geom2
            partner_geom = geom2 if g1_robot else geom1
            if partner_geom in non_robot_dynamic_geom_names:
                continue
            pair_mu = _pair_friction_mu(attrs, robot_geom)
            if pair_mu is not None:
                prev_mu = friction_by_geom.get(robot_geom)
                if prev_mu is not None and prev_mu != pair_mu:
                    raise ValueError(
                        f"MJCF contact pairs for robot geom {robot_geom!r} specify "
                        f"conflicting friction values: {prev_mu!r} vs {pair_mu!r}."
                    )
                friction_by_geom[robot_geom] = pair_mu
            existing = overrides.get(robot_geom)
            if existing is None or ("friction" not in existing and "friction" in attrs):
                overrides[robot_geom] = attrs
    return overrides


def _collect_world_excluded_bodies(
    root: ET.Element,
    all_body_names: set[str] | frozenset[str] = frozenset(),
) -> set[str]:
    """Return robot body names excluded from contacts with 'world' via <contact><exclude>.

    Direct callers should pass ``all_body_names`` so padded body names are checked
    verbatim before whitespace stripping (matching ``_collect_external_pair_overrides``).
    """
    excluded: set[str] = set()
    for contact_block in root.findall("contact"):
        for exc_el in contact_block.findall("exclude"):
            raw1 = exc_el.get("body1")
            raw2 = exc_el.get("body2")
            if raw1 is None or raw2 is None:
                continue
            body1 = (
                raw1
                if raw1 in all_body_names or raw1 == "world"
                else raw1.strip(_XML_WS)
            )
            body2 = (
                raw2
                if raw2 in all_body_names or raw2 == "world"
                else raw2.strip(_XML_WS)
            )
            if body1 == "world" and body2 and body2 != "world":
                excluded.add(body2)
            elif body2 == "world" and body1 and body1 != "world":
                excluded.add(body1)
    return excluded


def _find_body_with_ancestors(
    root: ET.Element, name: str, model_path: Path | None = None
) -> tuple[ET.Element | None, str, tuple[ET.Element, ...]]:
    worldbodies = root.findall("worldbody")
    if not worldbodies:
        return None, "", ()

    matches: list[tuple[ET.Element, str, tuple[ET.Element, ...]]] = []

    for worldbody in worldbodies:
        ancestor_stack: list[ET.Element] = []
        body_stack: list[tuple[Any, ...]] = [
            ("enter", body, "") for body in reversed(worldbody.findall("body"))
        ]
        while body_stack:
            item = body_stack.pop()
            if item[0] == "exit":
                ancestor_stack.pop()
                continue
            _, body, inherited_class = item
            if body.get("name") == name:
                matches.append((body, inherited_class, tuple(ancestor_stack)))
            child_class = body.get("childclass") or inherited_class
            children = body.findall("body")
            if children:
                body_stack.append(("exit",))
                ancestor_stack.append(body)
                for child_b in reversed(children):
                    body_stack.append(("enter", child_b, child_class))
    if len(matches) > 1:
        suffix = f" in {model_path}" if model_path is not None else ""
        raise ContractValidationError(
            f"duplicate MJCF body name {name!r}{suffix}.",
            key="robot_model",
        )
    return matches[0] if matches else (None, "", ())


def _find_body_with_class(
    root: ET.Element, name: str, model_path: Path | None = None
) -> tuple[ET.Element | None, str]:
    body, inherited_class, _ = _find_body_with_ancestors(root, name, model_path)
    return body, inherited_class


def _find_body(root: ET.Element, name: str) -> ET.Element | None:
    body, _ = _find_body_with_class(root, name)
    return body


_VISUAL_SLOT = "<!--LIVINGPROOF_VISUAL_SLOT-->"
_DEFAULT_GEOM_RGBA = (0.5, 0.5, 0.5, 1.0)


def _rgba_values(raw: str | None) -> tuple[float, float, float, float] | None:
    """Parse an MJCF rgba string; return None when absent or malformed."""
    if raw is None:
        return None
    try:
        vals = _floats(raw)
    except (OverflowError, ValueError):
        return None
    if len(vals) == 3:
        vals = [*vals, 1.0]
    if len(vals) != 4 or not all(math.isfinite(v) for v in vals):
        return None
    return (vals[0], vals[1], vals[2], vals[3])


def _material_rgba(
    root: ET.Element,
    defaults: dict[str, dict[str, dict[str, str]]],
) -> dict[str, tuple[float, float, float, float]]:
    """Map MJCF <material> names to rgba, honouring material default classes."""
    materials: dict[str, tuple[float, float, float, float]] = {}
    for asset_el in root.findall("asset"):
        for mat_el in asset_el.findall("material"):
            try:
                attrs = _merged_attrs(mat_el, "material", defaults, "")
            except ValueError:
                attrs = dict(mat_el.attrib)
            name = attrs.get("name")
            if not name:
                continue
            rgba = _rgba_values(attrs.get("rgba"))
            materials[name] = rgba if rgba is not None else _DEFAULT_GEOM_RGBA
    return materials


def _geom_rgba(
    attrs: dict[str, str],
    materials: dict[str, tuple[float, float, float, float]],
) -> tuple[float, float, float, float]:
    """MuJoCo geom colour: explicit rgba, else the material rgba, else 0.5 grey."""
    rgba = _rgba_values(attrs.get("rgba"))
    if rgba is not None:
        return rgba
    material = attrs.get("material")
    if material and material in materials:
        return materials[material]
    return _DEFAULT_GEOM_RGBA


def _material_sdf(rgba: tuple[float, float, float, float]) -> str:
    colour = " ".join(repr(float(v)) for v in rgba)
    xml = (
        f"<material><ambient>{colour}</ambient><diffuse>{colour}</diffuse>"
        f"<specular>0.1 0.1 0.1 1</specular>"
    )
    if rgba[3] < 1.0:
        xml += f"<transparency>{max(0.0, 1.0 - rgba[3])!r}</transparency>"
    return xml + "</material>"


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _mesh_assets(
    root: ET.Element,
    defaults: dict[str, dict[str, dict[str, str]]],
    model_dir: Path,
    meshdir: str | None,
) -> dict[str, dict[str, Any]]:
    """Map MJCF mesh names to resolved file paths and scales.

    MuJoCo names an unnamed <mesh> after its file name without directories or
    extension. Relative mesh files resolve against compiler meshdir (itself
    relative to the main model directory) and otherwise the model directory.
    """
    assets: dict[str, dict[str, Any]] = {}
    base = model_dir
    if meshdir:
        md = Path(meshdir)
        base = md if md.is_absolute() else model_dir / md
    for asset_el in root.findall("asset"):
        for mesh_el in asset_el.findall("mesh"):
            try:
                attrs = _merged_attrs(mesh_el, "mesh", defaults, "")
            except ValueError:
                attrs = dict(mesh_el.attrib)
            file_attr = attrs.get("file")
            name = attrs.get("name")
            if not name and file_attr:
                name = Path(file_attr.replace("\\", "/")).stem
            if not name or name in assets:
                continue
            path: Path | None = None
            if file_attr:
                raw = file_attr.removeprefix("file://")
                candidate = Path(raw)
                if candidate.is_absolute():
                    path = candidate
                else:
                    # Some models (Playground Go1) write mesh files relative to
                    # the model directory while also declaring a compiler
                    # meshdir, so try the model directory first and fall back
                    # to meshdir.
                    path = model_dir / candidate
                    if base != model_dir and not _is_file(path):
                        alt = base / candidate
                        if _is_file(alt):
                            path = alt
            scale = (1.0, 1.0, 1.0)
            scale_raw = attrs.get("scale")
            if scale_raw is not None:
                try:
                    vals = _floats(scale_raw)
                except (OverflowError, ValueError):
                    vals = []
                if len(vals) == 1:
                    vals = vals * 3
                if len(vals) == 3 and all(math.isfinite(v) and v != 0.0 for v in vals):
                    scale = (vals[0], vals[1], vals[2])
            assets[name] = {"file": file_attr, "path": path, "scale": scale}
    return assets


def _is_visual_geom(
    geom_el: ET.Element, attrs: dict[str, str], active_class: str
) -> bool:
    """MJCF visual geoms: class 'visual' (directly or inherited) or geom group 2."""
    cls = geom_el.get("class") or active_class
    if cls == "visual":
        return True
    return attrs.get("group", "").strip(_XML_WS) == "2"


def _visual_mesh_problem(
    attrs: dict[str, str], meshes: dict[str, dict[str, Any]]
) -> str | None:
    """Return a diagnostic when a visual mesh geom cannot be resolved, else None."""
    mesh_name = attrs.get("mesh")
    if not mesh_name:
        return "visual mesh geom does not name a mesh"
    asset = meshes.get(mesh_name)
    if asset is None:
        return f"mesh {mesh_name!r} is not declared in <asset>"
    path = asset["path"]
    if path is None:
        return f"mesh {mesh_name!r} has no file (vertex data only)"
    try:
        ok = path.is_file()
    except OSError:
        ok = False
    if not ok:
        return f"mesh {mesh_name!r} file not found: {path}"
    return None


def _scan_visual_geoms(
    base_el: ET.Element,
    base_inherited_class: str,
    defaults: dict[str, dict[str, dict[str, str]]],
    meshes: dict[str, dict[str, Any]],
) -> tuple[int, list[str]]:
    """Count MJCF visual geoms in the robot subtree and list mesh problems."""
    count = 0
    problems: list[str] = []
    stack: list[tuple[ET.Element, str]] = [(base_el, base_inherited_class)]
    while stack:
        body_el, inherited = stack.pop()
        active = body_el.get("childclass") or inherited
        for geom_el in body_el.findall("geom"):
            try:
                attrs = _merged_attrs(geom_el, "geom", defaults, active)
            except ValueError:
                continue
            if not _is_visual_geom(geom_el, attrs, active):
                continue
            count += 1
            gtype = attrs.get("type", "sphere")
            if gtype == "mesh" or (attrs.get("mesh") and "type" not in attrs):
                problem = _visual_mesh_problem(attrs, meshes)
                if problem is not None:
                    label = attrs.get("name") or body_el.get("name") or "?"
                    problems.append(f"{label}: {problem}")
        for child in body_el.findall("body"):
            stack.append((child, active))
    return count, problems


def _visual_geom_xml(
    geom_el: ET.Element,
    attrs: dict[str, str],
    visual_name: str,
    angle_deg: bool,
    eulerseq: str,
    meshes: dict[str, dict[str, Any]],
    materials: dict[str, tuple[float, float, float, float]],
) -> str | None:
    """Build one SDF <visual> for an MJCF visual geom (mesh or primitive)."""
    gtype = attrs.get("type", "sphere")
    if attrs.get("mesh") and "type" not in attrs:
        gtype = "mesh"
    try:
        if "fromto" in attrs and gtype in ("capsule", "cylinder"):
            pos, quat, length = _fromto_pose(
                attrs["fromto"], f"MJCF {gtype} geom {visual_name!r}"
            )
            sizes = _floats(attrs.get("size"))
            radius = sizes[0] if sizes else 0.0
        else:
            pos_l = _floats(attrs.get("pos"), 3) if "pos" in attrs else [0.0, 0.0, 0.0]
            pos = (pos_l[0], pos_l[1], pos_l[2])
            quat = _quat_from_attrs(attrs, angle_deg, eulerseq)
            sizes = _floats(attrs.get("size")) if "size" in attrs else []
            radius = sizes[0] if sizes else 0.0
            length = (2.0 * sizes[1]) if len(sizes) >= 2 else 0.0
    except (OverflowError, ValueError, IndexError):
        return None
    if not all(math.isfinite(v) for v in (*pos, *quat)):
        return None

    if gtype == "mesh":
        asset = meshes.get(attrs.get("mesh") or "")
        if asset is None or asset["path"] is None:
            return None
        uri = asset["path"].resolve().as_uri()
        scale = " ".join(repr(float(v)) for v in asset["scale"])
        geometry = (
            f"<geometry><mesh><uri>{xml_escape(uri)}</uri>"
            f"<scale>{scale}</scale></mesh></geometry>"
        )
    elif gtype == "sphere":
        if not (math.isfinite(radius) and radius > 0.0):
            return None
        geometry = f"<geometry><sphere><radius>{radius!r}</radius></sphere></geometry>"
    elif gtype == "box":
        if len(sizes) < 3:
            return None
        sx, sy, sz = 2.0 * sizes[0], 2.0 * sizes[1], 2.0 * sizes[2]
        if not all(math.isfinite(v) and v > 0.0 for v in (sx, sy, sz)):
            return None
        geometry = f"<geometry><box><size>{sx!r} {sy!r} {sz!r}</size></box></geometry>"
    elif gtype in ("cylinder", "capsule"):
        if not (
            math.isfinite(radius)
            and radius > 0.0
            and math.isfinite(length)
            and length > 0.0
        ):
            return None
        geometry = (
            f"<geometry><{gtype}><radius>{radius!r}</radius>"
            f"<length>{length!r}</length></{gtype}></geometry>"
        )
    else:
        return None
    return (
        f"<visual name={quoteattr(visual_name)}>"
        f"<pose>{_pose_str(pos, quat)}</pose>{geometry}"
        f"{_material_sdf(_geom_rgba(attrs, materials))}</visual>"
    )


def translate_robot(
    robot_model: dict[str, Any],
    *,
    start_pose: tuple[float, float, float]
    | tuple[float, float, float, float]
    | None = None,
) -> TranslatedRobot:
    """Validate and translate robot_model (MJCF) into SDF 1.9 XML + metadata."""
    fmt = robot_model.get("format")
    if type(fmt) is not str or fmt != "mjcf":
        raise ContractValidationError(
            f"Gazebo supports only 'mjcf' robot models, got {fmt!r}.", key="robot_model"
        )
    raw_path = robot_model["path"]
    if type(raw_path) is not str:
        raise ContractValidationError(
            f"robot model path must be a plain string, got {type(raw_path).__name__}.",
            key="robot_model",
        )
    model_path = Path(raw_path)
    try:
        raw_model = read_regular_file_bytes(
            model_path, max_bytes=MAX_JSON_FILE_BYTES, follow_symlinks=True
        )
    except FileNotFoundError:
        raise ContractValidationError(
            f"robot model file not found: {model_path}", key="robot_model"
        ) from None
    except (OSError, ValueError) as exc:
        raise ContractValidationError(
            f"cannot read robot model file {model_path}: {exc}", key="robot_model"
        ) from None
    expected_sha = robot_model["sha256"]
    if type(expected_sha) is not str:
        raise ContractValidationError(
            f"robot model sha256 must be a plain string, got {type(expected_sha).__name__}.",
            key="robot_model",
        )
    actual_sha = hashlib.sha256(raw_model).hexdigest()
    if actual_sha != expected_sha:
        raise ContractValidationError(
            f"robot model sha256 mismatch for {model_path}: expected "
            f"{expected_sha}, got {actual_sha}.",
            key="robot_model",
        )

    root = ET.fromstring(raw_model)
    if root.tag != "mujoco":
        raise ValueError(f"MJCF root element must be 'mujoco', got {root.tag!r}.")
    resolved_model_path = model_path.resolve()
    _expand_includes(root, resolved_model_path.parent, frozenset({resolved_model_path}))

    direct_compilers = root.findall("compiler")
    direct_compiler_ids = {id(comp_el) for comp_el in direct_compilers}
    for comp_el in root.iter("compiler"):
        if id(comp_el) not in direct_compiler_ids:
            raise ValueError(
                f"MJCF <compiler> element must be a direct child of <mujoco> in {model_path}."
            )

    def _parse_bool_attr(
        raw: str | None, *, label: str, allow_auto: bool = False
    ) -> bool | None:
        if raw is None:
            return None
        val = raw.strip(_XML_WS).lower()
        if allow_auto and val == "auto":
            return None
        if val == "true":
            return True
        if val == "false":
            return False
        expected = "'true', 'false', or 'auto'" if allow_auto else "'true' or 'false'"
        raise ValueError(f"{label} must be {expected}, got {raw!r}.")

    def _parse_range(raw: str, label: str) -> tuple[float, float]:
        lo, hi = _floats(raw, 2)
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise ValueError(f"{label} requires finite lo <= hi, got {raw!r}.")
        return lo, hi

    def _parse_inheritrange(raw: str, label: str) -> float:
        (scale,) = _floats(raw, 1)
        if not math.isfinite(scale) or scale < 0.0:
            raise ValueError(
                f"MJCF actuator {label!r} has invalid inheritrange {raw!r}."
            )
        return scale

    def _parse_gear(attrs: dict[str, str], label: str) -> float:
        gear_vals = _floats(attrs.get("gear", "1.0"))
        if (
            not gear_vals
            or len(gear_vals) > 6
            or not all(math.isfinite(v) for v in gear_vals)
        ):
            raise ValueError(
                f"MJCF actuator {label!r} has invalid gear {attrs.get('gear')!r}."
            )
        return gear_vals[0]

    compiler_attrs: dict[str, str] = {}
    for comp_el in direct_compilers:
        el_attrs = comp_el.attrib
        if "angle" in el_attrs:
            el_angle_norm = el_attrs["angle"].strip(_XML_WS).lower()
            if el_angle_norm not in ("degree", "radian"):
                raise ValueError(
                    f"MJCF compiler angle must be 'degree' or 'radian', got {el_attrs['angle']!r}."
                )
        if "eulerseq" in el_attrs:
            _parse_eulerseq(el_attrs["eulerseq"])
        if "autolimits" in el_attrs:
            _parse_bool_attr(el_attrs["autolimits"], label="MJCF compiler autolimits")
        if "coordinate" in el_attrs:
            el_coord_norm = el_attrs["coordinate"].strip(_XML_WS).lower()
            if el_coord_norm not in ("local", "global"):
                raise ValueError(
                    f"Unsupported MJCF compiler coordinate {el_attrs['coordinate']!r}; only 'local' is supported."
                )
        if "inertiafromgeom" in el_attrs:
            el_ifg_norm = el_attrs["inertiafromgeom"].strip(_XML_WS).lower()
            if el_ifg_norm not in ("auto", "false", "true"):
                raise ValueError(
                    f"Unsupported MJCF compiler inertiafromgeom {el_attrs['inertiafromgeom']!r}; "
                    "only 'auto' and 'false' are supported."
                )
        for bool_comp_attr in ("balanceinertia", "fusestatic", "alignfree"):
            if bool_comp_attr in el_attrs:
                _parse_bool_attr(
                    el_attrs[bool_comp_attr], label=f"MJCF compiler {bool_comp_attr}"
                )
        for min_comp_attr in ("boundmass", "boundinertia"):
            if min_comp_attr in el_attrs:
                raw_min = el_attrs[min_comp_attr]
                (min_val,) = _floats(raw_min, 1)
                if not math.isfinite(min_val) or min_val < 0.0:
                    raise ValueError(
                        f"MJCF compiler {min_comp_attr} must be finite and non-negative, got {raw_min!r}."
                    )
        if "settotalmass" in el_attrs:
            raw_total = el_attrs["settotalmass"]
            (total_mass_val,) = _floats(raw_total, 1)
            if not math.isfinite(total_mass_val):
                raise ValueError(
                    f"MJCF compiler settotalmass must be finite, got {raw_total!r}."
                )
        compiler_attrs.update(el_attrs)

    angle_raw = compiler_attrs.get("angle", "degree")
    angle_norm = angle_raw.strip(_XML_WS).lower()
    angle_deg = angle_norm == "degree"
    eulerseq = _parse_eulerseq(compiler_attrs.get("eulerseq"))

    autolimits_attr = compiler_attrs.get("autolimits")
    autolimits = (
        True
        if autolimits_attr is None
        else bool(_parse_bool_attr(autolimits_attr, label="MJCF compiler autolimits"))
    )
    coord_raw = compiler_attrs.get("coordinate")
    if coord_raw is not None and coord_raw.strip(_XML_WS).lower() != "local":
        raise ValueError(
            f"Unsupported MJCF compiler coordinate {coord_raw!r}; only 'local' is supported."
        )
    inertiafromgeom_raw = compiler_attrs.get("inertiafromgeom")
    if inertiafromgeom_raw is not None and inertiafromgeom_raw.strip(
        _XML_WS
    ).lower() not in ("auto", "false"):
        raise ValueError(
            f"Unsupported MJCF compiler inertiafromgeom {inertiafromgeom_raw!r}; "
            "only 'auto' and 'false' are supported."
        )
    for bool_comp_attr in ("balanceinertia", "fusestatic", "alignfree"):
        raw_flag = compiler_attrs.get(bool_comp_attr)
        if raw_flag is not None and _parse_bool_attr(
            raw_flag, label=f"MJCF compiler {bool_comp_attr}"
        ):
            raise ValueError(
                f"Unsupported MJCF compiler {bool_comp_attr}={raw_flag!r}; "
                "only 'false' is supported."
            )
    for min_comp_attr in ("boundmass", "boundinertia"):
        raw_min = compiler_attrs.get(min_comp_attr)
        if raw_min is not None:
            (min_val,) = _floats(raw_min, 1)
            if min_val > 0.0:
                raise ValueError(
                    f"Unsupported MJCF compiler {min_comp_attr}={raw_min!r}; "
                    "non-zero minimum bounds are not supported."
                )
    settotalmass_raw = compiler_attrs.get("settotalmass")
    if settotalmass_raw is not None:
        (total_mass_val,) = _floats(settotalmass_raw, 1)
        if total_mass_val > 0.0:
            raise ValueError(
                f"Unsupported MJCF compiler settotalmass={settotalmass_raw!r}; "
                "rescaling body masses is not supported."
            )

    (
        defaults,
        defaults_own,
        defaults_parents,
        defaults_actuator_entries,
        defaults_scoped_history,
    ) = _collect_defaults_with_hierarchy(root)
    worldbodies = root.findall("worldbody")
    all_world_body_names: set[str] = set()
    if worldbodies:
        for worldbody in worldbodies:
            if worldbody.find(".//frame") is not None:
                raise ContractValidationError(
                    f"MJCF <frame> elements are not supported in {model_path}.",
                    key="robot_model",
                )
            for body in worldbody.iter("body"):
                childclass = body.get("childclass")
                if childclass and childclass not in defaults:
                    raise ValueError(f"Unknown MJCF default class {childclass!r}.")
                bname = body.get("name")
                if bname:
                    if bname == "world":
                        raise ContractValidationError(
                            f"MJCF body name 'world' is reserved in {model_path}.",
                            key="robot_model",
                        )
                    if bname in all_world_body_names:
                        raise ContractValidationError(
                            f"duplicate MJCF body name {bname!r} in {model_path}.",
                            key="robot_model",
                        )
                    all_world_body_names.add(bname)

    base_name = robot_model["base_body"]
    if type(base_name) is not str:
        raise ContractValidationError(
            f"robot model base_body must be a plain string, got {type(base_name).__name__}.",
            key="robot_model",
        )
    base_el, base_inherited_class, base_ancestors = _find_body_with_ancestors(
        root, base_name, model_path
    )
    if base_el is None:
        raise ContractValidationError(
            f"base_body {base_name!r} not found in MJCF {model_path}.",
            key="robot_model",
        )
    for anc_el in base_ancestors:
        anc_name = anc_el.get("name") or "<unnamed>"
        if any(c.tag in ("freejoint", "joint") for c in anc_el):
            raise ContractValidationError(
                f"MJCF ancestor body {anc_name!r} of base body {base_name!r} "
                "has a joint; movable joints on ancestors of base_body are not "
                "supported.",
                key="robot_model",
            )

    links_xml: list[str] = []
    joints_xml: list[str] = []
    joints_meta: list[dict[str, Any]] = []
    sites_by_name: dict[str, dict[str, Any]] = {}
    bodies_by_name: dict[str, dict[str, Any]] = {}
    xbodies_by_name: dict[str, dict[str, Any]] = {}
    colliders: list[dict[str, Any]] = []
    qpos_joint_order: list[tuple[str, str]] = []
    body_tree: list[dict[str, Any]] = []
    base_has_freejoint = False
    all_link_names = {b.get("name") for b in base_el.iter("body") if b.get("name")}
    used_sdf_joint_names: set[str] = set()
    seen_body_names: set[str] = set()
    seen_site_names: set[str] = set()
    seen_joint_names: set[str] = set()
    seen_geom_names: set[str] = set()
    robot_geom_names: set[str] = set()
    non_robot_dynamic_geom_names: set[str] = set()
    seen_world_geom_names: set[str] = set()
    seen_world_joint_names: set[str] = set()
    if worldbodies:
        seen_world_site_names: set[str] = set()

        def _collect_robot_geom_names(root_body: ET.Element) -> None:
            stack: list[tuple[ET.Element, str, bool, bool]] = [
                (root_body, "", False, False)
            ]
            while stack:
                b_el, inherited_cls, in_robot, in_dynamic = stack.pop()
                cur_in_robot = in_robot or (b_el is base_el)
                cur_in_dynamic = (
                    False
                    if cur_in_robot
                    else (
                        in_dynamic or any(c.tag in ("joint", "freejoint") for c in b_el)
                    )
                )
                cur_cls = b_el.get("childclass") or inherited_cls
                for g_el in b_el.findall("geom"):
                    g_name = _merged_attrs(g_el, "geom", defaults, cur_cls).get("name")
                    if g_name:
                        if g_name in seen_world_geom_names:
                            raise ContractValidationError(
                                f"duplicate MJCF geom name {g_name!r} in {model_path}.",
                                key="robot_model",
                            )
                        seen_world_geom_names.add(g_name)
                        if cur_in_robot:
                            robot_geom_names.add(g_name)
                        elif cur_in_dynamic:
                            non_robot_dynamic_geom_names.add(g_name)
                for s_el in b_el.findall("site"):
                    s_cls = s_el.get("class")
                    if s_cls and s_cls not in defaults:
                        raise ValueError(f"Unknown MJCF default class {s_cls!r}.")
                    s_name = s_el.get("name")
                    if s_name:
                        if s_name in seen_world_site_names:
                            raise ContractValidationError(
                                f"duplicate MJCF site name {s_name!r} in {model_path}.",
                                key="robot_model",
                            )
                        seen_world_site_names.add(s_name)
                for j_el in b_el:
                    if j_el.tag == "freejoint":
                        j_name = j_el.get("name") or ""
                    elif j_el.tag == "joint":
                        j_name = (
                            _merged_attrs(j_el, "joint", defaults, cur_cls).get("name")
                            or ""
                        )
                    else:
                        continue
                    if j_name:
                        if j_name in seen_world_joint_names:
                            raise ContractValidationError(
                                f"duplicate MJCF joint name {j_name!r} in {model_path}.",
                                key="robot_model",
                            )
                        seen_world_joint_names.add(j_name)
                for child_b in reversed(b_el.findall("body")):
                    stack.append((child_b, cur_cls, cur_in_robot, cur_in_dynamic))

        for worldbody in worldbodies:
            for g_el in worldbody.findall("geom"):
                g_name = _merged_attrs(g_el, "geom", defaults, "").get("name")
                if g_name:
                    if g_name in seen_world_geom_names:
                        raise ContractValidationError(
                            f"duplicate MJCF geom name {g_name!r} in {model_path}.",
                            key="robot_model",
                        )
                    seen_world_geom_names.add(g_name)
            for s_el in worldbody.findall("site"):
                s_cls = s_el.get("class")
                if s_cls and s_cls not in defaults:
                    raise ValueError(f"Unknown MJCF default class {s_cls!r}.")
                s_name = s_el.get("name")
                if s_name:
                    if s_name in seen_world_site_names:
                        raise ContractValidationError(
                            f"duplicate MJCF site name {s_name!r} in {model_path}.",
                            key="robot_model",
                        )
                    seen_world_site_names.add(s_name)
                    seen_site_names.add(s_name)
                    sites_by_name[s_name] = _parse_site_frame_spec(
                        s_el, s_name, None, defaults, "", angle_deg, eulerseq
                    )
            for top_body in worldbody.findall("body"):
                _collect_robot_geom_names(top_body)
    used_joint_names: set[str] = set(seen_world_joint_names)
    joint_names_by_el: dict[ET.Element, str] = {}
    used_geom_names: set[str] = (
        set(seen_world_geom_names) if worldbodies else set(robot_geom_names)
    )
    external_pair_overrides = _collect_external_pair_overrides(
        root,
        defaults,
        robot_geom_names,
        non_robot_dynamic_geom_names,
        seen_world_geom_names,
    )
    world_excluded_bodies = _collect_world_excluded_bodies(root, all_world_body_names)

    actuator_elements: list[ET.Element] = []
    for act_block in root.findall("actuator"):
        for act_el in act_block:
            if act_el.tag not in _KNOWN_ACTUATOR_TAGS:
                raise ContractValidationError(
                    f"Unknown MJCF <actuator> child tag {act_el.tag!r} in {model_path}.",
                    key="robot_model",
                )
            actuator_elements.append(act_el)

    requested_act_names: list[str] = []
    requested_act_set: set[str] = set()
    for aname in robot_model["actuators"]:
        if type(aname) is not str:
            raise ContractValidationError(
                f"robot model actuator name must be a plain string, got {type(aname).__name__}.",
                key="robot_model",
            )
        if aname in requested_act_set:
            raise ContractValidationError(
                f"duplicate actuator {aname!r} in robot_model.",
                key="robot_model",
            )
        requested_act_set.add(aname)
        requested_act_names.append(aname)
    supported_actuator_kinds = ("motor", "position", "velocity")
    seen_mjcf_actuator_names: set[str] = set()
    joint_effort_by_joint: dict[str, float] = {}
    joint_effort_interval_by_joint: dict[str, tuple[float, float]] = {}
    unlimited_effort_joints: set[str] = set()
    for act_el in actuator_elements:
        attrs = _actuator_attrs(
            act_el,
            defaults,
            defaults_own,
            defaults_parents,
            defaults_actuator_entries,
            defaults_scoped_history,
        )
        aname = attrs.get("name")
        if aname:
            if aname in seen_mjcf_actuator_names:
                raise ContractValidationError(
                    f"duplicate MJCF actuator name {aname!r} in {model_path}.",
                    key="robot_model",
                )
            seen_mjcf_actuator_names.add(aname)
        if not aname or aname not in requested_act_set:
            continue
        if act_el.tag not in supported_actuator_kinds:
            raise ContractValidationError(
                f"Unsupported MJCF actuator type {act_el.tag!r} on actuator {aname!r}; "
                "supported types are 'motor', 'position', 'velocity'.",
                key="robot_model",
            )
        for bad_trn_attr in _NON_JOINT_ACTUATOR_TRANSMISSION_ATTRS:
            if bad_trn_attr in attrs:
                raise ContractValidationError(
                    f"Unsupported MJCF transmission attribute {bad_trn_attr!r} on "
                    f"actuator {aname!r}; only joint transmissions are supported.",
                    key="robot_model",
                )
        if "lengthrange" in attrs:
            _parse_range(
                attrs["lengthrange"],
                label=f"MJCF actuator {aname!r} lengthrange",
            )
        jname = attrs.get("joint")
        if not jname:
            continue
        force_limited_attr = _parse_bool_attr(
            attrs.get("forcelimited"),
            label=f"MJCF actuator {aname!r} forcelimited",
            allow_auto=True,
        )
        cand_force = (
            _parse_range(
                attrs["forcerange"],
                label=f"MJCF actuator {aname!r} forcerange",
            )
            if "forcerange" in attrs
            else None
        )
        if force_limited_attr is True and cand_force is None:
            raise ValueError(
                f"MJCF actuator {aname!r} sets forcelimited='true' without forcerange."
            )
        force_limited = (
            (force_limited_attr if force_limited_attr is not None else autolimits)
            and cand_force is not None
            and (force_limited_attr is True or cand_force[0] < cand_force[1])
        )
        if force_limited and cand_force is not None:
            lo, hi = cand_force
            gear = _parse_gear(attrs, aname)
            a, b = sorted((gear * lo, gear * hi))
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError(
                    f"MJCF actuator {aname!r} has non-finite effort limit."
                )
            prev_lo, prev_hi = joint_effort_interval_by_joint.get(jname, (0.0, 0.0))
            sum_lo, sum_hi = prev_lo + a, prev_hi + b
            if not (math.isfinite(sum_lo) and math.isfinite(sum_hi)):
                raise ValueError(
                    f"MJCF joint {jname!r} has non-finite summed effort limit."
                )
            joint_effort_by_joint[jname] = max(abs(sum_lo), abs(sum_hi))
            joint_effort_interval_by_joint[jname] = (sum_lo, sum_hi)
        else:
            unlimited_effort_joints.add(jname)

    explicit_joint_names: set[str] = set()

    def walk_body(
        body_el: ET.Element,
        parent_name: str | None,
        parent_pos: tuple[float, float, float],
        parent_quat: tuple[float, float, float, float],
        inherited_class: str,
        is_base: bool,
    ) -> list[
        tuple[
            ET.Element,
            str | None,
            tuple[float, float, float],
            tuple[float, float, float, float],
            str,
            bool,
        ]
    ]:
        nonlocal base_has_freejoint
        name = body_el.get("name")
        if not name:
            raise ValueError("MJCF <body> missing name attribute.")
        if name in seen_body_names:
            raise ContractValidationError(
                f"duplicate MJCF body name {name!r} in {model_path}.",
                key="robot_model",
            )
        seen_body_names.add(name)
        active_class = body_el.get("childclass") or inherited_class
        if is_base:
            rel_pos = (0.0, 0.0, 0.0)
            rel_quat = (1.0, 0.0, 0.0, 0.0)
            body_pos = (0.0, 0.0, 0.0)
            body_quat = (1.0, 0.0, 0.0, 0.0)
        else:
            rel_pos_l = (
                _floats(body_el.get("pos"), 3)
                if "pos" in body_el.attrib
                else [0.0, 0.0, 0.0]
            )
            rel_pos = (rel_pos_l[0], rel_pos_l[1], rel_pos_l[2])
            if not all(math.isfinite(v) for v in rel_pos):
                raise ValueError(
                    f"MJCF body {name!r} requires finite pos, got {rel_pos!r}."
                )
            rel_quat = _quat_from_attrs(body_el.attrib, angle_deg, eulerseq)
            if not all(math.isfinite(v) for v in rel_quat):
                raise ValueError(
                    f"MJCF body {name!r} requires finite orientation, got {rel_quat!r}."
                )
            rotated = quat_rotate(parent_quat, rel_pos)
            body_pos = (
                parent_pos[0] + rotated[0],
                parent_pos[1] + rotated[1],
                parent_pos[2] + rotated[2],
            )
            if not all(math.isfinite(v) for v in body_pos):
                raise ValueError(
                    f"MJCF body {name!r} accumulated non-finite pos {body_pos!r}."
                )
            body_quat = quat_normalize(quat_mul(parent_quat, rel_quat))
        node_entry: dict[str, Any] = {
            "name": name,
            "parent": parent_name,
            "rel_pos": rel_pos,
            "rel_quat": rel_quat,
            "joints": [],
        }
        body_tree.append(node_entry)

        xbodies_by_name[name] = {
            "link": name,
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
        if len(body_el.findall("inertial")) > 1:
            raise ContractValidationError(
                f"duplicate MJCF <inertial> element on body {name!r} in {model_path}.",
                key="robot_model",
            )
        # In MuJoCo, objtype/reftype="body" refers to the inertial frame (xipos/ximat);
        # "xbody" refers to the body origin frame (xpos/xquat). When <inertial> is
        # absent, we fall back to the origin rather than deriving CoM from geoms.
        inertial_pos, inertial_quat = _inertial_pose(body_el, angle_deg, eulerseq)
        body_frame_quat = inertial_quat
        inertial_el = body_el.find("inertial")
        if inertial_el is not None and (
            "fullinertia" in inertial_el.attrib
            and "diaginertia" not in inertial_el.attrib
        ):
            try:
                fi_vals = _floats(inertial_el.attrib["fullinertia"], 6)
            except (OverflowError, ValueError):
                fi_vals = []
            if len(fi_vals) == 6 and all(math.isfinite(v) for v in fi_vals):
                ixx, iyy, izz, ixy, ixz, iyz = fi_vals
                if ixx > 0.0 and iyy > 0.0 and izz > 0.0:
                    a_f, b_f, c_f = Fraction(ixx), Fraction(iyy), Fraction(izz)
                    d_f, e_f, f_f = Fraction(ixy), Fraction(ixz), Fraction(iyz)
                    if (
                        a_f * b_f - d_f * d_f > 0
                        and a_f * (b_f * c_f - f_f * f_f)
                        - d_f * (d_f * c_f - f_f * e_f)
                        + e_f * (d_f * f_f - b_f * e_f)
                        > 0
                    ):
                        body_frame_quat = _principal_axes_quat(
                            ixx, iyy, izz, ixy, ixz, iyz
                        )
        bodies_by_name[name] = {
            "link": name,
            "local_pos": list(inertial_pos),
            "local_quat": list(body_frame_quat),
        }

        for site_el in body_el.findall("site"):
            sname = site_el.get("name")
            if not sname:
                continue
            if sname in seen_site_names:
                raise ContractValidationError(
                    f"duplicate MJCF site name {sname!r} in {model_path}.",
                    key="robot_model",
                )
            seen_site_names.add(sname)
            sites_by_name[sname] = _parse_site_frame_spec(
                site_el, sname, name, defaults, active_class, angle_deg, eulerseq
            )

        collision_parts: list[str] = []
        visual_parts: list[str] = []
        for idx, geom_el in enumerate(body_el.findall("geom")):
            g_attrs = _merged_attrs(geom_el, "geom", defaults, active_class)
            gname = g_attrs.get("name")
            if gname:
                if gname in seen_geom_names:
                    raise ContractValidationError(
                        f"duplicate MJCF geom name {gname!r} in {model_path}.",
                        key="robot_model",
                    )
                seen_geom_names.add(gname)
                fallback = gname
            else:
                suffix = idx
                fallback = f"{name}_geom_{suffix}"
                while fallback in used_geom_names:
                    suffix += 1
                    fallback = f"{name}_geom_{suffix}"
            pair_attrs = external_pair_overrides.get(gname) if gname else None
            collidable, col_xml, meta = _geom_spec(
                geom_el,
                defaults,
                active_class,
                angle_deg,
                fallback,
                pair_attrs=pair_attrs,
                eulerseq=eulerseq,
                world_excluded=name in world_excluded_bodies,
            )
            if collidable and col_xml and meta is not None:
                used_geom_names.add(meta["name"])
                collision_parts.append(col_xml)
                colliders.append({"link": name, **meta})
                vis_xml = col_xml.replace("<collision ", "<visual ", 1).replace(
                    "</collision>", "</visual>"
                )
                if "<surface>" in vis_xml:
                    s_start = vis_xml.index("<surface>")
                    s_end = vis_xml.index("</surface>") + len("</surface>")
                    vis_xml = vis_xml[:s_start] + vis_xml[s_end:]
                vis_xml = vis_xml.replace(
                    "</visual>",
                    f"{_material_sdf(_geom_rgba(g_attrs, material_rgba))}</visual>",
                    1,
                )
                visual_parts.append(vis_xml)

        source_visual_parts: list[str] = []
        for vidx, geom_el in enumerate(body_el.findall("geom")):
            try:
                v_attrs = _merged_attrs(geom_el, "geom", defaults, active_class)
            except ValueError:
                continue
            if not _is_visual_geom(geom_el, v_attrs, active_class):
                continue
            vname = v_attrs.get("name") or f"{name}_visual_{vidx}"
            while vname in used_visual_names:
                vname = f"{vname}_visual"
            vis = _visual_geom_xml(
                geom_el,
                v_attrs,
                vname,
                angle_deg,
                eulerseq,
                mesh_assets,
                material_rgba,
            )
            if vis is not None:
                used_visual_names.add(vname)
                source_visual_parts.append(vis)
        fallback_visual_parts[name] = list(visual_parts)
        source_visual_parts_by_link[name] = source_visual_parts

        link_xml = (
            f"      <link name={quoteattr(name)}>"
            f"<pose>{_pose_str(body_pos, body_quat)}</pose>"
            f"{_inertial_sdf(body_el, angle_deg, eulerseq, pose=(inertial_pos, inertial_quat))}"
            f"{''.join(collision_parts)}{_VISUAL_SLOT}"
            "</link>"
        )
        links_xml.append(link_xml)

        child_joints = [c for c in body_el if c.tag in ("freejoint", "joint")]
        if not child_joints and parent_name is not None:
            sdf_fixed_name = f"fixed_{parent_name}_{name}"
            while (
                sdf_fixed_name in all_link_names
                or sdf_fixed_name in used_sdf_joint_names
            ):
                sdf_fixed_name = f"{sdf_fixed_name}__joint"
            used_sdf_joint_names.add(sdf_fixed_name)
            joints_xml.append(
                f'      <joint name={quoteattr(sdf_fixed_name)} type="fixed">'
                f"<parent>{xml_escape(parent_name)}</parent>"
                f"<child>{xml_escape(name)}</child></joint>"
            )

        def _accept_free_joint(free_name: str) -> None:
            nonlocal base_has_freejoint
            # MuJoCo only allows a free joint on a top-level body. Nested
            # base_body free joints remain accepted here because
            # test_translate_robot_inherits_ancestor_childclass pins that shape.
            if not is_base:
                raise ContractValidationError(
                    f"MJCF free joint {free_name!r} on body {name!r} is not on the "
                    f"base body {base_name!r}; free joints are only supported on the "
                    "base body.",
                    key="robot_model",
                )
            if (
                base_has_freejoint
                or any(
                    c is not j_el
                    and c.tag == "joint"
                    and _merged_attrs(c, "joint", defaults, active_class).get(
                        "type", "hinge"
                    )
                    != "free"
                    for c in child_joints
                )
                or any(c is not j_el and c.tag == "freejoint" for c in child_joints)
            ):
                raise ContractValidationError(
                    f"MJCF base body {name!r} has more than one joint including free "
                    f"joint {free_name!r}; a free base body cannot have other joints.",
                    key="robot_model",
                )
            if free_name:
                if free_name in seen_joint_names:
                    raise ContractValidationError(
                        f"duplicate MJCF joint name {free_name!r} in {model_path}.",
                        key="robot_model",
                    )
                seen_joint_names.add(free_name)
            base_has_freejoint = True
            qpos_joint_order.append((free_name, "free"))

        body_nonfree_joints = 0
        for j_el in child_joints:
            if j_el.tag == "freejoint":
                _accept_free_joint(j_el.get("name") or "")
                continue
            j_attrs = _merged_attrs(j_el, "joint", defaults, active_class)
            jtype = j_attrs.get("type", "hinge")
            explicit_name = j_attrs.get("name") or ""
            if jtype == "free":
                _accept_free_joint(explicit_name)
                continue
            if explicit_name:
                jname = explicit_name
                explicit_joint_names.add(explicit_name)
            else:
                jname = f"{name}_joint"
                if jname in used_joint_names:
                    suffix = 1
                    while f"{name}_joint_{suffix}" in used_joint_names:
                        suffix += 1
                    jname = f"{name}_joint_{suffix}"
                used_joint_names.add(jname)
            joint_names_by_el[j_el] = jname
            if jtype not in ("hinge", "slide"):
                raise ContractValidationError(
                    f"Unsupported MJCF joint type {jtype!r} on joint {jname!r}.",
                    key="robot_model",
                )
            if parent_name is None:
                raise ContractValidationError(
                    f"Joint {jname!r} on base body {name!r} cannot be {jtype!r}.",
                    key="robot_model",
                )
            if jname in seen_joint_names:
                raise ContractValidationError(
                    f"duplicate MJCF joint name {jname!r} in {model_path}.",
                    key="robot_model",
                )
            seen_joint_names.add(jname)
            if body_nonfree_joints >= 1:
                raise ContractValidationError(
                    f"MJCF body {name!r} has multiple non-free joints "
                    f"(including {jname!r}); multiple non-free joints on one body "
                    "are not supported.",
                    key="robot_model",
                )
            body_nonfree_joints += 1
            qpos_joint_order.append((jname, jtype))
            raw_axis = (
                _floats(j_attrs.get("axis"), 3)
                if "axis" in j_attrs
                else [0.0, 0.0, 1.0]
            )
            unit_axis = _unit_vec3((raw_axis[0], raw_axis[1], raw_axis[2]))
            if unit_axis is None:
                raise ValueError(
                    f"MJCF joint {jname!r} requires finite non-zero axis, got "
                    f"{tuple(raw_axis)!r}."
                )
            axis = list(unit_axis)
            jpos = (
                _floats(j_attrs.get("pos"), 3) if "pos" in j_attrs else [0.0, 0.0, 0.0]
            )
            if not all(math.isfinite(v) for v in jpos):
                raise ValueError(
                    f"MJCF joint {jname!r} requires finite pos, got {tuple(jpos)!r}."
                )
            damping = _parse_strict_float(j_attrs.get("damping", "0.0"))
            if not math.isfinite(damping) or damping < 0.0:
                raise ValueError(
                    f"MJCF joint {jname!r} requires finite non-negative damping, got "
                    f"{damping!r}."
                )
            friction = _parse_strict_float(j_attrs.get("frictionloss", "0.0"))
            if not math.isfinite(friction) or friction < 0.0:
                raise ValueError(
                    f"MJCF joint {jname!r} requires finite non-negative frictionloss, "
                    f"got {friction!r}."
                )
            limited_attr = _parse_bool_attr(
                j_attrs.get("limited"),
                label=f"MJCF joint {jname!r} limited",
                allow_auto=True,
            )
            has_range = "range" in j_attrs
            if has_range:
                range_lo, range_hi = _floats(j_attrs["range"], 2)
                if (
                    not (math.isfinite(range_lo) and math.isfinite(range_hi))
                    or range_lo > range_hi
                ):
                    raise ValueError(
                        f"MJCF joint {jname!r} requires finite range lo <= hi, got "
                        f"{j_attrs['range']!r}."
                    )
                if angle_deg and jtype == "hinge":
                    range_lo, range_hi = math.radians(range_lo), math.radians(range_hi)
            else:
                range_lo, range_hi = -1e6, 1e6
            if limited_attr is True and not has_range:
                raise ValueError(
                    f"MJCF joint {jname!r} sets limited='true' without range."
                )
            limited = (
                (limited_attr if limited_attr is not None else autolimits)
                and has_range
                and (limited_attr is True or range_lo < range_hi)
            )
            lo, hi = (range_lo, range_hi) if limited else (-1e6, 1e6)
            actfrc_limited_attr = _parse_bool_attr(
                j_attrs.get("actuatorfrclimited"),
                label=f"MJCF joint {jname!r} actuatorfrclimited",
                allow_auto=True,
            )
            has_actfrc_range = "actuatorfrcrange" in j_attrs
            if has_actfrc_range:
                actfrc_lo, actfrc_hi = _parse_range(
                    j_attrs["actuatorfrcrange"],
                    label=f"MJCF joint {jname!r} actuatorfrcrange",
                )
            else:
                actfrc_lo, actfrc_hi = -1e6, 1e6
            if actfrc_limited_attr is True and not has_actfrc_range:
                raise ValueError(
                    f"MJCF joint {jname!r} sets actuatorfrclimited='true' without "
                    "actuatorfrcrange."
                )
            actfrc_limited = (
                (actfrc_limited_attr if actfrc_limited_attr is not None else autolimits)
                and has_actfrc_range
                and (actfrc_limited_attr is True or actfrc_lo < actfrc_hi)
            )
            if actfrc_limited:
                actfrc_effort = max(abs(actfrc_lo), abs(actfrc_hi))
                actfrc_range_meta = [actfrc_lo, actfrc_hi]
            else:
                actfrc_effort = None
                actfrc_range_meta = [-1e6, 1e6]
            if jname in unlimited_effort_joints:
                if actfrc_effort is not None:
                    effort = actfrc_effort
                else:
                    effort = max(1e6, joint_effort_by_joint.get(jname, 0.0))
            elif jname in joint_effort_by_joint:
                if actfrc_limited:
                    sum_lo, sum_hi = joint_effort_interval_by_joint[jname]
                    eff_lo = max(actfrc_lo, min(actfrc_hi, sum_lo))
                    eff_hi = max(actfrc_lo, min(actfrc_hi, sum_hi))
                    effort = max(abs(eff_lo), abs(eff_hi))
                else:
                    effort = joint_effort_by_joint[jname]
            else:
                effort = actfrc_effort if actfrc_effort is not None else 1e6
            sdf_jtype = "revolute" if jtype == "hinge" else "prismatic"
            sdf_jname = jname
            while sdf_jname in all_link_names or sdf_jname in used_sdf_joint_names:
                sdf_jname = f"{sdf_jname}__joint"
            used_sdf_joint_names.add(sdf_jname)
            joints_xml.append(
                f"      <joint name={quoteattr(sdf_jname)} type={quoteattr(sdf_jtype)}>"
                f"<parent>{xml_escape(parent_name)}</parent>"
                f"<child>{xml_escape(name)}</child>"
                f"<pose relative_to={quoteattr(name)}>"
                f"{jpos[0]!r} {jpos[1]!r} {jpos[2]!r} 0 0 0</pose>"
                f"<axis><xyz expressed_in={quoteattr(name)}>"
                f"{axis[0]!r} {axis[1]!r} {axis[2]!r}</xyz>"
                f"<limit><lower>{lo!r}</lower><upper>{hi!r}</upper>"
                f"<effort>{effort!r}</effort></limit>"
                f"<dynamics><damping>{damping!r}</damping>"
                f"<friction>{friction!r}</friction></dynamics>"
                "</axis></joint>"
            )
            node_entry["joints"].append(
                {"name": jname, "type": jtype, "axis": tuple(axis), "pos": tuple(jpos)}
            )
            joints_meta.append(
                {
                    "name": jname,
                    "sdf_name": sdf_jname,
                    "type": jtype,
                    "range": [range_lo, range_hi],
                    "has_range": has_range,
                    "limited": limited,
                    "actuatorfrclimited": actfrc_limited,
                    "actuatorfrcrange": actfrc_range_meta,
                    "damping": damping,
                    "friction": friction,
                }
            )

        return [
            (sub_body, name, body_pos, body_quat, active_class, False)
            for sub_body in reversed(body_el.findall("body"))
        ]

    mesh_assets = _mesh_assets(
        root,
        defaults,
        resolved_model_path.parent,
        compiler_attrs.get("meshdir"),
    )
    material_rgba = _material_rgba(root, defaults)
    visual_geom_count, visual_mesh_problems = _scan_visual_geoms(
        base_el, base_inherited_class, defaults, mesh_assets
    )
    use_source_visuals = visual_geom_count > 0 and not visual_mesh_problems
    if visual_mesh_problems:
        warnings.warn(
            "MJCF visual meshes could not be resolved for "
            f"{model_path}; rendering the primitive collision shapes instead: "
            + "; ".join(visual_mesh_problems),
            RuntimeWarning,
            stacklevel=2,
        )
    fallback_visual_parts: dict[str, list[str]] = {}
    source_visual_parts_by_link: dict[str, list[str]] = {}
    used_visual_names: set[str] = set()

    body_stack: list[
        tuple[
            ET.Element,
            str | None,
            tuple[float, float, float],
            tuple[float, float, float, float],
            str,
            bool,
        ]
    ] = [
        (
            base_el,
            None,
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0, 0.0),
            base_inherited_class,
            True,
        )
    ]
    while body_stack:
        body_stack.extend(walk_body(*body_stack.pop()))

    joints_by_name = {j["name"]: j for j in joints_meta}
    actuators_by_name: dict[str, dict[str, Any]] = {}
    for act_el in actuator_elements:
        attrs = _actuator_attrs(
            act_el,
            defaults,
            defaults_own,
            defaults_parents,
            defaults_actuator_entries,
            defaults_scoped_history,
        )
        aname = attrs.get("name")
        jname = attrs.get("joint")
        if (
            not aname
            or aname not in requested_act_set
            or not jname
            or jname not in explicit_joint_names
            or jname not in joints_by_name
        ):
            continue
        kind = act_el.tag
        if kind not in supported_actuator_kinds:
            continue
        dyntype = attrs.get("dyntype", "none").strip(_XML_WS).lower()
        if dyntype != "none":
            raise ValueError(
                f"MJCF actuator {aname!r} does not support dyntype={attrs['dyntype']!r}."
            )
        if "timeconst" in attrs:
            timeconst = _parse_strict_float(attrs["timeconst"])
            if not math.isfinite(timeconst) or timeconst != 0.0:
                raise ValueError(
                    f"MJCF actuator {aname!r} does not support "
                    f"timeconst={attrs['timeconst']!r}."
                )
        gaintype = attrs.get("gaintype", "fixed").strip(_XML_WS).lower()
        if gaintype != "fixed":
            raise ValueError(
                f"MJCF actuator {aname!r} does not support gaintype={attrs['gaintype']!r}."
            )
        expected_biastype = "none" if kind == "motor" else "affine"
        biastype = attrs.get("biastype", expected_biastype).strip(_XML_WS).lower()
        if biastype != expected_biastype:
            raise ValueError(
                f"MJCF actuator {aname!r} does not support biastype={attrs['biastype']!r}."
            )
        for unsupported_attr in ("dynprm", "gainprm", "biasprm", "actrange"):
            if unsupported_attr in attrs:
                raise ValueError(
                    f"MJCF actuator {aname!r} attribute {unsupported_attr!r} is not supported."
                )
        if "actlimited" in attrs:
            act_limited = _parse_bool_attr(
                attrs["actlimited"],
                label=f"MJCF actuator {aname!r} actlimited",
                allow_auto=True,
            )
            if act_limited is True:
                raise ValueError(
                    f"MJCF actuator {aname!r} does not support actlimited='true'."
                )
        kp = _parse_strict_float(
            attrs.get("kp", "1.0" if kind == "position" else "0.0")
        )
        kv = _parse_strict_float(
            attrs.get("kv", "1.0" if kind == "velocity" else "0.0")
        )
        if not math.isfinite(kp):
            raise ValueError(f"MJCF actuator {aname!r} has non-finite kp: {kp!r}.")
        if not math.isfinite(kv):
            raise ValueError(f"MJCF actuator {aname!r} has non-finite kv: {kv!r}.")
        gear = _parse_gear(attrs, aname)
        ctrl_limited_attr = _parse_bool_attr(
            attrs.get("ctrllimited"),
            label=f"MJCF actuator {aname!r} ctrllimited",
            allow_auto=True,
        )
        cand_ctrl: tuple[float, float] | None = None
        if "ctrlrange" in attrs and "inheritrange" in attrs:
            raise ValueError(
                f"MJCF actuator {aname!r} cannot specify both ctrlrange and "
                "inheritrange."
            )
        if "ctrlrange" in attrs:
            cand_ctrl = _parse_range(
                attrs["ctrlrange"],
                label=f"MJCF actuator {aname!r} ctrlrange",
            )
        elif "inheritrange" in attrs:
            scale = _parse_inheritrange(attrs["inheritrange"], aname)
            jmeta = joints_by_name[jname]
            if scale > 0.0 and jmeta["has_range"]:
                j_lo, j_hi = jmeta["range"]
                if not (math.isfinite(j_lo) and math.isfinite(j_hi)) or j_lo > j_hi:
                    raise ValueError(
                        f"MJCF joint {jname!r} requires finite range lo <= hi for "
                        f"inheritrange, got {jmeta['range']!r}."
                    )
                if scale == 1.0:
                    cand_ctrl = (j_lo, j_hi)
                else:
                    mid = 0.5 * j_lo + 0.5 * j_hi
                    half = (0.5 * j_hi - 0.5 * j_lo) * scale
                    c_lo, c_hi = mid - half, mid + half
                    if not (math.isfinite(c_lo) and math.isfinite(c_hi)):
                        raise ValueError(
                            f"MJCF actuator {aname!r} inheritrange {attrs['inheritrange']!r} "
                            f"overflows joint {jname!r} range."
                        )
                    cand_ctrl = (c_lo, c_hi)
        if ctrl_limited_attr is True and cand_ctrl is None:
            raise ValueError(
                f"MJCF actuator {aname!r} sets ctrllimited='true' without an effective "
                "ctrlrange or inheritrange."
            )
        ctrl_limited = (
            (ctrl_limited_attr if ctrl_limited_attr is not None else autolimits)
            and cand_ctrl is not None
            and (ctrl_limited_attr is True or cand_ctrl[0] < cand_ctrl[1])
        )
        if ctrl_limited and cand_ctrl is not None:
            c_lo, c_hi = cand_ctrl
        else:
            c_lo, c_hi = -1e6, 1e6

        force_limited_attr = _parse_bool_attr(
            attrs.get("forcelimited"),
            label=f"MJCF actuator {aname!r} forcelimited",
            allow_auto=True,
        )
        cand_force = (
            _parse_range(
                attrs["forcerange"],
                label=f"MJCF actuator {aname!r} forcerange",
            )
            if "forcerange" in attrs
            else None
        )
        if force_limited_attr is True and cand_force is None:
            raise ValueError(
                f"MJCF actuator {aname!r} sets forcelimited='true' without forcerange."
            )
        force_limited = (
            (force_limited_attr if force_limited_attr is not None else autolimits)
            and cand_force is not None
            and (force_limited_attr is True or cand_force[0] < cand_force[1])
        )
        if force_limited and cand_force is not None:
            f_lo, f_hi = cand_force
        else:
            f_lo, f_hi = -1e6, 1e6
        actuators_by_name[aname] = {
            "name": aname,
            "joint": jname,
            "kind": kind,
            "kp": kp,
            "kv": kv,
            "gear": gear,
            "ctrllimited": ctrl_limited,
            "ctrlrange": [c_lo, c_hi],
            "forcelimited": force_limited,
            "forcerange": [f_lo, f_hi],
        }

    requested_actuators: list[dict[str, Any]] = []
    for aname in requested_act_names:
        if aname not in actuators_by_name:
            raise ContractValidationError(
                f"actuator {aname!r} not found in MJCF {model_path}.", key="robot_model"
            )
        requested_actuators.append(actuators_by_name[aname])

    def _copy_frame_spec(target: dict[str, Any]) -> dict[str, Any]:
        return {
            "link": target["link"],
            "local_pos": list(target["local_pos"]),
            "local_quat": list(target["local_quat"]),
        }

    world_frame_spec: dict[str, Any] = {
        "link": None,
        "local_pos": [0.0, 0.0, 0.0],
        "local_quat": [1.0, 0.0, 0.0, 0.0],
    }

    requested_sensor_names: list[str] = []
    requested_sensor_set: set[str] = set()
    for sname in robot_model["sensors"]:
        if type(sname) is not str:
            raise ContractValidationError(
                f"robot model sensor name must be a plain string, got {type(sname).__name__}.",
                key="robot_model",
            )
        if sname in requested_sensor_set:
            raise ContractValidationError(
                f"duplicate sensor {sname!r} in robot_model.",
                key="robot_model",
            )
        requested_sensor_set.add(sname)
        requested_sensor_names.append(sname)
    seen_sensor_names: set[str] = set()
    sensors_by_name: dict[str, dict[str, Any]] = {}
    for sensor_block in root.findall("sensor"):
        for s_el in sensor_block:
            stype = s_el.tag
            s_attrs = _merged_attrs(s_el, stype, defaults, "")
            sname = s_attrs.get("name")
            if not sname:
                continue
            if sname in seen_sensor_names:
                raise ContractValidationError(
                    f"duplicate MJCF sensor name {sname!r} in {model_path}.",
                    key="robot_model",
                )
            seen_sensor_names.add(sname)
            if stype in ("velocimeter", "gyro", "accelerometer"):
                site_name = s_attrs.get("site")
                if site_name and site_name in sites_by_name:
                    if sname in requested_sensor_set:
                        cutoff = _parse_sensor_cutoff(s_attrs, stype, sname)
                        if cutoff is not None:
                            raise ValueError(
                                f"MJCF {stype} sensor {sname!r} does not support "
                                f"positive cutoff {cutoff!r}."
                            )
                    sensors_by_name[sname] = {
                        "name": sname,
                        "type": stype,
                        **_copy_frame_spec(sites_by_name[site_name]),
                    }
            elif stype in (
                "framequat",
                "framepos",
                "framezaxis",
                "framexaxis",
                "frameyaxis",
                "framelinvel",
                "frameangvel",
            ):
                objtype = s_attrs.get("objtype", "site")
                if objtype == "site":
                    if "objname" not in s_el.attrib and "site" in s_el.attrib:
                        objname = s_el.attrib["site"]
                    else:
                        objname = s_attrs.get("objname")
                        if objname is None:
                            objname = s_attrs.get("site")
                    target = sites_by_name.get(objname or "")
                elif objtype in ("body", "xbody"):
                    if "objname" not in s_el.attrib and "body" in s_el.attrib:
                        objname = s_el.attrib["body"]
                    else:
                        objname = s_attrs.get("objname")
                        if objname is None:
                            objname = s_attrs.get("body")
                    body_map = xbodies_by_name if objtype == "xbody" else bodies_by_name
                    target = (
                        world_frame_spec
                        if objname == "world"
                        else body_map.get(objname or "")
                    )
                else:
                    target = None
                if target is not None:
                    entry: dict[str, Any] = {
                        "name": sname,
                        "type": stype,
                        **_copy_frame_spec(target),
                    }
                    reftype = s_attrs.get("reftype")
                    refname = s_attrs.get("refname")
                    if reftype is not None or refname is not None:
                        if not reftype or not refname:
                            continue
                        if reftype == "site":
                            ref_target = sites_by_name.get(refname)
                        elif reftype in ("body", "xbody"):
                            if refname == "world":
                                if sname in requested_sensor_set:
                                    cutoff = _parse_sensor_cutoff(s_attrs, stype, sname)
                                    if cutoff is not None:
                                        raise ValueError(
                                            f"MJCF {stype} sensor {sname!r} does not "
                                            f"support positive cutoff {cutoff!r}."
                                        )
                                # MuJoCo treats body/xbody "world" like omitting ref.
                                sensors_by_name[sname] = entry
                                continue
                            ref_map = (
                                xbodies_by_name
                                if reftype == "xbody"
                                else bodies_by_name
                            )
                            ref_target = ref_map.get(refname)
                        else:
                            ref_target = None
                        if ref_target is None:
                            continue
                        entry["ref"] = _copy_frame_spec(ref_target)
                    if sname in requested_sensor_set:
                        cutoff = _parse_sensor_cutoff(s_attrs, stype, sname)
                        if cutoff is not None:
                            raise ValueError(
                                f"MJCF {stype} sensor {sname!r} does not support "
                                f"positive cutoff {cutoff!r}."
                            )
                    sensors_by_name[sname] = entry
            elif stype == "rangefinder":
                site_name = s_attrs.get("site")
                if site_name and site_name in sites_by_name:
                    rf_entry: dict[str, Any] = {
                        "name": sname,
                        "type": "rangefinder",
                        **_copy_frame_spec(sites_by_name[site_name]),
                    }
                    if sname in requested_sensor_set:
                        cutoff = _parse_sensor_cutoff(s_attrs, "rangefinder", sname)
                        if cutoff is not None:
                            rf_entry["cutoff"] = cutoff
                    sensors_by_name[sname] = rf_entry

    requested_sensors: list[dict[str, Any]] = []
    for sname in requested_sensor_names:
        if sname not in sensors_by_name:
            raise ContractValidationError(
                f"sensor {sname!r} not found or unsupported in MJCF {model_path}.",
                key="robot_model",
            )
        requested_sensors.append(sensors_by_name[sname])

    acc_pos = (0.0, 0.0, 0.0)
    acc_quat = (1.0, 0.0, 0.0, 0.0)
    for anc_el in base_ancestors:
        anc_name = anc_el.get("name") or "<unnamed>"
        anc_pos_l = (
            _floats(anc_el.get("pos"), 3) if "pos" in anc_el.attrib else [0.0, 0.0, 0.0]
        )
        anc_pos = (anc_pos_l[0], anc_pos_l[1], anc_pos_l[2])
        if not all(math.isfinite(v) for v in anc_pos):
            raise ValueError(
                f"MJCF ancestor body {anc_name!r} of base body {base_name!r} "
                f"requires finite pos, got {anc_pos!r}."
            )
        anc_quat = _quat_from_attrs(anc_el.attrib, angle_deg, eulerseq)
        if not all(math.isfinite(v) for v in anc_quat):
            raise ValueError(
                f"MJCF ancestor body {anc_name!r} of base body {base_name!r} "
                f"has non-finite pose orientation {anc_quat!r}."
            )
        rot_anc_pos = quat_rotate(acc_quat, anc_pos)
        acc_pos = (
            acc_pos[0] + rot_anc_pos[0],
            acc_pos[1] + rot_anc_pos[1],
            acc_pos[2] + rot_anc_pos[2],
        )
        if not all(math.isfinite(v) for v in acc_pos):
            raise ValueError(
                f"MJCF ancestor body {anc_name!r} of base body {base_name!r} "
                f"overflows composed base pose {acc_pos!r}."
            )
        acc_quat = quat_normalize(quat_mul(acc_quat, anc_quat))
    base_pos_l = (
        _floats(base_el.get("pos"), 3) if "pos" in base_el.attrib else [0.0, 0.0, 0.0]
    )
    local_base_pos = (base_pos_l[0], base_pos_l[1], base_pos_l[2])
    if not all(math.isfinite(v) for v in local_base_pos):
        raise ValueError(
            f"MJCF base body {base_name!r} requires finite pos, got {local_base_pos!r}."
        )
    local_base_quat = _quat_from_attrs(base_el.attrib, angle_deg, eulerseq)
    if not all(math.isfinite(v) for v in local_base_quat):
        raise ValueError(
            f"MJCF base body {base_name!r} has non-finite base pose orientation "
            f"{local_base_quat!r}."
        )
    if base_ancestors:
        rot_base_pos = quat_rotate(acc_quat, local_base_pos)
        base_pos = (
            acc_pos[0] + rot_base_pos[0],
            acc_pos[1] + rot_base_pos[1],
            acc_pos[2] + rot_base_pos[2],
        )
        if not all(math.isfinite(v) for v in base_pos):
            raise ValueError(
                f"MJCF base body {base_name!r} overflows composed base pose {base_pos!r}."
            )
        base_quat = quat_normalize(quat_mul(acc_quat, local_base_quat))
    else:
        base_pos = local_base_pos
        base_quat = local_base_quat
    initial_joint_positions: dict[str, float] = {j["name"]: 0.0 for j in joints_meta}
    requested_actuator_names = {act["name"] for act in requested_actuators}
    initial_actuator_targets: dict[str, float] = {
        act["name"]: 0.0 for act in requested_actuators
    }

    keyframe_name = robot_model.get("keyframe")
    if keyframe_name is not None:
        if type(keyframe_name) is not str:
            raise ContractValidationError(
                f"robot model keyframe must be a plain string, got {type(keyframe_name).__name__}.",
                key="robot_model",
            )
        key_el = None
        seen_keyframe_names: set[str] = set()
        for kf_block in root.findall("keyframe"):
            for k in kf_block.findall("key"):
                kname = k.get("name")
                if kname is not None:
                    if kname in seen_keyframe_names:
                        raise ContractValidationError(
                            f"duplicate MJCF keyframe name {kname!r} in {model_path}.",
                            key="robot_model",
                        )
                    seen_keyframe_names.add(kname)
                if kname == keyframe_name:
                    key_el = k
        if key_el is None:
            raise ContractValidationError(
                f"keyframe {keyframe_name!r} not found in MJCF {model_path}.",
                key="robot_model",
            )
        if key_el.get("qpos") is not None:
            qpos_vals = _floats(key_el.get("qpos"))
            base_joint_kinds = dict(qpos_joint_order)
            world_qpos_slots: list[tuple[str | None, str, int]] = []

            def _collect_world_qpos(root_body: ET.Element) -> None:
                qpos_stack: list[tuple[ET.Element, str, bool]] = [
                    (root_body, "", False)
                ]
                while qpos_stack:
                    body_el, inherited_class, in_base = qpos_stack.pop()
                    active_class = body_el.get("childclass") or inherited_class
                    inside = in_base or (body_el is base_el)
                    # MuJoCo orders all joints of a body before any joints of its child bodies.
                    for child in body_el:
                        if child.tag == "freejoint":
                            jname = child.get("name") or ""
                            world_qpos_slots.append(
                                (jname if inside else None, "free", 7)
                            )
                        elif child.tag == "joint":
                            j_attrs = _merged_attrs(
                                child, "joint", defaults, active_class
                            )
                            jtype = j_attrs.get("type", "hinge")
                            explicit_name = j_attrs.get("name") or ""
                            if jtype == "free":
                                world_qpos_slots.append(
                                    (explicit_name if inside else None, "free", 7)
                                )
                                continue
                            jname = (
                                joint_names_by_el.get(child)
                                or explicit_name
                                or f"{body_el.get('name') or ''}_joint"
                            )
                            if jtype not in ("ball", "hinge", "slide"):
                                raise ContractValidationError(
                                    f"Unsupported MJCF joint type {jtype!r} on joint {jname!r}.",
                                    key="robot_model",
                                )
                            width = 4 if jtype == "ball" else 1
                            if inside and jtype in ("hinge", "slide"):
                                world_qpos_slots.append((jname, jtype, width))
                            else:
                                world_qpos_slots.append((None, jtype, width))
                    for child in reversed(body_el.findall("body")):
                        qpos_stack.append((child, active_class, inside))

            if worldbodies:
                for worldbody_el in worldbodies:
                    for top_body in worldbody_el.findall("body"):
                        _collect_world_qpos(top_body)
            else:
                for jname, jkind in qpos_joint_order:
                    world_qpos_slots.append((jname, jkind, 7 if jkind == "free" else 1))

            cursor = 0
            for jname, jkind, width in world_qpos_slots:
                if jname is None:
                    if cursor + width > len(qpos_vals):
                        raise ContractValidationError(
                            f"keyframe {keyframe_name!r} qpos too short for worldbody "
                            f"{jkind} joint.",
                            key="robot_model",
                        )
                    cursor += width
                    continue
                if jkind == "free":
                    if cursor + 7 > len(qpos_vals):
                        raise ContractValidationError(
                            f"keyframe {keyframe_name!r} qpos too short for free joint.",
                            key="robot_model",
                        )
                    base_pos = (
                        qpos_vals[cursor],
                        qpos_vals[cursor + 1],
                        qpos_vals[cursor + 2],
                    )
                    free_qpos = qpos_vals[cursor : cursor + 7]
                    if not all(math.isfinite(v) for v in free_qpos):
                        raise ValueError(
                            f"MJCF keyframe {keyframe_name!r} has non-finite base pose from free joint "
                            f"qpos: {tuple(free_qpos)!r}."
                        )
                    raw_quat = (
                        qpos_vals[cursor + 3],
                        qpos_vals[cursor + 4],
                        qpos_vals[cursor + 5],
                        qpos_vals[cursor + 6],
                    )
                    if max(abs(v) for v in raw_quat) == 0.0:
                        raise ValueError(
                            f"MJCF keyframe {keyframe_name!r} has zero quaternion in free joint qpos."
                        )
                    base_quat = quat_normalize(raw_quat)
                    cursor += 7
                else:
                    if cursor >= len(qpos_vals):
                        raise ContractValidationError(
                            f"keyframe {keyframe_name!r} qpos too short for joint {jname!r}.",
                            key="robot_model",
                        )
                    if not math.isfinite(qpos_vals[cursor]):
                        raise ValueError(
                            f"MJCF keyframe {keyframe_name!r} has non-finite qpos for joint "
                            f"{jname!r}: {qpos_vals[cursor]!r}."
                        )
                    if jname in base_joint_kinds:
                        initial_joint_positions[jname] = qpos_vals[cursor]
                    cursor += 1
            for idx, val in enumerate(qpos_vals):
                if not math.isfinite(val):
                    raise ValueError(
                        f"MJCF keyframe {keyframe_name!r} has non-finite qpos at "
                        f"index {idx}: {val!r}."
                    )
        if key_el.get("ctrl") is not None:
            ctrl_vals = _floats(key_el.get("ctrl"))
            if len(ctrl_vals) < len(actuator_elements):
                raise ContractValidationError(
                    f"keyframe {keyframe_name!r} ctrl too short for "
                    f"{len(actuator_elements)} actuators (got {len(ctrl_vals)}).",
                    key="robot_model",
                )
            for idx, val in enumerate(ctrl_vals):
                if not math.isfinite(val):
                    raise ValueError(
                        f"MJCF keyframe {keyframe_name!r} has non-finite ctrl at "
                        f"index {idx}: {val!r}."
                    )
            for idx, act_el in enumerate(actuator_elements):
                aname = _actuator_attrs(
                    act_el,
                    defaults,
                    defaults_own,
                    defaults_parents,
                    defaults_actuator_entries,
                    defaults_scoped_history,
                ).get("name")
                if aname in requested_actuator_names:
                    initial_actuator_targets[aname] = ctrl_vals[idx]
    if not all(math.isfinite(v) for v in (*base_pos, *base_quat)):
        raise ValueError(
            f"MJCF base body {base_name!r} has non-finite base pose "
            f"{(*base_pos, *base_quat)!r}."
        )

    if start_pose is not None:
        if not base_has_freejoint:
            raise ContractValidationError(
                f"start place cannot be applied: base body {base_name!r} has no free "
                "joint to place.",
                key="start",
            )
        if (
            not isinstance(start_pose, Sequence)
            or isinstance(
                start_pose, (str, UserString, bytes, bytearray, memoryview, range)
            )
            or len(start_pose) not in (3, 4)
        ):
            raise ValueError(
                "start_pose must be a 3- or 4-element sequence of finite numbers, "
                f"got {_safe_repr(start_pose)}."
            )
        start_items = tuple(itertools.islice(start_pose, 5))
        if len(start_items) not in (3, 4):
            raise ValueError(
                "start_pose must be a 3- or 4-element sequence of finite numbers, "
                f"got {_safe_repr(start_pose)}."
            )
        if not all(_number(v) for v in start_items):
            raise ValueError(
                f"start_pose requires finite numbers, got {_safe_repr(start_pose)}."
            )
        try:
            start_vals = tuple(float(v) for v in start_items)
        except OverflowError as exc:
            raise ValueError(
                f"start_pose requires finite numbers, got {_safe_repr(start_pose)}."
            ) from exc
        if not all(math.isfinite(v) for v in start_vals):
            raise ValueError(
                f"start_pose requires finite numbers, got {_safe_repr(start_pose)}."
            )
        if len(start_vals) == 4:
            sx, sy, sz, syaw_deg = start_vals
        else:
            sx, sy, syaw_deg = start_vals
            sz = 0.0
        base_pos = (sx, sy, base_pos[2] + sz)
        if not all(math.isfinite(v) for v in base_pos):
            raise ValueError(f"start_pose overflows base pose z: {base_pos!r}.")
        syaw_rad = math.radians(math.remainder(syaw_deg, 360.0))
        if syaw_rad == 0.0:
            syaw_rad = 0.0
        base_quat = quat_normalize(quat_mul(quat_from_yaw(syaw_rad), base_quat))

    if not base_has_freejoint:
        sdf_world_joint = f"fixed_world_{base_name}"
        while (
            sdf_world_joint in all_link_names or sdf_world_joint in used_sdf_joint_names
        ):
            sdf_world_joint = f"{sdf_world_joint}__joint"
        used_sdf_joint_names.add(sdf_world_joint)
        joints_xml.append(
            f'      <joint name={quoteattr(sdf_world_joint)} type="fixed">'
            f"<parent>world</parent><child>{xml_escape(base_name)}</child></joint>"
        )

    for idx, link_xml in enumerate(links_xml):
        lname = ET.fromstring(link_xml).get("name") or ""
        if use_source_visuals:
            chosen = source_visual_parts_by_link.get(lname, [])
        else:
            chosen = fallback_visual_parts.get(lname, [])
        links_xml[idx] = link_xml.replace(_VISUAL_SLOT, "".join(chosen), 1)

    model_sdf = (
        f"    <model name={quoteattr(ROBOT_MODEL_NAME)}>\n"
        f"      <pose>{_pose_str(base_pos, base_quat)}</pose>\n"
        "      <self_collide>false</self_collide>\n"
        + "\n".join(links_xml)
        + "\n"
        + "\n".join(joints_xml)
        + "\n    </model>"
    )

    initial_link_states: dict[str, dict[str, Any]] = {}
    for node in body_tree:
        nname = node["name"]
        if node["parent"] is None:
            wpos = base_pos
            wquat = base_quat
        else:
            pst = initial_link_states[node["parent"]]
            ppos = tuple(pst["pos"])
            pquat = tuple(pst["quat"])
            rpos = node["rel_pos"]
            rquat = node["rel_quat"]
            # Apply parent->child fixed transform, then any child joint displacements.
            rot_rpos = quat_rotate(pquat, rpos)
            wpos = (ppos[0] + rot_rpos[0], ppos[1] + rot_rpos[1], ppos[2] + rot_rpos[2])
            wquat = quat_normalize(quat_mul(pquat, rquat))
            for jinfo in node["joints"]:
                q0 = float(initial_joint_positions.get(jinfo["name"], 0.0))
                if abs(q0) < _EPS:
                    continue
                if jinfo["type"] == "hinge":
                    jpos = jinfo["pos"]
                    qrot = quat_from_axis_angle(jinfo["axis"], q0)
                    piv = quat_rotate(wquat, jpos)
                    new_quat = quat_normalize(quat_mul(wquat, qrot))
                    piv_after = quat_rotate(new_quat, jpos)
                    wpos = (
                        wpos[0] + piv[0] - piv_after[0],
                        wpos[1] + piv[1] - piv_after[1],
                        wpos[2] + piv[2] - piv_after[2],
                    )
                    wquat = new_quat
                elif jinfo["type"] == "slide":
                    ax = _unit_vec3(jinfo["axis"])
                    if ax is None:
                        raise ValueError(
                            f"MJCF slide joint {jinfo['name']!r} has invalid axis "
                            f"{jinfo['axis']!r}."
                        )
                    delta = quat_rotate(wquat, (ax[0] * q0, ax[1] * q0, ax[2] * q0))
                    wpos = (wpos[0] + delta[0], wpos[1] + delta[1], wpos[2] + delta[2])
            if not all(math.isfinite(v) for v in wpos):
                raise ValueError(
                    f"MJCF body {nname!r} has non-finite initial world pos {wpos!r}."
                )
        initial_link_states[nname] = {
            "pos": [float(wpos[0]), float(wpos[1]), float(wpos[2])],
            "quat": [
                float(wquat[0]),
                float(wquat[1]),
                float(wquat[2]),
                float(wquat[3]),
            ],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        }

    return TranslatedRobot(
        sdf=model_sdf,
        base_body=base_name,
        model_name=ROBOT_MODEL_NAME,
        base_pose=(
            base_pos[0],
            base_pos[1],
            base_pos[2],
            base_quat[0],
            base_quat[1],
            base_quat[2],
            base_quat[3],
        ),
        joints=tuple(joints_meta),
        actuators=tuple(requested_actuators),
        sensors=tuple(requested_sensors),
        colliders=tuple(colliders),
        initial_joint_positions=initial_joint_positions,
        initial_link_states=initial_link_states,
        initial_actuator_targets=initial_actuator_targets,
    )
