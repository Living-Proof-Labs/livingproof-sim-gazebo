# SPDX-License-Identifier: Apache-2.0
"""Closed-loop Gazebo worker for one robot trial (internal).

Communicates with GazeboSimulator.run_with_robot over line-delimited JSON on
stdin/stdout so the caller runs robot.control() in-process while Gazebo steps
in an isolated server process.
"""

from __future__ import annotations

import errno
import json
import math
import os
import signal
import sys
import threading
import time
import uuid
from collections.abc import Iterable, Sequence
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from typing import Any

from livingproof_sim_gazebo._worker_errors import (
    MAX_JSON_FILE_BYTES,
    exit_after_stdout_flush,
    is_valid_entity,
    linux_pdeathsig_command,
    mask_stop_signals,
    normalize_worker_error_category,
    read_regular_file_text,
    strict_json_loads,
    worker_exception_category,
    write_atomic_bytes,
)
from livingproof_sim_gazebo.mjcf_to_sdf import (
    quat_conj,
    quat_mul,
    quat_rotate,
)
from livingproof_sim_gazebo.realization import (
    _IDENTITY_QUAT,
    MAX_RAMP_STEPS,
    MAX_UINT64,
    _fraction_to_float,
    _has_subnormal,
    _normalize_quat_float,
    _number,
    _point_box_margins_fraction,
    _point_box_signed_distance_with_err,
    _quat_rotate_rational,
    _ray_box_distance_fraction,
    _safe_float,
    _safe_raw_and_float_vec,
    _safe_repr,
    _safe_vec,
    _segment_box_distance_with_err,
    _segment_box_excess_fraction,
    _two_sum_err,
    geometry_primitives,
    ray_box_distance,
)


def _require_non_negative_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise RuntimeError(f"invalid {label} {_safe_repr(value)}")
    return value


def _safe_exact_float(value: object) -> float | None:
    return _safe_float(value) if _number(value) else None


def _safe_exact_vec(value: object, length: int) -> tuple[float, ...] | None:
    return _safe_vec(value, length, exact=True)


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _float_or_value_error(value: Any, label: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label}, got {_safe_repr(value)}.")
    try:
        return float(value)
    except OverflowError as exc:
        raise ValueError(f"{label}, got {_safe_repr(value)}.") from exc


def compute_actuator_force(
    actuator: dict[str, Any], target: float, position: float, velocity: float
) -> float:
    """Compute joint torque/force from an MJCF actuator definition."""
    kind = actuator["kind"]
    if kind not in ("motor", "position", "velocity"):
        raise ValueError(
            f"Unsupported actuator kind {kind!r}; expected 'motor', 'position', or 'velocity'."
        )
    aname = actuator.get("name", "<unnamed>")
    u = _float_or_value_error(target, f"Actuator {aname!r} requires finite target")
    pos = _float_or_value_error(
        position, f"Actuator {aname!r} requires finite position"
    )
    vel = _float_or_value_error(
        velocity, f"Actuator {aname!r} requires finite velocity"
    )
    gear = _float_or_value_error(
        actuator.get("gear", 1.0), f"Actuator {aname!r} requires finite gear"
    )
    if not (
        math.isfinite(u)
        and math.isfinite(pos)
        and math.isfinite(vel)
        and math.isfinite(gear)
    ):
        raise ValueError(
            f"Actuator {aname!r} requires finite target/position/velocity/gear, "
            f"got target={u!r}, position={pos!r}, velocity={vel!r}, gear={gear!r}."
        )
    ctrllimited = actuator.get("ctrllimited", True)
    if not isinstance(ctrllimited, bool):
        raise TypeError(
            f"Actuator {aname!r} ctrllimited must be a bool, got {_safe_repr(ctrllimited)}."
        )
    if ctrllimited:
        c_lo_raw, c_hi_raw = actuator["ctrlrange"]
        c_lo = _float_or_value_error(
            c_lo_raw, f"Actuator {aname!r} requires finite ordered ctrlrange"
        )
        c_hi = _float_or_value_error(
            c_hi_raw, f"Actuator {aname!r} requires finite ordered ctrlrange"
        )
        if not (math.isfinite(c_lo) and math.isfinite(c_hi) and c_lo_raw <= c_hi_raw):
            raise ValueError(
                f"Actuator {aname!r} requires finite ordered ctrlrange, "
                f"got {_safe_repr((c_lo_raw, c_hi_raw))}."
            )
        u = max(c_lo, min(c_hi, u))
    if kind == "motor":
        raw = u
    elif kind == "velocity":
        kv = _float_or_value_error(
            actuator["kv"], f"Actuator {aname!r} requires finite kv"
        )
        if not math.isfinite(kv):
            raise ValueError(f"Actuator {aname!r} requires finite kv, got {kv!r}.")
        raw = kv * (u - gear * vel)
    else:
        kp = _float_or_value_error(
            actuator["kp"], f"Actuator {aname!r} requires finite kp"
        )
        kv = _float_or_value_error(
            actuator["kv"], f"Actuator {aname!r} requires finite kv"
        )
        if not (math.isfinite(kp) and math.isfinite(kv)):
            raise ValueError(
                f"Actuator {aname!r} requires finite kp/kv, got kp={kp!r}, kv={kv!r}."
            )
        raw = kp * (u - gear * pos) - kv * (gear * vel)
    if math.isnan(raw):
        raise ValueError(f"Actuator {aname!r} produced non-finite force ({raw!r}).")
    force = raw
    forcelimited = actuator.get("forcelimited", True)
    if not isinstance(forcelimited, bool):
        raise TypeError(
            f"Actuator {aname!r} forcelimited must be a bool, got {_safe_repr(forcelimited)}."
        )
    if forcelimited:
        f_lo_raw, f_hi_raw = actuator["forcerange"]
        f_lo = _float_or_value_error(
            f_lo_raw, f"Actuator {aname!r} requires finite ordered forcerange"
        )
        f_hi = _float_or_value_error(
            f_hi_raw, f"Actuator {aname!r} requires finite ordered forcerange"
        )
        if not (math.isfinite(f_lo) and math.isfinite(f_hi) and f_lo_raw <= f_hi_raw):
            raise ValueError(
                f"Actuator {aname!r} requires finite ordered forcerange, "
                f"got {_safe_repr((f_lo_raw, f_hi_raw))}."
            )
        force = max(f_lo, min(f_hi, force))
    force = gear * force
    if not math.isfinite(force):
        raise ValueError(f"Actuator {aname!r} produced non-finite torque ({force!r}).")
    return force


def compute_joint_torques(
    actuators_meta: Sequence[dict[str, Any]],
    targets: dict[str, float],
    joint_states: dict[str, tuple[float, float]],
    joints_meta: Sequence[dict[str, Any]] | None = None,
) -> dict[str, float]:
    """Compute and sum finite per-joint actuator torques, clamping to joint actuatorfrcrange."""
    tau_by_joint: dict[str, float] = {}
    for act in actuators_meta:
        jname = act["joint"]
        q, qd = joint_states[jname]
        target = _float_or_value_error(
            targets.get(act["name"], 0.0),
            f"Actuator {act.get('name', '<unnamed>')!r} requires finite target",
        )
        tau = compute_actuator_force(act, target, q, qd)
        total = tau_by_joint.get(jname, 0.0) + tau
        if not math.isfinite(total):
            raise ValueError(
                f"Summed actuator torque for joint {jname!r} is non-finite ({total!r})."
            )
        tau_by_joint[jname] = total
    if joints_meta:
        seen_joints: set[str] = set()
        for joint in joints_meta:
            jname = joint["name"]
            if jname in seen_joints:
                raise ValueError(f"Duplicate joint entry {jname!r} in joints_meta.")
            seen_joints.add(jname)
            flag = joint.get("actuatorfrclimited", False)
            if not isinstance(flag, bool):
                raise TypeError(
                    f"Joint {jname!r} actuatorfrclimited must be a bool, got {_safe_repr(flag)}."
                )
            if not flag:
                continue
            raw_range = joint.get("actuatorfrcrange")
            range_pair = _safe_raw_and_float_vec(raw_range, 2)
            if range_pair is None or range_pair[0][0] > range_pair[0][1]:
                raise ValueError(
                    f"Joint {jname!r} requires finite ordered actuatorfrcrange, "
                    f"got {_safe_repr(raw_range)}."
                )
            f_lo, f_hi = range_pair[1]
            if jname not in tau_by_joint:
                clamped = max(f_lo, min(f_hi, 0.0))
                if clamped != 0.0:
                    tau_by_joint[jname] = clamped
                continue
            tau_by_joint[jname] = max(f_lo, min(f_hi, tau_by_joint[jname]))
    return tau_by_joint


def _all_finite(*vectors: Sequence[float]) -> bool:
    return all(math.isfinite(v) for vec in vectors for v in vec)


def _vec_to_fraction(v: Sequence[float]) -> tuple[Fraction, Fraction, Fraction]:
    return (Fraction(v[0]), Fraction(v[1]), Fraction(v[2]))


def _quat_to_fraction(
    q: Sequence[float],
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    return (Fraction(q[0]), Fraction(q[1]), Fraction(q[2]), Fraction(q[3]))


def _quat_exact(
    q_raw: tuple[float, float, float, float],
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    if not any(v != 0.0 for v in q_raw):
        return (Fraction(1), Fraction(0), Fraction(0), Fraction(0))
    return _quat_to_fraction(q_raw)


def _quat_mul_exact(
    a: tuple[Fraction, Fraction, Fraction, Fraction],
    b: tuple[Fraction, Fraction, Fraction, Fraction],
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def _frame_quat_exact(
    lquat_raw: tuple[float, float, float, float],
    local_quat_raw: tuple[float, float, float, float],
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    return _quat_mul_exact(_quat_exact(lquat_raw), _quat_exact(local_quat_raw))


def _add_up(a: float, b: float) -> float:
    """Return an upper bound on the exact sum of two non-negative finite floats."""
    s = a + b
    if not math.isfinite(s):
        return math.inf
    if a == 0.0 or b == 0.0:
        return s
    return math.nextafter(s, math.inf)


def _mul_up(a: float, b: float) -> float:
    """Return an upper bound on the exact product of two non-negative finite floats."""
    p = a * b
    if not math.isfinite(p):
        return math.inf
    if a == 0.0 or b == 0.0:
        return 0.0
    return math.nextafter(p, math.inf)


def _cmp_sq_shifted(a_sq: int, s: int, shift2: int) -> int:
    if shift2 >= 0:
        lhs, rhs = a_sq, s << shift2
    else:
        lhs, rhs = a_sq << (-shift2), s
    return (lhs > rhs) - (lhs < rhs)


def _normalize_quat_exact(
    q_f: tuple[Fraction, Fraction, Fraction, Fraction],
) -> list[float]:
    """Normalize an exact rational quaternion to correctly rounded float64 components."""
    if not any(v != 0 for v in q_f):
        return [1.0, 0.0, 0.0, 0.0]
    den = math.lcm(*(v.denominator for v in q_f))
    nums = [v.numerator * (den // v.denominator) for v in q_f]
    s = sum(n * n for n in nums)
    out: list[float] = []
    for n in nums:
        if n == 0:
            out.append(0.0)
            continue
        sign = -1.0 if n < 0 else 1.0
        a = abs(n)
        a_sq = a * a
        if (a_sq << 2150) <= s:
            out.append(math.copysign(0.0, sign))
            continue
        e = max(-1075, (a_sq.bit_length() - s.bit_length()) // 2)
        while _cmp_sq_shifted(a_sq, s, 2 * (e + 1)) >= 0:
            e += 1
        while _cmp_sq_shifted(a_sq, s, 2 * e) < 0:
            e -= 1
        ulp_exp = max(-1074, e - 52)
        scaled = a << (-ulp_exp)
        scaled_sq = scaled * scaled
        q = math.isqrt(scaled_sq // s)
        lhs = scaled_sq << 2
        odd = (q << 1) + 1
        rhs = s * odd * odd
        if lhs > rhs or (lhs == rhs and (q & 1)):
            q += 1
        out.append(math.copysign(math.ldexp(float(q), ulp_exp), sign))
    return out


def _quat_mul_cancelled(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    res: tuple[float, float, float, float],
) -> bool:
    """Return True when float quaternion multiplication suffers cancellation, subnormals, or premature underflow."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    rows = (
        (
            (aw, bw, aw * bw),
            (ax, bx, -ax * bx),
            (ay, by, -ay * by),
            (az, bz, -az * bz),
        ),
        (
            (aw, bx, aw * bx),
            (ax, bw, ax * bw),
            (ay, bz, ay * bz),
            (az, by, -az * by),
        ),
        (
            (aw, by, aw * by),
            (ax, bz, -ax * bz),
            (ay, bw, ay * bw),
            (az, bx, az * bx),
        ),
        (
            (aw, bz, aw * bz),
            (ax, by, ax * by),
            (ay, bx, -ay * bx),
            (az, bw, az * bw),
        ),
    )
    for comp, row in zip(res, rows):
        term_sum = 0.0
        for f1, f2, term in row:
            if not math.isfinite(term) or _has_subnormal((term,)):
                return True
            if term == 0.0 and f1 != 0.0 and f2 != 0.0:
                return True
            term_sum = _add_up(term_sum, abs(term))
        if not math.isfinite(term_sum):
            return True
        if term_sum > 0.0 and (
            comp == 0.0 or _has_subnormal((comp,)) or abs(comp) < 0.125 * term_sum
        ):
            return True
    return False


def _frame_off_exact(
    lquat_raw: tuple[float, float, float, float],
    local_pos: tuple[float, float, float],
) -> tuple[Fraction, Fraction, Fraction]:
    lq_f = _quat_exact(lquat_raw)
    lp_f = _vec_to_fraction(local_pos)
    return _quat_rotate_rational(lq_f, lp_f)


def _frame_pos_exact(
    lpos: tuple[float, float, float],
    off_f: tuple[Fraction, Fraction, Fraction],
) -> tuple[Fraction, Fraction, Fraction]:
    return (
        Fraction(lpos[0]) + off_f[0],
        Fraction(lpos[1]) + off_f[1],
        Fraction(lpos[2]) + off_f[2],
    )


def _box_fractions(
    box: dict[str, Any],
) -> (
    tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float, float],
    ]
    | None
):
    centre = box["centre"]
    size = box["size"]
    quat = box.get("quat", _IDENTITY_QUAT)
    c_vals = _safe_vec(centre, 3)
    s_vals = _safe_vec(size, 3)
    q_vals = _safe_vec(quat, 4)
    if c_vals is None or s_vals is None or q_vals is None:
        return None
    cf: tuple[float, float, float] = c_vals  # type: ignore[assignment]
    sf: tuple[float, float, float] = s_vals  # type: ignore[assignment]
    qf_raw: tuple[float, float, float, float] = q_vals  # type: ignore[assignment]
    if any(s < 0.0 for s in sf):
        return None
    qf_exact = qf_raw if any(qf_raw) else _IDENTITY_QUAT
    return cf, sf, qf_exact


def _radius_minus_excess_depth(
    r_q: Fraction,
    excess: tuple[Fraction, Fraction, Fraction],
    tol_q: Fraction,
) -> float | None:
    dist_sq = excess[0] * excess[0] + excess[1] * excess[1] + excess[2] * excess[2]
    r_tol = r_q + tol_q
    if r_tol < 0 or dist_sq > r_tol * r_tol:
        return None
    if dist_sq >= r_q * r_q:
        return 0.0
    s = max(r_q, excess[0], excess[1], excess[2])
    rs = float(r_q / s)
    es = (float(excess[0] / s), float(excess[1] / s), float(excess[2] / s))
    diff_sq_s = (r_q * r_q - dist_sq) / (s * s)
    denom_s = rs + math.hypot(*es)
    try:
        return max(0.0, float((s * diff_sq_s) / Fraction(denom_s)))
    except OverflowError:
        return math.inf


def _sphere_box_contact_depth_from_fractions(
    centre_f: tuple[Fraction, Fraction, Fraction],
    r_q: Fraction,
    box: dict[str, Any],
    tol: float,
) -> float | None:
    parsed = _box_fractions(box)
    if parsed is None:
        return None
    cf, sf, qf_exact = parsed
    margins = _point_box_margins_fraction(centre_f, cf, sf, qf_exact)
    tol_q = Fraction(tol)
    if all(m >= 0 for m in margins):
        depth_q = r_q + min(margins)
        if depth_q < -tol_q:
            return None
        try:
            return max(0.0, float(depth_q))
        except OverflowError:
            return math.inf
    excess = (
        max(Fraction(0), -margins[0]),
        max(Fraction(0), -margins[1]),
        max(Fraction(0), -margins[2]),
    )
    return _radius_minus_excess_depth(r_q, excess, tol_q)


def _rotate_by_inv_quat_exact(
    q_f: tuple[Fraction, Fraction, Fraction, Fraction],
    vec_f: tuple[Fraction, Fraction, Fraction],
) -> list[float]:
    inv_rq = (q_f[0], -q_f[1], -q_f[2], -q_f[3])
    rot_f = (
        _quat_rotate_rational(inv_rq, vec_f) if any(v != 0 for v in inv_rq) else vec_f
    )
    return [_fraction_to_float(v) for v in rot_f]


def _ray_box_distance_exact_from_fractions(
    origin_f: tuple[Fraction, Fraction, Fraction],
    direction_f: tuple[Fraction, Fraction, Fraction],
    box: dict[str, Any],
) -> Fraction | None:
    parsed = _box_fractions(box)
    if parsed is None:
        return None
    cf, sf, qf_exact = parsed
    return _ray_box_distance_fraction(origin_f, direction_f, cf, sf, qf_exact)


def _ray_box_might_overflow(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    box: dict[str, Any],
) -> bool:
    """Return True if a ray-box hit could overflow float64 given finite ``origin``."""
    c_vals = _safe_vec(box.get("centre"), 3)
    s_vals = _safe_vec(box.get("size"), 3)
    if c_vals is None or s_vals is None or any(s < 0.0 for s in s_vals):
        return False
    if not _all_finite(direction):
        return True
    d_sq = (
        direction[0] * direction[0]
        + direction[1] * direction[1]
        + direction[2] * direction[2]
    )
    if not math.isfinite(d_sq) or d_sq < 0.5:
        return True
    for i in range(3):
        diff = origin[i] - c_vals[i]
        half = 0.5 * s_vals[i]
        if not (math.isfinite(diff) and math.isfinite(half)):
            return True
        extent = abs(diff) + half
        if not math.isfinite(extent) or extent > 1e307:
            return True
    return False


def _eval_exact_rangefinder(
    lpos: tuple[float, float, float],
    lquat_raw: tuple[float, float, float, float],
    local_pos: tuple[float, float, float],
    local_quat: tuple[float, float, float, float],
    boxes: Sequence[dict[str, Any]],
) -> Fraction | None:
    pos_f = _frame_pos_exact(lpos, _frame_off_exact(lquat_raw, local_pos))
    q_f = _frame_quat_exact(lquat_raw, local_quat)
    direction_f = _quat_rotate_rational(q_f, (Fraction(0), Fraction(0), Fraction(1)))
    best_f: Fraction | None = None
    for box in boxes:
        hit_f = _ray_box_distance_exact_from_fractions(pos_f, direction_f, box)
        if hit_f is not None and (best_f is None or hit_f < best_f):
            best_f = hit_f
    return best_f


def compute_sensor_values(
    sensors: list[dict[str, Any]],
    link_states: dict[str, dict[str, Any]],
    gravity: tuple[float, float, float],
    geometry: Sequence[dict[str, Any]] = (),
) -> dict[str, list[float]]:
    """Compute MJCF-compatible sensor readings from Gazebo link states."""

    def _frame_raw(
        spec: dict[str, Any],
    ) -> tuple[
        tuple[float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float, float],
    ]:
        link = spec["link"]
        if link is None:
            lpos = (0.0, 0.0, 0.0)
            lquat_raw = (1.0, 0.0, 0.0, 0.0)
            lquat = (1.0, 0.0, 0.0, 0.0)
            lvel = (0.0, 0.0, 0.0)
            lang = (0.0, 0.0, 0.0)
            lacc = (0.0, 0.0, 0.0)
            local_pos = tuple(spec.get("local_pos", (0.0, 0.0, 0.0)))
            local_quat = tuple(spec.get("local_quat", (1.0, 0.0, 0.0, 0.0)))
        else:
            st = link_states[link]
            lpos = tuple(st["pos"])
            lquat_raw = tuple(st["quat"])
            lquat = _normalize_quat_float(lquat_raw)
            lvel = tuple(st["linvel"])
            lang = tuple(st["angvel"])
            lacc = tuple(st["linacc"])
            local_pos = tuple(spec["local_pos"])
            local_quat = tuple(spec["local_quat"])
        return lpos, lquat_raw, lquat, lvel, lang, lacc, local_pos, local_quat

    def _frame_state(
        spec: dict[str, Any],
    ) -> tuple[
        tuple[
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float, float],
        ],
        tuple[
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float],
        ],
        tuple[float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]:
        raw = _frame_raw(spec)
        lpos, _lquat_raw, lquat, lvel, lang, lacc, local_pos, local_quat = raw
        off = quat_rotate(lquat, local_pos)
        pos = (lpos[0] + off[0], lpos[1] + off[1], lpos[2] + off[2])
        spec_lquat = _normalize_quat_float(local_quat)
        gquat_raw = quat_mul(lquat, spec_lquat)
        quat = _normalize_quat_float(gquat_raw)
        vel_off = _cross(lang, off)
        linvel = (lvel[0] + vel_off[0], lvel[1] + vel_off[1], lvel[2] + vel_off[2])
        aux = (off, spec_lquat, gquat_raw, vel_off)
        return raw, aux, pos, quat, linvel, lang, lacc

    def _frame_linvel_exact(
        lvel: tuple[float, float, float],
        lang: tuple[float, float, float],
        off_f: tuple[Fraction, Fraction, Fraction],
    ) -> tuple[Fraction, Fraction, Fraction]:
        vel_off_f = _cross_exact(_vec_to_fraction(lang), off_f)
        return (
            Fraction(lvel[0]) + vel_off_f[0],
            Fraction(lvel[1]) + vel_off_f[1],
            Fraction(lvel[2]) + vel_off_f[2],
        )

    def _frame_off_err(
        lquat_raw: tuple[float, float, float, float],
        local_pos: tuple[float, float, float],
        off: tuple[float, float, float],
    ) -> float:
        if not any(v != 0.0 for v in lquat_raw[1:]):
            return 0.0
        off_scale = max((abs(v) for v in (*local_pos, *off)), default=0.0)
        return _mul_up(64.0 * _FLOAT64_EPS, off_scale)

    def _frame_off_needs_exact(
        lquat_raw: tuple[float, float, float, float],
        lquat: tuple[float, float, float, float],
        local_pos: tuple[float, float, float],
        off: tuple[float, float, float],
    ) -> bool:
        if not _all_finite(lquat_raw, local_pos):
            return False
        if not _all_finite(off):
            return True
        if _quat_needs_exact(lquat_raw, lquat) or _has_subnormal(
            (*local_pos, *lquat_raw, *off)
        ):
            return True
        off_err = _frame_off_err(lquat_raw, local_pos, off)
        return not math.isfinite(off_err) or off_err > _POSE_ERR_TOL

    def _frame_quat_needs_exact(
        lquat_raw: tuple[float, float, float, float],
        lquat: tuple[float, float, float, float],
        local_quat: tuple[float, float, float, float],
        spec_lquat: tuple[float, float, float, float],
        gquat_raw: tuple[float, float, float, float],
        quat: tuple[float, float, float, float],
        *,
        check_cancel: bool = True,
    ) -> bool:
        if not _all_finite(lquat_raw, local_quat):
            return False
        if not _all_finite(lquat, spec_lquat, gquat_raw, quat):
            return True
        return (
            _quat_needs_exact(lquat_raw, lquat)
            or _quat_needs_exact(local_quat, spec_lquat)
            or _quat_needs_exact(gquat_raw, quat)
            or (check_cancel and _quat_mul_cancelled(lquat, spec_lquat, gquat_raw))
        )

    def _vec_sum_err(
        a: tuple[float, float, float], b: tuple[float, float, float]
    ) -> float:
        return max(abs(_two_sum_err(a[i], b[i])) for i in range(3))

    def _vec_sum_needs_exact(
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        res: tuple[float, float, float],
        a_err: float = 0.0,
        b_err: float = 0.0,
    ) -> bool:
        if (
            not _all_finite(a, b, res)
            or not (math.isfinite(a_err) and math.isfinite(b_err))
            or _has_subnormal((*a, *b, *res))
        ):
            return True
        sum_err = _vec_sum_err(a, b)
        total_err = _add_up(_add_up(a_err, b_err), sum_err)
        return not math.isfinite(total_err) or total_err > _POSE_ERR_TOL

    def _cross_err(
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        res: tuple[float, float, float],
        a_err: float = 0.0,
        b_err: float = 0.0,
    ) -> float | None:
        if not _all_finite(a, b, res) or _has_subnormal((*a, *b, *res)):
            return None
        if not (math.isfinite(a_err) and math.isfinite(b_err)):
            return None
        max_err = 0.0
        for j, k in ((1, 2), (2, 0), (0, 1)):
            p1 = a[j] * b[k]
            p2 = a[k] * b[j]
            if (
                not (math.isfinite(p1) and math.isfinite(p2))
                or _has_subnormal((p1, p2))
                or (p1 == 0.0 and a[j] != 0.0 and b[k] != 0.0)
                or (p2 == 0.0 and a[k] != 0.0 and b[j] != 0.0)
            ):
                return None
            t1 = _mul_up(2.0 * _FLOAT64_EPS, _add_up(abs(p1), abs(p2)))
            t2 = abs(_two_sum_err(p1, -p2))
            t3 = _mul_up(a_err, _add_up(abs(b[j]), abs(b[k])))
            t4 = _mul_up(b_err, _add_up(abs(a[j]), abs(a[k])))
            t5 = _mul_up(_mul_up(2.0, a_err), b_err)
            err = _add_up(_add_up(_add_up(t1, t2), _add_up(t3, t4)), t5)
            if not math.isfinite(err) or err > _POSE_ERR_TOL:
                return None
            max_err = max(max_err, err)
        return max_err

    def _cross_needs_exact(
        a: tuple[float, float, float],
        b: tuple[float, float, float],
        res: tuple[float, float, float],
        a_err: float = 0.0,
        b_err: float = 0.0,
    ) -> bool:
        return _cross_err(a, b, res, a_err=a_err, b_err=b_err) is None

    def _rot_needs_exact(
        has_rot: bool,
        vec: tuple[float, float, float],
        res: tuple[float, float, float],
        vec_err: float = 0.0,
    ) -> bool:
        if (
            not _all_finite(vec, res)
            or not math.isfinite(vec_err)
            or _has_subnormal((*vec, *res))
        ):
            return True
        rot_err = 0.0
        if has_rot:
            scale = max((abs(v) for v in (*vec, *res)), default=0.0)
            rot_err = _mul_up(64.0 * _FLOAT64_EPS, scale)
        total_err = _add_up(_mul_up(2.0, vec_err) if has_rot else vec_err, rot_err)
        return not math.isfinite(total_err) or total_err > _POSE_ERR_TOL

    def _format_exact_rangefinder_hit(
        best_f: Fraction | None, cutoff_f: float | None
    ) -> list[float]:
        if best_f is None:
            return [-1.0]
        if cutoff_f is not None and cutoff_f > 0.0 and best_f > Fraction(cutoff_f):
            return [cutoff_f]
        hit_val = _fraction_to_float(best_f)
        return [hit_val] if math.isfinite(hit_val) else [-1.0]

    def _frame_pos_needs_exact(
        raw: tuple[
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float, float],
        ],
        off: tuple[float, float, float],
        pos: tuple[float, float, float],
    ) -> bool:
        lpos, lquat_raw, lquat, _lvel, _lang, _lacc, local_pos, _local_quat = raw
        if not _all_finite(lpos, lquat_raw, local_pos):
            return False
        if _frame_off_needs_exact(lquat_raw, lquat, local_pos, off):
            return True
        off_err = _frame_off_err(lquat_raw, local_pos, off)
        return _vec_sum_needs_exact(lpos, off, pos, b_err=off_err)

    def _frame_pos_err(
        raw: tuple[
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float, float],
        ],
        off: tuple[float, float, float],
    ) -> float:
        lpos, lquat_raw, _lquat, _lvel, _lang, _lacc, local_pos, _local_quat = raw
        return _add_up(
            _frame_off_err(lquat_raw, local_pos, off), _vec_sum_err(lpos, off)
        )

    def _frame_linvel_needs_exact(
        raw: tuple[
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float, float],
        ],
        aux: tuple[
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float],
        ],
        linvel: tuple[float, float, float],
    ) -> bool:
        _lpos, lquat_raw, lquat, lvel, lang, _lacc, local_pos, _local_quat = raw
        off, _spec_lquat, _gquat_raw, vel_off = aux
        if not _all_finite(lvel, lang, lquat_raw, local_pos):
            return False
        if _frame_off_needs_exact(lquat_raw, lquat, local_pos, off):
            return True
        off_err = _frame_off_err(lquat_raw, local_pos, off)
        vel_off_err = _cross_err(lang, off, vel_off, b_err=off_err)
        if vel_off_err is None:
            return True
        return _vec_sum_needs_exact(lvel, vel_off, linvel, b_err=vel_off_err)

    def _frame_linvel_err(
        raw: tuple[
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float],
            tuple[float, float, float, float],
        ],
        aux: tuple[
            tuple[float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float, float],
            tuple[float, float, float],
        ],
    ) -> float:
        _lpos, lquat_raw, _lquat, lvel, lang, _lacc, local_pos, _local_quat = raw
        off, _spec_lquat, _gquat_raw, vel_off = aux
        off_err = _frame_off_err(lquat_raw, local_pos, off)
        vel_off_err = _cross_err(lang, off, vel_off, b_err=off_err)
        if vel_off_err is None:
            return math.inf
        return _add_up(vel_off_err, _vec_sum_err(lvel, vel_off))

    def _rangefinder_box_uncertain(
        origin: tuple[float, float, float],
        direction: tuple[float, float, float],
        box: dict[str, Any],
        o_err: float,
        dir_err: float,
        hit: float | None,
        best_hi: float | None,
    ) -> tuple[bool, float | None]:
        c_vals = _safe_vec(box.get("centre"), 3)
        s_vals = _safe_vec(box.get("size"), 3)
        if c_vals is None or s_vals is None or any(s < 0.0 for s in s_vals):
            return False, None
        half = (0.5 * s_vals[0], 0.5 * s_vals[1], 0.5 * s_vals[2])
        if any(2.0 * half[i] != s_vals[i] for i in range(3)) or _has_subnormal(
            (*c_vals, *s_vals, *half)
        ):
            return True, None
        dx, dy, dz = (
            origin[0] - c_vals[0],
            origin[1] - c_vals[1],
            origin[2] - c_vals[2],
        )
        dist_oc = math.hypot(dx, dy, dz)
        r_box = math.hypot(*half)
        radius = dist_oc + o_err + r_box
        if not math.isfinite(radius):
            return True, None
        bq_vals = _safe_vec(box.get("quat", _IDENTITY_QUAT), 4)
        radius_eps_mult = (
            144.0
            if (bq_vals is not None and any(v != 0.0 for v in bq_vals[1:]))
            else 16.0
        )
        pad = math.nextafter(
            2.0 * (o_err + radius * dir_err) + radius_eps_mult * _FLOAT64_EPS * radius,
            math.inf,
        )
        if not math.isfinite(pad) or pad <= 0.0:
            return True, None
        s_exp = tuple(2.0 * math.nextafter(half[i] + pad, math.inf) for i in range(3))
        if not all(math.isfinite(v) for v in s_exp):
            return True, None
        box_exp = {**box, "size": list(s_exp)}
        hit_exp = ray_box_distance(origin, direction, box_exp)
        if hit_exp is None:
            return (hit is not None), None
        if best_hi is not None and hit_exp > best_hi:
            return False, None
        if hit is None:
            return True, None
        h_shr = tuple(math.nextafter(half[i] - pad, -math.inf) for i in range(3))
        if any(v <= 0.0 or not math.isfinite(2.0 * v) for v in h_shr):
            return True, None
        box_shr = {**box, "size": [2.0 * v for v in h_shr]}
        hit_shr = ray_box_distance(origin, direction, box_shr)
        if hit_shr is None:
            return True, None
        if hit_exp == 0.0 and hit_shr == 0.0:
            return False, 0.0
        if hit_exp > 0.0 and hit_shr >= hit_exp and (hit_shr - hit_exp) <= 1e-10 * hit:
            return False, hit_shr
        return True, None

    primitives = geometry_primitives(list(geometry)) if geometry else []
    out: dict[str, list[float]] = {}
    for spec in sensors:
        raw, aux, pos, quat, linvel, angvel, linacc = _frame_state(spec)
        lpos, lquat_raw, lquat, lvel, lang, _lacc, local_pos, local_quat = raw
        off, spec_lquat, gquat_raw, _vel_off = aux
        has_rot = any(v != 0.0 for v in lquat_raw[1:]) or any(
            v != 0.0 for v in local_quat[1:]
        )
        stype = spec["type"]
        if stype == "velocimeter":
            rot = quat_rotate(quat_conj(quat), linvel)
            needs_exact = (
                not (_all_finite(linvel) and _all_finite(rot))
                or _frame_linvel_needs_exact(raw, aux, linvel)
                or _frame_quat_needs_exact(
                    lquat_raw, lquat, local_quat, spec_lquat, gquat_raw, quat
                )
            )
            if not needs_exact:
                linvel_err = (
                    _frame_linvel_err(raw, aux)
                    if _all_finite(lvel, lang, lquat_raw, local_pos)
                    else 0.0
                )
                needs_exact = _rot_needs_exact(has_rot, linvel, rot, vec_err=linvel_err)
            if needs_exact and _all_finite(
                lvel, lang, lquat_raw, local_pos, local_quat
            ):
                off_f = _frame_off_exact(lquat_raw, local_pos)
                linvel_f = _frame_linvel_exact(lvel, lang, off_f)
                q_f = _frame_quat_exact(lquat_raw, local_quat)
                out[spec["name"]] = _rotate_by_inv_quat_exact(q_f, linvel_f)
            else:
                out[spec["name"]] = list(rot)
        elif stype == "gyro":
            rot = quat_rotate(quat_conj(quat), angvel)
            if (
                not _all_finite(rot)
                or _frame_quat_needs_exact(
                    lquat_raw, lquat, local_quat, spec_lquat, gquat_raw, quat
                )
                or _rot_needs_exact(has_rot, angvel, rot)
            ) and _all_finite(angvel, lquat_raw, local_quat):
                q_f = _frame_quat_exact(lquat_raw, local_quat)
                out[spec["name"]] = _rotate_by_inv_quat_exact(
                    q_f, _vec_to_fraction(angvel)
                )
            else:
                out[spec["name"]] = list(rot)
        elif stype == "accelerometer":
            neg_gravity = (-gravity[0], -gravity[1], -gravity[2])
            raw_angacc = (
                link_states[spec["link"]].get("angacc")
                if spec["link"] is not None
                else None
            )
            langacc = tuple(raw_angacc) if raw_angacc is not None else (0.0, 0.0, 0.0)
            has_lever = any(v != 0.0 for v in local_pos)
            has_cent = has_lever and any(v != 0.0 for v in lang)
            has_tang = (
                has_lever and raw_angacc is not None and any(v != 0.0 for v in langacc)
            )
            acc_site = linacc
            acc_err = 0.0
            acc_needs_exact = False
            off_err = 0.0
            if has_cent or has_tang:
                if not _all_finite(lquat_raw, local_pos, lang, langacc) or (
                    _frame_off_needs_exact(lquat_raw, lquat, local_pos, off)
                ):
                    acc_needs_exact = True
                else:
                    off_err = _frame_off_err(lquat_raw, local_pos, off)
            if has_cent:
                cent = _cross(lang, _vel_off)
                acc_next = (
                    acc_site[0] + cent[0],
                    acc_site[1] + cent[1],
                    acc_site[2] + cent[2],
                )
                if not acc_needs_exact:
                    vr_err = _cross_err(lang, off, _vel_off, b_err=off_err)
                    cent_err = (
                        None
                        if vr_err is None
                        else _cross_err(lang, _vel_off, cent, b_err=vr_err)
                    )
                    if cent_err is None or _vec_sum_needs_exact(
                        acc_site, cent, acc_next, a_err=acc_err, b_err=cent_err
                    ):
                        acc_needs_exact = True
                    else:
                        acc_err = _add_up(
                            _add_up(acc_err, cent_err), _vec_sum_err(acc_site, cent)
                        )
                acc_site = acc_next
            if has_tang:
                tang = _cross(langacc, off)
                acc_next = (
                    acc_site[0] + tang[0],
                    acc_site[1] + tang[1],
                    acc_site[2] + tang[2],
                )
                if not acc_needs_exact:
                    tang_err = _cross_err(langacc, off, tang, b_err=off_err)
                    if tang_err is None or _vec_sum_needs_exact(
                        acc_site, tang, acc_next, a_err=acc_err, b_err=tang_err
                    ):
                        acc_needs_exact = True
                    else:
                        acc_err = _add_up(
                            _add_up(acc_err, tang_err), _vec_sum_err(acc_site, tang)
                        )
                acc_site = acc_next
            proper = (
                acc_site[0] - gravity[0],
                acc_site[1] - gravity[1],
                acc_site[2] - gravity[2],
            )
            rot = quat_rotate(quat_conj(quat), proper)
            needs_exact = (
                acc_needs_exact
                or not (
                    _all_finite(acc_site) and _all_finite(proper) and _all_finite(rot)
                )
                or _vec_sum_needs_exact(acc_site, neg_gravity, proper, a_err=acc_err)
                or _frame_quat_needs_exact(
                    lquat_raw, lquat, local_quat, spec_lquat, gquat_raw, quat
                )
            )
            if not needs_exact:
                proper_err = (
                    _add_up(acc_err, _vec_sum_err(acc_site, neg_gravity))
                    if _all_finite(acc_site, gravity, proper)
                    else 0.0
                )
                needs_exact = _rot_needs_exact(has_rot, proper, rot, vec_err=proper_err)
            if (
                needs_exact
                and _all_finite(linacc, gravity, lquat_raw, local_quat)
                and (
                    not (has_cent or has_tang) or _all_finite(local_pos, lang, langacc)
                )
            ):
                acc_f = _vec_to_fraction(linacc)
                if has_cent or has_tang:
                    off_f = _frame_off_exact(lquat_raw, local_pos)
                    if has_cent:
                        lang_f = _vec_to_fraction(lang)
                        cent_f = _cross_exact(lang_f, _cross_exact(lang_f, off_f))
                        acc_f = (
                            acc_f[0] + cent_f[0],
                            acc_f[1] + cent_f[1],
                            acc_f[2] + cent_f[2],
                        )
                    if has_tang:
                        tang_f = _cross_exact(_vec_to_fraction(langacc), off_f)
                        acc_f = (
                            acc_f[0] + tang_f[0],
                            acc_f[1] + tang_f[1],
                            acc_f[2] + tang_f[2],
                        )
                proper_f = (
                    acc_f[0] - Fraction(gravity[0]),
                    acc_f[1] - Fraction(gravity[1]),
                    acc_f[2] - Fraction(gravity[2]),
                )
                q_f = _frame_quat_exact(lquat_raw, local_quat)
                out[spec["name"]] = _rotate_by_inv_quat_exact(q_f, proper_f)
            else:
                out[spec["name"]] = list(rot)
        elif stype == "framequat":
            ref = spec.get("ref")
            if ref is not None:
                rraw, raux, _, rquat, _, _, _ = _frame_state(ref)
                _, rlquat_raw, rlquat, _, _, _, _, rlocal_quat = rraw
                _, rspec_lquat, rgquat_raw, _ = raux
                inv_rquat = quat_conj(rquat)
                rel_raw = quat_mul(inv_rquat, quat)
                rel_norm = _normalize_quat_float(rel_raw)
                if (
                    not _all_finite(quat, rquat, rel_raw, rel_norm)
                    or _frame_quat_needs_exact(
                        lquat_raw, lquat, local_quat, spec_lquat, gquat_raw, quat
                    )
                    or _frame_quat_needs_exact(
                        rlquat_raw, rlquat, rlocal_quat, rspec_lquat, rgquat_raw, rquat
                    )
                    or _quat_needs_exact(rel_raw, rel_norm)
                    or _quat_mul_cancelled(inv_rquat, quat, rel_raw)
                ) and _all_finite(lquat_raw, local_quat, rlquat_raw, rlocal_quat):
                    q_f = _frame_quat_exact(lquat_raw, local_quat)
                    rq_f = _frame_quat_exact(rlquat_raw, rlocal_quat)
                    inv_rq_f = (rq_f[0], -rq_f[1], -rq_f[2], -rq_f[3])
                    out[spec["name"]] = _normalize_quat_exact(
                        _quat_mul_exact(inv_rq_f, q_f)
                    )
                else:
                    out[spec["name"]] = list(rel_norm)
            elif (
                not _all_finite(quat)
                or _frame_quat_needs_exact(
                    lquat_raw, lquat, local_quat, spec_lquat, gquat_raw, quat
                )
            ) and _all_finite(lquat_raw, local_quat):
                q_f = _frame_quat_exact(lquat_raw, local_quat)
                out[spec["name"]] = _normalize_quat_exact(q_f)
            else:
                out[spec["name"]] = [quat[0], quat[1], quat[2], quat[3]]
        elif stype == "framepos":
            ref = spec.get("ref")
            if ref is not None:
                rraw, raux, rpos, rquat, _, _, _ = _frame_state(ref)
                rlpos, rlquat_raw, rlquat, _, _, _, rlocal_pos, rlocal_quat = rraw
                roff, rspec_lquat, rgquat_raw, _ = raux
                has_rrot = any(v != 0.0 for v in rlquat_raw[1:]) or any(
                    v != 0.0 for v in rlocal_quat[1:]
                )
                neg_rpos = (-rpos[0], -rpos[1], -rpos[2])
                diff = (pos[0] - rpos[0], pos[1] - rpos[1], pos[2] - rpos[2])
                rot = quat_rotate(quat_conj(rquat), diff)
                needs_exact = (
                    not _all_finite(pos, rpos, diff, rot)
                    or _frame_pos_needs_exact(raw, off, pos)
                    or _frame_pos_needs_exact(rraw, roff, rpos)
                    or _frame_quat_needs_exact(
                        rlquat_raw, rlquat, rlocal_quat, rspec_lquat, rgquat_raw, rquat
                    )
                )
                if not needs_exact:
                    if _all_finite(
                        lpos,
                        lquat_raw,
                        local_pos,
                        rlpos,
                        rlquat_raw,
                        rlocal_pos,
                    ):
                        pos_err = _frame_pos_err(raw, off)
                        rpos_err = _frame_pos_err(rraw, roff)
                    else:
                        pos_err = 0.0
                        rpos_err = 0.0
                    diff_err = _add_up(
                        _add_up(pos_err, rpos_err), _vec_sum_err(pos, neg_rpos)
                    )
                    needs_exact = _vec_sum_needs_exact(
                        pos, neg_rpos, diff, a_err=pos_err, b_err=rpos_err
                    ) or _rot_needs_exact(has_rrot, diff, rot, vec_err=diff_err)
                if needs_exact and _all_finite(
                    lpos,
                    lquat_raw,
                    local_pos,
                    rlpos,
                    rlquat_raw,
                    rlocal_pos,
                    rlocal_quat,
                ):
                    pos_f = _frame_pos_exact(
                        lpos, _frame_off_exact(lquat_raw, local_pos)
                    )
                    rpos_f = _frame_pos_exact(
                        rlpos, _frame_off_exact(rlquat_raw, rlocal_pos)
                    )
                    diff_f = (
                        pos_f[0] - rpos_f[0],
                        pos_f[1] - rpos_f[1],
                        pos_f[2] - rpos_f[2],
                    )
                    rq_f = _frame_quat_exact(rlquat_raw, rlocal_quat)
                    out[spec["name"]] = _rotate_by_inv_quat_exact(rq_f, diff_f)
                else:
                    out[spec["name"]] = list(rot)
            elif (
                not _all_finite(pos) or _frame_pos_needs_exact(raw, off, pos)
            ) and _all_finite(lpos, lquat_raw, local_pos):
                pos_f = _frame_pos_exact(lpos, _frame_off_exact(lquat_raw, local_pos))
                out[spec["name"]] = [_fraction_to_float(v) for v in pos_f]
            else:
                out[spec["name"]] = [pos[0], pos[1], pos[2]]
        elif stype in ("framexaxis", "frameyaxis", "framezaxis"):
            local_axis = (
                (1.0, 0.0, 0.0)
                if stype == "framexaxis"
                else (0.0, 1.0, 0.0)
                if stype == "frameyaxis"
                else (0.0, 0.0, 1.0)
            )
            ref = spec.get("ref")
            if ref is not None:
                rraw, raux, _, rquat, _, _, _ = _frame_state(ref)
                _, rlquat_raw, rlquat, _, _, _, _, rlocal_quat = rraw
                _, rspec_lquat, rgquat_raw, _ = raux
                has_rrot = any(v != 0.0 for v in rlquat_raw[1:]) or any(
                    v != 0.0 for v in rlocal_quat[1:]
                )
                inv_rquat = quat_conj(rquat)
                rel_raw = quat_mul(inv_rquat, quat)
                rel_quat = _normalize_quat_float(rel_raw)
                axis = quat_rotate(rel_quat, local_axis)
                if (
                    not _all_finite(quat, rquat, rel_raw, rel_quat, axis)
                    or _frame_quat_needs_exact(
                        lquat_raw, lquat, local_quat, spec_lquat, gquat_raw, quat
                    )
                    or _frame_quat_needs_exact(
                        rlquat_raw, rlquat, rlocal_quat, rspec_lquat, rgquat_raw, rquat
                    )
                    or _quat_needs_exact(rel_raw, rel_quat)
                    or _quat_mul_cancelled(inv_rquat, quat, rel_raw)
                    or _rot_needs_exact(has_rot or has_rrot, local_axis, axis)
                ) and _all_finite(lquat_raw, local_quat, rlquat_raw, rlocal_quat):
                    q_f = _frame_quat_exact(lquat_raw, local_quat)
                    rq_f = _frame_quat_exact(rlquat_raw, rlocal_quat)
                    inv_rq_f = (rq_f[0], -rq_f[1], -rq_f[2], -rq_f[3])
                    rel_f = _quat_mul_exact(inv_rq_f, q_f)
                    axis_f = _vec_to_fraction(local_axis)
                    rot_f = (
                        _quat_rotate_rational(rel_f, axis_f)
                        if any(v != 0 for v in rel_f)
                        else axis_f
                    )
                    out[spec["name"]] = [_fraction_to_float(v) for v in rot_f]
                else:
                    out[spec["name"]] = list(axis)
            else:
                axis = quat_rotate(quat, local_axis)
                if (
                    not _all_finite(axis)
                    or _frame_quat_needs_exact(
                        lquat_raw, lquat, local_quat, spec_lquat, gquat_raw, quat
                    )
                    or _rot_needs_exact(has_rot, local_axis, axis)
                ) and _all_finite(lquat_raw, local_quat):
                    q_f = _frame_quat_exact(lquat_raw, local_quat)
                    axis_f = _vec_to_fraction(local_axis)
                    rot_f = (
                        _quat_rotate_rational(q_f, axis_f)
                        if any(v != 0 for v in q_f)
                        else axis_f
                    )
                    out[spec["name"]] = [_fraction_to_float(v) for v in rot_f]
                else:
                    out[spec["name"]] = list(axis)
        elif stype == "framelinvel":
            ref = spec.get("ref")
            if ref is not None:
                rraw, raux, rpos, rquat, rlinvel, rangvel, _ = _frame_state(ref)
                rlpos, rlquat_raw, rlquat, rlvel, rlang, _, rlocal_pos, rlocal_quat = (
                    rraw
                )
                roff, rspec_lquat, rgquat_raw, _ = raux
                has_rrot = any(v != 0.0 for v in rlquat_raw[1:]) or any(
                    v != 0.0 for v in rlocal_quat[1:]
                )
                neg_rpos = (-rpos[0], -rpos[1], -rpos[2])
                rvec = (pos[0] - rpos[0], pos[1] - rpos[1], pos[2] - rpos[2])
                cor = _cross(rvec, rangvel)
                neg_rlinvel = (-rlinvel[0], -rlinvel[1], -rlinvel[2])
                lv_diff = (
                    linvel[0] - rlinvel[0],
                    linvel[1] - rlinvel[1],
                    linvel[2] - rlinvel[2],
                )
                rel_linvel = (
                    lv_diff[0] + cor[0],
                    lv_diff[1] + cor[1],
                    lv_diff[2] + cor[2],
                )
                rot = quat_rotate(quat_conj(rquat), rel_linvel)
                needs_exact = (
                    not _all_finite(
                        pos, rpos, linvel, rlinvel, rvec, cor, lv_diff, rel_linvel, rot
                    )
                    or _frame_pos_needs_exact(raw, off, pos)
                    or _frame_pos_needs_exact(rraw, roff, rpos)
                    or _frame_linvel_needs_exact(raw, aux, linvel)
                    or _frame_linvel_needs_exact(rraw, raux, rlinvel)
                    or _frame_quat_needs_exact(
                        rlquat_raw, rlquat, rlocal_quat, rspec_lquat, rgquat_raw, rquat
                    )
                    or _vec_sum_needs_exact(pos, neg_rpos, rvec)
                )
                if not needs_exact:
                    all_src_finite = _all_finite(
                        lpos,
                        lquat_raw,
                        lvel,
                        lang,
                        local_pos,
                        rlpos,
                        rlquat_raw,
                        rlvel,
                        rlang,
                        rlocal_pos,
                    )
                    if all_src_finite:
                        pos_err = _frame_pos_err(raw, off)
                        rpos_err = _frame_pos_err(rraw, roff)
                        linvel_err = _frame_linvel_err(raw, aux)
                        rlinvel_err = _frame_linvel_err(rraw, raux)
                    else:
                        pos_err = 0.0
                        rpos_err = 0.0
                        linvel_err = 0.0
                        rlinvel_err = 0.0
                    rvec_err = _add_up(
                        _add_up(pos_err, rpos_err), _vec_sum_err(pos, neg_rpos)
                    )
                    cor_err = _cross_err(rvec, rangvel, cor, a_err=rvec_err)
                    if cor_err is None:
                        needs_exact = True
                    else:
                        lv_diff_err = _add_up(
                            _add_up(linvel_err, rlinvel_err),
                            _vec_sum_err(linvel, neg_rlinvel),
                        )
                        rel_err = _add_up(
                            _add_up(lv_diff_err, cor_err),
                            _vec_sum_err(lv_diff, cor),
                        )
                        needs_exact = (
                            _vec_sum_needs_exact(
                                linvel,
                                neg_rlinvel,
                                lv_diff,
                                a_err=linvel_err,
                                b_err=rlinvel_err,
                            )
                            or _vec_sum_needs_exact(
                                lv_diff,
                                cor,
                                rel_linvel,
                                a_err=lv_diff_err,
                                b_err=cor_err,
                            )
                            or _rot_needs_exact(
                                has_rrot, rel_linvel, rot, vec_err=rel_err
                            )
                        )
                if needs_exact and _all_finite(
                    lpos,
                    lquat_raw,
                    lvel,
                    lang,
                    local_pos,
                    rlpos,
                    rlquat_raw,
                    rlvel,
                    rlang,
                    rlocal_pos,
                    rlocal_quat,
                ):
                    off_f = _frame_off_exact(lquat_raw, local_pos)
                    roff_f = _frame_off_exact(rlquat_raw, rlocal_pos)
                    pos_f = _frame_pos_exact(lpos, off_f)
                    rpos_f = _frame_pos_exact(rlpos, roff_f)
                    linvel_f = _frame_linvel_exact(lvel, lang, off_f)
                    rlinvel_f = _frame_linvel_exact(rlvel, rlang, roff_f)
                    rvec_f = (
                        pos_f[0] - rpos_f[0],
                        pos_f[1] - rpos_f[1],
                        pos_f[2] - rpos_f[2],
                    )
                    cor_f = _cross_exact(rvec_f, _vec_to_fraction(rangvel))
                    rel_f = (
                        linvel_f[0] - rlinvel_f[0] + cor_f[0],
                        linvel_f[1] - rlinvel_f[1] + cor_f[1],
                        linvel_f[2] - rlinvel_f[2] + cor_f[2],
                    )
                    rq_f = _frame_quat_exact(rlquat_raw, rlocal_quat)
                    out[spec["name"]] = _rotate_by_inv_quat_exact(rq_f, rel_f)
                else:
                    out[spec["name"]] = list(rot)
            elif (
                not _all_finite(linvel) or _frame_linvel_needs_exact(raw, aux, linvel)
            ) and _all_finite(lvel, lang, lquat_raw, local_pos):
                off_f = _frame_off_exact(lquat_raw, local_pos)
                linvel_f = _frame_linvel_exact(lvel, lang, off_f)
                out[spec["name"]] = [_fraction_to_float(v) for v in linvel_f]
            else:
                out[spec["name"]] = [linvel[0], linvel[1], linvel[2]]
        elif stype == "frameangvel":
            ref = spec.get("ref")
            if ref is not None:
                rraw, raux, _, rquat, _, rangvel, _ = _frame_state(ref)
                _, rlquat_raw, rlquat, _, _, _, _, rlocal_quat = rraw
                _, rspec_lquat, rgquat_raw, _ = raux
                has_rrot = any(v != 0.0 for v in rlquat_raw[1:]) or any(
                    v != 0.0 for v in rlocal_quat[1:]
                )
                neg_rangvel = (-rangvel[0], -rangvel[1], -rangvel[2])
                rel_angvel = (
                    angvel[0] - rangvel[0],
                    angvel[1] - rangvel[1],
                    angvel[2] - rangvel[2],
                )
                rot = quat_rotate(quat_conj(rquat), rel_angvel)
                needs_exact = (
                    not (_all_finite(rel_angvel) and _all_finite(rot))
                    or _frame_quat_needs_exact(
                        rlquat_raw, rlquat, rlocal_quat, rspec_lquat, rgquat_raw, rquat
                    )
                    or _vec_sum_needs_exact(angvel, neg_rangvel, rel_angvel)
                )
                if not needs_exact:
                    rel_angvel_err = (
                        _vec_sum_err(angvel, neg_rangvel)
                        if _all_finite(angvel, rangvel, rel_angvel)
                        else 0.0
                    )
                    needs_exact = _rot_needs_exact(
                        has_rrot, rel_angvel, rot, vec_err=rel_angvel_err
                    )
                if needs_exact and _all_finite(
                    angvel, rangvel, rlquat_raw, rlocal_quat
                ):
                    rel_f = (
                        Fraction(angvel[0]) - Fraction(rangvel[0]),
                        Fraction(angvel[1]) - Fraction(rangvel[1]),
                        Fraction(angvel[2]) - Fraction(rangvel[2]),
                    )
                    rq_f = _frame_quat_exact(rlquat_raw, rlocal_quat)
                    out[spec["name"]] = _rotate_by_inv_quat_exact(rq_f, rel_f)
                else:
                    out[spec["name"]] = list(rot)
            else:
                out[spec["name"]] = [angvel[0], angvel[1], angvel[2]]
        elif stype == "rangefinder":
            cutoff = spec.get("cutoff")
            if cutoff is not None:
                cutoff_f = _safe_float(cutoff) if type(cutoff) in (int, float) else None
                if cutoff_f is None:
                    raise ValueError(
                        f"Rangefinder sensor {spec['name']!r} requires finite numeric "
                        f"cutoff, got {_safe_repr(cutoff)}."
                    )
            else:
                cutoff_f = None
            if (
                not _all_finite(pos)
                or _frame_pos_needs_exact(raw, off, pos)
                # dir_err = 256 * eps already bounds unit-scale quat_mul rounding,
                # so keep non-grazing/best_hi-skipped rays on the float fast path.
                or _frame_quat_needs_exact(
                    lquat_raw,
                    lquat,
                    local_quat,
                    spec_lquat,
                    gquat_raw,
                    quat,
                    check_cancel=False,
                )
            ) and _all_finite(lpos, lquat_raw, local_pos, local_quat):
                best_f = _eval_exact_rangefinder(
                    lpos, lquat_raw, local_pos, local_quat, primitives
                )
                out[spec["name"]] = _format_exact_rangefinder_hit(best_f, cutoff_f)
            else:
                direction = quat_rotate(quat, (0.0, 0.0, 1.0))
                if (
                    not _all_finite(direction) or _has_subnormal(direction)
                ) and _all_finite(lpos, lquat_raw, local_pos, local_quat):
                    best_f = _eval_exact_rangefinder(
                        lpos, lquat_raw, local_pos, local_quat, primitives
                    )
                    out[spec["name"]] = _format_exact_rangefinder_hit(best_f, cutoff_f)
                    continue
                sum_err = _vec_sum_err(lpos, off) if _all_finite(lpos, off) else 0.0
                o_err = (
                    _mul_up(
                        2.0,
                        _add_up(_frame_off_err(lquat_raw, local_pos, off), sum_err),
                    )
                    if _all_finite(lpos, lquat_raw, local_pos, off)
                    else 0.0
                )
                dir_err = 256.0 * _FLOAT64_EPS if has_rot else 0.0
                check_ray_err = (o_err > 0.0 or dir_err > 0.0) and _all_finite(
                    lpos, lquat_raw, local_pos, local_quat
                )
                best: float | None = None
                best_hi: float | None = None
                exact_candidates: list[dict[str, Any]] = []
                for box in primitives:
                    hit = ray_box_distance(pos, direction, box)
                    if check_ray_err:
                        uncertain, hit_hi = _rangefinder_box_uncertain(
                            pos, direction, box, o_err, dir_err, hit, best_hi
                        )
                        if uncertain:
                            exact_candidates.append(box)
                            continue
                        if hit is not None and hit_hi is not None:
                            if best is None or hit < best:
                                best = hit
                            if best_hi is None or hit_hi < best_hi:
                                best_hi = hit_hi
                        continue
                    if hit is not None:
                        if best is None or hit < best:
                            best = hit
                        if best_hi is None or hit < best_hi:
                            best_hi = hit
                    elif (
                        cutoff_f is not None
                        and cutoff_f > 0.0
                        and _ray_box_might_overflow(pos, direction, box)
                    ):
                        exact_candidates.append(box)
                if exact_candidates and _all_finite(
                    lpos, lquat_raw, local_pos, local_quat
                ):
                    best_f = _eval_exact_rangefinder(
                        lpos, lquat_raw, local_pos, local_quat, exact_candidates
                    )
                    if best_f is not None:
                        cand_val = _format_exact_rangefinder_hit(best_f, cutoff_f)[0]
                        if cand_val >= 0.0 and (best is None or cand_val < best):
                            best = cand_val
                if best is None:
                    out[spec["name"]] = [-1.0]
                elif cutoff_f is not None and cutoff_f > 0.0 and best > cutoff_f:
                    out[spec["name"]] = [cutoff_f]
                else:
                    out[spec["name"]] = [float(best)]
    return out


_CONTACT_TOL = 1e-6
_POSE_NEEDS_EXACT = object()
_BOX_EDGES = tuple(
    (idx, idx ^ (1 << bit))
    for idx in range(8)
    for bit in range(3)
    if (idx & (1 << bit)) == 0
)


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


_FLOAT64_EPS = math.ldexp(1.0, -52)


def _quat_needs_exact(
    q_raw: tuple[float, float, float, float],
    q_norm: tuple[float, float, float, float],
) -> bool:
    """Return True when float quaternion normalization collapsed a component or produced subnormals."""
    return any(a != 0.0 and b == 0.0 for a, b in zip(q_raw, q_norm)) or _has_subnormal(
        (*q_raw, *q_norm)
    )


def _sat_needs_exact(pen: float, tol_f: float, err_bound: float) -> bool:
    """Return True when float SAT rounding/cancellation can affect contact or depth."""
    if err_bound <= 0.0:
        return False
    if abs(pen + tol_f) <= err_bound:
        return True
    if pen < -err_bound:
        return False
    if pen <= err_bound:
        return True
    return err_bound > 1e-10 * pen


def _is_relative_upright_exact(
    qa: tuple[float, float, float, float],
    qb: tuple[float, float, float, float],
) -> bool:
    """Return True iff ``conj(qa) * qb`` maps a box axis strictly onto ``(0, 0, +-1)``.

    Requires nonzero finite quaternions (callers sanitize all-zero quaternions to identity).
    """
    aw, ax, ay, az = (Fraction(v) for v in qa)
    bw, bx, by, bz = (Fraction(v) for v in qb)
    # q_rel = conj(qa) * qb; uniform positive/negative scaling leaves these checks invariant.
    w = aw * bw + ax * bx + ay * by + az * bz
    x = aw * bx - ax * bw - ay * bz + az * by
    y = aw * by + ax * bz - ay * bw - az * bx
    z = aw * bz - ax * by + ay * bx - az * bw
    return (
        (x == 0 and y == 0)
        or (w == 0 and z == 0)
        or (w == y and x == -z)
        or (w == -y and x == z)
        or (w == x and y == z)
        or (w == -x and y == -z)
    )


def _obb_box_contact_depth_from_fractions(
    c_f: tuple[Fraction, Fraction, Fraction],
    ha_f: tuple[Fraction, Fraction, Fraction],
    qa_f: tuple[Fraction, Fraction, Fraction, Fraction],
    box: dict[str, Any],
    tol: float,
) -> float | None:
    """Exact rational 15-axis SAT using precomputed Fraction pose and half-extents."""
    parsed = _box_fractions(box)
    if parsed is None:
        return None
    cf, sf, qf_exact = parsed
    bc_f = (Fraction(cf[0]), Fraction(cf[1]), Fraction(cf[2]))
    hb_f = (Fraction(sf[0]) / 2, Fraction(sf[1]) / 2, Fraction(sf[2]) / 2)
    qb_f = (
        Fraction(qf_exact[0]),
        Fraction(qf_exact[1]),
        Fraction(qf_exact[2]),
        Fraction(qf_exact[3]),
    )
    return _obb_box_sat_exact(c_f, ha_f, qa_f, bc_f, hb_f, qb_f, tol)


def _obb_box_sat_exact(
    c_f: tuple[Fraction, Fraction, Fraction],
    ha_f: tuple[Fraction, Fraction, Fraction],
    qa_f: tuple[Fraction, Fraction, Fraction, Fraction],
    bc_f: tuple[Fraction, Fraction, Fraction],
    hb_f: tuple[Fraction, Fraction, Fraction],
    qb_f: tuple[Fraction, Fraction, Fraction, Fraction],
    tol: float,
) -> float | None:
    from livingproof_sim_gazebo.realization import _quat_rotate_rational

    basis = (
        (Fraction(1), Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(0), Fraction(1)),
    )
    ident = (Fraction(1), Fraction(0), Fraction(0), Fraction(0))
    axes_a = (
        basis if qa_f == ident else tuple(_quat_rotate_rational(qa_f, e) for e in basis)
    )
    axes_b = (
        basis if qb_f == ident else tuple(_quat_rotate_rational(qb_f, e) for e in basis)
    )
    delta_f = (bc_f[0] - c_f[0], bc_f[1] - c_f[1], bc_f[2] - c_f[2])
    candidates: list[tuple[Fraction, Fraction, Fraction]] = [*axes_a, *axes_b]
    for ua in axes_a:
        for ub in axes_b:
            cross = _cross_exact(ua, ub)
            if cross != (Fraction(0), Fraction(0), Fraction(0)):
                candidates.append(cross)
    tol_f = Fraction(tol)
    best_pen = math.inf
    for axis in candidates:
        axis_norm_sq = _dot_exact(axis, axis)
        ra = sum(ha_f[i] * abs(_dot_exact(axes_a[i], axis)) for i in range(3))
        rb = sum(hb_f[i] * abs(_dot_exact(axes_b[i], axis)) for i in range(3))
        num = abs(_dot_exact(delta_f, axis)) - (ra + rb)
        if num > 0:
            if tol_f < 0 or num * num > tol_f * tol_f * axis_norm_sq:
                return None
            best_pen = 0.0
            continue
        if tol_f < 0 and num * num < tol_f * tol_f * axis_norm_sq:
            return None
        if best_pen == 0.0:
            continue
        max_c = max(abs(axis[0]), abs(axis[1]), abs(axis[2]))
        axis_s = (axis[0] / max_c, axis[1] / max_c, axis[2] / max_c)
        denom_s = math.sqrt(float(_dot_exact(axis_s, axis_s)))
        try:
            pen = float((-num / max_c) / Fraction(denom_s))
        except OverflowError:
            pen = math.inf
        best_pen = min(best_pen, pen)
    return max(0.0, best_pen)


def _obb_box_contact_depth_exact(
    centre: tuple[float, float, float],
    half_a: tuple[float, float, float],
    quat_a: tuple[float, float, float, float],
    box_centre: tuple[float, float, float],
    box_size: tuple[float, float, float],
    quat_b: tuple[float, float, float, float],
    tol: float,
) -> float | None:
    """Exact rational 15-axis SAT fallback when float intermediates overflow.

    Callers must pass non-zero quaternions (guaranteed by _obb_box_contact_depth).
    """
    c_f = (Fraction(centre[0]), Fraction(centre[1]), Fraction(centre[2]))
    ha_f = (Fraction(half_a[0]), Fraction(half_a[1]), Fraction(half_a[2]))
    bc_f = (Fraction(box_centre[0]), Fraction(box_centre[1]), Fraction(box_centre[2]))
    hb_f = (
        Fraction(box_size[0]) / 2,
        Fraction(box_size[1]) / 2,
        Fraction(box_size[2]) / 2,
    )
    qa_f = (
        Fraction(quat_a[0]),
        Fraction(quat_a[1]),
        Fraction(quat_a[2]),
        Fraction(quat_a[3]),
    )
    qb_f = (
        Fraction(quat_b[0]),
        Fraction(quat_b[1]),
        Fraction(quat_b[2]),
        Fraction(quat_b[3]),
    )
    return _obb_box_sat_exact(c_f, ha_f, qa_f, bc_f, hb_f, qb_f, tol)


def _obb_box_contact_depth(
    centre: tuple[float, float, float],
    half_a: tuple[float, float, float],
    quat_a: tuple[float, float, float, float],
    box: dict[str, Any],
    tol: float = _CONTACT_TOL,
    *,
    _pose_err: float = 0.0,
    _defer_exact: bool = False,
) -> float | None | object:
    """15-axis Separating Axis Theorem contact depth for two oriented boxes.

    Per-axis tolerance ``tol`` yields exact overlap detection for ``depth > 0``
    and a conservative ``<= sqrt(3) * tol`` near-touch band in 3D corners.
    """
    bc_raw = box["centre"]
    bsize_raw = box["size"]
    quat_b_raw = box.get("quat", (1.0, 0.0, 0.0, 0.0))
    c_vals = _safe_vec(centre, 3)
    ha_vals = _safe_vec(half_a, 3)
    qa_vals = _safe_vec(quat_a, 4)
    bc_vals = _safe_vec(bc_raw, 3)
    bs_vals = _safe_vec(bsize_raw, 3)
    qb_vals = _safe_vec(quat_b_raw, 4)
    tol_f = _safe_float(tol)
    if (
        tol_f is None
        or c_vals is None
        or ha_vals is None
        or qa_vals is None
        or bc_vals is None
        or bs_vals is None
        or qb_vals is None
    ):
        return None
    cf: tuple[float, float, float] = c_vals  # type: ignore[assignment]
    haf: tuple[float, float, float] = ha_vals  # type: ignore[assignment]
    bcf: tuple[float, float, float] = bc_vals  # type: ignore[assignment]
    bsf: tuple[float, float, float] = bs_vals  # type: ignore[assignment]
    qaf_raw: tuple[float, float, float, float] = qa_vals  # type: ignore[assignment]
    qbf_raw: tuple[float, float, float, float] = qb_vals  # type: ignore[assignment]
    qaf_exact = qaf_raw if any(qaf_raw) else (1.0, 0.0, 0.0, 0.0)
    qbf_exact = qbf_raw if any(qbf_raw) else (1.0, 0.0, 0.0, 0.0)
    if any(s < 0.0 for s in (*haf, *bsf)):
        return None

    def _exact_or_defer() -> float | None | object:
        if _defer_exact:
            return _POSE_NEEDS_EXACT
        return _obb_box_contact_depth_exact(
            cf, haf, qaf_exact, bcf, bsf, qbf_exact, tol_f
        )

    if not math.isfinite(_pose_err) or _pose_err < 0.0:
        return _exact_or_defer()
    qaf = _normalize_quat_float(qaf_raw)
    qbf = _normalize_quat_float(qbf_raw)
    half_b = (0.5 * bsf[0], 0.5 * bsf[1], 0.5 * bsf[2])
    delta = (bcf[0] - cf[0], bcf[1] - cf[1], bcf[2] - cf[2])
    if (
        _quat_needs_exact(qaf_raw, qaf)
        or _quat_needs_exact(qbf_raw, qbf)
        or _has_subnormal(
            (
                *cf,
                *haf,
                *bcf,
                *bsf,
                *qaf_raw,
                *qbf_raw,
                *qaf,
                *qbf,
                *delta,
                *half_b,
                tol_f,
            )
        )
        or not all(math.isfinite(v) for v in (*delta, *half_b))
        or max(abs(v) for v in (*cf, *haf, *bcf, *bsf, tol_f)) > 1e6
        or any(2.0 * half_b[i] != bsf[i] for i in range(3))
    ):
        return _exact_or_defer()
    coord_err = max(abs(_two_sum_err(bcf[i], -cf[i])) for i in range(3)) + _pose_err
    if not math.isfinite(coord_err):
        return _exact_or_defer()
    axes_a = (
        quat_rotate(qaf, (1.0, 0.0, 0.0)),
        quat_rotate(qaf, (0.0, 1.0, 0.0)),
        quat_rotate(qaf, (0.0, 0.0, 1.0)),
    )
    axes_b = (
        quat_rotate(qbf, (1.0, 0.0, 0.0)),
        quat_rotate(qbf, (0.0, 1.0, 0.0)),
        quat_rotate(qbf, (0.0, 0.0, 1.0)),
    )
    candidates: list[tuple[tuple[float, float, float], float]] = [
        (axis, 0.0) for axis in (*axes_a, *axes_b)
    ]
    tiny_cross_norm = 0.0
    for ua in axes_a:
        for ub in axes_b:
            cross = _cross(ua, ub)
            max_c = max(abs(cross[0]), abs(cross[1]), abs(cross[2]))
            if max_c > 0.0:
                cs = (cross[0] / max_c, cross[1] / max_c, cross[2] / max_c)
                norm_s = math.sqrt(_dot(cs, cs))
                norm = max_c * norm_s
                if norm > 1e-9:
                    candidates.append(
                        (
                            (cs[0] / norm_s, cs[1] / norm_s, cs[2] / norm_s),
                            min(4.0, 96.0 * _FLOAT64_EPS / norm),
                        )
                    )
                elif norm > tiny_cross_norm:
                    tiny_cross_norm = norm
    best_gap: float | None = None
    geom_scale = max(abs(v) for v in (*delta, *haf, *half_b))
    max_axis_err = 0.0
    for axis, dir_err_fac in candidates:
        ra = sum(haf[i] * abs(_dot(axes_a[i], axis)) for i in range(3))
        rb = sum(half_b[i] * abs(_dot(axes_b[i], axis)) for i in range(3))
        dot_delta = abs(_dot(delta, axis))
        gap = dot_delta - (ra + rb)
        if not math.isfinite(gap):
            return _exact_or_defer()
        axis_scale = max(ra, rb, dot_delta, geom_scale)
        axis_err = 6.0 * coord_err + (64.0 * _FLOAT64_EPS + dir_err_fac) * axis_scale
        if not math.isfinite(axis_err):
            return _exact_or_defer()
        max_axis_err = max(max_axis_err, axis_err)
        if gap > tol_f:
            if abs(-gap + tol_f) <= axis_err:
                return _exact_or_defer()
            return None
        if best_gap is None or gap > best_gap:
            best_gap = gap
    assert best_gap is not None
    if _sat_needs_exact(-best_gap, tol_f, max_axis_err):
        return _exact_or_defer()
    if tiny_cross_norm > 0.0:
        cross_err = 12.0 * geom_scale * tiny_cross_norm
        if (
            tol_f < 0.0
            or geom_scale < 1e-300
            or best_gap > tol_f / math.sqrt(3.0) - max_axis_err - cross_err
            or (best_gap < 0.0 and cross_err > 1e-10 * -best_gap)
        ):
            return _exact_or_defer()
    return max(0.0, -best_gap)


def _pow2_scale(value: float) -> float:
    return math.ldexp(1.0, math.frexp(value)[1] - 1) if value > 0.0 else 1.0


def _unit_xy(x: float, y: float) -> tuple[float, float]:
    s = _pow2_scale(max(abs(x), abs(y)))
    xs, ys = x / s, y / s
    n = math.hypot(xs, ys)
    return (xs / n, ys / n)


def _convex_hull_2d(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    pts = sorted(set(points))
    if len(pts) <= 2:
        return pts
    all_finite = all(math.isfinite(x) and math.isfinite(y) for x, y in pts)
    max_coord = max(max(abs(x), abs(y)) for x, y in pts) if all_finite else 0.0
    use_exact = all_finite and max_coord > 1e6
    scale = _pow2_scale(max_coord) if (all_finite and not use_exact) else 1.0

    def cross(
        o: tuple[float, float], a: tuple[float, float], b: tuple[float, float]
    ) -> float | Fraction:
        if use_exact:
            ox, oy = Fraction(o[0]), Fraction(o[1])
            return (Fraction(a[0]) - ox) * (Fraction(b[1]) - oy) - (
                Fraction(a[1]) - oy
            ) * (Fraction(b[0]) - ox)
        ox, oy = o[0] / scale, o[1] / scale
        return (a[0] / scale - ox) * (b[1] / scale - oy) - (a[1] / scale - oy) * (
            b[0] / scale - ox
        )

    lower: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def _closest_point_on_convex_2d_to_origin(
    points: list[tuple[float, float]],
) -> tuple[float, float]:
    hull = _convex_hull_2d(points)
    if len(hull) == 1:
        return hull[0]
    all_finite = all(math.isfinite(x) and math.isfinite(y) for x, y in hull)
    max_coord = max(max(abs(x), abs(y)) for x, y in hull) if all_finite else 0.0
    use_exact = all_finite and max_coord > 1e6
    scale = _pow2_scale(max_coord) if (all_finite and not use_exact) else 1.0
    sh = (
        [(x / scale, y / scale) for x, y in hull]
        if (all_finite and not use_exact)
        else hull
    )
    if len(hull) >= 3:
        if use_exact:
            fh = [(Fraction(x), Fraction(y)) for x, y in hull]
            inside = all(
                fh[i][0] * fh[(i + 1) % len(fh)][1]
                - fh[i][1] * fh[(i + 1) % len(fh)][0]
                >= 0
                for i in range(len(fh))
            )
        else:
            inside = all(
                sh[i][0] * sh[(i + 1) % len(sh)][1]
                - sh[i][1] * sh[(i + 1) % len(sh)][0]
                >= 0.0
                for i in range(len(sh))
            )
        if inside:
            return (0.0, 0.0)
    edges = (
        [(sh[0], sh[1])]
        if len(sh) == 2
        else [(sh[i], sh[(i + 1) % len(sh)]) for i in range(len(sh))]
    )
    if use_exact:
        best_sq_exact: Fraction | None = None
        best_pt_exact = (Fraction(hull[0][0]), Fraction(hull[0][1]))
        for a, b in edges:
            ax, ay = Fraction(a[0]), Fraction(a[1])
            dx, dy = Fraction(b[0]) - ax, Fraction(b[1]) - ay
            denom = dx * dx + dy * dy
            if denom == 0:
                t = Fraction(0)
            else:
                t = -(ax * dx + ay * dy) / denom
                if t < 0:
                    t = Fraction(0)
                elif t > 1:
                    t = Fraction(1)
            px = ax + t * dx
            py = ay + t * dy
            sq = px * px + py * py
            if best_sq_exact is None or sq < best_sq_exact:
                best_sq_exact = sq
                best_pt_exact = (px, py)
        return (float(best_pt_exact[0]), float(best_pt_exact[1]))
    best_dist = math.inf
    best_pt = hull[0]
    for idx, (a, b) in enumerate(edges):
        dx = b[0] - a[0]
        dy = b[1] - a[1]
        edge_scale = max(abs(dx), abs(dy))
        if edge_scale == 0.0:
            t = 0.0
        else:
            dsx = dx / edge_scale
            dsy = dy / edge_scale
            denom = dsx * dsx + dsy * dsy
            proj = -(a[0] * dsx + a[1] * dsy) / denom
            if proj <= 0.0:
                t = 0.0
            elif proj >= edge_scale:
                t = 1.0
            else:
                t = proj / edge_scale
        px = a[0] + t * dx
        py = a[1] + t * dy
        dist = math.hypot(px, py)
        if dist < best_dist:
            best_dist = dist
            if t == 0.0:
                best_pt = hull[idx]
            elif t == 1.0:
                best_pt = hull[(idx + 1) % len(hull)]
            else:
                best_pt = (px * scale, py * scale)
    return best_pt


def _slab_projection_points(
    corners: list[tuple[float, float, float]], half_z: float
) -> list[tuple[float, float]]:
    pts = [(c[0], c[1]) for c in corners if -half_z <= c[2] <= half_z]
    planes = (0.0,) if half_z == 0.0 else (-half_z, half_z)
    for i, j in _BOX_EDGES:
        ca, cb = corners[i], corners[j]
        az, bz = ca[2], cb[2]
        dz = bz - az
        if dz == 0.0:
            continue
        for plane in planes:
            # Test strict straddling directly so rounding of t to 0.0 or 1.0
            # cannot drop an edge crossing; interpolate from the closer endpoint
            # to preserve float64 precision near the plane.
            if (az < plane < bz) or (bz < plane < az):
                if abs(plane - az) <= abs(plane - bz):
                    t = (plane - az) / dz
                    if math.isfinite(t):
                        pts.append(
                            (ca[0] + t * (cb[0] - ca[0]), ca[1] + t * (cb[1] - ca[1]))
                        )
                else:
                    t = (plane - bz) / (-dz)
                    if math.isfinite(t):
                        pts.append(
                            (cb[0] + t * (ca[0] - cb[0]), cb[1] + t * (ca[1] - cb[1]))
                        )
    return pts


def _cylinder_box_penetration(
    normal: tuple[float, float, float],
    bc_c: tuple[float, float, float],
    box_axes_c: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ],
    hb: tuple[float, float, float],
    radius: float,
    half_len: float,
) -> float:
    """Directional penetration depth along unit ``normal`` in cylinder frame."""
    box_ext = sum(hb[k] * abs(_dot(box_axes_c[k], normal)) for k in range(3))
    cyl_ext = radius * math.hypot(normal[0], normal[1]) + half_len * abs(normal[2])
    return box_ext + cyl_ext - abs(_dot(bc_c, normal))


def _min_pen_on_circle(
    v1: tuple[float, float, float],
    v2: tuple[float, float, float],
    bc_c: tuple[float, float, float],
    box_axes_c: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ],
    hb: tuple[float, float, float],
    radius: float,
    half_len: float,
) -> float:
    """Minimum directional penetration on the great circle from ``v1, v2``."""

    def eval_angle(theta: float) -> float:
        ct, st = math.cos(theta), math.sin(theta)
        normal = (
            ct * v1[0] + st * v2[0],
            ct * v1[1] + st * v2[1],
            ct * v1[2] + st * v2[2],
        )
        return _cylinder_box_penetration(normal, bc_c, box_axes_c, hb, radius, half_len)

    # Split [0, pi] at every abs() sign change and at the |normal[2]| extremum
    # (the sharp hypot(nx, ny) cusp / peak-curvature point) so each arc is smooth.
    cuts = [0.0, math.pi]
    for vec in (*box_axes_c, (0.0, 0.0, 1.0), bc_c):
        vec_scale = max(abs(vec[0]), abs(vec[1]), abs(vec[2]))
        if vec_scale == 0.0:
            continue
        a = _dot(vec, v1)
        b = _dot(vec, v2)
        if (a != 0.0 or b != 0.0) and math.isfinite(a) and math.isfinite(b):
            cuts.append(math.atan2(-a, b) % math.pi)
    if (v1[2] != 0.0 or v2[2] != 0.0) and math.isfinite(v1[2]) and math.isfinite(v2[2]):
        cuts.append(math.atan2(v2[2], v1[2]) % math.pi)
    cuts.sort()
    samples: list[float] = []
    for idx in range(len(cuts) - 1):
        lo, hi = cuts[idx], cuts[idx + 1]
        if hi - lo < 1e-12:
            if lo < math.pi and (not samples or lo > samples[-1]):
                samples.append(lo)
            continue
        for sub in range(4):
            samples.append(lo + (hi - lo) * (sub / 4.0))
    samples.append(math.pi)
    vals = [(theta, eval_angle(theta)) for theta in samples]
    if any(not math.isfinite(val) for _, val in vals):
        return math.nan
    best = min(val for _, val in vals)
    phi = (math.sqrt(5.0) - 1.0) * 0.5
    count = len(vals) - 1
    for idx in range(count):
        prev_val = vals[(idx - 1) % count][1]
        cur_val = vals[idx][1]
        next_val = vals[(idx + 1) % count][1]
        val_tol = 1e-12 * max(abs(prev_val), abs(cur_val), abs(next_val))
        if cur_val <= prev_val + val_tol and cur_val <= next_val + val_tol:
            a = vals[idx - 1][0] if idx > 0 else vals[-2][0] - math.pi
            b = vals[idx + 1][0]
            c = b - phi * (b - a)
            d = a + phi * (b - a)
            fc, fd = eval_angle(c), eval_angle(d)
            if not (math.isfinite(fc) and math.isfinite(fd)):
                return math.nan
            for _ in range(64):
                if c <= a or d >= b:
                    break
                if fc < fd:
                    b, d, fd = d, c, fc
                    c = b - phi * (b - a)
                    fc = eval_angle(c)
                    if not math.isfinite(fc):
                        return math.nan
                else:
                    a, c, fc = c, d, fd
                    d = a + phi * (b - a)
                    fd = eval_angle(d)
                    if not math.isfinite(fd):
                        return math.nan
            best = min(best, fc, fd)
    return best


_CYL_OVERFLOW = object()


def _slab_overflows(corners: list[tuple[float, float, float]], half_z: float) -> bool:
    if not math.isfinite(half_z):
        return False
    return any(
        not math.isfinite(corners[j][k] - corners[i][k])
        for i, j in _BOX_EDGES
        for k in range(3)
    ) or any(
        not math.isfinite(plane - c[2]) for c in corners for plane in (-half_z, half_z)
    )


def _slab_projection_err(
    corners: list[tuple[float, float, float]], half_z: float, corner_err: float
) -> float:
    """Upper bound on 2D slab-intersection shift caused by corner/plane rounding.

    Caller provides ``corner_err`` with slack for per-coordinate rounding, 2D
    Euclidean norm, and float subtraction (inside ``_cylinder_box_contact_depth_scaled``,
    cushioned by ``rel_err`` and ``64 * eps``).
    """
    if not math.isfinite(corner_err):
        return math.inf
    if corner_err <= 0.0:
        return 0.0
    max_err = corner_err
    planes = (0.0,) if half_z == 0.0 else (-half_z, half_z)
    for i, j in _BOX_EDGES:
        ca, cb = corners[i], corners[j]
        az, bz = ca[2], cb[2]
        dz = bz - az
        edge_xy = math.hypot(cb[0] - ca[0], cb[1] - ca[1])
        if edge_xy == 0.0:
            continue
        cap = edge_xy + corner_err
        if dz == 0.0:
            # A nominally tilted edge whose endpoints rounded to the same z
            # strictly outside [-half_z, half_z] within corner_err of a slab
            # plane can cross that plane anywhere along the edge; edges already
            # inside [-half_z, half_z] have both endpoints in slab_pts.
            if (az < -half_z or az > half_z) and any(
                abs(az - plane) <= corner_err for plane in planes
            ):
                max_err = max(max_err, cap)
            continue
        lo_z, hi_z = (az, bz) if az < bz else (bz, az)
        for plane in planes:
            if lo_z - corner_err <= plane <= hi_z + corner_err:
                abs_dz = abs(dz)
                if abs_dz <= 4.0 * corner_err:
                    edge_err = cap
                else:
                    edge_err = min(
                        cap,
                        corner_err
                        * (1.0 + 2.0 * edge_xy / (abs_dz - 2.0 * corner_err)),
                    )
                max_err = max(max_err, edge_err)
    return max_err


def _cylinder_box_contact_depth_scaled(
    radius: float,
    half_len: float,
    bc_c: tuple[float, float, float],
    hb: tuple[float, float, float],
    box_axes_c: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ],
    tol: float,
    quats: tuple[tuple[float, float, float, float], tuple[float, float, float, float]]
    | None = None,
    *,
    rel_err: float = 0.0,
    exact_quats: bool = True,
) -> float | None | object:
    if not (
        math.isfinite(radius + tol)
        and math.isfinite(half_len + tol)
        and math.isfinite(rel_err)
    ):
        return _CYL_OVERFLOW
    corners: list[tuple[float, float, float]] = []
    for mask in range(8):
        sx = hb[0] if (mask & 1) else -hb[0]
        sy = hb[1] if (mask & 2) else -hb[1]
        sz = hb[2] if (mask & 4) else -hb[2]
        corners.append(
            (
                bc_c[0]
                + sx * box_axes_c[0][0]
                + sy * box_axes_c[1][0]
                + sz * box_axes_c[2][0],
                bc_c[1]
                + sx * box_axes_c[0][1]
                + sy * box_axes_c[1][1]
                + sz * box_axes_c[2][1],
                bc_c[2]
                + sx * box_axes_c[0][2]
                + sy * box_axes_c[1][2]
                + sz * box_axes_c[2][2],
            )
        )
    if not all(math.isfinite(v) for c in corners for v in c):
        return _CYL_OVERFLOW
    corner_scale = max(abs(v) for c in corners for v in c)
    base_scale = max(
        corner_scale, *hb, *(abs(v) for v in bc_c), radius, half_len, abs(tol)
    )
    corner_err = rel_err + 64.0 * _FLOAT64_EPS * base_scale
    if not math.isfinite(corner_err):
        return _CYL_OVERFLOW
    z_min = min(c[2] for c in corners)
    z_max = max(c[2] for c in corners)
    if z_min > half_len + tol or z_max < -half_len - tol:
        if (z_min > half_len + tol and z_min - (half_len + tol) <= corner_err) or (
            z_max < -half_len - tol and (-half_len - tol) - z_max <= corner_err
        ):
            return _CYL_OVERFLOW
        return None
    if _slab_overflows(corners, half_len):
        return _CYL_OVERFLOW
    is_disjoint = False
    slab_pts = _slab_projection_points(corners, half_len)
    if slab_pts:
        if not all(math.isfinite(v) for pt in slab_pts for v in pt):
            return _CYL_OVERFLOW
        closest_2d = _closest_point_on_convex_2d_to_origin(slab_pts)
        dist_2d = math.hypot(closest_2d[0], closest_2d[1])
        if not math.isfinite(dist_2d):
            return _CYL_OVERFLOW
        proj_err = _slab_projection_err(corners, half_len, corner_err)
        if (
            abs(dist_2d - (radius + tol)) <= proj_err
            or (dist_2d > 0.0 and abs(dist_2d - radius) <= proj_err)
            or (dist_2d <= proj_err and radius <= proj_err)
        ):
            return _CYL_OVERFLOW
        if dist_2d == 0.0 or dist_2d <= radius + tol:
            if dist_2d > radius or (radius > 0.0 and dist_2d == radius):
                if (
                    abs(z_min - (half_len + tol)) <= corner_err
                    or abs(z_max + (half_len + tol)) <= corner_err
                    or abs(z_min - half_len) <= corner_err
                    or abs(z_max + half_len) <= corner_err
                ):
                    return _CYL_OVERFLOW
                return 0.0
        elif tol <= 0.0:
            return None
        else:
            is_disjoint = True
    elif tol <= 0.0:
        if abs(z_min - half_len) <= corner_err or abs(z_max + half_len) <= corner_err:
            return _CYL_OVERFLOW
        return None
    else:
        is_disjoint = True

    if is_disjoint:
        if slab_pts and any(
            ax[0] == 0.0
            and ax[1] == 0.0
            and all(box_axes_c[j][2] == 0.0 for j in range(3) if j != k)
            for k, ax in enumerate(box_axes_c)
        ):
            if not exact_quats or (
                quats is not None and not _is_relative_upright_exact(quats[0], quats[1])
            ):
                return _CYL_OVERFLOW
            return None
        tol_half = half_len + tol
        if _slab_overflows(corners, tol_half):
            return _CYL_OVERFLOW
        tol_pts = _slab_projection_points(corners, tol_half)
        if not tol_pts:
            if (
                abs(z_min - tol_half) <= corner_err
                or abs(z_max + tol_half) <= corner_err
            ):
                return _CYL_OVERFLOW
            return None
        if not all(math.isfinite(v) for pt in tol_pts for v in pt):
            return _CYL_OVERFLOW
        closest_2d = _closest_point_on_convex_2d_to_origin(tol_pts)
        dist_2d = math.hypot(closest_2d[0], closest_2d[1])
        if not math.isfinite(dist_2d):
            return _CYL_OVERFLOW
        proj_err = _slab_projection_err(corners, tol_half, corner_err)
        if (
            abs(dist_2d - (radius + tol)) <= proj_err
            or (dist_2d > 0.0 and abs(dist_2d - radius) <= proj_err)
            or (dist_2d <= proj_err and radius <= proj_err)
        ):
            return _CYL_OVERFLOW
        if dist_2d > radius + tol:
            return None
        if dist_2d <= radius:
            if (
                abs(z_min - tol_half) <= corner_err
                or abs(z_max + tol_half) <= corner_err
                or (
                    not slab_pts
                    and (
                        abs(z_min - half_len) <= corner_err
                        or abs(z_max + half_len) <= corner_err
                    )
                )
            ):
                return _CYL_OVERFLOW
            return 0.0

    def _axis_err(
        normal: tuple[float, float, float], dir_err_fac: float = 0.0
    ) -> float:
        box_ext = sum(hb[k] * abs(_dot(box_axes_c[k], normal)) for k in range(3))
        cyl_ext = radius * math.hypot(normal[0], normal[1]) + half_len * abs(normal[2])
        cen_ext = abs(_dot(bc_c, normal))
        axis_scale = max(box_ext, cyl_ext, cen_ext, base_scale)
        return rel_err + (64.0 * _FLOAT64_EPS + dir_err_fac) * axis_scale

    circle_scale = max(
        hb[0] + hb[1] + hb[2],
        radius + half_len,
        math.hypot(*bc_c),
        base_scale,
    )
    circle_err = (
        rel_err + 256.0 * _FLOAT64_EPS * circle_scale
        if math.isfinite(circle_scale)
        else math.inf
    )

    def _early_sep_needs_exact(pen: float, axis_err: float) -> bool:
        return not math.isfinite(axis_err) or (
            axis_err > 0.0 and abs(pen + tol) <= axis_err
        )

    axis0 = (0.0, 0.0, 1.0)
    best = _cylinder_box_penetration(axis0, bc_c, box_axes_c, hb, radius, half_len)
    if not math.isfinite(best):
        return _CYL_OVERFLOW
    axis0_err = _axis_err(axis0)
    if best < -tol:
        return _CYL_OVERFLOW if _early_sep_needs_exact(best, axis0_err) else None
    axis_evals: list[tuple[float, float]] = [(best, axis0_err)]
    checked_xy_circle = False
    for axis in box_axes_c:
        cand = _cylinder_box_penetration(axis, bc_c, box_axes_c, hb, radius, half_len)
        if not math.isfinite(cand):
            return _CYL_OVERFLOW
        axis_err = _axis_err(axis)
        if cand < -tol:
            return _CYL_OVERFLOW if _early_sep_needs_exact(cand, axis_err) else None
        axis_evals.append((cand, axis_err))
        best = min(best, cand)
        cross_norm = math.hypot(axis[0], axis[1])
        if cross_norm > 1e-9:
            caxis = (-axis[1] / cross_norm, axis[0] / cross_norm, 0.0)
            cand = _cylinder_box_penetration(
                caxis,
                bc_c,
                box_axes_c,
                hb,
                radius,
                half_len,
            )
            if not math.isfinite(cand):
                return _CYL_OVERFLOW
            axis_err = _axis_err(caxis, min(4.0, 96.0 * _FLOAT64_EPS / cross_norm))
            if cand < -tol:
                return _CYL_OVERFLOW if _early_sep_needs_exact(cand, axis_err) else None
            axis_evals.append((cand, axis_err))
            best = min(best, cand)
        elif (
            cross_norm > 0.0
            or not exact_quats
            or (
                quats is not None and not _is_relative_upright_exact(quats[0], quats[1])
            )
        ):
            if checked_xy_circle:
                continue
            checked_xy_circle = True
            # Every cross axis (0, 0, 1) x axis lies on the xy unit circle, so minimizing
            # over S^1_xy bounds pen(caxis) without 1/cross_norm amplification.
            cand = _min_pen_on_circle(
                (1.0, 0.0, 0.0),
                (0.0, 1.0, 0.0),
                bc_c,
                box_axes_c,
                hb,
                radius,
                half_len,
            )
            if not math.isfinite(cand):
                return _CYL_OVERFLOW
            if _early_sep_needs_exact(cand, circle_err):
                return _CYL_OVERFLOW
            if cand < -tol:
                return None
            axis_evals.append((cand, circle_err))
            best = min(best, cand)
    if dist_2d > 0.0 and not checked_xy_circle:
        rx_axis, ry_axis = _unit_xy(closest_2d[0], closest_2d[1])
        raxis = (rx_axis, ry_axis, 0.0)
        cand = _cylinder_box_penetration(raxis, bc_c, box_axes_c, hb, radius, half_len)
        if not math.isfinite(cand):
            return _CYL_OVERFLOW
        raxis_dir_err = (
            4.0
            if not math.isfinite(proj_err) or proj_err >= 4.0 * dist_2d
            else proj_err / dist_2d
        )
        axis_err = _axis_err(raxis, raxis_dir_err)
        if cand < -tol:
            return _CYL_OVERFLOW if _early_sep_needs_exact(cand, axis_err) else None
        axis_evals.append((cand, axis_err))
        best = min(best, cand)
    # Rim-vs-edge critical directions lie perpendicular to each box edge axis.
    for edge in box_axes_c:
        ref = (0.0, 0.0, 1.0) if abs(edge[2]) < 0.9 else (1.0, 0.0, 0.0)
        v1 = _cross(edge, ref)
        v1_norm = math.sqrt(_dot(v1, v1))
        v1 = (v1[0] / v1_norm, v1[1] / v1_norm, v1[2] / v1_norm)
        v2 = _cross(edge, v1)
        cand = _min_pen_on_circle(v1, v2, bc_c, box_axes_c, hb, radius, half_len)
        if not math.isfinite(cand):
            return _CYL_OVERFLOW
        if _early_sep_needs_exact(cand, circle_err):
            return _CYL_OVERFLOW
        if cand < -tol:
            return None
        axis_evals.append((cand, circle_err))
        best = min(best, cand)
    # Rim-vs-vertex directions lie in the plane of the cylinder axis and corner.
    max_extent = max(max(abs(v) for v in corner) for corner in corners)
    rho_tol = 1e-12 * max_extent
    seen_azimuths: list[tuple[float, float]] = []
    for corner in corners:
        rho = math.hypot(corner[0], corner[1])
        if rho <= rho_tol:
            continue
        rx, ry = _unit_xy(corner[0], corner[1])
        if rx < -1e-9 or (abs(rx) <= 1e-9 and ry < 0.0):
            rx, ry = -rx, -ry
        if any(abs(rx - ox) < 1e-9 and abs(ry - oy) < 1e-9 for ox, oy in seen_azimuths):
            continue
        seen_azimuths.append((rx, ry))
        cand = _min_pen_on_circle(
            (rx, ry, 0.0),
            (0.0, 0.0, 1.0),
            bc_c,
            box_axes_c,
            hb,
            radius,
            half_len,
        )
        if not math.isfinite(cand):
            return _CYL_OVERFLOW
        if _early_sep_needs_exact(cand, circle_err):
            return _CYL_OVERFLOW
        if cand < -tol:
            return None
        axis_evals.append((cand, circle_err))
        best = min(best, cand)
    if any(not math.isfinite(err) for _, err in axis_evals):
        return _CYL_OVERFLOW
    upper = math.nextafter(min(c + e for c, e in axis_evals), math.inf)
    if not math.isfinite(upper):
        return _CYL_OVERFLOW
    max_err = max(
        (e for c, e in axis_evals if math.nextafter(c - e, -math.inf) <= upper),
        default=math.inf,
    )
    if is_disjoint:
        if _early_sep_needs_exact(best, max_err):
            return _CYL_OVERFLOW
        return 0.0
    if not math.isfinite(max_err) or _sat_needs_exact(best, tol, max_err):
        return _CYL_OVERFLOW
    return max(0.0, best)


def _slab_projection_points_exact(
    corners: list[tuple[Fraction, Fraction, Fraction]], half_z: Fraction
) -> list[tuple[Fraction, Fraction]]:
    pts = [(c[0], c[1]) for c in corners if -half_z <= c[2] <= half_z]
    planes = (Fraction(0),) if half_z == 0 else (-half_z, half_z)
    for i, j in _BOX_EDGES:
        ca, cb = corners[i], corners[j]
        az, bz = ca[2], cb[2]
        dz = bz - az
        if dz == 0:
            continue
        for plane in planes:
            if (az < plane < bz) or (bz < plane < az):
                t = (plane - az) / dz
                pts.append((ca[0] + t * (cb[0] - ca[0]), ca[1] + t * (cb[1] - ca[1])))
    return pts


def _closest_point_on_convex_2d_exact(
    points: list[tuple[Fraction, Fraction]],
) -> tuple[Fraction, Fraction]:
    pts = sorted(set(points))
    if len(pts) <= 1:
        return pts[0]
    if len(pts) == 2:
        hull = pts
    else:

        def cross(
            o: tuple[Fraction, Fraction],
            a: tuple[Fraction, Fraction],
            b: tuple[Fraction, Fraction],
        ) -> Fraction:
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower: list[tuple[Fraction, Fraction]] = []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(p)
        upper: list[tuple[Fraction, Fraction]] = []
        for p in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(p)
        hull = lower[:-1] + upper[:-1]
    if len(hull) == 1:
        return hull[0]
    if len(hull) >= 3 and all(
        hull[i][0] * hull[(i + 1) % len(hull)][1]
        - hull[i][1] * hull[(i + 1) % len(hull)][0]
        >= 0
        for i in range(len(hull))
    ):
        return (Fraction(0), Fraction(0))
    edges = (
        [(hull[0], hull[1])]
        if len(hull) == 2
        else [(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull))]
    )
    best_sq: Fraction | None = None
    best_pt = hull[0]
    for a, b in edges:
        dx, dy = b[0] - a[0], b[1] - a[1]
        denom = dx * dx + dy * dy
        if denom == 0:
            t = Fraction(0)
        else:
            t = -(a[0] * dx + a[1] * dy) / denom
            if t < 0:
                t = Fraction(0)
            elif t > 1:
                t = Fraction(1)
        px = a[0] + t * dx
        py = a[1] + t * dy
        sq = px * px + py * py
        if best_sq is None or sq < best_sq:
            best_sq = sq
            best_pt = (px, py)
    return best_pt


def _cylinder_box_contact_depth_from_fractions(
    c_f: tuple[Fraction, Fraction, Fraction],
    r_q: Fraction,
    hl_q: Fraction,
    qa_f: tuple[Fraction, Fraction, Fraction, Fraction],
    box: dict[str, Any],
    tol: float,
) -> float | None:
    """Exact Fraction cylinder-vs-OBB contact depth from precomputed Fraction pose."""
    parsed = _box_fractions(box)
    if parsed is None:
        return None
    bcf, bsf, qbf_exact = parsed
    return _cylinder_box_sat_exact(c_f, r_q, hl_q, qa_f, bcf, bsf, qbf_exact, tol)


def _cylinder_box_contact_depth_exact(
    cf: tuple[float, float, float],
    r_f: float,
    hl_f: float,
    qaf_exact: tuple[float, float, float, float],
    bcf: tuple[float, float, float],
    bsf: tuple[float, float, float],
    qbf_exact: tuple[float, float, float, float],
    tol_f: float,
) -> float | None:
    """Exact Fraction cylinder-vs-OBB contact depth avoiding float cancellation."""
    return _cylinder_box_sat_exact(
        (Fraction(cf[0]), Fraction(cf[1]), Fraction(cf[2])),
        Fraction(r_f),
        Fraction(hl_f),
        (
            Fraction(qaf_exact[0]),
            Fraction(qaf_exact[1]),
            Fraction(qaf_exact[2]),
            Fraction(qaf_exact[3]),
        ),
        bcf,
        bsf,
        qbf_exact,
        tol_f,
    )


def _poly_trim(p: tuple[int, ...]) -> tuple[int, ...]:
    i = len(p)
    while i > 0 and p[i - 1] == 0:
        i -= 1
    return p[:i]


def _poly_primitive(p: tuple[int, ...]) -> tuple[int, ...]:
    p = _poly_trim(p)
    if not p:
        return ()
    g = math.gcd(*p)
    return p if g == 1 else tuple(c // g for c in p)


def _poly_neg(p: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(-c for c in p)


def _poly_sub(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    n = max(len(a), len(b))
    out = [(a[i] if i < len(a) else 0) - (b[i] if i < len(b) else 0) for i in range(n)]
    return _poly_trim(tuple(out))


def _poly_mul(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    if not a or not b:
        return ()
    out = [0] * (len(a) + len(b) - 1)
    for i, ca in enumerate(a):
        if ca == 0:
            continue
        for j, cb in enumerate(b):
            out[i + j] += ca * cb
    return _poly_trim(tuple(out))


def _poly_deriv(p: tuple[int, ...]) -> tuple[int, ...]:
    return _poly_trim(tuple(i * p[i] for i in range(1, len(p))))


def _poly_pseudo_rem_pos(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Remainder ``K * a - Q * b`` with ``K > 0`` so real-line signs match ``a mod b``."""
    a = _poly_trim(a)
    b = _poly_trim(b)
    db = len(b) - 1
    if db < 0:
        raise ZeroDivisionError("polynomial division by zero")
    if db == 0:
        return ()
    lb = b[-1]
    abs_lb = abs(lb)
    res = list(a)
    while len(res) > db:
        lead = res[-1]
        if lead != 0:
            g = math.gcd(abs(lead), abs_lb)
            scale_a = abs_lb // g
            scale_b = lead // g if lb > 0 else -(lead // g)
            for i in range(len(res)):
                res[i] *= scale_a
            offset = len(res) - db - 1
            for i in range(db + 1):
                res[offset + i] -= scale_b * b[i]
        res.pop()
    return _poly_primitive(tuple(res))


def _poly_gcd(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    a = _poly_primitive(a)
    b = _poly_primitive(b)
    while b:
        a, b = b, _poly_pseudo_rem_pos(a, b)
    return _poly_neg(a) if a and a[-1] < 0 else a


def _poly_exact_div(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """Exact division in ``Z[s]`` for primitive divisor ``b`` of ``a``."""
    a = _poly_trim(a)
    b = _poly_trim(b)
    if not b:
        raise ZeroDivisionError("polynomial division by zero")
    if not a:
        return ()
    da, db = len(a) - 1, len(b) - 1
    rem = list(a)
    q = [0] * (da - db + 1)
    lb = b[-1]
    for i in range(da - db, -1, -1):
        lead = rem[i + db]
        if lead == 0:
            continue
        qi, r = divmod(lead, lb)
        if r != 0:
            raise ValueError("non-exact polynomial division")
        q[i] = qi
        for j in range(db + 1):
            rem[i + j] -= qi * b[j]
    if any(rem):
        raise ValueError("non-zero remainder in exact polynomial division")
    return _poly_trim(tuple(q))


def _poly_sqf(p: tuple[int, ...]) -> tuple[int, ...]:
    p = _poly_primitive(p)
    if len(p) <= 2:
        return p
    g = _poly_gcd(p, _poly_deriv(p))
    return p if len(g) <= 1 else _poly_primitive(_poly_exact_div(p, g))


def _poly_sign_at(p: tuple[int, ...], num: int, den: int) -> int:
    if not p:
        return 0
    val = p[-1]
    den_pow = 1
    for i in range(len(p) - 2, -1, -1):
        den_pow *= den
        val = val * num + p[i] * den_pow
    return (val > 0) - (val < 0)


def _poly_sign_side(p: tuple[int, ...], num: int, den: int, *, left: bool) -> int:
    cur = p
    order = 0
    while cur:
        sgn = _poly_sign_at(cur, num, den)
        if sgn != 0:
            return -sgn if left and (order & 1) else sgn
        cur = _poly_deriv(cur)
        order += 1
    return 0


def _sturm_seq(p: tuple[int, ...]) -> list[tuple[int, ...]]:
    seq = [p]
    if len(p) <= 1:
        return seq
    seq.append(_poly_primitive(_poly_deriv(p)))
    while len(seq[-1]) > 1:
        rem = _poly_pseudo_rem_pos(seq[-2], seq[-1])
        if not rem:
            break
        seq.append(_poly_neg(rem))
    return seq


def _sturm_variations(seq: list[tuple[int, ...]], pt: tuple[int, int]) -> int:
    num, den = pt
    changes = 0
    prev = 0
    for term in seq:
        sgn = _poly_sign_at(term, num, den)
        if sgn == 0:
            continue
        if prev != 0 and sgn != prev:
            changes += 1
        prev = sgn
    return changes


def _sturm_count_open(
    seq: list[tuple[int, ...]], lo: tuple[int, int], hi: tuple[int, int]
) -> int:
    return (
        _sturm_variations(seq, lo)
        - _sturm_variations(seq, hi)
        - (1 if _poly_sign_at(seq[0], hi[0], hi[1]) == 0 else 0)
    )


def _rat_mid(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    num = a[0] * b[1] + b[0] * a[1]
    den = 2 * a[1] * b[1]
    g = math.gcd(abs(num), den)
    return (num // g, den // g)


def _exists_polys_pos_open(
    polys: list[tuple[int, ...]], lo: tuple[int, int], hi: tuple[int, int]
) -> bool:
    """Return True iff some ``s`` in ``(lo, hi)`` makes every polynomial positive."""
    nonconst: list[tuple[int, ...]] = []
    for raw in polys:
        p = _poly_primitive(raw)
        if not p:
            return False
        if len(p) == 1:
            if p[0] <= 0:
                return False
            continue
        nonconst.append(p)
    if not nonconst:
        return True
    combined: tuple[int, ...] = (1,)
    for p in nonconst:
        sp = _poly_sqf(p)
        g = _poly_gcd(combined, sp)
        combined = _poly_primitive(_poly_mul(combined, _poly_exact_div(sp, g)))
    seq = _sturm_seq(combined)
    stack = [(lo, hi)]
    while stack:
        a, b = stack.pop()
        mid = _rat_mid(a, b)
        if all(_poly_sign_at(p, mid[0], mid[1]) > 0 for p in nonconst):
            return True
        roots = _sturm_count_open(seq, a, b)
        if roots == 0:
            continue
        if roots == 1:
            if all(
                _poly_sign_side(p, a[0], a[1], left=False) > 0 for p in nonconst
            ) or all(_poly_sign_side(p, b[0], b[1], left=True) > 0 for p in nonconst):
                return True
            continue
        stack.append((a, mid))
        stack.append((mid, b))
    return False


def _linear_root_reduced(lin: tuple[int, ...]) -> tuple[int, int] | None:
    if len(lin) != 2:
        return None
    rn, rd = -lin[0], lin[1]
    if rd < 0:
        rn, rd = -rn, -rd
    g = math.gcd(abs(rn), rd)
    return (rn // g, rd // g)


def _clip_linear_lt_zero(
    lin: tuple[int, ...], lo: tuple[int, int], hi: tuple[int, int]
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    if not lin:
        return None
    if len(lin) == 1:
        return (lo, hi) if lin[0] < 0 else None
    root = _linear_root_reduced(lin)
    assert root is not None
    rn, rd = root
    if lin[1] > 0:
        if rn * hi[1] < hi[0] * rd:
            hi = root
    elif rn * lo[1] > lo[0] * rd:
        lo = root
    return (lo, hi) if lo[0] * hi[1] < hi[0] * lo[1] else None


def _cone_has_sep_exact(
    lin_q: tuple[Fraction, Fraction],
    a_q: tuple[Fraction, Fraction, Fraction],
    b_q: tuple[Fraction, Fraction, Fraction],
    c_q: tuple[Fraction, Fraction, Fraction],
    *,
    r_is_zero: bool,
    tol_q: Fraction,
) -> bool:
    """Exact decision for ``L(s) + sqrt(B(s)) < -sgn(tol_q)*sqrt(C(s))`` on ``(0, 1)``."""
    unit_lo, unit_hi = (0, 1), (1, 1)
    d_lin = math.lcm(lin_q[0].denominator, lin_q[1].denominator)
    lin_i = _poly_trim((int(lin_q[0] * d_lin), int(lin_q[1] * d_lin)))
    scale = math.lcm(*(coeff.denominator for poly in (a_q, b_q, c_q) for coeff in poly))
    poly_a = _poly_trim(tuple(int(coeff * scale) for coeff in a_q))
    poly_b = _poly_trim(tuple(int(coeff * scale) for coeff in b_q))
    poly_c = _poly_trim(tuple(int(coeff * scale) for coeff in c_q))

    if not lin_i:
        if tol_q >= 0:
            return False
        return _exists_polys_pos_open([_poly_sub(poly_c, poly_b)], unit_lo, unit_hi)

    if r_is_zero:
        if tol_q == 0:
            return _clip_linear_lt_zero(lin_i, unit_lo, unit_hi) is not None
        if tol_q > 0:
            iv = _clip_linear_lt_zero(lin_i, unit_lo, unit_hi)
            return iv is not None and _exists_polys_pos_open(
                [_poly_sub(poly_a, poly_c)], *iv
            )
        if _clip_linear_lt_zero(lin_i, unit_lo, unit_hi) is not None:
            return True
        iv_pos = _clip_linear_lt_zero(_poly_neg(lin_i), unit_lo, unit_hi)
        return iv_pos is not None and _exists_polys_pos_open(
            [_poly_sub(poly_c, poly_a)], *iv_pos
        )

    if tol_q == 0:
        iv = _clip_linear_lt_zero(lin_i, unit_lo, unit_hi)
        return iv is not None and _exists_polys_pos_open(
            [_poly_sub(poly_a, poly_b)], *iv
        )

    poly_r = _poly_sub(_poly_sub(poly_a, poly_b), poly_c)
    poly_p4 = _poly_sub(
        _poly_mul(poly_r, poly_r), _poly_mul((4,), _poly_mul(poly_b, poly_c))
    )
    if tol_q > 0:
        iv = _clip_linear_lt_zero(lin_i, unit_lo, unit_hi)
        return iv is not None and _exists_polys_pos_open([poly_r, poly_p4], *iv)

    neg_iv = _clip_linear_lt_zero(lin_i, unit_lo, unit_hi)
    if neg_iv is not None:
        poly_s = _poly_sub(_poly_sub(poly_b, poly_a), poly_c)
        if _exists_polys_pos_open([_poly_neg(poly_s)], *neg_iv) or (
            _exists_polys_pos_open([_poly_neg(poly_p4)], *neg_iv)
        ):
            return True
    pos_iv = _clip_linear_lt_zero(_poly_neg(lin_i), unit_lo, unit_hi)
    if pos_iv is not None:
        poly_t = _poly_sub(_poly_sub(poly_c, poly_a), poly_b)
        if _exists_polys_pos_open([poly_t, poly_p4], *pos_iv):
            return True
    return False


def _cylinder_box_sat_exact(
    c_f: tuple[Fraction, Fraction, Fraction],
    r_q: Fraction,
    hl_q: Fraction,
    qa_f: tuple[Fraction, Fraction, Fraction, Fraction],
    bcf: tuple[float, float, float],
    bsf: tuple[float, float, float],
    qbf_exact: tuple[float, float, float, float],
    tol_f: float,
) -> float | None:
    from livingproof_sim_gazebo.realization import _quat_rotate_rational

    f0, f1 = Fraction(0), Fraction(1)
    ident = (f1, f0, f0, f0)
    basis = ((f1, f0, f0), (f0, f1, f0), (f0, f0, f1))
    inv_c_q = (qa_f[0], -qa_f[1], -qa_f[2], -qa_f[3])
    qb_q = (
        Fraction(qbf_exact[0]),
        Fraction(qbf_exact[1]),
        Fraction(qbf_exact[2]),
        Fraction(qbf_exact[3]),
    )
    rel_q = (
        Fraction(bcf[0]) - c_f[0],
        Fraction(bcf[1]) - c_f[1],
        Fraction(bcf[2]) - c_f[2],
    )
    bc_c_q = rel_q if inv_c_q == ident else _quat_rotate_rational(inv_c_q, rel_q)  # type: ignore[arg-type]
    box_axes_w = (
        basis if qb_q == ident else tuple(_quat_rotate_rational(qb_q, e) for e in basis)  # type: ignore[arg-type]
    )
    box_axes_q = (
        box_axes_w
        if inv_c_q == ident
        else tuple(_quat_rotate_rational(inv_c_q, e) for e in box_axes_w)  # type: ignore[arg-type]
    )
    hb_q = (Fraction(bsf[0]) / 2, Fraction(bsf[1]) / 2, Fraction(bsf[2]) / 2)
    tol_q = Fraction(tol_f)

    corners_q: list[tuple[Fraction, Fraction, Fraction]] = []
    for mask in range(8):
        sx = hb_q[0] if (mask & 1) else -hb_q[0]
        sy = hb_q[1] if (mask & 2) else -hb_q[1]
        sz = hb_q[2] if (mask & 4) else -hb_q[2]
        corners_q.append(
            (
                bc_c_q[0]
                + sx * box_axes_q[0][0]
                + sy * box_axes_q[1][0]
                + sz * box_axes_q[2][0],
                bc_c_q[1]
                + sx * box_axes_q[0][1]
                + sy * box_axes_q[1][1]
                + sz * box_axes_q[2][1],
                bc_c_q[2]
                + sx * box_axes_q[0][2]
                + sy * box_axes_q[1][2]
                + sz * box_axes_q[2][2],
            )
        )
    z_min = min(c[2] for c in corners_q)
    z_max = max(c[2] for c in corners_q)
    if z_min > hl_q + tol_q or z_max < -hl_q - tol_q:
        return None
    is_disjoint = False
    slab_pts = _slab_projection_points_exact(corners_q, hl_q)
    if slab_pts:
        closest_q = _closest_point_on_convex_2d_exact(slab_pts)
        d2_sq = closest_q[0] * closest_q[0] + closest_q[1] * closest_q[1]
        r_tol = r_q + tol_q
        if d2_sq == 0 or (r_tol >= 0 and d2_sq <= r_tol * r_tol):
            if d2_sq > r_q * r_q or (r_q > 0 and d2_sq == r_q * r_q):
                return 0.0
        elif tol_q <= 0:
            return None
        else:
            is_disjoint = True
    elif tol_q <= 0:
        return None
    else:
        is_disjoint = True

    if is_disjoint:
        if slab_pts and any(ax[0] == 0 and ax[1] == 0 for ax in box_axes_q):
            return None
        tol_pts = _slab_projection_points_exact(corners_q, hl_q + tol_q)
        if not tol_pts:
            return None
        closest_q = _closest_point_on_convex_2d_exact(tol_pts)
        d2_sq = closest_q[0] * closest_q[0] + closest_q[1] * closest_q[1]
        r_tol = r_q + tol_q
        if r_tol < 0 or d2_sq > r_tol * r_tol:
            return None
        if d2_sq <= r_q * r_q:
            return 0.0

    sep_sentinel = object()

    def _pen_lt_neg_tol(
        num_s: Fraction, ns: tuple[Fraction, Fraction, Fraction]
    ) -> bool:
        """Return True iff ``(num_s + r_q * hypot(nx, ny)) / norm(ns) < -tol_q``."""
        if tol_q >= 0 and num_s >= 0:
            return False
        n_sq = _dot_exact(ns, ns)
        p_sq = ns[0] * ns[0] + ns[1] * ns[1]
        a = num_s
        c = tol_q
        b_sq = r_q * r_q * p_sq
        if b_sq == 0:
            if c == 0:
                return a < 0
            if c > 0:
                return a < 0 and a * a > c * c * n_sq
            return a <= 0 or a * a < c * c * n_sq
        if c == 0:
            return a < 0 and a * a > b_sq
        c_sq_n = c * c * n_sq
        if c > 0:
            if a >= 0:
                return False
            rem = a * a - b_sq - c_sq_n
            return rem > 0 and 4 * b_sq * c_sq_n < rem * rem
        if a >= 0:
            lhs = c_sq_n + b_sq - a * a
            return c_sq_n > b_sq and lhs > 0 and lhs * lhs > 4 * b_sq * c_sq_n
        d_sq = a * a
        rem = b_sq - d_sq - c_sq_n
        return rem <= 0 or rem * rem < 4 * d_sq * c_sq_n

    def _eval_pen_from_ns(
        num_s: Fraction, ns: tuple[Fraction, Fraction, Fraction]
    ) -> float:
        n_sq = _dot_exact(ns, ns)
        n_len = math.sqrt(float(n_sq))
        n_len_q = Fraction(n_len)
        xy_scale = max(abs(ns[0]), abs(ns[1]))
        if r_q == 0 or xy_scale == 0:
            try:
                return float(num_s / n_len_q)
            except OverflowError:
                return math.inf if num_s >= 0 else -math.inf
        xs = ns[0] / xy_scale
        ys = ns[1] / xy_scale
        xy_sq_s = xs * xs + ys * ys
        r_xy_s = r_q * xy_scale
        if num_s >= 0:
            s = max(num_s, r_xy_s)
            total_s = float(num_s / s) + float(r_xy_s / s) * math.sqrt(float(xy_sq_s))
            try:
                return float((s * Fraction(total_s)) / n_len_q)
            except OverflowError:
                return math.inf
        # Rationalize num_s + r_xy_s * sqrt(xy_sq_s) when num_s < 0 so huge
        # cancelling terms subtract exactly in Fraction before float conversion.
        diff_sq = r_xy_s * r_xy_s * xy_sq_s - num_s * num_s
        if diff_sq == 0:
            return 0.0
        abs_num = -num_s
        s = max(abs_num, r_xy_s)
        r_s = r_xy_s / s
        denom_pos = math.sqrt(float(r_s * r_s * xy_sq_s)) - float(num_s / s)
        try:
            return float(((diff_sq / s) / Fraction(denom_pos)) / n_len_q)
        except OverflowError:
            return math.inf if diff_sq > 0 else -math.inf

    def _pen_exact(n_q: tuple[Fraction, Fraction, Fraction]) -> float | object:
        max_c = max(abs(n_q[0]), abs(n_q[1]), abs(n_q[2]))
        if max_c == 0:
            return math.inf
        ns = (n_q[0] / max_c, n_q[1] / max_c, n_q[2] / max_c)
        box_minus_centre = sum(
            hb_q[k] * abs(_dot_exact(box_axes_q[k], ns)) for k in range(3)
        ) - abs(_dot_exact(bc_c_q, ns))
        num_s = box_minus_centre + hl_q * abs(ns[2])
        if _pen_lt_neg_tol(num_s, ns):
            return sep_sentinel
        return _eval_pen_from_ns(num_s, ns)

    def _scale_vec_q(
        v_q: tuple[Fraction, Fraction, Fraction],
    ) -> tuple[Fraction, Fraction, Fraction]:
        m = max(abs(v_q[0]), abs(v_q[1]), abs(v_q[2]))
        return v_q if m == 0 else (v_q[0] / m, v_q[1] / m, v_q[2] / m)

    def _sgn_q_sqrt(p: Fraction, q: Fraction, k2: Fraction) -> int:
        """Exact sign (-1, 0, 1) of ``p + q * sqrt(k2)`` for ``k2 > 0``."""
        if q == 0:
            return (p > 0) - (p < 0)
        if p == 0:
            return (q > 0) - (q < 0)
        if (p > 0) == (q > 0):
            return 1 if p > 0 else -1
        diff = p * p - q * q * k2
        if diff == 0:
            return 0
        return (1 if p > 0 else -1) if diff > 0 else (1 if q > 0 else -1)

    def _min_pen_circle(
        v1_q: tuple[Fraction, Fraction, Fraction],
        v2_q: tuple[Fraction, Fraction, Fraction],
        *,
        vertex_k2: Fraction | None = None,
    ) -> float | object:
        a_proj = [(_dot_exact(ax, v1_q), _dot_exact(ax, v2_q)) for ax in box_axes_q]
        active_axes = [
            (hb_q[k], a_proj[k][0], a_proj[k][1])
            for k in range(3)
            if a_proj[k][0] != 0 or a_proj[k][1] != 0
        ]
        bc_u = _dot_exact(bc_c_q, v1_q)
        bc_v = _dot_exact(bc_c_q, v2_q)
        z1, z2 = v1_q[2], v2_q[2]
        g11 = _dot_exact(v1_q, v1_q)
        g12 = _dot_exact(v1_q, v2_q)
        g22 = _dot_exact(v2_q, v2_q)
        separated = False

        if vertex_k2 is not None:
            # On v1=(kx, ky, 0), v2=(0, 0, 1), each open cone in u > 0 is linear in
            # (K*u, v), so the exact unconstrained minimum lies in Q(sqrt(vertex_k2)).
            slopes = sorted(
                {-pu / pv for pu, pv in (*a_proj, (f0, f1), (bc_u, bc_v)) if pv != 0}
            )
            sample_vs = [
                slopes[0] - f1,
                *((slopes[i] + slopes[i + 1]) / 2 for i in range(len(slopes) - 1)),
                slopes[-1] + f1,
            ]
            for v_m in sample_vs:
                s_axes = [1 if pu + v_m * pv > 0 else -1 for _, pu, pv in active_axes]
                bc_val = bc_u + v_m * bc_v
                s_bc = (bc_val > 0) - (bc_val < 0)
                s_z = (v_m > 0) - (v_m < 0)
                c_u = (
                    sum(
                        hb_k * s_k * pu
                        for (hb_k, pu, _), s_k in zip(active_axes, s_axes, strict=True)
                    )
                    - s_bc * bc_u
                )
                c_v = (
                    sum(
                        hb_k * s_k * pv
                        for (hb_k, _, pv), s_k in zip(active_axes, s_axes, strict=True)
                    )
                    - s_bc * bc_v
                    + s_z * hl_q
                )
                if _sgn_q_sqrt(-c_u, -r_q, vertex_k2) <= 0:
                    continue
                if s_z != 0 and ((-c_v > 0) - (-c_v < 0)) != s_z:
                    continue
                if any(
                    _sgn_q_sqrt(
                        pu * (-c_u) - pv * c_v * vertex_k2,
                        -pu * r_q,
                        vertex_k2,
                    )
                    != s_k
                    for (_, pu, pv), s_k in zip(active_axes, s_axes, strict=True)
                ):
                    continue
                if (
                    s_bc != 0
                    and _sgn_q_sqrt(
                        bc_u * (-c_u) - bc_v * c_v * vertex_k2,
                        -bc_u * r_q,
                        vertex_k2,
                    )
                    != s_bc
                ):
                    continue
                if tol_q < 0 or (
                    _sgn_q_sqrt(
                        c_u * c_u + vertex_k2 * (r_q * r_q + c_v * c_v - tol_q * tol_q),
                        2 * r_q * c_u,
                        vertex_k2,
                    )
                    > 0
                ):
                    return sep_sentinel
        else:
            # On general (tilted rim-vs-edge) great circles, each open cone
            # n(s) = (1 - s) * a + s * b for s in (0, 1) has linear L(s) and
            # quadratic Q(s), G(s), so exact separation reduces to Sturm
            # root isolation on polynomials of degree <= 4.
            ray_set: set[tuple[Fraction, Fraction]] = {(f1, f0), (f0, f1)}
            for pu, pv in (*a_proj, (z1, z2), (bc_u, bc_v)):
                if pu == 0 and pv == 0:
                    continue
                rx, ry = pv, -pu
                if ry < 0 or (ry == 0 and rx < 0):
                    rx, ry = -rx, -ry
                rm = max(abs(rx), abs(ry))
                ray_set.add((rx / rm, ry / rm))
            rays = sorted(
                ray_set,
                key=lambda ray: (0, f0) if ray[1] == 0 else (1, -ray[0] / ray[1]),
            )
            r2 = r_q * r_q
            t2 = tol_q * tol_q
            for idx in range(len(rays)):
                a_ray = rays[idx]
                b_ray = (
                    rays[idx + 1] if idx + 1 < len(rays) else (-rays[0][0], -rays[0][1])
                )
                mid_u = a_ray[0] + b_ray[0]
                mid_v = a_ray[1] + b_ray[1]
                c_u = f0
                c_v = f0
                for hb_k, pu, pv in active_axes:
                    s_k = 1 if mid_u * pu + mid_v * pv > 0 else -1
                    c_u += hb_k * s_k * pu
                    c_v += hb_k * s_k * pv
                bc_mid = mid_u * bc_u + mid_v * bc_v
                s_bc = (bc_mid > 0) - (bc_mid < 0)
                c_u -= s_bc * bc_u
                c_v -= s_bc * bc_v
                z_mid = mid_u * z1 + mid_v * z2
                s_z = (z_mid > 0) - (z_mid < 0)
                c_u += s_z * hl_q * z1
                c_v += s_z * hl_q * z2
                l0 = c_u * a_ray[0] + c_v * a_ray[1]
                l1 = (c_u * b_ray[0] + c_v * b_ray[1]) - l0
                l_min = l0 if l1 >= 0 else l0 + l1
                if tol_q >= 0 and l_min >= 0:
                    continue
                na = (
                    a_ray[0] * v1_q[0] + a_ray[1] * v2_q[0],
                    a_ray[0] * v1_q[1] + a_ray[1] * v2_q[1],
                    a_ray[0] * z1 + a_ray[1] * z2,
                )
                nb = (
                    b_ray[0] * v1_q[0] + b_ray[1] * v2_q[0],
                    b_ray[0] * v1_q[1] + b_ray[1] * v2_q[1],
                    b_ray[0] * z1 + b_ray[1] * z2,
                )
                dn = (nb[0] - na[0], nb[1] - na[1], nb[2] - na[2])
                q0 = na[0] * na[0] + na[1] * na[1]
                q1 = 2 * (na[0] * dn[0] + na[1] * dn[1])
                q2 = dn[0] * dn[0] + dn[1] * dn[1]
                if tol_q >= 0 and r_q > 0:
                    # L(s) = l0 + l1*s is linear, so {s in [0, 1] : L(s) <= 0} is a
                    # single sub-interval [s_lo, s_hi]. If f(s) = r^2*Q(s) - L(s)^2 >= 0
                    # across [s_lo, s_hi], then L(s) + r*sqrt(Q(s)) >= 0 >= -tol*sqrt(G(s))
                    # for all s in (0, 1), proving no separating axis lies in this cone.
                    l_end = l0 + l1
                    c0 = r2 * q0 - l0 * l0
                    c1 = r2 * q1 - 2 * l0 * l1
                    c2 = r2 * q2 - l1 * l1
                    if l0 <= 0 and l_end <= 0:
                        s_lo, s_hi = f0, f1
                        ends_ok = c0 >= 0 and c0 + c1 + c2 >= 0
                    elif l0 < 0:
                        # l_end > 0 implies l1 > 0; at s_hi = -l0/l1, L(s_hi)=0 so f(s_hi)>=0.
                        s_lo, s_hi = f0, -l0 / l1
                        ends_ok = c0 >= 0
                    else:
                        # l0 > 0 and l_end < 0 implies l1 < 0; at s_lo = -l0/l1, L(s_lo)=0.
                        s_lo, s_hi = -l0 / l1, f1
                        ends_ok = c0 + c1 + c2 >= 0
                    if ends_ok and (
                        c2 <= 0
                        or -c1 <= 2 * c2 * s_lo
                        or -c1 >= 2 * c2 * s_hi
                        or c1 * c1 - 4 * c2 * c0 <= 0
                    ):
                        continue
                g0 = q0 + na[2] * na[2]
                g1 = q1 + 2 * na[2] * dn[2]
                g2 = q2 + dn[2] * dn[2]
                if _cone_has_sep_exact(
                    (l0, l1),
                    (l0 * l0, 2 * l0 * l1, l1 * l1),
                    (r2 * q0, r2 * q1, r2 * q2),
                    (t2 * g0, t2 * g1, t2 * g2),
                    r_is_zero=(r_q == 0),
                    tol_q=tol_q,
                ):
                    return sep_sentinel

        def eval_uv(u: Fraction, v: Fraction) -> float:
            nonlocal separated
            nx = u * v1_q[0] + v * v2_q[0]
            ny = u * v1_q[1] + v * v2_q[1]
            nz = u * z1 + v * z2
            max_c = max(abs(nx), abs(ny), abs(nz))
            if max_c == 0:
                return math.inf
            us = u / max_c
            vs = v / max_c
            ns = (nx / max_c, ny / max_c, nz / max_c)
            box_ext = sum(hb_k * abs(us * pu + vs * pv) for hb_k, pu, pv in active_axes)
            num_s = box_ext - abs(us * bc_u + vs * bc_v) + hl_q * abs(ns[2])
            if _pen_lt_neg_tol(num_s, ns):
                separated = True
                return -math.inf
            return _eval_pen_from_ns(num_s, ns)

        def eval_angle(theta: float) -> float:
            return eval_uv(Fraction(math.cos(theta)), Fraction(math.sin(theta)))

        best_c = eval_uv(f1, f0)
        if separated:
            return sep_sentinel
        cand_v = eval_uv(f0, f1)
        if separated:
            return sep_sentinel
        best_c = min(best_c, cand_v)
        cuts = [0.0, math.pi]
        for pu, pv in (*a_proj, (z1, z2), (bc_u, bc_v)):
            ab_scale = max(abs(pu), abs(pv))
            if ab_scale == 0:
                continue
            cand_v = eval_uv(pv, -pu)
            if separated:
                return sep_sentinel
            best_c = min(best_c, cand_v)
            af, bf = float(pu / ab_scale), float(pv / ab_scale)
            cuts.append(math.atan2(-af, bf) % math.pi)
        if z1 != 0 or z2 != 0:
            u_ext = g22 * z1 - g12 * z2
            v_ext = g11 * z2 - g12 * z1
            ext_scale = max(abs(u_ext), abs(v_ext))
            if ext_scale != 0:
                cand_v = eval_uv(u_ext, v_ext)
                if separated:
                    return sep_sentinel
                best_c = min(best_c, cand_v)
                cuts.append(
                    math.atan2(float(v_ext / ext_scale), float(u_ext / ext_scale))
                    % math.pi
                )
        if is_disjoint:
            # Exact cone and ray checks above already ruled out separation;
            # caller returns 0.0 for disjoint cylinders without using depth.
            return 0.0
        can_float_search = False
        if tol_q >= 0:
            try:
                v1x_f, v1y_f = float(v1_q[0]), float(v1_q[1])
                v2x_f, v2y_f = float(v2_q[0]), float(v2_q[1])
                z1_f, z2_f = float(z1), float(z2)
                bc_u_f, bc_v_f = float(bc_u), float(bc_v)
                r_f, hl_f = float(r_q), float(hl_q)
                axes_f = [
                    (float(hb_k), float(pu), float(pv)) for hb_k, pu, pv in active_axes
                ]
                fvals = [
                    v1x_f,
                    v1y_f,
                    v2x_f,
                    v2y_f,
                    z1_f,
                    z2_f,
                    bc_u_f,
                    bc_v_f,
                    r_f,
                    hl_f,
                    *(x for triple in axes_f for x in triple),
                ]
                can_float_search = all(
                    math.isfinite(x) and (x == 0.0 or 1e-100 <= abs(x) <= 1e100)
                    for x in fvals
                )
            except OverflowError:
                can_float_search = False

        def eval_angle_search(theta: float) -> float:
            if can_float_search:
                u_f = math.cos(theta)
                v_f = math.sin(theta)
                nx_a, nx_b = u_f * v1x_f, v_f * v2x_f
                ny_a, ny_b = u_f * v1y_f, v_f * v2y_f
                nz_a, nz_b = u_f * z1_f, v_f * z2_f
                nx_f = nx_a + nx_b
                ny_f = ny_a + ny_b
                nz_f = nz_a + nz_b
                n_len_f = math.hypot(nx_f, ny_f, nz_f)
                n_err_scale = math.hypot(
                    abs(nx_a) + abs(nx_b),
                    abs(ny_a) + abs(ny_b),
                    abs(nz_a) + abs(nz_b),
                )
                if (
                    math.isfinite(n_len_f)
                    and math.isfinite(n_err_scale)
                    and n_len_f > 1e-4 * n_err_scale
                ):
                    box_ext_f = 0.0
                    box_scale_f = 0.0
                    for hb_f, pu_f, pv_f in axes_f:
                        pa, pb = u_f * pu_f, v_f * pv_f
                        box_ext_f += hb_f * abs(pa + pb)
                        box_scale_f += hb_f * (abs(pa) + abs(pb))
                    bc_a, bc_b = u_f * bc_u_f, v_f * bc_v_f
                    bc_abs_f = abs(bc_a + bc_b)
                    hl_abs_f = hl_f * abs(nz_f)
                    r_xy_f = r_f * math.hypot(nx_f, ny_f)
                    total_f = box_ext_f - bc_abs_f + hl_abs_f + r_xy_f
                    term_scale = max(
                        box_scale_f,
                        abs(bc_a) + abs(bc_b),
                        hl_f * (abs(nz_a) + abs(nz_b)),
                        r_f * math.hypot(abs(nx_a) + abs(nx_b), abs(ny_a) + abs(ny_b)),
                    )
                    if (
                        math.isfinite(total_f)
                        and math.isfinite(term_scale)
                        and total_f > 1e-4 * term_scale
                    ):
                        out = total_f / n_len_f
                        if math.isfinite(out):
                            return out
            return eval_angle(theta)

        cuts.sort()
        samples: list[float] = []
        for idx in range(len(cuts) - 1):
            lo, hi = cuts[idx], cuts[idx + 1]
            if hi <= lo:
                continue
            for sub in range(4):
                samples.append(lo + (hi - lo) * (sub / 4.0))
        samples.append(math.pi)
        vals: list[tuple[float, float]] = []
        for theta in samples:
            val = eval_angle_search(theta)
            if separated:
                return sep_sentinel
            vals.append((theta, val))
        if not can_float_search:
            best_c = min(best_c, min(val for _, val in vals))
        phi = (math.sqrt(5.0) - 1.0) * 0.5
        count = len(vals) - 1
        for idx in range(count):
            prev_val = vals[(idx - 1) % count][1]
            cur_val = vals[idx][1]
            next_val = vals[(idx + 1) % count][1]
            if not math.isfinite(cur_val):
                continue
            scale_ref = max(
                abs(v) for v in (prev_val, cur_val, next_val) if math.isfinite(v)
            )
            val_tol = 1e-11 * scale_ref if can_float_search else 1e-12 * scale_ref
            prev_ok = (not math.isfinite(prev_val) and prev_val > 0) or (
                math.isfinite(prev_val) and cur_val <= prev_val + val_tol
            )
            next_ok = (not math.isfinite(next_val) and next_val > 0) or (
                math.isfinite(next_val) and cur_val <= next_val + val_tol
            )
            if prev_ok and next_ok:
                a = vals[idx - 1][0] if idx > 0 else vals[-2][0] - math.pi
                b = vals[idx + 1][0]
                c = b - phi * (b - a)
                d = a + phi * (b - a)
                fc = eval_angle_search(c)
                if separated:
                    return sep_sentinel
                fd = eval_angle_search(d)
                if separated:
                    return sep_sentinel
                for _ in range(64):
                    if c <= a or d >= b:
                        break
                    if fc == -math.inf or fd == -math.inf:
                        break
                    if math.isnan(fc) or math.isnan(fd):
                        if not can_float_search:
                            if math.isfinite(fc):
                                best_c = min(best_c, fc)
                            if math.isfinite(fd):
                                best_c = min(best_c, fd)
                        break
                    if fc == math.inf and fd == math.inf:
                        break
                    if fc == math.inf:
                        a, c, fc = c, d, fd
                        d = a + phi * (b - a)
                        fd = eval_angle_search(d)
                        if separated:
                            return sep_sentinel
                        continue
                    if fd == math.inf:
                        b, d, fd = d, c, fc
                        c = b - phi * (b - a)
                        fc = eval_angle_search(c)
                        if separated:
                            return sep_sentinel
                        continue
                    if fc < fd:
                        b, d, fd = d, c, fc
                        c = b - phi * (b - a)
                        fc = eval_angle_search(c)
                        if separated:
                            return sep_sentinel
                    else:
                        a, c, fc = c, d, fd
                        d = a + phi * (b - a)
                        fd = eval_angle_search(d)
                        if separated:
                            return sep_sentinel
                if can_float_search:
                    # Confirm winning bracket points with exact Fraction math.
                    exact_cur = eval_angle(vals[idx][0])
                    if separated:
                        return sep_sentinel
                    if math.isfinite(exact_cur):
                        best_c = min(best_c, exact_cur)
                    fc_exact = eval_angle(c)
                    if separated:
                        return sep_sentinel
                    if math.isfinite(fc_exact):
                        best_c = min(best_c, fc_exact)
                    fd_exact = eval_angle(d)
                    if separated:
                        return sep_sentinel
                    if math.isfinite(fd_exact):
                        best_c = min(best_c, fd_exact)
                else:
                    if math.isfinite(cur_val):
                        best_c = min(best_c, cur_val)
                    if math.isfinite(fc):
                        best_c = min(best_c, fc)
                    if math.isfinite(fd):
                        best_c = min(best_c, fd)
        return best_c

    first = _pen_exact((f0, f0, f1))
    if first is sep_sentinel:
        return None
    best: float = first  # type: ignore[assignment]
    for axis_q in box_axes_q:
        cand = _pen_exact(axis_q)
        if cand is sep_sentinel:
            return None
        best = min(best, cand)  # type: ignore[type-var]
        cross_q = (-axis_q[1], axis_q[0], f0)
        if cross_q[0] != 0 or cross_q[1] != 0:
            cand = _pen_exact(cross_q)
            if cand is sep_sentinel:
                return None
            best = min(best, cand)  # type: ignore[type-var]
    if d2_sq > 0:
        cand = _pen_exact((closest_q[0], closest_q[1], f0))
        if cand is sep_sentinel:
            return None
        best = min(best, cand)  # type: ignore[type-var]
    for edge_q in box_axes_q:
        edge_norm_sq = _dot_exact(edge_q, edge_q)
        if edge_norm_sq == 0:
            continue
        ref_q = (
            (f0, f0, f1)
            if edge_q[2] * edge_q[2] * 100 < 81 * edge_norm_sq
            else (f1, f0, f0)
        )
        v1_q = _scale_vec_q(_cross_exact(edge_q, ref_q))
        if edge_q[2] == 0:
            edge_k2 = v1_q[0] * v1_q[0] + v1_q[1] * v1_q[1]
            cand = _min_pen_circle(v1_q, (f0, f0, f1), vertex_k2=edge_k2)
        else:
            v2_q = _scale_vec_q(_cross_exact(edge_q, v1_q))
            cand = _min_pen_circle(v1_q, v2_q)
        if cand is sep_sentinel:
            return None
        best = min(best, cand)  # type: ignore[type-var]
    seen_azimuths: set[tuple[Fraction, Fraction]] = set()
    for corner_q in corners_q:
        cx, cy = corner_q[0], corner_q[1]
        if cx == 0 and cy == 0:
            continue
        if cx < 0 or (cx == 0 and cy < 0):
            cx, cy = -cx, -cy
        g = max(abs(cx), abs(cy))
        key = (cx / g, cy / g)
        if key in seen_azimuths:
            continue
        seen_azimuths.add(key)
        k2 = key[0] * key[0] + key[1] * key[1]
        cand = _min_pen_circle((key[0], key[1], f0), (f0, f0, f1), vertex_k2=k2)
        if cand is sep_sentinel:
            return None
        best = min(best, cand)  # type: ignore[type-var]
    return 0.0 if is_disjoint else max(0.0, best)


def _cylinder_box_contact_depth(
    centre: tuple[float, float, float],
    radius: float,
    half_len: float,
    quat: tuple[float, float, float, float],
    box: dict[str, Any],
    tol: float = _CONTACT_TOL,
    *,
    _pose_err: float = 0.0,
    _defer_exact: bool = False,
    _exact_quats: bool = True,
    _qaf_exact: tuple[float, float, float, float] | None = None,
) -> float | None | object:
    """Cylinder-vs-OBB contact test with minimum translation penetration depth.

    Checks exact slab intersection first, then minimizes directional penetration
    over the cylinder axis, the three box face normals, the three edge-cross
    radial axes, the projected radial axis, the great circles perpendicular to
    each box edge (rim-vs-edge), and the unique box-corner azimuth great circles
    (rim-vs-vertex).
    """
    bc_raw = box["centre"]
    bsize_raw = box["size"]
    bquat_raw = box.get("quat", (1.0, 0.0, 0.0, 0.0))
    c_vals = _safe_vec(centre, 3)
    r_f = _safe_float(radius)
    hl_f = _safe_float(half_len)
    q_vals = _safe_vec(quat, 4)
    bc_vals = _safe_vec(bc_raw, 3)
    bs_vals = _safe_vec(bsize_raw, 3)
    bq_vals = _safe_vec(bquat_raw, 4)
    tol_f = _safe_float(tol)
    if (
        r_f is None
        or hl_f is None
        or tol_f is None
        or c_vals is None
        or q_vals is None
        or bc_vals is None
        or bs_vals is None
        or bq_vals is None
    ):
        return None
    cf: tuple[float, float, float] = c_vals  # type: ignore[assignment]
    qaf_raw: tuple[float, float, float, float] = q_vals  # type: ignore[assignment]
    bcf: tuple[float, float, float] = bc_vals  # type: ignore[assignment]
    bsf: tuple[float, float, float] = bs_vals  # type: ignore[assignment]
    qbf_raw: tuple[float, float, float, float] = bq_vals  # type: ignore[assignment]
    if r_f < 0.0 or hl_f < 0.0 or any(s < 0.0 for s in bsf):
        return None
    qaf_exact = qaf_raw if any(qaf_raw) else (1.0, 0.0, 0.0, 0.0)
    qbf_exact = qbf_raw if any(qbf_raw) else (1.0, 0.0, 0.0, 0.0)
    qaf_upright = _qaf_exact if _qaf_exact is not None else qaf_exact

    def _exact_or_defer() -> float | None | object:
        if _defer_exact:
            return _POSE_NEEDS_EXACT
        return _cylinder_box_contact_depth_exact(
            cf, r_f, hl_f, qaf_exact, bcf, bsf, qbf_exact, tol_f
        )

    if not math.isfinite(_pose_err) or _pose_err < 0.0:
        return _exact_or_defer()
    qf = _normalize_quat_float(qaf_raw)
    bqf = _normalize_quat_float(qbf_raw)
    hb = (0.5 * bsf[0], 0.5 * bsf[1], 0.5 * bsf[2])
    inv_c = quat_conj(qf)
    rel_world = (bcf[0] - cf[0], bcf[1] - cf[1], bcf[2] - cf[2])
    bc_c = quat_rotate(inv_c, rel_world)
    box_axes_c = (
        quat_rotate(inv_c, quat_rotate(bqf, (1.0, 0.0, 0.0))),
        quat_rotate(inv_c, quat_rotate(bqf, (0.0, 1.0, 0.0))),
        quat_rotate(inv_c, quat_rotate(bqf, (0.0, 0.0, 1.0))),
    )
    rel_err = 6.0 * (
        max(abs(_two_sum_err(bcf[i], -cf[i])) for i in range(3)) + _pose_err
    )
    if (
        not _quat_needs_exact(qaf_raw, qf)
        and not _quat_needs_exact(qbf_raw, bqf)
        and not _has_subnormal(
            (
                *cf,
                r_f,
                hl_f,
                *qaf_raw,
                *qf,
                *bcf,
                *bsf,
                *qbf_raw,
                *bqf,
                tol_f,
                *rel_world,
                *bc_c,
                *hb,
            )
        )
        and all(math.isfinite(v) for v in (*rel_world, *bc_c, *hb))
        and math.isfinite(rel_err)
        and max(abs(v) for v in (*cf, r_f, hl_f, *bcf, *bsf, tol_f)) <= 1e6
        and all(2.0 * hb[i] == bsf[i] for i in range(3))
    ):
        direct = _cylinder_box_contact_depth_scaled(
            r_f,
            hl_f,
            bc_c,
            hb,
            box_axes_c,
            tol_f,
            quats=(qaf_upright, qbf_exact),
            rel_err=rel_err,
            exact_quats=_exact_quats,
        )
        if direct is not _CYL_OVERFLOW:
            return direct
    return _exact_or_defer()


def _dot_exact(
    a: tuple[Fraction, Fraction, Fraction], b: tuple[Fraction, Fraction, Fraction]
) -> Fraction:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross_exact(
    a: tuple[Fraction, Fraction, Fraction], b: tuple[Fraction, Fraction, Fraction]
) -> tuple[Fraction, Fraction, Fraction]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _capsule_box_contact_depth_from_fractions(
    p0_f: tuple[Fraction, Fraction, Fraction],
    p1_f: tuple[Fraction, Fraction, Fraction],
    r_f: Fraction,
    box: dict[str, Any],
    tol: float,
) -> float | None:
    """Exact Fraction capsule-vs-OBB depth for both disjoint and intersecting axes."""
    parsed = _box_fractions(box)
    if parsed is None:
        return None
    bcf, bsf, qbf_exact = parsed
    excess = _segment_box_excess_fraction(p0_f, p1_f, bcf, bsf, qbf_exact)
    if excess != (Fraction(0), Fraction(0), Fraction(0)):
        return _radius_minus_excess_depth(r_f, excess, Fraction(tol))
    bc_f = (Fraction(bcf[0]), Fraction(bcf[1]), Fraction(bcf[2]))
    hb_f = (Fraction(bsf[0]) / 2, Fraction(bsf[1]) / 2, Fraction(bsf[2]) / 2)
    q_f = (
        Fraction(qbf_exact[0]),
        Fraction(qbf_exact[1]),
        Fraction(qbf_exact[2]),
        Fraction(qbf_exact[3]),
    )
    return _capsule_box_core_sat_exact(p0_f, p1_f, r_f, bc_f, hb_f, q_f, tol)


def _capsule_box_contact_depth_exact(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    radius: float,
    bc: Sequence[float],
    bsize: Sequence[float],
    bquat: tuple[float, float, float, float],
    tol: float,
) -> float | None:
    """Exact rational capsule-vs-OBB depth for disjoint and intersecting axes."""
    p0_f = (Fraction(float(p0[0])), Fraction(float(p0[1])), Fraction(float(p0[2])))
    p1_f = (Fraction(float(p1[0])), Fraction(float(p1[1])), Fraction(float(p1[2])))
    bc_vals = (float(bc[0]), float(bc[1]), float(bc[2]))
    bsize_vals = (float(bsize[0]), float(bsize[1]), float(bsize[2]))
    bquat_vals = (
        float(bquat[0]),
        float(bquat[1]),
        float(bquat[2]),
        float(bquat[3]),
    )
    r_f = Fraction(float(radius))
    excess = _segment_box_excess_fraction(p0_f, p1_f, bc_vals, bsize_vals, bquat_vals)
    if excess != (Fraction(0), Fraction(0), Fraction(0)):
        return _radius_minus_excess_depth(r_f, excess, Fraction(tol))
    bc_f = (Fraction(bc_vals[0]), Fraction(bc_vals[1]), Fraction(bc_vals[2]))
    hb_f = (
        Fraction(bsize_vals[0]) / 2,
        Fraction(bsize_vals[1]) / 2,
        Fraction(bsize_vals[2]) / 2,
    )
    q_f = (
        Fraction(bquat_vals[0]),
        Fraction(bquat_vals[1]),
        Fraction(bquat_vals[2]),
        Fraction(bquat_vals[3]),
    )
    return _capsule_box_core_sat_exact(p0_f, p1_f, r_f, bc_f, hb_f, q_f, tol)


def _capsule_box_core_sat_exact(
    p0_f: tuple[Fraction, Fraction, Fraction],
    p1_f: tuple[Fraction, Fraction, Fraction],
    r_f: Fraction,
    bc_f: tuple[Fraction, Fraction, Fraction],
    hb_f: tuple[Fraction, Fraction, Fraction],
    q_f: tuple[Fraction, Fraction, Fraction, Fraction],
    tol: float,
) -> float | None:
    from livingproof_sim_gazebo.realization import _quat_rotate_rational

    mid_f = (
        (p0_f[0] + p1_f[0]) / 2,
        (p0_f[1] + p1_f[1]) / 2,
        (p0_f[2] + p1_f[2]) / 2,
    )
    ha_f = (
        (p1_f[0] - p0_f[0]) / 2,
        (p1_f[1] - p0_f[1]) / 2,
        (p1_f[2] - p0_f[2]) / 2,
    )
    delta_f = (bc_f[0] - mid_f[0], bc_f[1] - mid_f[1], bc_f[2] - mid_f[2])
    basis = (
        (Fraction(1), Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(0), Fraction(1)),
    )
    if q_f == (Fraction(1), Fraction(0), Fraction(0), Fraction(0)):
        baxes_f = basis
    else:
        baxes_f = tuple(_quat_rotate_rational(q_f, e) for e in basis)
    candidates: list[tuple[tuple[Fraction, Fraction, Fraction], bool]] = [
        (ba, False) for ba in baxes_f
    ]
    if ha_f != (Fraction(0), Fraction(0), Fraction(0)):
        for ba in baxes_f:
            ea = _cross_exact(ha_f, ba)
            if ea != (Fraction(0), Fraction(0), Fraction(0)):
                candidates.append((ea, True))
    tol_f = Fraction(tol)
    r_tol = r_f + tol_f
    best = math.inf
    saw_axis = False
    for axis, is_edge_cross in candidates:
        axis_norm_sq = _dot_exact(axis, axis)
        box_proj = (
            hb_f[0] * abs(_dot_exact(baxes_f[0], axis))
            + hb_f[1] * abs(_dot_exact(baxes_f[1], axis))
            + hb_f[2] * abs(_dot_exact(baxes_f[2], axis))
        )
        cap_proj = Fraction(0) if is_edge_cross else abs(_dot_exact(ha_f, axis))
        num = box_proj + cap_proj - abs(_dot_exact(delta_f, axis))
        saw_axis = True
        if num < 0:
            if r_tol < 0 or num * num > r_tol * r_tol * axis_norm_sq:
                return None
            if num * num >= r_f * r_f * axis_norm_sq:
                best = 0.0
                continue
        elif r_tol < 0 and num * num < r_tol * r_tol * axis_norm_sq:
            return None
        if best == 0.0:
            continue
        max_c = max(abs(axis[0]), abs(axis[1]), abs(axis[2]))
        axis_s = (axis[0] / max_c, axis[1] / max_c, axis[2] / max_c)
        axis_s_norm_sq = _dot_exact(axis_s, axis_s)
        denom_s = math.sqrt(float(axis_s_norm_sq))
        denom_f = Fraction(denom_s)
        if num < 0:
            num_s = num / max_c
            diff_sq = r_f * r_f * axis_s_norm_sq - num_s * num_s
            denom_term = (r_f * denom_f - num_s) * denom_f
            r_float = _fraction_to_float(r_f)
            try:
                pen = max(0.0, min(r_float, float(diff_sq / denom_term)))
            except OverflowError:
                pen = r_float
        else:
            try:
                pen = float((num / max_c) / denom_f + r_f)
            except OverflowError:
                pen = math.inf
        best = min(best, pen)
    if not saw_axis:
        return None
    return max(0.0, best)


def _capsule_box_contact_depth(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    radius: float,
    box: dict[str, Any],
    tol: float = _CONTACT_TOL,
    *,
    _pose_err: float = 0.0,
    _defer_exact: bool = False,
) -> float | None | object:
    """Capsule-vs-OBB contact test with exact minimum translation penetration depth.

    Outside the box core, depth is ``radius - segment_box_distance``. When the
    capsule axis touches or intersects the box, ``Box (+) (-segment)`` is a
    zonotope generated by the three box axes and the segment direction, so all
    face normals lie in the box axes and their cross products with the segment.
    """
    bc_raw = box["centre"]
    bsize_raw = box["size"]
    raw_bquat = box.get("quat", (1.0, 0.0, 0.0, 0.0))
    bc_vals = _safe_vec(bc_raw, 3)
    bs_vals = _safe_vec(bsize_raw, 3)
    bq_vals = _safe_vec(raw_bquat, 4)
    p0_vals = _safe_vec(p0, 3)
    p1_vals = _safe_vec(p1, 3)
    r_f = _safe_float(radius)
    tol_f = _safe_float(tol)
    if (
        r_f is None
        or tol_f is None
        or bc_vals is None
        or bs_vals is None
        or bq_vals is None
        or p0_vals is None
        or p1_vals is None
    ):
        return None
    bc: tuple[float, float, float] = bc_vals  # type: ignore[assignment]
    bsize: tuple[float, float, float] = bs_vals  # type: ignore[assignment]
    p0f: tuple[float, float, float] = p0_vals  # type: ignore[assignment]
    p1f: tuple[float, float, float] = p1_vals  # type: ignore[assignment]
    if r_f < 0.0 or any(s < 0.0 for s in bsize):
        return None
    bq_exact: tuple[float, float, float, float] = (
        bq_vals if any(bq_vals) else (1.0, 0.0, 0.0, 0.0)  # type: ignore[assignment]
    )
    bquat = _normalize_quat_float(bq_vals)  # type: ignore[arg-type]
    norm_box = {**box, "centre": bc, "size": bsize, "quat": bq_exact}

    def _exact_from_frac() -> float | None | object:
        if _defer_exact:
            return _POSE_NEEDS_EXACT
        return _capsule_box_contact_depth_from_fractions(
            (Fraction(p0f[0]), Fraction(p0f[1]), Fraction(p0f[2])),
            (Fraction(p1f[0]), Fraction(p1f[1]), Fraction(p1f[2])),
            Fraction(r_f),
            norm_box,
            tol_f,
        )

    def _core_exact() -> float | None | object:
        if _defer_exact:
            return _POSE_NEEDS_EXACT
        return _capsule_box_contact_depth_exact(
            p0f, p1f, r_f, bc, bsize, bq_exact, tol_f
        )

    if not math.isfinite(_pose_err) or _pose_err < 0.0:
        return _exact_from_frac()

    dist, seg_err = _segment_box_distance_with_err(p0f, p1f, norm_box)
    if not math.isfinite(dist):
        return _exact_from_frac()
    if dist > 0.0:
        r_tol = r_f + tol_f
        err_rt = abs(_two_sum_err(r_f, tol_f))
        total_seg_err = seg_err + 2.0 * _pose_err
        if (
            not math.isfinite(r_tol)
            or not math.isfinite(err_rt)
            or not math.isfinite(total_seg_err)
            or max(abs(r_f), abs(tol_f)) > 1e6
            or abs(dist - r_tol) <= 4.0 * (err_rt + total_seg_err)
            or _has_subnormal((r_f, tol_f, dist))
        ):
            return _exact_from_frac()
        if dist > r_tol:
            return None
        depth = r_f - dist
        err_depth = abs(_two_sum_err(r_f, -dist))
        depth_err = total_seg_err + err_depth if math.isfinite(err_depth) else math.inf
        if (
            not math.isfinite(depth)
            or not math.isfinite(depth_err)
            or (
                depth_err > 0.0
                and (
                    abs(depth) <= 4.0 * depth_err
                    or (depth > 0.0 and 4.0 * depth_err > 1e-10 * depth)
                )
            )
        ):
            return _exact_from_frac()
        return max(0.0, depth)
    if seg_err > 0.0:
        return _exact_from_frac()

    hb = (0.5 * bsize[0], 0.5 * bsize[1], 0.5 * bsize[2])
    hp0 = (0.5 * p0f[0], 0.5 * p0f[1], 0.5 * p0f[2])
    hp1 = (0.5 * p1f[0], 0.5 * p1f[1], 0.5 * p1f[2])
    if (
        _quat_needs_exact(bq_vals, bquat)  # type: ignore[arg-type]
        or _has_subnormal((*bc, *bsize, *p0f, *p1f, r_f, tol_f))
        or max(abs(v) for v in (*bc, *bsize, *p0f, *p1f, r_f, tol_f)) > 1e6
        or any(
            2.0 * hb[i] != bsize[i] or 2.0 * hp0[i] != p0f[i] or 2.0 * hp1[i] != p1f[i]
            for i in range(3)
        )
    ):
        return _core_exact()

    mid = (hp0[0] + hp1[0], hp0[1] + hp1[1], hp0[2] + hp1[2])
    half_axis = (hp1[0] - hp0[0], hp1[1] - hp0[1], hp1[2] - hp0[2])
    delta = (bc[0] - mid[0], bc[1] - mid[1], bc[2] - mid[2])
    if not all(math.isfinite(v) for v in (*mid, *half_axis, *delta)) or _has_subnormal(
        (*mid, *half_axis, *delta)
    ):
        return _core_exact()
    half_axis_err = (
        max(abs(_two_sum_err(hp1[i], -hp0[i])) for i in range(3)) + 2.0 * _pose_err
    )
    coord_err = (
        max(
            max(
                abs(_two_sum_err(hp0[i], hp1[i])),
                abs(_two_sum_err(hp1[i], -hp0[i])),
                abs(_two_sum_err(bc[i], -mid[i])),
            )
            for i in range(3)
        )
        + _pose_err
    )
    if not (math.isfinite(half_axis_err) and math.isfinite(coord_err)):
        return _core_exact()
    box_axes = (
        quat_rotate(bquat, (1.0, 0.0, 0.0)),
        quat_rotate(bquat, (0.0, 1.0, 0.0)),
        quat_rotate(bquat, (0.0, 0.0, 1.0)),
    )
    candidates: list[tuple[tuple[float, float, float], bool, float]] = [
        (baxis, False, 0.0) for baxis in box_axes
    ]
    tiny_cross_norm = 0.0
    half_len = math.hypot(*half_axis)
    if half_len > 0.0:
        if (
            not math.isfinite(half_len)
            or _has_subnormal((half_len,))
            or half_axis_err > 1e-10 * half_len
        ):
            return _core_exact()
        unit_axis = (
            half_axis[0] / half_len,
            half_axis[1] / half_len,
            half_axis[2] / half_len,
        )
        axis_dir_err = 16.0 * _FLOAT64_EPS + half_axis_err / half_len
        for baxis in box_axes:
            edge_axis = _cross(unit_axis, baxis)
            max_c = max(abs(edge_axis[0]), abs(edge_axis[1]), abs(edge_axis[2]))
            if max_c > 0.0:
                cs = (
                    edge_axis[0] / max_c,
                    edge_axis[1] / max_c,
                    edge_axis[2] / max_c,
                )
                norm_s = math.sqrt(_dot(cs, cs))
                norm = max_c * norm_s
                if norm > 1e-9:
                    candidates.append(
                        (
                            (cs[0] / norm_s, cs[1] / norm_s, cs[2] / norm_s),
                            True,
                            min(4.0, (96.0 * _FLOAT64_EPS + 2.0 * axis_dir_err) / norm),
                        )
                    )
                elif norm > tiny_cross_norm:
                    tiny_cross_norm = norm
    best = math.inf
    geom_scale = max(abs(v) for v in (*delta, *half_axis, *hb, r_f))
    max_err_bound = 0.0
    for axis, is_edge_cross, dir_err_fac in candidates:
        box_proj = (
            hb[0] * abs(_dot(box_axes[0], axis))
            + hb[1] * abs(_dot(box_axes[1], axis))
            + hb[2] * abs(_dot(box_axes[2], axis))
        )
        cap_proj = r_f if is_edge_cross else abs(_dot(half_axis, axis)) + r_f
        dot_delta = abs(_dot(delta, axis))
        pen = box_proj + cap_proj - dot_delta
        if not math.isfinite(pen):
            return _core_exact()
        axis_scale = max(geom_scale, box_proj, cap_proj, dot_delta)
        axis_err = 6.0 * coord_err + (64.0 * _FLOAT64_EPS + dir_err_fac) * axis_scale
        if not math.isfinite(axis_err):
            return _core_exact()
        max_err_bound = max(max_err_bound, axis_err)
        best = min(best, pen)
    if _sat_needs_exact(best, tol_f, max_err_bound):
        return _core_exact()
    if tiny_cross_norm > 0.0:
        cross_err = 12.0 * geom_scale * tiny_cross_norm
        if (
            tol_f < 0.0
            or geom_scale < 1e-300
            or not math.isfinite(cross_err)
            or (best >= -tol_f and best <= -tol_f + max_err_bound + cross_err)
            or (best > 0.0 and cross_err > 1e-10 * best)
        ):
            return _core_exact()
    if best < -tol_f:
        return None
    return max(0.0, best)


_POSE_ERR_TOL = 1e-11


def _exact_collider_pose(
    shape: str,
    lpos: tuple[float, ...],
    local_pos: tuple[float, ...],
    lquat_raw: tuple[float, ...],
    col_lquat_raw: tuple[float, ...],
    cap_len: float | None,
) -> tuple[
    tuple[Fraction, Fraction, Fraction],
    tuple[Fraction, Fraction, Fraction, Fraction],
    tuple[Fraction, Fraction, Fraction] | None,
    tuple[Fraction, Fraction, Fraction] | None,
]:
    off_f = _frame_off_exact(lquat_raw, local_pos)  # type: ignore[arg-type]
    centre_f = _frame_pos_exact(lpos, off_f)  # type: ignore[arg-type]
    q_f = (
        (Fraction(1), Fraction(0), Fraction(0), Fraction(0))
        if shape == "sphere"
        else _frame_quat_exact(lquat_raw, col_lquat_raw)  # type: ignore[arg-type]
    )
    cap_p0_f: tuple[Fraction, Fraction, Fraction] | None = None
    cap_p1_f: tuple[Fraction, Fraction, Fraction] | None = None
    if shape == "capsule":
        assert cap_len is not None
        half_len_f = Fraction(cap_len) / 2
        unit_axis_f = _quat_rotate_rational(
            q_f, (Fraction(0), Fraction(0), Fraction(1))
        )
        cap_p0_f = (
            centre_f[0] - half_len_f * unit_axis_f[0],
            centre_f[1] - half_len_f * unit_axis_f[1],
            centre_f[2] - half_len_f * unit_axis_f[2],
        )
        cap_p1_f = (
            centre_f[0] + half_len_f * unit_axis_f[0],
            centre_f[1] + half_len_f * unit_axis_f[1],
            centre_f[2] + half_len_f * unit_axis_f[2],
        )
    return centre_f, q_f, cap_p0_f, cap_p1_f


def _exact_collider_prim_depth(
    shape: str,
    centre_f: tuple[Fraction, Fraction, Fraction],
    q_f: tuple[Fraction, Fraction, Fraction, Fraction],
    cap_p0_f: tuple[Fraction, Fraction, Fraction] | None,
    cap_p1_f: tuple[Fraction, Fraction, Fraction] | None,
    sphere_r: float | None,
    cap_r: float | None,
    cyl_r: float | None,
    cyl_len: float | None,
    box_size: tuple[float, float, float] | None,
    prim_item: dict[str, Any],
) -> float | None:
    if shape == "sphere":
        assert sphere_r is not None
        return _sphere_box_contact_depth_from_fractions(
            centre_f, Fraction(sphere_r), prim_item, _CONTACT_TOL
        )
    if shape == "capsule":
        assert cap_r is not None and cap_p0_f is not None and cap_p1_f is not None
        return _capsule_box_contact_depth_from_fractions(
            cap_p0_f, cap_p1_f, Fraction(cap_r), prim_item, _CONTACT_TOL
        )
    if shape == "cylinder":
        assert cyl_r is not None and cyl_len is not None
        return _cylinder_box_contact_depth_from_fractions(
            centre_f,
            Fraction(cyl_r),
            Fraction(cyl_len) / 2,
            q_f,
            prim_item,
            _CONTACT_TOL,
        )
    assert box_size is not None
    ha_f = (
        Fraction(box_size[0]) / 2,
        Fraction(box_size[1]) / 2,
        Fraction(box_size[2]) / 2,
    )
    return _obb_box_contact_depth_from_fractions(
        centre_f, ha_f, q_f, prim_item, _CONTACT_TOL
    )


def compute_collider_contacts(
    colliders: list[dict[str, Any]],
    link_states: dict[str, dict[str, Any]],
    geometry: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute robot-collider vs world-geometry contacts from link world poses."""
    by_geometry = [(item["name"], geometry_primitives([item])) for item in geometry]
    found: list[dict[str, Any]] = []
    for col in colliders:
        st = link_states.get(col["link"])
        if st is None:
            continue
        shape = col["shape"]
        if shape not in ("sphere", "capsule", "cylinder", "box"):
            continue
        params = col["params"]

        sphere_r: float | None = None
        cap_r: float | None = None
        cap_len: float | None = None
        cyl_r: float | None = None
        cyl_len: float | None = None
        box_half: tuple[float, float, float] | None = None
        box_size: tuple[float, float, float] | None = None
        shape_extent = 0.0
        subnormal_half = False
        if shape == "sphere":
            sphere_r = _safe_exact_float(params["radius"])
            if sphere_r is None or sphere_r < 0.0:
                continue
        elif shape == "capsule":
            cap_r = _safe_exact_float(params["radius"])
            cap_len = _safe_exact_float(params["length"])
            if cap_r is None or cap_len is None or cap_r < 0.0 or cap_len < 0.0:
                continue
            half_len = 0.5 * cap_len
            shape_extent = half_len
            subnormal_half = 2.0 * half_len != cap_len or _has_subnormal(
                (cap_len, half_len)
            )
        elif shape == "cylinder":
            cyl_r = _safe_exact_float(params["radius"])
            cyl_len = _safe_exact_float(params["length"])
            if cyl_r is None or cyl_len is None or cyl_r < 0.0 or cyl_len < 0.0:
                continue
            cyl_hl = 0.5 * cyl_len
            shape_extent = math.hypot(cyl_r, cyl_hl)
            subnormal_half = 2.0 * cyl_hl != cyl_len or _has_subnormal(
                (cyl_len, cyl_hl)
            )
        else:
            raw_size = params["size"]
            size_vals = _safe_exact_vec(raw_size, 3)
            if size_vals is None:
                continue
            sx, sy, sz = size_vals
            if sx < 0.0 or sy < 0.0 or sz < 0.0:
                continue
            box_size = (sx, sy, sz)
            box_half = (0.5 * sx, 0.5 * sy, 0.5 * sz)
            shape_extent = math.hypot(*box_half)
            subnormal_half = any(
                2.0 * box_half[i] != box_size[i] for i in range(3)
            ) or _has_subnormal((*box_size, *box_half))

        lpos = tuple(st["pos"])
        lquat_raw = tuple(st["quat"])
        col_lquat_raw = (
            _IDENTITY_QUAT if shape == "sphere" else tuple(col["local_quat"])
        )
        local_pos = tuple(col["local_pos"])
        lquat = _normalize_quat_float(lquat_raw)
        col_lquat = (
            _IDENTITY_QUAT
            if shape == "sphere"
            else _normalize_quat_float(col_lquat_raw)
        )
        off = quat_rotate(lquat, local_pos)
        centre = (lpos[0] + off[0], lpos[1] + off[1], lpos[2] + off[2])
        gquat_raw = _IDENTITY_QUAT if shape == "sphere" else quat_mul(lquat, col_lquat)
        gquat = (
            _IDENTITY_QUAT if shape == "sphere" else _normalize_quat_float(gquat_raw)
        )
        off_scale = max((abs(v) for v in (*local_pos, *off)), default=0.0)
        has_link_rot = any(v != 0.0 for v in lquat_raw[1:])
        has_col_rot = shape != "sphere" and any(v != 0.0 for v in col_lquat_raw[1:])
        has_any_rot = has_link_rot or has_col_rot
        off_err = 64.0 * _FLOAT64_EPS * off_scale if has_link_rot else 0.0
        sum_err = max(abs(_two_sum_err(lpos[i], off[i])) for i in range(3))
        rot_err = 128.0 * _FLOAT64_EPS * shape_extent if has_any_rot else 0.0
        inputs_finite = (
            _all_finite(lpos, lquat_raw, local_pos)
            if shape == "sphere"
            else _all_finite(lpos, lquat_raw, col_lquat_raw, local_pos)
        )
        needs_exact = inputs_finite and (
            not _all_finite(off, centre, gquat_raw, gquat)
            or _quat_needs_exact(lquat_raw, lquat)
            or (
                shape != "sphere"
                and (
                    _quat_needs_exact(col_lquat_raw, col_lquat)
                    or _quat_needs_exact(gquat_raw, gquat)
                )
            )
            or subnormal_half
            or _has_subnormal(
                (
                    *lpos,
                    *local_pos,
                    *lquat_raw,
                    *(col_lquat_raw if shape != "sphere" else ()),
                    *off,
                    *centre,
                )
            )
            or not (
                math.isfinite(off_err)
                and math.isfinite(sum_err)
                and math.isfinite(rot_err)
            )
            or off_err > _POSE_ERR_TOL
            or sum_err > _POSE_ERR_TOL
            or rot_err > _POSE_ERR_TOL
        )

        cap_p0: tuple[float, float, float] | None = None
        cap_p1: tuple[float, float, float] | None = None
        cap_sum_err = 0.0
        if shape == "capsule" and not needs_exact:
            assert cap_len is not None
            half_len = 0.5 * cap_len
            unit_axis = quat_rotate(gquat, (0.0, 0.0, 1.0))
            axis = (
                unit_axis[0] * half_len,
                unit_axis[1] * half_len,
                unit_axis[2] * half_len,
            )
            cap_p0 = (centre[0] - axis[0], centre[1] - axis[1], centre[2] - axis[2])
            cap_p1 = (centre[0] + axis[0], centre[1] + axis[1], centre[2] + axis[2])
            cap_sum_err = max(
                max(
                    abs(_two_sum_err(centre[i], -axis[i])),
                    abs(_two_sum_err(centre[i], axis[i])),
                )
                for i in range(3)
            )
            if inputs_finite and (
                not _all_finite(cap_p0, cap_p1)
                or not math.isfinite(cap_sum_err)
                or cap_sum_err > _POSE_ERR_TOL
            ):
                needs_exact = True

        pose_err = 0.0
        exact_col_quats = True
        qaf_exact_cyl: tuple[float, float, float, float] | None = None
        if inputs_finite and not needs_exact:
            pose_err = _add_up(
                _add_up(off_err, sum_err),
                _add_up(rot_err, cap_sum_err if shape == "capsule" else 0.0),
            )
            if not math.isfinite(pose_err):
                needs_exact = True
                pose_err = 0.0
            elif shape == "cylinder":
                if has_link_rot and has_col_rot:
                    exact_col_quats = False
                elif has_link_rot:
                    qaf_exact_cyl = lquat_raw if any(lquat_raw) else _IDENTITY_QUAT
                elif has_col_rot:
                    qaf_exact_cyl = (
                        col_lquat_raw if any(col_lquat_raw) else _IDENTITY_QUAT
                    )
                else:
                    qaf_exact_cyl = _IDENTITY_QUAT

        centre_f: tuple[Fraction, Fraction, Fraction] | None = None
        q_f: tuple[Fraction, Fraction, Fraction, Fraction] | None = None
        cap_p0_f: tuple[Fraction, Fraction, Fraction] | None = None
        cap_p1_f: tuple[Fraction, Fraction, Fraction] | None = None
        if needs_exact:
            centre_f, q_f, cap_p0_f, cap_p1_f = _exact_collider_pose(
                shape, lpos, local_pos, lquat_raw, col_lquat_raw, cap_len
            )

        for geom_name, prims in by_geometry:
            best_depth: float | None = None
            for prim in prims:
                hit_depth: float | None
                need_prim_exact = needs_exact
                if not needs_exact and shape == "sphere":
                    assert sphere_r is not None
                    distance, dist_err = _point_box_signed_distance_with_err(
                        centre, prim
                    )
                    if math.isnan(distance) or (
                        not inputs_finite and not math.isfinite(distance)
                    ):
                        hit_depth = None
                    else:
                        depth = sphere_r - distance
                        err_depth = abs(_two_sum_err(sphere_r, -distance))
                        sum_tol = depth + _CONTACT_TOL
                        err_sum_tol = abs(_two_sum_err(depth, _CONTACT_TOL))
                        depth_err = (
                            off_err + sum_err + dist_err + err_depth
                            if all(
                                math.isfinite(v)
                                for v in (off_err, sum_err, dist_err, err_depth)
                            )
                            else math.inf
                        )
                        tol_err = (
                            depth_err + err_sum_tol
                            if math.isfinite(depth_err) and math.isfinite(err_sum_tol)
                            else math.inf
                        )
                        depth_guard = 4.0 * depth_err + 4.0 * sys.float_info.min
                        guard = 4.0 * tol_err + 4.0 * sys.float_info.min
                        if inputs_finite and (
                            not math.isfinite(distance)
                            or not math.isfinite(depth)
                            or not math.isfinite(sum_tol)
                            or not math.isfinite(guard)
                            or not math.isfinite(depth_guard)
                            or max(abs(sphere_r), abs(distance), _CONTACT_TOL) > 1e6
                            or abs(sum_tol) <= guard
                            or (
                                depth_err > 0.0
                                and (
                                    abs(depth) <= depth_guard
                                    or (depth > 0.0 and 4.0 * depth_err > 1e-10 * depth)
                                )
                            )
                            or _has_subnormal((*centre, sphere_r, distance))
                        ):
                            need_prim_exact = True
                            hit_depth = None
                        else:
                            hit_depth = (
                                max(0.0, depth)
                                if math.isfinite(depth) and depth >= -_CONTACT_TOL
                                else None
                            )
                elif not needs_exact and shape == "capsule":
                    assert (
                        cap_r is not None and cap_p0 is not None and cap_p1 is not None
                    )
                    hit_raw = _capsule_box_contact_depth(
                        cap_p0,
                        cap_p1,
                        cap_r,
                        prim,
                        _pose_err=pose_err,
                        _defer_exact=inputs_finite,
                    )
                    if hit_raw is _POSE_NEEDS_EXACT:
                        need_prim_exact = True
                        hit_depth = None
                    else:
                        hit_depth = hit_raw  # type: ignore[assignment]
                elif not needs_exact and shape == "cylinder":
                    assert cyl_r is not None and cyl_len is not None
                    hit_raw = _cylinder_box_contact_depth(
                        centre,
                        cyl_r,
                        0.5 * cyl_len,
                        gquat,
                        prim,
                        _pose_err=pose_err,
                        _defer_exact=inputs_finite,
                        _exact_quats=exact_col_quats,
                        _qaf_exact=qaf_exact_cyl,
                    )
                    if hit_raw is _POSE_NEEDS_EXACT:
                        need_prim_exact = True
                        hit_depth = None
                    else:
                        hit_depth = hit_raw  # type: ignore[assignment]
                elif not needs_exact:
                    assert box_half is not None
                    hit_raw = _obb_box_contact_depth(
                        centre,
                        box_half,
                        gquat,
                        prim,
                        _pose_err=pose_err,
                        _defer_exact=inputs_finite,
                    )
                    if hit_raw is _POSE_NEEDS_EXACT:
                        need_prim_exact = True
                        hit_depth = None
                    else:
                        hit_depth = hit_raw  # type: ignore[assignment]
                else:
                    hit_depth = None
                if need_prim_exact:
                    if centre_f is None or q_f is None:
                        centre_f, q_f, cap_p0_f, cap_p1_f = _exact_collider_pose(
                            shape, lpos, local_pos, lquat_raw, col_lquat_raw, cap_len
                        )
                    hit_depth = _exact_collider_prim_depth(
                        shape,
                        centre_f,
                        q_f,
                        cap_p0_f,
                        cap_p1_f,
                        sphere_r,
                        cap_r,
                        cyl_r,
                        cyl_len,
                        box_size,
                        prim,
                    )
                if (
                    hit_depth is not None
                    and math.isfinite(hit_depth)
                    and (best_depth is None or hit_depth > best_depth)
                ):
                    best_depth = hit_depth
            if best_depth is not None:
                geom_a, geom_b = sorted((col["name"], geom_name))
                found.append(
                    {"geom_a": geom_a, "geom_b": geom_b, "depth": max(0.0, best_depth)}
                )
    found.sort(key=lambda item: (item["geom_a"], item["geom_b"], item["depth"]))
    return found


def _vec3(v: Any) -> list[float]:
    if v is None:
        return [0.0, 0.0, 0.0]
    return [float(v.x()), float(v.y()), float(v.z())]


def _sim_time_seconds(info: Any) -> float | None:
    sim_time = getattr(info, "sim_time", None)
    if sim_time is None:
        return None
    raw = sim_time.total_seconds() if hasattr(sim_time, "total_seconds") else sim_time
    if type(raw) not in (int, float):
        raise RuntimeError(
            f"Gazebo simulation time must be a finite number, got {_safe_repr(raw)}"
        )
    try:
        value = float(raw)
    except OverflowError:
        raise RuntimeError(
            f"Gazebo simulation time must be a finite number, got {_safe_repr(raw)}"
        ) from None
    if not math.isfinite(value):
        raise RuntimeError(
            f"Gazebo simulation time must be a finite number, got {_safe_repr(raw)}"
        )
    return value


class _CategorizedWorkerError(RuntimeError):
    """RuntimeError carrying a safe diagnostic category for IPC replies."""

    def __init__(self, message: str, *, category: str) -> None:
        super().__init__(message)
        self.category = normalize_worker_error_category(category)


def _report_local_stderr(message: str) -> None:
    with suppress(OSError):
        sys.stderr.write(f"{message}\n")
        sys.stderr.flush()


def step_control_period(
    server: Any,
    state: dict[str, Any],
    period_steps: int,
    targets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Advance Gazebo by one control period and verify that the step actually advanced."""
    if (
        isinstance(period_steps, bool)
        or not isinstance(period_steps, int)
        or period_steps < 1
        or period_steps > MAX_UINT64
    ):
        raise RuntimeError(
            f"period_steps must be an integer in [1, {MAX_UINT64}], "
            f"got {_safe_repr(period_steps)}"
        )
    start_iterations = _require_non_negative_int(
        state.get("iterations", 0), "prior iteration count"
    )
    if targets is not None:
        if not isinstance(targets, dict):
            raise _CategorizedWorkerError(
                f"targets must be a mapping, got {type(targets).__name__}",
                category="worker_error:TypeError",
            )
        raw_items = list(dict.items(targets))
        if raw_items:
            validated_targets: dict[str, float] = {}
            for k, v in raw_items:
                if type(k) is not str:
                    raise _CategorizedWorkerError(
                        f"target name must be a string, got {type(k).__name__}",
                        category="worker_error:TypeError",
                    )
                if type(v) not in (int, float):
                    raise _CategorizedWorkerError(
                        f"target {k!r} must be a finite number, got {_safe_repr(v)}",
                        category="worker_error:TypeError",
                    )
                try:
                    fv = float(v)
                except OverflowError:
                    fv = math.inf
                if not math.isfinite(fv):
                    raise _CategorizedWorkerError(
                        f"target {k!r} must be a finite number, got {_safe_repr(v)}",
                        category="worker_error:ValueError",
                    )
                validated_targets[k] = fv
            state["targets"] = validated_targets
    state["error"] = None
    state["error_category"] = None
    state["snapshot"] = None
    state["step_updates"] = 0
    state["target_updates"] = period_steps
    start_sim_time_s = state.get("sim_time_s")

    try:
        ran = server.run(True, period_steps, False)
    finally:
        state["target_updates"] = None

    if state["error"] is not None:
        category = normalize_worker_error_category(
            state.get("error_category"), fallback="worker_callback_error"
        )
        if category != "worker_callback_error" and not category.startswith(
            "worker_callback_error:"
        ):
            category = "worker_callback_error"
        raise _CategorizedWorkerError(str(state["error"]), category=category)
    if ran is False:
        raise _CategorizedWorkerError(
            "Gazebo server.run() returned False before completing the control period",
            category="server_run_failed",
        )
    step_updates = _require_non_negative_int(
        state.get("step_updates", 0), "step update count"
    )
    if step_updates != period_steps:
        raise _CategorizedWorkerError(
            f"Gazebo step recorded {step_updates} updates, expected {period_steps}",
            category="step_incomplete",
        )
    end_iterations = _require_non_negative_int(
        state.get("iterations", 0), "iteration count"
    )
    advanced_iterations = end_iterations - start_iterations
    if advanced_iterations != period_steps:
        raise RuntimeError(
            f"Gazebo step advanced {advanced_iterations} iterations, "
            f"expected {period_steps}"
        )
    end_sim_time_s = state.get("sim_time_s")
    if end_sim_time_s is not None:
        if (
            start_sim_time_s is not None and type(start_sim_time_s) not in (int, float)
        ) or type(end_sim_time_s) not in (int, float):
            raise RuntimeError(
                f"Gazebo simulation time did not advance "
                f"({_safe_repr(start_sim_time_s)} -> {_safe_repr(end_sim_time_s)})"
            )
        try:
            baseline_time = 0.0 if start_sim_time_s is None else float(start_sim_time_s)
        except OverflowError:
            baseline_time = math.nan
        try:
            end_time = float(end_sim_time_s)
        except OverflowError:
            end_time = math.nan
        if (
            not math.isfinite(baseline_time)
            or not math.isfinite(end_time)
            or end_time <= baseline_time
        ):
            shown_start = (
                "0.0" if start_sim_time_s is None else _safe_repr(start_sim_time_s)
            )
            raise RuntimeError(
                f"Gazebo simulation time did not advance "
                f"({shown_start} -> {_safe_repr(end_sim_time_s)})"
            )
    if state["snapshot"] is None:
        raise RuntimeError("missing step snapshot")
    return state["snapshot"]


class ScreencastRecorder:
    """Follow the robot base with the screencast camera and encode due frames."""

    def __init__(self, sdf_path: Path, config: dict[str, Any]) -> None:
        from livingproof_sim_gazebo import screencast

        self._sc = screencast
        # Software rendering needs no GPU; keep a caller's explicit non-empty choice.
        if not os.environ.get("LIBGL_ALWAYS_SOFTWARE"):
            os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
        import xml.etree.ElementTree as ET

        world = ET.parse(sdf_path).getroot().find("world")
        world_name = world.get("name", "default") if world is not None else "default"
        self._encoder = None
        self._feed = None
        self._mover = None
        self._topic_echo = None
        self._paused_server_started = False
        self._last_time_s = 0.0
        try:
            with mask_stop_signals():
                self._encoder = screencast.Encoder(
                    Path(config["media_dir"]), config["file_name"]
                )
            self._feed = screencast.CameraFeed()
            self._mover = screencast.CameraMover(world_name)
            frames_dir = config.get("frames_dir")
            self._frames_dir = Path(frames_dir) if frames_dir else None
            raw_period = config["period_s"]
            period_s = None
            if type(raw_period) in (int, float):
                with suppress(OverflowError):
                    candidate = float(raw_period)
                    if math.isfinite(candidate) and candidate > 0.0:
                        period_s = candidate
            if period_s is None:
                raise ValueError(
                    "screencast period_s must be finite and positive, "
                    f"got {_safe_repr(raw_period)}"
                )
            self._period_s = period_s
            self._transport_missed = False
            self._ticks = 0
            self._first_frame_wait_s = 0.0
            self._mover_ok = 0
            self._mover_failed = 0
            self._result_path = Path(config["result_path"])
            self._done = False
            with mask_stop_signals() as newly_blocked:
                self._spawn_unblock_signals: Iterable[int] = newly_blocked
                try:
                    self._topic_echo = self._start_topic_echo()
                finally:
                    self._spawn_unblock_signals = ()
        except BaseException:
            with mask_stop_signals():
                if self._topic_echo is not None:
                    with suppress(BaseException):
                        self._stop_topic_echo()
                if self._mover is not None and hasattr(self._mover, "close"):
                    with suppress(BaseException):
                        self._mover.close()
                    self._mover = None
                if self._feed is not None and hasattr(self._feed, "close"):
                    with suppress(BaseException):
                        self._feed.close()
                if self._encoder is not None:
                    with suppress(BaseException):
                        self._encoder.abort()
            raise

    @property
    def paused_server_started(self) -> bool:
        return bool(getattr(self, "_paused_server_started", False))

    def _start_topic_echo(self):
        """Subscribe with gz topic, as the headless camera capture does."""
        import subprocess

        cmd = linux_pdeathsig_command(
            ["gz", "topic", "-e", "-t", self._sc.CAMERA_TOPIC],
            unblock_signals=getattr(self, "_spawn_unblock_signals", ()),
        )
        try:
            return subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except (OSError, ValueError, TypeError, subprocess.SubprocessError):
            return None

    def _stop_topic_echo(self) -> None:
        import subprocess

        proc = getattr(self, "_topic_echo", None)
        if proc is None or proc.poll() is not None:
            return
        pid: Any = None
        is_group_leader = False

        def _kill_and_wait() -> None:
            if getattr(proc, "returncode", None) is not None:
                return
            block_sigs = (
                {signal.SIGINT, signal.SIGTERM}
                if hasattr(signal, "pthread_sigmask")
                else None
            )
            prev_mask = None
            if block_sigs is not None:
                prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, block_sigs)
            try:
                if is_group_leader:
                    try:
                        os.killpg(pid, signal.SIGKILL)
                    except OSError as exc:
                        if exc.errno != errno.ESRCH:
                            with suppress(OSError):
                                proc.kill()
                else:
                    with suppress(OSError):
                        proc.kill()
                with suppress(subprocess.TimeoutExpired, OSError):
                    proc.wait(timeout=2)
            finally:
                if prev_mask is not None:
                    signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)

        try:
            with mask_stop_signals():
                pid = getattr(proc, "pid", None)
                if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
                    with suppress(OSError):
                        is_group_leader = os.getpgid(pid) == pid
                if is_group_leader:
                    try:
                        os.killpg(pid, signal.SIGTERM)
                    except OSError as exc:
                        if exc.errno != errno.ESRCH:
                            with suppress(OSError):
                                proc.terminate()
                else:
                    with suppress(OSError):
                        proc.terminate()
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            _kill_and_wait()
        except OSError as exc:
            if exc.errno != errno.ECHILD:
                _kill_and_wait()
        except BaseException:
            _kill_and_wait()
            raise

    def _capture(self, snapshot: dict[str, Any], time_s: float) -> None:
        if not self._encoder.due(time_s):
            return
        base = snapshot["base_pose"]["position"]
        seen = self._feed.count()
        saved_before = (
            set(self._sc.saved_frames(self._frames_dir))
            if self._frames_dir is not None
            else set()
        )
        moved = self._mover.move(
            self._sc.tracking_pose((float(base[0]), float(base[1]), float(base[2])))
        )
        if moved:
            self._mover_ok += 1
        else:
            self._mover_failed += 1
        # The camera renders on its own thread; take an image rendered after the move.
        # The first frame may wait for cold shader compilation. Later frames are
        # quick, and once Transport has delivered nothing they use a short wait.
        first = not self._encoder.frames
        wait_s = self._sc.frame_wait_timeout(
            first_frame=first, transport_missed=self._transport_missed
        )
        started = time.monotonic()
        deadline = started + wait_s
        latest = None
        saved = None
        while True:
            if self._feed.count() > seen:
                latest = self._feed.latest()
                if latest is not None:
                    break
            if self._frames_dir is not None:
                fresh = [
                    path
                    for path in self._sc.saved_frames(self._frames_dir)
                    if path not in saved_before
                ]
                for path in reversed(fresh):
                    saved = self._sc.read_saved_frame(path)
                    if saved is not None:
                        break
                if saved is not None:
                    break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        if latest is not None:
            self._transport_missed = False
            self._encoder.encode(latest[1], time_s)
            return
        self._transport_missed = True
        if saved is None and self._frames_dir is not None:
            for path in reversed(self._sc.saved_frames(self._frames_dir)):
                saved = self._sc.read_saved_frame(path)
                if saved is not None:
                    break
        if saved is None:
            if not self._encoder.frames:
                # The Sensors render thread initializes OGRE2 during a step and
                # renders on a later step. Waiting longer after this step cannot
                # produce a frame, so try again after the next control step,
                # but fail once the waits add up instead of retrying forever.
                self._first_frame_wait_s += time.monotonic() - started
                if self._first_frame_wait_s < self._sc.FIRST_FRAME_TOTAL_WAIT_S:
                    return
            raise _CategorizedWorkerError(
                self._missing_image_error(), category="screencast_no_image"
            )
        self._encoder.encode(saved, time_s)

    def _missing_image_error(self) -> str:
        return (
            "the Gazebo screencast camera produced no image; headless OGRE2 "
            "rendering needs libgz-rendering8-ogre2 and its media files; "
            + self._sc.diagnostics(
                self._frames_dir,
                transport_count=self._feed.count(),
                mover_ok=self._mover_ok,
                mover_failed=self._mover_failed,
            )
        )

    def after_step(self, snapshot: dict[str, Any], sim_time_s: float | None) -> None:
        self._ticks += 1
        time_s = (
            float(sim_time_s)
            if sim_time_s is not None
            else self._ticks * self._period_s
        )
        self._last_time_s = time_s
        self._capture(snapshot, time_s)

    def finish(self, server: Any = None) -> bool:
        """Finish the video; return True when a paused server thread was started
        to render the start-pose frame (it keeps the process alive)."""
        if self._done:
            return False
        self._done = True
        self._paused_server_started = False
        paused_server_started = False
        attempted_paused_run = False
        promoted_path: Path | None = None
        promoted_stat: tuple[int, int] | None = None
        promoted_dir_stat: tuple[int, int] | None = None
        promoted_dir_lstat: tuple[int, int] | None = None
        result_written = False
        teardown_called = False

        def _run_teardown() -> None:
            nonlocal teardown_called
            if teardown_called:
                return
            teardown_called = True
            on_teardown = getattr(self, "_on_teardown", None)
            if on_teardown is not None:
                on_teardown()

        def _valid_stat(raw: Any) -> tuple[int, int] | None:
            if (
                isinstance(raw, tuple)
                and len(raw) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in raw)
            ):
                return raw
            return None

        def _read_dir_stats() -> tuple[
            bool, tuple[int, int] | None, tuple[int, int] | None
        ]:
            raw_dir_stat = getattr(self._encoder, "_dir_stat", None)
            raw_dir_lstat = getattr(self._encoder, "_dir_lstat", None)
            dir_stat = None if raw_dir_stat is None else _valid_stat(raw_dir_stat)
            dir_lstat = None if raw_dir_lstat is None else _valid_stat(raw_dir_lstat)
            if (raw_dir_stat is not None and dir_stat is None) or (
                raw_dir_lstat is not None and dir_lstat is None
            ):
                return False, None, None
            return True, dir_stat, dir_lstat

        def _unlink_promoted(
            path: Path,
            expected_stat: tuple[int, int],
            *,
            expected_dir_stat: tuple[int, int] | None = None,
            expected_dir_lstat: tuple[int, int] | None = None,
        ) -> None:
            sc_mod = getattr(self, "_sc", None)
            helper = getattr(sc_mod, "unlink_regular_if_matches", None)
            if callable(helper):
                if expected_dir_stat is not None or expected_dir_lstat is not None:
                    helper(
                        path,
                        expected_stat,
                        expected_dir_stat=expected_dir_stat,
                        expected_dir_lstat=expected_dir_lstat,
                    )
                else:
                    helper(path, expected_stat)
                return
            from livingproof_sim_gazebo.screencast import unlink_regular_if_matches

            unlink_regular_if_matches(
                path,
                expected_stat,
                expected_dir_stat=expected_dir_stat,
                expected_dir_lstat=expected_dir_lstat,
            )

        def _find_frame() -> tuple[Any, Any]:
            found_latest = self._feed.latest()
            if found_latest is not None:
                return found_latest, None
            if self._frames_dir is not None:
                for frame_path in reversed(self._sc.saved_frames(self._frames_dir)):
                    found_saved = self._sc.read_saved_frame(frame_path)
                    if found_saved is not None:
                        return None, found_saved
            return None, None

        unwinding = False
        try:
            latest = None
            saved = None
            if not self._encoder.frames and server is not None:
                if self._ticks != 0:
                    latest, saved = _find_frame()
                if latest is None and saved is None:
                    # Either no control period ran yet, or tick 1 initialized OGRE2
                    # without producing a frame. Running paused triggers a render
                    # without advancing simulation time.
                    attempted_paused_run = True
                    try:
                        paused_server_started = bool(server.run(False, 0, True))
                    except (SystemExit, KeyboardInterrupt):
                        self._paused_server_started = True
                        raise
                    self._paused_server_started = paused_server_started
            if not self._encoder.frames and latest is None and saved is None:
                if attempted_paused_run and not paused_server_started:
                    wait_s = 0.0
                elif self._ticks == 0:
                    wait_s = getattr(
                        self._sc, "FIRST_FRAME_WAIT_S", self._sc.FRAME_WAIT_S
                    )
                else:
                    total_wait_s = getattr(self._sc, "FIRST_FRAME_TOTAL_WAIT_S", None)
                    if total_wait_s is None:
                        wait_s = self._sc.FRAME_WAIT_S
                    else:
                        raw_waited = float(getattr(self, "_first_frame_wait_s", 0.0))
                        wait_s = (
                            max(
                                self._sc.FRAME_WAIT_S,
                                total_wait_s - max(0.0, raw_waited),
                            )
                            if math.isfinite(raw_waited)
                            else self._sc.FRAME_WAIT_S
                        )
                deadline = time.monotonic() + wait_s
                while True:
                    latest, saved = _find_frame()
                    if latest is not None or saved is not None:
                        break
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.02)
            if not self._encoder.frames:
                late_time_s = float(getattr(self, "_last_time_s", 0.0))
                if latest is not None:
                    self._encoder.encode(latest[1], late_time_s)
                elif saved is not None:
                    self._encoder.encode(saved, late_time_s)
            if not self._encoder.frames:
                if attempted_paused_run and not paused_server_started:
                    frame_label = "start-pose frame" if self._ticks == 0 else "frame"
                    raise _CategorizedWorkerError(
                        "Gazebo server.run() returned False before rendering "
                        f"{frame_label}",
                        category="server_run_failed",
                    )
                raise _CategorizedWorkerError(
                    self._missing_image_error(), category="screencast_no_image"
                )
            reference = self._encoder.finish()
            with mask_stop_signals():
                enc_promoted = getattr(self._encoder, "_promoted_path", None)
                enc_stat = _valid_stat(getattr(self._encoder, "_promoted_stat", None))
                dirs_ok, enc_dir_stat, enc_dir_lstat = _read_dir_stats()
                if dirs_ok and isinstance(enc_promoted, Path) and enc_stat is not None:
                    promoted_path = enc_promoted
                    promoted_stat = enc_stat
                    promoted_dir_stat = enc_dir_stat
                    promoted_dir_lstat = enc_dir_lstat
                else:
                    promoted_path = None
                    promoted_stat = None
                    promoted_dir_stat = None
                    promoted_dir_lstat = None
                if not isinstance(reference, dict):
                    raise _CategorizedWorkerError(
                        "screencast encoder returned non-object media metadata",
                        category="worker_error:TypeError",
                    )
                raw_items = list(dict.items(reference))
                if any(type(k) is not str for k, _ in raw_items):
                    raise _CategorizedWorkerError(
                        "screencast media metadata keys must be strings",
                        category="worker_error:TypeError",
                    )
                raw_reference = dict(raw_items)
                ref_path = raw_reference.get("path")
                if type(ref_path) is not str:
                    raise _CategorizedWorkerError(
                        "screencast media metadata path must be a string",
                        category="worker_error:ValueError",
                    )
                sc_mod = getattr(self, "_sc", None)
                validate_name = getattr(sc_mod, "_validate_output_name", None)
                if not callable(validate_name):
                    from livingproof_sim_gazebo.screencast import (
                        _validate_output_name as validate_name,
                    )
                try:
                    validate_name(ref_path)
                except ValueError as exc:
                    raise _CategorizedWorkerError(
                        f"screencast media metadata path is invalid: {exc}",
                        category="worker_error:ValueError",
                    ) from exc
                expected_name = getattr(self._encoder, "name", None)
                if expected_name is not None and ref_path != expected_name:
                    raise _CategorizedWorkerError(
                        f"screencast media metadata path {ref_path!r} does not match "
                        f"encoder name {expected_name!r}",
                        category="worker_error:ValueError",
                    )
                if isinstance(enc_promoted, Path):
                    if enc_promoted.name != ref_path:
                        raise _CategorizedWorkerError(
                            f"screencast media metadata path {ref_path!r} does not "
                            f"match promoted file {enc_promoted.name!r}",
                            category="worker_error:ValueError",
                        )
                    enc_dir = getattr(self._encoder, "_directory", None)
                    if isinstance(enc_dir, Path) and enc_promoted.parent != enc_dir:
                        raise _CategorizedWorkerError(
                            "screencast promoted file parent does not match "
                            "encoder directory",
                            category="worker_error:ValueError",
                        )
                write_atomic_bytes(
                    self._result_path,
                    json.dumps(raw_reference, allow_nan=False).encode("utf-8"),
                )
                result_written = True
                _run_teardown()
            return paused_server_started
        except BaseException:
            unwinding = True
            with mask_stop_signals():
                _run_teardown()
                rolled_back: (
                    tuple[
                        Path,
                        tuple[int, int],
                        tuple[int, int] | None,
                        tuple[int, int] | None,
                    ]
                    | None
                ) = None
                if not result_written:
                    enc_promoted = getattr(self._encoder, "_promoted_path", None)
                    enc_stat = _valid_stat(
                        getattr(self._encoder, "_promoted_stat", None)
                    )
                    dirs_ok, enc_dir_stat, enc_dir_lstat = _read_dir_stats()
                    if (
                        promoted_path is None
                        and dirs_ok
                        and isinstance(enc_promoted, Path)
                        and enc_stat is not None
                    ):
                        promoted_path = enc_promoted
                        promoted_stat = enc_stat
                        promoted_dir_stat = enc_dir_stat
                        promoted_dir_lstat = enc_dir_lstat
                    if promoted_path is not None and promoted_stat is not None:
                        with suppress(OSError):
                            _unlink_promoted(
                                promoted_path,
                                promoted_stat,
                                expected_dir_stat=promoted_dir_stat,
                                expected_dir_lstat=promoted_dir_lstat,
                            )
                        rolled_back = (
                            promoted_path,
                            promoted_stat,
                            promoted_dir_stat,
                            promoted_dir_lstat,
                        )
                with suppress(BaseException):
                    self._encoder.abort()
                if not result_written:
                    enc_promoted = getattr(self._encoder, "_promoted_path", None)
                    enc_stat = _valid_stat(
                        getattr(self._encoder, "_promoted_stat", None)
                    )
                    dirs_ok, enc_dir_stat, enc_dir_lstat = _read_dir_stats()
                    if (
                        dirs_ok
                        and isinstance(enc_promoted, Path)
                        and enc_stat is not None
                    ):
                        candidate = (
                            enc_promoted,
                            enc_stat,
                            enc_dir_stat,
                            enc_dir_lstat,
                        )
                        if candidate != rolled_back:
                            with suppress(OSError):
                                _unlink_promoted(
                                    enc_promoted,
                                    enc_stat,
                                    expected_dir_stat=enc_dir_stat,
                                    expected_dir_lstat=enc_dir_lstat,
                                )
            raise
        finally:
            try:
                _run_teardown()
            except BaseException:
                unwinding = True
                raise
            finally:
                try:
                    self._stop_topic_echo()
                except BaseException:
                    unwinding = True
                    raise
                finally:
                    close_exc: BaseException | None = None
                    try:
                        mover = getattr(self, "_mover", None)
                        self._mover = None
                        if mover is not None and hasattr(mover, "close"):
                            with suppress(Exception):
                                try:
                                    mover.close()
                                except (KeyboardInterrupt, SystemExit) as exc:
                                    close_exc = exc
                    finally:
                        feed = getattr(self, "_feed", None)
                        if feed is not None and hasattr(feed, "close"):
                            with suppress(Exception):
                                try:
                                    feed.close()
                                except (KeyboardInterrupt, SystemExit) as exc:
                                    if close_exc is None:
                                        close_exc = exc
                    if close_exc is not None and not unwinding:
                        raise close_exc

    def abort(self) -> None:
        if self._done:
            return
        self._done = True
        try:
            self._stop_topic_echo()
        finally:
            try:
                mover = getattr(self, "_mover", None)
                self._mover = None
                if mover is not None and hasattr(mover, "close"):
                    with suppress(BaseException):
                        mover.close()
            finally:
                try:
                    feed = getattr(self, "_feed", None)
                    if feed is not None and hasattr(feed, "close"):
                        with suppress(BaseException):
                            feed.close()
                finally:
                    with suppress(BaseException):
                        self._encoder.abort()


def _emit_worker_error(stdout: Any, category: str) -> None:
    safe_category = normalize_worker_error_category(category)
    with suppress(OSError):
        stdout.write(
            json.dumps({"ok": False, "category": safe_category, "error": safe_category})
            + "\n"
        )
        stdout.flush()


_MAX_IPC_LINE_BYTES = 16 * 1024 * 1024


def run_command_loop(
    stdin: Any,
    stdout: Any,
    server: Any,
    state: dict[str, Any],
    period_steps: int,
    cast: ScreencastRecorder | None = None,
) -> bool:
    """Process line-delimited JSON step/stop/abort commands against a Gazebo server.

    Returns True only when an explicit ``stop`` command is received; returns False
    on ``abort`` or unexpected EOF so callers abort screencast recording instead of
    finalizing a video or starting a paused renderer.
    """
    while True:
        raw_line = stdin.readline(_MAX_IPC_LINE_BYTES + 1)
        if not raw_line:
            return False
        is_bytes = isinstance(raw_line, (bytes, bytearray))
        if len(raw_line) > _MAX_IPC_LINE_BYTES or (
            not is_bytes
            and len(raw_line.encode("utf-8", errors="replace")) > _MAX_IPC_LINE_BYTES
        ):
            _report_local_stderr(f"command line exceeded {_MAX_IPC_LINE_BYTES} bytes")
            _emit_worker_error(stdout, "worker_command_too_large")
            raise SystemExit(1)
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            line = stripped.decode("utf-8") if is_bytes else stripped
            msg = strict_json_loads(line)
        except ValueError as exc:
            _report_local_stderr(f"invalid command JSON: {type(exc).__name__}: {exc}")
            _emit_worker_error(stdout, worker_exception_category("worker_error", exc))
            raise SystemExit(1) from exc
        if not isinstance(msg, dict):
            _report_local_stderr(
                f"command JSON must be an object, got {type(msg).__name__}"
            )
            _emit_worker_error(stdout, "worker_error:TypeError")
            raise SystemExit(1)
        cmd = msg.get("cmd")
        if cmd == "stop":
            return True
        if cmd == "abort":
            return False
        if cmd != "step":
            _report_local_stderr(f"unknown command {cmd!r}")
            _emit_worker_error(stdout, "unknown_command")
            raise SystemExit(1)
        try:
            snapshot = step_control_period(
                server, state, period_steps, msg.get("targets")
            )
            encoded = json.dumps({"ok": True, "values": snapshot}, allow_nan=False)
            if cast is not None:
                cast.after_step(snapshot, state.get("sim_time_s"))
        except Exception as exc:
            _report_local_stderr(f"{type(exc).__name__}: {exc}")
            category = (
                normalize_worker_error_category(exc.category)
                if isinstance(exc, _CategorizedWorkerError)
                else worker_exception_category("worker_error", exc)
            )
            _emit_worker_error(stdout, category)
            raise SystemExit(1) from exc
        try:
            stdout.write(encoded + "\n")
            stdout.flush()
        except OSError:
            return False


def configure_transport_env() -> None:
    """Keep Gazebo Transport discovery on loopback in this trial's own partition.

    Call before gz.transport or gz.sim is imported, because discovery reads
    GZ_IP and GZ_PARTITION when it starts. Explicit caller values are kept.
    """

    if not os.environ.get("GZ_IP"):
        os.environ["GZ_IP"] = "127.0.0.1"
    if not os.environ.get("GZ_PARTITION"):
        os.environ["GZ_PARTITION"] = f"livingproof_screencast_{uuid.uuid4().hex}"


def make_post_update(
    *,
    resolve_entities: Any,
    state: dict[str, Any],
    base_body: str,
    joints_meta: list[dict[str, Any]],
    sensors_meta: list[dict[str, Any]],
    colliders_meta: list[dict[str, Any]],
    geometry: list[dict[str, Any]],
    gravity: tuple[float, float, float],
    initial_joint_positions: dict[str, float],
) -> Any:
    """Build the Gazebo post-update callback.

    Validates link pose and joint finiteness on every non-paused physics substep,
    and evaluates velocities, sensors, and contacts only when the control-period
    snapshot is due (``target_updates is None`` or ``next_updates >= target_updates``).
    """

    def post(info: Any, ecm: Any) -> None:
        if state["error"] is not None:
            return
        try:
            resolve_entities(ecm)
            if getattr(info, "paused", False):
                return
            next_updates = (
                _require_non_negative_int(
                    state.get("step_updates", 0), "step update count"
                )
                + 1
            )
            target_updates = state.get("target_updates")
            capture = (
                target_updates is None
                or next_updates
                >= _require_non_negative_int(target_updates, "target update count")
            )
            link_states: dict[str, dict[str, Any]] = {}
            for lname, link in state["links"].items():
                pose = link.world_pose(ecm)
                if pose is None:
                    raise RuntimeError(f"link pose unavailable for {lname!r}")
                pos = [
                    float(pose.pos().x()),
                    float(pose.pos().y()),
                    float(pose.pos().z()),
                ]
                rot = pose.rot()
                quat = [float(rot.w()), float(rot.x()), float(rot.y()), float(rot.z())]
                if not all(math.isfinite(v) for v in (*pos, *quat)):
                    raise RuntimeError(f"non-finite pose on link {lname!r}")
                if max(abs(v) for v in quat) == 0.0:
                    raise RuntimeError(f"zero quaternion on link {lname!r}")
                if capture:
                    raw_linvel = link.world_linear_velocity(ecm)
                    raw_angvel = link.world_angular_velocity(ecm)
                    raw_linacc = link.world_linear_acceleration(ecm)
                    if raw_linvel is None or raw_angvel is None or raw_linacc is None:
                        raise RuntimeError(f"link kinematics unavailable for {lname!r}")
                    linvel = _vec3(raw_linvel)
                    angvel = _vec3(raw_angvel)
                    linacc = _vec3(raw_linacc)
                    if not all(math.isfinite(v) for v in (*linvel, *angvel, *linacc)):
                        raise RuntimeError(f"non-finite kinematics on link {lname!r}")
                    entry_state: dict[str, list[float]] = {
                        "pos": pos,
                        "quat": quat,
                        "linvel": linvel,
                        "angvel": angvel,
                        "linacc": linacc,
                    }
                    angacc_fn = getattr(link, "world_angular_acceleration", None)
                    if callable(angacc_fn):
                        raw_angacc = angacc_fn(ecm)
                        if raw_angacc is not None:
                            angacc = _vec3(raw_angacc)
                            if not all(math.isfinite(v) for v in angacc):
                                raise RuntimeError(
                                    f"non-finite kinematics on link {lname!r}"
                                )
                            entry_state["angacc"] = angacc
                    link_states[lname] = entry_state
            joint_values: dict[str, dict[str, float]] = {}
            prev_iterations = _require_non_negative_int(
                state.get("iterations", 0), "prior iteration count"
            )
            for j in joints_meta:
                jname = j["name"]
                joint = state["joints"][jname]
                pos_list = joint.position(ecm)
                vel_list = joint.velocity(ecm)
                if (capture or prev_iterations > 0) and (not pos_list or not vel_list):
                    raise RuntimeError(f"joint state unavailable for {jname!r}")
                q = (
                    float(pos_list[0])
                    if pos_list
                    else float(initial_joint_positions.get(jname, 0.0))
                )
                qd = float(vel_list[0]) if vel_list else 0.0
                if not (math.isfinite(q) and math.isfinite(qd)):
                    raise RuntimeError(f"non-finite joint state on {jname!r}")
                if capture:
                    joint_values[jname] = {"position": q, "velocity": qd}
            has_iterations = hasattr(info, "iterations")
            if has_iterations:
                expected_iteration = prev_iterations + 1
                if (
                    type(info.iterations) is not int
                    or info.iterations != expected_iteration
                ):
                    raise RuntimeError(
                        f"expected iteration {expected_iteration}, got {_safe_repr(info.iterations)}"
                    )
            sim_time_s = _sim_time_seconds(info)
            if sim_time_s is not None:
                prev_sim_time_s = state.get("sim_time_s")
                if prev_sim_time_s is not None:
                    if type(prev_sim_time_s) not in (int, float):
                        raise RuntimeError(
                            f"invalid prior simulation time {_safe_repr(prev_sim_time_s)}"
                        )
                    try:
                        prev_time_f = float(prev_sim_time_s)
                    except OverflowError:
                        prev_time_f = math.nan
                    if not math.isfinite(prev_time_f):
                        raise RuntimeError(
                            f"invalid prior simulation time {_safe_repr(prev_sim_time_s)}"
                        )
                    if sim_time_s <= prev_time_f:
                        raise RuntimeError(
                            f"Gazebo simulation time did not advance "
                            f"({_safe_repr(prev_sim_time_s)} -> {_safe_repr(sim_time_s)})"
                        )
            if capture:
                base = link_states[base_body]
                state["snapshot"] = {
                    "sensors": compute_sensor_values(
                        sensors_meta, link_states, gravity, geometry
                    ),
                    "joints": joint_values,
                    "base_pose": {"position": base["pos"], "quaternion": base["quat"]},
                    "contacts": compute_collider_contacts(
                        colliders_meta, link_states, geometry
                    ),
                }
            state["step_updates"] = next_updates
            if has_iterations:
                state["iterations"] = info.iterations
            if sim_time_s is not None:
                state["sim_time_s"] = sim_time_s
        except Exception as exc:  # noqa: BLE001 -- stored and re-raised after server.run()
            if state["error"] is None:
                state["error"] = f"{type(exc).__name__}: {exc}"
                state["error_category"] = worker_exception_category(
                    "worker_callback_error", exc
                )

    return post


def make_entity_resolver(
    *,
    state: dict[str, Any],
    model_name: str,
    needed_links: set[str],
    joints_meta: list[dict[str, Any]],
    world_entity_fn: Any,
    world_cls: Any,
    model_cls: Any,
    link_cls: Any,
    joint_cls: Any,
) -> Any:
    """Resolve and cache Gazebo model links and joints atomically, rejecting null IDs."""

    def _require_entity(entity: Any, kind: str, name: str) -> Any:
        if not is_valid_entity(entity):
            raise RuntimeError(f"Gazebo {kind} {name!r} was not found")
        return entity

    def _resolve_entities(ecm: Any) -> None:
        if state["links"] or state["joints"]:
            return
        world = world_cls(_require_entity(world_entity_fn(ecm), "world", "world"))
        model_entity = _require_entity(
            world.model_by_name(ecm, model_name), "model", model_name
        )
        model = model_cls(model_entity)
        resolved_links: dict[str, Any] = {}
        for lname in sorted(needed_links):
            ent = _require_entity(model.link_by_name(ecm, lname), "link", lname)
            link = link_cls(ent)
            link.enable_velocity_checks(ecm, True)
            link.enable_acceleration_checks(ecm, True)
            resolved_links[lname] = link
        resolved_joints: dict[str, Any] = {}
        for j in joints_meta:
            jname = j["name"]
            sdf_jname = j.get("sdf_name", jname)
            ent = _require_entity(
                model.joint_by_name(ecm, sdf_jname), "joint", sdf_jname
            )
            joint = joint_cls(ent)
            joint.enable_position_check(ecm, True)
            joint.enable_velocity_check(ecm, True)
            resolved_joints[jname] = joint
        state["links"] = resolved_links
        state["joints"] = resolved_joints

    return _resolve_entities


def make_pre_update(
    *,
    resolve_entities: Any,
    state: dict[str, Any],
    actuators_meta: list[dict[str, Any]],
    initial_joint_positions: dict[str, float],
    joints_meta: Sequence[dict[str, Any]] | None = None,
) -> Any:
    """Build the Gazebo pre-update callback for initial joint resets and torque application."""

    def pre(info: Any, ecm: Any) -> None:
        if state["error"] is not None:
            return
        try:
            resolve_entities(ecm)
            if not state["initialized"]:
                for jname, q0 in initial_joint_positions.items():
                    if jname in state["joints"]:
                        state["joints"][jname].reset_position(ecm, [float(q0)])
                state["initialized"] = True
            if getattr(info, "paused", False):
                return
            targets = state["targets"]
            joint_states_cache: dict[str, tuple[float, float]] = {}
            for act in actuators_meta:
                jname = act["joint"]
                if jname not in joint_states_cache:
                    joint = state["joints"][jname]
                    pos_list = joint.position(ecm)
                    vel_list = joint.velocity(ecm)
                    if state.get("iterations", 0) > 0 and (
                        not pos_list or not vel_list
                    ):
                        raise RuntimeError(f"joint state unavailable for {jname!r}")
                    q = (
                        float(pos_list[0])
                        if pos_list
                        else float(initial_joint_positions.get(jname, 0.0))
                    )
                    qd = float(vel_list[0]) if vel_list else 0.0
                    joint_states_cache[jname] = (q, qd)
            tau_by_joint = compute_joint_torques(
                actuators_meta, targets, joint_states_cache, joints_meta=joints_meta
            )
            for jname, total_tau in tau_by_joint.items():
                state["joints"][jname].set_force(ecm, [total_tau])
        except Exception as exc:  # noqa: BLE001 -- stored and re-raised after server.run()
            if state["error"] is None:
                state["error"] = f"{type(exc).__name__}: {exc}"
                state["error_category"] = worker_exception_category(
                    "worker_callback_error", exc
                )

    return pre


def _finish_with_screencast(cast: ScreencastRecorder, server: Any) -> None:
    """Finish screencast recording, isolating stdio flushes before os._exit()."""
    try:
        paused_started = cast.finish(server)
    except BaseException as exc:
        if cast.paused_server_started:
            category = (
                exc.category
                if isinstance(exc, _CategorizedWorkerError)
                else worker_exception_category("worker_error", exc)
            )
            _emit_worker_error(sys.stdout, category)
            with suppress(OSError):
                sys.stderr.write(f"screencast_finish_failed: {type(exc).__name__}\n")
            with suppress(OSError):
                sys.stdout.flush()
            with suppress(OSError):
                sys.stderr.flush()
            os._exit(1)
        raise
    if paused_started:
        # The paused rendering thread started above cannot be stopped through the
        # Python bindings and would keep this process alive until the parent kills
        # it. The video and its reference are already written, so exit directly.
        with suppress(OSError):
            sys.stdout.flush()
        with suppress(OSError):
            sys.stderr.flush()
        os._exit(0)


def emit_step0_snapshot(
    stdout: Any,
    *,
    meta: dict[str, Any],
    base_body: str,
    joints_meta: list[dict[str, Any]],
    sensors_meta: list[dict[str, Any]],
    colliders_meta: list[dict[str, Any]],
    geometry: list[dict[str, Any]],
    gravity: tuple[float, ...],
    initial_joint_positions: dict[str, float],
) -> None:
    """Emit the initial step-0 observation or a categorized JSON error frame."""
    try:
        initial_link_states: dict[str, dict[str, Any]] = meta["initial_link_states"]
        base0 = initial_link_states[base_body]
        step0_values = {
            "sensors": compute_sensor_values(
                sensors_meta, initial_link_states, gravity, geometry
            ),
            "joints": {
                j["name"]: {
                    "position": float(initial_joint_positions.get(j["name"], 0.0)),
                    "velocity": 0.0,
                }
                for j in joints_meta
            },
            "base_pose": {"position": base0["pos"], "quaternion": base0["quat"]},
            "contacts": compute_collider_contacts(
                colliders_meta, initial_link_states, geometry
            ),
        }
        encoded = json.dumps({"ok": True, "values": step0_values}, allow_nan=False)
    except Exception as exc:
        _report_local_stderr(f"step 0 error: {type(exc).__name__}: {exc}")
        _emit_worker_error(stdout, worker_exception_category("worker_error", exc))
        raise SystemExit(1) from exc
    try:
        stdout.write(encoded + "\n")
        stdout.flush()
    except OSError:
        raise SystemExit(1) from None


def _parse_finite_mapping(
    meta: dict[str, Any], key: str, *, optional: bool = False
) -> dict[str, float]:
    """Validate that ``meta[key]`` is a dict mapping strings to finite real numbers."""
    if key not in meta and optional:
        return {}
    raw = meta.get(key)
    if raw is None and optional:
        return {}
    if not isinstance(raw, dict):
        raise TypeError(f"{key} must be a dict, got {type(raw).__name__}")
    parsed: dict[str, float] = {}
    for k, v in dict.items(raw):
        if type(k) is not str:
            raise TypeError(f"{key} key must be a string, got {type(k).__name__}")
        if type(v) not in (int, float):
            raise TypeError(f"{key}[{k!r}] must be a real number, got {_safe_repr(v)}")
        try:
            val = float(v)
        except OverflowError:
            val = math.inf
        if not math.isfinite(val):
            raise ValueError(f"{key}[{k!r}] must be finite, got {_safe_repr(v)}")
        parsed[k] = val
    return parsed


def _make_sigterm_guard() -> tuple[Any, Any]:
    """Return ``(terminate_handler, ignore_sigterm)`` for screencast worker teardown."""
    tearing_down = False

    def _terminate(number: int, _frame: Any) -> None:
        if tearing_down:
            return
        # A process-directed signal can be delivered to another native thread
        # even while the Python main thread masks it. Python still invokes
        # this handler on the main thread. Requeue it specifically to that
        # thread so the mask defers termination until the protected section
        # exits, rather than interrupting atomic publication or cleanup.
        if hasattr(signal, "pthread_sigmask") and number in signal.pthread_sigmask(
            signal.SIG_BLOCK, []
        ):
            signal.pthread_kill(threading.get_ident(), number)
            return
        raise SystemExit(128 + number)

    def _ignore_sigterm() -> None:
        nonlocal tearing_down
        tearing_down = True
        while True:
            try:
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                break
            except SystemExit:
                continue

    return _terminate, _ignore_sigterm


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: _robot_worker <world.sdf> <meta.json>")
    sdf_path = Path(sys.argv[1])
    meta = strict_json_loads(
        read_regular_file_text(Path(sys.argv[2]), max_bytes=MAX_JSON_FILE_BYTES)
    )
    if not isinstance(meta, dict):
        raise TypeError(
            f"meta.json must contain a JSON object, got {type(meta).__name__}"
        )
    raw_geometry = meta.get("geometry")
    if not isinstance(raw_geometry, list) or not all(
        isinstance(item, dict) for item in raw_geometry
    ):
        raise ValueError(
            f"geometry must be a list of objects, got {_safe_repr(raw_geometry)}"
        )
    for item in raw_geometry:
        if item.get("type") == "steps":
            steps_val = item.get("steps")
            if (
                type(steps_val) is not int
                or steps_val < 2
                or steps_val > MAX_RAMP_STEPS
            ):
                raise ValueError(
                    f"geometry {_safe_repr(item.get('name'))} steps must be an integer "
                    f"in [2, {MAX_RAMP_STEPS}], got {_safe_repr(steps_val)}"
                )
    if meta.get("screencast"):
        # Match the headless camera CLI, which renders with gz sim --headless-rendering.
        os.environ["DISPLAY"] = ""
        if not os.environ.get("LIBGL_ALWAYS_SOFTWARE"):
            os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
        home = os.environ.get("HOME", "")
        if not home or not os.path.isdir(home) or not os.access(home, os.W_OK):
            scratch = str(Path(sys.argv[1]).resolve().parent)
            os.environ["HOME"] = scratch
            os.environ["XDG_CACHE_HOME"] = scratch
        else:
            cache_home = os.environ.get("XDG_CACHE_HOME", "")
            if cache_home and (
                not os.path.isdir(cache_home) or not os.access(cache_home, os.W_OK)
            ):
                os.environ["XDG_CACHE_HOME"] = str(Path(sys.argv[1]).resolve().parent)
    configure_transport_env()
    import gz.math7  # noqa: F401 -- registers Pose3d/Vector3d with pybind
    from gz.sim8 import Joint, Link, Model, TestFixture, World, world_entity

    model_name: str = meta["model_name"]
    base_body: str = meta["base_body"]
    joints_meta: list[dict[str, Any]] = meta["joints"]
    actuators_meta: list[dict[str, Any]] = meta["actuators"]
    sensors_meta: list[dict[str, Any]] = meta["sensors"]
    colliders_meta: list[dict[str, Any]] = meta["colliders"]
    geometry: list[dict[str, Any]] = raw_geometry
    raw_gravity = meta["gravity"]
    if not isinstance(raw_gravity, (list, tuple)) or len(raw_gravity) != 3:
        raise ValueError(
            f"gravity must be a 3-element sequence of finite numbers, got {_safe_repr(raw_gravity)}"
        )
    gravity_vals: list[float] = []
    for g in raw_gravity:
        if isinstance(g, bool) or not isinstance(g, (int, float)):
            raise TypeError(
                f"gravity must be a 3-element sequence of finite numbers, got {_safe_repr(raw_gravity)}"
            )
        try:
            fg = float(g)
        except OverflowError:
            fg = math.inf
        if not math.isfinite(fg):
            raise ValueError(
                f"gravity must be a 3-element sequence of finite numbers, got {_safe_repr(raw_gravity)}"
            )
        gravity_vals.append(fg)
    gravity = (gravity_vals[0], gravity_vals[1], gravity_vals[2])
    period_steps = meta["period_steps"]
    if (
        isinstance(period_steps, bool)
        or not isinstance(period_steps, int)
        or period_steps < 1
        or period_steps > MAX_UINT64
    ):
        raise ValueError(
            f"period_steps must be an integer in [1, {MAX_UINT64}], "
            f"got {_safe_repr(period_steps)}"
        )
    initial_joint_positions = _parse_finite_mapping(meta, "initial_joint_positions")
    initial_actuator_targets = _parse_finite_mapping(
        meta, "initial_actuator_targets", optional=True
    )

    needed_links = {base_body}
    for s in sensors_meta:
        if s["link"] is not None:
            needed_links.add(s["link"])
        ref = s.get("ref")
        if ref is not None and ref["link"] is not None:
            needed_links.add(ref["link"])
    for c in colliders_meta:
        needed_links.add(c["link"])

    fixture = TestFixture(str(sdf_path))
    state: dict[str, Any] = {
        "initialized": False,
        "targets": dict(initial_actuator_targets),
        "snapshot": None,
        "error": None,
        "error_category": None,
        "iterations": 0,
        "sim_time_s": None,
        "step_updates": 0,
        "target_updates": None,
        "links": {},
        "joints": {},
    }

    _resolve_entities = make_entity_resolver(
        state=state,
        model_name=model_name,
        needed_links=needed_links,
        joints_meta=joints_meta,
        world_entity_fn=world_entity,
        world_cls=World,
        model_cls=Model,
        link_cls=Link,
        joint_cls=Joint,
    )
    pre = make_pre_update(
        resolve_entities=_resolve_entities,
        state=state,
        actuators_meta=actuators_meta,
        initial_joint_positions=initial_joint_positions,
        joints_meta=joints_meta,
    )
    post = make_post_update(
        resolve_entities=_resolve_entities,
        state=state,
        base_body=base_body,
        joints_meta=joints_meta,
        sensors_meta=sensors_meta,
        colliders_meta=colliders_meta,
        geometry=geometry,
        gravity=gravity,
        initial_joint_positions=initial_joint_positions,
    )

    fixture.on_pre_update(pre)
    fixture.on_post_update(post)
    fixture.finalize()

    # Emit Step 0 directly from initial world-frame FK (time_s = 0.0, zero velocities).
    # Note: gz.sim8 Server::Run(blocking=True, iterations=N, paused=True) never
    # increments processedIterations while paused and blocks forever, so every
    # server.run() call must pass paused=False.
    emit_step0_snapshot(
        sys.stdout,
        meta=meta,
        base_body=base_body,
        joints_meta=joints_meta,
        sensors_meta=sensors_meta,
        colliders_meta=colliders_meta,
        geometry=geometry,
        gravity=gravity,
        initial_joint_positions=initial_joint_positions,
    )

    prev_sigterm = None
    installed_sigterm = False
    _ignore_sigterm = lambda: None
    cast = None
    cleaned_up = False
    try:
        if meta.get("screencast"):
            import threading

            if threading.current_thread() is threading.main_thread():
                current_sigterm = signal.getsignal(signal.SIGTERM)
                if (
                    current_sigterm is not signal.SIG_IGN
                    and current_sigterm is not None
                ):
                    _terminate, _ignore_sigterm = _make_sigterm_guard()
                    prev_sigterm = signal.signal(signal.SIGTERM, _terminate)
                    installed_sigterm = True
            try:
                cast = ScreencastRecorder(sdf_path, meta["screencast"])
                cast._on_teardown = _ignore_sigterm
            except Exception as exc:
                if installed_sigterm:
                    _ignore_sigterm()
                if cast is not None:
                    with suppress(BaseException):
                        cast.abort()
                _report_local_stderr(
                    f"screencast init error: {type(exc).__name__}: {exc}"
                )
                category = (
                    exc.category
                    if isinstance(exc, _CategorizedWorkerError)
                    else worker_exception_category("worker_error", exc)
                )
                _emit_worker_error(sys.stdout, category)
                raise SystemExit(1) from exc
            except BaseException:
                if installed_sigterm:
                    _ignore_sigterm()
                if cast is not None:
                    with suppress(BaseException):
                        cast.abort()
                raise
        try:
            stopped_cleanly = run_command_loop(
                sys.stdin.buffer,
                sys.stdout,
                fixture.server(),
                state,
                period_steps,
                cast,
            )
            if cast is not None:
                if stopped_cleanly:
                    try:
                        _finish_with_screencast(cast, fixture.server())
                    except Exception as exc:
                        if installed_sigterm:
                            _ignore_sigterm()
                        try:
                            with suppress(BaseException):
                                cast.abort()
                        finally:
                            cleaned_up = True
                        _report_local_stderr(
                            f"screencast finish error: {type(exc).__name__}: {exc}"
                        )
                        category = (
                            exc.category
                            if isinstance(exc, _CategorizedWorkerError)
                            else worker_exception_category("worker_error", exc)
                        )
                        _emit_worker_error(sys.stdout, category)
                        raise SystemExit(1) from exc
                    cleaned_up = True
                else:
                    if installed_sigterm:
                        _ignore_sigterm()
                    try:
                        with suppress(Exception):
                            cast.abort()
                    finally:
                        cleaned_up = True
        except BaseException:
            if not cleaned_up:
                if installed_sigterm:
                    _ignore_sigterm()
                if cast is not None:
                    with suppress(BaseException):
                        cast.abort()
            raise
    finally:
        if installed_sigterm and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    main()
    exit_after_stdout_flush(suppress_stdout_error=True)
