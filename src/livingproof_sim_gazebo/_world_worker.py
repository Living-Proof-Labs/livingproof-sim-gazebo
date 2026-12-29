# SPDX-License-Identifier: Apache-2.0
"""Run one world probe in a fresh Gazebo server and print JSON (internal)."""

import json
import math
import os
import sys
import threading
import uuid
from contextlib import suppress
from pathlib import Path


def configure_transport_env() -> None:
    """Keep Gazebo Transport discovery on loopback in this probe's own partition.

    Call before gz.transport or gz.sim is imported, because discovery reads
    GZ_IP and GZ_PARTITION when it starts. Explicit caller values are kept.
    """

    if not os.environ.get("GZ_IP"):
        os.environ["GZ_IP"] = "127.0.0.1"
    if not os.environ.get("GZ_PARTITION"):
        os.environ["GZ_PARTITION"] = f"livingproof_world_{uuid.uuid4().hex}"


if __name__ == "__main__":
    configure_transport_env()

import gz.math7  # noqa: F401 -- registers Pose3d/Vector3d with pybind
from gz.msgs10.contacts_pb2 import Contacts
from gz.sim8 import (
    Joint,
    Link,
    Model,
    TestFixture,
    World,
    world_entity,
)
from gz.transport13 import Node

from livingproof_sim_gazebo._worker_errors import (
    exit_after_stdout_flush,
    is_valid_entity,
    read_regular_file_text,
    strict_json_loads,
)
from livingproof_sim_gazebo.realization import (
    MAX_UINT64,
    _finite_number,
    _normalize_quat_float,
    _quat_rotate,
    _safe_repr,
)


def vec(v):
    return [v.x(), v.y(), v.z()]


def quat_list(pose):
    q = pose.rot()
    return [q.w(), q.x(), q.y(), q.z()]


def world_aabb(local_box, pose):
    """Transform all 8 corners of a link-frame AABB into the world frame.

    Avoids gz-sim8's transformAxisAlignedBox, which transforms only Min and Max
    and under-reports rotated box extents.
    """
    lo, hi = vec(local_box.min()), vec(local_box.max())
    pos = vec(pose.pos())
    quat = tuple(quat_list(pose))
    if not all(math.isfinite(v) for v in (*lo, *hi, *pos, *quat)):
        raise ValueError("non-finite bounding box or pose")
    if any(lo[i] > hi[i] for i in range(3)):
        raise ValueError("inverted bounding box")
    if max(abs(v) for v in quat) == 0.0:
        raise ValueError("invalid pose quaternion")
    q_unit = _normalize_quat_float(quat)
    corners = [
        tuple(pos[i] + off[i] for i in range(3))
        for x in (lo[0], hi[0])
        for y in (lo[1], hi[1])
        for z in (lo[2], hi[2])
        for off in [_quat_rotate(q_unit, (x, y, z))]
    ]
    if not all(math.isfinite(coord) for c in corners for coord in c):
        raise ValueError("non-finite transformed bounding box")
    return {
        "min": [min(c[i] for c in corners) for i in range(3)],
        "max": [max(c[i] for c in corners) for i in range(3)],
    }


def rotation_deg(pose):
    q = pose.rot()
    quat = (q.w(), q.x(), q.y(), q.z())
    if not all(math.isfinite(v) for v in quat) or max(abs(v) for v in quat) == 0.0:
        return math.nan
    w, x, y, z = _normalize_quat_float(quat)
    return math.degrees(2.0 * math.atan2(math.hypot(x, y, z), abs(w)))


def yaw_deg(pose):
    q = pose.rot()
    quat = (q.w(), q.x(), q.y(), q.z())
    if not all(math.isfinite(v) for v in quat) or max(abs(v) for v in quat) == 0.0:
        return math.nan
    w, x, y, z = _normalize_quat_float(quat)
    return math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _require_entity(entity, kind: str, name: str):
    if not is_valid_entity(entity):
        raise RuntimeError(f"Gazebo world is missing {kind} {_safe_repr(name)}")
    return entity


def read_back(world, ecm, names, markers, *, include_probe: bool = True):
    """World boxes, rotations, place poses and probe centre, or None until boxes exist."""
    boxes, rot, quats = {}, {}, {}
    for n in names:
        model_ent = _require_entity(world.model_by_name(ecm, n), "model", n)
        link_ent = _require_entity(
            Model(model_ent).link_by_name(ecm, "link"), "link", f"{n}/link"
        )
        link = Link(link_ent)
        local_box = link.axis_aligned_box(ecm)
        if local_box is None:
            return None
        pose = link.world_pose(ecm)
        if pose is None:
            return None
        boxes[n] = world_aabb(local_box, pose)
        rot[n] = rotation_deg(pose)
        quats[n] = quat_list(pose)
    places = {}
    places_ent = _require_entity(world.model_by_name(ecm, "places"), "model", "places")
    model = Model(places_ent)
    for marker in markers:
        link_name = marker.replace("/", "--")
        link_ent = _require_entity(
            model.link_by_name(ecm, link_name), "link", f"places/{link_name}"
        )
        pose = Link(link_ent).world_pose(ecm)
        if pose is None:
            return None
        xyz = vec(pose.pos())
        quat = tuple(quat_list(pose))
        if not all(math.isfinite(v) for v in (*xyz, *quat)):
            raise ValueError(f"non-finite place pose for {_safe_repr(marker)}")
        if max(abs(v) for v in quat) == 0.0:
            raise ValueError(f"invalid place pose quaternion for {_safe_repr(marker)}")
        yaw = yaw_deg(pose)
        if not math.isfinite(yaw):
            raise ValueError(f"non-finite place yaw for {_safe_repr(marker)}")
        places[marker] = {"xyz": xyz, "yaw_deg": yaw}
    gravity = world.gravity(ecm)
    if gravity is None:
        return None
    gravity_vec = vec(gravity)
    if not all(math.isfinite(v) for v in gravity_vec):
        raise ValueError("non-finite world gravity")
    read = {
        "boxes": boxes,
        "rotation_deg": rot,
        "rotation_quat": quats,
        "places": places,
        "gravity": gravity_vec,
    }
    if include_probe:
        probe = world.model_by_name(ecm, "probe")
        if is_valid_entity(probe):
            ball_ent = _require_entity(
                Model(probe).link_by_name(ecm, "ball"), "link", "probe/ball"
            )
            pose = Link(ball_ent).world_pose(ecm)
            if pose is None:
                return None
            probe_xyz = vec(pose.pos())
            if not all(math.isfinite(v) for v in probe_xyz):
                raise ValueError("non-finite probe pose")
            read["probe"] = probe_xyz
    return read


def _step_count(
    seconds: float, dt: float, label: str, *, extra_seconds: float = 0.0
) -> int:
    for name, value in (("duration", seconds), ("extra duration", extra_seconds)):
        if not _finite_number(value):
            raise ValueError(
                f"{label} {name} {_safe_repr(value)} s must be a finite number."
            )
        if value < 0.0:
            raise ValueError(f"{label} {name} {_safe_repr(value)} s must be >= 0.")
    if not _finite_number(dt):
        raise ValueError(f"{label} dt {_safe_repr(dt)} s must be a finite number.")
    if dt <= 0.0:
        raise ValueError(f"{label} dt {_safe_repr(dt)} s must be > 0.")
    total = seconds + extra_seconds
    if not _finite_number(total):
        raise ValueError(
            f"{label} total duration {_safe_repr(total)} s must be a finite number."
        )
    try:
        ratio = total / dt
    except (OverflowError, ZeroDivisionError) as exc:
        raise ValueError(
            f"{label} duration {_safe_repr(total)} s is not a finite multiple of "
            f"dt {_safe_repr(dt)} s."
        ) from exc
    if not math.isfinite(ratio):
        raise ValueError(
            f"{label} duration {_safe_repr(total)} s is not a finite multiple of "
            f"dt {_safe_repr(dt)} s."
        )
    count = round(ratio)
    if count > MAX_UINT64:
        raise ValueError(
            f"{label} duration {_safe_repr(total)} s exceeds the uint64 step limit "
            f"({MAX_UINT64}) for dt {_safe_repr(dt)} s."
        )
    try:
        reconstructed = count * dt
        is_finite = math.isfinite(reconstructed)
    except OverflowError as exc:
        raise ValueError(
            f"{label} duration {_safe_repr(total)} s overflows finite float seconds "
            f"when rounded to {count} steps of dt {_safe_repr(dt)} s."
        ) from exc
    if not is_finite:
        raise ValueError(
            f"{label} duration {_safe_repr(total)} s overflows finite float seconds "
            f"when rounded to {count} steps of dt {_safe_repr(dt)} s."
        )
    return count


def _finite_float(value, label: str) -> float:
    if not _finite_number(value):
        raise ValueError(f"{label} {_safe_repr(value)} must be a finite number.")
    return float(value)


def reset_main(path, scenario):
    """Read the world back, then drive the probe (the reset is a reload; see realization.py)."""
    if "dt" not in scenario:
        raise SystemExit("expected scenario.dt when scenario.reset is provided")
    drive = scenario["reset"]
    for key in ("seconds", "speed"):
        if key not in drive:
            raise SystemExit(
                f"expected scenario.reset.{key} when scenario.reset is provided"
            )
    names = scenario["models"]
    markers = scenario["markers"]
    drive_steps = _step_count(drive["seconds"], scenario["dt"], "reset drive")
    drive_speed = _finite_float(drive["speed"], "reset drive speed")
    fixture = TestFixture(str(path))
    state = {
        "phase": "before",
        "enabled": False,
        "error": None,
        "before_prev_iter": None,
        "before_ticks": 0,
        "drive_prev_iter": None,
        "drive_ticks": 0,
    }

    def pre(info, ecm):
        if state["error"] is not None or getattr(info, "paused", False):
            return
        try:
            world = World(_require_entity(world_entity(ecm), "world", "world"))
            if not state["enabled"]:
                for n in names:
                    model_ent = _require_entity(world.model_by_name(ecm, n), "model", n)
                    link_ent = _require_entity(
                        Model(model_ent).link_by_name(ecm, "link"),
                        "link",
                        f"{n}/link",
                    )
                    Link(link_ent).enable_bounding_box_checks(ecm, True)
                state["enabled"] = True
            probe_ent = _require_entity(
                world.model_by_name(ecm, "probe"), "model", "probe"
            )
            probe = Model(probe_ent)
            v = drive_speed if state["phase"] == "drive" else 0.0
            if state["phase"] == "hold":
                return  # keep the driven pose until the reset
            joint_x = _require_entity(
                probe.joint_by_name(ecm, "probe-x"), "joint", "probe/probe-x"
            )
            joint_y = _require_entity(
                probe.joint_by_name(ecm, "probe-y"), "joint", "probe/probe-y"
            )
            Joint(joint_x).set_velocity(ecm, [v])
            Joint(joint_y).set_velocity(ecm, [0.0])
        except Exception as exc:  # noqa: BLE001 -- stored and re-raised after server.run()
            if state["error"] is None:
                state["error"] = exc

    def _check_phase_iteration(phase: str, phase_key: str, iteration) -> None:
        if type(iteration) is not int or iteration < 1:
            raise RuntimeError(
                f"expected positive integer iteration in {phase} phase, "
                f"got {_safe_repr(iteration)}"
            )
        prev_iter = state[phase_key]
        if prev_iter is not None:
            if iteration != prev_iter + 1:
                raise RuntimeError(
                    f"expected iteration {prev_iter + 1} in {phase} phase, "
                    f"got {_safe_repr(iteration)}"
                )
        elif phase == "before":
            if iteration != 1:
                raise RuntimeError(
                    f"expected iteration 1 in before phase, got {_safe_repr(iteration)}"
                )
        elif phase == "drive":
            before_last = state["before_prev_iter"]
            if before_last is not None and iteration not in (1, before_last + 1):
                raise RuntimeError(
                    f"expected iteration 1 or {before_last + 1} in drive phase, "
                    f"got {_safe_repr(iteration)}"
                )
        state[phase_key] = iteration

    def post(info, ecm):
        if state["error"] is not None or getattr(info, "paused", False):
            return
        try:
            world = World(_require_entity(world_entity(ecm), "world", "world"))
            phase = state["phase"]
            if phase == "before":
                _check_phase_iteration("before", "before_prev_iter", info.iterations)
                state["before_ticks"] += 1
                if info.iterations >= 3:
                    read = read_back(world, ecm, names, markers)
                    if read is not None:
                        state[phase] = read  # retain latest complete pre-drive read
            elif phase == "drive":
                _check_phase_iteration("drive", "drive_prev_iter", info.iterations)
                state["drive_ticks"] += 1
                probe_ent = _require_entity(
                    world.model_by_name(ecm, "probe"), "model", "probe"
                )
                ball_ent = _require_entity(
                    Model(probe_ent).link_by_name(ecm, "ball"), "link", "probe/ball"
                )
                pose = Link(ball_ent).world_pose(ecm)
                if pose is not None:
                    xyz = vec(pose.pos())
                    if not all(math.isfinite(coord) for coord in xyz):
                        raise RuntimeError("non-finite probe state")
                    state["driven_x"] = xyz[0]
                state["drive_left"] -= 1
                if state["drive_left"] <= 0:
                    state["phase"] = "hold"
            elif phase == "hold":
                state["drive_ticks"] += 1
        except Exception as exc:  # noqa: BLE001 -- stored and re-raised after server.run()
            if state["error"] is None:
                state["error"] = exc

    fixture.on_pre_update(pre)
    fixture.on_post_update(post)
    fixture.finalize()
    server = fixture.server()
    ran = server.run(True, 5, False)
    if state["error"] is not None:
        raise state["error"]
    if ran is False:
        raise RuntimeError(
            "Gazebo server.run() returned False before completing world readback"
        )
    if state["before_ticks"] != 5 or state["before_prev_iter"] != 5:
        raise RuntimeError(
            f"expected 5 world readback steps, got {state['before_ticks']}"
        )
    if "before" not in state:
        raise RuntimeError(
            "loaded world readback failed (missing boxes, poses, or gravity)"
        )
    if "probe" not in state["before"]:
        raise RuntimeError("loaded world returned no probe pose")
    before_probe = state["before"]["probe"]
    if not all(math.isfinite(coord) for coord in before_probe):
        raise RuntimeError("non-finite probe state")
    before_x = before_probe[0]
    state["phase"], state["drive_left"], state["drive_ticks"] = "drive", drive_steps, 0
    if (
        drive_steps
    ):  # run(..., 0, ...) would run forever; a readback-only reload skips it
        ran = server.run(True, drive_steps, False)
        if state["error"] is not None:
            raise state["error"]
        if ran is False:
            raise RuntimeError(
                "Gazebo server.run() returned False before completing reset drive"
            )
        if state["drive_left"] != 0 or state["drive_ticks"] != drive_steps:
            raise RuntimeError(
                f"expected {drive_steps} reset drive steps, got {state['drive_ticks']}"
            )
        if "driven_x" not in state:
            raise RuntimeError("probe pose unavailable during reset drive")
    moved = state.get("driven_x", before_x) - before_x
    if not math.isfinite(moved):
        raise RuntimeError("non-finite probe state")
    print(json.dumps({"before": state["before"], "moved_x": moved}, allow_nan=False))


_SCENARIO_KEYS = frozenset({"models", "markers", "dt", "stride", "run", "reset"})
_RUN_KEYS = frozenset({"name", "settle", "seconds", "axis", "speed", "target"})
_RESET_KEYS = frozenset({"seconds", "speed"})


def _load_scenario(raw: str) -> dict:
    if raw.startswith("@"):
        if len(raw) == 1:
            raise SystemExit("expected scenario file path after '@'")
        scenario_file = Path(raw[1:])
        try:
            text = read_regular_file_text(scenario_file)
        except UnicodeDecodeError as exc:
            raise SystemExit(
                f"scenario file {scenario_file.name} is not valid UTF-8: {exc.reason}"
            ) from exc
        except (OSError, ValueError) as exc:
            detail = (
                exc.strerror
                if isinstance(exc, OSError) and exc.strerror
                else type(exc).__name__
            )
            raise SystemExit(
                f"could not read scenario file: {detail}"
                if isinstance(exc, ValueError)
                else f"could not read scenario file {scenario_file.name}: {detail}"
            ) from exc
    else:
        text = raw
    try:
        scenario = strict_json_loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"invalid scenario JSON: {exc.msg}") from exc
    except ValueError as exc:
        raise SystemExit(f"invalid scenario JSON: {exc}") from exc
    if not isinstance(scenario, dict):
        raise SystemExit("expected scenario JSON object")
    for key in scenario:
        if type(key) is not str or key not in _SCENARIO_KEYS:
            raise SystemExit(
                f"unexpected scenario key {_safe_repr(key)}; "
                f"expected keys from {sorted(_SCENARIO_KEYS)}"
            )
    if "models" not in scenario or "markers" not in scenario:
        raise SystemExit(
            "expected scenario.models (geometry names from the world spec) and "
            "scenario.markers (place marker names)"
        )
    if not isinstance(scenario["models"], list) or not all(
        type(name) is str for name in scenario["models"]
    ):
        raise SystemExit("expected scenario.models to be a list of strings")
    if not isinstance(scenario["markers"], list) or not all(
        type(name) is str for name in scenario["markers"]
    ):
        raise SystemExit("expected scenario.markers to be a list of strings")
    if "run" in scenario and scenario["run"] is not None:
        run = scenario["run"]
        if not isinstance(run, dict):
            raise SystemExit("expected scenario.run to be an object")
        for key in run:
            if type(key) is not str or key not in _RUN_KEYS:
                raise SystemExit(
                    f"unexpected scenario.run key {_safe_repr(key)}; "
                    f"expected keys from {sorted(_RUN_KEYS)}"
                )
        if "dt" not in scenario:
            raise SystemExit("expected scenario.dt when scenario.run is provided")
        if "settle" not in run:
            raise SystemExit(
                "expected scenario.run.settle when scenario.run is provided"
            )
        if "name" in run and type(run["name"]) is not str:
            raise SystemExit("expected scenario.run.name to be a string")
    if "reset" in scenario and scenario["reset"] is not None:
        reset = scenario["reset"]
        if not isinstance(reset, dict):
            raise SystemExit("expected scenario.reset to be an object")
        for key in reset:
            if type(key) is not str or key not in _RESET_KEYS:
                raise SystemExit(
                    f"unexpected scenario.reset key {_safe_repr(key)}; "
                    f"expected keys from {sorted(_RESET_KEYS)}"
                )
        if "dt" not in scenario:
            raise SystemExit("expected scenario.dt when scenario.reset is provided")
        for key in ("seconds", "speed"):
            if key not in reset:
                raise SystemExit(
                    f"expected scenario.reset.{key} when scenario.reset is provided"
                )
        if scenario.get("run") is not None:
            raise SystemExit("scenario cannot specify both 'reset' and 'run'")
    return scenario


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: _world_worker <world.sdf> <scenario-json|@file>")
    path = Path(sys.argv[1])
    scenario = _load_scenario(sys.argv[2])
    stride = scenario.get("stride", 1)
    if type(stride) is not int or stride < 1:
        raise ValueError(
            f"probe run stride {_safe_repr(stride)} must be a positive integer."
        )
    if "reset" in scenario and scenario["reset"] is not None:
        return reset_main(path, scenario)
    names = scenario["models"]
    run = scenario.get("run")
    if run is None and "dt" in scenario:
        dt_val = scenario["dt"]
        if not _finite_number(dt_val):
            raise ValueError(
                f"probe dt {_safe_repr(dt_val)} s must be a finite number."
            )
        if float(dt_val) <= 0.0:
            raise ValueError(f"probe dt {_safe_repr(dt_val)} s must be > 0.")
    settle_steps = (
        0
        if run is None
        else _step_count(run["settle"], scenario["dt"], "probe run settle")
    )
    steps = (
        5
        if run is None
        else _step_count(
            run["settle"],
            scenario["dt"],
            "probe run",
            extra_seconds=run.get("seconds", 0.0),
        )
    )
    coord = None
    run_speed = 0.0
    run_target = None
    if run and run.get("axis") is not None:
        coord = run["axis"]
        if type(coord) is not str or coord not in ("x", "y"):
            raise ValueError(f"unsupported probe run axis {_safe_repr(coord)}")
        run_speed = _finite_float(run.get("speed"), "probe run speed")
        if run.get("target") is not None:
            run_target = _finite_float(run["target"], "probe run target")
    elif run:
        if run.get("speed") is not None:
            _finite_float(run["speed"], "probe run speed")
        if run.get("target") is not None:
            _finite_float(run["target"], "probe run target")
    fixture = TestFixture(str(path))
    state = {
        "enabled": False,
        "samples": [],
        "read": None,
        "error": None,
        "post_steps": 0,
    }
    contacts, lock = set(), threading.Lock()

    def on_contacts(msg):
        with lock:
            for c in msg.contact:
                for col in (c.collision1.name, c.collision2.name):
                    if not col:
                        continue
                    model = col.rsplit("::", 2)[0]
                    if model and model != "probe":
                        contacts.add(model)

    node = None
    subscribed = False
    if run:
        node = Node()
        if not node.subscribe(Contacts, "/probe/contact", on_contacts):
            raise RuntimeError("could not subscribe to /probe/contact")
        subscribed = True

    def pre(info, ecm):
        if state["error"] is not None or getattr(info, "paused", False):
            return
        try:
            world = World(_require_entity(world_entity(ecm), "world", "world"))
            if not state["enabled"]:
                for n in names:
                    model_ent = _require_entity(world.model_by_name(ecm, n), "model", n)
                    link_ent = _require_entity(
                        Model(model_ent).link_by_name(ecm, "link"),
                        "link",
                        f"{n}/link",
                    )
                    if not run:
                        Link(link_ent).enable_bounding_box_checks(ecm, True)
                if run:
                    probe_ent = _require_entity(
                        world.model_by_name(ecm, "probe"), "model", "probe"
                    )
                    ball_ent = _require_entity(
                        Model(probe_ent).link_by_name(ecm, "ball"),
                        "link",
                        "probe/ball",
                    )
                    Link(ball_ent).enable_velocity_checks(ecm, True)
                state["enabled"] = True
            if not run:
                return
            probe_ent = _require_entity(
                world.model_by_name(ecm, "probe"), "model", "probe"
            )
            probe = Model(probe_ent)
            vx = vy = 0.0
            if coord is not None:
                if type(info.iterations) is not int:
                    raise RuntimeError(
                        f"expected integer iteration, got {_safe_repr(info.iterations)}"
                    )
                if info.iterations > settle_steps:
                    if run_target is None:
                        v = run_speed
                    else:
                        if stride == 1 and state["samples"]:
                            pos = state["samples"][-1][coord]
                        else:
                            ball_ent = _require_entity(
                                probe.link_by_name(ecm, "ball"), "link", "probe/ball"
                            )
                            pose = Link(ball_ent).world_pose(ecm)
                            if pose is None:
                                pos = None
                            else:
                                pos = pose.pos().x() if coord == "x" else pose.pos().y()
                                if not math.isfinite(pos):
                                    raise RuntimeError("non-finite probe state")
                        v = (
                            0.0
                            if pos is None
                            else max(
                                -abs(run_speed),
                                min(abs(run_speed), 10.0 * (run_target - pos)),
                            )
                        )
                        if v == 0.0:
                            v = 0.0
                    vx, vy = (v, 0.0) if coord == "x" else (0.0, v)
            joint_x = _require_entity(
                probe.joint_by_name(ecm, "probe-x"), "joint", "probe/probe-x"
            )
            joint_y = _require_entity(
                probe.joint_by_name(ecm, "probe-y"), "joint", "probe/probe-y"
            )
            Joint(joint_x).set_velocity(ecm, [vx])
            Joint(joint_y).set_velocity(ecm, [vy])
        except Exception as exc:  # noqa: BLE001 -- stored and re-raised after server.run()
            if state["error"] is None:
                state["error"] = exc

    def post(info, ecm):
        if state["error"] is not None or getattr(info, "paused", False):
            return
        try:
            world = World(_require_entity(world_entity(ecm), "world", "world"))
            if not run:
                expected_iteration = state["post_steps"] + 1
                if (
                    type(info.iterations) is not int
                    or info.iterations != expected_iteration
                ):
                    raise RuntimeError(
                        f"expected iteration {expected_iteration}, got {_safe_repr(info.iterations)}"
                    )
                state["post_steps"] = expected_iteration
                if info.iterations < 3:
                    return
                read = read_back(
                    world, ecm, names, scenario["markers"], include_probe=False
                )
                if read is not None:
                    state["read"] = read
                return
            probe_ent = _require_entity(
                world.model_by_name(ecm, "probe"), "model", "probe"
            )
            ball_ent = _require_entity(
                Model(probe_ent).link_by_name(ecm, "ball"), "link", "probe/ball"
            )
            ball = Link(ball_ent)
            pose, vel = ball.world_pose(ecm), ball.world_linear_velocity(ecm)
            p = None if pose is None else vec(pose.pos())
            v = None if vel is None else vec(vel)
            if p is not None and not all(math.isfinite(a) for a in p):
                raise RuntimeError(
                    f"non-finite probe state at iteration {_safe_repr(info.iterations)}"
                )
            if v is not None and not all(math.isfinite(a) for a in v):
                raise RuntimeError(
                    f"non-finite probe state at iteration {_safe_repr(info.iterations)}"
                )
            if p is None or v is None:
                raise RuntimeError(
                    f"probe state unavailable at iteration {_safe_repr(info.iterations)}"
                )
            expected_iteration = state["post_steps"] + 1
            if (
                type(info.iterations) is not int
                or info.iterations != expected_iteration
            ):
                raise RuntimeError(
                    f"expected iteration {expected_iteration}, got {_safe_repr(info.iterations)}"
                )
            state["post_steps"] = expected_iteration
            if info.iterations % stride:
                return  # sample at the shared rate: every stride-th physics step
            state["samples"].append(
                {
                    "t": info.iterations * scenario["dt"],
                    "x": p[0],
                    "y": p[1],
                    "z": p[2],
                    "vx": v[0],
                    "vy": v[1],
                }
            )
        except Exception as exc:  # noqa: BLE001 -- stored and re-raised after server.run()
            if state["error"] is None:
                state["error"] = exc

    try:
        fixture.on_pre_update(pre)
        fixture.on_post_update(post)
        fixture.finalize()
        if steps:  # run(..., 0, ...) would run forever
            ran = fixture.server().run(True, steps, False)
            if state["error"] is not None:
                raise state["error"]
            if ran is False:
                raise RuntimeError(
                    "Gazebo server.run() returned False before completing the probe run"
                )
        if not run:
            if state["post_steps"] != steps:
                raise RuntimeError(
                    f"expected {steps} readback steps, got {state['post_steps']}"
                )
            if state["read"] is None:
                raise RuntimeError(
                    "loaded world readback failed (missing boxes, poses, or gravity)"
                )
            print(json.dumps(state["read"], allow_nan=False))
            return
        expected_samples = steps // stride
        if len(state["samples"]) != expected_samples:
            raise RuntimeError(
                f"expected {expected_samples} samples, got {len(state['samples'])}"
            )
        if state["post_steps"] != steps:
            raise RuntimeError(f"expected {steps} steps, got {state['post_steps']}")
    finally:
        if subscribed and node is not None:
            unsub = getattr(node, "unsubscribe", None)
            if callable(unsub):
                with suppress(Exception):
                    unsub("/probe/contact")
            node = None
    # No wall-clock wait for contact messages: whatever has arrived is supplementary only.
    with lock:
        found = sorted(contacts)
    print(
        json.dumps(
            {"samples": state["samples"], "contacts": found, "steps": steps},
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
    exit_after_stdout_flush()
