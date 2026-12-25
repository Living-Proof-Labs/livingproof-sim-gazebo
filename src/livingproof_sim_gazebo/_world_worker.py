# SPDX-License-Identifier: Apache-2.0
"""Run one world probe in a fresh Gazebo server and print JSON (internal)."""

import json
import math
import sys
import threading
from pathlib import Path

import gz.math7  # noqa: F401 -- registers Pose3d/Vector3d with pybind
from gz.msgs10.contacts_pb2 import Contacts
from gz.sim8 import Joint, Link, Model, TestFixture, World, world_entity
from gz.transport13 import Node

from livingproof_sim_gazebo.realization import (
    MAX_UINT64,
    _finite_number,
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
    corners = [
        tuple(pos[i] + off[i] for i in range(3))
        for x in (lo[0], hi[0])
        for y in (lo[1], hi[1])
        for z in (lo[2], hi[2])
        for off in [_quat_rotate(quat, (x, y, z))]
    ]
    return {
        "min": [min(c[i] for c in corners) for i in range(3)],
        "max": [max(c[i] for c in corners) for i in range(3)],
    }


def rotation_deg(pose):
    q = pose.rot()
    return math.degrees(2 * math.acos(min(1.0, abs(q.w()))))


def yaw_deg(pose):
    q = pose.rot()
    return math.degrees(
        math.atan2(
            2 * (q.w() * q.z() + q.x() * q.y()), 1 - 2 * (q.y() ** 2 + q.z() ** 2)
        )
    )


def read_back(world, ecm, names, markers, *, include_probe: bool = True):
    """World boxes, rotations, place poses and probe centre, or None until boxes exist."""
    boxes, rot, quats = {}, {}, {}
    for n in names:
        link = Link(Model(world.model_by_name(ecm, n)).link_by_name(ecm, "link"))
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
    model = Model(world.model_by_name(ecm, "places"))
    for marker in markers:
        pose = Link(model.link_by_name(ecm, marker.replace("/", "--"))).world_pose(ecm)
        if pose is None:
            return None
        places[marker] = {"xyz": vec(pose.pos()), "yaw_deg": yaw_deg(pose)}
    gravity = world.gravity(ecm)
    if gravity is None:
        return None
    read = {
        "boxes": boxes,
        "rotation_deg": rot,
        "rotation_quat": quats,
        "places": places,
        "gravity": vec(gravity),
    }
    if include_probe:
        probe = world.model_by_name(ecm, "probe")
        if probe:
            pose = Link(Model(probe).link_by_name(ecm, "ball")).world_pose(ecm)
            if pose is None:
                return None
            read["probe"] = vec(pose.pos())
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
    return count


def reset_main(path, scenario):
    """Read the world back, then drive the probe (the reset is a reload; see realization.py)."""
    names = scenario["models"]
    drive, markers = scenario["reset"], scenario["markers"]
    drive_steps = _step_count(drive["seconds"], scenario["dt"], "reset drive")
    fixture = TestFixture(str(path))
    state = {"phase": "before", "enabled": False}

    def pre(info, ecm):
        world = World(world_entity(ecm))
        if not state["enabled"]:
            for n in names:
                Link(
                    Model(world.model_by_name(ecm, n)).link_by_name(ecm, "link")
                ).enable_bounding_box_checks(ecm, True)
            state["enabled"] = True
        probe = Model(world.model_by_name(ecm, "probe"))
        v = drive["speed"] if state["phase"] == "drive" else 0.0
        if state["phase"] == "hold":
            return  # keep the driven pose until the reset
        Joint(probe.joint_by_name(ecm, "probe-x")).set_velocity(ecm, [v])
        Joint(probe.joint_by_name(ecm, "probe-y")).set_velocity(ecm, [0.0])

    def post(info, ecm):
        world = World(world_entity(ecm))
        phase = state["phase"]
        if phase == "before" and phase not in state:
            read = read_back(world, ecm, names, markers)
            if read is not None:
                state[phase] = read  # first complete read of the phase
        elif phase == "drive":
            pose = Link(
                Model(world.model_by_name(ecm, "probe")).link_by_name(ecm, "ball")
            ).world_pose(ecm)
            state["driven_x"] = pose.pos().x()
            state["drive_left"] -= 1
            if state["drive_left"] <= 0:
                state["phase"] = "hold"

    fixture.on_pre_update(pre)
    fixture.on_post_update(post)
    fixture.finalize()
    server = fixture.server()
    server.run(True, 5, False)
    state["phase"], state["drive_left"] = "drive", 10**9
    if (
        drive_steps
    ):  # run(..., 0, ...) would run forever; a readback-only reload skips it
        server.run(True, drive_steps, False)
    moved = (
        state.get("driven_x", state["before"]["probe"][0]) - state["before"]["probe"][0]
    )
    print(json.dumps({"before": state["before"], "moved_x": moved}))


def main():
    path, scenario = Path(sys.argv[1]), json.loads(sys.argv[2])
    if "models" not in scenario or "markers" not in scenario:
        raise SystemExit(
            "expected scenario.models (geometry names from the world spec) and "
            "scenario.markers (place marker names)"
        )
    if "reset" in scenario:
        return reset_main(path, scenario)
    names = scenario["models"]
    run = scenario.get("run")
    steps = (
        5
        if not run
        else _step_count(
            run["settle"],
            scenario["dt"],
            "probe run",
            extra_seconds=run.get("seconds", 0.0),
        )
    )
    fixture = TestFixture(str(path))
    state = {"enabled": False, "samples": [], "read": None, "step": 0}
    contacts, lock = set(), threading.Lock()
    node = Node()

    def on_contacts(msg):
        with lock:
            for c in msg.contact:
                for col in (c.collision1.name, c.collision2.name):
                    model = col.rsplit("::", 2)[0]
                    if model != "probe":
                        contacts.add(model)

    if run and not node.subscribe(Contacts, "/probe/contact", on_contacts):
        raise RuntimeError("could not subscribe to /probe/contact")

    def pre(info, ecm):
        world = World(world_entity(ecm))
        if not state["enabled"]:
            for n in names:
                Link(
                    Model(world.model_by_name(ecm, n)).link_by_name(ecm, "link")
                ).enable_bounding_box_checks(ecm, True)
            if run:
                Link(
                    Model(world.model_by_name(ecm, "probe")).link_by_name(ecm, "ball")
                ).enable_velocity_checks(ecm, True)
            state["enabled"] = True
        if not run:
            return
        probe = Model(world.model_by_name(ecm, "probe"))
        t = info.iterations * scenario["dt"]
        vx = vy = 0.0
        if t > run["settle"] and run["axis"]:
            coord = run["axis"]
            if coord not in ("x", "y"):
                raise ValueError(f"unsupported probe run axis {coord!r}")
            if run.get("target") is None:
                v = run["speed"]
            else:
                if state["samples"]:
                    pos = state["samples"][-1][coord]
                else:
                    pose = Link(probe.link_by_name(ecm, "ball")).world_pose(ecm)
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
                        -abs(run["speed"]),
                        min(abs(run["speed"]), 10.0 * (run["target"] - pos)),
                    )
                )
            vx, vy = (v, 0.0) if coord == "x" else (0.0, v)
        Joint(probe.joint_by_name(ecm, "probe-x")).set_velocity(ecm, [vx])
        Joint(probe.joint_by_name(ecm, "probe-y")).set_velocity(ecm, [vy])

    def post(info, ecm):
        world = World(world_entity(ecm))
        if not run:
            if info.iterations < 3:
                return
            read = read_back(
                world, ecm, names, scenario["markers"], include_probe=False
            )
            if read is not None:
                state["read"] = read
            return
        ball = Link(Model(world.model_by_name(ecm, "probe")).link_by_name(ecm, "ball"))
        pose, vel = ball.world_pose(ecm), ball.world_linear_velocity(ecm)
        if pose is None or vel is None:
            return
        p, v = vec(pose.pos()), vec(vel)
        if not all(math.isfinite(a) for a in p + v):
            raise RuntimeError("non-finite probe state")
        if info.iterations % scenario.get("stride", 1):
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

    fixture.on_pre_update(pre)
    fixture.on_post_update(post)
    fixture.finalize()
    if steps:  # run(..., 0, ...) would run forever
        fixture.server().run(True, steps, False)
    if not run:
        if state["read"] is None:
            raise RuntimeError("loaded world returned no bounding boxes")
        print(json.dumps(state["read"]))
        return
    # No wall-clock wait for contact messages: whatever has arrived is supplementary only.
    with lock:
        found = sorted(contacts)
    print(json.dumps({"samples": state["samples"], "contacts": found, "steps": steps}))


if __name__ == "__main__":
    main()
