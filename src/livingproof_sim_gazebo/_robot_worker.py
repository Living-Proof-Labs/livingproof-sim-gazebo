# SPDX-License-Identifier: Apache-2.0
"""Closed-loop Gazebo worker for one robot trial (internal).

Communicates with GazeboSimulator.run_with_robot over line-delimited JSON on
stdin/stdout so the caller runs robot.control() in-process while Gazebo steps
in an isolated server process.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

from livingproof_sim_gazebo.mjcf_to_sdf import (
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_rotate,
)


def _cross(
    a: tuple[float, float, float], b: tuple[float, float, float]
) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def compute_actuator_force(
    actuator: dict[str, Any], target: float, position: float, velocity: float
) -> float:
    """Compute joint torque/force from an MJCF actuator definition."""
    c_lo, c_hi = actuator["ctrlrange"]
    u = max(float(c_lo), min(float(c_hi), float(target)))
    if actuator["kind"] == "motor":
        raw = u
    else:
        kp = float(actuator["kp"])
        kv = float(actuator["kv"])
        raw = kp * (u - float(position)) - kv * float(velocity)
    f_lo, f_hi = actuator["forcerange"]
    return max(float(f_lo), min(float(f_hi), raw))


def compute_sensor_values(
    sensors: list[dict[str, Any]],
    link_states: dict[str, dict[str, Any]],
    gravity: tuple[float, float, float],
) -> dict[str, list[float]]:
    """Compute MJCF-compatible sensor readings from Gazebo link states."""

    def _frame_state(
        spec: dict[str, Any],
    ) -> tuple[
        tuple[float, float, float],
        tuple[float, float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]:
        st = link_states[spec["link"]]
        lpos = tuple(st["pos"])
        lquat = quat_normalize(tuple(st["quat"]))
        lvel = tuple(st["linvel"])
        lang = tuple(st["angvel"])
        lacc = tuple(st["linacc"])
        off = quat_rotate(lquat, tuple(spec["local_pos"]))
        pos = (lpos[0] + off[0], lpos[1] + off[1], lpos[2] + off[2])
        quat = quat_normalize(quat_mul(lquat, tuple(spec["local_quat"])))
        vel_off = _cross(lang, off)
        linvel = (lvel[0] + vel_off[0], lvel[1] + vel_off[1], lvel[2] + vel_off[2])
        return pos, quat, linvel, lang, lacc

    out: dict[str, list[float]] = {}
    for spec in sensors:
        pos, quat, linvel, angvel, linacc = _frame_state(spec)
        stype = spec["type"]
        if stype == "velocimeter":
            out[spec["name"]] = list(quat_rotate(quat_conj(quat), linvel))
        elif stype == "gyro":
            out[spec["name"]] = list(quat_rotate(quat_conj(quat), angvel))
        elif stype == "accelerometer":
            proper = (
                linacc[0] - gravity[0],
                linacc[1] - gravity[1],
                linacc[2] - gravity[2],
            )
            out[spec["name"]] = list(quat_rotate(quat_conj(quat), proper))
        elif stype == "framequat":
            out[spec["name"]] = [quat[0], quat[1], quat[2], quat[3]]
        elif stype == "framepos":
            if "ref" in spec:
                rpos, rquat, _, _, _ = _frame_state(spec["ref"])
                diff = (pos[0] - rpos[0], pos[1] - rpos[1], pos[2] - rpos[2])
                out[spec["name"]] = list(quat_rotate(quat_conj(rquat), diff))
            else:
                out[spec["name"]] = [pos[0], pos[1], pos[2]]
        elif stype == "framezaxis":
            out[spec["name"]] = list(quat_rotate(quat, (0.0, 0.0, 1.0)))
        elif stype == "framexaxis":
            out[spec["name"]] = list(quat_rotate(quat, (1.0, 0.0, 0.0)))
        elif stype == "frameyaxis":
            out[spec["name"]] = list(quat_rotate(quat, (0.0, 1.0, 0.0)))
        elif stype == "framelinvel":
            out[spec["name"]] = [linvel[0], linvel[1], linvel[2]]
        elif stype == "frameangvel":
            out[spec["name"]] = [angvel[0], angvel[1], angvel[2]]
    return out


def _point_aabb_distance(
    point: tuple[float, float, float], box: dict[str, Any]
) -> float:
    lo = [box["centre"][i] - box["size"][i] * 0.5 for i in range(3)]
    hi = [box["centre"][i] + box["size"][i] * 0.5 for i in range(3)]
    return math.sqrt(
        sum(max(lo[i] - point[i], 0.0, point[i] - hi[i]) ** 2 for i in range(3))
    )


def compute_collider_contacts(
    colliders: list[dict[str, Any]],
    link_states: dict[str, dict[str, Any]],
    geometry: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute robot-collider vs world-box contacts from link world poses."""
    found: list[dict[str, Any]] = []
    for col in colliders:
        st = link_states.get(col["link"])
        if st is None:
            continue
        lpos = tuple(st["pos"])
        lquat = quat_normalize(tuple(st["quat"]))
        off = quat_rotate(lquat, tuple(col["local_pos"]))
        centre = (lpos[0] + off[0], lpos[1] + off[1], lpos[2] + off[2])
        gquat = quat_normalize(quat_mul(lquat, tuple(col["local_quat"])))
        shape = col["shape"]
        params = col["params"]
        if shape == "sphere":
            radius = float(params["radius"])
            sample_points = [centre]
        elif shape in ("capsule", "cylinder"):
            radius = float(params["radius"])
            half_len = 0.5 * float(params["length"])
            axis = quat_rotate(gquat, (0.0, 0.0, half_len))
            sample_points = [
                centre,
                (centre[0] + axis[0], centre[1] + axis[1], centre[2] + axis[2]),
                (centre[0] - axis[0], centre[1] - axis[1], centre[2] - axis[2]),
            ]
        elif shape == "box":
            sx, sy, sz = params["size"]
            radius = 0.0
            sample_points = [centre]
            for dx in (-0.5 * sx, 0.5 * sx):
                for dy in (-0.5 * sy, 0.5 * sy):
                    for dz in (-0.5 * sz, 0.5 * sz):
                        rot = quat_rotate(gquat, (dx, dy, dz))
                        sample_points.append(
                            (centre[0] + rot[0], centre[1] + rot[1], centre[2] + rot[2])
                        )
        else:
            continue

        for box in geometry:
            best_depth: float | None = None
            for pt in sample_points:
                dist = _point_aabb_distance(pt, box)
                depth = radius - dist
                if depth >= -1e-6 and (best_depth is None or depth > best_depth):
                    best_depth = depth
            if best_depth is not None:
                geom_a, geom_b = sorted((col["name"], box["name"]))
                found.append(
                    {"geom_a": geom_a, "geom_b": geom_b, "depth": max(0.0, best_depth)}
                )
    found.sort(key=lambda item: (item["geom_a"], item["geom_b"], item["depth"]))
    return found


def _vec3(v: Any) -> list[float]:
    if v is None:
        return [0.0, 0.0, 0.0]
    return [float(v.x()), float(v.y()), float(v.z())]


def main() -> None:
    import gz.math7  # noqa: F401 -- registers Pose3d/Vector3d with pybind
    from gz.sim8 import Joint, Link, Model, TestFixture, World, world_entity

    sdf_path = Path(sys.argv[1])
    meta = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    model_name: str = meta["model_name"]
    base_body: str = meta["base_body"]
    joints_meta: list[dict[str, Any]] = meta["joints"]
    actuators_meta: list[dict[str, Any]] = meta["actuators"]
    sensors_meta: list[dict[str, Any]] = meta["sensors"]
    colliders_meta: list[dict[str, Any]] = meta["colliders"]
    geometry: list[dict[str, Any]] = meta["geometry"]
    gravity = tuple(float(g) for g in meta["gravity"])
    period_steps = int(meta["period_steps"])
    initial_joint_positions: dict[str, float] = meta["initial_joint_positions"]

    needed_links = {base_body}
    for s in sensors_meta:
        needed_links.add(s["link"])
        if "ref" in s:
            needed_links.add(s["ref"]["link"])
    for c in colliders_meta:
        needed_links.add(c["link"])

    fixture = TestFixture(str(sdf_path))
    state: dict[str, Any] = {
        "initialized": False,
        "targets": {},
        "has_targets": False,
        "snapshot": None,
        "error": None,
        "links": {},
        "joints": {},
    }

    def _resolve_entities(ecm: Any) -> None:
        if state["links"]:
            return
        world = World(world_entity(ecm))
        model_entity = world.model_by_name(ecm, model_name)
        model = Model(model_entity)
        for lname in sorted(needed_links):
            ent = model.link_by_name(ecm, lname)
            link = Link(ent)
            link.enable_velocity_checks(ecm, True)
            link.enable_acceleration_checks(ecm, True)
            state["links"][lname] = link
        for j in joints_meta:
            jname = j["name"]
            ent = model.joint_by_name(ecm, jname)
            joint = Joint(ent)
            joint.enable_position_check(ecm, True)
            joint.enable_velocity_check(ecm, True)
            state["joints"][jname] = joint

    def pre(info: Any, ecm: Any) -> None:
        try:
            _resolve_entities(ecm)
            if not state["initialized"]:
                for jname, q0 in initial_joint_positions.items():
                    if jname in state["joints"]:
                        state["joints"][jname].reset_position(ecm, [float(q0)])
                state["initialized"] = True
            if info.paused:
                return
            if not state["has_targets"]:
                return
            targets = state["targets"]
            for act in actuators_meta:
                jname = act["joint"]
                joint = state["joints"][jname]
                pos_list = joint.position(ecm)
                vel_list = joint.velocity(ecm)
                q = (
                    float(pos_list[0])
                    if pos_list
                    else float(initial_joint_positions.get(jname, 0.0))
                )
                qd = float(vel_list[0]) if vel_list else 0.0
                target = float(targets.get(act["name"], 0.0))
                tau = compute_actuator_force(act, target, q, qd)
                joint.set_force(ecm, [tau])
        except (RuntimeError, KeyError, TypeError, ValueError, IndexError) as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"

    def post(info: Any, ecm: Any) -> None:
        try:
            _resolve_entities(ecm)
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
                link_states[lname] = {
                    "pos": pos,
                    "quat": quat,
                    "linvel": _vec3(link.world_linear_velocity(ecm)),
                    "angvel": _vec3(link.world_angular_velocity(ecm)),
                    "linacc": _vec3(link.world_linear_acceleration(ecm)),
                }
            joint_values: dict[str, dict[str, float]] = {}
            for j in joints_meta:
                jname = j["name"]
                joint = state["joints"][jname]
                pos_list = joint.position(ecm)
                vel_list = joint.velocity(ecm)
                q = (
                    float(pos_list[0])
                    if pos_list
                    else float(initial_joint_positions.get(jname, 0.0))
                )
                qd = float(vel_list[0]) if vel_list else 0.0
                if not (math.isfinite(q) and math.isfinite(qd)):
                    raise RuntimeError(f"non-finite joint state on {jname!r}")
                joint_values[jname] = {"position": q, "velocity": qd}
            base = link_states[base_body]
            state["snapshot"] = {
                "sensors": compute_sensor_values(sensors_meta, link_states, gravity),
                "joints": joint_values,
                "base_pose": {"position": base["pos"], "quaternion": base["quat"]},
                "contacts": compute_collider_contacts(
                    colliders_meta, link_states, geometry
                ),
            }
        except (RuntimeError, KeyError, TypeError, ValueError, IndexError) as exc:
            state["error"] = f"{type(exc).__name__}: {exc}"

    fixture.on_pre_update(pre)
    fixture.on_post_update(post)
    fixture.finalize()

    # Emit Step 0 directly from initial world-frame FK (time_s = 0.0, zero velocities).
    # Note: gz.sim8 Server::Run(blocking=True, iterations=N, paused=True) never
    # increments processedIterations while paused and blocks forever, so every
    # server.run() call must pass paused=False.
    initial_link_states: dict[str, dict[str, Any]] = meta["initial_link_states"]
    base0 = initial_link_states[base_body]
    step0_values = {
        "sensors": compute_sensor_values(sensors_meta, initial_link_states, gravity),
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
    print(json.dumps({"ok": True, "values": step0_values}), flush=True)

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("cmd") == "stop":
            break
        if msg.get("cmd") != "step":
            print(
                json.dumps(
                    {"ok": False, "error": f"unknown command {msg.get('cmd')!r}"}
                ),
                flush=True,
            )
            raise SystemExit(1)
        targets = msg.get("targets") or {}
        if targets:
            state["targets"] = {k: float(v) for k, v in targets.items()}
            state["has_targets"] = True
        state["error"] = None
        fixture.server().run(True, period_steps, False)
        if state["error"] is not None or state["snapshot"] is None:
            print(
                json.dumps(
                    {"ok": False, "error": state["error"] or "missing step snapshot"}
                ),
                flush=True,
            )
            raise SystemExit(1)
        print(json.dumps({"ok": True, "values": state["snapshot"]}), flush=True)


if __name__ == "__main__":
    main()
