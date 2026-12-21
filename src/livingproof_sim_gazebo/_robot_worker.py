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
import time
from collections.abc import Sequence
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


def _ray_aabb_distance(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    box: dict[str, Any],
) -> float | None:
    """Return the nearest non-negative ray hit distance against an axis-aligned box."""
    tmin = -math.inf
    tmax = math.inf
    centre = box["centre"]
    size = box["size"]
    for i in range(3):
        lo = float(centre[i]) - 0.5 * float(size[i])
        hi = float(centre[i]) + 0.5 * float(size[i])
        d = direction[i]
        o = origin[i]
        if abs(d) < 1e-12:
            if o < lo or o > hi:
                return None
            continue
        t1 = (lo - o) / d
        t2 = (hi - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return None
    if tmax < 0.0:
        return None
    return max(tmin, 0.0)


def compute_sensor_values(
    sensors: list[dict[str, Any]],
    link_states: dict[str, dict[str, Any]],
    gravity: tuple[float, float, float],
    geometry: Sequence[dict[str, Any]] = (),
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
        elif stype == "rangefinder":
            direction = quat_rotate(quat, (0.0, 0.0, 1.0))
            best: float | None = None
            for box in geometry:
                hit = _ray_aabb_distance(pos, direction, box)
                if hit is not None and (best is None or hit < best):
                    best = hit
            cutoff = spec.get("cutoff")
            if best is None or (cutoff is not None and best > float(cutoff)):
                out[spec["name"]] = [-1.0]
            else:
                out[spec["name"]] = [float(best)]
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


def _sim_time_seconds(info: Any) -> float | None:
    sim_time = getattr(info, "sim_time", None)
    if sim_time is None:
        return None
    if hasattr(sim_time, "total_seconds"):
        return float(sim_time.total_seconds())
    return float(sim_time)


def step_control_period(
    server: Any,
    state: dict[str, Any],
    period_steps: int,
    targets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Advance Gazebo by one control period and verify that the step actually advanced."""
    if period_steps < 1:
        raise RuntimeError(f"period_steps must be >= 1, got {period_steps!r}")
    if targets:
        state["targets"] = {k: float(v) for k, v in targets.items()}
        state["has_targets"] = True
    state["error"] = None
    state["snapshot"] = None
    state["step_updates"] = 0
    start_iterations = int(state.get("iterations", 0))
    start_sim_time_s = state.get("sim_time_s")

    ran = server.run(True, period_steps, False)

    if state["error"] is not None:
        raise RuntimeError(str(state["error"]))
    if ran is False:
        raise RuntimeError(
            "Gazebo server.run() returned False before completing the control period"
        )
    step_updates = int(state.get("step_updates", 0))
    if step_updates < period_steps:
        raise RuntimeError(
            f"Gazebo step recorded {step_updates} updates, expected {period_steps}"
        )
    end_iterations = int(state.get("iterations", 0))
    advanced_iterations = end_iterations - start_iterations
    if advanced_iterations < period_steps:
        raise RuntimeError(
            f"Gazebo step advanced {advanced_iterations} iterations, "
            f"expected {period_steps}"
        )
    end_sim_time_s = state.get("sim_time_s")
    if end_sim_time_s is not None:
        baseline_time = 0.0 if start_sim_time_s is None else float(start_sim_time_s)
        if (
            not math.isfinite(float(end_sim_time_s))
            or float(end_sim_time_s) <= baseline_time
        ):
            raise RuntimeError(
                f"Gazebo simulation time did not advance "
                f"({baseline_time!r} -> {end_sim_time_s!r})"
            )
    if state["snapshot"] is None:
        raise RuntimeError("missing step snapshot")
    return state["snapshot"]


class ScreencastRecorder:
    """Follow the robot base with the screencast camera and encode due frames."""

    def __init__(self, sdf_path: Path, config: dict[str, Any]) -> None:
        import os

        from livingproof_sim_gazebo import screencast

        self._sc = screencast
        # Software rendering needs no GPU; keep a caller's explicit choice.
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        import xml.etree.ElementTree as ET

        world = ET.parse(sdf_path).getroot().find("world")
        world_name = world.get("name", "default") if world is not None else "default"
        self._encoder = screencast.Encoder(
            Path(config["media_dir"]), config["file_name"]
        )
        self._feed = screencast.CameraFeed()
        self._mover = screencast.CameraMover(world_name)
        frames_dir = config.get("frames_dir")
        self._frames_dir = Path(frames_dir) if frames_dir else None
        self._topic_echo = self._start_topic_echo()
        self._period_s = float(config["period_s"])
        self._transport_missed = False
        self._ticks = 0
        self._first_frame_wait_s = 0.0
        self._mover_ok = 0
        self._mover_failed = 0
        self._result_path = Path(config["result_path"])
        self._done = False

    def _start_topic_echo(self):
        """Subscribe with gz topic, as the headless camera capture does."""
        import subprocess

        try:
            return subprocess.Popen(
                ["gz", "topic", "-e", "-t", self._sc.CAMERA_TOPIC],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError:
            return None

    def _stop_topic_echo(self) -> None:
        import subprocess

        proc = getattr(self, "_topic_echo", None)
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()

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
                    self._transport_missed = True
                    break
            if time.monotonic() >= deadline:
                break
            time.sleep(0.02)
        if latest is not None:
            self._encoder.encode(latest[1], time_s)
            return
        self._transport_missed = True
        if saved is None and self._frames_dir is not None:
            existing = self._sc.saved_frames(self._frames_dir)
            if existing:
                saved = self._sc.read_saved_frame(existing[-1])
        if saved is None:
            if not self._encoder.frames:
                # The Sensors render thread initializes OGRE2 during a step and
                # renders on a later step. Waiting longer after this step cannot
                # produce a frame, so try again after the next control step,
                # but fail once the waits add up instead of retrying forever.
                self._first_frame_wait_s += time.monotonic() - started
                if self._first_frame_wait_s < self._sc.FIRST_FRAME_TOTAL_WAIT_S:
                    return
            raise RuntimeError(self._missing_image_error())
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
        self._capture(snapshot, time_s)

    def finish(self) -> None:
        if self._done:
            return
        self._done = True
        self._stop_topic_echo()
        if not self._encoder.frames:
            latest = self._feed.wait_after(-1.0)
            if latest is not None:
                self._encoder.encode(latest[1], 0.0)
            elif self._frames_dir is not None:
                saved = self._sc.wait_saved_frame(self._frames_dir, set())
                if saved is not None:
                    self._encoder.encode(saved, 0.0)
        if not self._encoder.frames:
            self._encoder.abort()
            raise RuntimeError(self._missing_image_error())
        reference = self._encoder.finish()
        self._result_path.write_text(json.dumps(reference), encoding="utf-8")

    def abort(self) -> None:
        if self._done:
            return
        self._done = True
        self._stop_topic_echo()
        self._encoder.abort()


def run_command_loop(
    stdin: Any,
    stdout: Any,
    server: Any,
    state: dict[str, Any],
    period_steps: int,
    cast: ScreencastRecorder | None = None,
) -> None:
    """Process line-delimited JSON step/stop commands against a Gazebo server."""
    for raw_line in stdin:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)
        if msg.get("cmd") == "stop":
            break
        if msg.get("cmd") != "step":
            stdout.write(
                json.dumps(
                    {"ok": False, "error": f"unknown command {msg.get('cmd')!r}"}
                )
                + "\n"
            )
            stdout.flush()
            raise SystemExit(1)
        try:
            snapshot = step_control_period(
                server, state, period_steps, msg.get("targets") or {}
            )
            if cast is not None:
                cast.after_step(snapshot, state.get("sim_time_s"))
        except RuntimeError as exc:
            stdout.write(json.dumps({"ok": False, "error": str(exc)}) + "\n")
            stdout.flush()
            raise SystemExit(1) from exc
        stdout.write(json.dumps({"ok": True, "values": snapshot}) + "\n")
        stdout.flush()


def configure_transport_env() -> None:
    """Keep Gazebo Transport discovery on loopback in this trial's own partition.

    Call before gz.transport or gz.sim is imported, because discovery reads
    GZ_IP and GZ_PARTITION when it starts. Explicit caller values are kept.
    """
    import os

    os.environ.setdefault("GZ_IP", "127.0.0.1")
    os.environ.setdefault("GZ_PARTITION", f"livingproof_screencast_{os.getpid()}")


def main() -> None:
    sdf_path = Path(sys.argv[1])
    meta = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    if meta.get("screencast"):
        configure_transport_env()
    import gz.math7  # noqa: F401 -- registers Pose3d/Vector3d with pybind
    from gz.sim8 import Joint, Link, Model, TestFixture, World, world_entity

    if meta.get("screencast"):
        import os

        # Match the headless camera CLI, which renders with gz sim --headless-rendering.
        os.environ["DISPLAY"] = ""
        os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")
        home = os.environ.get("HOME", "")
        if not home or not os.access(home, os.W_OK):
            scratch = str(Path(sys.argv[1]).resolve().parent)
            os.environ["HOME"] = scratch
            os.environ["XDG_CACHE_HOME"] = scratch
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
        "iterations": 0,
        "sim_time_s": None,
        "step_updates": 0,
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
            sdf_jname = j.get("sdf_name", jname)
            ent = model.joint_by_name(ecm, sdf_jname)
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
            if getattr(info, "paused", False):
                return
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
                "sensors": compute_sensor_values(
                    sensors_meta, link_states, gravity, geometry
                ),
                "joints": joint_values,
                "base_pose": {"position": base["pos"], "quaternion": base["quat"]},
                "contacts": compute_collider_contacts(
                    colliders_meta, link_states, geometry
                ),
            }
            state["step_updates"] = int(state.get("step_updates", 0)) + 1
            if hasattr(info, "iterations"):
                state["iterations"] = int(info.iterations)
            sim_time_s = _sim_time_seconds(info)
            if sim_time_s is not None:
                state["sim_time_s"] = sim_time_s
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
    print(json.dumps({"ok": True, "values": step0_values}), flush=True)

    cast = None
    if meta.get("screencast"):
        cast = ScreencastRecorder(sdf_path, meta["screencast"])
    try:
        run_command_loop(
            sys.stdin, sys.stdout, fixture.server(), state, period_steps, cast
        )
    except BaseException:
        if cast is not None:
            cast.abort()
        raise
    if cast is not None:
        cast.finish()


if __name__ == "__main__":
    main()
