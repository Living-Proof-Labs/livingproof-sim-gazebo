# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MJCF-to-SDF robot translation and closed-loop worker physics math."""

import hashlib
import io
import json
import math
import xml.etree.ElementTree as ET

import pytest
from livingproof_sim import ContractValidationError

from livingproof_sim_gazebo._robot_worker import (
    compute_actuator_force,
    compute_collider_contacts,
    compute_sensor_values,
    make_post_update,
    run_command_loop,
    step_control_period,
)
from livingproof_sim_gazebo.mjcf_to_sdf import translate_robot

INCLUDED_BODY_XML = """<mujoco model="included-bot">
  <compiler angle="radian"/>
  <default>
    <default class="quad">
      <geom contype="0" conaffinity="0"/>
      <joint axis="0 1 0" damping="0.5"/>
      <position kp="35" forcerange="-23.7 23.7" inheritrange="1"/>
      <default class="knee">
        <joint range="-2.8 -0.8" frictionloss="1.0"/>
        <position forcerange="-35.55 35.55"/>
      </default>
      <default class="foot">
        <geom type="sphere" size="0.023" pos="0 0 -0.2" contype="0" conaffinity="1"/>
      </default>
    </default>
  </default>
  <worldbody>
    <body name="trunk" pos="0 0 0.4" childclass="quad">
      <freejoint/>
      <inertial pos="0 0 0" mass="5.0" diaginertia="0.07 0.06 0.02"/>
      <geom type="box" size="0.12 0.04 0.05"/>
      <site name="imu" pos="-0.01 -0.05 0"/>
      <body name="calf" pos="0.1 0 -0.2">
        <inertial pos="0 0 -0.1" mass="0.2" diaginertia="0.001 0.001 0.0001"/>
        <joint class="knee" name="FR_calf_joint"/>
        <geom type="capsule" size="0.01" fromto="0 0 0 0 0 -0.2"/>
        <geom name="FR" class="foot"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position class="knee" name="FR_calf" joint="FR_calf_joint"/>
  </actuator>
  <sensor>
    <velocimeter site="imu" name="local_linvel"/>
    <gyro site="imu" name="gyro"/>
    <framequat objtype="site" objname="imu" name="orientation"/>
    <framezaxis objtype="site" objname="imu" name="upvector"/>
  </sensor>
</mujoco>
"""


def _write_wrapped_model(tmp_path):
    inner = tmp_path / "inner.xml"
    inner.write_text(INCLUDED_BODY_XML, encoding="utf-8")
    wrapper = tmp_path / "wrapper.xml"
    wrapper.write_text(
        '<mujoco><include file="inner.xml"/>'
        '<keyframe><key name="home" qpos="0 0 0.278 1 0 0 0 -1.8"/></keyframe>'
        "</mujoco>\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(wrapper.read_bytes()).hexdigest()
    return {
        "format": "mjcf",
        "path": str(wrapper),
        "sha256": digest,
        "base_body": "trunk",
        "keyframe": "home",
        "actuators": ["FR_calf"],
        "sensors": ["local_linvel", "gyro", "orientation", "upvector"],
        "control_dt_s": 0.02,
    }


def test_translate_robot_expands_includes_defaults_keyframe_and_start_pose(tmp_path):
    model = _write_wrapped_model(tmp_path)
    translated = translate_robot(model, start_pose=(-2.5, 0.25, 90.0))

    assert translated.base_body == "trunk"
    assert translated.base_pose[0] == pytest.approx(-2.5)
    assert translated.base_pose[1] == pytest.approx(0.25)
    assert translated.base_pose[2] == pytest.approx(0.278)
    assert translated.base_pose[3] == pytest.approx(math.cos(math.pi / 4.0))
    assert translated.base_pose[6] == pytest.approx(math.sin(math.pi / 4.0))
    assert translated.initial_joint_positions == {"FR_calf_joint": -1.8}

    # All supported primitive geoms (including contype=0 conaffinity=0) become
    # world colliders, matching livingproof-sim-mujoco without enabling self-collision.
    assert [c["name"] for c in translated.colliders] == [
        "trunk_geom_0",
        "calf_geom_0",
        "FR",
    ]

    # Inherited actuator gains and knee forcerange/ctrlrange must match MJCF defaults.
    (act,) = translated.actuators
    assert act["kp"] == pytest.approx(35.0)
    assert act["forcerange"] == [-35.55, 35.55]
    assert act["ctrlrange"] == [-2.8, -0.8]

    # Output SDF must be well-formed XML with links and revolute joint.
    sdf_root = ET.fromstring(translated.sdf)
    assert sdf_root.tag == "model"
    assert sdf_root.get("name") == "robot"
    links = {el.get("name") for el in sdf_root.findall("link")}
    assert links == {"trunk", "calf"}
    joints = {el.get("name"): el.get("type") for el in sdf_root.findall("joint")}
    assert joints == {"FR_calf_joint": "revolute"}


def test_translate_robot_rejects_bad_sha_missing_actuator_sensor_or_keyframe(tmp_path):
    model = _write_wrapped_model(tmp_path)

    with pytest.raises(ContractValidationError):
        translate_robot({**model, "sha256": "0" * 64})
    with pytest.raises(ContractValidationError):
        translate_robot({**model, "base_body": "missing"})
    with pytest.raises(ContractValidationError):
        translate_robot({**model, "actuators": ["missing_act"]})
    with pytest.raises(ContractValidationError):
        translate_robot({**model, "sensors": ["missing_sensor"]})
    with pytest.raises(ContractValidationError):
        translate_robot({**model, "keyframe": "missing_key"})


def test_compute_actuator_force_clamps_ctrlrange_and_forcerange():
    act = {
        "name": "FR_calf",
        "joint": "FR_calf_joint",
        "kind": "position",
        "kp": 35.0,
        "kv": 0.0,
        "ctrlrange": [-2.8, -0.8],
        "forcerange": [-35.55, 35.55],
    }
    # Target 10.0 clamps to -0.8; with q=-1.8, raw = 35 * 1.0 = 35.0 (within 35.55).
    assert compute_actuator_force(act, 10.0, -1.8, 0.0) == pytest.approx(35.0)
    # Larger error clamps to forcerange.
    assert compute_actuator_force(act, -0.8, -2.8, 0.0) == pytest.approx(35.55)
    assert compute_actuator_force(act, -2.8, -0.8, 0.0) == pytest.approx(-35.55)


def test_compute_sensor_values_rotates_into_site_frame():
    # Base rotated +90 deg around +Z: world +Y is local +X, world +X is local -Y.
    q90 = [math.cos(math.pi / 4.0), 0.0, 0.0, math.sin(math.pi / 4.0)]
    link_states = {
        "trunk": {
            "pos": [1.0, 2.0, 0.3],
            "quat": q90,
            "linvel": [0.0, 1.0, 0.0],
            "angvel": [0.0, 0.0, 0.5],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    sensors = [
        {
            "name": "vel",
            "type": "velocimeter",
            "link": "trunk",
            "local_pos": [0, 0, 0],
            "local_quat": [1, 0, 0, 0],
        },
        {
            "name": "gyro",
            "type": "gyro",
            "link": "trunk",
            "local_pos": [0, 0, 0],
            "local_quat": [1, 0, 0, 0],
        },
        {
            "name": "quat",
            "type": "framequat",
            "link": "trunk",
            "local_pos": [0, 0, 0],
            "local_quat": [1, 0, 0, 0],
        },
        {
            "name": "up",
            "type": "framezaxis",
            "link": "trunk",
            "local_pos": [0, 0, 0],
            "local_quat": [1, 0, 0, 0],
        },
    ]
    out = compute_sensor_values(sensors, link_states, (0.0, 0.0, -9.81))
    assert out["vel"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert out["gyro"] == pytest.approx([0.0, 0.0, 0.5], abs=1e-6)
    assert out["quat"] == pytest.approx(q90, abs=1e-6)
    assert out["up"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)


def test_compute_collider_contacts_detects_floor_penetration():
    colliders = [
        {
            "link": "calf",
            "name": "FR",
            "shape": "sphere",
            "local_pos": [0.0, 0.0, -0.2],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 0.023},
        }
    ]
    link_states = {
        "calf": {
            "pos": [
                0.0,
                0.0,
                0.22,
            ],  # foot centre at z=0.02 -> penetrates z=0 floor by 0.003
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    geometry = [
        {
            "name": "floor",
            "type": "box",
            "role": "floor",
            "centre": [0.0, 0.0, -0.05],
            "size": [6.0, 1.8, 0.1],
        }
    ]
    contacts = compute_collider_contacts(colliders, link_states, geometry)
    assert len(contacts) == 1
    assert contacts[0]["geom_a"] == "FR"
    assert contacts[0]["geom_b"] == "floor"
    assert contacts[0]["depth"] == pytest.approx(0.003, abs=1e-6)


def test_initial_link_states_applies_start_pose_and_keyframe_fk(tmp_path):
    model = _write_wrapped_model(tmp_path)
    translated = translate_robot(model, start_pose=(-2.5, 0.25, 90.0))

    trunk = translated.initial_link_states["trunk"]
    assert trunk["pos"] == pytest.approx([-2.5, 0.25, 0.278])
    assert trunk["linvel"] == [0.0, 0.0, 0.0]

    # Calf is at local (+0.1, 0, -0.2) from trunk; rotated +90 deg around Z -> (0, +0.1, -0.2).
    calf = translated.initial_link_states["calf"]
    assert calf["pos"] == pytest.approx([-2.5, 0.35, 0.078], abs=1e-6)
    # Keyframe rotates calf by -1.8 rad around its Y axis, so calf quat != trunk quat.
    assert calf["quat"] != pytest.approx(trunk["quat"], abs=1e-3)


def test_translate_and_compute_rangefinder_sensors(tmp_path):
    xml = """<mujoco model="rf_bot">
  <worldbody>
    <body name="trunk" pos="0 0 0.5">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <site name="range_front" pos="0 0 0.2" zaxis="1 0 0"/>
      <geom name="body" type="box" size="0.1 0.1 0.1"/>
      <body name="leg" pos="0 0 -0.2">
        <joint name="hip" type="hinge" axis="0 1 0" range="-1 1"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.005 0.005 0.005"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="hip" joint="hip" kp="10" kv="1"/>
  </actuator>
  <sensor>
    <rangefinder name="range_front" site="range_front"/>
    <rangefinder name="range_short" site="range_front" cutoff="1.0"/>
  </sensor>
</mujoco>
"""
    xml_path = tmp_path / "rf_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": digest,
            "base_body": "trunk",
            "keyframe": None,
            "actuators": ["hip"],
            "sensors": ["range_front", "range_short"],
            "control_dt_s": 0.02,
        }
    )
    assert [s["type"] for s in translated.sensors] == ["rangefinder", "rangefinder"]

    wall_geometry = [
        {
            "name": "wall",
            "type": "box",
            "role": "wall",
            "centre": [2.0, 0.0, 0.7],
            "size": [0.2, 2.0, 2.0],
        }
    ]
    readings = compute_sensor_values(
        list(translated.sensors),
        translated.initial_link_states,
        (0.0, 0.0, -9.81),
        wall_geometry,
    )
    # Wall front face is at x = 2.0 - 0.1 = 1.9 m; site is at x = 0.0, z = 0.7.
    assert readings["range_front"] == pytest.approx([1.9], abs=1e-6)
    # Cutoff is 1.0 m < 1.9 m, so range_short clamps the hit distance to cutoff (MuJoCo parity).
    assert readings["range_short"] == pytest.approx([1.0], abs=1e-6)

    # Positive cutoff above or equal to hit distance reports the exact hit distance.
    far_and_exact = compute_sensor_values(
        [
            {**translated.sensors[1], "name": "range_far", "cutoff": 5.0},
            {**translated.sensors[1], "name": "range_exact", "cutoff": 1.9},
        ],
        translated.initial_link_states,
        (0.0, 0.0, -9.81),
        wall_geometry,
    )
    assert far_and_exact["range_far"] == pytest.approx([1.9], abs=1e-6)
    assert far_and_exact["range_exact"] == pytest.approx([1.9], abs=1e-6)

    open_readings = compute_sensor_values(
        list(translated.sensors),
        translated.initial_link_states,
        (0.0, 0.0, -9.81),
        (),
    )
    assert open_readings["range_front"] == [-1.0]
    assert open_readings["range_short"] == [-1.0]


def test_step_control_period_rejects_non_advancing_and_short_steps():
    class FakeServer:
        def __init__(self, behavior):
            self._behavior = behavior

        def run(self, blocking, iterations, paused):
            assert blocking is True
            assert paused is False
            return self._behavior(iterations)

    def _fresh_state():
        return {
            "targets": {},
            "snapshot": None,
            "error": None,
            "iterations": 0,
            "sim_time_s": 0.0,
            "step_updates": 0,
        }

    # 1. Normal advancing step succeeds and records fresh snapshot.
    state = _fresh_state()

    def _advance_full(n):
        state["iterations"] += n
        state["sim_time_s"] += n * 0.002
        state["step_updates"] += n
        state["snapshot"] = {"tick": state["iterations"]}
        return True

    snap1 = step_control_period(FakeServer(_advance_full), state, 10, {"hip": 0.1})
    assert snap1 == {"tick": 10}

    # 2. Non-advancing step (server.run returns False without callbacks) must NOT reuse
    #    the previous snapshot and must fail the worker command loop cleanly.
    stdin = io.StringIO(json.dumps({"cmd": "step", "targets": {"hip": 0.2}}) + "\n")
    stdout = io.StringIO()
    with pytest.raises(SystemExit) as exc_info:
        run_command_loop(stdin, stdout, FakeServer(lambda _n: False), state, 10)
    assert exc_info.value.code == 1
    reply = json.loads(stdout.getvalue().strip())
    assert reply["ok"] is False
    assert reply["category"] == "server_run_failed"
    assert reply["error"] == "server_run_failed"
    assert state["snapshot"] is None

    # 3. Short step (fewer iterations than period_steps) must fail.
    short_state = _fresh_state()

    def _advance_short(n):
        ran = n - 1
        short_state["iterations"] += ran
        short_state["sim_time_s"] += ran * 0.002
        short_state["step_updates"] += ran
        short_state["snapshot"] = {"tick": short_state["iterations"]}
        return True

    with pytest.raises(RuntimeError, match="expected 10"):
        step_control_period(FakeServer(_advance_short), short_state, 10)

    # 4. Non-advancing sim_time must fail even if iteration count increased.
    frozen_state = _fresh_state()

    def _freeze_time(n):
        frozen_state["iterations"] += n
        frozen_state["step_updates"] += n
        frozen_state["snapshot"] = {"tick": frozen_state["iterations"]}
        return True

    with pytest.raises(RuntimeError, match="simulation time did not advance"):
        step_control_period(FakeServer(_freeze_time), frozen_state, 10)

    # 5. server.run() returning False after callbacks must still fail.
    false_state = _fresh_state()

    def _run_then_false(n):
        false_state["iterations"] += n
        false_state["sim_time_s"] += n * 0.002
        false_state["step_updates"] += n
        false_state["snapshot"] = {"tick": false_state["iterations"]}
        return False

    with pytest.raises(RuntimeError, match="returned False"):
        step_control_period(FakeServer(_run_then_false), false_state, 10)


def test_post_update_evaluates_sensors_and_contacts_only_when_due(monkeypatch):
    import livingproof_sim_gazebo._robot_worker as worker

    class Vec:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class Quat:
        def w(self):
            return 1.0

        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.0

    class Pose:
        def __init__(self, pos):
            self._pos = pos

        def pos(self):
            return Vec(*self._pos)

        def rot(self):
            return Quat()

    class FakeLink:
        def __init__(self):
            self.pose_calls = 0
            self.vel_calls = 0
            self.ang_calls = 0
            self.acc_calls = 0
            self.next_pos = (0.0, 0.0, 0.5)

        def world_pose(self, _ecm):
            self.pose_calls += 1
            return None if self.next_pos is None else Pose(self.next_pos)

        def world_linear_velocity(self, _ecm):
            self.vel_calls += 1
            return Vec(*self.next_linvel)

        def world_angular_velocity(self, _ecm):
            self.ang_calls += 1
            return Vec(0.0, 0.0, 0.0)

        def world_linear_acceleration(self, _ecm):
            self.acc_calls += 1
            return Vec(0.0, 0.0, 0.0)

    class FakeJoint:
        def __init__(self):
            self.pos_calls = 0
            self.vel_calls = 0
            self.next_vel = 0.0

        def position(self, _ecm):
            self.pos_calls += 1
            return [0.25]

        def velocity(self, _ecm):
            self.vel_calls += 1
            return [self.next_vel]

    class FakeInfo:
        def __init__(self, iterations, sim_time_s, paused=False):
            self.iterations = iterations
            self.sim_time = sim_time_s
            self.paused = paused

    calls = {"sensors": [], "contacts": []}

    def _fake_sensors(_meta, link_states, _gravity, _geom):
        calls["sensors"].append(link_states["base"]["pos"][0])
        return {"s": [link_states["base"]["pos"][0]]}

    def _fake_contacts(_meta, link_states, _geom):
        calls["contacts"].append(link_states["base"]["pos"][0])
        return []

    monkeypatch.setattr(worker, "compute_sensor_values", _fake_sensors)
    monkeypatch.setattr(worker, "compute_collider_contacts", _fake_contacts)

    link = FakeLink()
    link.next_linvel = (0.0, 0.0, 0.0)
    joint = FakeJoint()
    state = {
        "targets": {},
        "snapshot": None,
        "error": None,
        "iterations": 0,
        "sim_time_s": 0.0,
        "step_updates": 0,
        "target_updates": None,
        "links": {"base": link},
        "joints": {"hip": joint},
    }
    post = make_post_update(
        resolve_entities=lambda _ecm: None,
        state=state,
        base_body="base",
        joints_meta=[{"name": "hip"}],
        sensors_meta=[{"name": "s"}],
        colliders_meta=[],
        geometry=[],
        gravity=(0.0, 0.0, -9.81),
        initial_joint_positions={"hip": 0.0},
    )

    class PostServer:
        def __init__(self, hook=None):
            self._hook = hook

        def run(self, blocking, iterations, paused):
            assert blocking is True and paused is False
            for idx in range(1, iterations + 1):
                link.next_pos = (float(idx), 0.0, 0.5)
                link.next_linvel = (0.0, 0.0, 0.0)
                joint.next_vel = 0.0
                if self._hook is not None:
                    self._hook(idx)
                post(
                    FakeInfo(
                        state["iterations"] + 1,
                        float(state["sim_time_s"] or 0.0) + 0.002,
                    ),
                    None,
                )
            return True

    # Paused callback is ignored.
    post(FakeInfo(0, 0.0, paused=True), None)
    assert state["step_updates"] == 0
    assert state["snapshot"] is None

    # 10-substep period evaluates sensors, contacts, and velocities only on substep 10.
    snap = step_control_period(PostServer(), state, 10)
    assert state["target_updates"] is None
    assert state["step_updates"] == 10
    assert link.pose_calls == 10
    assert joint.pos_calls == 10
    assert joint.vel_calls == 10
    assert link.vel_calls == 1
    assert link.ang_calls == 1
    assert link.acc_calls == 1
    assert calls["sensors"] == [10.0]
    assert calls["contacts"] == [10.0]
    assert snap["base_pose"]["position"] == [10.0, 0.0, 0.5]
    assert snap["sensors"] == {"s": [10.0]}
    assert snap["joints"] == {"hip": {"position": 0.25, "velocity": 0.0}}

    # period_steps == 1 captures immediately.
    snap1 = step_control_period(PostServer(), state, 1)
    assert state["step_updates"] == 1
    assert state["target_updates"] is None
    assert calls["sensors"] == [10.0, 1.0]
    assert calls["contacts"] == [10.0, 1.0]
    assert link.vel_calls == 2
    assert link.ang_calls == 2
    assert link.acc_calls == 2
    assert snap1["base_pose"]["position"] == [1.0, 0.0, 0.5]

    # Overshoot (step 11 while target_updates == 10) refreshes snapshot.
    state["step_updates"] = 10
    state["iterations"] = 10
    state["sim_time_s"] = 0.020
    state["target_updates"] = 10
    link.next_pos = (11.0, 0.0, 0.5)
    post(FakeInfo(11, 0.022), None)
    assert state["step_updates"] == 11
    assert calls["sensors"] == [10.0, 1.0, 11.0]
    assert calls["contacts"] == [10.0, 1.0, 11.0]
    assert link.vel_calls == 3
    assert link.ang_calls == 3
    assert link.acc_calls == 3
    assert state["snapshot"]["base_pose"]["position"] == [11.0, 0.0, 0.5]

    # Standalone call with target_updates=None captures immediately.
    state["target_updates"] = None
    link.next_pos = (12.0, 0.0, 0.5)
    post(FakeInfo(12, 0.024), None)
    assert state["step_updates"] == 12
    assert calls["sensors"] == [10.0, 1.0, 11.0, 12.0]
    assert calls["contacts"] == [10.0, 1.0, 11.0, 12.0]
    assert link.vel_calls == 4

    # Non-finite pose on substep 3 fails immediately, stops later ECM reads,
    # and preserves the first error even if substep 4 would also fail.
    pose_calls_before = link.pose_calls

    def _bad_pose_then_joint(idx):
        if idx == 3:
            link.next_pos = (math.nan, 0.0, 0.5)
        elif idx == 4:
            joint.next_vel = math.inf

    with pytest.raises(RuntimeError, match="non-finite pose on link 'base'"):
        step_control_period(PostServer(_bad_pose_then_joint), state, 10)
    assert state["error"] == "RuntimeError: non-finite pose on link 'base'"
    assert state["step_updates"] == 2
    assert state["snapshot"] is None
    assert link.pose_calls - pose_calls_before == 3
    assert calls["sensors"] == [10.0, 1.0, 11.0, 12.0]
    assert calls["contacts"] == [10.0, 1.0, 11.0, 12.0]
    assert state["target_updates"] is None

    # Non-finite joint velocity on an intermediate substep fails and stops early.
    def _bad_joint(idx):
        if idx == 2:
            joint.next_vel = math.inf

    with pytest.raises(RuntimeError, match="non-finite joint state on 'hip'"):
        step_control_period(PostServer(_bad_joint), state, 10)
    assert state["step_updates"] == 1
    assert state["snapshot"] is None
    assert state["target_updates"] is None

    # Missing pose on an intermediate substep fails immediately.
    def _missing_pose(idx):
        if idx == 2:
            link.next_pos = None

    with pytest.raises(RuntimeError, match="link pose unavailable for 'base'"):
        step_control_period(PostServer(_missing_pose), state, 10)
    assert state["step_updates"] == 1
    assert state["snapshot"] is None
    assert state["target_updates"] is None

    # Non-finite kinematics on capture substep fails instead of emitting NaN/Inf.
    def _bad_kinematics(idx):
        if idx == 10:
            link.next_linvel = (math.inf, 0.0, 0.0)

    with pytest.raises(RuntimeError, match="non-finite kinematics on link 'base'"):
        step_control_period(PostServer(_bad_kinematics), state, 10)
    assert state["step_updates"] == 9
    assert state["snapshot"] is None
    assert state["target_updates"] is None

    # Exception inside sensor computation records error and leaves step_updates intact.
    def _exploding_sensors(_meta, _link_states, _gravity, _geom):
        raise ValueError("sensor boom")

    monkeypatch.setattr(worker, "compute_sensor_values", _exploding_sensors)
    with pytest.raises(RuntimeError, match="sensor boom"):
        step_control_period(PostServer(), state, 10)
    assert state["step_updates"] == 9
    assert state["snapshot"] is None
    assert state["target_updates"] is None

    # target_updates is cleared even when server.run raises directly.
    class BoomServer:
        def run(self, _blocking, _iterations, _paused):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        step_control_period(BoomServer(), state, 10)
    assert state["target_updates"] is None


def test_translate_robot_disambiguates_joint_name_matching_link_name(tmp_path):
    """SDFormat shares one namespace for model links and joints (e.g. Booster T1 Waist)."""
    xml = """<mujoco model="waist_bot">
  <worldbody>
    <body name="Trunk" pos="0 0 0.6">
      <freejoint/>
      <inertial pos="0 0 0" mass="5.0" diaginertia="0.05 0.05 0.05"/>
      <body name="Waist" pos="0 0 -0.1">
        <joint name="Waist" type="hinge" axis="0 0 1" range="-1.5 1.5"/>
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="Waist" joint="Waist" kp="50" kv="2"/>
  </actuator>
</mujoco>
"""
    xml_path = tmp_path / "waist_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": digest,
            "base_body": "Trunk",
            "keyframe": None,
            "actuators": ["Waist"],
            "sensors": [],
            "control_dt_s": 0.02,
        }
    )

    sdf_root = ET.fromstring(translated.sdf)
    link_names = {el.get("name") for el in sdf_root.findall("link")}
    joint_names = {el.get("name") for el in sdf_root.findall("joint")}
    assert link_names == {"Trunk", "Waist"}
    assert link_names.isdisjoint(joint_names)
    assert joint_names == {"Waist__joint"}

    assert translated.joints[0]["name"] == "Waist"
    assert translated.joints[0]["sdf_name"] == "Waist__joint"
    assert translated.actuators[0]["joint"] == "Waist"


def test_translate_robot_honors_contact_pair_for_zero_contype_conaffinity_geoms(
    tmp_path,
):
    """MJCF <contact><pair> with external geoms (e.g. G1 feet vs floor) must emit collisions."""
    xml = """<mujoco model="g1_pair_bot">
  <default>
    <default class="g1">
      <geom condim="1" contype="0" conaffinity="0"/>
      <default class="foot">
        <geom type="box" size="0.09 0.03 0.008"/>
      </default>
    </default>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.01"/>
    <body name="pelvis" pos="0 0 0.75" childclass="g1">
      <freejoint/>
      <inertial pos="0 0 0" mass="5.0" diaginertia="0.05 0.05 0.05"/>
      <geom name="left_thigh" type="capsule" size="0.06" fromto="0 0 0 0 0 -0.2"/>
      <geom name="left_shin" type="capsule" size="0.08" fromto="0 0 -0.2 0 0 -0.4"/>
      <geom name="left_hand_collision" type="capsule" size="0.05" fromto="0 0.2 0 0 0.2 -0.2"/>
      <geom name="pelvis_mesh" type="mesh" mesh="pelvis"/>
      <body name="left_ankle_roll_link" pos="0 0.1 -0.7">
        <joint name="left_ankle" type="hinge" axis="0 1 0" range="-0.5 0.5"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
        <geom name="left_foot" class="foot" pos="0.04 0 -0.029"/>
      </body>
      <body name="right_ankle_roll_link" pos="0 -0.1 -0.7">
        <joint name="right_ankle" type="hinge" axis="0 1 0" range="-0.5 0.5"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
        <geom name="right_foot" class="foot" pos="0.04 0 -0.029"/>
      </body>
    </body>
  </worldbody>
  <contact>
    <pair name="left_foot_floor" geom1="left_foot" geom2="floor" condim="3" friction="0.6 0.55"/>
    <pair name="right_foot_floor" geom1="floor" geom2="right_foot" condim="3" friction="0.6 0.6"/>
    <pair name="left_hand_thigh" geom1="left_hand_collision" geom2="left_thigh" condim="1" friction="0.1 0.2"/>
    <pair name="left_foot_right_foot" geom1="left_foot" geom2="right_foot" condim="1" friction="0.1 0.2"/>
    <pair name="pelvis_mesh_floor" geom1="pelvis_mesh" geom2="floor" condim="3" friction="0.6 0.6"/>
  </contact>
  <actuator>
    <position name="left_ankle_act" joint="left_ankle" kp="40"/>
  </actuator>
</mujoco>
"""
    xml_path = tmp_path / "g1_pair_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": digest,
            "base_body": "pelvis",
            "keyframe": None,
            "actuators": ["left_ankle_act"],
            "sensors": [],
            "control_dt_s": 0.02,
        }
    )

    # Supported primitive geoms with contype=0 conaffinity=0 are opted into world
    # collisions (matching livingproof-sim-mujoco) with self_collide=false, while
    # mesh geoms remain omitted even if listed in a <contact><pair>.
    expected = [
        "left_thigh",
        "left_shin",
        "left_hand_collision",
        "left_foot",
        "right_foot",
    ]
    assert [c["name"] for c in translated.colliders] == expected

    sdf_root = ET.fromstring(translated.sdf)
    assert sdf_root.findtext("self_collide") == "false"
    collisions_by_name = {
        col.get("name"): col for col in sdf_root.findall(".//collision")
    }
    assert set(collisions_by_name) == set(expected)
    # External <pair> entries preserve friction overrides.
    assert float(
        collisions_by_name["left_foot"].findtext(".//ode/mu")
    ) == pytest.approx(0.6)
    assert float(
        collisions_by_name["left_foot"].findtext(".//ode/mu2")
    ) == pytest.approx(0.55)
    assert float(
        collisions_by_name["right_foot"].findtext(".//ode/mu")
    ) == pytest.approx(0.6)
    assert float(
        collisions_by_name["right_foot"].findtext(".//ode/mu2")
    ) == pytest.approx(0.6)
    # Robot-robot self-collision <pair> entries must not override friction.
    for name in ("left_thigh", "left_shin", "left_hand_collision"):
        assert float(collisions_by_name[name].findtext(".//ode/mu")) == pytest.approx(
            1.0
        )
        assert float(collisions_by_name[name].findtext(".//ode/mu2")) == pytest.approx(
            1.0
        )


def test_translate_robot_escapes_parent_child_and_disambiguates_fixed_joints(tmp_path):
    """Link names with XML characters escape cleanly and fixed joints stay unique."""
    xml = """<mujoco model="xml_escape_bot">
  <worldbody>
    <body name="base&amp;1" pos="0 0 0.5">
      <freejoint/>
      <inertial pos="0 0 0" mass="5.0" diaginertia="0.05 0.05 0.05"/>
      <body name="child&lt;2" pos="0 0.1 -0.1">
        <joint name="fixed_base&amp;1_b" type="hinge" axis="0 1 0" range="-1 1"/>
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
      </body>
      <body name="b" pos="0 0 -0.1">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
      </body>
      <body name="fixed&amp;3" pos="0 -0.1 -0.1">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
      </body>
      <body name="fixed_base&amp;1_fixed&amp;3" pos="0 -0.2 -0.1">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="act" joint="fixed_base&amp;1_b" kp="10"/>
  </actuator>
</mujoco>
"""
    xml_path = tmp_path / "xml_escape_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": digest,
            "base_body": "base&1",
            "keyframe": None,
            "actuators": ["act"],
            "sensors": [],
            "control_dt_s": 0.02,
        }
    )

    sdf_root = ET.fromstring(translated.sdf)
    link_names = {el.get("name") for el in sdf_root.findall("link")}
    joint_elements = sdf_root.findall("joint")
    joint_names = [el.get("name") for el in joint_elements]
    assert len(joint_names) == len(set(joint_names)) == 4
    assert link_names.isdisjoint(joint_names)
    assert set(joint_names) == {
        "fixed_base&1_b",
        "fixed_base&1_b__joint",
        "fixed_base&1_fixed&3__joint",
        "fixed_base&1_fixed_base&1_fixed&3",
    }
    pairs = {(el.findtext("parent"), el.findtext("child")) for el in joint_elements}
    assert pairs == {
        ("base&1", "child<2"),
        ("base&1", "b"),
        ("base&1", "fixed&3"),
        ("base&1", "fixed_base&1_fixed&3"),
    }
    assert translated.joints[0]["name"] == "fixed_base&1_b"
    assert translated.joints[0]["sdf_name"] == "fixed_base&1_b"


def test_translate_robot_disambiguates_fallback_geom_names(tmp_path):
    """Unnamed primitive geoms never collide with explicit <link>_geom_<idx> names."""
    xml = """<mujoco model="fallback_bot">
  <worldbody>
    <body name="pelvis" pos="0 0 0.5">
      <freejoint/>
      <inertial pos="0 0 0" mass="5.0" diaginertia="0.05 0.05 0.05"/>
      <geom type="sphere" size="0.1"/>
      <geom name="pelvis_geom_0" type="box" size="0.1 0.1 0.1"/>
      <body name="child" pos="0 0 -0.1">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
        <geom name="pelvis_geom_1" type="mesh" mesh="dummy"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    xml_path = tmp_path / "fallback_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": digest,
            "base_body": "pelvis",
            "keyframe": None,
            "actuators": [],
            "sensors": [],
            "control_dt_s": 0.02,
        }
    )

    collider_names = [c["name"] for c in translated.colliders]
    assert collider_names == ["pelvis_geom_2", "pelvis_geom_0"]
    sdf_root = ET.fromstring(translated.sdf)
    col_names = [el.get("name") for el in sdf_root.findall(".//collision")]
    vis_names = [el.get("name") for el in sdf_root.findall(".//visual")]
    assert len(col_names) == len(set(col_names)) == 2
    assert set(vis_names) == set(col_names)


def test_translate_robot_skips_unsupported_fromto_and_disjoint_masks(tmp_path):
    """Only capsule/cylinder fromto and world-matching/0-0/paired masks emit collisions."""
    xml = """<mujoco model="parity_bot">
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.01"/>
    <body name="base" pos="0 0 0.5">
      <freejoint/>
      <inertial pos="0 0 0" mass="5.0" diaginertia="0.05 0.05 0.05"/>
      <geom name="ft_cap" type="capsule" size="0.03" fromto="0 0 0 0 0 0.2"/>
      <geom name="ft_cyl" type="cylinder" size="0.03" fromto="0 0 0 0 0 0.2"/>
      <geom name="ft_box" type="box" size="0.03 0.04" fromto="0 0 0 0 0 0.2"/>
      <geom name="ft_ell" type="ellipsoid" size="0.03 0.04" fromto="0 0 0 0 0 0.2"/>
      <geom name="ft_sph" type="sphere" size="0.03" fromto="0 0 0 0 0 0.2"/>
      <geom name="ft_pln" type="plane" size="0.03 0.04" fromto="0 0 0 0 0 0.2"/>
      <geom name="m_zero" type="sphere" size="0.03" contype="0" conaffinity="0"/>
      <geom name="m_ct0" type="sphere" size="0.03" contype="1" conaffinity="0"/>
      <geom name="m_bit0" type="sphere" size="0.03" contype="0" conaffinity="1"/>
      <geom name="m_bit1" type="sphere" size="0.03" contype="2" conaffinity="0"/>
      <geom name="m_ca1" type="sphere" size="0.03" contype="0" conaffinity="2"/>
      <geom name="m_disjoint_ct" type="sphere" size="0.03" contype="4" conaffinity="0"/>
      <geom name="m_disjoint_ca" type="sphere" size="0.03" contype="0" conaffinity="4"/>
      <geom name="m_disjoint_paired" type="sphere" size="0.03" contype="4" conaffinity="0"/>
      <geom name="m_neg_disjoint" type="sphere" size="0.03" contype="-4" conaffinity="0"/>
      <geom name="m_neg_all" type="sphere" size="0.03" contype="-1" conaffinity="0"/>
      <geom name="m_default" type="sphere" size="0.03"/>
    </body>
  </worldbody>
  <contact>
    <pair name="paired_floor" geom1="m_disjoint_paired" geom2="floor" friction="0.4 0.35"/>
  </contact>
</mujoco>
"""
    xml_path = tmp_path / "parity_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": digest,
            "base_body": "base",
            "keyframe": None,
            "actuators": [],
            "sensors": [],
            "control_dt_s": 0.02,
        }
    )

    assert [c["name"] for c in translated.colliders] == [
        "ft_cap",
        "ft_cyl",
        "m_zero",
        "m_ct0",
        "m_bit0",
        "m_bit1",
        "m_ca1",
        "m_disjoint_paired",
        "m_neg_all",
        "m_default",
    ]
    sdf_root = ET.fromstring(translated.sdf)
    paired_col = next(
        el
        for el in sdf_root.findall(".//collision")
        if el.get("name") == "m_disjoint_paired"
    )
    assert float(paired_col.findtext(".//ode/mu")) == pytest.approx(0.4)
    assert float(paired_col.findtext(".//ode/mu2")) == pytest.approx(0.35)


def test_translate_robot_inherits_ancestor_childclass(tmp_path):
    """childclass on an ancestor body applies cleanly without leaking across siblings."""
    xml = """<mujoco model="ancestor_class_bot">
  <default>
    <default class="disj">
      <geom contype="4" conaffinity="0"/>
    </default>
    <default class="world_ok">
      <geom contype="0" conaffinity="1"/>
    </default>
  </default>
  <worldbody>
    <body name="sibling" childclass="world_ok">
      <geom name="sib_geom" type="sphere" size="0.03"/>
    </body>
    <body name="outer" childclass="disj">
      <body name="empty_mid" childclass="">
        <body name="base" pos="0 0 0.5">
          <freejoint/>
          <geom name="inherited_disjoint" type="sphere" size="0.03"/>
          <geom name="explicit_world" type="sphere" size="0.03" contype="0" conaffinity="1"/>
          <body name="child" pos="0 0 0.1">
            <geom name="child_inherited_disjoint" type="sphere" size="0.03"/>
          </body>
          <body name="override" pos="0 0 0.2" childclass="world_ok">
            <geom name="child_override" type="sphere" size="0.03"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    xml_path = tmp_path / "ancestor_class_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": digest,
            "base_body": "base",
            "keyframe": None,
            "actuators": [],
            "sensors": [],
            "control_dt_s": 0.02,
        }
    )
    assert [c["name"] for c in translated.colliders] == [
        "explicit_world",
        "child_override",
    ]


@pytest.mark.parametrize(
    ("geom_xml", "match"),
    [
        (
            '<geom name="z_cap" type="capsule" size="0.03" fromto="0 0 0 0 0 0" contype="0" conaffinity="0"/>',
            "finite positive",
        ),
        (
            '<geom name="z_cyl" type="cylinder" size="0.03" fromto="1 0 0 1 0 0" contype="0" conaffinity="0"/>',
            "finite positive",
        ),
        (
            '<geom name="ft_rad" type="capsule" size="0" fromto="0 0 0 0 0 0.2" contype="0" conaffinity="0"/>',
            "finite positive",
        ),
        (
            '<geom name="ft_mid" type="capsule" size="0.03" fromto="inf 0 0 1 0 0" contype="0" conaffinity="0"/>',
            "non-finite fromto midpoint",
        ),
        (
            '<geom name="z_sph" type="sphere" size="0" contype="0" conaffinity="0"/>',
            "finite positive",
        ),
        (
            '<geom name="nan_sph" type="sphere" size="nan" contype="0" conaffinity="0"/>',
            "finite positive",
        ),
        (
            '<geom name="n_box" type="box" size="0.05 -0.02 0.05" contype="0" conaffinity="0"/>',
            "finite positive",
        ),
        (
            '<geom name="ov_box" type="box" size="1e308 0.05 0.05" contype="0" conaffinity="0"/>',
            "finite positive",
        ),
        (
            '<geom name="n_cyl" type="cylinder" size="0.05 -0.1" contype="0" conaffinity="0"/>',
            "finite positive",
        ),
        (
            '<geom name="n_cap" type="capsule" size="0.05 0" contype="0" conaffinity="0"/>',
            "finite positive",
        ),
    ],
)
def test_translate_robot_rejects_invalid_primitive_dimensions(
    tmp_path, geom_xml, match
):
    """Collidable primitive geoms with invalid sizes or fromto fail translation."""
    xml = f"""<mujoco model="bad_geom_bot">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <freejoint/>
      {geom_xml}
    </body>
  </worldbody>
</mujoco>
"""
    xml_path = tmp_path / "bad_geom_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match=match):
        translate_robot(
            {
                "format": "mjcf",
                "path": str(xml_path),
                "sha256": digest,
                "base_body": "base",
                "keyframe": None,
                "actuators": [],
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )


@pytest.mark.parametrize(
    "mjcf_body,keyframe,match",
    [
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><geom name="c" type="cylinder" size="0.05"/></body>',
            None,
            "requires 2 size values",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><geom name="k" type="capsule" size="0.05"/></body>',
            None,
            "requires 2 size values",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><geom name="p" type="sphere" pos="inf 0 0" size="0.05"/></body>',
            None,
            "finite pos",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><geom name="f" type="sphere" size="0.05" friction="-0.1 0 0"/></body>',
            None,
            "finite non-negative friction",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><geom name="fn" type="sphere" size="0.05" friction="nan 0 0"/></body>',
            None,
            "finite non-negative friction",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><inertial mass="-1.0" diaginertia="0.01 0.01 0.01"/></body>',
            None,
            "finite non-negative mass",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><inertial mass="nan" diaginertia="0.01 0.01 0.01"/></body>',
            None,
            "finite non-negative mass",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><inertial pos="nan 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/></body>',
            None,
            "finite pos",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><inertial mass="1.0" diaginertia="inf 0.01 0.01"/></body>',
            None,
            "finite inertia",
        ),
        (
            '<body name="base" pos="nan 0 0.5"><freejoint/></body>',
            None,
            "finite pos",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><body name="child" pos="inf 0 0"/></body>',
            None,
            "finite pos",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/></body>',
            "home",
            "non-finite base pose",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><inertial mass="1.0" quat="nan 0 0 0" diaginertia="0.01 0.01 0.01"/></body>',
            None,
            "finite orientation",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><geom name="gq" type="box" size="0.1 0.1 0.1" quat="nan 0 0 0"/></body>',
            None,
            "finite orientation",
        ),
        (
            '<body name="base" pos="0 0 0.5"><freejoint/><body name="child" pos="0 0 0.1" quat="nan 0 0 0"/></body>',
            None,
            "finite orientation",
        ),
    ],
)
def test_translate_robot_rejects_invalid_mjcf_scalars(
    tmp_path, mjcf_body, keyframe, match
):
    kf_block = (
        '<keyframe><key name="home" qpos="nan 0 0.5 1 0 0 0"/></keyframe>'
        if keyframe
        else ""
    )
    xml = f'<mujoco model="bad_scalar"><worldbody>{mjcf_body}</worldbody>{kf_block}</mujoco>'
    xml_path = tmp_path / "bad_scalar.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match=match):
        translate_robot(
            {
                "format": "mjcf",
                "path": str(xml_path),
                "sha256": digest,
                "base_body": "base",
                "keyframe": keyframe,
                "actuators": [],
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )


def test_translate_robot_rejects_start_pose_without_base_freejoint(tmp_path):
    xml = """<mujoco model="fixed_base">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <geom name="g" type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
    xml_path = tmp_path / "fixed_base.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    cfg = {
        "format": "mjcf",
        "path": str(xml_path),
        "sha256": digest,
        "base_body": "base",
        "keyframe": None,
        "actuators": [],
        "sensors": [],
        "control_dt_s": 0.02,
    }
    # Without start_pose it translates normally.
    assert translate_robot(cfg).base_body == "base"
    with pytest.raises(ContractValidationError, match="no free joint") as exc_info:
        translate_robot(cfg, start_pose=(1.0, 2.0, 0.0))
    assert exc_info.value.key == "start"


def test_translate_robot_accepts_start_pose_with_joint_type_free(tmp_path):
    xml = """<mujoco model="free_joint_base">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <joint name="root" type="free"/>
      <geom name="g" type="sphere" size="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
    xml_path = tmp_path / "free_joint_base.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": digest,
            "base_body": "base",
            "keyframe": None,
            "actuators": [],
            "sensors": [],
            "control_dt_s": 0.02,
        },
        start_pose=(1.0, 2.0, 0.3, 90.0),
    )
    assert translated.base_pose[:3] == pytest.approx((1.0, 2.0, 0.8))


def test_translate_robot_review_delta_cases(tmp_path):
    from livingproof_sim_gazebo.mjcf_to_sdf import quat_normalize

    assert quat_normalize((1e200, 0.0, 0.0, 0.0)) == pytest.approx((1.0, 0.0, 0.0, 0.0))

    def _run(xml: str, *, keyframe=None, start_pose=None):
        p = tmp_path / "case.xml"
        p.write_text(xml, encoding="utf-8")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        return translate_robot(
            {
                "format": "mjcf",
                "path": str(p),
                "sha256": digest,
                "base_body": "base",
                "keyframe": keyframe,
                "actuators": [],
                "sensors": [],
                "control_dt_s": 0.02,
            },
            start_pose=start_pose,
        )

    # Non-finite keyframe joint qpos
    with pytest.raises(ValueError, match="non-finite qpos"):
        _run(
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<body name="c"><joint name="j" type="hinge"/></body></body></worldbody>'
            '<keyframe><key name="k" qpos="0 0 0.5 1 0 0 0 nan"/></keyframe></mujoco>',
            keyframe="k",
        )
    # Non-finite base_quat without keyframe
    with pytest.raises(ValueError, match="non-finite base pose"):
        _run(
            '<mujoco><worldbody><body name="base" pos="0 0 0.5" quat="nan 0 0 0">'
            "<freejoint/></body></worldbody></mujoco>"
        )
    # Non-finite keyframe quaternion
    with pytest.raises(ValueError, match="non-finite base pose"):
        _run(
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/></body></worldbody>'
            '<keyframe><key name="k" qpos="0 0 0.5 nan 0 0 0"/></keyframe></mujoco>',
            keyframe="k",
        )
    # Direct start_pose non-finite and z overflow
    valid_free = '<mujoco><worldbody><body name="base" pos="0 0 1e308"><freejoint/></body></worldbody></mujoco>'
    with pytest.raises(ValueError, match="start_pose requires finite"):
        _run(valid_free, start_pose=(float("nan"), 0.0, 0.0))
    with pytest.raises(ValueError, match="overflows base pose z"):
        _run(valid_free, start_pose=(0.0, 0.0, 1e308, 0.0))
    # Child body freejoint is refused (MuJoCo: free joints only on top-level bodies)
    with pytest.raises(
        ContractValidationError, match="free joints are only supported on the base body"
    ) as exc_info:
        _run(
            '<mujoco><worldbody><body name="base" pos="0 0 0.5">'
            '<body name="child"><freejoint/></body></body></worldbody></mujoco>',
            start_pose=(1.0, 0.0, 0.0),
        )
    assert exc_info.value.key == "robot_model"
    # Default-inherited joint type="free" satisfies base_has_freejoint
    translated = _run(
        '<mujoco><default><joint type="free"/></default><worldbody>'
        '<body name="base" pos="0 0 0.5"><joint name="root"/></body></worldbody></mujoco>',
        start_pose=(1.0, 2.0, 0.0),
    )
    assert translated.base_pose[:2] == pytest.approx((1.0, 2.0))
    # Non-finite fullinertia and negative pair friction rejected
    with pytest.raises(ValueError, match="finite inertia"):
        _run(
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<inertial mass="1.0" fullinertia="1 1 1 0 inf 0"/></body></worldbody></mujoco>'
        )
    with pytest.raises(ValueError, match="finite non-negative friction"):
        _run(
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<geom name="f" type="sphere" size="0.05"/></body></worldbody>'
            '<contact><pair geom1="f" geom2="floor" friction="0.5 -0.1"/></contact></mujoco>'
        )
    # Valid edge values: mass="0", friction="0", fromto with inherited 1-element size
    ok = _run(
        '<mujoco><default><geom size="0.05"/></default><worldbody>'
        '<body name="base" pos="0 0 0.5"><freejoint/>'
        '<inertial mass="0" diaginertia="0.01 0.01 0.01"/>'
        '<geom name="g" type="capsule" fromto="0 0 0 0 0 0.2" friction="0 0 0"/>'
        "</body></worldbody></mujoco>"
    )
    assert "<mass>0.0001</mass>" in ok.sdf
    assert "<mu>0.0</mu>" in ok.sdf


def test_quat_normalize_handles_extreme_and_nonfinite_inputs(tmp_path):
    from livingproof_sim_gazebo.mjcf_to_sdf import quat_normalize

    assert quat_normalize((1e308, 1e308, 1e308, 1e308)) == pytest.approx(
        (0.5, 0.5, 0.5, 0.5)
    )
    assert quat_normalize((0.0, 0.0, 0.0, 0.0)) == (1.0, 0.0, 0.0, 0.0)
    assert quat_normalize((1e-308, 0.0, 0.0, 0.0)) == (1.0, 0.0, 0.0, 0.0)
    assert all(math.isnan(v) for v in quat_normalize((math.nan, 0.0, 0.0, 0.0)))
    assert all(math.isnan(v) for v in quat_normalize((math.inf, 0.0, 0.0, 0.0)))

    def _run(xml: str, *, keyframe=None):
        p = tmp_path / "extreme_quat.xml"
        p.write_text(xml, encoding="utf-8")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        return translate_robot(
            {
                "format": "mjcf",
                "path": str(p),
                "sha256": digest,
                "base_body": "base",
                "keyframe": keyframe,
                "actuators": [],
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )

    base_ok = _run(
        '<mujoco><worldbody><body name="base" pos="0 0 0.5" quat="1e308 1e308 1e308 1e308">'
        "<freejoint/></body></worldbody></mujoco>"
    )
    assert base_ok.base_pose[3:] == pytest.approx((0.5, 0.5, 0.5, 0.5))

    kf_ok = _run(
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/></body></worldbody>'
        '<keyframe><key name="k" qpos="0 0 0.5 1e308 1e308 1e308 1e308"/></keyframe></mujoco>',
        keyframe="k",
    )
    assert kf_ok.base_pose[3:] == pytest.approx((0.5, 0.5, 0.5, 0.5))


def test_axisangle_zaxis_fromto_and_site_validation(tmp_path):
    from livingproof_sim_gazebo.mjcf_to_sdf import (
        _quat_from_z_to,
        quat_from_axis_angle,
    )

    s = math.sqrt(0.5)
    # Non-finite axis or angle returns NaN instead of silently returning identity.
    for bad_axis, bad_angle in (
        ((0.0, 0.0, 0.0), math.nan),
        ((0.0, 0.0, 0.0), math.inf),
        ((math.nan, 0.0, 0.0), 1.0),
        ((math.inf, 0.0, 0.0), 1.0),
    ):
        assert all(math.isnan(v) for v in quat_from_axis_angle(bad_axis, bad_angle))
    assert quat_from_axis_angle((0.0, 0.0, 0.0), 0.5) == (1.0, 0.0, 0.0, 0.0)
    assert quat_from_axis_angle((1e-13, 0.0, 0.0), 0.5) == pytest.approx(
        (math.cos(0.25), math.sin(0.25), 0.0, 0.0)
    )
    assert quat_from_axis_angle((1e200, 0.0, 0.0), math.pi / 2.0) == pytest.approx(
        (s, s, 0.0, 0.0)
    )
    assert quat_from_axis_angle((1e308, 1e308, 0.0), math.pi / 2.0) == pytest.approx(
        (s, 0.5, 0.5, 0.0)
    )

    for bad_dir in (
        (math.nan, 0.0, 0.0),
        (math.inf, 0.0, 0.0),
        (0.0, 0.0, -math.inf),
    ):
        assert all(math.isnan(v) for v in _quat_from_z_to(bad_dir))
    assert _quat_from_z_to((0.0, 0.0, 0.0)) == (1.0, 0.0, 0.0, 0.0)
    assert _quat_from_z_to((1e-13, 0.0, 0.0)) == pytest.approx((s, 0.0, s, 0.0))
    assert _quat_from_z_to((1e200, 0.0, 0.0)) == pytest.approx((s, 0.0, s, 0.0))
    assert _quat_from_z_to((1e308, 0.0, 0.0)) == pytest.approx((s, 0.0, s, 0.0))

    def _run(xml: str, *, keyframe=None):
        p = tmp_path / "orient_case.xml"
        p.write_text(xml, encoding="utf-8")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        return translate_robot(
            {
                "format": "mjcf",
                "path": str(p),
                "sha256": digest,
                "base_body": "base",
                "keyframe": keyframe,
                "actuators": [],
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )

    # Reject non-finite axisangle/zaxis attributes instead of silently falling back.
    for attr in (
        'axisangle="0 0 0 nan"',
        'axisangle="0 0 0 inf"',
        'axisangle="inf 0 0 90"',
        'axisangle="0 0 1 1e309"',
        'zaxis="nan 0 0"',
        'zaxis="inf 0 0"',
    ):
        with pytest.raises(ValueError, match="non-finite base pose"):
            _run(
                f'<mujoco><worldbody><body name="base" pos="0 0 0.5" {attr}>'
                "<freejoint/></body></worldbody></mujoco>"
            )

    # Reject invalid base orientation even when a free-joint keyframe overrides it.
    with pytest.raises(ValueError, match="non-finite base pose"):
        _run(
            '<mujoco><worldbody><body name="base" pos="0 0 0.5" quat="nan 0 0 0">'
            "<freejoint/></body></worldbody>"
            '<keyframe><key name="k" qpos="0 0 0.5 1 0 0 0"/></keyframe></mujoco>',
            keyframe="k",
        )

    # Reject non-finite site pos and orientation (including inherited defaults).
    with pytest.raises(ValueError, match="finite pos"):
        _run(
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<site name="imu" pos="nan 0 0"/></body></worldbody></mujoco>'
        )
    with pytest.raises(ValueError, match="finite orientation"):
        _run(
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<site name="imu" axisangle="0 0 0 nan"/></body></worldbody></mujoco>'
        )
    with pytest.raises(ValueError, match="finite orientation"):
        _run(
            '<mujoco><default><site zaxis="inf 0 0"/></default>'
            '<worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<site name="imu"/></body></worldbody></mujoco>'
        )

    # Extreme finite axisangle, zaxis, and fromto preserve exact non-identity orientation.
    aa_ok = _run(
        '<mujoco><worldbody><body name="base" pos="0 0 0.5" axisangle="1e200 0 0 90">'
        "<freejoint/></body></worldbody></mujoco>"
    )
    assert aa_ok.base_pose[3:] == pytest.approx((s, s, 0.0, 0.0))

    aa_max_ok = _run(
        '<mujoco><worldbody><body name="base" pos="0 0 0.5" axisangle="1e308 1e308 0 90">'
        "<freejoint/></body></worldbody></mujoco>"
    )
    assert aa_max_ok.base_pose[3:] == pytest.approx((s, 0.5, 0.5, 0.0))

    za_ok = _run(
        '<mujoco><worldbody><body name="base" pos="0 0 0.5" zaxis="1e200 0 0">'
        "<freejoint/></body></worldbody></mujoco>"
    )
    assert za_ok.base_pose[3:] == pytest.approx((s, 0.0, s, 0.0))

    ft_ok = _run(
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<geom name="cap" type="capsule" size="0.05" fromto="0 0 0 1e200 0 0"/>'
        "</body></worldbody></mujoco>"
    )
    assert ft_ok.colliders[0]["params"]["length"] == pytest.approx(1e200)
    assert ft_ok.colliders[0]["local_quat"] == pytest.approx((s, 0.0, s, 0.0))


def test_velocity_actuator_translation_and_force(tmp_path):
    xml = """<mujoco model="vel-bot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.1">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <body name="wheel_l" pos="0 0.1 0">
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="j_l" type="hinge" axis="0 1 0"/>
      </body>
      <body name="wheel_r" pos="0 -0.1 0">
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-4 1e-4 1e-4"/>
        <joint name="j_r" type="hinge" axis="0 1 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="act_l" joint="j_l" ctrllimited="true" ctrlrange="-30 30"/>
    <velocity name="act_r" joint="j_r" kv="2.5" gear="2.0 0 0 0 0 0" ctrlrange="-10 10" forcerange="-8 8"/>
  </actuator>
</mujoco>
"""
    xml_path = tmp_path / "vel_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": digest,
            "base_body": "base",
            "keyframe": None,
            "actuators": ["act_l", "act_r"],
            "sensors": [],
            "control_dt_s": 0.02,
        }
    )
    act_l, act_r = translated.actuators
    # Default kv=1.0 and gear=1.0 on <velocity>.
    assert act_l["kind"] == "velocity"
    assert act_l["kv"] == pytest.approx(1.0)
    assert act_l["gear"] == pytest.approx(1.0)
    assert translated.initial_actuator_targets == {"act_l": 0.0, "act_r": 0.0}
    assert compute_actuator_force(act_l, 5.0, 123.0, 1.0) == pytest.approx(4.0)
    assert compute_actuator_force(act_l, 0.0, 0.0, 2.5) == pytest.approx(-2.5)
    assert compute_actuator_force(act_l, 50.0, 0.0, 0.0) == pytest.approx(30.0)

    # Non-unit gear scales joint velocity and clamps actuator force before multiplying.
    assert act_r["kv"] == pytest.approx(2.5)
    assert act_r["gear"] == pytest.approx(2.0)
    # raw = 2.5 * (3.0 - 2.0 * 1.0) = 2.5 (within [-8, 8]); tau = 2.0 * 2.5 = 5.0.
    assert compute_actuator_force(act_r, 3.0, 0.0, 1.0) == pytest.approx(5.0)
    # Equilibrium when gear * velocity == target.
    assert compute_actuator_force(act_r, 4.0, 99.0, 2.0) == pytest.approx(0.0)
    # raw = 2.5 * (10.0 - 0.0) = 25 -> clamped to 8 -> tau = 2.0 * 8 = 16.0.
    assert compute_actuator_force(act_r, 10.0, 0.0, 0.0) == pytest.approx(16.0)
    # Negative gear reverses sign consistently.
    neg_gear = {**act_r, "gear": -2.0}
    assert compute_actuator_force(neg_gear, 3.0, 0.0, 1.0) == pytest.approx(-16.0)

    for idx, (bad_attr, msg) in enumerate(
        (
            ('kv="nan"', "non-finite kv"),
            ('kp="inf"', "non-finite kp"),
            ('gear="nan"', "invalid gear"),
            ('gear="inf"', "invalid gear"),
            ('gear=""', "invalid gear"),
            ('gear="1 2 3 4 5 6 7"', "invalid gear"),
        )
    ):
        bad_path = tmp_path / f"bad_{idx}.xml"
        bad_path.write_text(
            f'<mujoco><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
            f'<body name="w"><joint name="j" type="hinge" axis="0 1 0"/></body>'
            f'</body></worldbody><actuator><velocity name="a" joint="j" {bad_attr}/>'
            f"</actuator></mujoco>",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=msg):
            translate_robot(
                {
                    "format": "mjcf",
                    "path": str(bad_path),
                    "sha256": hashlib.sha256(bad_path.read_bytes()).hexdigest(),
                    "base_body": "base",
                    "keyframe": None,
                    "actuators": ["a"],
                    "sensors": [],
                    "control_dt_s": 0.02,
                }
            )

    # Zero gear yields zero torque regardless of target/velocity; velocity SDF effort scales by |gear|.
    zero_gear = {**act_r, "gear": 0.0}
    assert compute_actuator_force(zero_gear, 10.0, 0.0, 5.0) == 0.0
    assert (
        "<effort>16</effort>" in translated.sdf
        or "<effort>16.0</effort>" in translated.sdf
    )


def test_keyframe_ctrl_parsing_and_validation(tmp_path):
    def _run(xml: str, keyframe: str | None, actuators: list[str]):
        xml_path = tmp_path / "kf_ctrl.xml"
        xml_path.write_text(xml, encoding="utf-8")
        return translate_robot(
            {
                "format": "mjcf",
                "path": str(xml_path),
                "sha256": hashlib.sha256(xml_path.read_bytes()).hexdigest(),
                "base_body": "base",
                "keyframe": keyframe,
                "actuators": actuators,
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )

    base = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.2"><freejoint/>'
        '<body name="a"><joint name="ja" type="hinge" axis="0 1 0"/></body>'
        '<body name="b"><joint name="jb" type="hinge" axis="0 1 0"/></body>'
        "</body></worldbody><actuator>"
        '<position name="act_a" joint="ja" kp="10"/>'
        '<position name="act_b" joint="jb" kp="10"/>'
        "</actuator>"
    )
    ok = _run(
        base
        + '<keyframe><key name="k" qpos="0 0 0.2 1 0 0 0 0.1 -0.2" ctrl="0.3 -0.4"/></keyframe></mujoco>',
        "k",
        ["act_b"],
    )
    # Alignment preserves actuator declaration order even when only a subset is requested.
    assert ok.initial_actuator_targets == {"act_b": -0.4}

    omitted = _run(
        base
        + '<keyframe><key name="k" qpos="0 0 0.2 1 0 0 0 0.1 -0.2"/></keyframe></mujoco>',
        "k",
        ["act_a", "act_b"],
    )
    assert omitted.initial_actuator_targets == {"act_a": 0.0, "act_b": 0.0}

    # Extra finite ctrl entries follow existing qpos behavior (accepted, aligned by index).
    extra = _run(
        base
        + '<keyframe><key name="k" qpos="0 0 0.2 1 0 0 0 0.1 -0.2" ctrl="0.3 -0.4 0.9"/></keyframe></mujoco>',
        "k",
        ["act_a", "act_b"],
    )
    assert extra.initial_actuator_targets == {"act_a": 0.3, "act_b": -0.4}

    with pytest.raises(ContractValidationError, match="ctrl too short"):
        _run(
            base
            + '<keyframe><key name="k" qpos="0 0 0.2 1 0 0 0 0.1 -0.2" ctrl="0.3"/></keyframe></mujoco>',
            "k",
            ["act_a", "act_b"],
        )

    with pytest.raises(ValueError, match="non-finite ctrl"):
        _run(
            base
            + '<keyframe><key name="k" qpos="0 0 0.2 1 0 0 0 0.1 -0.2" ctrl="0.3 nan"/></keyframe></mujoco>',
            "k",
            ["act_a", "act_b"],
        )


def test_step_control_period_target_retention_and_partial_overwrite():
    class FakeServer:
        def __init__(self, state):
            self._state = state

        def run(self, _blocking, n, _paused):
            self._state["iterations"] += n
            self._state["sim_time_s"] += n * 0.002
            self._state["step_updates"] += n
            self._state["snapshot"] = {"targets": dict(self._state["targets"])}
            return True

    state = {
        "targets": {"act_a": 0.3, "act_b": -0.4},
        "snapshot": None,
        "error": None,
        "iterations": 0,
        "sim_time_s": 0.0,
        "step_updates": 0,
    }
    server = FakeServer(state)
    # Initial empty targets preserve initial keyframe ctrl values.
    assert step_control_period(server, state, 1, {}) == {
        "targets": {"act_a": 0.3, "act_b": -0.4}
    }
    # Partial non-empty targets replace the dict (omitted actuators default to 0.0 in pre()).
    assert step_control_period(server, state, 1, {"act_a": 0.8}) == {
        "targets": {"act_a": 0.8}
    }
    # Subsequent empty targets retain the previous targets mapping.
    assert step_control_period(server, state, 1, {}) == {"targets": {"act_a": 0.8}}


def test_unsupported_actuator_tags_and_kinds_fail(tmp_path):
    for tag in ("general", "damper", "intvelocity", "muscle"):
        xml = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
            '<body name="w"><joint name="j" type="hinge" axis="0 1 0"/></body>'
            f'</body></worldbody><actuator><{tag} name="a" joint="j" ctrlrange="-1 1"/>'
            "</actuator></mujoco>"
        )
        p = tmp_path / f"{tag}.xml"
        p.write_text(xml, encoding="utf-8")
        model = {
            "format": "mjcf",
            "path": str(p),
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "base_body": "base",
            "keyframe": None,
            "actuators": ["a"],
            "sensors": [],
            "control_dt_s": 0.02,
        }
        with pytest.raises(ContractValidationError, match="Unsupported MJCF actuator"):
            translate_robot(model)

    # An unrequested unsupported actuator does not block requested supported ones.
    mixed = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 1 0"/></body>'
        "</body></worldbody><actuator>"
        '<general name="unused" joint="j"/>'
        '<motor name="m" joint="j" ctrlrange="-5 5"/>'
        "</actuator></mujoco>"
    )
    mp = tmp_path / "mixed.xml"
    mp.write_text(mixed, encoding="utf-8")
    tr = translate_robot(
        {
            "format": "mjcf",
            "path": str(mp),
            "sha256": hashlib.sha256(mp.read_bytes()).hexdigest(),
            "base_body": "base",
            "keyframe": None,
            "actuators": ["m"],
            "sensors": [],
            "control_dt_s": 0.02,
        }
    )
    assert [a["name"] for a in tr.actuators] == ["m"]

    with pytest.raises(ValueError, match="Unsupported actuator kind"):
        compute_actuator_force({"kind": "general"}, 0.5, 0.0, 0.0)

    # Unsupported requested actuator without joint or with malformed forcerange still
    # reports Unsupported MJCF actuator type.
    for extra_attrs in ("", 'joint="j" forcerange="nan 1"'):
        ux = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
            '<body name="w"><joint name="j" type="hinge" axis="0 1 0"/></body>'
            f'</body></worldbody><actuator><general name="g" {extra_attrs}/>'
            "</actuator></mujoco>"
        )
        up = tmp_path / "unsup_edge.xml"
        up.write_text(ux, encoding="utf-8")
        with pytest.raises(ContractValidationError, match="Unsupported MJCF actuator"):
            translate_robot(
                {
                    "format": "mjcf",
                    "path": str(up),
                    "sha256": hashlib.sha256(up.read_bytes()).hexdigest(),
                    "base_body": "base",
                    "keyframe": None,
                    "actuators": ["g"],
                    "sensors": [],
                    "control_dt_s": 0.02,
                }
            )


def test_actuator_limits_inheritrange_and_autolimits_parity(tmp_path):
    def _tr(xml: str, actuators: list[str]):
        p = tmp_path / "limits.xml"
        p.write_text(xml, encoding="utf-8")
        return translate_robot(
            {
                "format": "mjcf",
                "path": str(p),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "base_body": "base",
                "keyframe": None,
                "actuators": actuators,
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )

    # <position> without ctrlrange or inheritrange does NOT clamp to joint range.
    pos_xml = (
        '<mujoco><compiler angle="radian"/><worldbody>'
        '<body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 1 0" range="0 2"/></body>'
        '<body name="u"><joint name="ju" type="hinge" axis="0 1 0"/></body>'
        '<body name="h"><joint name="jh" type="hinge" axis="0 1 0" range="-1e308 1e308"/></body>'
        "</body></worldbody><actuator>"
        '<position name="p_none" joint="j" kp="10"/>'
        '<position name="p_half" joint="j" kp="10" inheritrange="0.5"/>'
        '<position name="p_one" joint="j" kp="10" inheritrange="1.0"/>'
        '<position name="p_zero" joint="j" kp="10" inheritrange="0"/>'
        '<position name="p_unranged" joint="ju" kp="10" inheritrange="0.5"/>'
        '<position name="p_huge" joint="jh" kp="10" inheritrange="0.5"/>'
        '<motor name="m_half" joint="j" inheritrange="0.5"/>'
        "</actuator></mujoco>"
    )
    tr = _tr(
        pos_xml,
        ["p_none", "p_half", "p_one", "p_zero", "p_unranged", "p_huge", "m_half"],
    )
    by_name = {a["name"]: a for a in tr.actuators}
    assert by_name["p_none"]["ctrllimited"] is False
    assert compute_actuator_force(by_name["p_none"], 5.0, 0.0, 0.0) == pytest.approx(
        50.0
    )
    # Midpoint of [0, 2] is 1.0, half-span scaled by 0.5 is 0.5 -> [0.5, 1.5].
    assert by_name["p_half"]["ctrllimited"] is True
    assert by_name["p_half"]["ctrlrange"] == pytest.approx([0.5, 1.5])
    assert by_name["p_one"]["ctrllimited"] is True
    assert by_name["p_one"]["ctrlrange"] == pytest.approx([0.0, 2.0])
    assert by_name["p_zero"]["ctrllimited"] is False
    assert by_name["p_unranged"]["ctrllimited"] is False
    assert by_name["p_huge"]["ctrlrange"] == pytest.approx([-0.5e308, 0.5e308])
    assert by_name["m_half"]["ctrllimited"] is True
    assert by_name["m_half"]["ctrlrange"] == pytest.approx([0.5, 1.5])

    # Degree-mode hinge range converts to radians before inheritrange scaling.
    deg_xml = (
        '<mujoco><compiler angle="degree"/><worldbody>'
        '<body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 1 0" range="-90 90"/></body>'
        "</body></worldbody><actuator>"
        '<position name="p_deg" joint="j" kp="10" inheritrange="0.5"/>'
        "</actuator></mujoco>"
    )
    tr_deg = _tr(deg_xml, ["p_deg"])
    assert tr_deg.actuators[0]["ctrlrange"] == pytest.approx(
        [-math.pi / 4.0, math.pi / 4.0]
    )

    # Explicit ctrllimited="false" / forcelimited="false", "auto", and autolimits="false".
    off_xml = (
        '<mujoco><compiler angle="radian" autolimits="false"/><worldbody>'
        '<body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 1 0"/></body>'
        "</body></worldbody><actuator>"
        '<velocity name="v_auto_off" joint="j" kv="10" ctrlrange="-1 1" forcerange="-5 5"/>'
        '<velocity name="v_auto_attr" joint="j" kv="10" ctrllimited="auto" ctrlrange="-1 1" forcelimited="auto" forcerange="-5 5"/>'
        '<velocity name="v_explicit_on" joint="j" kv="10" ctrllimited="true" ctrlrange="-1 1" forcelimited="true" forcerange="-5 5"/>'
        '<velocity name="v_explicit_off" joint="j" kv="10" ctrllimited="false" ctrlrange="-1 1" forcelimited="false" forcerange="-5 5"/>'
        "</actuator></mujoco>"
    )
    tr_off = _tr(
        off_xml, ["v_auto_off", "v_auto_attr", "v_explicit_on", "v_explicit_off"]
    )
    off_map = {a["name"]: a for a in tr_off.actuators}
    assert off_map["v_auto_off"]["ctrllimited"] is False
    assert off_map["v_auto_off"]["forcelimited"] is False
    assert off_map["v_auto_attr"]["ctrllimited"] is False
    assert off_map["v_auto_attr"]["forcelimited"] is False
    assert compute_actuator_force(
        off_map["v_auto_off"], 2.0, 0.0, 0.0
    ) == pytest.approx(20.0)
    assert off_map["v_explicit_on"]["ctrllimited"] is True
    assert off_map["v_explicit_on"]["forcelimited"] is True
    assert compute_actuator_force(
        off_map["v_explicit_on"], 2.0, 0.0, 0.0
    ) == pytest.approx(5.0)
    assert off_map["v_explicit_off"]["ctrllimited"] is False
    assert off_map["v_explicit_off"]["forcelimited"] is False
    assert compute_actuator_force(
        off_map["v_explicit_off"], 2e6, 0.0, 0.0
    ) == pytest.approx(2e7)

    # Validation errors on malformed ranges, inheritrange, explicit limited without range, and boolean flags.
    for attr, pat in (
        ('ctrlrange="nan 1"', "ctrlrange requires finite"),
        ('ctrlrange="2 -2"', "ctrlrange requires finite"),
        ('forcerange="inf 1"', "forcerange requires finite"),
        ('forcerange="5 1"', "forcerange requires finite"),
        ('inheritrange="-0.5"', "invalid inheritrange"),
        ('inheritrange="nan"', "invalid inheritrange"),
        ('ctrllimited="true"', "ctrllimited='true' without an effective"),
        ('forcelimited="true"', "forcelimited='true' without forcerange"),
        ('ctrllimited="yes"', "ctrllimited must be 'true', 'false', or 'auto'"),
        ('forcelimited="0"', "forcelimited must be 'true', 'false', or 'auto'"),
    ):
        bad_xml = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
            '<body name="w"><joint name="j" type="hinge" axis="0 1 0"/></body>'
            f'</body></worldbody><actuator><velocity name="a" joint="j" {attr}/>'
            "</actuator></mujoco>"
        )
        with pytest.raises(ValueError, match=pat):
            _tr(bad_xml, ["a"])

    bad_joint_range = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 1 0" range="2 -2"/></body>'
        '</body></worldbody><actuator><position name="a" joint="j" inheritrange="1.0"/>'
        "</actuator></mujoco>"
    )
    with pytest.raises(ValueError, match="requires finite range lo <= hi"):
        _tr(bad_joint_range, ["a"])

    bad_comp = (
        '<mujoco><compiler autolimits="auto"/><worldbody>'
        '<body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 1 0"/></body>'
        '</body></worldbody><actuator><motor name="a" joint="j"/></actuator></mujoco>'
    )
    with pytest.raises(ValueError, match="autolimits must be 'true' or 'false'"):
        _tr(bad_comp, ["a"])

    # Element inheritrange overrides <default> ctrlrange, and vice versa; nested
    # defaults keep the more specific mode while unrelated overrides preserve it.
    override_xml = (
        '<mujoco><compiler angle="degree"/><default>'
        '<position ctrlrange="-1 1"/>'
        '<default class="sub"><position inheritrange="0.5"/></default>'
        '<default class="keep"><position kp="10"/></default>'
        '<default class="inh_parent"><position inheritrange="0.5"/>'
        '<default class="sub_ctrl"><position ctrlrange="-2 2"/></default></default>'
        '<default class="both"><position ctrlrange="-1 1" inheritrange="0.5"/></default>'
        '</default><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 1 0" range="-30 30"/></body>'
        "</body></worldbody><actuator>"
        '<position name="p_elem_inh" joint="j" inheritrange="0.5"/>'
        '<position name="p_sub_inh" class="sub" joint="j"/>'
        '<position name="p_keep_ctrl" class="keep" joint="j"/>'
        '<position name="p_elem_ctrl" class="inh_parent" joint="j" ctrlrange="-2 2"/>'
        '<position name="p_sub_ctrl" class="sub_ctrl" joint="j"/>'
        '<position name="p_override_both" class="both" joint="j" ctrlrange="-2 2"/>'
        "</actuator></mujoco>"
    )
    tr_ovr = _tr(
        override_xml,
        [
            "p_elem_inh",
            "p_sub_inh",
            "p_keep_ctrl",
            "p_elem_ctrl",
            "p_sub_ctrl",
            "p_override_both",
        ],
    )
    ovr_map = {a["name"]: a for a in tr_ovr.actuators}
    expected_inh = [-math.pi / 12.0, math.pi / 12.0]
    assert ovr_map["p_elem_inh"]["ctrlrange"] == pytest.approx(expected_inh)
    assert ovr_map["p_sub_inh"]["ctrlrange"] == pytest.approx(expected_inh)
    assert ovr_map["p_keep_ctrl"]["ctrlrange"] == pytest.approx([-1.0, 1.0])
    assert ovr_map["p_elem_ctrl"]["ctrlrange"] == pytest.approx([-2.0, 2.0])
    assert ovr_map["p_sub_ctrl"]["ctrlrange"] == pytest.approx([-2.0, 2.0])
    assert ovr_map["p_override_both"]["ctrlrange"] == pytest.approx([-2.0, 2.0])

    # Re-declaring a <default class="..."> with an unrelated attribute preserves its
    # explicit range mode rather than re-inheriting root defaults.
    for root_attr, class_attr, expected in (
        ('ctrlrange="-1 1"', 'inheritrange="0.5"', [-2.0, 2.0]),
        ('inheritrange="0.5"', 'ctrlrange="-1 1"', [-1.0, 1.0]),
        ('ctrlrange="-1 1" inheritrange="0.5"', 'ctrlrange="-2 2"', [-2.0, 2.0]),
    ):
        redecl_xml = (
            '<mujoco><compiler angle="radian"/>'
            f"<default><position {root_attr}/>"
            f'<default class="a"><position {class_attr}/></default>'
            "</default>"
            '<default class="a"><position kp="10"/></default>'
            '<worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
            '<body name="w"><joint name="j" type="hinge" axis="0 1 0" range="-4 4"/></body>'
            '</body></worldbody><actuator><position name="p" class="a" joint="j"/></actuator>'
            "</mujoco>"
        )
        assert _tr(redecl_xml, ["p"]).actuators[0]["ctrlrange"] == pytest.approx(
            expected
        )

    # Simultaneous ctrlrange and inheritrange on the same element or effective default fails.
    for act_xml in (
        '<position name="p" joint="j" ctrlrange="-2 2" inheritrange="badvalue"/>',
        '<position name="p" joint="j" ctrlrange="badvalue" inheritrange="0.5"/>',
        '<position name="p" joint="j" ctrlrange="-2 2" inheritrange="0.5"/>',
        '<position name="p" joint="j" ctrlrange="-2 2" inheritrange="0"/>',
        '<position name="p" class="both" joint="j"/>',
    ):
        conflict_xml = (
            '<mujoco><compiler angle="radian"/><default>'
            '<default class="both"><position ctrlrange="-1 1" inheritrange="0.5"/></default>'
            '</default><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
            '<body name="w"><joint name="j" type="hinge" axis="0 1 0" range="-1 1"/></body>'
            f"</body></worldbody><actuator>{act_xml}</actuator></mujoco>"
        )
        with pytest.raises(
            ValueError, match="cannot specify both ctrlrange and inheritrange"
        ):
            _tr(conflict_xml, ["p"])

    # Unrequested actuators are skipped consistently whether or not their joint exists.
    unused_xml = (
        '<mujoco><compiler angle="radian"/><worldbody>'
        '<body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 1 0" range="-1 1"/></body>'
        "</body></worldbody><actuator>"
        '<motor name="m" joint="j" ctrlrange="-1 1"/>'
        '<velocity name="u_forcelim" joint="j" forcelimited="true"/>'
        '<position name="u_conflict" joint="j" ctrlrange="-2 2" inheritrange="bad"/>'
        '<velocity name="u_missing_joint" joint="missing_joint" forcelimited="true"/>'
        "</actuator></mujoco>"
    )
    tr_unused = _tr(unused_xml, ["m"])
    assert [a["name"] for a in tr_unused.actuators] == ["m"]


def test_multi_actuator_same_joint_sums_sdf_effort_and_rejects_duplicates(tmp_path):
    xml = (
        '<mujoco><compiler angle="radian"/><worldbody>'
        '<body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 1 0"/></body>'
        '<body name="w2"><joint name="j2" type="hinge" axis="0 1 0"/></body>'
        "</body></worldbody><actuator>"
        '<motor name="m1" joint="j" forcerange="-10 10"/>'
        '<velocity name="v1" joint="j" kv="5" gear="2" forcerange="-3 3"/>'
        '<motor name="m2_lim" joint="j2" forcerange="-10 10"/>'
        '<motor name="m2_unlim" joint="j2" forcelimited="false" forcerange="-1 1"/>'
        "</actuator></mujoco>"
    )
    p = tmp_path / "multi_act.xml"
    p.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    tr = translate_robot(
        {
            "format": "mjcf",
            "path": str(p),
            "sha256": digest,
            "base_body": "base",
            "keyframe": None,
            "actuators": ["m1", "v1", "m2_lim", "m2_unlim"],
            "sensors": [],
            "control_dt_s": 0.02,
        }
    )
    sdf_root = ET.fromstring(tr.sdf)
    efforts = {
        j.get("name"): float(j.find("axis/limit/effort").text)
        for j in sdf_root.findall("joint")
    }
    # 10.0 (m1) + 2.0 * 3.0 (v1) = 16.0; j2 has an unlimited actuator -> 1e6.
    assert efforts["j"] == pytest.approx(16.0)
    assert efforts["j2"] == pytest.approx(1e6)

    with pytest.raises(ContractValidationError, match="duplicate actuator"):
        translate_robot(
            {
                "format": "mjcf",
                "path": str(p),
                "sha256": digest,
                "base_body": "base",
                "keyframe": None,
                "actuators": ["m1", "m1"],
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )

    dup_xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 1 0"/></body>'
        "</body></worldbody><actuator>"
        '<motor name="m1" joint="j"/><motor name="m1" joint="j"/>'
        "</actuator></mujoco>"
    )
    dp = tmp_path / "dup.xml"
    dp.write_text(dup_xml, encoding="utf-8")
    with pytest.raises(ContractValidationError, match="duplicate MJCF actuator"):
        translate_robot(
            {
                "format": "mjcf",
                "path": str(dp),
                "sha256": hashlib.sha256(dp.read_bytes()).hexdigest(),
                "base_body": "base",
                "keyframe": None,
                "actuators": ["m1"],
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )


# --- #255 parity: xyaxes / compiler eulerseq and non-base free joints ---------


def _translate_xml(
    tmp_path, xml, *, keyframe=None, start_pose=None, actuators=(), sensors=()
):
    p = tmp_path / "parity255.xml"
    p.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    return translate_robot(
        {
            "format": "mjcf",
            "path": str(p),
            "sha256": digest,
            "base_body": "base",
            "keyframe": keyframe,
            "actuators": list(actuators),
            "sensors": list(sensors),
            "control_dt_s": 0.02,
        },
        start_pose=start_pose,
    )


def _rpy_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _same_rotation(a, b, tol=1e-6):
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True)) or all(
        abs(x + y) <= tol for x, y in zip(a, b, strict=True)
    )


def _pose_quat(pose_text):
    vals = [float(v) for v in pose_text.split()]
    return _rpy_to_quat(vals[3], vals[4], vals[5])


def _element_pose_quat(sdf, tag, name):
    root = ET.fromstring("<sdf>" + sdf + "</sdf>")
    for el in root.iter(tag):
        if el.get("name") == name:
            pose = el.find("pose")
            return _pose_quat(pose.text if pose is not None else "0 0 0 0 0 0")
    raise AssertionError(f"{tag} {name!r} not found in SDF")


# Expected quaternions (w, x, y, z) compiled by MuJoCo 3.2 for the same MJCF.
_S2 = math.sqrt(0.5)


def test_xyaxes_sets_base_orientation_like_mujoco(tmp_path):
    cases = {
        "0 1 0 -1 0 0": (_S2, 0.0, 0.0, _S2),
        "1 1 0 0 0 1": (0.653281, 0.653281, 0.270598, 0.270598),
        "0 0 1 0 1 0": (_S2, 0.0, -_S2, 0.0),
        "1 2 3 4 5 6": (0.518949, -0.603592, -0.582925, -0.162997),
        "0 -1 0 0 0 -1": (-0.5, 0.5, -0.5, 0.5),
        "1 0 0 0 -1 0": (0.0, 1.0, 0.0, 0.0),
        # Non-orthogonal y axis is Gram-Schmidt orthogonalized (same as identity).
        "2 0 0 1 1 0": (1.0, 0.0, 0.0, 0.0),
    }
    for xyaxes, expected in cases.items():
        t = _translate_xml(
            tmp_path,
            f'<mujoco><worldbody><body name="base" pos="0 0 0.5" xyaxes="{xyaxes}">'
            "<freejoint/></body></worldbody></mujoco>",
        )
        assert _same_rotation(t.base_pose[3:], expected), (xyaxes, t.base_pose)


def test_xyaxes_orients_child_bodies_geoms_sites_and_inertials(tmp_path):
    xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="child" pos="0 0 0.1" xyaxes="0 1 0 -1 0 0">'
        '<inertial pos="0 0 0" xyaxes="0 0 1 0 1 0" mass="1" diaginertia=".01 .01 .01"/>'
        '<geom name="g" size="0.05" xyaxes="1 1 0 0 0 1"/>'
        '<site name="imu" xyaxes="0 1 0 -1 0 0"/>'
        "</body></body></worldbody>"
        '<sensor><framequat name="imu_quat" objtype="site" objname="imu"/></sensor>'
        "</mujoco>"
    )
    t = _translate_xml(tmp_path, xml, sensors=["imu_quat"])
    child = t.initial_link_states["child"]["quat"]
    assert _same_rotation(child, (_S2, 0.0, 0.0, _S2)), child
    assert _same_rotation(
        _element_pose_quat(t.sdf, "link", "child"), (_S2, 0.0, 0.0, _S2)
    )
    assert _same_rotation(
        _element_pose_quat(t.sdf, "collision", "g"),
        (0.653281, 0.653281, 0.270598, 0.270598),
    )
    root = ET.fromstring("<sdf>" + t.sdf + "</sdf>")
    inertial_pose = root.find(".//link[@name='child']/inertial/pose")
    assert inertial_pose is not None
    assert _same_rotation(_pose_quat(inertial_pose.text), (_S2, 0.0, -_S2, 0.0))
    (sensor,) = t.sensors
    assert _same_rotation(sensor["local_quat"], (_S2, 0.0, 0.0, _S2)), sensor


def test_xyaxes_rejects_invalid_axes(tmp_path):
    for xyaxes in (
        "1 0 0 2 0 0",  # y parallel to x
        "0 0 0 0 1 0",  # zero x
        "1 0 0 0 0 0",  # zero y
        "nan 0 0 0 1 0",
        "1 0 0 0 inf 0",
        "1 0 0 0 1",  # too few values
    ):
        with pytest.raises(ValueError):
            _translate_xml(
                tmp_path,
                f'<mujoco><worldbody><body name="base" pos="0 0 0.5" xyaxes="{xyaxes}">'
                "<freejoint/></body></worldbody></mujoco>",
            )


def test_compiler_eulerseq_matches_mujoco(tmp_path):
    expected = {
        None: (0.943714, 0.127679, 0.144878, 0.268536),
        "xyz": (0.943714, 0.127679, 0.144878, 0.268536),
        "XYZ": (0.951549, 0.038135, 0.189308, 0.239298),
        "zyx": (0.951549, 0.239298, 0.189308, 0.038135),
        "ZYX": (0.943714, 0.268536, 0.144878, 0.127679),
        "xzx": (0.925417, 0.336824, 0.030154, 0.17101),
        "XZX": (0.925417, 0.336824, -0.030154, 0.17101),
        "zxz": (0.925417, 0.17101, -0.030154, 0.336824),
        "yxz": (0.951549, 0.189308, 0.038135, 0.239298),
        "YZX": (0.951549, 0.239298, 0.038135, 0.189308),
        "xzy": (0.951549, 0.038135, 0.239298, 0.189308),
        "ZXY": (0.951549, 0.189308, 0.239298, 0.038135),
        "xyx": (0.925417, 0.336824, 0.17101, -0.030154),
        # Mixed case is decided per character by MuJoCo.
        "xyZ": (0.943714, 0.038135, 0.189308, 0.268536),
        "xYz": (0.951549, 0.127679, 0.144878, 0.239298),
    }
    for seq, quat in expected.items():
        compiler = (
            '<compiler angle="degree"/>'
            if seq is None
            else f'<compiler angle="degree" eulerseq="{seq}"/>'
        )
        t = _translate_xml(
            tmp_path,
            f'<mujoco>{compiler}<worldbody><body name="base" pos="0 0 0.5" '
            'euler="10 20 30"><freejoint/></body></worldbody></mujoco>',
        )
        assert _same_rotation(t.base_pose[3:], quat, tol=1e-5), (seq, t.base_pose)
    # Radians with eulerseq="zyx".
    t = _translate_xml(
        tmp_path,
        '<mujoco><compiler angle="radian" eulerseq="zyx"/><worldbody>'
        '<body name="base" pos="0 0 0.5" euler="0.174532925 0.34906585 0.523598776">'
        "<freejoint/></body></worldbody></mujoco>",
    )
    assert _same_rotation(
        t.base_pose[3:], (0.951549, 0.239298, 0.189308, 0.038135), tol=1e-5
    )


def test_compiler_eulerseq_applies_to_child_geom_inertial_and_site(tmp_path):
    xml = (
        '<mujoco><compiler angle="degree" eulerseq="zyx"/><worldbody>'
        '<body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="child" pos="0 0 0.1" euler="10 20 30">'
        '<inertial pos="0 0 0" euler="10 20 30" mass="1" diaginertia=".01 .01 .01"/>'
        '<geom name="g" size="0.05" euler="10 20 30"/>'
        '<site name="imu" euler="10 20 30"/>'
        "</body></body></worldbody>"
        '<sensor><framequat name="imu_quat" objtype="site" objname="imu"/></sensor>'
        "</mujoco>"
    )
    t = _translate_xml(tmp_path, xml, sensors=["imu_quat"])
    zyx = (0.951549, 0.239298, 0.189308, 0.038135)
    assert _same_rotation(t.initial_link_states["child"]["quat"], zyx, tol=1e-5)
    assert _same_rotation(_element_pose_quat(t.sdf, "collision", "g"), zyx, tol=1e-5)
    root = ET.fromstring("<sdf>" + t.sdf + "</sdf>")
    inertial_pose = root.find(".//link[@name='child']/inertial/pose")
    assert inertial_pose is not None
    assert _same_rotation(_pose_quat(inertial_pose.text), zyx, tol=1e-5)
    (sensor,) = t.sensors
    assert _same_rotation(sensor["local_quat"], zyx, tol=1e-5), sensor


def test_compiler_eulerseq_rejects_invalid_sequences(tmp_path):
    for seq in ("xy", "xyzx", "abc", "xy1", "XYZ "):
        with pytest.raises(ValueError, match="eulerseq"):
            _translate_xml(
                tmp_path,
                f'<mujoco><compiler eulerseq="{seq}"/><worldbody>'
                '<body name="base" pos="0 0 0.5" euler="10 20 30"><freejoint/>'
                "</body></worldbody></mujoco>",
            )


def test_non_base_freejoint_is_rejected_and_never_moves_the_base(tmp_path):
    cases = [
        (
            '<body name="child" pos="0 0 0.2"><freejoint name="cf"/>'
            '<geom size="0.05"/></body>'
        ),
        (
            '<body name="child" pos="0 0 0.2"><joint name="cf" type="free"/>'
            '<geom size="0.05"/></body>'
        ),
        (
            '<body name="child" pos="0 0 0.2"><body name="grand" pos="0 0 0.1">'
            "<freejoint/></body></body>"
        ),
    ]
    for child in cases:
        xml = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            f"{child}</body></worldbody>"
            '<keyframe><key name="k" qpos="0 0 0.5 1 0 0 0 5 6 7 1 0 0 0"/></keyframe>'
            "</mujoco>"
        )
        for keyframe in (None, "k"):
            with pytest.raises(
                ContractValidationError,
                match="free joints are only supported on the base body",
            ) as exc_info:
                _translate_xml(tmp_path, xml, keyframe=keyframe)
            assert exc_info.value.key == "robot_model"
    # Default-inherited joint type="free" on a child body is refused too.
    with pytest.raises(ContractValidationError, match="only supported on the base"):
        _translate_xml(
            tmp_path,
            '<mujoco><default><joint type="free"/></default><worldbody>'
            '<body name="base" pos="0 0 0.5"><freejoint/>'
            '<body name="child"><joint name="cf"/></body></body></worldbody></mujoco>',
        )


def test_base_freejoint_keyframe_still_sets_base_pose(tmp_path):
    t = _translate_xml(
        tmp_path,
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="child" pos="0 0 0.2"><joint name="j" type="hinge"/></body>'
        "</body></worldbody>"
        '<keyframe><key name="k" qpos="1 2 0.7 0.7071067811865476 0 0 0.7071067811865476 0.3"/>'
        "</keyframe></mujoco>",
        keyframe="k",
    )
    assert t.base_pose[:3] == pytest.approx((1.0, 2.0, 0.7))
    assert _same_rotation(t.base_pose[3:], (_S2, 0.0, 0.0, _S2))
    assert t.initial_joint_positions["j"] == pytest.approx(0.3)


def test_base_body_with_free_and_other_joint_is_rejected(tmp_path):
    for joints in (
        '<freejoint/><freejoint name="second"/>',
        '<freejoint/><joint name="h" type="hinge"/>',
    ):
        with pytest.raises(ContractValidationError, match="more than one joint"):
            _translate_xml(
                tmp_path,
                f'<mujoco><worldbody><body name="base" pos="0 0 0.5">{joints}'
                "</body></worldbody></mujoco>",
            )


def test_non_finite_free_keyframe_qpos_is_rejected(tmp_path):
    for qpos in ("nan 0 0.5 1 0 0 0", "0 inf 0.5 1 0 0 0", "0 0 0.5 1 0 nan 0"):
        with pytest.raises(ValueError, match="non-finite base pose"):
            _translate_xml(
                tmp_path,
                '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
                "</body></worldbody>"
                f'<keyframe><key name="k" qpos="{qpos}"/></keyframe></mujoco>',
                keyframe="k",
            )


# --- #255 PR 2 parity: Keel xyaxes + Medium (#4-#10) + Low (#11) --------------


def test_xyaxes_scale_invariant_collinearity_and_rescaling(tmp_path):
    # Collinear y vectors at any scale (positive or negative) must be rejected.
    for scale in (1, 1e4, 1e6, 1e100, -1, -1e4, -1e6, -1e100):
        xyaxes = f"1 1 1 {scale} {scale} {scale}"
        with pytest.raises(ValueError, match="parallel"):
            _translate_xml(
                tmp_path,
                f'<mujoco><worldbody><body name="base" pos="0 0 0.5" xyaxes="{xyaxes}">'
                "<freejoint/></body></worldbody></mujoco>",
            )

    # Valid non-collinear rescalings preserve the exact reference rotation.
    rescaled_cases = {
        "1e6 2e6 3e6 4e100 5e100 6e100": (0.518949, -0.603592, -0.582925, -0.162997),
        "1e-100 0 0 0 1e100 0": (1.0, 0.0, 0.0, 0.0),
        "1e4 1e4 0 0 0 1e100": (0.653281, 0.653281, 0.270598, 0.270598),
        "0 1e50 0 -1e-50 0 0": (_S2, 0.0, 0.0, _S2),
    }
    for xyaxes, expected in rescaled_cases.items():
        t = _translate_xml(
            tmp_path,
            f'<mujoco><worldbody><body name="base" pos="0 0 0.5" xyaxes="{xyaxes}">'
            "<freejoint/></body></worldbody></mujoco>",
        )
        assert _same_rotation(t.base_pose[3:], expected), (xyaxes, t.base_pose)


def test_actuator_force_and_joint_torque_reject_nonfinite_results():
    from livingproof_sim_gazebo._robot_worker import compute_joint_torques

    # kv=1e308, gear=0.0 with forcelimited=False -> 0.0 * inf -> nan (must reject).
    vel_nan = {
        "name": "v",
        "kind": "velocity",
        "joint": "j",
        "kv": 1e308,
        "gear": 0.0,
        "ctrllimited": False,
        "forcelimited": False,
    }
    with pytest.raises(ValueError, match="non-finite"):
        compute_actuator_force(vel_nan, 10.0, 0.0, 0.0)

    # kp=1e308, kv=1e308 -> inf - inf -> nan (even if forcelimited=True).
    pos_nan = {
        "name": "p",
        "kind": "position",
        "joint": "j",
        "kp": 1e308,
        "kv": 1e308,
        "ctrllimited": False,
        "forcelimited": True,
        "forcerange": [-100.0, 100.0],
    }
    with pytest.raises(ValueError, match="non-finite"):
        compute_actuator_force(pos_nan, 10.0, 0.0, 10.0)

    # Overflowing finite force with forcelimited=False -> inf (must reject).
    pos_inf = {
        "name": "p_inf",
        "kind": "position",
        "joint": "j",
        "kp": 1e308,
        "kv": 0.0,
        "ctrllimited": False,
        "forcelimited": False,
    }
    with pytest.raises(ValueError, match="non-finite"):
        compute_actuator_force(pos_inf, 10.0, 0.0, 0.0)

    # Multi-actuator sum overflow -> inf (must reject).
    acts = [
        {
            "name": "m1",
            "kind": "motor",
            "joint": "j",
            "ctrllimited": False,
            "forcelimited": False,
        },
        {
            "name": "m2",
            "kind": "motor",
            "joint": "j",
            "ctrllimited": False,
            "forcelimited": False,
        },
    ]
    with pytest.raises(ValueError, match="non-finite"):
        compute_joint_torques(acts, {"m1": 1e308, "m2": 1e308}, {"j": (0.0, 0.0)})

    # Valid finite sum still works.
    assert compute_joint_torques(acts, {"m1": 3.5, "m2": -1.25}, {"j": (0.0, 0.0)}) == {
        "j": pytest.approx(2.25)
    }


def test_accumulated_body_pos_and_slide_fk_overflow_rejected(tmp_path):
    xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="a" pos="1e308 0 0">'
        '<body name="b" pos="1e308 0 0"/>'
        "</body></body></worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="non-finite pos"):
        _translate_xml(tmp_path, xml)

    fk_overflow_xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="a" pos="1e308 0 0"><joint name="s" type="slide" axis="1 0 0"/></body>'
        "</body></worldbody>"
        '<keyframe><key name="home" qpos="0 0 0.5 1 0 0 0 1e308"/></keyframe>'
        "</mujoco>"
    )
    with pytest.raises(ValueError, match="non-finite initial world pos"):
        _translate_xml(tmp_path, fk_overflow_xml, keyframe="home")


def test_joint_attributes_and_inertial_signs_validated(tmp_path):
    bad_joint_attrs = (
        ('pos="nan 0 0"', "finite pos"),
        ('pos="inf 0 0"', "finite pos"),
        ('axis="0 0 0"', "finite non-zero axis"),
        ('axis="nan 0 1"', "finite non-zero axis"),
        ('damping="-0.1"', "non-negative damping"),
        ('damping="nan"', "non-negative damping"),
        ('frictionloss="-0.1"', "non-negative frictionloss"),
        ('frictionloss="inf"', "non-negative frictionloss"),
        ('range="2 -2"', "finite range lo <= hi"),
        ('range="nan 1"', "finite range lo <= hi"),
        ('range="0 inf"', "finite range lo <= hi"),
    )
    for attr, pat in bad_joint_attrs:
        xml = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            f'<body name="child" pos="0 0 0.1"><joint name="j" type="hinge" {attr}/></body>'
            "</body></worldbody></mujoco>"
        )
        with pytest.raises(ValueError, match=pat):
            _translate_xml(tmp_path, xml)

    bad_inertials = (
        ('diaginertia="0 0.01 0.01"', "diaginertia"),
        ('diaginertia="-0.01 0.01 0.01"', "diaginertia"),
        ('fullinertia="-1 1 1 0 0 0"', "fullinertia"),
        ('fullinertia="1 1 1 2 0 0"', "positive definite"),
        ('fullinertia="1 1 1 1 0 0"', "positive definite"),
        ('fullinertia="1 1e-200 1 1e-100 0 0"', "positive definite"),
        ('fullinertia="1 1 1 0.8 0.8 0"', "positive definite"),
    )
    for attr, pat in bad_inertials:
        xml = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            f'<inertial pos="0 0 0" mass="1.0" {attr}/>'
            "</body></worldbody></mujoco>"
        )
        with pytest.raises(ValueError, match=pat):
            _translate_xml(tmp_path, xml)

    # Valid positive-definite fullinertia satisfying the triangle inequality succeeds,
    # including extreme ratios where isotropic float scaling previously underflowed
    # Sylvester minors to 0.0.
    for fullinertia in (
        "2 2 2 0.5 0.1 0.2",
        "1 1 1e-200 0 0 0",
        "1e308 1e308 5e-324 0 0 0",
        "1 1 1e-200 1e-201 0 0",
        "2 2 2 1 0 0",  # flat-plate boundary: eigenvalues (1, 2, 3)
    ):
        good_xml = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            f'<inertial pos="0 0 0" mass="1.0" fullinertia="{fullinertia}"/>'
            "</body></worldbody></mujoco>"
        )
        assert _translate_xml(tmp_path, good_xml).base_body == "base"

    # Flat-plate boundary for diaginertia is allowed.
    flat_xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<inertial pos="0 0 0" mass="1.0" diaginertia="1 1 2"/>'
        "</body></worldbody></mujoco>"
    )
    assert _translate_xml(tmp_path, flat_xml).base_body == "base"

    # Triangle-inequality violations must be rejected on both diaginertia and fullinertia,
    # including rotated tensors whose diagonal M = tr(I)*I - 2*I entries are all positive.
    for attr in (
        'diaginertia="1 1 10"',
        'fullinertia="1 1 10 0.1 0 0"',
        'fullinertia="1 1e-200 1e-200 0 0 0"',
        'fullinertia="1e308 5e-324 5e-324 0 0 0"',
        'fullinertia="1 1 1e-200 5e-101 0 0"',
        # Eigenvalues (1.0, 1.5, 3.0) rotated via Rx(pi/4) @ Ry(pi/4); diag(M) = (1.5, 2.0, 2.0) > 0.
        'fullinertia="2.0 1.75 1.75 -0.7071067811865476 0.7071067811865476 -0.25"',
    ):
        bad_xml = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            f'<inertial pos="0 0 0" mass="1.0" {attr}/>'
            "</body></worldbody></mujoco>"
        )
        with pytest.raises(ValueError, match="triangle inequality"):
            _translate_xml(tmp_path, bad_xml)


def test_duplicate_joint_and_geom_names_rejected(tmp_path):
    dup_joint_same_body = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="child" pos="0 0 0.1">'
        '<joint name="j1" type="hinge" axis="0 1 0"/>'
        '<joint name="j1" type="hinge" axis="1 0 0"/>'
        "</body></body></worldbody></mujoco>"
    )
    with pytest.raises(ContractValidationError, match="duplicate MJCF joint name"):
        _translate_xml(tmp_path, dup_joint_same_body)

    dup_joint_diff_body = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="a" pos="0 0 0.1"><joint name="j1" type="hinge" axis="0 1 0"/></body>'
        '<body name="b" pos="0 0 0.2"><joint name="j1" type="hinge" axis="0 1 0"/></body>'
        "</body></worldbody></mujoco>"
    )
    with pytest.raises(ContractValidationError, match="duplicate MJCF joint name"):
        _translate_xml(tmp_path, dup_joint_diff_body)

    dup_geom_same_body = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<geom name="g1" type="sphere" size="0.05"/>'
        '<geom name="g1" type="sphere" size="0.05"/>'
        "</body></worldbody></mujoco>"
    )
    with pytest.raises(ContractValidationError, match="duplicate MJCF geom name"):
        _translate_xml(tmp_path, dup_geom_same_body)


def test_slide_joint_fk_normalizes_axis(tmp_path):
    xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="slider" pos="0 0 0">'
        '<joint name="s" type="slide" axis="3 4 0"/>'
        "</body></body></worldbody>"
        '<keyframe><key name="moved" qpos="0 0 0.5 1 0 0 0 2.0"/></keyframe>'
        "</mujoco>"
    )
    tr = _translate_xml(tmp_path, xml, keyframe="moved")
    # Unit axis is (0.6, 0.8, 0.0), so qpos=2.0 moves slider by (1.2, 1.6, 0.0).
    assert tr.initial_link_states["slider"]["pos"] == pytest.approx([1.2, 1.6, 0.5])


def test_compiler_merges_across_include_and_rejects_invalid_angle(tmp_path):
    inc = tmp_path / "inc.xml"
    inc.write_text(
        '<mujoco><compiler angle="degree" eulerseq="xyz"/></mujoco>', encoding="utf-8"
    )
    main_xml = (
        "<mujoco>"
        '<include file="inc.xml"/>'
        '<compiler angle="radian" eulerseq="zyx"/>'
        '<worldbody><body name="base" pos="0 0 0.5" euler="0.5 0 0"><freejoint/>'
        "</body></worldbody></mujoco>"
    )
    tr = _translate_xml(tmp_path, main_xml)
    # In radian mode with eulerseq="zyx", euler=(0.5, 0, 0) rotates 0.5 rad about Z.
    expected = (math.cos(0.25), 0.0, 0.0, math.sin(0.25))
    assert _same_rotation(tr.base_pose[3:], expected), tr.base_pose

    for bad_angle in ("degrees", "rad", "bogus", ""):
        bad_xml = (
            f'<mujoco><compiler angle="{bad_angle}"/>'
            '<worldbody><body name="base" pos="0 0 0.5"><freejoint/></body>'
            "</worldbody></mujoco>"
        )
        with pytest.raises(ValueError, match="MJCF compiler angle"):
            _translate_xml(tmp_path, bad_xml)


def test_framepos_rejects_invalid_objtype_reftype_and_missing_refname(tmp_path):
    base_body = (
        '<worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<site name="s1" pos="0.1 0 0"/>'
        '<geom name="g1" type="sphere" size="0.05"/>'
        "</body></worldbody>"
    )
    invalid_sensors = (
        # Unsupported objtype="geom" must not fall through to bodies_by_name.
        '<framepos name="fp" objtype="geom" objname="base"/>',
        # Missing refname target must not silently drop ref.
        '<framepos name="fp" objtype="site" objname="s1" reftype="site" refname="missing"/>',
        # Unsupported reftype="geom" must not fall through to bodies_by_name.
        '<framepos name="fp" objtype="site" objname="s1" reftype="geom" refname="base"/>',
        # refname without reftype must not silently drop ref.
        '<framepos name="fp" objtype="site" objname="s1" refname="base"/>',
    )
    for sensor_xml in invalid_sensors:
        xml = f"<mujoco>{base_body}<sensor>{sensor_xml}</sensor></mujoco>"
        with pytest.raises(ContractValidationError, match="sensor 'fp'"):
            _translate_xml(tmp_path, xml, sensors=["fp"])

    valid_xml = (
        f"<mujoco>{base_body}<sensor>"
        '<framepos name="fp" objtype="site" objname="s1" reftype="body" refname="base"/>'
        "</sensor></mujoco>"
    )
    tr = _translate_xml(tmp_path, valid_xml, sensors=["fp"])
    assert tr.sensors[0]["ref"]["link"] == "base"


def test_sub_1e12_nonzero_quats_and_vectors_not_collapsed():
    from livingproof_sim_gazebo.mjcf_to_sdf import _normalize_vec3, quat_normalize

    assert quat_normalize((0.0, 0.0, 0.0, 0.0)) == (1.0, 0.0, 0.0, 0.0)
    assert quat_normalize((0.0, 1e-15, 0.0, 0.0)) == pytest.approx((0.0, 1.0, 0.0, 0.0))
    assert quat_normalize((0.0, 0.0, 1e-320, 0.0)) == pytest.approx(
        (0.0, 0.0, 1.0, 0.0)
    )

    assert _normalize_vec3((0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)
    assert _normalize_vec3((0.0, 1e-15, 0.0)) == pytest.approx((0.0, 1.0, 0.0))
    assert _normalize_vec3((0.0, 0.0, 1e-320)) == pytest.approx((0.0, 0.0, 1.0))


def test_motor_and_position_actuator_gear_and_effort(tmp_path):
    xml = """<mujoco model="geared-bot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <body name="b_m">
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
        <joint name="j_m" type="hinge" axis="0 0 1"/>
      </body>
      <body name="b_p">
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
        <joint name="j_p" type="hinge" axis="0 0 1"/>
      </body>
      <body name="b_sum">
        <inertial pos="0 0 0" mass="0.1" diaginertia="1e-3 1e-3 1e-3"/>
        <joint name="j_sum" type="hinge" axis="0 0 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_pos" joint="j_m" gear="2.0 0 0 0 0 0" ctrlrange="-10 10" forcerange="-4 4"/>
    <position name="p_pos" joint="j_p" kp="10.0" kv="2.0" gear="2.0" ctrlrange="-10 10" forcerange="-8 8"/>
    <motor name="s_m" joint="j_sum" gear="2.0" forcerange="-4 4"/>
    <position name="s_p" joint="j_sum" kp="5.0" gear="-3.0" forcerange="-2 5"/>
    <velocity name="s_v" joint="j_sum" kv="1.0" gear="2.0" forcerange="-3 3"/>
  </actuator>
</mujoco>
"""
    tr = _translate_xml(
        tmp_path,
        xml,
        actuators=["m_pos", "p_pos", "s_m", "s_p", "s_v"],
    )
    by_name = {act["name"]: act for act in tr.actuators}
    m_pos = by_name["m_pos"]
    p_pos = by_name["p_pos"]

    # <motor>: clamp raw control to forcerange, then multiply by gear.
    assert m_pos["gear"] == pytest.approx(2.0)
    assert compute_actuator_force(m_pos, 3.0, 9.0, -5.0) == pytest.approx(6.0)
    assert compute_actuator_force(m_pos, 6.0, 0.0, 0.0) == pytest.approx(8.0)
    assert compute_actuator_force(
        {**m_pos, "gear": -3.0}, 3.0, 0.0, 0.0
    ) == pytest.approx(-9.0)
    assert compute_actuator_force(
        {**m_pos, "gear": -3.0}, 6.0, 0.0, 0.0
    ) == pytest.approx(-12.0)
    assert compute_actuator_force({**m_pos, "gear": 0.0}, 6.0, 0.0, 0.0) == 0.0

    # <position>: actuator length = gear * q, vel = gear * qd, then clamp and multiply by gear.
    assert p_pos["gear"] == pytest.approx(2.0)
    # raw = 10 * (1.0 - 2.0 * 0.3) - 2 * (2.0 * 0.2) = 4.0 - 0.8 = 3.2; tau = 2.0 * 3.2 = 6.4.
    assert compute_actuator_force(p_pos, 1.0, 0.3, 0.2) == pytest.approx(6.4)
    # Equilibrium when gear * q == target and qd == 0.
    assert compute_actuator_force(p_pos, 1.0, 0.5, 0.0) == pytest.approx(0.0)
    # Clamping happens before multiplying by gear: raw = 10 * 5 = 50 -> 8 -> tau = 16.0.
    assert compute_actuator_force(p_pos, 5.0, 0.0, 0.0) == pytest.approx(16.0)
    # Negative gear drives q toward target / gear: u=-1, q=0.25 -> raw=-0.5 -> tau=+1.0 (for kp=1).
    p_neg = {**p_pos, "kp": 1.0, "kv": 0.0, "gear": -2.0}
    assert compute_actuator_force(p_neg, -1.0, 0.25, 0.0) == pytest.approx(1.0)
    # Negative gear damping opposes motion: u=0, q=0, qd=0.5 -> raw=2.0 -> tau=-4.0.
    p_neg_damp = {**p_pos, "kp": 10.0, "kv": 2.0, "gear": -2.0}
    assert compute_actuator_force(p_neg_damp, 0.0, 0.0, 0.5) == pytest.approx(-4.0)
    # Zero gear yields zero torque.
    assert compute_actuator_force({**p_pos, "gear": 0.0}, 5.0, 1.0, 2.0) == 0.0

    # SDF <effort> scales by |gear| for motor, position, and velocity alike.
    sdf_root = ET.fromstring(tr.sdf)
    efforts = {
        j.get("name"): float(j.find("axis/limit/effort").text)
        for j in sdf_root.findall("joint")
    }
    assert efforts["j_m"] == pytest.approx(8.0)  # |2.0| * 4.0
    assert efforts["j_p"] == pytest.approx(16.0)  # |2.0| * 8.0
    # |2.0| * 4.0 (s_m) + |-3.0| * 5.0 (s_p) + |2.0| * 3.0 (s_v) = 8 + 15 + 6 = 29.0.
    assert efforts["j_sum"] == pytest.approx(29.0)

    # Non-finite gear, gear*force overflow, and 0.0 * inf must fail explicitly.
    for bad_gear in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="requires finite"):
            compute_actuator_force({**m_pos, "gear": bad_gear}, 1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="non-finite torque"):
        compute_actuator_force({**m_pos, "gear": 1e308}, 2.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="non-finite torque"):
        compute_actuator_force(
            {**p_pos, "kp": 1e308, "kv": 0.0, "gear": 0.0, "forcelimited": False},
            10.0,
            0.0,
            0.0,
        )
    for tag in ("motor", "position"):
        overflow_xml = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<body name="w"><joint name="j" type="hinge" axis="0 0 1"/></body>'
            f'</body></worldbody><actuator><{tag} name="a" joint="j" gear="1e308" '
            'forcerange="-10 10"/></actuator></mujoco>'
        )
        with pytest.raises(ValueError, match="non-finite effort limit"):
            _translate_xml(tmp_path, overflow_xml, actuators=["a"])

    # Asymmetric forcerange with negative gear clamps before multiplying by gear.
    s_p = by_name["s_p"]
    assert compute_actuator_force(s_p, -10.0, 0.0, 0.0) == pytest.approx(6.0)
    assert compute_actuator_force(s_p, 10.0, 0.0, 0.0) == pytest.approx(-15.0)

    # Zero gear with forcelimited="true" emits SDF <effort>0.0</effort>, and
    # gear inherited via <default> applies identically.
    extra_xml = (
        '<mujoco><default><default class="g"><motor gear="2.5"/></default></default>'
        '<worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="w0"><joint name="j0" type="hinge" axis="0 0 1"/></body>'
        '<body name="wd"><joint name="jd" type="hinge" axis="0 0 1"/></body>'
        "</body></worldbody><actuator>"
        '<motor name="m0" joint="j0" gear="0.0" forcerange="-5 5"/>'
        '<motor name="md" class="g" joint="jd" forcerange="-4 4"/>'
        "</actuator></mujoco>"
    )
    extra_tr = _translate_xml(tmp_path, extra_xml, actuators=["m0", "md"])
    extra_efforts = {
        j.get("name"): float(j.find("axis/limit/effort").text)
        for j in ET.fromstring(extra_tr.sdf).findall("joint")
    }
    assert extra_efforts["j0"] == 0.0
    assert extra_efforts["jd"] == pytest.approx(10.0)
    extra_acts = {a["name"]: a for a in extra_tr.actuators}
    assert extra_acts["md"]["gear"] == pytest.approx(2.5)
    assert compute_actuator_force(extra_acts["md"], 2.0, 0.0, 0.0) == pytest.approx(5.0)

    # Summed SDF <effort> overflow across two finite-effort geared actuators must fail.
    sum_overflow_xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 0 1"/></body>'
        "</body></worldbody><actuator>"
        '<motor name="a1" joint="j" gear="1e308" forcerange="-1 1"/>'
        '<position name="a2" joint="j" gear="1e308" forcerange="-1 1"/>'
        "</actuator></mujoco>"
    )
    with pytest.raises(ValueError, match="non-finite summed effort limit"):
        _translate_xml(tmp_path, sum_overflow_xml, actuators=["a1", "a2"])

    # gear * pos overflow on <position> fails under both forcelimited=False and True.
    for forcelimited in (False, True):
        with pytest.raises(ValueError, match="non-finite torque"):
            compute_actuator_force(
                {
                    **p_pos,
                    "kp": 1.0,
                    "kv": 0.0,
                    "gear": 1e308,
                    "forcelimited": forcelimited,
                    "forcerange": [-5.0, 5.0],
                },
                0.0,
                10.0,
                0.0,
            )


def test_frame_sensors_respect_reference_frame(tmp_path):
    xml = """<mujoco model="frame_ref_bot">
  <worldbody>
    <body name="base" pos="0 0 0">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <site name="ref_site" pos="1 0 0" quat="0.7071067811865476 0 0 0.7071067811865476"/>
      <body name="obj_body" pos="0 0 0">
        <joint name="j" type="hinge" axis="0 0 1"/>
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
        <site name="obj_site" pos="0 0.5 0" quat="0.7071067811865476 0 0.7071067811865476 0"/>
      </body>
    </body>
  </worldbody>
  <sensor>
    <framepos name="fp" objtype="site" objname="obj_site" reftype="site" refname="ref_site"/>
    <framequat name="fq" objtype="site" objname="obj_site" reftype="site" refname="ref_site"/>
    <framexaxis name="fx" objtype="site" objname="obj_site" reftype="site" refname="ref_site"/>
    <frameyaxis name="fy" objtype="site" objname="obj_site" reftype="site" refname="ref_site"/>
    <framezaxis name="fz" objtype="site" objname="obj_site" reftype="site" refname="ref_site"/>
    <framelinvel name="fv" objtype="site" objname="obj_site" reftype="site" refname="ref_site"/>
    <frameangvel name="fa" objtype="site" objname="obj_site" reftype="site" refname="ref_site"/>
    <framequat name="fq_body_ref" objtype="site" objname="obj_site" reftype="body" refname="base"/>
    <framequat name="fq_world" objtype="site" objname="obj_site"/>
    <framelinvel name="fv_world" objtype="site" objname="obj_site"/>
    <frameangvel name="fa_world" objtype="site" objname="obj_site"/>
  </sensor>
</mujoco>
"""
    sensor_names = [
        "fp",
        "fq",
        "fx",
        "fy",
        "fz",
        "fv",
        "fa",
        "fq_body_ref",
        "fq_world",
        "fv_world",
        "fa_world",
    ]
    tr = _translate_xml(tmp_path, xml, sensors=sensor_names)
    from livingproof_sim_gazebo.mjcf_to_sdf import quat_conj, quat_mul, quat_rotate

    c45 = math.sqrt(0.5)
    rx90 = (c45, c45, 0.0, 0.0)
    ry90 = (c45, 0.0, c45, 0.0)
    rz90 = (c45, 0.0, 0.0, c45)
    # base rotated Rx(+90 deg) with non-zero linvel=(1, 3, 0), angvel=(0, 0, 2).
    # ref_site local pos=(1, 0, 0), local quat=Rz(+90 deg):
    #   rpos=(1, 0, 0), rquat=Rx(+90) * Rz(+90),
    #   rlinvel=(1, 3, 0) + (0, 0, 2) x (1, 0, 0) = (1, 5, 0), rangvel=(0, 0, 2).
    # obj_site on obj_body at (2, 0, 0), quat=identity, linvel=(0, 1, 0), angvel=(0, 0, 5):
    #   pos=(2, 0.5, 0), quat=Ry(+90),
    #   linvel=(0, 1, 0) + (0, 0, 5) x (0, 0.5, 0) = (-2.5, 1, 0), angvel=(0, 0, 5).
    rquat = quat_mul(rx90, rz90)
    inv_rquat = quat_conj(rquat)
    link_states = {
        "base": {
            "pos": [0.0, 0.0, 0.0],
            "quat": list(rx90),
            "linvel": [1.0, 3.0, 0.0],
            "angvel": [0.0, 0.0, 2.0],
            "linacc": [0.0, 0.0, 0.0],
        },
        "obj_body": {
            "pos": [2.0, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 1.0, 0.0],
            "angvel": [0.0, 0.0, 5.0],
            "linacc": [0.0, 0.0, 0.0],
        },
    }
    out = compute_sensor_values(list(tr.sensors), link_states, (0.0, 0.0, -9.81))
    # rvec = (1, 0.5, 0), cor = (1, 0.5, 0) x (0, 0, 2) = (1, -2, 0)
    # rel_linvel_world = (-2.5, 1, 0) - (1, 5, 0) + (1, -2, 0) = (-2.5, -6, 0)
    # rel_angvel_world = (0, 0, 3)
    rel_q = quat_mul(inv_rquat, ry90)
    assert out["fp"] == pytest.approx(
        list(quat_rotate(inv_rquat, (1.0, 0.5, 0.0))), abs=1e-9
    )
    assert out["fq"] == pytest.approx(list(rel_q), abs=1e-9)
    assert out["fx"] == pytest.approx(
        list(quat_rotate(rel_q, (1.0, 0.0, 0.0))), abs=1e-9
    )
    assert out["fy"] == pytest.approx(
        list(quat_rotate(rel_q, (0.0, 1.0, 0.0))), abs=1e-9
    )
    assert out["fz"] == pytest.approx(
        list(quat_rotate(rel_q, (0.0, 0.0, 1.0))), abs=1e-9
    )
    assert out["fv"] == pytest.approx(
        list(quat_rotate(inv_rquat, (-2.5, -6.0, 0.0))), abs=1e-9
    )
    assert out["fa"] == pytest.approx(
        list(quat_rotate(inv_rquat, (0.0, 0.0, 3.0))), abs=1e-9
    )
    # Non-identity base quat proves reftype="body" is applied.
    assert out["fq_body_ref"] == pytest.approx(
        list(quat_mul(quat_conj(rx90), ry90)), abs=1e-9
    )
    # Without ref, readings stay in world frame.
    assert out["fq_world"] == pytest.approx(list(ry90), abs=1e-9)
    assert out["fv_world"] == pytest.approx([-2.5, 1.0, 0.0], abs=1e-9)
    assert out["fa_world"] == pytest.approx([0.0, 0.0, 5.0], abs=1e-9)

    # Rigidly co-rotating object reads zero framelinvel and frameangvel in ref frame.
    link_states["obj_body"]["linvel"] = [1.0, 7.0, 0.0]
    link_states["obj_body"]["angvel"] = [0.0, 0.0, 2.0]
    rigid_out = compute_sensor_values(list(tr.sensors), link_states, (0.0, 0.0, -9.81))
    assert rigid_out["fv"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert rigid_out["fa"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)

    # Explicit ref=None is treated as world frame.
    no_ref_out = compute_sensor_values(
        [{**tr.sensors[1], "ref": None}], link_states, (0.0, 0.0, -9.81)
    )
    assert no_ref_out["fq"] == pytest.approx(list(ry90), abs=1e-9)


def test_rangefinder_cutoff_validation(tmp_path):
    base = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<site name="rf_site" pos="0 0 0" zaxis="1 0 0"/>'
        "</body></worldbody><sensor>"
        '<rangefinder name="rf" site="rf_site" cutoff="{cutoff}"/>'
        "</sensor></mujoco>"
    )
    for bad in ("nan", "inf", "-inf", "1e309", "abc"):
        with pytest.raises(ValueError, match="sensor 'rf'.*finite cutoff"):
            _translate_xml(tmp_path, base.format(cutoff=bad), sensors=["rf"])

    # Non-positive finite cutoff disables clipping (matching MuJoCo).
    wall = [
        {
            "name": "wall",
            "type": "box",
            "role": "wall",
            "centre": [2.0, 0.0, 0.5],
            "size": [0.2, 2.0, 2.0],
        }
    ]
    for nonpos in ("0", "-0.0", "-1.0"):
        tr = _translate_xml(tmp_path, base.format(cutoff=nonpos), sensors=["rf"])
        assert "cutoff" not in tr.sensors[0]
        readings = compute_sensor_values(
            list(tr.sensors), tr.initial_link_states, (0.0, 0.0, -9.81), wall
        )
        assert readings["rf"] == pytest.approx([1.9], abs=1e-6)

    # Direct compute_sensor_values rejects bool/non-numeric/overflow/non-finite cutoff.
    base_sensor = {
        "name": "rf",
        "type": "rangefinder",
        "link": "base",
        "local_pos": [0.0, 0.0, 0.0],
        "local_quat": [c := math.sqrt(0.5), 0.0, c, 0.0],
    }
    state = {
        "base": {
            "pos": [0.0, 0.0, 0.5],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    for bad_direct in (
        True,
        False,
        math.nan,
        math.inf,
        -math.inf,
        "1.0",
        "abc",
        object(),
        complex(1, 0),
        10**400,
    ):
        with pytest.raises(ValueError, match="sensor 'rf'.*finite numeric cutoff"):
            compute_sensor_values(
                [{**base_sensor, "cutoff": bad_direct}], state, (0.0, 0.0, -9.81), wall
            )
    exact_hit = compute_sensor_values([base_sensor], state, (0.0, 0.0, -9.81), wall)[
        "rf"
    ][0]
    assert exact_hit == pytest.approx(1.9, abs=1e-6)
    for disabled in (0.0, -0.0, -2.0):
        assert compute_sensor_values(
            [{**base_sensor, "cutoff": disabled}], state, (0.0, 0.0, -9.81), wall
        )["rf"] == [exact_hit]
    assert compute_sensor_values(
        [{**base_sensor, "cutoff": exact_hit}], state, (0.0, 0.0, -9.81), wall
    )["rf"] == [exact_hit]
    below_hit = math.nextafter(exact_hit, 0.0)
    assert compute_sensor_values(
        [{**base_sensor, "cutoff": below_hit}],
        state,
        (0.0, 0.0, -9.81),
        wall,
    )["rf"] == [below_hit]
    assert compute_sensor_values(
        [{**base_sensor, "cutoff": 1.0}], state, (0.0, 0.0, -9.81), wall
    )["rf"] == [1.0]
    assert compute_sensor_values(
        [{**base_sensor, "cutoff": 1.0}], state, (0.0, 0.0, -9.81), ()
    )["rf"] == [-1.0]


def test_frame_sensors_world_ref_strict_objtype_duplicates_and_no_aliasing(tmp_path):
    base_body = (
        '<worldbody><body name="base" pos="1 2 0.5"><freejoint/>'
        '<site name="s1" pos="0.2 0 0"/>'
        '<site name="s2" pos="-0.1 0.3 0"/>'
        "</body></worldbody>"
    )
    # body/xbody "world" as reference behaves identically to omitting ref.
    xml_world = (
        f"<mujoco>{base_body}<sensor>"
        '<framepos name="fp_world_body" objtype="site" objname="s1" reftype="body" refname="world"/>'
        '<framequat name="fq_world_xbody" objtype="site" objname="s1" reftype="xbody" refname="world"/>'
        '<framepos name="fp_world_obj" objtype="body" objname="world" reftype="body" refname="base"/>'
        '<framelinvel name="fv_world_obj" objtype="xbody" objname="world"/>'
        '<framepos name="fp_share_a" objtype="site" objname="s1"/>'
        '<framepos name="fp_share_b" objtype="site" objname="s1" reftype="site" refname="s1"/>'
        "</sensor></mujoco>"
    )
    names = [
        "fp_world_body",
        "fq_world_xbody",
        "fp_world_obj",
        "fv_world_obj",
        "fp_share_a",
        "fp_share_b",
    ]
    tr = _translate_xml(tmp_path, xml_world, sensors=names)
    by_name = {s["name"]: s for s in tr.sensors}
    assert "ref" not in by_name["fp_world_body"]
    assert "ref" not in by_name["fq_world_xbody"]
    assert by_name["fp_world_obj"]["link"] is None
    assert by_name["fp_world_obj"]["ref"]["link"] == "base"
    assert by_name["fv_world_obj"]["link"] is None

    # Dict list fields are not aliased across sensors sharing a site or between target and ref.
    assert by_name["fp_share_a"]["local_pos"] is not by_name["fp_share_b"]["local_pos"]
    assert (
        by_name["fp_share_a"]["local_pos"]
        is not by_name["fp_share_b"]["ref"]["local_pos"]
    )
    assert (
        by_name["fp_share_a"]["local_quat"]
        is not by_name["fp_share_b"]["ref"]["local_quat"]
    )

    c45 = math.sqrt(0.5)
    rz90 = [c45, 0.0, 0.0, c45]
    link_states = {
        "base": {
            "pos": [1.0, 2.0, 0.5],
            "quat": rz90,
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    out = compute_sensor_values(list(tr.sensors), link_states, (0.0, 0.0, -9.81))
    assert out["fp_world_body"] == pytest.approx([1.0, 2.2, 0.5], abs=1e-9)
    assert out["fq_world_xbody"] == pytest.approx(rz90, abs=1e-9)
    # World origin expressed in base frame (at (1, 2, 0.5) rotated Rz(+90 deg)):
    #   Rz(-90) * (-1, -2, -0.5) = (-2, 1, -0.5).
    assert out["fp_world_obj"] == pytest.approx([-2.0, 1.0, -0.5], abs=1e-9)
    assert out["fv_world_obj"] == [0.0, 0.0, 0.0]

    # reftype="site" refname="world" is not valid ("world" is a body, not a site).
    bad_site_world = (
        f"<mujoco>{base_body}<sensor>"
        '<framepos name="fp" objtype="site" objname="s1" reftype="site" refname="world"/>'
        "</sensor></mujoco>"
    )
    with pytest.raises(ContractValidationError, match="sensor 'fp'"):
        _translate_xml(tmp_path, bad_site_world, sensors=["fp"])

    # Cross-type site/body attribute fallbacks are rejected.
    for bad_fallback in (
        '<framepos name="fp" objtype="site" body="base"/>',
        '<framepos name="fp" body="base"/>',
        '<framepos name="fp" objtype="body" site="s1"/>',
        '<framepos name="fp" objtype="xbody" site="s1"/>',
    ):
        xml_bad = f"<mujoco>{base_body}<sensor>{bad_fallback}</sensor></mujoco>"
        with pytest.raises(ContractValidationError, match="sensor 'fp'"):
            _translate_xml(tmp_path, xml_bad, sensors=["fp"])

    # Duplicate sensor names fail even if the second fails ref validation or uses another tag.
    for dup_sensors in (
        (
            '<framepos name="dup" objtype="site" objname="s1"/>'
            '<framepos name="dup" objtype="site" objname="s2" refname="base"/>'
        ),
        (
            '<framepos name="dup" objtype="site" objname="s1"/><gyro name="dup" site="s2"/>'
        ),
        (
            '<touch name="dup" site="s1"/><framepos name="dup" objtype="site" objname="s1"/>'
        ),
    ):
        xml_dup = f"<mujoco>{base_body}<sensor>{dup_sensors}</sensor></mujoco>"
        with pytest.raises(ContractValidationError, match="duplicate MJCF sensor name"):
            _translate_xml(tmp_path, xml_dup, sensors=[])


def test_frame_sensors_extreme_value_overflow_fallback():
    c45 = math.sqrt(0.5)
    rz90 = [c45, 0.0, 0.0, c45]
    unit_spec = {
        "local_pos": [0.0, 0.0, 0.0],
        "local_quat": [1.0, 0.0, 0.0, 0.0],
    }
    sensors = [
        {
            "name": "fp",
            "type": "framepos",
            "link": "obj",
            **unit_spec,
            "ref": {"link": "ref", **unit_spec},
        },
        {
            "name": "fv",
            "type": "framelinvel",
            "link": "obj",
            **unit_spec,
            "ref": {"link": "ref", **unit_spec},
        },
        {
            "name": "fa",
            "type": "frameangvel",
            "link": "obj",
            **unit_spec,
            "ref": {"link": "ref", **unit_spec},
        },
    ]

    # Huge separation with zero reference angular velocity must not emit NaN in framelinvel.
    states_zero_ang = {
        "obj": {
            "pos": [1e308, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [1.0, 2.0, 3.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
        "ref": {
            "pos": [-1e308, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
    }
    out = compute_sensor_values(sensors, states_zero_ang, (0.0, 0.0, -9.81))
    assert out["fv"] == [1.0, 2.0, 3.0]
    assert out["fp"] == [math.inf, 0.0, 0.0]

    # Overflowing separation with non-zero rangvel yields exact finite Coriolis term.
    states_cor = {
        "obj": {
            "pos": [1e308, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [1e308, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
        "ref": {
            "pos": [-1e308, 0.0, 0.0],
            "quat": rz90,
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [-1e308, 0.5, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
    }
    out_cor = compute_sensor_values(sensors, states_cor, (0.0, 0.0, -9.81))
    # rvec = (2e308, 0, 0), rangvel = (-1e308, 0.5, 0) => cor = (0, 0, 1e308).
    # Rz(-90) * (0, 0, 1e308) = (0, 0, 1e308); Rz(-90) * (2e308, -0.5, 0) = (-0.5, -inf, 0).
    assert out_cor["fv"] == pytest.approx([0.0, 0.0, 1e308], rel=1e-12)
    assert out_cor["fa"][0] == pytest.approx(-0.5, abs=1e-12)
    assert out_cor["fa"][1] == -math.inf
    assert out_cor["fa"][2] == 0.0

    # Exact cancellation between overflowing lv_diff (+2e308) and cor (-2e308).
    states_cancel = {
        "obj": {
            "pos": [1e308, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 1.5e308],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
        "ref": {
            "pos": [0.0, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, -0.5e308],
            "angvel": [0.0, -2.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
    }
    out_cancel = compute_sensor_values([sensors[1]], states_cancel, (0.0, 0.0, -9.81))
    assert out_cancel["fv"] == [0.0, 0.0, 0.0]

    # Exact rotation when float64 quat_rotate overflows inside t = 2 * cross(u, v)
    # (1.5e308 * sqrt(2) > float max) keeps exact finite components.
    states_rot_ovf = {
        "obj": {
            "pos": [1.5e308, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [1.5e308, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
        "ref": {
            "pos": [0.0, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 1.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
    }
    out_rot = compute_sensor_values(sensors, states_rot_ovf, (0.0, 0.0, -9.81))
    assert out_rot["fp"] == pytest.approx([0.0, -1.5e308, 0.0], rel=1e-12)
    assert out_rot["fa"] == pytest.approx([0.0, -1.5e308, 0.0], rel=1e-12)


def test_frame_sensors_explicit_empty_objname_and_extra_world_dup_cases(tmp_path):
    base_body = (
        '<worldbody><body name="base" pos="1 2 0.5"><freejoint/>'
        '<site name="s1" pos="0.2 0 0"/>'
        "</body></worldbody>"
    )
    # Explicit objname="" must not silently fall back to site=/body=.
    for stype in (
        "framequat",
        "framepos",
        "framexaxis",
        "frameyaxis",
        "framezaxis",
        "framelinvel",
        "frameangvel",
    ):
        for bad_empty in (
            f'<{stype} name="fp" objtype="site" objname="" site="s1"/>',
            f'<{stype} name="fp" objtype="body" objname="" body="base"/>',
            f'<{stype} name="fp" objtype="xbody" objname="" body="base"/>',
        ):
            xml_bad = f"<mujoco>{base_body}<sensor>{bad_empty}</sensor></mujoco>"
            with pytest.raises(ContractValidationError, match="sensor 'fp'"):
                _translate_xml(tmp_path, xml_bad, sensors=["fp"])

    # world obj + world ref, and frame*axis/frameangvel with world obj and body ref.
    xml_extra = (
        f"<mujoco>{base_body}<sensor>"
        '<framepos name="fp_ww" objtype="body" objname="world" reftype="body" refname="world"/>'
        '<framexaxis name="fx_wb" objtype="body" objname="world" reftype="body" refname="base"/>'
        '<frameyaxis name="fy_wb" objtype="body" objname="world" reftype="body" refname="base"/>'
        '<framezaxis name="fz_wb" objtype="body" objname="world" reftype="body" refname="base"/>'
        '<frameangvel name="fa_wb" objtype="xbody" objname="world" reftype="xbody" refname="base"/>'
        "</sensor></mujoco>"
    )
    tr = _translate_xml(
        tmp_path, xml_extra, sensors=["fp_ww", "fx_wb", "fy_wb", "fz_wb", "fa_wb"]
    )
    by_name = {s["name"]: s for s in tr.sensors}
    assert by_name["fp_ww"]["link"] is None
    assert "ref" not in by_name["fp_ww"]

    c45 = math.sqrt(0.5)
    rz90 = [c45, 0.0, 0.0, c45]
    link_states = {
        "base": {
            "pos": [1.0, 2.0, 0.5],
            "quat": rz90,
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 2.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    out = compute_sensor_values(list(tr.sensors), link_states, (0.0, 0.0, -9.81))
    assert out["fp_ww"] == [0.0, 0.0, 0.0]
    assert out["fx_wb"] == pytest.approx([0.0, -1.0, 0.0], abs=1e-9)
    assert out["fy_wb"] == pytest.approx([1.0, 0.0, 0.0], abs=1e-9)
    assert out["fz_wb"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-9)
    assert out["fa_wb"] == pytest.approx([0.0, 0.0, -2.0], abs=1e-9)

    # Duplicate names across separate <sensor> blocks and supported-before-unsupported.
    for dup_xml in (
        (
            f"<mujoco>{base_body}"
            '<sensor><framepos name="dup" objtype="site" objname="s1"/></sensor>'
            '<sensor><gyro name="dup" site="s1"/></sensor></mujoco>'
        ),
        (
            f"<mujoco>{base_body}<sensor>"
            '<framepos name="dup" objtype="site" objname="s1"/>'
            '<touch name="dup" site="s1"/>'
            "</sensor></mujoco>"
        ),
    ):
        with pytest.raises(ContractValidationError, match="duplicate MJCF sensor name"):
            _translate_xml(tmp_path, dup_xml, sensors=[])


def test_frame_state_link_key_offsets_and_sensor_overflow_fallbacks():
    # Missing "link" key must raise KeyError instead of silently using world frame.
    with pytest.raises(KeyError):
        compute_sensor_values(
            [
                {
                    "name": "fp",
                    "type": "framepos",
                    "local_pos": [0.0, 0.0, 0.0],
                    "local_quat": [1.0, 0.0, 0.0, 0.0],
                }
            ],
            {},
            (0.0, 0.0, -9.81),
        )
    with pytest.raises(KeyError):
        compute_sensor_values(
            [
                {
                    "name": "fp",
                    "type": "framepos",
                    "link": None,
                    "local_pos": [0.0, 0.0, 0.0],
                    "local_quat": [1.0, 0.0, 0.0, 0.0],
                    "ref": {
                        "local_pos": [0.0, 0.0, 0.0],
                        "local_quat": [1.0, 0.0, 0.0, 0.0],
                    },
                }
            ],
            {},
            (0.0, 0.0, -9.81),
        )

    # Explicit link=None honors non-identity local_pos/local_quat and allows omitted offsets.
    c45 = math.sqrt(0.5)
    rz90 = [c45, 0.0, 0.0, c45]
    world_out = compute_sensor_values(
        [
            {"name": "fp_min", "type": "framepos", "link": None},
            {
                "name": "fp_off",
                "type": "framepos",
                "link": None,
                "local_pos": [1.0, 2.0, 3.0],
                "local_quat": rz90,
            },
            {
                "name": "fq_off",
                "type": "framequat",
                "link": None,
                "local_pos": [1.0, 2.0, 3.0],
                "local_quat": rz90,
            },
            {
                "name": "fx_off",
                "type": "framexaxis",
                "link": None,
                "local_pos": [1.0, 2.0, 3.0],
                "local_quat": rz90,
            },
        ],
        {},
        (0.0, 0.0, -9.81),
    )
    assert world_out["fp_min"] == [0.0, 0.0, 0.0]
    assert world_out["fp_off"] == [1.0, 2.0, 3.0]
    assert world_out["fq_off"] == pytest.approx(rz90, abs=1e-12)
    assert world_out["fx_off"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)

    # Overflow inside _frame_state (local_pos rotation overflow cancels lpos/coriolis)
    # and in velocimeter, gyro, accelerometer, and rangefinder origin computation.
    id_q = [1.0, 0.0, 0.0, 0.0]
    zero = [0.0, 0.0, 0.0]
    rz90_unnorm = [1.0, 0.0, 0.0, 1.0]
    sensors = [
        {
            "name": "fp_noref",
            "type": "framepos",
            "link": "obj",
            "local_pos": [1.5e308, 0.0, 0.0],
            "local_quat": id_q,
        },
        {
            "name": "fp_ref",
            "type": "framepos",
            "link": "obj",
            "local_pos": [1.5e308, 0.0, 0.0],
            "local_quat": id_q,
            "ref": {
                "link": "ref",
                "local_pos": [1.5e308, 0.0, 0.0],
                "local_quat": id_q,
            },
        },
        {
            "name": "fv_noref",
            "type": "framelinvel",
            "link": "obj",
            "local_pos": [1.5e308, 0.0, 0.0],
            "local_quat": id_q,
        },
        {
            "name": "fv_ref",
            "type": "framelinvel",
            "link": "origin",
            "local_pos": zero,
            "local_quat": id_q,
            "ref": {
                "link": "ref",
                "local_pos": [1.5e308, 0.0, 0.0],
                "local_quat": id_q,
            },
        },
        {
            "name": "rf",
            "type": "rangefinder",
            "link": "obj",
            "local_pos": [1.5e308, 0.0, 0.0],
            "local_quat": id_q,
        },
    ]
    states_site_ovf = {
        "obj": {
            "pos": [0.0, -1.5e308, 0.0],
            "quat": rz90_unnorm,
            "linvel": [1.5e308, 0.0, 0.0],
            "angvel": [0.0, 0.0, 1.0],
            "linacc": zero,
        },
        "ref": {
            "pos": zero,
            "quat": rz90_unnorm,
            "linvel": zero,
            "angvel": [0.0, 0.0, 1.0],
            "linacc": zero,
        },
        "origin": {
            "pos": zero,
            "quat": id_q,
            "linvel": zero,
            "angvel": zero,
            "linacc": zero,
        },
    }
    wall = [
        {
            "name": "wall",
            "shape": "box",
            "centre": [0.0, 0.0, 3.0],
            "size": [2.0, 2.0, 1.0],
            "quat": id_q,
        }
    ]
    ovf_out = compute_sensor_values(sensors, states_site_ovf, (0.0, 0.0, -9.81), wall)
    assert ovf_out["fp_noref"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    # obj site is at (0, 0, 0) and ref site is at (0, 1.5e308, 0):
    #   Rz(-90) * (0, -1.5e308, 0) = (-1.5e308, 0, 0).
    assert ovf_out["fp_ref"] == pytest.approx([-1.5e308, 0.0, 0.0], rel=1e-12)
    assert ovf_out["fv_noref"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert ovf_out["fv_ref"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert ovf_out["rf"] == pytest.approx([2.5], abs=1e-12)

    # IMU sensor overflow fallback (including velocimeter with unrelated non-finite pos).
    imu_sensors = [
        {
            "name": "vel",
            "type": "velocimeter",
            "link": "imu",
            "local_pos": zero,
            "local_quat": id_q,
        },
        {
            "name": "gyr",
            "type": "gyro",
            "link": "imu",
            "local_pos": zero,
            "local_quat": id_q,
        },
        {
            "name": "acc",
            "type": "accelerometer",
            "link": "imu",
            "local_pos": zero,
            "local_quat": id_q,
        },
    ]
    imu_states = {
        "imu": {
            "pos": [math.inf, 0.0, 0.0],
            "quat": rz90_unnorm,
            "linvel": [1.5e308, 0.0, 0.0],
            "angvel": [1.5e308, 0.0, 0.0],
            "linacc": [1.5e308, 0.0, 0.0],
        }
    }
    imu_out = compute_sensor_values(imu_sensors, imu_states, (0.0, 0.0, 0.0))
    assert imu_out["vel"] == pytest.approx([0.0, -1.5e308, 0.0], rel=1e-12)
    assert imu_out["gyr"] == pytest.approx([0.0, -1.5e308, 0.0], rel=1e-12)
    assert imu_out["acc"] == pytest.approx([0.0, -1.5e308, 0.0], rel=1e-12)

    # Accelerometer subtraction overflow (linacc - gravity) overflows to exact signed inf.
    acc_sub = compute_sensor_values(
        [imu_sensors[2]],
        {
            "imu": {
                "pos": zero,
                "quat": id_q,
                "linvel": zero,
                "angvel": zero,
                "linacc": [1e308, 0.0, 0.0],
            }
        },
        (-1e308, 0.0, 0.0),
    )
    assert acc_sub["acc"] == [math.inf, 0.0, 0.0]

    # Non-finite raw input stays on the float64 path without raising OverflowError.
    inf_out = compute_sensor_values(
        [imu_sensors[0], sensors[0]],
        {
            "imu": {
                "pos": zero,
                "quat": id_q,
                "linvel": [math.inf, 0.0, 0.0],
                "angvel": zero,
                "linacc": zero,
            },
            "obj": {
                "pos": [math.inf, 0.0, 0.0],
                "quat": id_q,
                "linvel": zero,
                "angvel": zero,
                "linacc": zero,
            },
        },
        (0.0, 0.0, -9.81),
    )
    assert all(math.isnan(v) for v in inf_out["vel"])
    assert inf_out["fp_noref"] == [math.inf, 0.0, 0.0]


def test_sensor_exact_unnormalized_quat_and_rangefinder_origin_overflow():
    id_q = [1.0, 0.0, 0.0, 0.0]
    zero = [0.0, 0.0, 0.0]
    # q=(3, 4, 0, 0) rotates (0, 1.5e308, 0) exactly to (0, -4.2e307, 1.44e308);
    # float-normalizing q beforehand shifts the y component by ~1.28e292.
    q34 = [3.0, 4.0, 0.0, 0.0]
    q34_inv = [3.0, -4.0, 0.0, 0.0]
    # Site offset in link frame cancels rotated lpos exactly only without prior float norm.
    sensors_q34 = [
        {
            "name": "fp_noref",
            "type": "framepos",
            "link": "obj",
            "local_pos": [0.0, 1.5e308, 0.0],
            "local_quat": id_q,
        },
        {
            "name": "fp_ref",
            "type": "framepos",
            "link": "obj",
            "local_pos": [0.0, 1.5e308, 0.0],
            "local_quat": id_q,
            "ref": {
                "link": "ref",
                "local_pos": [0.0, 1.5e308, 0.0],
                "local_quat": id_q,
            },
        },
        {
            "name": "vel",
            "type": "velocimeter",
            "link": "imu",
            "local_pos": zero,
            "local_quat": q34,
        },
        {
            "name": "gyr",
            "type": "gyro",
            "link": "imu",
            "local_pos": zero,
            "local_quat": q34,
        },
        {
            "name": "acc",
            "type": "accelerometer",
            "link": "imu",
            "local_pos": zero,
            "local_quat": q34,
        },
        {
            "name": "fa_ref",
            "type": "frameangvel",
            "link": "imu",
            "local_pos": zero,
            "local_quat": id_q,
            "ref": {
                "link": "ref_id",
                "local_pos": zero,
                "local_quat": q34,
            },
        },
    ]
    states_q34 = {
        "obj": {
            "pos": [0.0, 4.2e307, -1.44e308],
            "quat": q34,
            "linvel": zero,
            "angvel": zero,
            "linacc": zero,
        },
        "ref": {
            "pos": [0.0, 4.2e307, -1.44e308],
            "quat": q34,
            "linvel": zero,
            "angvel": [0.0, 0.0, 0.0],
            "linacc": zero,
        },
        "ref_id": {
            "pos": zero,
            "quat": id_q,
            "linvel": zero,
            "angvel": zero,
            "linacc": zero,
        },
        "imu": {
            "pos": zero,
            "quat": id_q,
            "linvel": [0.0, -4.2e307, 1.44e308],
            "angvel": [0.0, -4.2e307, 1.44e308],
            "linacc": [0.0, -4.2e307, 1.44e308],
        },
    }
    q34_out = compute_sensor_values(sensors_q34, states_q34, (0.0, 0.0, 0.0))
    # Exact R(q34) * (0, 1.5e308, 0) = (0, -4.2e307, 1.44e308), so the residual
    # comes purely from float64 representation of -4.2e307 / 1.44e308, not ~1.28e292.
    assert abs(q34_out["fp_noref"][1]) < 2e291
    assert abs(q34_out["fp_noref"][2]) < 2e291
    assert q34_out["fp_ref"] == [0.0, 0.0, 0.0]
    assert q34_out["vel"][0] == 0.0
    assert q34_out["vel"][1] == pytest.approx(1.5e308, rel=1e-15)
    assert abs(q34_out["vel"][2]) < 2e292
    assert q34_out["gyr"][1] == pytest.approx(1.5e308, rel=1e-15)
    assert abs(q34_out["gyr"][2]) < 2e292
    assert q34_out["acc"][1] == pytest.approx(1.5e308, rel=1e-15)
    assert abs(q34_out["acc"][2]) < 2e292
    assert q34_out["fa_ref"][1] == pytest.approx(1.5e308, rel=1e-15)
    assert abs(q34_out["fa_ref"][2]) < 2e292

    # Zero link/local quaternions act as identity on overflow fallback.
    zero_q_out = compute_sensor_values(
        [
            {
                "name": "vel_zq",
                "type": "velocimeter",
                "link": "z",
                "local_pos": [1.5e308, 0.0, 0.0],
                "local_quat": [0.0, 0.0, 0.0, 0.0],
            },
            {
                "name": "fp_zq",
                "type": "framepos",
                "link": "z",
                "local_pos": [1.5e308, 0.0, 0.0],
                "local_quat": id_q,
            },
        ],
        {
            "z": {
                "pos": [-1.5e308, 0.0, 0.0],
                "quat": [0.0, 0.0, 0.0, 0.0],
                "linvel": [1.5e308, 0.0, 0.0],
                "angvel": [0.0, 0.0, 1.0],
                "linacc": zero,
            }
        },
        zero,
    )
    assert zero_q_out["fp_zq"] == [0.0, 0.0, 0.0]
    assert zero_q_out["vel_zq"] == [1.5e308, 1.5e308, 0.0]

    # Exact framelinvel with ref: non-zero Coriolis term with unnormalized q34.
    fv_q34_out = compute_sensor_values(
        [
            {
                "name": "fv_ref",
                "type": "framelinvel",
                "link": "obj",
                "local_pos": [0.0, 1.5e308, 0.0],
                "local_quat": q34_inv,
                "ref": {
                    "link": "ref",
                    "local_pos": [0.0, 0.0, 0.0],
                    "local_quat": id_q,
                },
            }
        ],
        {
            "obj": {
                "pos": [0.0, 4.2e307, -1.44e308],
                "quat": q34,
                "linvel": zero,
                "angvel": zero,
                "linacc": zero,
            },
            "ref": {
                "pos": zero,
                "quat": q34,
                "linvel": zero,
                "angvel": [1.0, 0.0, 0.0],
                "linacc": zero,
            },
        },
        zero,
    )
    assert fv_q34_out["fv_ref"] == pytest.approx(
        [0.0, -1.596672247627776e291, -1.1975041857208318e291],
        rel=1e-12,
        abs=1e-12,
    )

    # rangefinder origin overflowing sys.float_info.max (1e308 + 1e308 = 2e308)
    # pointing along -x toward a box at x = 1.7e308 (half-width 1.0 -> exact ~3e307).
    ry_neg90 = [1.0, 0.0, -1.0, 0.0]
    ry_pos90 = [1.0, 0.0, 1.0, 0.0]
    rf_states = {
        "rf_link": {
            "pos": [1.0e308, 0.0, 0.0],
            "quat": id_q,
            "linvel": zero,
            "angvel": zero,
            "linacc": zero,
        }
    }
    rf_box = [
        {
            "name": "far_box",
            "shape": "box",
            "centre": [1.7e308, 0.0, 0.0],
            "size": [2.0, 2.0, 2.0],
            "quat": id_q,
        }
    ]
    rf_sensors = [
        {
            "name": "rf_hit",
            "type": "rangefinder",
            "link": "rf_link",
            "local_pos": [1.0e308, 0.0, 0.0],
            "local_quat": ry_neg90,
        },
        {
            "name": "rf_cut",
            "type": "rangefinder",
            "link": "rf_link",
            "local_pos": [1.0e308, 0.0, 0.0],
            "local_quat": ry_neg90,
            "cutoff": 5.0,
        },
        {
            "name": "rf_zero_cut",
            "type": "rangefinder",
            "link": "rf_link",
            "local_pos": [1.0e308, 0.0, 0.0],
            "local_quat": ry_neg90,
            "cutoff": 0.0,
        },
        {
            "name": "rf_miss",
            "type": "rangefinder",
            "link": "rf_link",
            "local_pos": [1.0e308, 0.0, 0.0],
            "local_quat": ry_pos90,
        },
    ]
    rf_out = compute_sensor_values(rf_sensors, rf_states, zero, rf_box)
    assert rf_out["rf_hit"] == pytest.approx([3.0e307], rel=1e-12)
    assert rf_out["rf_cut"] == [5.0]
    assert rf_out["rf_zero_cut"] == pytest.approx([3.0e307], rel=1e-12)
    assert rf_out["rf_miss"] == [-1.0]

    # Hit distance > sys.float_info.max: clamped to cutoff when cutoff > 0, else -1.0.
    near_origin_box = [
        {
            "name": "origin_box",
            "shape": "box",
            "centre": [0.0, 0.0, 0.0],
            "size": [2.0, 2.0, 2.0],
            "quat": id_q,
        }
    ]
    rf_huge_out = compute_sensor_values(
        rf_sensors[:3], rf_states, zero, near_origin_box
    )
    assert rf_huge_out["rf_hit"] == [-1.0]
    assert rf_huge_out["rf_cut"] == [5.0]
    assert rf_huge_out["rf_zero_cut"] == [-1.0]

    # Finite origin whose hit distance overflows float64 (e.g. 1e308 -> -1e308)
    # matches overflowing-origin behavior: clamp to cutoff when cutoff > 0, else -1.0.
    neg_z_quat = [0.0, 1.0, 0.0, 0.0]  # 180 deg around x -> +z becomes -z
    fin_states = {
        "rf_link": {
            "pos": [0.0, 0.0, 1.0e308],
            "quat": id_q,
            "linvel": zero,
            "angvel": zero,
            "linacc": zero,
        }
    }
    fin_far_ramp = [
        {
            "name": "far_ramp",
            "type": "box",
            "role": "ramp",
            "centre": [0.0, 0.0, -1.0e308],
            "size": [10.0, 10.0, 10.0],
            "axis": "x",
            "pitch_deg": 10.0,
        }
    ]
    fin_sensors = [
        {
            "name": "rf_fin_cut",
            "type": "rangefinder",
            "link": "rf_link",
            "local_pos": zero,
            "local_quat": neg_z_quat,
            "cutoff": 5.0,
        },
        {
            "name": "rf_fin_zero_cut",
            "type": "rangefinder",
            "link": "rf_link",
            "local_pos": zero,
            "local_quat": neg_z_quat,
            "cutoff": 0.0,
        },
        {
            "name": "rf_fin_no_cut",
            "type": "rangefinder",
            "link": "rf_link",
            "local_pos": zero,
            "local_quat": neg_z_quat,
        },
        {
            "name": "rf_fin_miss",
            "type": "rangefinder",
            "link": "rf_link",
            "local_pos": zero,
            "local_quat": id_q,
            "cutoff": 5.0,
        },
    ]
    fin_out = compute_sensor_values(fin_sensors, fin_states, zero, fin_far_ramp)
    assert fin_out["rf_fin_cut"] == [5.0]
    assert fin_out["rf_fin_zero_cut"] == [-1.0]
    assert fin_out["rf_fin_no_cut"] == [-1.0]
    assert fin_out["rf_fin_miss"] == [-1.0]

    # Nearer finite hit still wins over an overflowing far box.
    near_z = 0.99e308
    near_and_far = [
        *fin_far_ramp,
        {
            "name": "near_wall",
            "type": "box",
            "role": "wall",
            "centre": [0.0, 0.0, near_z],
            "size": [10.0, 10.0, 10.0],
        },
    ]
    near_sensor = [{**fin_sensors[0], "cutoff": 1.0e307}]
    fin_near_out = compute_sensor_values(near_sensor, fin_states, zero, near_and_far)
    assert fin_near_out["rf_fin_cut"] == pytest.approx([1.0e308 - near_z], rel=1e-12)

    # Diagonal finite axis deltas (each < float_max, Euclidean distance > float_max).
    # Quaternion rotating (0, 0, 1) to (-1, -1, -1) / sqrt(3).
    cos_half = math.sqrt((1.0 - 1.0 / math.sqrt(3.0)) / 2.0)
    sin_half = math.sqrt((1.0 + 1.0 / math.sqrt(3.0)) / 2.0)
    diag_q = [
        cos_half,
        sin_half / math.sqrt(2.0),
        -sin_half / math.sqrt(2.0),
        0.0,
    ]
    diag_states = {
        "rf_link": {
            "pos": [1.0e308, 1.0e308, 1.0e308],
            "quat": id_q,
            "linvel": zero,
            "angvel": zero,
            "linacc": zero,
        }
    }
    diag_box = [
        {
            "name": "diag_wall",
            "type": "box",
            "role": "wall",
            "centre": [-0.5e308, -0.5e308, -0.5e308],
            "size": [1.0e307, 1.0e307, 1.0e307],
        }
    ]
    diag_out = compute_sensor_values(
        [
            {
                "name": "rf_diag",
                "type": "rangefinder",
                "link": "rf_link",
                "local_pos": zero,
                "local_quat": diag_q,
                "cutoff": 5.0,
            }
        ],
        diag_states,
        zero,
        diag_box,
    )
    assert diag_out["rf_diag"] == [5.0]

    # Invalid cutoff still raises ValueError even on overflow fallback.
    with pytest.raises(ValueError, match="cutoff"):
        compute_sensor_values(
            [
                {
                    "name": "rf_bad",
                    "type": "rangefinder",
                    "link": "rf_link",
                    "local_pos": [1.0e308, 0.0, 0.0],
                    "local_quat": ry_neg90,
                    "cutoff": True,
                }
            ],
            rf_states,
            zero,
            rf_box,
        )


def test_compute_sensor_values_finite_pos_precision_loss():
    from unittest.mock import patch

    import livingproof_sim_gazebo._robot_worker as worker_mod

    id_q = [1.0, 0.0, 0.0, 0.0]
    zero = [0.0, 0.0, 0.0]
    # In float64, 1e20 + 1.0 collapses to 1e20 while remaining finite.
    sensors = [
        {
            "name": "rf_miss",
            "type": "rangefinder",
            "link": "l",
            "local_pos": [1.0, 0.0, 0.0],
            "local_quat": id_q,
            "cutoff": 20.0,
        },
        {
            "name": "rf_hit",
            "type": "rangefinder",
            "link": "l",
            "local_pos": [1.0, 0.0, 0.0],
            "local_quat": id_q,
            "cutoff": 20.0,
        },
        {
            "name": "fp_ref",
            "type": "framepos",
            "link": "l",
            "local_pos": [1.0, 0.0, 0.0],
            "local_quat": id_q,
            "ref": {"link": "r", "local_pos": zero, "local_quat": id_q},
        },
        {
            "name": "fv_ref",
            "type": "framelinvel",
            "link": "l",
            "local_pos": [1.0, 0.0, 0.0],
            "local_quat": id_q,
            "ref": {"link": "r", "local_pos": zero, "local_quat": id_q},
        },
    ]
    states = {
        "l": {
            "pos": [1e20, 0.0, 0.0],
            "quat": id_q,
            "linvel": zero,
            "angvel": zero,
            "linacc": zero,
        },
        "r": {
            "pos": [1e20, 0.0, 0.0],
            "quat": id_q,
            "linvel": zero,
            "angvel": [0.0, 0.0, 1.0],
            "linacc": zero,
        },
    }
    narrow_obs = [
        {
            "name": "obs",
            "type": "box",
            "role": "obstacle",
            "centre": [1e20, 0.0, 10.0],
            "size": [0.5, 0.5, 1.0],
        }
    ]
    out_miss = compute_sensor_values(sensors, states, (0.0, 0.0, -9.81), narrow_obs)
    assert out_miss["rf_miss"] == [-1.0]
    assert out_miss["fp_ref"] == [1.0, 0.0, 0.0]
    assert out_miss["fv_ref"] == [0.0, -1.0, 0.0]

    wide_obs = [
        {
            "name": "wide",
            "type": "box",
            "role": "obstacle",
            "centre": [1e20, 0.0, 10.0],
            "size": [3.0, 0.5, 1.0],
        }
    ]
    out_hit = compute_sensor_values(
        [sensors[1], {**sensors[1], "name": "rf_cut", "cutoff": 5.0}],
        states,
        (0.0, 0.0, -9.81),
        wide_obs,
    )
    assert out_hit["rf_hit"] == [9.5]
    assert out_hit["rf_cut"] == [5.0]

    # Zero local_pos at large finite lpos keeps the fast path without exact fallback.
    zero_off_sensor = [{**sensors[0], "local_pos": zero}]
    with patch.object(
        worker_mod,
        "_eval_exact_rangefinder",
        side_effect=AssertionError("unexpected exact fallback"),
    ):
        assert compute_sensor_values(
            zero_off_sensor, states, (0.0, 0.0, -9.81), narrow_obs
        ) == {"rf_miss": [9.5]}


def test_joint_limited_and_autolimits_parity(tmp_path):
    def _tr(xml: str, actuators: list[str] | None = None):
        p = tmp_path / "joint_limits.xml"
        p.write_text(xml, encoding="utf-8")
        return translate_robot(
            {
                "format": "mjcf",
                "path": str(p),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "base_body": "base",
                "keyframe": None,
                "actuators": actuators or [],
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )

    def _sdf_limits(sdf: str) -> dict[str, tuple[float, float]]:
        root = ET.fromstring(sdf)
        out: dict[str, tuple[float, float]] = {}
        for joint in root.findall(".//joint"):
            lim = joint.find("./axis/limit")
            if lim is None:
                continue
            lo = float(lim.findtext("lower"))
            hi = float(lim.findtext("upper"))
            out[joint.attrib["name"]] = (lo, hi)
        return out

    # Default autolimits="true": range enables limits unless limited="false".
    auto_on_xml = (
        '<mujoco><compiler angle="radian"/><default>'
        '<default class="def_unlim"><joint limited="false" range="-1 1"/></default>'
        '<default class="def_lim"><joint limited="true"/></default>'
        '</default><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="b1"><joint name="j_ranged" type="hinge" axis="0 1 0" range="-0.5 0.5"/></body>'
        '<body name="b2"><joint name="j_auto" type="hinge" axis="0 1 0" limited="auto" range="-0.5 0.5"/></body>'
        '<body name="b3"><joint name="j_false" type="hinge" axis="0 1 0" limited="false" range="-0.5 0.5"/></body>'
        '<body name="b4"><joint name="j_norng" type="hinge" axis="0 1 0"/></body>'
        '<body name="b5"><joint name="j_def_false" class="def_unlim" type="hinge" axis="0 1 0"/></body>'
        '<body name="b6"><joint name="j_def_ovr_true" class="def_unlim" type="hinge" axis="0 1 0" limited="true"/></body>'
        '<body name="b7"><joint name="j_def_ovr_false" class="def_lim" type="hinge" axis="0 1 0" limited="false"/></body>'
        '<body name="b8"><joint name="j_slide_false" type="slide" axis="1 0 0" limited="false" range="-2 2"/></body>'
        "</body></worldbody><actuator>"
        '<position name="p_inh" joint="j_false" kp="10" inheritrange="0.5"/>'
        "</actuator></mujoco>"
    )
    tr_on = _tr(auto_on_xml, ["p_inh"])
    meta_on = {j["name"]: j for j in tr_on.joints}
    lim_on = _sdf_limits(tr_on.sdf)

    assert meta_on["j_ranged"]["limited"] is True
    assert lim_on["j_ranged"] == pytest.approx((-0.5, 0.5))
    assert meta_on["j_auto"]["limited"] is True
    assert lim_on["j_auto"] == pytest.approx((-0.5, 0.5))
    assert meta_on["j_false"]["limited"] is False
    assert meta_on["j_false"]["has_range"] is True
    assert meta_on["j_false"]["range"] == pytest.approx([-0.5, 0.5])
    assert lim_on["j_false"] == pytest.approx((-1e6, 1e6))
    # Existing inheritrange behavior preserves the declared joint range rather than [-1e6, 1e6].
    assert tr_on.actuators[0]["ctrllimited"] is True
    assert tr_on.actuators[0]["ctrlrange"] == pytest.approx([-0.25, 0.25])
    assert meta_on["j_norng"]["limited"] is False
    assert lim_on["j_norng"] == pytest.approx((-1e6, 1e6))
    assert meta_on["j_def_false"]["limited"] is False
    assert lim_on["j_def_false"] == pytest.approx((-1e6, 1e6))
    assert meta_on["j_def_ovr_true"]["limited"] is True
    assert lim_on["j_def_ovr_true"] == pytest.approx((-1.0, 1.0))
    assert meta_on["j_def_ovr_false"]["limited"] is False
    assert lim_on["j_def_ovr_false"] == pytest.approx((-1e6, 1e6))
    assert meta_on["j_slide_false"]["limited"] is False
    assert lim_on["j_slide_false"] == pytest.approx((-1e6, 1e6))

    # autolimits="false": only explicit limited="true" enables SDF limits.
    auto_off_xml = (
        '<mujoco><compiler angle="degree" autolimits="false"/><worldbody>'
        '<body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="b1"><joint name="j_omitted" type="hinge" axis="0 1 0" range="-90 90"/></body>'
        '<body name="b2"><joint name="j_auto" type="hinge" axis="0 1 0" limited="auto" range="-90 90"/></body>'
        '<body name="b3"><joint name="j_true" type="hinge" axis="0 1 0" limited="true" range="-90 90"/></body>'
        '<body name="b4"><joint name="j_false" type="hinge" axis="0 1 0" limited="false"/></body>'
        "</body></worldbody></mujoco>"
    )
    tr_off = _tr(auto_off_xml)
    meta_off = {j["name"]: j for j in tr_off.joints}
    lim_off = _sdf_limits(tr_off.sdf)

    assert meta_off["j_omitted"]["limited"] is False
    assert meta_off["j_omitted"]["range"] == pytest.approx([-math.pi / 2, math.pi / 2])
    assert lim_off["j_omitted"] == pytest.approx((-1e6, 1e6))
    assert meta_off["j_auto"]["limited"] is False
    assert lim_off["j_auto"] == pytest.approx((-1e6, 1e6))
    assert meta_off["j_true"]["limited"] is True
    assert lim_off["j_true"] == pytest.approx((-math.pi / 2, math.pi / 2))
    assert meta_off["j_false"]["limited"] is False
    assert lim_off["j_false"] == pytest.approx((-1e6, 1e6))

    # Case/whitespace tolerance on limited attribute.
    ws_xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="b1"><joint name="j_ws_false" type="hinge" axis="0 1 0" limited=" FALSE " range="-1 1"/></body>'
        '<body name="b2"><joint name="j_ws_auto" type="hinge" axis="0 1 0" limited=" Auto " range="-1 1"/></body>'
        "</body></worldbody></mujoco>"
    )
    tr_ws = _tr(ws_xml)
    meta_ws = {j["name"]: j for j in tr_ws.joints}
    assert meta_ws["j_ws_false"]["limited"] is False
    assert meta_ws["j_ws_auto"]["limited"] is True

    # Validation errors: limited="true" without range, invalid limited value, and bad range even when unlimited.
    for attrs, pat in (
        ('limited="true"', "limited='true' without range"),
        ('limited="" range="-1 1"', "limited must be 'true', 'false', or 'auto'"),
        ('limited="   " range="-1 1"', "limited must be 'true', 'false', or 'auto'"),
        ('limited="yes" range="-1 1"', "limited must be 'true', 'false', or 'auto'"),
        ('limited="0" range="-1 1"', "limited must be 'true', 'false', or 'auto'"),
        ('limited="false" range=""', "expected 2 numbers, got 0"),
        ('limited="false" range="2 -2"', "requires finite range lo <= hi"),
        ('limited="false" range="nan 1"', "requires finite range lo <= hi"),
    ):
        bad_xml = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
            f'<body name="b"><joint name="j" type="hinge" axis="0 1 0" {attrs}/></body>'
            "</body></worldbody></mujoco>"
        )
        with pytest.raises(ValueError, match=pat):
            _tr(bad_xml)

    # Inherited limited="true" without range fails; providing range on child succeeds.
    inh_err_xml = (
        '<mujoco><default><joint limited="true"/></default>'
        '<worldbody><body name="base" pos="0 0 0.1">'
        '<joint name="floating_base_joint" type="free" limited="false"/>'
        '<body name="b"><joint name="j" type="hinge" axis="0 1 0"/></body>'
        "</body></worldbody></mujoco>"
    )
    with pytest.raises(ValueError, match="limited='true' without range"):
        _tr(inh_err_xml)

    # Root default limited="true", free joint bypass, childclass propagation, re-declared default,
    # degree-mode slide joints, multiple compiler tags overriding autolimits, and lo == hi.
    edge_xml = (
        '<mujoco><compiler angle="degree" autolimits="true"/>'
        '<compiler autolimits="false"/>'
        "<default>"
        '<default class="cls_unlim"><joint limited="false" range="-2 2"/></default>'
        '<default class="cls_lim"><joint limited="true"/></default>'
        "</default>"
        '<default class="cls_unlim"><joint damping="0.1"/></default>'
        '<worldbody><body name="base" pos="0 0 0.1" childclass="cls_unlim">'
        '<joint name="floating_base_joint" type="free" limited="false"/>'
        '<body name="b1"><joint name="j_childclass" type="hinge" axis="0 1 0"/></body>'
        '<body name="b2"><joint name="j_child_true" type="hinge" axis="0 1 0" limited="true"/></body>'
        '<body name="b3"><joint name="j_inh_lim" class="cls_lim" type="hinge" axis="0 1 0" range="-30 30"/></body>'
        '<body name="b4"><joint name="j_slide_true" type="slide" axis="1 0 0" limited="true" range="-2 2"/></body>'
        '<body name="b5"><joint name="j_slide_auto" type="slide" axis="1 0 0" range="-2 2"/></body>'
        '<body name="b6"><joint name="j_eq" type="hinge" axis="0 1 0" limited="true" range="0 0"/></body>'
        "</body></worldbody></mujoco>"
    )
    tr_edge = _tr(edge_xml)
    meta_edge = {j["name"]: j for j in tr_edge.joints}
    lim_edge = _sdf_limits(tr_edge.sdf)
    assert meta_edge["j_childclass"]["limited"] is False
    assert lim_edge["j_childclass"] == pytest.approx((-1e6, 1e6))
    assert meta_edge["j_child_true"]["limited"] is True
    assert lim_edge["j_child_true"] == pytest.approx(
        (-math.radians(2.0), math.radians(2.0))
    )
    assert meta_edge["j_inh_lim"]["limited"] is True
    assert lim_edge["j_inh_lim"] == pytest.approx((-math.pi / 6.0, math.pi / 6.0))
    assert meta_edge["j_slide_true"]["limited"] is True
    assert meta_edge["j_slide_true"]["range"] == pytest.approx([-2.0, 2.0])
    assert lim_edge["j_slide_true"] == pytest.approx((-2.0, 2.0))
    assert meta_edge["j_slide_auto"]["limited"] is False
    assert meta_edge["j_slide_auto"]["range"] == pytest.approx([-2.0, 2.0])
    assert lim_edge["j_slide_auto"] == pytest.approx((-1e6, 1e6))
    assert meta_edge["j_eq"]["limited"] is True
    assert lim_edge["j_eq"] == pytest.approx((0.0, 0.0))

    # Root <default><joint limited="true"/></default> does not break <joint type="free" limited="false"/>.
    free_ok_xml = (
        '<mujoco><default><joint limited="true"/></default>'
        '<worldbody><body name="base" pos="0 0 0.1">'
        '<joint name="floating_base_joint" type="free" limited="false"/>'
        '<body name="b"><joint name="j" type="hinge" axis="0 1 0" range="-1 1"/></body>'
        "</body></worldbody></mujoco>"
    )
    tr_free = _tr(free_ok_xml)
    assert [j["name"] for j in tr_free.joints] == ["j"]
    assert tr_free.joints[0]["limited"] is True


def test_redeclared_default_nested_child_and_duplicate_keyframe_names(tmp_path):
    def _tr(
        xml: str, *, keyframe: str | None = None, actuators: list[str] | None = None
    ):
        xml_path = tmp_path / "defaults_kf.xml"
        xml_path.write_text(xml, encoding="utf-8")
        return translate_robot(
            {
                "format": "mjcf",
                "path": str(xml_path),
                "sha256": hashlib.sha256(xml_path.read_bytes()).hexdigest(),
                "base_body": "base",
                "keyframe": keyframe,
                "actuators": actuators or [],
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )

    # Re-declaring <default class="outer"> propagates its merged attributes (not just
    # the second block's attributes or an enclosing parent's attributes) to newly
    # nested child classes.
    redecl_xml = (
        '<mujoco><compiler angle="radian"/>'
        "<default>"
        '<default class="outer">'
        '<joint damping="1.5"/>'
        '<position inheritrange="0.5"/>'
        "</default>"
        "</default>"
        "<default>"
        '<default class="parent">'
        '<position ctrlrange="-1 1" kp="99"/>'
        '<default class="outer">'
        '<joint frictionloss="0.5"/>'
        '<position kv="2"/>'
        '<default class="inner">'
        '<joint range="-0.5 0.5"/>'
        '<position kp="10"/>'
        "</default>"
        "</default>"
        "</default>"
        "</default>"
        '<worldbody><body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="b1"><joint name="j_out" class="outer" type="hinge" axis="0 1 0" range="-1 1"/></body>'
        '<body name="b2"><joint name="j_in" class="inner" type="hinge" axis="0 1 0"/></body>'
        "</body></worldbody>"
        '<actuator><position name="p_in" class="inner" joint="j_in"/></actuator>'
        "</mujoco>"
    )
    tr = _tr(redecl_xml, actuators=["p_in"])
    joint_xml = ET.fromstring(tr.sdf)
    dyn_by_joint = {}
    for j_el in joint_xml.findall(".//joint"):
        dyn = j_el.find("axis/dynamics")
        if dyn is not None:
            dyn_by_joint[j_el.attrib["name"]] = (
                float(dyn.findtext("damping")),
                float(dyn.findtext("friction")),
            )
    assert dyn_by_joint["j_out"] == pytest.approx((1.5, 0.5))
    assert dyn_by_joint["j_in"] == pytest.approx((1.5, 0.5))
    act = tr.actuators[0]
    assert act["kp"] == pytest.approx(10.0)
    assert act["kv"] == pytest.approx(2.0)
    assert act["ctrlrange"] == pytest.approx([-0.25, 0.25])

    # Duplicate keyframe names across separate or identical <keyframe> blocks fail
    # validation instead of silently selecting the last match.
    kf_base = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.2"><freejoint/>'
        '<body name="a"><joint name="j" type="hinge" axis="0 1 0"/></body>'
        '</body></worldbody><actuator><position name="p" joint="j" kp="10"/></actuator>'
    )
    for kf_xml, target in (
        (
            '<keyframe><key name="k" qpos="0 0 0.2 1 0 0 0 0.1" ctrl="1.0"/></keyframe>'
            + '<keyframe><key name="k" qpos="0 0 0.2 1 0 0 0 0.9" ctrl="9.0"/></keyframe>',
            "k",
        ),
        (
            "<keyframe>"
            + '<key name="k" qpos="0 0 0.2 1 0 0 0 0.1" ctrl="1.0"/>'
            + '<key name="k" qpos="0 0 0.2 1 0 0 0 0.9" ctrl="9.0"/>'
            + "</keyframe>",
            "k",
        ),
        (
            '<keyframe><key name="home" qpos="0 0 0.2 1 0 0 0 0.1" ctrl="1.0"/></keyframe>'
            + '<keyframe><key name="other" qpos="0 0 0.2 1 0 0 0 0.2" ctrl="2.0"/>'
            + '<key name="other" qpos="0 0 0.2 1 0 0 0 0.3" ctrl="3.0"/></keyframe>',
            "home",
        ),
        (
            '<keyframe><key name="" qpos="0 0 0.2 1 0 0 0 0.1" ctrl="1.0"/></keyframe>'
            + '<keyframe><key name="" qpos="0 0 0.2 1 0 0 0 0.9" ctrl="9.0"/></keyframe>',
            "",
        ),
    ):
        with pytest.raises(
            ContractValidationError, match="duplicate MJCF keyframe name"
        ):
            _tr(kf_base + kf_xml + "</mujoco>", keyframe=target, actuators=["p"])

    # Unnamed <key> elements do not collide when selecting a named keyframe.
    unnamed_ok = _tr(
        kf_base
        + '<keyframe><key qpos="0 0 0.2 1 0 0 0 0.1"/>'
        + '<key qpos="0 0 0.2 1 0 0 0 0.2"/>'
        + '<key name="home" qpos="0 0 0.2 1 0 0 0 0.4" ctrl="2.5"/></keyframe></mujoco>',
        keyframe="home",
        actuators=["p"],
    )
    assert unnamed_ok.initial_joint_positions == {"j": pytest.approx(0.4)}
    assert unnamed_ok.initial_actuator_targets == {"p": pytest.approx(2.5)}


def test_translate_robot_normalizes_start_pose_yaw(tmp_path):
    xml = (
        "<mujoco><worldbody>"
        '<body name="base" pos="0 0 0.2"><freejoint/>'
        '<geom type="sphere" size="0.05" mass="1"/>'
        "</body></worldbody></mujoco>"
    )
    path = tmp_path / "robot.xml"
    path.write_text(xml, encoding="utf-8")
    model = {
        "format": "mjcf",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "base_body": "base",
        "keyframe": None,
        "actuators": [],
        "sensors": [],
        "control_dt_s": 0.02,
    }
    spec_450 = translate_robot(model, start_pose=(0.0, 0.0, 450.0))
    spec_90 = translate_robot(model, start_pose=(0.0, 0.0, 90.0))
    spec_huge = translate_robot(model, start_pose=(0.0, 0.0, 1e308))
    spec_expected_huge = translate_robot(
        model, start_pose=(0.0, 0.0, math.remainder(1e308, 360.0))
    )
    assert spec_450.initial_link_states["base"]["quat"] == pytest.approx(
        spec_90.initial_link_states["base"]["quat"], abs=1e-12
    )
    assert spec_huge.initial_link_states["base"]["quat"] == pytest.approx(
        spec_expected_huge.initial_link_states["base"]["quat"], abs=1e-12
    )
    spec_sub = translate_robot(model, start_pose=(0.0, 0.0, -5e-324))
    qz = spec_sub.initial_link_states["base"]["quat"][3]
    assert qz == 0.0 and math.copysign(1.0, qz) == 1.0


def test_fromto_midpoint_avoids_overflow_on_huge_finite_endpoints(tmp_path):
    xml = (
        "<mujoco><worldbody>"
        '<body name="base" pos="0 0 0"><freejoint/>'
        '<geom name="c" type="capsule" fromto="1e308 0 0 1e308 0 1" size="0.1" mass="1"/>'
        '<geom name="s1" type="capsule" fromto="5e-324 0 0 1e-323 0 1" size="0.1" mass="1"/>'
        '<geom name="s2" type="capsule" fromto="1e-323 0 0 5e-324 0 1" size="0.1" mass="1"/>'
        '<geom name="nz" type="capsule" fromto="-0.0 0 0 -0.0 0 1" size="0.1" mass="1"/>'
        "</body></worldbody></mujoco>"
    )
    path = tmp_path / "robot.xml"
    path.write_text(xml, encoding="utf-8")
    model = {
        "format": "mjcf",
        "path": str(path),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "base_body": "base",
        "keyframe": None,
        "actuators": [],
        "sensors": [],
        "control_dt_s": 0.02,
    }
    spec = translate_robot(model)
    by_name = {c["name"]: c["local_pos"] for c in spec.colliders}
    assert by_name["c"] == [1e308, 0.0, 0.5]
    assert by_name["s1"] == [1e-323, 0.0, 0.5]
    assert by_name["s2"] == [1e-323, 0.0, 0.5]
    assert by_name["nz"][0] == 0.0 and math.copysign(1.0, by_name["nz"][0]) == -1.0


def test_quat_rotate_avoids_premature_underflow():
    from livingproof_sim_gazebo.mjcf_to_sdf import quat_rotate

    assert quat_rotate((1.0, 2.0**-53, 0.0, 0.0), (0.0, 0.0, 2.0**-1022)) == (
        0.0,
        -5e-324,
        2.0**-1022,
    )
    # Large finite vectors above 0.5 * float_info.max must not overflow intermediates.
    got = quat_rotate((0.0, 0.0, 0.6, 0.8), (0.0, 1.2e308, 1.6e308))
    assert all(math.isfinite(v) for v in got)
    assert got == pytest.approx((0.0, 1.2e308, 1.6e308), rel=1e-12)
    got2 = quat_rotate((0.0, 0.0, 0.6, 0.8), (0.0, 1.0e308, 1.5e308))
    assert all(math.isfinite(v) for v in got2)
    assert got2 == pytest.approx((0.0, 1.16e308, 1.38e308), rel=1e-12)


def test_quat_to_rpy_gimbal_lock_and_non_finite(tmp_path):
    import re

    from livingproof_sim_gazebo.mjcf_to_sdf import quat_conj, quat_mul, quat_to_rpy

    def _quat_from_rpy(r: float, p: float, y: float):
        cr, sr = math.cos(0.5 * r), math.sin(0.5 * r)
        cp, sp = math.cos(0.5 * p), math.sin(0.5 * p)
        cy, sy = math.cos(0.5 * y), math.sin(0.5 * y)
        return quat_mul(
            quat_mul((cy, 0.0, 0.0, sy), (cp, 0.0, sp, 0.0)), (cr, sr, 0.0, 0.0)
        )

    def _rot_err(q1, q2) -> float:
        w, x, y, z = quat_mul(q1, quat_conj(q2))
        return 2.0 * math.atan2(math.hypot(x, y, z), abs(w))

    # Exact and near-singular pitch = ±90 deg across roll/yaw and negated -q.
    for eps in (0.0, 1e-12, 1e-9, 1e-7, 1e-5):
        for sign in (1.0, -1.0):
            pitch = sign * (0.5 * math.pi - eps)
            for roll in (0.0, 0.3, -1.2, math.pi):
                for yaw in (
                    0.0,
                    math.radians(30.0),
                    math.radians(60.0),
                    2.0,
                    -2.0,
                    math.pi,
                ):
                    q = _quat_from_rpy(roll, pitch, yaw)
                    for variant in (q, tuple(-c for c in q)):
                        r_out, p_out, y_out = quat_to_rpy(variant)
                        assert all(math.isfinite(a) for a in (r_out, p_out, y_out))
                        assert _rot_err(q, _quat_from_rpy(r_out, p_out, y_out)) < (
                            1e-12 if eps == 0.0 else 1e-6
                        )

    # Zero quaternion maps to identity; non-finite input stays NaN instead of clamping.
    assert quat_to_rpy((0.0, 0.0, 0.0, 0.0)) == (0.0, 0.0, 0.0)
    assert all(math.isnan(a) for a in quat_to_rpy((math.nan, 0.0, 0.0, 0.0)))
    assert all(math.isnan(a) for a in quat_to_rpy((1.0, math.inf, 0.0, 0.0)))

    # End-to-end MJCF translation preserves Rz(30°) * Ry(±90°) pose in SDF.
    for pitch_deg in (90.0, -90.0):
        xml = (
            '<mujoco><compiler angle="degree" eulerseq="XYZ"/><worldbody>'
            f'<body name="base" pos="0 0 0.5" euler="0 {pitch_deg} 30"><freejoint/>'
            '<geom name="g" type="sphere" size="0.05"/></body>'
            "</worldbody></mujoco>"
        )
        tr = _translate_xml(tmp_path, xml)
        match = re.search(r'<model name="[^"]+">\s*<pose>([^<]+)</pose>', tr.sdf)
        assert match is not None
        pose = [float(v) for v in match.group(1).split()]
        expected = _quat_from_rpy(0.0, math.radians(pitch_deg), math.radians(30.0))
        assert _rot_err(expected, _quat_from_rpy(pose[3], pose[4], pose[5])) < 1e-12


def test_duplicate_body_site_and_multiple_nonfree_joints_rejected(tmp_path):
    # Duplicate child body reusing base_body name rejected before creating self-loop.
    dup_base_child = (
        '<mujoco><worldbody><body name="base" pos="0 0 1"><freejoint/>'
        '<body name="base" pos="0 0 2"><joint name="j1" type="hinge" axis="0 1 0"/>'
        "</body></body></worldbody></mujoco>"
    )
    with pytest.raises(ContractValidationError, match="duplicate MJCF body name"):
        _translate_xml(tmp_path, dup_base_child)

    # Duplicate sibling body outside base_body also rejected as ambiguous base_body.
    dup_base_sibling = (
        "<mujoco><worldbody>"
        '<body name="base" pos="0 0 1"><freejoint/></body>'
        '<body name="base" pos="0 0 2"><freejoint/></body>'
        "</worldbody></mujoco>"
    )
    with pytest.raises(
        ContractValidationError, match="duplicate MJCF body name 'base' in "
    ):
        _translate_xml(tmp_path, dup_base_sibling)

    # Duplicate non-base body name rejected.
    dup_child_body = (
        '<mujoco><worldbody><body name="base" pos="0 0 1"><freejoint/>'
        '<body name="arm" pos="0 0 0.1"><joint name="j1" type="hinge" axis="0 1 0"/>'
        "</body>"
        '<body name="arm" pos="0 0 0.2"><joint name="j2" type="hinge" axis="0 1 0"/>'
        "</body>"
        "</body></worldbody></mujoco>"
    )
    with pytest.raises(ContractValidationError, match="duplicate MJCF body name"):
        _translate_xml(tmp_path, dup_child_body)

    # Unnamed sites may repeat without colliding; duplicate named sites fail.
    unnamed_sites = (
        '<mujoco><worldbody><body name="base" pos="0 0 1"><freejoint/>'
        '<site pos="0 0 0"/><site pos="1 0 0"/>'
        "</body></worldbody></mujoco>"
    )
    assert _translate_xml(tmp_path, unnamed_sites).base_body == "base"

    dup_site = (
        '<mujoco><worldbody><body name="base" pos="0 0 1"><freejoint/>'
        '<site name="imu_site" pos="0 0 0"/>'
        '<body name="arm" pos="0 0 0.1"><joint name="j1" type="hinge" axis="0 1 0"/>'
        '<site name="imu_site" pos="1 0 0"/>'
        "</body></body></worldbody></mujoco>"
    )
    with pytest.raises(ContractValidationError, match="duplicate MJCF site name"):
        _translate_xml(tmp_path, dup_site)

    # Multiple distinct non-free joints on one body rejected.
    multi_joints = (
        '<mujoco><worldbody><body name="base" pos="0 0 1"><freejoint/>'
        '<body name="arm" pos="0 0 0.1">'
        '<joint name="j1" type="hinge" axis="1 0 0"/>'
        '<joint name="j2" type="hinge" axis="0 1 0"/>'
        "</body></body></worldbody></mujoco>"
    )
    with pytest.raises(ContractValidationError, match="multiple non-free joints"):
        _translate_xml(tmp_path, multi_joints)


def test_expand_includes_detects_self_and_mutual_cycles(tmp_path):
    from livingproof_sim_gazebo.mjcf_to_sdf import translate_robot

    self_xml = tmp_path / "self.xml"
    self_xml.write_text(
        '<mujoco><include file="self.xml"/><worldbody><body name="base">'
        "<freejoint/></body></worldbody></mujoco>",
        encoding="utf-8",
    )
    digest_self = hashlib.sha256(self_xml.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="MJCF include cycle detected"):
        translate_robot(
            {
                "format": "mjcf",
                "path": str(self_xml),
                "sha256": digest_self,
                "base_body": "base",
                "actuators": [],
            }
        )

    a_xml = tmp_path / "a.xml"
    b_xml = tmp_path / "b.xml"
    a_xml.write_text(
        '<mujoco><include file="b.xml"/><worldbody><body name="base">'
        "<freejoint/></body></worldbody></mujoco>",
        encoding="utf-8",
    )
    b_xml.write_text('<mujoco><include file="a.xml"/></mujoco>', encoding="utf-8")
    digest_a = hashlib.sha256(a_xml.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="MJCF include cycle detected"):
        translate_robot(
            {
                "format": "mjcf",
                "path": str(a_xml),
                "sha256": digest_a,
                "base_body": "base",
                "actuators": [],
            }
        )


def test_defaults_orientation_override_fromto_zero_quat_and_include_paths(tmp_path):
    def _run(xml: str, *, keyframe=None, actuators=()):
        p = tmp_path / "case.xml"
        p.write_text(xml, encoding="utf-8")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        return translate_robot(
            {
                "format": "mjcf",
                "path": str(p),
                "sha256": digest,
                "base_body": "base",
                "keyframe": keyframe,
                "actuators": list(actuators),
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )

    # 1. Child euler overrides inherited default quat instead of silently losing.
    s = math.sqrt(0.5)
    t = _run(
        '<mujoco><default><geom quat="0.7071067811865476 0.7071067811865476 0 0"/></default>'
        '<worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<geom name="g1" type="box" size="0.1 0.2 0.3" euler="0 0 90"/>'
        "</body></worldbody></mujoco>"
    )
    assert t.colliders[0]["local_quat"] == pytest.approx([s, 0.0, 0.0, s])

    # 2. Conflicting orientation attributes on one element or default are rejected.
    with pytest.raises(ValueError, match="conflicting orientation attributes"):
        _run(
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<geom name="g1" type="box" size="0.1 0.2 0.3" quat="1 0 0 0" euler="0 0 90"/>'
            "</body></worldbody></mujoco>"
        )
    with pytest.raises(ValueError, match="conflicting orientation attributes"):
        _run(
            '<mujoco><default><geom quat="1 0 0 0" zaxis="1 0 0"/></default>'
            '<worldbody><body name="base"><freejoint/></body></worldbody></mujoco>'
        )

    # 3. fromto inside <default><geom> is allowed (Go1 parity), ignored on non-capsule/cylinder
    #    children unless declared directly, and overridden by child pos/orientation.
    t_ft = _run(
        '<mujoco><default><geom type="capsule" size="0.03" fromto="0 0 0 0 0 0.5"/></default>'
        '<worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<geom name="c_inh"/>'
        '<geom name="b_keep" type="box" size="0.1 0.2 0.3"/>'
        '<geom name="c_ovr" size="0.04 0.1" pos="1 0 0" euler="0 0 90"/>'
        "</body></worldbody></mujoco>"
    )
    assert [c["name"] for c in t_ft.colliders] == ["c_inh", "b_keep", "c_ovr"]
    assert t_ft.colliders[0]["local_pos"] == pytest.approx([0.0, 0.0, 0.25])
    assert t_ft.colliders[1]["shape"] == "box"
    assert t_ft.colliders[2]["local_pos"] == pytest.approx([1.0, 0.0, 0.0])
    assert t_ft.colliders[2]["local_quat"] == pytest.approx([s, 0.0, 0.0, s])

    # 4. Second top-level unnamed <default> propagates inheritrange to earlier child classes.
    t_def = _run(
        "<mujoco>"
        '<default><joint range="-2 2"/><position ctrlrange="-2 2"/>'
        '<default class="a"><position kp="20"/></default></default>'
        '<default><position inheritrange="0.5"/></default>'
        '<worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="arm"><joint name="j1" type="hinge"/></body>'
        "</body></worldbody>"
        '<actuator><position name="m1" joint="j1" class="a"/></actuator>'
        "</mujoco>",
        actuators=["m1"],
    )
    assert t_def.actuators[0]["ctrlrange"] == pytest.approx(
        [-math.radians(1.0), math.radians(1.0)]
    )

    # 5. Zero quat, zero zaxis, and zero keyframe free-joint quat are rejected.
    with pytest.raises(ValueError, match="quat cannot be all zeros"):
        _run(
            '<mujoco><worldbody><body name="base" quat="0 0 0 0">'
            "<freejoint/></body></worldbody></mujoco>"
        )
    with pytest.raises(ValueError, match="zaxis cannot be zero"):
        _run(
            '<mujoco><worldbody><body name="base" zaxis="0 0 0">'
            "<freejoint/></body></worldbody></mujoco>"
        )
    with pytest.raises(ValueError, match="zero quaternion"):
        _run(
            '<mujoco><worldbody><body name="base"><freejoint/></body></worldbody>'
            '<keyframe><key name="k" qpos="0 0 0.5 0 0 0 0"/></keyframe></mujoco>',
            keyframe="k",
        )

    # 6. Missing include quotes the raw file attribute instead of resolving absolute path.
    with pytest.raises(FileNotFoundError, match=r"'missing_sub\.xml'") as exc_inc:
        _run(
            '<mujoco><include file="missing_sub.xml"/>'
            '<worldbody><body name="base"><freejoint/></body></worldbody></mujoco>'
        )
    assert str(tmp_path) not in str(exc_inc.value)


def test_mjcf_fromto_defaults_class_and_axisangle_hardening(tmp_path):
    s = math.sqrt(0.5)

    def _run(xml: str):
        p = tmp_path / "case.xml"
        p.write_text(xml, encoding="utf-8")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        return translate_robot(
            {
                "format": "mjcf",
                "path": str(p),
                "sha256": digest,
                "base_body": "base",
                "keyframe": None,
                "actuators": [],
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )

    # 1. Same-element fromto + pos/orientation is rejected on geoms and defaults.
    with pytest.raises(ValueError, match="cannot combine fromto"):
        _run(
            '<mujoco><worldbody><body name="base"><freejoint/>'
            '<geom name="g1" type="capsule" fromto="0 0 0 1 0 0" pos="1 2 3" size="0.05"/>'
            "</body></worldbody></mujoco>"
        )
    with pytest.raises(ValueError, match="cannot combine fromto"):
        _run(
            '<mujoco><default><geom fromto="0 0 0 1 0 0" quat="1 0 0 0"/></default>'
            '<worldbody><body name="base"><freejoint/></body></worldbody></mujoco>'
        )

    # 2. Child default fromto preserves parent pos/orientation for non-capsule/cylinder geoms,
    #    while capsule children still use fromto and grandchild fromto keeps child pos for boxes.
    t = _run(
        "<mujoco>"
        '<default class="parent"><geom pos="1 2 3" euler="0 0 90"/>'
        '<default class="child"><geom fromto="0 0 0 1 0 0"/></default>'
        '<default class="p_ft"><geom fromto="0 0 0 1 0 0"/>'
        '<default class="c_pos"><geom pos="4 5 6"/>'
        '<default class="gc_ft"><geom fromto="0 0 0 2 0 0"/></default>'
        "</default></default></default>"
        '<worldbody><body name="base"><freejoint/>'
        '<geom name="b_keep" class="child" type="box" size="0.1 0.1 0.1"/>'
        '<geom name="b_euler" class="child" type="box" euler="0 0 0" size="0.1 0.1 0.1"/>'
        '<geom name="c_ft" class="child" type="capsule" size="0.05"/>'
        '<geom name="gc_box" class="gc_ft" type="box" size="0.1 0.1 0.1"/>'
        '<geom name="gc_cap" class="gc_ft" type="capsule" size="0.05"/>'
        "</body></worldbody></mujoco>"
    )
    by_name = {c["name"]: c for c in t.colliders}
    assert by_name["b_keep"]["local_pos"] == pytest.approx([1.0, 2.0, 3.0])
    assert by_name["b_keep"]["local_quat"] == pytest.approx([s, 0.0, 0.0, s])
    assert by_name["b_euler"]["local_pos"] == pytest.approx([1.0, 2.0, 3.0])
    assert by_name["b_euler"]["local_quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert by_name["c_ft"]["local_pos"] == pytest.approx([0.5, 0.0, 0.0])
    assert by_name["gc_box"]["local_pos"] == pytest.approx([4.0, 5.0, 6.0])
    assert by_name["gc_cap"]["local_pos"] == pytest.approx([1.0, 0.0, 0.0])

    # 3. Nested unnamed <default> is rejected.
    with pytest.raises(ValueError, match="non-empty class"):
        _run(
            '<mujoco><default class="special"><default><geom size="0.1"/></default></default>'
            '<worldbody><body name="base"><freejoint/></body></worldbody></mujoco>'
        )

    # 4. Unknown default class / childclass is rejected.
    with pytest.raises(ValueError, match="Unknown MJCF default class 'missing'"):
        _run(
            '<mujoco><worldbody><body name="base" childclass="missing"><freejoint/>'
            '<geom name="g1" type="sphere" size="0.1"/></body></worldbody></mujoco>'
        )

    # 5. Zero-axis axisangle is rejected.
    with pytest.raises(ValueError, match="axisangle axis cannot be zero"):
        _run(
            '<mujoco><worldbody><body name="base" axisangle="0 0 0 45">'
            "<freejoint/></body></worldbody></mujoco>"
        )


def test_mjcf_include_limits_toctou_and_worldbody_qpos(tmp_path, monkeypatch):
    import xml.etree.ElementTree as ET

    from livingproof_sim_gazebo import mjcf_to_sdf

    # 1. Diamond DAG include expansion hits include-count cap instead of exploding.
    leaf = tmp_path / "leaf.xml"
    leaf.write_text("<mujoco/>", encoding="utf-8")
    prev = leaf
    for idx in range(10):
        nxt = tmp_path / f"n{idx}.xml"
        nxt.write_text(
            f'<mujoco><include file="{prev.name}"/><include file="{prev.name}"/></mujoco>',
            encoding="utf-8",
        )
        prev = nxt
    root = ET.fromstring(prev.read_bytes())
    with pytest.raises(ValueError, match="include count exceeds limit"):
        mjcf_to_sdf._expand_includes(root, tmp_path)

    # 2. Nesting depth cap rejects deep non-cyclic chains.
    chain_prev = tmp_path / "d0.xml"
    chain_prev.write_text("<mujoco/>", encoding="utf-8")
    for idx in range(1, mjcf_to_sdf._MAX_INCLUDE_DEPTH + 2):
        nxt = tmp_path / f"d{idx}.xml"
        nxt.write_text(
            f'<mujoco><include file="{chain_prev.name}"/></mujoco>', encoding="utf-8"
        )
        chain_prev = nxt
    chain_root = ET.fromstring(chain_prev.read_bytes())
    with pytest.raises(ValueError, match="include nesting exceeds limit"):
        mjcf_to_sdf._expand_includes(chain_root, tmp_path)

    # 3. Element count cap rejects expanded trees above limit.
    big_xml = tmp_path / "big.xml"
    big_xml.write_text("<mujoco>" + "<site name='s'/>" * 100 + "</mujoco>")
    monkeypatch.setattr(mjcf_to_sdf, "_MAX_EXPANDED_ELEMENTS", 50)
    big_root = ET.fromstring("<mujoco><include file='big.xml'/></mujoco>")
    with pytest.raises(ValueError, match="element count exceeds limit"):
        mjcf_to_sdf._expand_includes(big_root, tmp_path)
    monkeypatch.undo()

    # 4. SHA-256 TOCTOU: translate_robot parses verified bytes without calling ET.parse().
    model_xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.2"><freejoint/>'
        '<geom name="g" type="sphere" size="0.1"/>'
        "</body></worldbody></mujoco>"
    )
    model_path = tmp_path / "toctou.xml"
    model_path.write_text(model_xml, encoding="utf-8")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()

    def _forbid_parse(*_args, **_kwargs):
        raise AssertionError("ET.parse must not reopen model_path")

    monkeypatch.setattr(mjcf_to_sdf.ET, "parse", _forbid_parse)
    t_ok = translate_robot(
        {
            "format": "mjcf",
            "path": str(model_path),
            "sha256": digest,
            "base_body": "base",
            "actuators": [],
            "sensors": [],
        }
    )
    assert t_ok.base_body == "base"

    # 5. Preceding/sibling articulated bodies (hinge + ball) do not shift base_body qpos.
    sibling_xml = (
        '<mujoco><compiler angle="radian"/><worldbody>'
        '<body name="prop"><joint name="p_h" type="hinge"/>'
        '<body name="prop2"><joint name="p_b" type="ball"/></body></body>'
        '<body name="base" pos="0 0 0.1"><freejoint/>'
        '<body name="arm"><joint name="j1" type="hinge" axis="0 1 0"/></body>'
        "</body></worldbody>"
        '<keyframe><key name="home" qpos="9.0 0.0 0.0 0.0 1.0 1.0 2.0 3.0 1.0 0.0 0.0 0.0 0.5"/></keyframe>'
        "</mujoco>"
    )
    sib_path = tmp_path / "sibling.xml"
    sib_path.write_text(sibling_xml, encoding="utf-8")
    sib_sha = hashlib.sha256(sib_path.read_bytes()).hexdigest()
    t_sib = translate_robot(
        {
            "format": "mjcf",
            "path": str(sib_path),
            "sha256": sib_sha,
            "base_body": "base",
            "actuators": [],
            "sensors": [],
            "keyframe": "home",
        }
    )
    assert t_sib.base_pose[:3] == pytest.approx((1.0, 2.0, 3.0))
    assert t_sib.initial_joint_positions["j1"] == pytest.approx(0.5)

    # 7. Non-finite trailing keyframe qpos entry is rejected.
    nan_xml = sibling_xml.replace("0.5", "0.5 nan")
    nan_path = tmp_path / "sibling_nan.xml"
    nan_path.write_text(nan_xml, encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite qpos"):
        translate_robot(
            {
                "format": "mjcf",
                "path": str(nan_path),
                "sha256": hashlib.sha256(nan_path.read_bytes()).hexdigest(),
                "base_body": "base",
                "actuators": [],
                "sensors": [],
                "keyframe": "home",
            }
        )

    # 8. Unknown joint type outside base_body is rejected when selecting a keyframe.
    bad_j_xml = sibling_xml.replace('type="ball"', 'type="mystery"')
    bad_j_path = tmp_path / "sibling_bad_j.xml"
    bad_j_path.write_text(bad_j_xml, encoding="utf-8")
    with pytest.raises(ContractValidationError, match="Unsupported MJCF joint type"):
        translate_robot(
            {
                "format": "mjcf",
                "path": str(bad_j_path),
                "sha256": hashlib.sha256(bad_j_path.read_bytes()).hexdigest(),
                "base_body": "base",
                "actuators": [],
                "sensors": [],
                "keyframe": "home",
            }
        )

    # 9. Child <body> declared before parent <joint> and base <freejoint/> still maps in
    # MuJoCo joints-before-child-bodies qpos order.
    reordered_xml = (
        '<mujoco><compiler angle="radian"/><worldbody>'
        '<body name="base" pos="0 0 0.1">'
        '<body name="parent_link">'
        '<body name="child_link"><joint name="j_child" type="hinge" axis="0 1 0"/></body>'
        '<joint name="j_parent" type="hinge" axis="0 1 0"/>'
        "</body>"
        "<freejoint/>"
        "</body></worldbody>"
        '<keyframe><key name="home" qpos="2.0 3.0 4.0 1 0 0 0 0.25 0.75"/></keyframe>'
        "</mujoco>"
    )
    reord_path = tmp_path / "reordered.xml"
    reord_path.write_text(reordered_xml, encoding="utf-8")
    t_reord = translate_robot(
        {
            "format": "mjcf",
            "path": str(reord_path),
            "sha256": hashlib.sha256(reord_path.read_bytes()).hexdigest(),
            "base_body": "base",
            "actuators": [],
            "sensors": [],
            "keyframe": "home",
        }
    )
    assert t_reord.base_pose[:3] == pytest.approx((2.0, 3.0, 4.0))
    assert t_reord.initial_joint_positions == pytest.approx(
        {"j_parent": 0.25, "j_child": 0.75}
    )


def test_fixed_base_anchors_to_world_and_quat_from_z_to_precision(tmp_path):
    from livingproof_sim_gazebo import mjcf_to_sdf

    xml = """<mujoco model="fixed_with_collision">
  <worldbody>
    <body name="base" pos="0 0 1">
      <geom name="g" type="box" size="0.1 0.1 0.1"/>
      <body name="fixed_world_base" pos="0 0 0.2">
        <joint name="j1" type="hinge" axis="0 1 0" range="-1 1"/>
        <geom name="g2" type="sphere" size="0.05"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    xml_path = tmp_path / "fixed_world.xml"
    xml_path.write_text(xml, encoding="utf-8")
    translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": hashlib.sha256(xml_path.read_bytes()).hexdigest(),
            "base_body": "base",
            "actuators": [],
            "sensors": [],
        }
    )
    assert (
        '<joint name="fixed_world_base__joint" type="fixed">'
        "<parent>world</parent><child>base</child></joint>"
    ) in translated.sdf

    # XML-escaped base_name emits valid escaped joint attributes and child text.
    xml_esc = """<mujoco model="fixed_esc">
  <worldbody>
    <body name="base&amp;1" pos="0 0 1">
      <geom name="g" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
    esc_path = tmp_path / "fixed_esc.xml"
    esc_path.write_text(xml_esc, encoding="utf-8")
    esc_translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(esc_path),
            "sha256": hashlib.sha256(esc_path.read_bytes()).hexdigest(),
            "base_body": "base&1",
            "actuators": [],
            "sensors": [],
        }
    )
    assert (
        '<joint name="fixed_world_base&amp;1" type="fixed">'
        "<parent>world</parent><child>base&amp;1</child></joint>"
    ) in esc_translated.sdf

    # Free-base robots must not emit a fixed_world_* anchor joint.
    xml_free = """<mujoco model="free_base">
  <worldbody>
    <body name="base" pos="0 0 1">
      <freejoint/>
      <geom name="g" type="box" size="0.1 0.1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""
    free_path = tmp_path / "free_base.xml"
    free_path.write_text(xml_free, encoding="utf-8")
    free_translated = translate_robot(
        {
            "format": "mjcf",
            "path": str(free_path),
            "sha256": hashlib.sha256(free_path.read_bytes()).hexdigest(),
            "base_body": "base",
            "actuators": [],
            "sensors": [],
        }
    )
    assert "fixed_world_" not in free_translated.sdf
    assert "<parent>world</parent>" not in free_translated.sdf

    # Near +z tilts must retain sub-1e-9 precision instead of snapping to identity.
    q = mjcf_to_sdf._quat_from_z_to((1e-5, 0.0, 1.0))
    assert q[2] == pytest.approx(0.5e-5, rel=1e-6)
    assert mjcf_to_sdf._quat_from_z_to((0.0, 0.0, 1.0)) == (1.0, 0.0, 0.0, 0.0)
    z_q = mjcf_to_sdf._quat_from_z_to((0.0, 0.0, 0.0))
    assert z_q == (1.0, 0.0, 0.0, 0.0)
    assert math.copysign(1.0, z_q[1]) == 1.0


def test_empty_floats_and_sensor_defaults(tmp_path):
    from livingproof_sim_gazebo import mjcf_to_sdf

    # 1. _floats("", expected=N) raises ValueError instead of returning [].
    with pytest.raises(ValueError, match="expected 3 numbers, got 0"):
        mjcf_to_sdf._floats("", 3)
    with pytest.raises(ValueError, match="expected 3 numbers, got 0"):
        mjcf_to_sdf._floats(None, 3)
    assert mjcf_to_sdf._floats(None) == []

    for xml in (
        (
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<site name="s" pos=""/></body></worldbody></mujoco>'
        ),
        (
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<body name="c" pos=""/></body></worldbody></mujoco>'
        ),
        (
            '<mujoco><worldbody><body name="base" pos=""><freejoint/>'
            "</body></worldbody></mujoco>"
        ),
    ):
        with pytest.raises(ValueError, match="expected 3 numbers, got 0"):
            _translate_xml(tmp_path, xml)

    # 2. <sensor> (including rangefinder) inherits MJCF <default> / class attributes.
    xml_sensor = """<mujoco>
  <default>
    <rangefinder cutoff="5.0"/>
    <default class="rf_cls">
      <rangefinder site="s1" cutoff="2.5"/>
    </default>
    <default class="imu_cls">
      <accelerometer site="s1"/>
    </default>
  </default>
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <freejoint/>
      <site name="s1" pos="0.1 0 0"/>
    </body>
  </worldbody>
  <sensor>
    <rangefinder name="rf_root" site="s1"/>
    <rangefinder name="rf_cls" class="rf_cls"/>
    <accelerometer name="acc_cls" class="imu_cls"/>
  </sensor>
</mujoco>
"""
    tr_sensor = _translate_xml(
        tmp_path, xml_sensor, sensors=["rf_root", "rf_cls", "acc_cls"]
    )
    by_sensor = {s["name"]: s for s in tr_sensor.sensors}
    assert by_sensor["rf_root"]["cutoff"] == pytest.approx(5.0)
    assert by_sensor["rf_cls"]["cutoff"] == pytest.approx(2.5)
    assert by_sensor["rf_cls"]["local_pos"] == pytest.approx([0.1, 0.0, 0.0])
    assert by_sensor["acc_cls"]["local_pos"] == pytest.approx([0.1, 0.0, 0.0])


def test_nested_base_body_empty_size_friction_and_near_antiparallel(tmp_path):
    """Compose nested base_body transforms, reject empty size/friction, and keep -z precision."""
    import xml.etree.ElementTree as ET

    from livingproof_sim_gazebo import mjcf_to_sdf as m2s

    # 1. Nested base_body composes multi-level ancestor pos and euler/quat.
    nested_xml = """<mujoco model="nested_mount">
  <worldbody>
    <body name="mount" pos="1 2 0" euler="0 0 90">
      <body name="base" pos="1 0 0.5">
        <geom name="g" type="box" size="0.1 0.1 0.1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    tr = _translate_xml(tmp_path, nested_xml)
    assert tr.initial_link_states["base"]["pos"] == pytest.approx([1.0, 3.0, 0.5])
    assert tr.initial_link_states["base"]["quat"] == pytest.approx(
        [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)], abs=1e-9
    )
    model_el = ET.fromstring(tr.sdf)
    pose_vals = [float(v) for v in (model_el.findtext("pose") or "").split()]
    assert pose_vals[:3] == pytest.approx([1.0, 3.0, 0.5])
    assert pose_vals[5] == pytest.approx(math.pi / 2.0, abs=1e-9)

    overflow_xml = """<mujoco model="nested_overflow">
  <worldbody>
    <body name="mount" pos="1e308 0 0">
      <body name="base" pos="1e308 0 0">
        <geom name="g" type="sphere" size="0.1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    with pytest.raises(ValueError, match="overflows composed base pose"):
        _translate_xml(tmp_path, overflow_xml)

    # 2. Explicit empty/whitespace size and friction attributes fail instead of defaulting.
    for bad_xml, pattern in (
        (
            (
                '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
                '<geom name="s" type="sphere" size="   "/></body></worldbody></mujoco>'
            ),
            "empty size",
        ),
        (
            (
                '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
                '<geom name="c" type="capsule" fromto="0 0 0 0 0 1" size="   "/></body></worldbody></mujoco>'
            ),
            "empty size",
        ),
        (
            (
                '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
                '<geom name="s" type="sphere" size="0.05" friction="   "/></body></worldbody></mujoco>'
            ),
            "empty friction",
        ),
        (
            (
                '<mujoco><worldbody><geom name="floor" type="plane" size="1 1 0.1"/>'
                '<body name="base" pos="0 0 0.5"><freejoint/>'
                '<geom name="s" type="sphere" size="0.05"/></body></worldbody>'
                '<contact><pair geom1="s" geom2="floor" friction="   "/></contact></mujoco>'
            ),
            "empty friction",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            _translate_xml(tmp_path, bad_xml)

    # 3. Near-antiparallel _quat_from_z_to preserves small transverse direction.
    target = (4e-5, 0.0, -1.0)
    unit = m2s._normalize_vec3(target)
    assert unit is not None
    q = m2s._quat_from_z_to(target)
    rotated = m2s.quat_rotate(q, (0.0, 0.0, 1.0))
    assert rotated == pytest.approx(unit, abs=1e-12)
    assert m2s._quat_from_z_to((0.0, 0.0, -1.0)) == (0.0, 1.0, 0.0, 0.0)


def test_mjcf_nested_frame_default_and_strict_numeric_validation(tmp_path):
    """Reject unsupported ancestor joints, nested free joints, <frame>, duplicate names, and non-ASCII/underscore numbers."""
    # 1. Ancestor <freejoint> and <hinge> joints are rejected.
    for anc_joint in (
        '<freejoint name="fj"/>',
        '<joint name="j1" type="hinge" axis="0 0 1"/>',
    ):
        xml = (
            '<mujoco><worldbody><body name="root" pos="0 0 1">'
            f"{anc_joint}"
            '<body name="base" pos="0.5 0 0"><geom type="sphere" size="0.1"/></body>'
            "</body></worldbody></mujoco>"
        )
        with pytest.raises(ContractValidationError, match="ancestors of base_body"):
            _translate_xml(tmp_path, xml)

    # 2. <frame> elements anywhere under <worldbody> are rejected.
    for xml in (
        (
            '<mujoco><worldbody><frame pos="1 0 0">'
            '<body name="base" pos="0 0 0.5"><geom type="sphere" size="0.1"/></body>'
            "</frame></worldbody></mujoco>"
        ),
        (
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            '<frame pos="1 0 0"><geom name="g1" type="box" size="0.1 0.1 0.1"/></frame>'
            "</body></worldbody></mujoco>"
        ),
    ):
        with pytest.raises(ContractValidationError, match="<frame>"):
            _translate_xml(tmp_path, xml)

    # 3. Geom name inherited from <default> participates in duplicate checks and pair overrides.
    dup_default_geom = (
        '<mujoco><default><geom name="shared"/></default>'
        '<worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<geom type="sphere" size="0.1"/><geom type="sphere" size="0.1"/>'
        "</body></worldbody></mujoco>"
    )
    with pytest.raises(
        ContractValidationError, match="duplicate MJCF geom name 'shared'"
    ):
        _translate_xml(tmp_path, dup_default_geom)

    paired_default_geom = (
        '<mujoco><default><geom name="foot_def" contype="4" conaffinity="0"/></default>'
        '<worldbody><geom name="floor" type="plane" size="1 1 0.1"/>'
        '<body name="base" pos="0 0 0.5"><freejoint/>'
        '<geom type="sphere" size="0.1"/></body></worldbody>'
        '<contact><pair geom1="foot_def" geom2="floor" friction="0.35 0.25"/></contact>'
        "</mujoco>"
    )
    res = _translate_xml(tmp_path, paired_default_geom)
    assert [c["name"] for c in res.colliders] == ["foot_def"]
    assert "<mu>0.35</mu>" in res.sdf

    # 4. Duplicate body name outside base_body subtree is rejected.
    dup_outer_body = (
        '<mujoco><worldbody><body name="dup" pos="0 0 1">'
        '<body name="base" pos="0 0 0.5"><body name="dup" pos="0 0 0.2">'
        '<geom name="g" type="sphere" size="0.1"/></body></body></body>'
        "</worldbody></mujoco>"
    )
    with pytest.raises(ContractValidationError, match="duplicate MJCF body name 'dup'"):
        _translate_xml(tmp_path, dup_outer_body)

    # 5. Pair with geom on ancestor/external body applies external pair friction;
    #    pair between two robot geoms inside base_body stays robot-robot (uncollided).
    anc_pair = (
        '<mujoco><worldbody><body name="anc" pos="0 0 1">'
        '<geom name="g_anc" type="sphere" size="0.1"/>'
        '<body name="base" pos="0 0 0.5">'
        '<geom name="g_rob" type="sphere" size="0.1" contype="4" conaffinity="0"/>'
        "</body></body></worldbody>"
        '<contact><pair geom1="g_rob" geom2="g_anc" friction="0.3"/></contact></mujoco>'
    )
    res_anc = _translate_xml(tmp_path, anc_pair)
    assert [c["name"] for c in res_anc.colliders] == ["g_rob"]
    anc_col = next(
        el
        for el in ET.fromstring(res_anc.sdf).findall(".//collision")
        if el.get("name") == "g_rob"
    )
    assert float(anc_col.findtext(".//ode/mu")) == pytest.approx(0.3)

    self_pair = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5">'
        '<geom name="g_a" type="sphere" size="0.1" contype="4" conaffinity="0"/>'
        '<body name="child" pos="0 0 0.2">'
        '<geom name="g_b" type="sphere" size="0.1" contype="4" conaffinity="0"/>'
        "</body></body></worldbody>"
        '<contact><pair geom1="g_a" geom2="g_b" friction="0.3"/></contact></mujoco>'
    )
    assert _translate_xml(tmp_path, self_pair).colliders == ()

    # 6. Strict ASCII numeric syntax rejects underscores and non-ASCII digits.
    for bad_xml in (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/><geom name="g" type="sphere" size="0.1" contype="1_0"/></body></worldbody></mujoco>',
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/><geom name="g" type="sphere" size="0.1" contype="\u0661"/></body></worldbody></mujoco>',
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/><geom name="g" type="sphere" size="1_0"/></body></worldbody></mujoco>',
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/><inertial mass="1_0"/><geom name="g" type="sphere" size="0.1"/></body></worldbody></mujoco>',
    ):
        with pytest.raises(ValueError, match="invalid MJCF (integer|float) literal"):
            _translate_xml(tmp_path, bad_xml)

    # 7. Non-XML Unicode whitespace is rejected and 4300+ digit ints are handled cleanly.
    for bad_ws_xml in (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/><geom name="g" type="sphere" size="0.1" contype="\xa01\xa0"/></body></worldbody></mujoco>',
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/><geom name="g" type="sphere" size="\u20280.1\u2028"/></body></worldbody></mujoco>',
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/><geom name="g" type="sphere" size="0.1" pos="0\xa00\u20280.5"/></body></worldbody></mujoco>',
        '<mujoco><compiler angle="\xa0radian\xa0"/><worldbody><body name="base" pos="0 0 0.5"><freejoint/><geom name="g" type="sphere" size="0.1"/></body></worldbody></mujoco>',
        '<mujoco><compiler autolimits="\xa0false\xa0"/><worldbody><body name="base" pos="0 0 0.5"><freejoint/><geom name="g" type="sphere" size="0.1"/></body></worldbody></mujoco>',
    ):
        with pytest.raises(ValueError):
            _translate_xml(tmp_path, bad_ws_xml)

    from livingproof_sim_gazebo import mjcf_to_sdf

    assert mjcf_to_sdf._parse_strict_int("0" * 4301) == 0
    with pytest.raises(ValueError, match="invalid MJCF integer literal"):
        mjcf_to_sdf._parse_strict_int("9" * 4301)


def test_mjcf_include_root_tag_inertia_conflict_and_trailing_tokens(
    tmp_path, monkeypatch
):
    from livingproof_sim_gazebo import mjcf_to_sdf as m2s

    # 1. Include with non-<mujoco>/<mujocoinclude> root tag fails instead of unwrapping.
    frag = tmp_path / "frag.xml"
    frag.write_text(
        '<body name="included_body"><geom name="ig" type="sphere" size="0.1"/></body>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="root tag"):
        _translate_xml(
            tmp_path,
            '<mujoco><worldbody><body name="base"><include file="frag.xml"/></body></worldbody></mujoco>',
        )

    # Valid <mujocoinclude> root tag succeeds.
    inc_ok = tmp_path / "inc_ok.xml"
    inc_ok.write_text(
        '<mujocoinclude><geom name="okg" type="sphere" size="0.1"/></mujocoinclude>',
        encoding="utf-8",
    )
    tr_ok = _translate_xml(
        tmp_path,
        '<mujoco><worldbody><body name="base"><include file="inc_ok.xml"/></body></worldbody></mujoco>',
    )
    assert [c["name"] for c in tr_ok.colliders] == ["okg"]

    # Oversized include file fails cleanly via bounded regular-file reader.
    monkeypatch.setattr(m2s, "MAX_JSON_FILE_BYTES", 16)
    with pytest.raises(ValueError, match="exceeds maximum size"):
        _translate_xml(
            tmp_path,
            '<mujoco><worldbody><body name="base"><include file="inc_ok.xml"/></body></worldbody></mujoco>',
        )
    monkeypatch.undo()

    # 2. Conflicting diaginertia and fullinertia on the same <inertial> fails.
    with pytest.raises(ValueError, match="both 'diaginertia' and 'fullinertia'"):
        _translate_xml(
            tmp_path,
            '<mujoco><worldbody><body name="base">'
            '<inertial mass="1.0" diaginertia="1 1 1" fullinertia="nan -5 1 0 0 0"/>'
            '<geom name="g" type="sphere" size="0.1"/></body></worldbody></mujoco>',
        )

    # 3. Trailing invalid/negative/excess tokens in size, geom friction, and pair friction fail.
    for bad_xml, pattern in (
        (
            '<mujoco><worldbody><body name="base"><geom name="g" type="box" size="0.1 0.1 0.1 nan"/></body></worldbody></mujoco>',
            "at most 3 finite size",
        ),
        (
            '<mujoco><worldbody><body name="base"><geom name="g" type="sphere" size="0.1" friction="0.5 nan -1"/></body></worldbody></mujoco>',
            "at most 3 finite non-negative friction",
        ),
        (
            (
                '<mujoco><worldbody><body name="base"><geom name="g" type="sphere" size="0.1"/></body></worldbody>'
                '<contact><pair geom1="g" geom2="floor" friction="0.5 0.6 nan"/></contact></mujoco>'
            ),
            "at most 5 finite non-negative friction",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            _translate_xml(tmp_path, bad_xml)


def test_mjcf_root_world_cycle_frame_and_world_duplicates(tmp_path):
    # 1. frame* sensor prefers explicit site/body over inherited <default> objname.
    tr_frame = _translate_xml(
        tmp_path,
        '<mujoco><default><framepos objtype="body" objname="base"/></default>'
        '<worldbody><body name="base">'
        '<site name="imu" pos="1 0 0"/>'
        '<site name="base" pos="9 9 9"/>'
        '<body name="b_alt" pos="2 0 0"/>'
        "</body></worldbody>"
        "<sensor>"
        '<framepos name="s_site" objtype="site" site="imu"/>'
        '<framepos name="s_body" objtype="body" body="b_alt"/>'
        "</sensor></mujoco>",
        sensors=["s_site", "s_body"],
    )
    by_name = {s["name"]: s for s in tr_frame.sensors}
    assert by_name["s_site"]["link"] == "base"
    assert by_name["s_site"]["local_pos"] == pytest.approx([1.0, 0.0, 0.0])
    assert by_name["s_body"]["link"] == "b_alt"
    assert by_name["s_body"]["local_pos"] == pytest.approx([0.0, 0.0, 0.0])

    # 2. Main MJCF root element must be <mujoco>.
    with pytest.raises(ValueError, match="root element must be 'mujoco'"):
        _translate_xml(
            tmp_path,
            '<notmujoco><worldbody><body name="base">'
            '<geom name="g" type="sphere" size="0.1"/></body></worldbody></notmujoco>',
        )

    # 3. Reserved <body name="world"> fails.
    world_xml = tmp_path / "world_body.xml"
    world_xml.write_text(
        '<mujoco><worldbody><body name="world">'
        '<geom name="g" type="sphere" size="0.1"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    with pytest.raises(ContractValidationError, match="reserved"):
        translate_robot(
            {
                "format": "mjcf",
                "path": str(world_xml),
                "sha256": hashlib.sha256(world_xml.read_bytes()).hexdigest(),
                "base_body": "world",
                "keyframe": None,
                "actuators": [],
                "sensors": [],
                "control_dt_s": 0.02,
            }
        )

    # 4. Self-cycle, 2-hop, and cross-redeclaration <default> cycles fail.
    for cyclic_xml in (
        (
            "<mujoco>"
            '<default class="a"><default class="a"><joint damping="1.0"/></default></default>'
            '<worldbody><body name="base"><geom name="g" type="sphere" size="0.1"/></body></worldbody></mujoco>'
        ),
        (
            "<mujoco>"
            '<default class="a"><joint damping="1.0"/>'
            '<default class="b"><joint damping="2.0"/></default></default>'
            '<default class="b"><default class="a"><joint frictionloss="0.5"/></default></default>'
            '<worldbody><body name="base">'
            '<geom name="g" type="sphere" size="0.1"/></body></worldbody></mujoco>'
        ),
        (
            "<mujoco>"
            '<default class="a"><default class="b"/></default>'
            '<default class="c"><default class="d"/></default>'
            '<default class="d"><default class="a"/></default>'
            '<default class="b"><default class="c"/></default>'
            '<worldbody><body name="base">'
            '<geom name="g" type="sphere" size="0.1"/></body></worldbody></mujoco>'
        ),
    ):
        with pytest.raises(ValueError, match="cycle"):
            _translate_xml(tmp_path, cyclic_xml)

    # 5. xbody sensor target prefers explicit body attribute over inherited <default> objname.
    tr_xbody = _translate_xml(
        tmp_path,
        '<mujoco><default><framepos objtype="site" objname="s_def"/></default>'
        '<worldbody><body name="base">'
        '<site name="s_def" pos="9 9 9"/>'
        '<body name="b_x" pos="3 0 0"/>'
        "</body></worldbody>"
        '<sensor><framepos name="s_x" objtype="xbody" body="b_x"/></sensor></mujoco>',
        sensors=["s_x"],
    )
    assert tr_xbody.sensors[0]["link"] == "b_x"

    # 6. Direct <worldbody> geom stays external for <contact><pair> overrides.
    tr_ext = _translate_xml(
        tmp_path,
        "<mujoco><worldbody>"
        '<geom name="floor" type="plane" size="5 5 0.1"/>'
        '<body name="base"><geom name="foot" type="sphere" size="0.1"/></body>'
        "</worldbody>"
        '<contact><pair geom1="foot" geom2="floor" friction="0.6 0.6"/></contact></mujoco>',
    )
    assert tr_ext.colliders[0]["name"] == "foot"
    ext_root = ET.fromstring(tr_ext.sdf)
    foot_col = ext_root.find(".//collision[@name='foot']")
    assert foot_col is not None
    assert float(foot_col.findtext(".//ode/mu")) == pytest.approx(0.6)
    assert float(foot_col.findtext(".//ode/mu2")) == pytest.approx(0.6)

    # 7. Duplicate geom, site, and joint names across <worldbody> (including direct children) fail.
    for dup_xml, pattern in (
        (
            (
                "<mujoco><worldbody>"
                '<geom name="floor" type="plane" size="5 5 0.1"/>'
                '<body name="base"><geom name="floor" type="sphere" size="0.1"/></body>'
                "</worldbody></mujoco>"
            ),
            "duplicate MJCF geom name 'floor'",
        ),
        (
            (
                "<mujoco><worldbody>"
                '<site name="w_site"/>'
                '<body name="base"><site name="w_site"/></body>'
                "</worldbody></mujoco>"
            ),
            "duplicate MJCF site name 'w_site'",
        ),
        (
            (
                "<mujoco><worldbody>"
                '<body name="other"><geom name="dup_g" type="sphere" size="0.1"/></body>'
                '<body name="base"><geom name="dup_g" type="sphere" size="0.1"/></body>'
                "</worldbody></mujoco>"
            ),
            "duplicate MJCF geom name 'dup_g'",
        ),
        (
            (
                "<mujoco><worldbody>"
                '<body name="other"><site name="dup_s"/></body>'
                '<body name="base"><site name="dup_s"/></body>'
                "</worldbody></mujoco>"
            ),
            "duplicate MJCF site name 'dup_s'",
        ),
        (
            (
                "<mujoco><worldbody>"
                '<body name="other"><body name="oc"><joint name="dup_j" type="hinge" axis="0 0 1"/></body></body>'
                '<body name="base"><body name="bc"><joint name="dup_j" type="hinge" axis="0 0 1"/></body></body>'
                "</worldbody></mujoco>"
            ),
            "duplicate MJCF joint name 'dup_j'",
        ),
    ):
        with pytest.raises(ContractValidationError, match=pattern):
            _translate_xml(tmp_path, dup_xml)


def test_unnamed_joints_do_not_collide_with_explicit_names(tmp_path):
    # Unnamed non-free joint on 'arm' deduplicates past explicit 'arm_joint' and 'arm_joint_1',
    # and keyframe qpos maps to the exact same synthesized name.
    tr = _translate_xml(
        tmp_path,
        "<mujoco><worldbody>"
        '<body name="base"><freejoint/>'
        '<body name="arm"><joint type="hinge" axis="0 0 1"/>'
        '<body name="wrist"><joint name="arm_joint" type="hinge" axis="0 0 1"/>'
        '<body name="tip"><joint name="arm_joint_1" type="hinge" axis="0 0 1"/></body>'
        "</body></body></body>"
        "</worldbody>"
        '<keyframe><key name="home" qpos="0 0 1 1 0 0 0 0.25 0.5 0.75"/></keyframe>'
        "</mujoco>",
        keyframe="home",
    )
    assert [j["name"] for j in tr.joints] == ["arm_joint_2", "arm_joint", "arm_joint_1"]
    assert tr.initial_joint_positions == {
        "arm_joint_2": pytest.approx(0.25),
        "arm_joint": pytest.approx(0.5),
        "arm_joint_1": pytest.approx(0.75),
    }

    # Unnamed <joint type="free"/> stays unnamed like <freejoint/> and does not reserve 'base_joint'.
    tr_free = _translate_xml(
        tmp_path,
        "<mujoco><worldbody>"
        '<body name="base"><joint type="free"/>'
        '<body name="arm"><joint name="base_joint" type="hinge" axis="0 0 1"/></body>'
        "</body>"
        "</worldbody>"
        '<keyframe><key name="home" qpos="1 2 3 1 0 0 0 0.4"/></keyframe>'
        "</mujoco>",
        keyframe="home",
    )
    assert ET.fromstring(tr_free.sdf).find("./joint[@type='fixed']") is None
    assert [j["name"] for j in tr_free.joints] == ["base_joint"]
    assert tr_free.base_pose[:3] == pytest.approx((1.0, 2.0, 3.0))
    assert tr_free.initial_joint_positions == {"base_joint": pytest.approx(0.4)}

    # Unnamed non-free joint avoids colliding with an external body's joint name and a named <freejoint>.
    tr_ext_j = _translate_xml(
        tmp_path,
        "<mujoco><worldbody>"
        '<body name="other"><joint name="arm_joint" type="hinge" axis="0 0 1"/></body>'
        '<body name="base"><freejoint name="arm_joint_1"/>'
        '<body name="arm"><joint type="hinge" axis="0 0 1"/></body>'
        "</body>"
        "</worldbody>"
        '<keyframe><key name="home" qpos="0 0 0 1 1 0 0 0 0.2"/></keyframe>'
        "</mujoco>",
        keyframe="home",
    )
    assert [j["name"] for j in tr_ext_j.joints] == ["arm_joint_2"]
    assert tr_ext_j.initial_joint_positions == {"arm_joint_2": pytest.approx(0.2)}

    # Unnamed <joint type="free"/> works with start_pose.
    tr_free_start = _translate_xml(
        tmp_path,
        "<mujoco><worldbody>"
        '<body name="base"><joint type="free"/>'
        '<geom name="g" type="sphere" size="0.1"/>'
        "</body>"
        "</worldbody></mujoco>",
        start_pose=(2.0, 3.0, 0.5, 0.0),
    )
    assert tr_free_start.base_pose[:3] == pytest.approx((2.0, 3.0, 0.5))


def test_multiple_worldbody_elements_are_merged_and_validated(tmp_path):
    # Direct floor geom in an earlier <worldbody> stays external, and a joint on an
    # external body in an earlier <worldbody> is skipped during keyframe qpos indexing.
    inc = tmp_path / "env.xml"
    inc.write_text(
        "<mujocoinclude><worldbody>"
        '<geom name="floor" type="plane" size="5 5 0.1"/>'
        '<body name="prop"><joint name="prop_j" type="hinge" axis="0 0 1"/></body>'
        "</worldbody></mujocoinclude>",
        encoding="utf-8",
    )
    tr = _translate_xml(
        tmp_path,
        f'<mujoco><include file="{inc.name}"/>'
        "<worldbody>"
        '<body name="base"><freejoint/>'
        '<geom name="foot" type="sphere" size="0.1" contype="4" conaffinity="0"/>'
        '<body name="arm"><joint name="j1" type="hinge" axis="0 0 1"/></body>'
        "</body>"
        "</worldbody>"
        '<contact><pair geom1="foot" geom2="floor" friction="0.35 0.45"/></contact>'
        '<keyframe><key name="home" qpos="9.9 1 2 3 1 0 0 0 0.6"/></keyframe>'
        "</mujoco>",
        keyframe="home",
    )
    assert tr.base_pose[:3] == pytest.approx((1.0, 2.0, 3.0))
    assert tr.initial_joint_positions == {"j1": pytest.approx(0.6)}
    foot_col = ET.fromstring(tr.sdf).find(".//collision[@name='foot']")
    assert foot_col is not None
    assert float(foot_col.findtext(".//ode/mu")) == pytest.approx(0.35)
    assert float(foot_col.findtext(".//ode/mu2")) == pytest.approx(0.45)

    # base_body in an earlier <worldbody> followed by an external body in a later <worldbody>.
    tr_first = _translate_xml(
        tmp_path,
        "<mujoco>"
        '<worldbody><body name="base"><freejoint/>'
        '<body name="arm"><joint name="j1" type="hinge" axis="0 0 1"/></body>'
        "</body></worldbody>"
        '<worldbody><body name="after"><joint name="after_j" type="hinge" axis="0 0 1"/></body></worldbody>'
        '<keyframe><key name="home" qpos="1 2 3 1 0 0 0 0.7 8.8"/></keyframe>'
        "</mujoco>",
        keyframe="home",
    )
    assert tr_first.base_pose[:3] == pytest.approx((1.0, 2.0, 3.0))
    assert tr_first.initial_joint_positions == {"j1": pytest.approx(0.7)}

    for bad_xml, pattern in (
        (
            (
                "<mujoco>"
                '<worldbody><body name="dup"/></worldbody>'
                '<worldbody><body name="dup"/><body name="base"/></worldbody>'
                "</mujoco>"
            ),
            "duplicate MJCF body name 'dup'",
        ),
        (
            (
                "<mujoco>"
                '<worldbody><body name="base"><geom name="g1" type="sphere" size="0.1"/></body></worldbody>'
                '<worldbody><geom name="g1" type="plane" size="1 1 0.1"/></worldbody>'
                "</mujoco>"
            ),
            "duplicate MJCF geom name 'g1'",
        ),
        (
            (
                "<mujoco>"
                '<worldbody><site name="s1"/></worldbody>'
                '<worldbody><body name="base"><site name="s1"/></body></worldbody>'
                "</mujoco>"
            ),
            "duplicate MJCF site name 's1'",
        ),
        (
            (
                "<mujoco>"
                '<worldbody><body name="other"><joint name="jdup" type="hinge" axis="0 0 1"/></body></worldbody>'
                '<worldbody><body name="base"><body name="c"><joint name="jdup" type="hinge" axis="0 0 1"/></body></body></worldbody>'
                "</mujoco>"
            ),
            "duplicate MJCF joint name 'jdup'",
        ),
        (
            (
                "<mujoco>"
                '<worldbody><body name="base"/></worldbody>'
                '<worldbody><frame pos="1 0 0"><geom type="plane" size="1 1 0.1"/></frame></worldbody>'
                "</mujoco>"
            ),
            "<frame> elements are not supported",
        ),
    ):
        with pytest.raises(ContractValidationError, match=pattern):
            _translate_xml(tmp_path, bad_xml)


def test_external_body_geom_preserves_contact_pair_and_collider(tmp_path):
    xml = """<mujoco model="ext_pair_bot">
  <worldbody>
    <body name="env">
      <geom name="floor" type="plane" size="5 5 0.1"/>
    </body>
    <body name="base">
      <freejoint/>
      <geom name="foot" type="sphere" size="0.1" contype="4" conaffinity="0"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="foot" geom2="floor" friction="0.35 0.45"/>
  </contact>
</mujoco>
"""
    tr = _translate_xml(tmp_path, xml)
    assert [c["name"] for c in tr.colliders] == ["foot"]
    sdf_root = ET.fromstring(tr.sdf)
    foot_col = next(
        el for el in sdf_root.findall(".//collision") if el.get("name") == "foot"
    )
    assert float(foot_col.findtext(".//ode/mu")) == pytest.approx(0.35)
    assert float(foot_col.findtext(".//ode/mu2")) == pytest.approx(0.45)

    dup_xml = """<mujoco model="dup_ext_bot">
  <worldbody>
    <body name="env"><geom name="shared" type="plane" size="5 5 0.1"/></body>
    <body name="base"><freejoint/><geom name="shared" type="sphere" size="0.1"/></body>
  </worldbody>
</mujoco>
"""
    with pytest.raises(ContractValidationError, match="duplicate MJCF geom name"):
        _translate_xml(tmp_path, dup_xml)


def test_frame_sensors_distinguish_body_inertial_from_xbody_origin(tmp_path):
    xml = """<mujoco model="body_vs_xbody">
  <compiler angle="degree"/>
  <worldbody>
    <body name="base">
      <freejoint/>
      <inertial pos="0.2 0 0.3" euler="0 0 90" mass="5" diaginertia="0.1 0.1 0.1"/>
      <site name="origin_site" pos="0 0 0"/>
      <body name="no_inertial" pos="1 0 0"/>
    </body>
  </worldbody>
  <sensor>
    <framepos name="p_body" objtype="body" objname="base"/>
    <framequat name="q_body" objtype="body" objname="base"/>
    <framepos name="p_xbody" objtype="xbody" objname="base"/>
    <framequat name="q_xbody" objtype="xbody" objname="base"/>
    <framepos name="p_ref_body" objtype="site" objname="origin_site" reftype="body" refname="base"/>
    <framepos name="p_ref_xbody" objtype="site" objname="origin_site" reftype="xbody" refname="base"/>
    <framepos name="p_no_in" objtype="body" objname="no_inertial"/>
  </sensor>
</mujoco>
"""
    names = [
        "p_body",
        "q_body",
        "p_xbody",
        "q_xbody",
        "p_ref_body",
        "p_ref_xbody",
        "p_no_in",
    ]
    tr = _translate_xml(tmp_path, xml, sensors=names)
    by_name = {s["name"]: s for s in tr.sensors}
    rz90 = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    assert by_name["p_body"]["local_pos"] == pytest.approx([0.2, 0.0, 0.3])
    assert by_name["q_body"]["local_quat"] == pytest.approx(rz90)
    assert by_name["p_xbody"]["local_pos"] == pytest.approx([0.0, 0.0, 0.0])
    assert by_name["q_xbody"]["local_quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert by_name["p_ref_body"]["ref"]["local_pos"] == pytest.approx([0.2, 0.0, 0.3])
    assert by_name["p_ref_body"]["ref"]["local_quat"] == pytest.approx(rz90)
    assert by_name["p_ref_xbody"]["ref"]["local_pos"] == pytest.approx([0.0, 0.0, 0.0])
    assert by_name["p_ref_xbody"]["ref"]["local_quat"] == pytest.approx(
        [1.0, 0.0, 0.0, 0.0]
    )
    assert by_name["p_no_in"]["local_pos"] == pytest.approx([0.0, 0.0, 0.0])
    assert by_name["p_no_in"]["local_quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0])

    link_states = {
        "base": {
            "pos": [1.0, 2.0, 3.0],
            "quat": rz90,
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
        "no_inertial": {
            "pos": [2.0, 2.0, 3.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
    }
    vals = compute_sensor_values(tr.sensors, link_states, (0.0, 0.0, -9.81), [])
    assert vals["p_xbody"] == pytest.approx([1.0, 2.0, 3.0])
    assert vals["p_body"] == pytest.approx([1.0, 2.2, 3.3])


def test_actuator_inherits_default_general_attrs_with_specific_override(tmp_path):
    xml = """<mujoco model="general_defaults">
  <default>
    <position kp="100" forcerange="-100 100" forcelimited="true"/>
    <default class="knee">
      <general kp="50" forcerange="-80 80"/>
    </default>
    <default class="hip">
      <general kp="30" forcerange="-60 60" forcelimited="true"/>
      <position kp="75"/>
    </default>
    <default class="named_act">
      <general name="key_act"/>
    </default>
  </default>
  <worldbody>
    <body name="base">
      <freejoint/>
      <body name="c1">
        <joint name="knee_j" type="hinge" axis="0 1 0"/>
      </body>
      <body name="c2">
        <joint name="hip_j" type="hinge" axis="0 1 0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="knee_act" class="knee" joint="knee_j"/>
    <position name="hip_act" class="hip" joint="hip_j"/>
    <motor class="named_act" joint="knee_j"/>
  </actuator>
  <keyframe>
    <key name="init" qpos="0 0 0 1 0 0 0 0 0" ctrl="0.1 0.2 0.3"/>
  </keyframe>
</mujoco>
"""
    tr = _translate_xml(
        tmp_path,
        xml,
        actuators=["knee_act", "hip_act", "key_act"],
        keyframe="init",
    )
    by_name = {a["name"]: a for a in tr.actuators}
    assert by_name["knee_act"]["kp"] == pytest.approx(50.0)
    assert by_name["knee_act"]["forcelimited"] is True
    assert by_name["knee_act"]["forcerange"] == pytest.approx([-80.0, 80.0])
    assert by_name["hip_act"]["kp"] == pytest.approx(75.0)
    assert by_name["hip_act"]["forcelimited"] is True
    assert by_name["hip_act"]["forcerange"] == pytest.approx([-60.0, 60.0])
    assert by_name["key_act"]["forcelimited"] is False
    assert tr.initial_actuator_targets["key_act"] == pytest.approx(0.3)


def test_quat_rotate_large_finite_vectors_do_not_overflow():
    import sys

    from livingproof_sim_gazebo.mjcf_to_sdf import quat_rotate
    from livingproof_sim_gazebo.realization import _quat_rotate

    c45 = math.sqrt(0.5)
    half_max = 0.5 * sys.float_info.max
    fmax = sys.float_info.max
    for fn in (quat_rotate, _quat_rotate):
        rx, ry, rz = fn((0.0, 0.0, c45, c45), (0.0, -half_max, half_max))
        assert math.isfinite(rx) and math.isfinite(ry) and math.isfinite(rz)
        assert rx == pytest.approx(0.0)
        assert ry == pytest.approx(half_max)
        assert rz == pytest.approx(-half_max)
        ox, oy, oz = fn((0.0, 0.0, 1.0, 0.0), (0.0, 0.0, fmax))
        assert (ox, oy, oz) == pytest.approx((0.0, 0.0, -fmax))


def test_make_post_update_populates_angacc_when_available():
    from types import SimpleNamespace

    class _Vec:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Rot:
        def w(self):
            return 1.0

        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.0

    class _Pose:
        def pos(self):
            return _Vec(0.0, 0.0, 0.0)

        def rot(self):
            return _Rot()

    class _BaseLink:
        def world_pose(self, _ecm):
            return _Pose()

        def world_linear_velocity(self, _ecm):
            return _Vec(0.0, 0.0, 0.0)

        def world_angular_velocity(self, _ecm):
            return _Vec(0.0, 0.0, 0.0)

        def world_linear_acceleration(self, _ecm):
            return _Vec(0.0, 0.0, 0.0)

    class _AngAccLink(_BaseLink):
        def __init__(self, val):
            self._val = val

        def world_angular_acceleration(self, _ecm):
            return self._val

    def _run(link_obj):
        state = {
            "links": {"base": link_obj},
            "joints": {},
            "step_updates": 0,
            "target_updates": None,
            "iterations": 0,
            "sim_time_s": 0.0,
            "error": None,
            "snapshot": None,
        }
        post = make_post_update(
            resolve_entities=lambda _ecm: None,
            state=state,
            base_body="base",
            joints_meta=[],
            sensors_meta=[
                {
                    "name": "acc",
                    "type": "accelerometer",
                    "link": "base",
                    "local_pos": [0.5, 0.0, 0.0],
                    "local_quat": [1.0, 0.0, 0.0, 0.0],
                }
            ],
            colliders_meta=[],
            geometry=[],
            gravity=(0.0, 0.0, -9.81),
            initial_joint_positions={},
        )
        post(SimpleNamespace(iterations=1, sim_time=0.02, paused=False), None)
        return state

    s_ok = _run(_AngAccLink(_Vec(0.0, 0.0, 4.0)))
    assert s_ok["error"] is None
    assert s_ok["snapshot"]["sensors"]["acc"] == pytest.approx([0.0, 2.0, 9.81])

    s_none = _run(_AngAccLink(None))
    assert s_none["error"] is None
    assert s_none["snapshot"]["sensors"]["acc"] == pytest.approx([0.0, 0.0, 9.81])

    s_missing = _run(_BaseLink())
    assert s_missing["error"] is None
    assert s_missing["snapshot"]["sensors"]["acc"] == pytest.approx([0.0, 0.0, 9.81])

    s_nan = _run(_AngAccLink(_Vec(float("nan"), 0.0, 0.0)))
    assert "non-finite kinematics" in str(s_nan["error"])

    class _RaisingAngAccLink(_BaseLink):
        def world_angular_acceleration(self, _ecm):
            raise RuntimeError("angacc boom")

    s_err = _run(_RaisingAngAccLink())
    assert "angacc boom" in str(s_err["error"])


def test_expand_includes_rejects_symlink_and_allows_resolved_absolute(tmp_path):
    import errno
    import hashlib

    from livingproof_sim_gazebo.mjcf_to_sdf import translate_robot

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside = outside_dir / "part.xml"
    outside.write_text(
        '<mujocoinclude><worldbody><body name="base"><freejoint/></body></worldbody></mujocoinclude>',
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    # Symlink to a regular file is rejected via O_NOFOLLOW.
    sym = model_dir / "sym.xml"
    sym.symlink_to(outside)
    wrapper_sym = model_dir / "wrapper_sym.xml"
    wrapper_sym.write_text(
        '<mujoco><include file="sym.xml"/></mujoco>', encoding="utf-8"
    )
    with pytest.raises(OSError) as exc_sym:
        translate_robot(
            {
                "format": "mjcf",
                "path": str(wrapper_sym),
                "sha256": hashlib.sha256(wrapper_sym.read_bytes()).hexdigest(),
                "base_body": "base",
                "actuators": [],
                "sensors": [],
            }
        )
    assert exc_sym.value.errno == errno.ELOOP

    # Dangling symlink is also rejected via O_NOFOLLOW rather than FileNotFoundError.
    dangling = model_dir / "dangling.xml"
    dangling.symlink_to(outside_dir / "missing.xml")
    wrapper_dangling = model_dir / "wrapper_dangling.xml"
    wrapper_dangling.write_text(
        '<mujoco><include file="dangling.xml"/></mujoco>', encoding="utf-8"
    )
    with pytest.raises(OSError) as exc_dangling:
        translate_robot(
            {
                "format": "mjcf",
                "path": str(wrapper_dangling),
                "sha256": hashlib.sha256(wrapper_dangling.read_bytes()).hexdigest(),
                "base_body": "base",
                "actuators": [],
                "sensors": [],
            }
        )
    assert exc_dangling.value.errno == errno.ELOOP

    # Resolved absolute include path (used by G1/Go1/T1 wrappers) remains allowed.
    wrapper_abs = model_dir / "wrapper_abs.xml"
    wrapper_abs.write_text(
        f'<mujoco><include file="{outside.resolve().as_posix()}"/></mujoco>',
        encoding="utf-8",
    )
    tr = translate_robot(
        {
            "format": "mjcf",
            "path": str(wrapper_abs),
            "sha256": hashlib.sha256(wrapper_abs.read_bytes()).hexdigest(),
            "base_body": "base",
            "actuators": [],
            "sensors": [],
        }
    )
    assert tr.base_body == "base"


def test_actuator_default_preserves_document_order_between_general_and_shortcut(
    tmp_path,
):
    xml = """<mujoco model="act_order">
  <default>
    <default class="a">
      <position kp="50" forcerange="-10 10" inheritrange="1"/>
      <motor forcerange="-99 99"/>
      <general forcerange="-20 20" ctrlrange="-2 2"/>
    </default>
    <default class="b">
      <general kp="10" forcerange="-5 5"/>
      <position kp="40" forcerange="-15 15"/>
    </default>
    <default class="c">
      <position kp="25" forcerange="-30 30"/>
      <default class="c_child">
        <general kp="60"/>
      </default>
    </default>
  </default>
  <worldbody>
    <body name="base">
      <freejoint/>
      <body name="l1"><joint name="j1" type="hinge" axis="0 1 0" range="-1 1"/></body>
      <body name="l2"><joint name="j2" type="hinge" axis="0 1 0" range="-1 1"/></body>
      <body name="l3"><joint name="j3" type="hinge" axis="0 1 0"/></body>
    </body>
  </worldbody>
  <actuator>
    <position name="pa" class="a" joint="j1"/>
    <position name="pb" class="b" joint="j2"/>
    <position name="pc" class="c_child" joint="j3"/>
  </actuator>
</mujoco>
"""
    tr = _translate_xml(tmp_path, xml, actuators=["pa", "pb", "pc"])
    by_name = {a["name"]: a for a in tr.actuators}
    assert by_name["pa"]["kp"] == pytest.approx(50.0)
    assert by_name["pa"]["forcerange"] == pytest.approx([-20.0, 20.0])
    assert by_name["pa"]["ctrlrange"] == pytest.approx([-2.0, 2.0])
    assert by_name["pb"]["kp"] == pytest.approx(40.0)
    assert by_name["pb"]["forcerange"] == pytest.approx([-15.0, 15.0])
    assert by_name["pc"]["kp"] == pytest.approx(60.0)
    assert by_name["pc"]["forcerange"] == pytest.approx([-30.0, 30.0])


def test_site_fromto_resolution_and_validation(tmp_path):
    xml = """<mujoco model="site_fromto">
  <default>
    <site pos="1 2 3"/>
    <default class="ft">
      <site fromto="0 0 0 0 0 2"/>
    </default>
  </default>
  <worldbody>
    <body name="base">
      <freejoint/>
      <site name="cap" type="capsule" size="0.01" fromto="1 0 0 3 0 0"/>
      <site name="omitted" size="0.01" fromto="0 2 0 0 6 0"/>
      <site name="sph_inherited" class="ft" type="sphere"/>
    </body>
  </worldbody>
  <sensor>
    <rangefinder name="rf_cap" site="cap"/>
    <rangefinder name="rf_omitted" site="omitted"/>
    <rangefinder name="rf_sph" site="sph_inherited"/>
  </sensor>
</mujoco>
"""
    tr = _translate_xml(tmp_path, xml, sensors=["rf_cap", "rf_omitted", "rf_sph"])
    by_name = {s["name"]: s for s in tr.sensors}
    assert by_name["rf_cap"]["local_pos"] == pytest.approx([2.0, 0.0, 0.0])
    assert by_name["rf_cap"]["local_quat"] == pytest.approx(
        [0.7071067811865476, 0.0, 0.7071067811865476, 0.0]
    )
    assert by_name["rf_omitted"]["local_pos"] == pytest.approx([0.0, 4.0, 0.0])
    assert by_name["rf_sph"]["local_pos"] == pytest.approx([1.0, 2.0, 3.0])

    bad_sphere = """<mujoco><worldbody><body name="base"><freejoint/>
      <site name="bad" type="sphere" fromto="1 0 0 3 0 0"/>
    </body></worldbody></mujoco>"""
    with pytest.raises(ValueError, match="type 'sphere' cannot use fromto"):
        _translate_xml(tmp_path, bad_sphere)

    bad_zero = """<mujoco><worldbody><body name="base"><freejoint/>
      <site name="z" type="capsule" fromto="1 0 0 1 0 0"/>
    </body></worldbody></mujoco>"""
    with pytest.raises(ValueError, match="finite positive fromto length"):
        _translate_xml(tmp_path, bad_zero)


def test_non_rangefinder_sensor_cutoff_validation(tmp_path):
    def _xml(sensor_tag: str, extra: str = "") -> str:
        return (
            '<mujoco><worldbody><body name="base"><freejoint/>'
            '<site name="imu"/></body></worldbody>'
            f"<sensor>{sensor_tag}{extra}</sensor></mujoco>"
        )

    for tag, sname in (
        ('<accelerometer name="s" site="imu" cutoff="{c}"/>', "s"),
        ('<gyro name="s" site="imu" cutoff="{c}"/>', "s"),
        ('<velocimeter name="s" site="imu" cutoff="{c}"/>', "s"),
        ('<framepos name="s" objtype="site" objname="imu" cutoff="{c}"/>', "s"),
        (
            (
                '<framepos name="s" objtype="site" objname="imu" reftype="body" '
                'refname="world" cutoff="{c}"/>'
            ),
            "s",
        ),
    ):
        for bad in ("nan", "inf", "abc"):
            with pytest.raises(ValueError, match="finite cutoff"):
                _translate_xml(tmp_path, _xml(tag.format(c=bad)), sensors=[sname])
        with pytest.raises(ValueError, match="does not support positive cutoff"):
            _translate_xml(tmp_path, _xml(tag.format(c="1.5")), sensors=[sname])
        for ok in ("0", "-1.0"):
            tr = _translate_xml(tmp_path, _xml(tag.format(c=ok)), sensors=[sname])
            assert "cutoff" not in tr.sensors[0]

    # Unrequested sensor with positive cutoff does not break translation.
    tr = _translate_xml(
        tmp_path,
        _xml(
            '<accelerometer name="req" site="imu"/>',
            '<gyro name="unused" site="imu" cutoff="2.0"/>',
        ),
        sensors=["req"],
    )
    assert [s["name"] for s in tr.sensors] == ["req"]


def test_actuator_rejects_unsupported_dynamics_gain_bias_and_activation_attrs(tmp_path):
    base = (
        '<mujoco><worldbody><body name="base"><freejoint/>'
        '<body name="c"><joint name="j" type="hinge" axis="0 1 0"/></body>'
        "</body></worldbody><actuator>{act}</actuator></mujoco>"
    )
    for act_xml, match in (
        ('<position name="a" joint="j" dyntype="filterexact"/>', "dyntype"),
        ('<position name="a" joint="j" timeconst="0.2"/>', "timeconst"),
        ('<position name="a" joint="j" timeconst="nan"/>', "timeconst"),
        ('<position name="a" joint="j" gaintype="user"/>', "gaintype"),
        ('<position name="a" joint="j" biastype="muscle"/>', "biastype"),
        ('<motor name="a" joint="j" biastype="affine"/>', "biastype"),
        ('<position name="a" joint="j" dynprm="0.2"/>', "dynprm"),
        ('<position name="a" joint="j" gainprm="1 0 0"/>', "gainprm"),
        ('<position name="a" joint="j" biasprm="0 -10 0"/>', "biasprm"),
        ('<position name="a" joint="j" actrange="0 1"/>', "actrange"),
        ('<position name="a" joint="j" actlimited="true"/>', "actlimited"),
    ):
        with pytest.raises(ValueError, match=match):
            _translate_xml(tmp_path, base.format(act=act_xml), actuators=["a"])

    # Inherited unsupported attribute from <default><general .../></default> fails too.
    inherited = (
        '<mujoco><default><general dyntype="integrator"/></default>'
        '<worldbody><body name="base"><freejoint/>'
        '<body name="c"><joint name="j" type="hinge" axis="0 1 0"/></body>'
        '</body></worldbody><actuator><position name="a" joint="j"/></actuator></mujoco>'
    )
    with pytest.raises(ValueError, match="dyntype"):
        _translate_xml(tmp_path, inherited, actuators=["a"])

    # Default/no-op values remain accepted.
    ok_xml = base.format(
        act=(
            '<position name="a" joint="j" dyntype="none" timeconst="0" '
            'gaintype="fixed" biastype="affine" actlimited="false"/>'
            '<motor name="m" joint="j" dyntype="none" gaintype="fixed" '
            'biastype="none" actlimited="auto"/>'
        )
    )
    tr = _translate_xml(tmp_path, ok_xml, actuators=["a", "m"])
    assert [a["name"] for a in tr.actuators] == ["a", "m"]


def test_include_intermediate_symlink_and_non_regular_file_errors(tmp_path):
    import errno
    import os

    outside = tmp_path / "outside"
    outside.mkdir()
    target = outside / "part.xml"
    target.write_text(
        '<mujocoinclude><worldbody><body name="base"><freejoint/></body>'
        "</worldbody></mujocoinclude>",
        encoding="utf-8",
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "link_dir").symlink_to(outside)
    rel_xml = model_dir / "rel_dir_symlink.xml"
    rel_xml.write_text(
        '<mujoco><include file="link_dir/part.xml"/></mujoco>', encoding="utf-8"
    )
    with pytest.raises(OSError) as exc_rel:
        translate_robot(
            {
                "format": "mjcf",
                "path": str(rel_xml),
                "sha256": hashlib.sha256(rel_xml.read_bytes()).hexdigest(),
                "base_body": "base",
                "actuators": [],
                "sensors": [],
            }
        )
    assert exc_rel.value.errno == errno.ELOOP

    abs_xml = model_dir / "abs_dir_symlink.xml"
    abs_xml.write_text(
        f'<mujoco><include file="{(model_dir / "link_dir" / "part.xml").as_posix()}"/></mujoco>',
        encoding="utf-8",
    )
    with pytest.raises(OSError) as exc_abs:
        translate_robot(
            {
                "format": "mjcf",
                "path": str(abs_xml),
                "sha256": hashlib.sha256(abs_xml.read_bytes()).hexdigest(),
                "base_body": "base",
                "actuators": [],
                "sensors": [],
            }
        )
    assert exc_abs.value.errno == errno.ELOOP

    sub_dir = model_dir / "sub_dir"
    sub_dir.mkdir()
    dir_xml = model_dir / "inc_dir.xml"
    dir_xml.write_text('<mujoco><include file="sub_dir"/></mujoco>', encoding="utf-8")
    with pytest.raises(OSError) as exc_dir:
        translate_robot(
            {
                "format": "mjcf",
                "path": str(dir_xml),
                "sha256": hashlib.sha256(dir_xml.read_bytes()).hexdigest(),
                "base_body": "base",
                "actuators": [],
                "sensors": [],
            }
        )
    assert exc_dir.value.errno == errno.EINVAL

    if hasattr(os, "mkfifo"):
        fifo_path = model_dir / "part.fifo"
        os.mkfifo(fifo_path)
        fifo_xml = model_dir / "inc_fifo.xml"
        fifo_xml.write_text(
            '<mujoco><include file="part.fifo"/></mujoco>', encoding="utf-8"
        )
        with pytest.raises(OSError) as exc_fifo:
            translate_robot(
                {
                    "format": "mjcf",
                    "path": str(fifo_xml),
                    "sha256": hashlib.sha256(fifo_xml.read_bytes()).hexdigest(),
                    "base_body": "base",
                    "actuators": [],
                    "sensors": [],
                }
            )
        assert exc_fifo.value.errno == errno.EINVAL

    # Absolute symlink/../part.xml sharing parent dir must still raise ELOOP.
    local_part = model_dir / "part.xml"
    local_part.write_text(
        '<mujocoinclude><worldbody><body name="base"><freejoint/></body>'
        "</worldbody></mujocoinclude>",
        encoding="utf-8",
    )
    abs_dotdot_xml = model_dir / "abs_sym_dotdot.xml"
    abs_dotdot_xml.write_text(
        f'<mujoco><include file="{(model_dir / "link_dir" / ".." / "part.xml").as_posix()}"/></mujoco>',
        encoding="utf-8",
    )
    with pytest.raises(OSError) as exc_dotdot:
        translate_robot(
            {
                "format": "mjcf",
                "path": str(abs_dotdot_xml),
                "sha256": hashlib.sha256(abs_dotdot_xml.read_bytes()).hexdigest(),
                "base_body": "base",
                "actuators": [],
                "sensors": [],
            }
        )
    assert exc_dotdot.value.errno == errno.ELOOP

    # Valid absolute path with double leading slash and zero symlinks succeeds.
    abs_double_slash_xml = model_dir / "abs_double_slash.xml"
    abs_double_slash_xml.write_text(
        f'<mujoco><include file="/{local_part.resolve().as_posix()}"/></mujoco>',
        encoding="utf-8",
    )
    tr_double = translate_robot(
        {
            "format": "mjcf",
            "path": str(abs_double_slash_xml),
            "sha256": hashlib.sha256(abs_double_slash_xml.read_bytes()).hexdigest(),
            "base_body": "base",
            "actuators": [],
            "sensors": [],
        }
    )
    assert tr_double.base_body == "base"

    # Absolute path traversing a regular file as a directory raises NotADirectoryError.
    abs_file_dir_xml = model_dir / "abs_file_dir.xml"
    abs_file_dir_xml.write_text(
        f'<mujoco><include file="{(local_part.resolve() / "child.xml").as_posix()}"/></mujoco>',
        encoding="utf-8",
    )
    with pytest.raises(NotADirectoryError):
        translate_robot(
            {
                "format": "mjcf",
                "path": str(abs_file_dir_xml),
                "sha256": hashlib.sha256(abs_file_dir_xml.read_bytes()).hexdigest(),
                "base_body": "base",
                "actuators": [],
                "sensors": [],
            }
        )


def test_same_block_trailing_defaults_and_geom_fromto_clear(tmp_path):
    xml = (
        '<mujoco><compiler angle="radian"/><default>'
        '<default class="p">'
        '<position kp="10" forcerange="-5 5" ctrlrange="-2 2"/>'
        '<geom size="0.1" friction="0.4"/>'
        '<default class="c"><position kv="0.5"/></default>'
        '<general kp="99" forcerange="-50 50" inheritrange="1"/>'
        '<geom friction="0.9"/>'
        "</default></default>"
        '<worldbody><body name="base" pos="0 0 0.2"><freejoint/>'
        '<geom name="g_c" class="c" type="sphere"/>'
        '<body name="arm"><joint name="j1" type="hinge" axis="0 1 0" range="-1 1"/></body>'
        "</body></worldbody>"
        '<actuator><position name="a1" class="c" joint="j1"/></actuator></mujoco>'
    )
    tr = _translate_xml(tmp_path, xml, actuators=["a1"])
    act = tr.actuators[0]
    assert act["kp"] == pytest.approx(10.0)
    assert act["kv"] == pytest.approx(0.5)
    assert act["forcerange"] == pytest.approx([-5.0, 5.0])
    assert act["ctrlrange"] == pytest.approx([-2.0, 2.0])
    sdf_root = ET.fromstring(tr.sdf)
    mu_text = sdf_root.findtext(".//collision[@name='g_c']/surface/friction/ode/mu")
    assert mu_text is not None
    assert float(mu_text) == pytest.approx(0.4)

    # Redeclared parent block re-nesting the same child still excludes trailing entries in block 2.
    redecl_cutoff_xml = (
        "<mujoco><default>"
        '<default class="p">'
        '<geom friction="0.4"/>'
        '<default class="c"><geom size="0.1"/></default>'
        '<geom friction="0.9"/>'
        "</default>"
        '<default class="p">'
        '<geom friction="0.2"/>'
        '<default class="c"><geom size="0.15"/></default>'
        '<geom friction="0.8"/>'
        "</default></default>"
        '<worldbody><body name="base" pos="0 0 0.2"><freejoint/>'
        '<geom name="g_c" class="c" type="sphere"/>'
        "</body></worldbody></mujoco>"
    )
    tr_redecl = _translate_xml(tmp_path, redecl_cutoff_xml)
    mu_redecl = ET.fromstring(tr_redecl.sdf).findtext(
        ".//collision[@name='g_c']/surface/friction/ode/mu"
    )
    assert mu_redecl is not None
    assert float(mu_redecl) == pytest.approx(0.2)

    # Once pos clears an inherited fromto in <default><geom>, sphere and capsule match.
    ft_xml = (
        "<mujoco><default>"
        '<geom quat="0.7071067811865476 0 0.7071067811865476 0" size="0.1"/>'
        '<geom fromto="0 0 0 0 0 2"/>'
        '<geom pos="9 9 9"/>'
        "</default>"
        '<worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<geom name="g_sph" type="sphere"/>'
        '<geom name="g_cap" type="capsule" size="0.05 0.2"/>'
        "</body></worldbody></mujoco>"
    )
    tr_ft = _translate_xml(tmp_path, ft_xml)
    by_name = {c["name"]: c for c in tr_ft.colliders}
    assert by_name["g_sph"]["local_quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert by_name["g_cap"]["local_quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0])


def test_fullinertia_body_frame_and_unrequested_rangefinder_cutoff(tmp_path):
    xml = (
        '<mujoco><compiler angle="radian"/><worldbody>'
        '<body name="base" pos="0 0 0.5"><freejoint/>'
        '<inertial pos="0 0 0.1" quat="0.7071067811865476 0 0.7071067811865476 0" '
        'mass="2.0" fullinertia="0.1 0.2 0.3 0.01 0 0"/>'
        '<site name="rf_site" pos="0 0 0"/>'
        "</body></worldbody>"
        '<sensor><framequat name="bq" objtype="body" objname="base"/>'
        '<rangefinder name="unused_rf" site="rf_site" cutoff="nan"/></sensor></mujoco>'
    )
    tr = _translate_xml(tmp_path, xml, sensors=["bq"])
    root = ET.fromstring(tr.sdf)
    pose_vals = [
        float(v) for v in root.find(".//link[@name='base']/inertial/pose").text.split()
    ]
    assert pose_vals[3:] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    q = tr.sensors[0]["local_quat"]
    # Principal axes of [[0.1, 0.01, 0], [0.01, 0.2, 0], [0, 0, 0.3]] must diagonalize tensor.
    w, x, y, z = q
    r = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ]
    inertia = [[0.1, 0.01, 0.0], [0.01, 0.2, 0.0], [0.0, 0.0, 0.3]]
    ir = [
        [sum(inertia[i][k] * r[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]
    d = [
        [sum(r[k][i] * ir[k][j] for k in range(3)) for j in range(3)] for i in range(3)
    ]
    assert abs(d[0][1]) < 1e-12
    assert abs(d[0][2]) < 1e-12
    assert abs(d[1][2]) < 1e-12
    assert [d[0][0], d[1][1], d[2][2]] == pytest.approx(
        [
            0.3,
            0.15 + math.sqrt(0.05**2 + 0.01**2),
            0.15 - math.sqrt(0.05**2 + 0.01**2),
        ],
        abs=1e-12,
    )


def test_joint_actuatorfrcrange(tmp_path):
    import xml.etree.ElementTree as ET

    from livingproof_sim_gazebo._robot_worker import compute_joint_torques

    # Joint actuatorfrcrange (implicit auto with autolimits="true", default inheritance,
    # no degree scaling, asymmetric torque clamping after actuator forcerange & gear,
    # free joint ignored, and degenerate "0 0" unlimited under auto).
    xml = """<mujoco>
      <compiler angle="degree" autolimits="true"/>
      <default>
        <default class="g1_arm"><joint actuatorfrcrange="-25 25"/></default>
      </default>
      <worldbody>
        <body name="base">
          <freejoint name="root" actuatorfrcrange="-1 1"/>
          <body name="b_auto">
            <joint name="j_auto" type="hinge" class="g1_arm" axis="0 1 0"/>
          </body>
          <body name="b_asym">
            <joint name="j_asym" type="hinge" axis="0 1 0" actuatorfrcrange="-10 50"/>
          </body>
          <body name="b_cap">
            <joint name="j_cap" type="hinge" axis="0 1 0" actuatorfrcrange="-30 30"/>
          </body>
          <body name="b_lower">
            <joint name="j_lower" type="hinge" axis="0 1 0" actuatorfrcrange="-100 100"/>
          </body>
          <body name="b_zero_auto">
            <joint name="j_zero_auto" type="hinge" axis="0 1 0" actuatorfrcrange="0 0"/>
          </body>
          <body name="b_zero_true">
            <joint name="j_zero_true" type="hinge" axis="0 1 0"
                   actuatorfrclimited="true" actuatorfrcrange="0 0"/>
          </body>
          <body name="b_false">
            <joint name="j_false" type="hinge" axis="0 1 0"
                   actuatorfrclimited="false" actuatorfrcrange="-5 5"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="m_auto" joint="j_auto"/>
        <motor name="m_asym" joint="j_asym"/>
        <motor name="m_cap1" joint="j_cap" forcerange="-20 20" gear="2"/>
        <motor name="m_cap2" joint="j_cap" forcerange="-20 20"/>
        <motor name="m_lower" joint="j_lower" forcerange="-15 15"/>
        <motor name="m_zero_auto" joint="j_zero_auto"/>
        <motor name="m_zero_true" joint="j_zero_true"/>
        <motor name="m_false" joint="j_false"/>
      </actuator>
    </mujoco>"""
    tr = _translate_xml(
        tmp_path,
        xml,
        actuators=[
            "m_auto",
            "m_asym",
            "m_cap1",
            "m_cap2",
            "m_lower",
            "m_zero_auto",
            "m_zero_true",
            "m_false",
        ],
    )
    root = ET.fromstring(tr.sdf)
    efforts = {
        j.attrib["name"]: float(j.find("./axis/limit/effort").text)
        for j in root.findall(".//joint")
    }
    assert efforts["j_auto"] == pytest.approx(25.0)
    assert efforts["j_asym"] == pytest.approx(50.0)
    assert efforts["j_cap"] == pytest.approx(30.0)
    assert efforts["j_lower"] == pytest.approx(15.0)
    assert efforts["j_zero_auto"] == pytest.approx(1e6)
    assert efforts["j_zero_true"] == pytest.approx(0.0)
    assert efforts["j_false"] == pytest.approx(1e6)

    by_name = {j["name"]: j for j in tr.joints}
    assert by_name["j_auto"]["actuatorfrclimited"] is True
    assert by_name["j_auto"]["actuatorfrcrange"] == [-25.0, 25.0]
    assert by_name["j_zero_auto"]["actuatorfrclimited"] is False
    assert by_name["j_zero_true"]["actuatorfrclimited"] is True
    assert by_name["j_zero_true"]["actuatorfrcrange"] == [0.0, 0.0]
    assert by_name["j_false"]["actuatorfrclimited"] is False

    states = {j["name"]: (0.0, 0.0) for j in tr.joints}
    torques = compute_joint_torques(
        tr.actuators,
        {
            "m_auto": 100.0,
            "m_asym": -40.0,
            "m_cap1": 20.0,
            "m_cap2": 10.0,
            "m_lower": 100.0,
            "m_zero_auto": 500.0,
            "m_zero_true": 50.0,
            "m_false": 40.0,
        },
        states,
        joints_meta=tr.joints,
    )
    assert torques["j_auto"] == pytest.approx(25.0)
    assert torques["j_asym"] == pytest.approx(-10.0)
    assert torques["j_cap"] == pytest.approx(30.0)
    assert torques["j_lower"] == pytest.approx(15.0)
    assert torques["j_zero_auto"] == pytest.approx(500.0)
    assert torques["j_zero_true"] == pytest.approx(0.0)
    assert torques["j_false"] == pytest.approx(40.0)

    # autolimits="false" leaves omitted/auto actuatorfrclimited unlimited.
    xml_no_auto = """<mujoco>
      <compiler autolimits="false"/>
      <worldbody><body name="base"><freejoint/>
        <body name="b"><joint name="j" type="hinge" actuatorfrcrange="-5 5"/></body>
      </body></worldbody>
      <actuator><motor name="m" joint="j"/></actuator>
    </mujoco>"""
    tr_no_auto = _translate_xml(tmp_path, xml_no_auto, actuators=["m"])
    assert tr_no_auto.joints[0]["actuatorfrclimited"] is False

    # Joint with active actuatorfrcrange and no driving actuator still emits SDF effort,
    # and mixing an unlimited actuator with actuatorfrcrange caps effort at actfrc_effort.
    xml_unlim_mix = """<mujoco>
      <worldbody><body name="base"><freejoint/>
        <body name="b_none"><joint name="j_none" type="hinge" actuatorfrcrange="-12 8"/></body>
        <body name="b_mix"><joint name="j_mix" type="hinge" actuatorfrcrange="-10 20"/></body>
      </body></worldbody>
      <actuator>
        <motor name="m_unlim" joint="j_mix"/>
        <motor name="m_lim" joint="j_mix" forcerange="-50 50"/>
      </actuator>
    </mujoco>"""
    tr_mix = _translate_xml(tmp_path, xml_unlim_mix, actuators=["m_unlim", "m_lim"])
    mix_efforts = {
        j.attrib["name"]: float(j.find("./axis/limit/effort").text)
        for j in ET.fromstring(tr_mix.sdf).findall(".//joint")
    }
    assert mix_efforts["j_none"] == pytest.approx(12.0)
    assert mix_efforts["j_mix"] == pytest.approx(20.0)

    # Invalid actuatorfrclimited/actuatorfrcrange rejected.
    for bad_attrs, pattern in (
        ('actuatorfrclimited="true"', "without actuatorfrcrange"),
        ('actuatorfrcrange="5 -5"', "requires finite lo <= hi"),
        ('actuatorfrcrange="nan 1"', "requires finite lo <= hi"),
        (
            'actuatorfrclimited="false" actuatorfrcrange="2 -2"',
            "requires finite lo <= hi",
        ),
        (
            'actuatorfrclimited="maybe" actuatorfrcrange="-1 1"',
            "must be 'true', 'false', or 'auto'",
        ),
    ):
        bad_xml = f"""<mujoco><worldbody><body name="base"><freejoint/>
          <body name="b"><joint name="j" type="hinge" {bad_attrs}/></body>
        </body></worldbody></mujoco>"""
        with pytest.raises(ValueError, match=pattern):
            _translate_xml(tmp_path, bad_xml)


def test_actuatorfrcrange_disjoint_from_zero_and_compute_validation(tmp_path):
    import xml.etree.ElementTree as ET

    from livingproof_sim_gazebo._robot_worker import compute_joint_torques

    # Non-zero actuatorfrcrange excluding 0 paired with narrower symmetric forcerange
    # must emit SDF <effort> matching the runtime clamped torque (not the narrower actuator range).
    xml = """<mujoco>
      <worldbody><body name="base"><freejoint/>
        <body name="b_pos"><joint name="j_pos" type="hinge" actuatorfrcrange="10 20"/></body>
        <body name="b_neg"><joint name="j_neg" type="hinge" actuatorfrcrange="-20 -10"/></body>
        <body name="b_gear"><joint name="j_gear" type="hinge" actuatorfrcrange="10 20"/></body>
        <body name="b_part"><joint name="j_part" type="hinge" actuatorfrcrange="10 20"/></body>
      </body></worldbody>
      <actuator>
        <motor name="m_pos" joint="j_pos" forcerange="-5 5"/>
        <motor name="m_neg" joint="j_neg" forcerange="-5 5"/>
        <motor name="m_gear" joint="j_gear" forcerange="-2 2" gear="2"/>
        <motor name="m_part" joint="j_part" forcerange="-5 15"/>
      </actuator>
    </mujoco>"""
    tr = _translate_xml(tmp_path, xml, actuators=["m_pos", "m_neg", "m_gear", "m_part"])
    efforts = {
        j.attrib["name"]: float(j.find("./axis/limit/effort").text)
        for j in ET.fromstring(tr.sdf).findall(".//joint")
    }
    assert efforts["j_pos"] == pytest.approx(10.0)
    assert efforts["j_neg"] == pytest.approx(10.0)
    assert efforts["j_gear"] == pytest.approx(10.0)
    assert efforts["j_part"] == pytest.approx(15.0)

    states = {j["name"]: (0.0, 0.0) for j in tr.joints}
    torques = compute_joint_torques(
        tr.actuators,
        {"m_pos": 0.0, "m_neg": 0.0, "m_gear": 0.0, "m_part": 15.0},
        states,
        joints_meta=tr.joints,
    )
    assert torques["j_pos"] == pytest.approx(10.0)
    assert torques["j_neg"] == pytest.approx(-10.0)
    assert torques["j_gear"] == pytest.approx(10.0)
    assert torques["j_part"] == pytest.approx(15.0)

    # Direct compute_joint_torques() validates joints_meta strictly even for unactuated joints.
    for bad_meta, exc_type, pattern in (
        (
            [
                {"name": "j", "actuatorfrclimited": False, "actuatorfrcrange": [-1, 1]},
                {"name": "j", "actuatorfrclimited": False, "actuatorfrcrange": [-1, 1]},
            ],
            ValueError,
            "Duplicate joint entry",
        ),
        ([{"name": "j", "actuatorfrclimited": "false"}], TypeError, "must be a bool"),
        (
            [{"name": "unact", "actuatorfrclimited": True}],
            ValueError,
            "finite ordered",
        ),
        (
            [
                {
                    "name": "unact",
                    "actuatorfrclimited": True,
                    "actuatorfrcrange": [False, 1],
                }
            ],
            ValueError,
            "finite ordered",
        ),
        (
            [
                {
                    "name": "unact",
                    "actuatorfrclimited": True,
                    "actuatorfrcrange": [2, 1],
                }
            ],
            ValueError,
            "finite ordered",
        ),
        (
            [
                {
                    "name": "unact",
                    "actuatorfrclimited": True,
                    "actuatorfrcrange": [1.0, float("nan")],
                }
            ],
            ValueError,
            "finite ordered",
        ),
    ):
        with pytest.raises(exc_type, match=pattern):
            compute_joint_torques([], {}, {}, joints_meta=bad_meta)


def test_external_pair_default_friction_and_world_exclude(tmp_path):
    import xml.etree.ElementTree as ET

    # External <contact><pair> without friction defaults to mu=1.0, mu2=1.0 (not geom friction).
    # <contact><exclude> with "world" disables world collision on that body only, and
    # an external <contact><pair> overrides <exclude> matching MuJoCo.
    xml = """<mujoco>
      <worldbody>
        <geom name="w_floor" type="plane" size="1 1 0.1"/>
        <body name="base" pos="0 0 0.5">
          <freejoint/>
          <geom name="g_base" type="sphere" size="0.1" friction="0.2"/>
          <geom name="g_paired_default" type="sphere" size="0.1" friction="0.2"/>
          <geom name="g_paired_exc" type="sphere" size="0.1" contype="4" conaffinity="0"/>
          <body name="child" pos="0 0 0.2">
            <geom name="g_child" type="sphere" size="0.1"/>
          </body>
          <body name="rev_exc" pos="0 0 0.4">
            <geom name="g_rev" type="sphere" size="0.1"/>
          </body>
        </body>
      </worldbody>
      <contact>
        <exclude body1="world" body2="base"/>
        <exclude body1="rev_exc" body2="world"/>
        <pair geom1="g_paired_default" geom2="w_floor"/>
        <pair geom1="g_paired_exc" geom2="w_floor" friction="0.4 0.5"/>
      </contact>
    </mujoco>"""
    tr = _translate_xml(tmp_path, xml)
    assert [c["name"] for c in tr.colliders] == [
        "g_paired_default",
        "g_paired_exc",
        "g_child",
    ]
    cols = {el.get("name"): el for el in ET.fromstring(tr.sdf).findall(".//collision")}
    assert float(cols["g_paired_default"].findtext(".//ode/mu")) == pytest.approx(1.0)
    assert float(cols["g_paired_default"].findtext(".//ode/mu2")) == pytest.approx(1.0)
    assert float(cols["g_paired_exc"].findtext(".//ode/mu")) == pytest.approx(0.4)
    assert float(cols["g_paired_exc"].findtext(".//ode/mu2")) == pytest.approx(0.5)


def test_auto_limits_ignore_degenerate_equal_bounds(tmp_path):
    import xml.etree.ElementTree as ET

    # Under implicit or explicit "auto" with autolimits="true", lo == hi stays unlimited
    # for joint range, actuator ctrlrange, and actuator forcerange; explicit "true" still clamps.
    xml = """<mujoco>
      <compiler angle="radian" autolimits="true"/>
      <worldbody><body name="base"><freejoint/>
        <body name="b_j0"><joint name="j_zero_auto" type="hinge" range="0 0"/></body>
        <body name="b_j5"><joint name="j_eq_auto" type="hinge" limited="auto" range="5 5"/></body>
        <body name="b_jt"><joint name="j_eq_true" type="hinge" limited="true" range="5 5"/></body>
      </body></worldbody>
      <actuator>
        <motor name="m_auto" joint="j_zero_auto" ctrlrange="0 0" forcerange="0 0"/>
        <motor name="m_eq" joint="j_eq_auto" ctrllimited="auto" ctrlrange="5 5" forcelimited="auto" forcerange="5 5"/>
        <motor name="m_true" joint="j_eq_true" ctrllimited="true" ctrlrange="0 0" forcelimited="true" forcerange="0 0"/>
      </actuator>
    </mujoco>"""
    tr = _translate_xml(tmp_path, xml, actuators=["m_auto", "m_eq", "m_true"])
    joints_xml = {
        j.attrib["name"]: j for j in ET.fromstring(tr.sdf).findall(".//joint")
    }
    assert float(joints_xml["j_zero_auto"].findtext("./axis/limit/lower")) == -1e6
    assert float(joints_xml["j_zero_auto"].findtext("./axis/limit/upper")) == 1e6
    assert float(joints_xml["j_zero_auto"].findtext("./axis/limit/effort")) == 1e6
    assert float(joints_xml["j_eq_auto"].findtext("./axis/limit/lower")) == -1e6
    assert float(joints_xml["j_eq_auto"].findtext("./axis/limit/upper")) == 1e6
    assert float(joints_xml["j_eq_auto"].findtext("./axis/limit/effort")) == 1e6
    assert float(joints_xml["j_eq_true"].findtext("./axis/limit/lower")) == 5.0
    assert float(joints_xml["j_eq_true"].findtext("./axis/limit/upper")) == 5.0
    assert float(joints_xml["j_eq_true"].findtext("./axis/limit/effort")) == 0.0

    acts = {a["name"]: a for a in tr.actuators}
    assert acts["m_auto"]["ctrllimited"] is False
    assert acts["m_auto"]["forcelimited"] is False
    assert acts["m_eq"]["ctrllimited"] is False
    assert acts["m_eq"]["forcelimited"] is False
    assert acts["m_true"]["ctrllimited"] is True
    assert acts["m_true"]["ctrlrange"] == [0.0, 0.0]
    assert acts["m_true"]["forcelimited"] is True
    assert acts["m_true"]["forcerange"] == [0.0, 0.0]


def test_compiler_rejects_unsupported_physics_attrs_and_fixes_effort_and_exclude(
    tmp_path,
):
    import xml.etree.ElementTree as ET

    bad_compilers = [
        'coordinate="global"',
        'inertiafromgeom="true"',
        'balanceinertia="true"',
        'fusestatic="true"',
        'alignfree="true"',
        'boundmass="0.01"',
        'boundmass="-1"',
        'boundinertia="0.01"',
        'settotalmass="5.0"',
    ]
    for attr in bad_compilers:
        xml = (
            f"<mujoco><compiler {attr}/>"
            '<worldbody><body name="base"><freejoint/></body></worldbody></mujoco>'
        )
        with pytest.raises(ValueError, match="compiler"):
            _translate_xml(tmp_path, xml)

    # Defaults and harmless asset attributes (including meshdir) stay accepted.
    ok_xml = (
        '<mujoco><compiler coordinate="local" inertiafromgeom="auto" '
        'balanceinertia="false" fusestatic="false" alignfree="false" '
        'boundmass="0" boundinertia="0" settotalmass="-1" meshdir="assets/"/>'
        '<worldbody><body name="base"><freejoint/></body></worldbody></mujoco>'
    )
    _translate_xml(tmp_path, ok_xml)

    # Cancellation interval [-1e308, 0] + [0, 1e308] must not spuriously overflow.
    cancel_xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<body name="w"><joint name="j" type="hinge" axis="0 0 1"/></body>'
        "</body></worldbody><actuator>"
        '<motor name="a1" joint="j" forcerange="-1e308 0"/>'
        '<motor name="a2" joint="j" forcerange="0 1e308"/>'
        "</actuator></mujoco>"
    )
    tr_cancel = _translate_xml(tmp_path, cancel_xml, actuators=["a1", "a2"])
    j_el = ET.fromstring(tr_cancel.sdf).find(".//joint[@name='j']")
    assert float(j_el.findtext("./axis/limit/effort")) == pytest.approx(1e308)

    # <contact><exclude> strips XML whitespace around body1/body2.
    exc_xml = (
        '<mujoco><worldbody><body name="base"><freejoint/>'
        '<geom name="g" type="sphere" size="0.1"/>'
        "</body></worldbody>"
        '<contact><exclude body1=" world " body2="\tbase\n"/></contact></mujoco>'
    )
    tr_exc = _translate_xml(tmp_path, exc_xml)
    assert tr_exc.colliders == ()


def test_principal_axes_descending_and_root_model_file_bounds(tmp_path, monkeypatch):
    from livingproof_sim_gazebo import mjcf_to_sdf
    from livingproof_sim_gazebo.mjcf_to_sdf import ContractValidationError

    # 1. Diagonal and off-diagonal inertia tensors yield right-handed eigenvectors
    # ordered by descending eigenvalue (matching MuJoCo mju_eig3).
    cases = (
        (1.0, 2.0, 3.0, 0.0, 0.0, 0.0),
        (2.0, 3.0, 4.0, 0.5, 0.2, 0.3),
        (5.0, 3.0, 4.0, 1.0, -0.5, 0.8),
        (2.0, 2.0, 2.0, 0.3, -0.4, 0.5),
    )
    for ixx, iyy, izz, ixy, ixz, iyz in cases:
        w, x, y, z = mjcf_to_sdf._principal_axes_quat(ixx, iyy, izz, ixy, ixz, iyz)
        r = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
        det = (
            r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
            - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
            + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
        )
        assert det == pytest.approx(1.0, abs=1e-12)
        inertia = [[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]]
        ir = [
            [sum(inertia[i][k] * r[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]
        d = [
            [sum(r[k][i] * ir[k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]
        assert abs(d[0][1]) < 1e-11
        assert abs(d[0][2]) < 1e-11
        assert abs(d[1][2]) < 1e-11
        assert d[0][0] >= d[1][1] - 1e-12
        assert d[1][1] >= d[2][2] - 1e-12

    # 2. Root MJCF path is read via read_regular_file_bytes (bounded, non-blocking).
    model_path = tmp_path / "oversized.xml"
    model_path.write_text("<mujoco/>", encoding="utf-8")
    monkeypatch.setattr(mjcf_to_sdf, "MAX_JSON_FILE_BYTES", 4)
    with pytest.raises(ContractValidationError, match="cannot read robot model file"):
        mjcf_to_sdf.translate_robot(
            {
                "format": "mjcf",
                "path": str(model_path),
                "sha256": "0" * 64,
                "base_body": "base",
                "actuators": [],
                "sensors": [],
            }
        )


def test_mjcf_fromto_pairs_keyframe_include_defaults_and_actuator_tags(
    tmp_path, monkeypatch
):
    import errno
    import hashlib
    import os
    import xml.etree.ElementTree as ET

    from livingproof_sim import ContractValidationError

    from livingproof_sim_gazebo import mjcf_to_sdf

    def _model(path):
        return {
            "format": "mjcf",
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "base_body": "base",
            "actuators": [],
            "sensors": [],
        }

    # 1. Omitted <geom type> defaults to sphere (matching MuJoCo reference): direct fromto is skipped
    #    and inherited <default><geom fromto="..."/></default> drops fromto unless type="capsule" is explicit.
    fromto_xml = """<mujoco>
      <default>
        <default class="ft">
          <geom fromto="0 0 0 0 0 1" size="0.05"/>
        </default>
        <default class="sph">
          <geom type="sphere"/>
        </default>
      </default>
      <worldbody>
        <body name="base" pos="0 0 1.0">
          <freejoint/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
          <geom name="direct_ft_omitted" fromto="0 0 0 0 0 0.4" size="0.03"/>
          <geom name="default_ft_omitted" class="ft"/>
          <geom name="direct_ft_cap" type="capsule" fromto="0 0 0 0 0 0.4" size="0.03"/>
          <geom name="default_ft_cap" class="ft" type="capsule"/>
          <geom name="box_override" class="ft" type="box" size="0.1 0.2 0.3"/>
          <geom name="pos_override" class="ft" pos="0 0 0.2" size="0.04"/>
          <geom name="sph_skipped" class="sph" fromto="0 0 0 0 0 0.5" size="0.02"/>
        </body>
      </worldbody>
    </mujoco>"""
    tr_ft = _translate_xml(tmp_path, fromto_xml)
    by_name = {c["name"]: c for c in tr_ft.colliders}
    assert set(by_name) == {
        "default_ft_omitted",
        "direct_ft_cap",
        "default_ft_cap",
        "box_override",
        "pos_override",
    }
    assert by_name["default_ft_omitted"]["shape"] == "sphere"
    assert by_name["default_ft_omitted"]["params"] == {"radius": 0.05}
    assert by_name["direct_ft_cap"]["shape"] == "capsule"
    assert by_name["direct_ft_cap"]["params"] == {"radius": 0.03, "length": 0.4}
    assert by_name["default_ft_cap"]["shape"] == "capsule"
    assert by_name["default_ft_cap"]["params"] == {"radius": 0.05, "length": 1.0}
    assert by_name["box_override"]["shape"] == "box"
    assert by_name["box_override"]["params"] == {"size": [0.2, 0.4, 0.6]}
    assert by_name["pos_override"]["shape"] == "sphere"
    assert by_name["pos_override"]["local_pos"] == pytest.approx([0.0, 0.0, 0.2])

    # 2. External <contact><pair> ignores dynamic non-robot <body> partners, keeps static ones, and rejects conflicting friction.
    non_robot_pair_xml = """<mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="0 0 0.01"/>
        <body name="other_bot">
          <geom name="other_g" type="box" size="1 1 1"/>
          <freejoint/>
        </body>
        <body name="static_env">
          <geom name="env_g" type="box" size="1 1 1"/>
          <body name="movable_child">
            <joint name="mc_j" type="hinge" axis="0 0 1"/>
            <geom name="mc_g" type="box" size="0.2 0.2 0.2"/>
          </body>
        </body>
        <body name="base" pos="0 0 0.5">
          <freejoint/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
          <geom name="foot_dyn" type="sphere" size="0.05" contype="4" conaffinity="0"/>
          <geom name="foot_mc" type="sphere" size="0.05" contype="4" conaffinity="0"/>
          <geom name="foot_env" type="sphere" size="0.05" contype="4" conaffinity="0"/>
          <geom name="foot_floor" type="sphere" size="0.05" contype="4" conaffinity="0"/>
          <geom name="foot_ext" type="sphere" size="0.05" contype="4" conaffinity="0"/>
        </body>
      </worldbody>
      <contact>
        <pair geom1="foot_dyn" geom2="other_g" friction="0.3 0.4"/>
        <pair geom1="foot_mc" geom2="mc_g" friction="0.3 0.4"/>
        <pair geom1="foot_env" geom2="env_g" friction="0.4 0.45"/>
        <pair geom1="foot_floor" geom2="floor"/>
        <pair geom1="foot_floor" geom2="scene_ramp" friction="0.6 0.6 0.005"/>
        <pair geom1="scene_floor" geom2="foot_floor" friction="0.6"/>
        <pair geom1="foot_ext" geom2="scene_floor" friction="0.7 0.5"/>
        <pair geom1="foot_ext" geom2="floor"/>
      </contact>
    </mujoco>"""
    tr_pair = _translate_xml(tmp_path, non_robot_pair_xml)
    cols = {c["name"] for c in tr_pair.colliders}
    assert cols == {"foot_env", "foot_floor", "foot_ext"}
    sdf_root = ET.fromstring(tr_pair.sdf)
    for gname, exp_mu, exp_mu2 in (
        ("foot_env", 0.4, 0.45),
        ("foot_floor", 0.6, 0.6),
        ("foot_ext", 0.7, 0.5),
    ):
        assert float(
            sdf_root.findtext(f".//collision[@name='{gname}']/surface/friction/ode/mu")
        ) == pytest.approx(exp_mu)
        assert float(
            sdf_root.findtext(f".//collision[@name='{gname}']/surface/friction/ode/mu2")
        ) == pytest.approx(exp_mu2)

    conflict_pair_xml = """<mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="0 0 0.01"/>
        <body name="base" pos="0 0 0.5">
          <freejoint/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
          <geom name="foot" type="sphere" size="0.05" contype="4" conaffinity="0"/>
        </body>
      </worldbody>
      <contact>
        <pair geom1="foot" geom2="floor" friction="0.3 0.4"/>
        <pair geom1="other_world_geom" geom2="foot" friction="0.8 0.8"/>
      </contact>
    </mujoco>"""
    with pytest.raises(ValueError, match="conflicting friction values"):
        _translate_xml(tmp_path, conflict_pair_xml)

    # 3. Keyframe omitting qpos defaults to model qpos0 (and composes with start_pose) while applying ctrl.
    kf_xml = """<mujoco>
      <worldbody>
        <body name="base" pos="0.2 -0.3 0.8">
          <freejoint/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
          <body name="arm">
            <joint name="j1" type="hinge" axis="0 1 0" range="-1 1"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="m1" joint="j1"/>
      </actuator>
      <keyframe>
        <key name="home" ctrl="1.25"/>
        <key name="empty_qpos" qpos="" ctrl="0.5"/>
        <key name="ws_qpos" qpos="   " ctrl="0.5"/>
      </keyframe>
    </mujoco>"""
    tr_kf = _translate_xml(
        tmp_path,
        kf_xml,
        keyframe="home",
        actuators=["m1"],
        start_pose=[1.0, 2.0, 0.5, 0.0],
    )
    assert tr_kf.base_pose == pytest.approx((1.0, 2.0, 1.3, 1.0, 0.0, 0.0, 0.0))
    assert tr_kf.initial_joint_positions == pytest.approx({"j1": 0.0})
    assert tr_kf.initial_actuator_targets == pytest.approx({"m1": 1.25})
    for bad_kf in ("empty_qpos", "ws_qpos"):
        with pytest.raises(ContractValidationError, match="qpos too short"):
            _translate_xml(tmp_path, kf_xml, keyframe=bad_kf, actuators=["m1"])

    # 4. Unknown <actuator> child tags fail; valid unrequested MuJoCo 3.x tags (including plugin) preserve ctrl indices.
    bogus_act_xml = """<mujoco>
      <worldbody>
        <body name="base"><freejoint/>
          <body name="arm"><joint name="j1" type="hinge" axis="0 1 0"/></body>
        </body>
      </worldbody>
      <actuator>
        <bogus/>
        <motor name="m1" joint="j1"/>
      </actuator>
      <keyframe><key name="k" ctrl="0 1.5"/></keyframe>
    </mujoco>"""
    with pytest.raises(ContractValidationError, match="Unknown MJCF <actuator>"):
        _translate_xml(tmp_path, bogus_act_xml, keyframe="k", actuators=["m1"])

    valid_unreq_act_xml = """<mujoco>
      <worldbody>
        <body name="base"><freejoint/>
          <body name="arm"><joint name="j1" type="hinge" axis="0 1 0"/></body>
        </body>
      </worldbody>
      <actuator>
        <damper name="d1" joint="j1"/>
        <plugin name="pl1" instance="custom_act"/>
        <dcmotor name="dc1" joint="j1"/>
        <pid name="pid1" joint="j1"/>
        <orientation name="ori1" joint="j1"/>
        <motor name="m1" joint="j1"/>
      </actuator>
      <keyframe><key name="k" ctrl="0.1 0.2 0.3 0.4 0.5 1.5"/></keyframe>
    </mujoco>"""
    tr_act = _translate_xml(
        tmp_path, valid_unreq_act_xml, keyframe="k", actuators=["m1"]
    )
    assert tr_act.initial_actuator_targets == pytest.approx({"m1": 1.5})

    # 5. <include> checks raw segments in both dir_fd and fallback modes without leaking FDs.
    inc_dir = tmp_path / "inc_model"
    real_sub = tmp_path / "real_sub"
    real_sub.mkdir()
    inc_dir.mkdir()
    shared_dir = tmp_path / "shared"
    shared_dir.mkdir()
    part_xml = (
        '<mujocoinclude><worldbody><body name="base"><freejoint/>'
        "</body></worldbody></mujocoinclude>"
    )
    (real_sub / "part.xml").write_text(part_xml, encoding="utf-8")
    (shared_dir / "part.xml").write_text(part_xml, encoding="utf-8")
    nested_part = inc_dir / "nested_leaf.xml"
    nested_part.write_text(part_xml, encoding="utf-8")
    nested_wrap = shared_dir / "nested.xml"
    nested_wrap.write_text(
        '<mujocoinclude><include file="../inc_model/nested_leaf.xml"/></mujocoinclude>',
        encoding="utf-8",
    )
    (inc_dir / "part.xml").write_text(part_xml, encoding="utf-8")
    (inc_dir / "sub_link").symlink_to(real_sub)

    error_cases = (
        ("sub_link/part.xml", errno.ELOOP),
        ("sub_link/", errno.ELOOP),
        ("missing/", errno.ENOENT),
        ("part.xml/", errno.ENOTDIR),
        ("part.xml/.", errno.ENOTDIR),
        ("../shared/", errno.EISDIR),
        ("../shared/.", errno.EISDIR),
        (".", errno.EISDIR),
    )

    def _run_include_matrix() -> None:
        for inc_file, expected_errno in error_cases:
            wrapper = inc_dir / "wrapper_case.xml"
            wrapper.write_text(
                f'<mujoco><include file="{inc_file}"/></mujoco>', encoding="utf-8"
            )
            with pytest.raises(OSError) as exc_info:
                mjcf_to_sdf.translate_robot(_model(wrapper))
            assert exc_info.value.errno == expected_errno, (
                f"{inc_file!r}: expected errno {expected_errno}, got {exc_info.value.errno}"
            )
        wrapper_rel_parent = inc_dir / "wrapper_rel_parent.xml"
        wrapper_rel_parent.write_text(
            '<mujoco><include file="../shared/nested.xml"/></mujoco>', encoding="utf-8"
        )
        tr_rel = mjcf_to_sdf.translate_robot(_model(wrapper_rel_parent))
        assert tr_rel.base_body == "base"

    fds_before = (
        set(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else None
    )
    _run_include_matrix()
    with monkeypatch.context() as mp:
        mp.setattr(mjcf_to_sdf, "_SUPPORTS_INCLUDE_DIR_FD", False)
        _run_include_matrix()
    if fds_before is not None:
        assert set(os.listdir("/proc/self/fd")) == fds_before

    # Resolved identity mismatch during open raises ELOOP (simulated concurrent directory swap).
    if mjcf_to_sdf._SUPPORTS_INCLUDE_DIR_FD:
        real_stat = os.stat
        swapped_path = (shared_dir / "part.xml").resolve()
        wrapper_swap = inc_dir / "wrapper_swap.xml"
        wrapper_swap.write_text(
            '<mujoco><include file="../shared/part.xml"/></mujoco>', encoding="utf-8"
        )

        def _fake_stat(p, *args, **kwargs):
            st = real_stat(p, *args, **kwargs)
            if os.fspath(p) == os.fspath(swapped_path):
                return os.stat_result(
                    (
                        st.st_mode,
                        st.st_ino + 1,
                        st.st_dev,
                        st.st_nlink,
                        st.st_uid,
                        st.st_gid,
                        st.st_size,
                        st.st_atime,
                        st.st_mtime,
                        st.st_ctime,
                    )
                )
            return st

        with monkeypatch.context() as mp:
            mp.setattr(mjcf_to_sdf.os, "stat", _fake_stat)
            with pytest.raises(OSError) as exc_swap:
                mjcf_to_sdf.translate_robot(_model(wrapper_swap))
            assert exc_swap.value.errno == errno.ELOOP


def test_mjcf_recursion_compiler_defaults_inertial_geom_actuator_and_pair_hardening(
    tmp_path,
):
    from livingproof_sim_gazebo import mjcf_to_sdf
    from livingproof_sim_gazebo.mjcf_to_sdf import ContractValidationError

    # 1. Deep XML, <default>, and <body> nesting (> Python recursion limit 1000).
    depth = 1200
    deep_xml = (
        "<mujoco>"
        + "<a>" * depth
        + "</a>" * depth
        + '<worldbody><body name="base"><freejoint/></body></worldbody></mujoco>'
    )
    _translate_xml(tmp_path, deep_xml)

    deep_default_xml = (
        "<mujoco>"
        + "".join(f'<default class="d{i}">' for i in range(depth))
        + '<geom size="0.1"/>'
        + "</default>" * depth
        + '<worldbody><body name="base"><freejoint/>'
        f'<geom name="g" class="d{depth - 1}" type="sphere"/>'
        "</body></worldbody></mujoco>"
    )
    tr_def = _translate_xml(tmp_path, deep_default_xml)
    assert tr_def.colliders[0]["params"]["radius"] == pytest.approx(0.1)

    deep_body_xml = (
        "<mujoco><worldbody>"
        + '<body name="base"><freejoint/>'
        + "".join(
            f'<body name="b{i}"><joint name="j{i}" type="hinge" axis="0 1 0"/>'
            for i in range(depth)
        )
        + "</body>" * (depth + 1)
        + "</worldbody>"
        f'<keyframe><key name="k" qpos="0 0 0 1 0 0 0 {" ".join(["0"] * depth)}"/></keyframe>'
        "</mujoco>"
    )
    tr_body = _translate_xml(tmp_path, deep_body_xml, keyframe="k")
    assert len(tr_body.joints) == depth

    deep_base_xml = (
        "<mujoco><worldbody>"
        + "".join(f'<body name="anc{i}">' for i in range(depth))
        + '<body name="base"><freejoint/></body>'
        + "</body>" * depth
        + "</worldbody></mujoco>"
    )
    tr_base = _translate_xml(tmp_path, deep_base_xml)
    assert tr_base.base_pose == (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)

    # 2. Per-element <compiler> syntax/domain validation and non-root rejection.
    masked_invalid = [
        ('<compiler angle="bogus"/>', '<compiler angle="radian"/>', "compiler angle"),
        ('<compiler eulerseq="BAD"/>', '<compiler eulerseq="xyz"/>', "eulerseq"),
        (
            '<compiler autolimits="maybe"/>',
            '<compiler autolimits="true"/>',
            "autolimits",
        ),
        (
            '<compiler coordinate="bogus"/>',
            '<compiler coordinate="local"/>',
            "coordinate",
        ),
        (
            '<compiler inertiafromgeom="bogus"/>',
            '<compiler inertiafromgeom="false"/>',
            "inertiafromgeom",
        ),
        (
            '<compiler balanceinertia="maybe"/>',
            '<compiler balanceinertia="false"/>',
            "balanceinertia",
        ),
        ('<compiler boundmass="-1"/>', '<compiler boundmass="0"/>', "boundmass"),
        (
            '<compiler boundinertia="nan"/>',
            '<compiler boundinertia="0"/>',
            "boundinertia",
        ),
        (
            '<compiler settotalmass="nan"/>',
            '<compiler settotalmass="-1"/>',
            "settotalmass",
        ),
    ]
    for first, second, match in masked_invalid:
        xml = (
            f"<mujoco>{first}{second}"
            '<worldbody><body name="base"><freejoint/></body></worldbody></mujoco>'
        )
        with pytest.raises(ValueError, match=match):
            _translate_xml(tmp_path, xml)

    # Valid-in-MuJoCo unsupported flags reset by a later <compiler> remain accepted.
    override_xml = (
        '<mujoco><compiler coordinate="global" inertiafromgeom="true" '
        'balanceinertia="true" fusestatic="true" alignfree="true" '
        'boundmass="0.01" boundinertia="0.01" settotalmass="5.0"/>'
        '<compiler coordinate="local" inertiafromgeom="false" '
        'balanceinertia="false" fusestatic="false" alignfree="false" '
        'boundmass="0" boundinertia="0" settotalmass="-1"/>'
        '<worldbody><body name="base"><freejoint/></body></worldbody></mujoco>'
    )
    _translate_xml(tmp_path, override_xml)

    bad_inc = tmp_path / "nested_compiler.xml"
    bad_inc.write_text(
        '<mujocoinclude><compiler angle="bogus"/><body name="base"><freejoint/></body></mujocoinclude>',
        encoding="utf-8",
    )
    non_root_comp = (
        '<mujoco><worldbody><include file="nested_compiler.xml"/></worldbody></mujoco>'
    )
    with pytest.raises(ValueError, match="direct child of <mujoco>"):
        _translate_xml(tmp_path, non_root_comp)

    # 3. Unknown childclass on <body> and class on <site>/unnamed <sensor>.
    unknown_class_cases = [
        '<mujoco><worldbody><body name="base" childclass="missing"><freejoint/></body></worldbody></mujoco>',
        '<mujoco><default class="ok"><geom size="0.1"/></default><worldbody><body name="base" childclass="missing"><freejoint/><geom name="g" class="ok" type="sphere"/></body></worldbody></mujoco>',
        '<mujoco><worldbody><body name="other" childclass="missing"/><body name="base"><freejoint/></body></worldbody></mujoco>',
        '<mujoco><worldbody><site name="ws" class="missing"/><body name="base"><freejoint/></body></worldbody></mujoco>',
        '<mujoco><worldbody><body name="base"><freejoint/><site class="missing"/></body></worldbody></mujoco>',
        '<mujoco><worldbody><body name="base"><freejoint/><site name="s1"/></body></worldbody><sensor><gyro class="missing" site="s1"/></sensor></mujoco>',
    ]
    for xml in unknown_class_cases:
        with pytest.raises(ValueError, match="Unknown MJCF default class 'missing'"):
            _translate_xml(tmp_path, xml)

    # 4. Non-joint actuator transmission attributes and lengthrange validation.
    for attr in (
        'tendon="t1"',
        'site="s1"',
        'refsite="rs1"',
        'slidersite="ss1"',
        'cranklength="0.2"',
        'body="arm"',
        'jointinparent="jp"',
    ):
        xml = (
            '<mujoco><worldbody><body name="base"><freejoint/>'
            '<body name="arm"><joint name="j1" type="hinge" axis="0 1 0"/></body>'
            "</body></worldbody><actuator>"
            f'<motor name="m" joint="j1" {attr}/>'
            "</actuator></mujoco>"
        )
        with pytest.raises(ContractValidationError, match="transmission attribute"):
            _translate_xml(tmp_path, xml, actuators=["m"])

    # Inherited from <default> and without joint attribute also fail clearly.
    inh_trn_xml = (
        '<mujoco><default><general tendon="t_def"/></default>'
        '<worldbody><body name="base"><freejoint/>'
        '<body name="arm"><joint name="j1" type="hinge" axis="0 1 0"/></body>'
        '</body></worldbody><actuator><motor name="m"/></actuator></mujoco>'
    )
    with pytest.raises(ContractValidationError, match="transmission attribute"):
        _translate_xml(tmp_path, inh_trn_xml, actuators=["m"])

    for bad_lr in ("5 -5", "nan 1", "1"):
        lr_xml = (
            '<mujoco><worldbody><body name="base"><freejoint/>'
            '<body name="arm"><joint name="j1" type="hinge" axis="0 1 0"/></body>'
            f'</body></worldbody><actuator><motor name="m" joint="j1" lengthrange="{bad_lr}"/>'
            "</actuator></mujoco>"
        )
        with pytest.raises(ValueError, match="lengthrange|expected 2 numbers"):
            _translate_xml(tmp_path, lr_xml, actuators=["m"])

    ok_lr_xml = (
        '<mujoco><worldbody><body name="base"><freejoint/>'
        '<body name="arm"><joint name="j1" type="hinge" axis="0 1 0"/></body>'
        '</body></worldbody><actuator><motor name="m" joint="j1" lengthrange="0 1"/>'
        "</actuator></mujoco>"
    )
    _translate_xml(tmp_path, ok_lr_xml, actuators=["m"])

    # 5. Actuator cannot bind to synthesized unnamed joint name.
    synth_xml = (
        '<mujoco><worldbody><body name="base"><freejoint/>'
        '<body name="arm"><joint type="hinge" axis="0 1 0"/></body>'
        '</body></worldbody><actuator><motor name="m" joint="arm_joint"/></actuator></mujoco>'
    )
    with pytest.raises(ContractValidationError, match="actuator 'm' not found"):
        _translate_xml(tmp_path, synth_xml, actuators=["m"])

    # 6. Duplicate <inertial> elements fail translation.
    dup_inertial_xml = (
        '<mujoco><worldbody><body name="base"><freejoint/>'
        '<inertial pos="0 0 0" mass="1" diaginertia="1 1 1"/>'
        '<inertial pos="nan 0 0" mass="-5" diaginertia="-1 -1 -1"/>'
        "</body></worldbody></mujoco>"
    )
    with pytest.raises(ContractValidationError, match="duplicate MJCF <inertial>"):
        _translate_xml(tmp_path, dup_inertial_xml)

    # 7. Missing geom size fails instead of defaulting to 0.01.
    for geom_xml in (
        '<geom name="g" type="sphere"/>',
        '<geom name="g"/>',
        '<geom name="g" type="capsule" fromto="0 0 0 0 0 1"/>',
        '<geom name="g" type="cylinder" fromto="0 0 0 0 0 1"/>',
    ):
        xml = f'<mujoco><worldbody><body name="base"><freejoint/>{geom_xml}</body></worldbody></mujoco>'
        with pytest.raises(ValueError, match="requires a radius size value"):
            _translate_xml(tmp_path, xml)

    # 8. Symlinked root model resolves relative <include> against target directory.
    real_dir = tmp_path / "real"
    link_dir = tmp_path / "link"
    real_dir.mkdir()
    link_dir.mkdir()
    (real_dir / "part.xml").write_text(
        '<mujocoinclude><geom name="g" type="sphere" size="0.05"/></mujocoinclude>',
        encoding="utf-8",
    )
    real_main = real_dir / "main.xml"
    real_main.write_text(
        '<mujoco><worldbody><body name="base"><freejoint/><include file="part.xml"/></body></worldbody></mujoco>',
        encoding="utf-8",
    )
    link_main = link_dir / "main.xml"
    link_main.symlink_to(real_main)
    sha = hashlib.sha256(real_main.read_bytes()).hexdigest()
    tr_sym = mjcf_to_sdf.translate_robot(
        {
            "format": "mjcf",
            "path": str(link_main),
            "sha256": sha,
            "base_body": "base",
            "actuators": [],
            "sensors": [],
        }
    )
    assert [c["name"] for c in tr_sym.colliders] == ["g"]

    # 9. <contact><pair> strips XML whitespace on geom1/geom2.
    pair_ws_xml = (
        '<mujoco><worldbody><geom name="floor" type="plane" size="1 1 0.1"/>'
        '<body name="base"><freejoint/>'
        '<geom name="foot" type="sphere" size="0.1" contype="4" conaffinity="0"/>'
        "</body></worldbody>"
        '<contact><pair geom1=" foot " geom2="\tfloor\n" friction="0.6"/>'
        '<exclude body1=" world " body2=" base "/></contact></mujoco>'
    )
    tr_pair_ws = _translate_xml(tmp_path, pair_ws_xml)
    assert [c["name"] for c in tr_pair_ws.colliders] == ["foot"]

    # 10. Sensor name inherits from <default> (lookup and duplicate check).
    sensor_def_xml = (
        '<mujoco><default><default class="sc"><rangefinder name="rf_def" site="s1"/></default></default>'
        '<worldbody><body name="base"><freejoint/><site name="s1"/></body></worldbody>'
        '<sensor><rangefinder class="sc"/></sensor></mujoco>'
    )
    tr_sdef = _translate_xml(tmp_path, sensor_def_xml, sensors=["rf_def"])
    assert [s["name"] for s in tr_sdef.sensors] == ["rf_def"]

    sensor_dup_xml = (
        '<mujoco><default><default class="sc"><rangefinder name="rf_def" site="s1"/></default></default>'
        '<worldbody><body name="base"><freejoint/><site name="s1"/></body></worldbody>'
        '<sensor><rangefinder class="sc"/><rangefinder class="sc"/></sensor></mujoco>'
    )
    with pytest.raises(ContractValidationError, match="duplicate MJCF sensor name"):
        _translate_xml(tmp_path, sensor_dup_xml)


def test_include_validation_before_io_and_worldbody_sites(tmp_path, monkeypatch):
    import builtins
    import os
    import xml.etree.ElementTree as ET
    from pathlib import Path

    from livingproof_sim_gazebo import mjcf_to_sdf

    def _forbid_io(*_args, **_kwargs):
        raise AssertionError("filesystem access must not happen before include checks")

    monkeypatch.setattr(os, "open", _forbid_io)
    monkeypatch.setattr(os, "lstat", _forbid_io)
    monkeypatch.setattr(os, "stat", _forbid_io)
    monkeypatch.setattr(builtins, "open", _forbid_io)
    monkeypatch.setattr(Path, "resolve", _forbid_io)

    # 1. Unknown <include> attributes, children, text, and missing file fail before I/O.
    bad_attr = ET.fromstring('<mujoco><include file="missing.xml" extra="1"/></mujoco>')
    with pytest.raises(ValueError, match="unsupported attribute"):
        mjcf_to_sdf._expand_includes(bad_attr, tmp_path)

    bad_child = ET.fromstring(
        '<mujoco><include file="missing.xml"><site name="s"/></include></mujoco>'
    )
    with pytest.raises(ValueError, match="cannot have child elements"):
        mjcf_to_sdf._expand_includes(bad_child, tmp_path)

    bad_text = ET.fromstring(
        '<mujoco><include file="missing.xml">junk</include></mujoco>'
    )
    with pytest.raises(ValueError, match="cannot contain text"):
        mjcf_to_sdf._expand_includes(bad_text, tmp_path)

    for ws_ch in ("\u00a0", "\u2003", "\u0085", "\u3000"):
        bad_ws = ET.fromstring(
            f'<mujoco><include file="missing.xml">{ws_ch}</include></mujoco>'
        )
        with pytest.raises(ValueError, match="cannot contain text"):
            mjcf_to_sdf._expand_includes(bad_ws, tmp_path)

    # ASCII XML whitespace inside <include> remains allowed (reaches filesystem lookup).
    ok_ws = ET.fromstring(
        '<mujoco><include file="missing.xml"> \t\r\n</include></mujoco>'
    )
    with pytest.raises(AssertionError, match="filesystem access must not happen"):
        mjcf_to_sdf._expand_includes(ok_ws, tmp_path)

    missing_file = ET.fromstring('<mujoco><include file=""/></mujoco>')
    with pytest.raises(ValueError, match="missing file attribute"):
        mjcf_to_sdf._expand_includes(missing_file, tmp_path)

    # 2. Nesting depth and include-count limits fail before filesystem access.
    depth_root = ET.fromstring('<mujoco><include file="missing.xml"/></mujoco>')
    with pytest.raises(ValueError, match="include nesting exceeds limit"):
        mjcf_to_sdf._expand_includes(
            depth_root, tmp_path, _depth=mjcf_to_sdf._MAX_INCLUDE_DEPTH
        )

    count_root = ET.fromstring('<mujoco><include file="missing.xml"/></mujoco>')
    with pytest.raises(ValueError, match="include count exceeds limit"):
        mjcf_to_sdf._expand_includes(
            count_root,
            tmp_path,
            _state={"files": mjcf_to_sdf._MAX_INCLUDE_FILES, "elements": 2},
        )
    monkeypatch.undo()

    # 3. <worldbody><site> is indexed with link=None and usable as sensor target/ref,
    #    including class inheritance, degree angles, and inherited fromto stripping.
    wb_site_xml = """<mujoco>
      <compiler angle="degree"/>
      <default>
        <site pos="1.0 2.0 3.0"/>
        <default class="ft">
          <site fromto="0 0 0 0 0 2"/>
        </default>
      </default>
      <worldbody>
        <site name="ws_origin"/>
        <site name="ws_bar" class="ft" type="sphere"/>
        <site name="ws_rot" pos="0 0 0" euler="0 0 90"/>
        <site name="ws_fromto" fromto="1 0 0 3 0 0"/>
        <body name="base" pos="0 0 0.5">
          <freejoint/>
          <site name="bs" pos="0.1 0.0 0.0"/>
        </body>
      </worldbody>
      <sensor>
        <framepos name="p_world" objtype="site" objname="ws_origin"/>
        <framepos name="p_rel" objtype="site" objname="bs" reftype="site" refname="ws_bar"/>
        <framequat name="q_world" objtype="site" objname="ws_rot"/>
        <framepos name="p_fromto" objtype="site" objname="ws_fromto"/>
        <framequat name="q_fromto" objtype="site" objname="ws_fromto"/>
      </sensor>
    </mujoco>"""
    tr = _translate_xml(
        tmp_path,
        wb_site_xml,
        sensors=["p_world", "p_rel", "q_world", "p_fromto", "q_fromto"],
    )
    sensors = {s["name"]: s for s in tr.sensors}
    assert sensors["p_world"]["link"] is None
    assert sensors["p_world"]["local_pos"] == pytest.approx([1.0, 2.0, 3.0])
    assert sensors["p_world"]["local_quat"] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert sensors["p_rel"]["link"] == "base"
    assert sensors["p_rel"]["ref"]["link"] is None
    assert sensors["p_rel"]["ref"]["local_pos"] == pytest.approx([1.0, 2.0, 3.0])
    assert sensors["q_world"]["link"] is None
    assert sensors["q_world"]["local_quat"] == pytest.approx(
        [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    )
    assert sensors["p_fromto"]["link"] is None
    assert sensors["p_fromto"]["local_pos"] == pytest.approx([2.0, 0.0, 0.0])
    assert sensors["q_fromto"]["link"] is None
    assert sensors["q_fromto"]["local_quat"] == pytest.approx(
        [math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0]
    )

    # 4. Invalid <worldbody><site> fails loudly via the shared helper.
    bad_wb_site = (
        '<mujoco><worldbody><site name="ws_bad" type="sphere" fromto="0 0 0 1 0 0"/>'
        '<body name="base"><freejoint/></body></worldbody></mujoco>'
    )
    with pytest.raises(ValueError, match="cannot use fromto"):
        _translate_xml(tmp_path, bad_wb_site)


def test_pair_verbatim_whitespace_name_and_worker_type_guards(tmp_path) -> None:
    """Match verbatim whitespace-padded geom names and reject coerced worker types."""
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker

    # 1. Verbatim whitespace-padded geom name matches its <pair> entry.
    padded_xml = (
        '<mujoco><worldbody><geom name="floor" type="plane" size="1 1 0.1"/>'
        '<body name="base"><freejoint/>'
        '<geom name=" foot " type="sphere" size="0.1" contype="4" conaffinity="0"/>'
        "</body></worldbody>"
        '<contact><pair geom1=" foot " geom2="floor" friction="0.6 0.5"/></contact></mujoco>'
    )
    tr_padded = _translate_xml(tmp_path, padded_xml)
    assert [c["name"] for c in tr_padded.colliders] == [" foot "]
    assert "<mu>0.6</mu>" in tr_padded.sdf
    assert "<mu2>0.5</mu2>" in tr_padded.sdf

    # 2. When both " foot " and "foot" exist, geom1=" foot " selects " foot " verbatim.
    both_xml = (
        '<mujoco><worldbody><geom name="floor" type="plane" size="1 1 0.1"/>'
        '<body name="base"><freejoint/>'
        '<geom name="foot" type="sphere" size="0.1" contype="4" conaffinity="0"/>'
        '<geom name=" foot " type="sphere" size="0.1" contype="4" conaffinity="0"/>'
        "</body></worldbody>"
        '<contact><pair geom1=" foot " geom2="floor" friction="0.6 0.6"/></contact></mujoco>'
    )
    tr_both = _translate_xml(tmp_path, both_xml)
    assert [c["name"] for c in tr_both.colliders] == [" foot "]

    # 2b. Whitespace-only verbatim geom name and partial all_geom_names unioning.
    import xml.etree.ElementTree as ET

    from livingproof_sim_gazebo import mjcf_to_sdf

    ws_only_root = ET.fromstring(
        '<mujoco><contact><pair geom1="  " geom2="floor" friction="0.7"/></contact></mujoco>'
    )
    assert set(
        mjcf_to_sdf._collect_external_pair_overrides(
            ws_only_root, {}, {"  "}, frozenset(), {"floor", "  "}
        )
    ) == {"  "}

    partial_root = ET.fromstring(
        '<mujoco><contact><pair geom1=" foot " geom2="floor" friction="0.7"/></contact></mujoco>'
    )
    assert set(
        mjcf_to_sdf._collect_external_pair_overrides(
            partial_root, {}, {"foot", " foot "}, frozenset(), {"floor"}
        )
    ) == {" foot "}

    # 3. Non-bool ctrllimited/forcelimited (including oversized ints) fail with TypeError.
    with pytest.raises(TypeError, match="ctrllimited must be a bool"):
        _robot_worker.compute_actuator_force(
            {
                "name": "a",
                "kind": "motor",
                "gear": 1.0,
                "ctrllimited": "false",
                "ctrlrange": [-1.0, 1.0],
                "forcelimited": False,
            },
            5.0,
            0.0,
            0.0,
        )
    with pytest.raises(TypeError, match="ctrllimited must be a bool"):
        _robot_worker.compute_actuator_force(
            {
                "name": "a",
                "kind": "motor",
                "gear": 1.0,
                "ctrllimited": 10**5000,
                "ctrlrange": [-1.0, 1.0],
                "forcelimited": False,
            },
            5.0,
            0.0,
            0.0,
        )
    with pytest.raises(TypeError, match="forcelimited must be a bool"):
        _robot_worker.compute_actuator_force(
            {
                "name": "a",
                "kind": "motor",
                "gear": 1.0,
                "ctrllimited": False,
                "forcelimited": 1,
                "forcerange": [-1.0, 1.0],
            },
            5.0,
            0.0,
            0.0,
        )

    # 4. step_control_period rejects bool/float/negative iterations and step_updates,
    # leaving state['targets'] and state['target_updates'] untouched on bad prior iterations.
    class _FakeServer:
        def __init__(self, st: dict[str, object]) -> None:
            self._st = st

        def run(self, paused: bool, steps: int, blocking: bool) -> bool:
            del paused, blocking
            self._st["step_updates"] = int(self._st["step_updates"]) + steps  # type: ignore[arg-type]
            self._st["iterations"] = int(self._st["iterations"]) + steps  # type: ignore[arg-type]
            return True

    for bad in (True, 1.9, -1):
        st: dict[str, object] = {
            "iterations": bad,
            "step_updates": 0,
            "target_updates": 7,
            "error": None,
            "error_category": None,
            "snapshot": None,
            "has_targets": False,
            "targets": {"j": 0.0},
        }
        with pytest.raises(RuntimeError, match="invalid prior iteration count"):
            _robot_worker.step_control_period(_FakeServer(st), st, 1, {"j": 1.0})
        assert st["target_updates"] == 7
        assert st["targets"] == {"j": 0.0}

    class _BadUpdateServer:
        def __init__(self, st: dict[str, object], bad_updates: object) -> None:
            self._st = st
            self._bad_updates = bad_updates

        def run(self, paused: bool, steps: int, blocking: bool) -> bool:
            del paused, blocking
            self._st["step_updates"] = self._bad_updates
            self._st["iterations"] = int(self._st["iterations"]) + steps  # type: ignore[arg-type]
            return True

    for bad in (True, 1.9, -1):
        st = {
            "iterations": 0,
            "step_updates": 0,
            "target_updates": None,
            "error": None,
            "error_category": None,
            "snapshot": None,
            "has_targets": False,
            "targets": {},
        }
        with pytest.raises(RuntimeError, match="invalid step update count"):
            _robot_worker.step_control_period(_BadUpdateServer(st, bad), st, 1, {})

    class _BadEndIterServer:
        def __init__(self, st: dict[str, object], bad_iters: object) -> None:
            self._st = st
            self._bad_iters = bad_iters

        def run(self, paused: bool, steps: int, blocking: bool) -> bool:
            del paused, blocking
            self._st["step_updates"] = steps
            self._st["iterations"] = self._bad_iters
            return True

    for bad in (True, 1.9, -1):
        st = {
            "iterations": 0,
            "step_updates": 0,
            "target_updates": None,
            "error": None,
            "error_category": None,
            "snapshot": None,
            "has_targets": False,
            "targets": {},
        }
        with pytest.raises(RuntimeError, match="invalid iteration count"):
            _robot_worker.step_control_period(_BadEndIterServer(st, bad), st, 1, {})

    # 5. make_post_update records error on bool/float/negative step_updates, target_updates, and iterations.
    for key, expected_label in (
        ("step_updates", "step update count"),
        ("target_updates", "target update count"),
        ("iterations", "prior iteration count"),
    ):
        for bad in (True, 1.9, -1):
            st = {
                "links": {},
                "joints": {},
                "iterations": 0,
                "step_updates": 0,
                "target_updates": 1,
                "error": None,
                "error_category": None,
                "snapshot": None,
            }
            st[key] = bad
            post = _robot_worker.make_post_update(
                resolve_entities=lambda _ecm: None,
                state=st,
                base_body="base",
                joints_meta=[],
                sensors_meta=[],
                colliders_meta=[],
                geometry=[],
                gravity=(0.0, 0.0, -9.81),
                initial_joint_positions={},
            )
            post(SimpleNamespace(paused=False, iterations=1), None)
            assert st["error"] is not None
            assert f"invalid {expected_label}" in str(st["error"])
            assert st["snapshot"] is None

    # 6. compute_collider_contacts skips int/float subclass, UserString, and short-sequence params.
    from collections import UserString
    from collections.abc import Sequence

    class _FloatSub(float):
        pass

    class _SneakyUserString(UserString):
        def __iter__(self):
            return iter((0.2, 0.2, 0.2))

    class _ShortSeq(Sequence):
        def __len__(self) -> int:
            return 3

        def __getitem__(self, idx: int) -> float:
            raise IndexError(idx)

        def __iter__(self):
            return iter((0.2, 0.2))

    geom = [
        {
            "name": "b1",
            "type": "box",
            "role": "floor",
            "centre": [0.0, 0.0, -0.05],
            "size": [4.0, 4.0, 0.1],
        }
    ]
    links = {
        "b": {
            "pos": [0.0, 0.0, 0.05],
            "quat": [1.0, 0.0, 0.0, 0.0],
        }
    }
    sub_colliders = [
        {
            "name": "s",
            "link": "b",
            "shape": "sphere",
            "params": {"radius": _FloatSub(0.1)},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "name": "cap_r",
            "link": "b",
            "shape": "capsule",
            "params": {"radius": _FloatSub(0.1), "length": 0.2},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "name": "cyl_l",
            "link": "b",
            "shape": "cylinder",
            "params": {"radius": 0.1, "length": _FloatSub(0.2)},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "name": "bx",
            "link": "b",
            "shape": "box",
            "params": {"size": [_FloatSub(0.2), 0.2, 0.2]},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "name": "bx_us",
            "link": "b",
            "shape": "box",
            "params": {"size": _SneakyUserString("abc")},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        },
        {
            "name": "bx_short",
            "link": "b",
            "shape": "box",
            "params": {"size": _ShortSeq()},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        },
    ]
    assert _robot_worker.compute_collider_contacts(sub_colliders, links, geom) == []


def test_world_excluded_bodies_verbatim_and_start_pose_snapshot(tmp_path):
    from collections.abc import Sequence

    padded_body_xml = (
        '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
        '<geom name="foot" type="sphere" size="0.1"/>'
        '<body name=" base " pos="0 0 0.2"><joint name="j1" type="hinge" axis="1 0 0"/></body>'
        '<body name="world " pos="0 0 0.3"><joint name="j2" type="hinge" axis="1 0 0"/></body>'
        "</body></worldbody>"
        '<contact><exclude body1="world" body2=" base "/>'
        '<exclude body1="world " body2="base"/></contact></mujoco>'
    )
    xml_path = tmp_path / "padded.xml"
    xml_path.write_text(padded_body_xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    robot_model = {
        "format": "mjcf",
        "path": str(xml_path),
        "sha256": digest,
        "base_body": "base",
        "actuators": [],
        "sensors": [],
        "control_dt_s": 0.02,
    }
    translated = translate_robot(robot_model)
    assert [c["name"] for c in translated.colliders] == ["foot"]

    class _MutStartPose(Sequence):
        def __init__(self, items):
            self._items = items

        def __len__(self):
            return 3

        def __getitem__(self, idx):
            return self._items[idx]

    for bad_items in ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0, 5.0]):
        with pytest.raises(
            ValueError, match="start_pose must be a 3- or 4-element sequence"
        ):
            translate_robot(robot_model, start_pose=_MutStartPose(bad_items))


def test_mujoco_parity_shortcut_defaults_sensors_and_actuator_clamping(tmp_path):
    """Shortcut actuators reset <default><general> overrides; duplicate sensors fail upfront; unactuated actuatorfrcrange clamps 0.0."""
    from livingproof_sim import ContractValidationError

    from livingproof_sim_gazebo._robot_worker import compute_joint_torques

    xml_defaults = """
    <mujoco>
      <default>
        <general biastype="none" gaintype="user" dyntype="filter"/>
      </default>
      <worldbody>
        <body name="base">
          <freejoint/>
          <body name="c">
            <joint name="j" type="hinge" axis="0 1 0"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="m" joint="j"/>
      </actuator>
    </mujoco>
    """
    tr_motor = _translate_xml(tmp_path, xml_defaults, actuators=["m"])
    assert [a["name"] for a in tr_motor.actuators] == ["m"]

    xml_pos_vel = """
    <mujoco>
      <default>
        <general biastype="none" gaintype="user"/>
      </default>
      <worldbody>
        <body name="base">
          <freejoint/>
          <body name="c">
            <joint name="j" type="hinge" axis="0 1 0"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="p" joint="j" kp="10"/>
        <velocity name="v" joint="j" kv="5"/>
      </actuator>
    </mujoco>
    """
    tr_pv = _translate_xml(tmp_path, xml_pos_vel, actuators=["p", "v"])
    assert [a["name"] for a in tr_pv.actuators] == ["p", "v"]

    for bad_default_xml, match in (
        (
            (
                '<mujoco><default><general dyntype="filter"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><velocity name="v" joint="j" kv="5"/></actuator></mujoco>'
            ),
            "dyntype",
        ),
        (
            (
                '<mujoco><default><general timeconst="0.2"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><position name="p" joint="j" kp="10"/></actuator></mujoco>'
            ),
            "timeconst",
        ),
        (
            (
                '<mujoco><default><general timeconst="0.2"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><motor name="m" joint="j"/></actuator></mujoco>'
            ),
            "timeconst",
        ),
        (
            (
                '<mujoco><default><general timeconst="0.2"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                "<actuator/></mujoco>"
            ),
            "timeconst",
        ),
        (
            (
                '<mujoco><default><general dynprm="bogus"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><motor name="m" joint="j"/></actuator></mujoco>'
            ),
            "dynprm",
        ),
        (
            (
                '<mujoco><default><general dynprm=""/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><motor name="m" joint="j"/></actuator></mujoco>'
            ),
            "dynprm",
        ),
        (
            (
                '<mujoco><default><general dynprm="nan"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><motor name="m" joint="j"/></actuator></mujoco>'
            ),
            "dynprm",
        ),
        (
            (
                '<mujoco><default><general dynprm="1e309"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><motor name="m" joint="j"/></actuator></mujoco>'
            ),
            "dynprm",
        ),
        (
            (
                '<mujoco><default><general dynprm="0 0 0 0 0 0 0 0 0 0 0"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><motor name="m" joint="j"/></actuator></mujoco>'
            ),
            "dynprm",
        ),
        (
            (
                '<mujoco><default><general dynprm="0.2 0 0"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><velocity name="v" joint="j" kv="5"/></actuator></mujoco>'
            ),
            "dynprm",
        ),
        (
            (
                "<mujoco>"
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><motor name="m" joint="j" timeconst="0.2"/></actuator></mujoco>'
            ),
            "timeconst",
        ),
        (
            (
                "<mujoco>"
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><motor name="m" joint="j" dynprm="0.2 0 0"/></actuator></mujoco>'
            ),
            "dynprm",
        ),
        (
            (
                '<mujoco><default><position biastype="muscle"/>'
                '<general biastype="none"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><position name="p" joint="j" kp="10"/></actuator></mujoco>'
            ),
            "biastype",
        ),
        (
            (
                '<mujoco><default><general gainprm="1 2 3"/></default>'
                '<worldbody><body name="base"><freejoint/><body name="c">'
                '<joint name="j" type="hinge" axis="0 1 0"/></body></body></worldbody>'
                '<actuator><position name="p" joint="j" kp="10"/></actuator></mujoco>'
            ),
            "gainprm",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            _translate_xml(
                tmp_path,
                bad_default_xml,
                actuators=(
                    []
                    if "<actuator/>" in bad_default_xml
                    else [
                        "m"
                        if 'name="m"' in bad_default_xml
                        else ("v" if 'name="v"' in bad_default_xml else "p")
                    ]
                ),
            )

    xml_motor_general_dyn = """
    <mujoco>
      <default>
        <general dyntype="filter" dynprm="0.2 0 0"/>
      </default>
      <worldbody>
        <body name="base">
          <freejoint/>
          <body name="c">
            <joint name="j" type="hinge" axis="0 1 0"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <motor name="m" joint="j"/>
      </actuator>
    </mujoco>
    """
    tr_motor_dyn = _translate_xml(tmp_path, xml_motor_general_dyn, actuators=["m"])
    assert [a["name"] for a in tr_motor_dyn.actuators] == ["m"]
    assert tr_motor_dyn.actuators[0]["kind"] == "motor"

    xml_dup_sensor = """
    <mujoco>
      <worldbody>
        <body name="base">
          <freejoint/>
          <site name="s"/>
        </body>
      </worldbody>
      <sensor>
        <gyro name="g" site="s" cutoff="5"/>
      </sensor>
    </mujoco>
    """
    with pytest.raises(ContractValidationError, match="duplicate sensor 'g'") as exc:
        _translate_xml(tmp_path, xml_dup_sensor, sensors=["g", "g"])
    assert exc.value.key == "robot_model"

    assert compute_joint_torques(
        [],
        {},
        {},
        [
            {
                "name": "j_pos",
                "actuatorfrclimited": True,
                "actuatorfrcrange": [5.0, 10.0],
            },
            {
                "name": "j_zero",
                "actuatorfrclimited": True,
                "actuatorfrcrange": [-5.0, 5.0],
            },
            {
                "name": "j_neg_zero",
                "actuatorfrclimited": True,
                "actuatorfrcrange": [-5.0, -0.0],
            },
        ],
    ) == {"j_pos": 5.0}


def test_robot_worker_safe_exact_vec_and_actuatorfrcrange_hardening():
    from collections.abc import Sequence

    from livingproof_sim_gazebo._robot_worker import (
        _safe_exact_vec,
        compute_joint_torques,
    )

    class _LyingSeq(Sequence):
        def __init__(self, fake_len, values=None):
            self.fake_len = fake_len
            self.values = values
            self.calls = 0

        def __len__(self):
            return self.fake_len

        def __getitem__(self, idx):
            self.calls += 1
            if idx >= 100:
                raise IndexError(idx)
            if self.values is not None:
                return self.values[idx]
            return 1.0

    class _MutatingRange(Sequence):
        def __init__(self):
            self.reads = 0

        def __len__(self):
            return 2

        def __getitem__(self, idx):
            self.reads += 1
            if idx >= 2:
                raise IndexError(idx)
            if self.reads <= 2:
                return 1.0
            return "3.0"

    class _FloatSub(float):
        pass

    lying3 = _LyingSeq(3)
    assert _safe_exact_vec(lying3, 3) is None
    assert lying3.calls == 4

    lying2 = _LyingSeq(2)
    with pytest.raises(ValueError, match="finite ordered"):
        compute_joint_torques(
            [],
            {},
            {},
            joints_meta=[
                {"name": "j", "actuatorfrclimited": True, "actuatorfrcrange": lying2}
            ],
        )
    assert lying2.calls == 3

    mut = _MutatingRange()
    assert compute_joint_torques(
        [],
        {},
        {},
        joints_meta=[
            {"name": "j", "actuatorfrclimited": True, "actuatorfrcrange": mut}
        ],
    ) == {"j": 1.0}
    assert mut.reads == 3

    for bad_range in (
        [_FloatSub(1.0), 2.0],
        [-(10**5000), 10**5000],
        [2**53 + 1, 2**53],
    ):
        with pytest.raises(ValueError, match="finite ordered"):
            compute_joint_torques(
                [],
                {},
                {},
                joints_meta=[
                    {
                        "name": "j",
                        "actuatorfrclimited": True,
                        "actuatorfrcrange": bad_range,
                    }
                ],
            )


def test_translate_robot_rejects_str_subclasses_for_robot_model_fields(tmp_path):
    class _BypassSha(str):
        def __eq__(self, _other):
            return True

        def __ne__(self, _other):
            return False

    xml = tmp_path / "bot.xml"
    xml.write_text(
        """
        <mujoco model="bot">
          <worldbody>
            <body name="base" pos="0 0 0.5">
              <freejoint/>
              <inertial pos="0 0 0" mass="1" diaginertia="0.1 0.1 0.1"/>
              <geom type="sphere" size="0.1"/>
              <body name="leg" pos="0 0 -0.1">
                <joint name="j" type="hinge" axis="0 1 0" range="-1 1"/>
                <inertial pos="0 0 0" mass="0.5" diaginertia="0.05 0.05 0.05"/>
                <geom type="sphere" size="0.05"/>
              </body>
            </body>
          </worldbody>
          <actuator>
            <motor name="a" joint="j" ctrlrange="-1 1"/>
          </actuator>
          <sensor>
            <jointpos name="s" joint="j"/>
          </sensor>
          <keyframe>
            <key name="home" qpos="0 0 0.5 1 0 0 0 0" ctrl="0"/>
          </keyframe>
        </mujoco>
        """,
        encoding="utf-8",
    )
    sha = hashlib.sha256(xml.read_bytes()).hexdigest()
    base_model = {
        "format": "mjcf",
        "path": str(xml),
        "sha256": sha,
        "base_body": "base",
        "keyframe": "home",
        "actuators": ["a"],
        "sensors": [],
        "control_dt_s": 0.02,
    }
    cases = [
        ({**base_model, "format": _BypassSha("mock")}, "only 'mjcf'"),
        ({**base_model, "path": _BypassSha(str(xml))}, "path must be a plain string"),
        (
            {**base_model, "sha256": _BypassSha("0" * 64)},
            "sha256 must be a plain string",
        ),
        (
            {**base_model, "base_body": _BypassSha("base")},
            "base_body must be a plain string",
        ),
        (
            {**base_model, "actuators": [_BypassSha("a")]},
            "actuator name must be a plain string",
        ),
        (
            {**base_model, "sensors": [_BypassSha("s")]},
            "sensor name must be a plain string",
        ),
        (
            {**base_model, "keyframe": _BypassSha("home")},
            "keyframe must be a plain string",
        ),
    ]
    for model, pattern in cases:
        with pytest.raises(ContractValidationError, match=pattern):
            translate_robot(model)


def test_inertial_frame_matches_native_mujoco_for_diag_and_full_inertia(tmp_path):
    """Expected quaternions match native MuJoCo 3.17.0 and 4.2.0 measured framequat."""
    from livingproof_sim_gazebo._robot_worker import compute_sensor_values

    xml_tmpl = (
        '<mujoco><compiler angle="degree"/><worldbody>'
        '<body name="base"{body_attr}><freejoint/>'
        '<inertial pos="0 0 0" mass="1" {inertia}/>'
        "</body></worldbody>"
        '<sensor><framequat name="bq" objtype="body" objname="base"/></sensor>'
        "</mujoco>"
    )
    # diaginertia preserves declared inertial orientation without reordering.
    diag_cases = [
        ('diaginertia="0.1 0.2 0.3"', [1.0, 0.0, 0.0, 0.0]),
        ('diaginertia="0.2 0.3 0.1"', [1.0, 0.0, 0.0, 0.0]),
        (
            'euler="0 0 90" diaginertia="0.1 0.2 0.3"',
            [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)],
        ),
        (
            'euler="10 20 30" diaginertia="0.1 0.2 0.3"',
            [0.943714, 0.127679, 0.144878, 0.268536],
        ),
    ]
    for inertia, expected in diag_cases:
        tr = _translate_xml(
            tmp_path,
            xml_tmpl.format(body_attr="", inertia=inertia),
            sensors=["bq"],
        )
        assert tr.sensors[0]["local_quat"] == pytest.approx(expected, abs=1e-6)

    # fullinertia diagonalizes with mju_eig3 descending swap-and-negate sign convention.
    full_cases = [
        (
            'fullinertia="0.1 0.2 0.3 0 0 0"',
            [0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)],
        ),
        ('fullinertia="0.3 0.2 0.1 0 0 0"', [1.0, 0.0, 0.0, 0.0]),
        (
            'fullinertia="0.3 0.1 0.2 0 0 0"',
            [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0],
        ),
        (
            'fullinertia="0.2 0.3 0.1 0 0 0"',
            [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)],
        ),
        ('fullinertia="0.1 0.3 0.2 0 0 0"', [0.5, 0.5, 0.5, 0.5]),
        ('fullinertia="0.2 0.1 0.3 0 0 0"', [0.5, 0.5, -0.5, 0.5]),
        (
            'fullinertia="0.2 0.25 0.3 0.02 0.03 0.04"',
            [0.229850, 0.760667, 0.132704, 0.592405],
        ),
    ]
    for inertia, expected in full_cases:
        tr = _translate_xml(
            tmp_path,
            xml_tmpl.format(body_attr="", inertia=inertia),
            sensors=["bq"],
        )
        assert tr.sensors[0]["local_quat"] == pytest.approx(expected, abs=1e-6)

    # Verify composed framequat through compute_sensor_values on a rotated parent body
    # (matches native MuJoCo 4.2.0 framequat with <body euler="0 0 45">).
    rz45 = [math.cos(math.radians(22.5)), 0.0, 0.0, math.sin(math.radians(22.5))]
    link_state = {
        "base": {
            "pos": [0.0, 0.0, 0.0],
            "quat": rz45,
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    for inertia, expected_world in [
        ('diaginertia="0.1 0.2 0.3"', [0.923880, 0.0, 0.0, 0.382683]),
        (
            'fullinertia="0.1 0.2 0.3 0 0 0"',
            [-0.270598, 0.653281, 0.270598, 0.653281],
        ),
    ]:
        tr = _translate_xml(
            tmp_path,
            xml_tmpl.format(body_attr=' euler="0 0 45"', inertia=inertia),
            sensors=["bq"],
        )
        vals = compute_sensor_values(
            list(tr.sensors), link_state, (0.0, 0.0, -9.81), []
        )
        assert vals["bq"] == pytest.approx(expected_world, abs=1e-6)


def test_actuator_force_range_order_cutoff_type_and_unsupported_geom_skip(tmp_path):
    from livingproof_sim_gazebo import _robot_worker as rw

    class _FlipFloat(float):
        def __float__(self):
            return 999.0

    class _LyingInt(int):
        def __float__(self):
            return 999.0

    motor = {
        "name": "a",
        "kind": "motor",
        "joint": "j",
        "gear": 1.0,
        "ctrllimited": True,
        "ctrlrange": [-10.0, 10.0],
        "forcelimited": False,
    }
    for bad in (_FlipFloat(0.0), _LyingInt(0)):
        with pytest.raises(ValueError, match="finite target"):
            rw.compute_actuator_force(motor, bad, 0.0, 0.0)
    with pytest.raises(ValueError, match="ordered ctrlrange"):
        rw.compute_actuator_force(
            {**motor, "ctrlrange": [10**16 + 1, 10**16]}, 0.0, 0.0, 0.0
        )
    with pytest.raises(ValueError, match="ordered forcerange"):
        rw.compute_actuator_force(
            {
                **motor,
                "ctrllimited": False,
                "forcelimited": True,
                "forcerange": [10**16 + 1, 10**16],
            },
            0.0,
            0.0,
            0.0,
        )

    # rangefinder cutoff rejects int/float subclasses.
    with pytest.raises(ValueError, match="cutoff"):
        rw.compute_sensor_values(
            [
                {
                    "name": "rf",
                    "type": "rangefinder",
                    "link": "base",
                    "local_pos": [0.0, 0.0, 0.0],
                    "local_quat": [1.0, 0.0, 0.0, 0.0],
                    "cutoff": _LyingInt(1),
                }
            ],
            {
                "base": {
                    "pos": [0.0, 0.0, 0.0],
                    "quat": [1.0, 0.0, 0.0, 0.0],
                    "linvel": [0.0, 0.0, 0.0],
                    "angvel": [0.0, 0.0, 0.0],
                    "linacc": [0.0, 0.0, 0.0],
                }
            },
            (0.0, 0.0, -9.81),
            [],
        )

    # Unsupported plane/ellipsoid geoms skip before attribute parsing, matching mesh.
    tr = _translate_xml(
        tmp_path,
        '<mujoco><worldbody><body name="base"><freejoint/>'
        '<geom name="p" type="plane" size="bad" contype="bad"/>'
        '<geom name="e" type="ellipsoid" size="1 2 3 4" contype="bad"/>'
        '<geom name="m" type="mesh" size="bad" contype="bad"/>'
        "</body></worldbody></mujoco>",
    )
    assert tr.colliders == ()
