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

    # Only the foot geom has conaffinity=1; the box/capsule default to contype=0 conaffinity=0.
    assert [c["name"] for c in translated.colliders] == ["FR"]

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
    # Cutoff is 1.0 m < 1.9 m, so range_short reports -1.0 (no hit within cutoff).
    assert readings["range_short"] == [-1.0]

    open_readings = compute_sensor_values(
        list(translated.sensors),
        translated.initial_link_states,
        (0.0, 0.0, -9.81),
        (),
    )
    assert open_readings["range_front"] == [-1.0]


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
            "has_targets": False,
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
    assert "False" in reply["error"]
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
    <pair name="left_hand_thigh" geom1="left_hand_collision" geom2="left_thigh" condim="1"/>
    <pair name="left_foot_right_foot" geom1="left_foot" geom2="right_foot" condim="1"/>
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

    # Only geoms paired with an external geom (floor) become world colliders;
    # unpaired geoms (left_shin) and robot-robot self-collision pairs
    # (left_hand_collision / left_thigh) remain omitted.
    assert [c["name"] for c in translated.colliders] == ["left_foot", "right_foot"]

    sdf_root = ET.fromstring(translated.sdf)
    collisions_by_name = {
        col.get("name"): col for col in sdf_root.findall(".//collision")
    }
    assert set(collisions_by_name) == {"left_foot", "right_foot"}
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
