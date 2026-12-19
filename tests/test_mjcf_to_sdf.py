# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MJCF-to-SDF robot translation and closed-loop worker physics math."""

import hashlib
import math
import xml.etree.ElementTree as ET

import pytest
from livingproof_sim import ContractValidationError

from livingproof_sim_gazebo._robot_worker import (
    compute_actuator_force,
    compute_collider_contacts,
    compute_sensor_values,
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
