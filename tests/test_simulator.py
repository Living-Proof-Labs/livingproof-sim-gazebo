# SPDX-License-Identifier: Apache-2.0
"""GazeboSimulator against the livingproof-sim Simulator and ControlledSimulator contracts."""

import copy
import hashlib
import json
import subprocess
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path

import pytest
from livingproof_sim import (
    ContractValidationError,
    ControlledSimulator,
    EndRequest,
    EndTrial,
    Simulator,
    load_sim,
)
from livingproof_sim.contract import DEFAULT_CONTROL_DT_S, SimulationObservation

from livingproof_sim_gazebo import realization
from livingproof_sim_gazebo.simulator import GazeboSimulator, _start_pose

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = (
    ROOT / "tests" / "fixtures" / "worlds" / "hallway-open" / "0.1.0" / "world.json"
)
SPEC_0_2_PATH = (
    ROOT / "tests" / "fixtures" / "worlds" / "hallway-open" / "0.2.0" / "world.json"
)
# The observation keys a probe-only run may report. None of them is a scenario or grading term.
ALLOWED_VALUE_KEYS = {"base_pose", "contacts"}

MINIMAL_MJCF = """<mujoco model="mini-bot">
  <compiler angle="radian"/>
  <default>
    <default class="bot">
      <joint damping="0.5" range="-1.5 1.5"/>
      <position kp="20" forcerange="-10 10" inheritrange="1"/>
    </default>
  </default>
  <worldbody>
    <body name="trunk" pos="0 0 0.3" childclass="bot">
      <freejoint/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="trunk_box" type="box" size="0.1 0.05 0.05" contype="0" conaffinity="0"/>
      <site name="imu" pos="0 0 0"/>
      <body name="leg" pos="0 0 -0.1">
        <inertial pos="0 0 -0.05" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip_joint" type="hinge" axis="0 1 0"/>
        <geom name="foot" type="sphere" size="0.02" pos="0 0 -0.1" contype="0" conaffinity="1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="hip_act" joint="hip_joint" class="bot"/>
  </actuator>
  <sensor>
    <velocimeter site="imu" name="local_linvel"/>
    <gyro site="imu" name="gyro"/>
    <framequat objtype="site" objname="imu" name="orientation"/>
  </sensor>
  <keyframe>
    <key name="home" qpos="0 0 0.25 1 0 0 0 0.2"/>
  </keyframe>
</mujoco>
"""

gazebo = pytest.mark.usefixtures("gz_bindings")


@pytest.fixture
def gz_bindings():
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")


@pytest.fixture(scope="module")
def world():
    raw = SPEC_PATH.read_bytes()
    return {"spec": json.loads(raw), "sha256": hashlib.sha256(raw).hexdigest()}


@pytest.fixture(scope="module")
def world_0_2():
    raw = SPEC_0_2_PATH.read_bytes()
    return {"spec": json.loads(raw), "sha256": hashlib.sha256(raw).hexdigest()}


@pytest.fixture
def config(world):
    return {"trial": "probe", "world": copy.deepcopy(world), "robot": None}


@pytest.fixture
def sim(config):
    simulator = GazeboSimulator()
    simulator.setup(config)
    yield simulator
    simulator.stop()


@pytest.fixture
def minimal_robot_model(tmp_path):
    xml_path = tmp_path / "mini.xml"
    xml_path.write_text(MINIMAL_MJCF, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    return {
        "format": "mjcf",
        "path": str(xml_path),
        "sha256": digest,
        "base_body": "trunk",
        "keyframe": "home",
        "actuators": ["hip_act"],
        "sensors": ["local_linvel", "gyro", "orientation"],
        "control_dt_s": 0.02,
    }


class _FakeModelRef:
    def __init__(self, cfg):
        self._cfg = cfg

    def to_config(self):
        return copy.deepcopy(self._cfg)


class _FakeRobot:
    def __init__(self, model_cfg, *, stop_at=None, targets=None):
        self._model_cfg = model_cfg
        self._stop_at = stop_at
        self._targets = targets
        self.calls = []

    def model(self):
        return _FakeModelRef(self._model_cfg)

    def control(self, sensors, command):
        self.calls.append((copy.deepcopy(sensors), copy.deepcopy(command)))
        if self._stop_at is not None and len(self.calls) == self._stop_at:
            raise EndTrial(EndRequest(reason="stopped", tick=len(self.calls)))
        if self._targets is not None:
            return dict(self._targets)
        return {"hip_act": 0.25}


def _fake_obs(x=0.0):
    return {
        "sensors": {
            "local_linvel": [0.0, 0.0, 0.0],
            "gyro": [0.0, 0.0, 0.0],
            "orientation": [1.0, 0.0, 0.0, 0.0],
        },
        "joints": {"hip_joint": {"position": 0.2, "velocity": 0.0}},
        "base_pose": {"position": [x, 0.0, 0.25], "quaternion": [1.0, 0.0, 0.0, 0.0]},
        "contacts": [{"geom_a": "floor", "geom_b": "foot", "depth": 0.0}],
    }


def test_registered_as_gazebo_and_satisfies_the_contract():
    loaded = load_sim("gazebo")
    assert isinstance(loaded, GazeboSimulator)
    assert isinstance(loaded, Simulator)
    assert isinstance(loaded, ControlledSimulator)


def test_built_wheel_registers_gazebo_under_livingproof_sims(tmp_path):
    out = tmp_path / "wheel"
    built = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert built.returncode == 0, built.stderr or built.stdout
    (wheel,) = out.glob("*.whl")
    target = tmp_path / "site"
    installed = subprocess.run(
        ["uv", "pip", "install", "--no-deps", "--target", str(target), str(wheel)],
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert installed.returncode == 0, installed.stderr or installed.stdout
    probe = (
        "import importlib.metadata as m, sys; "
        "d = next(m.distributions(name='livingproof-sim-gazebo', path=[sys.argv[1]])); "
        "print([e.value for e in d.entry_points "
        "if e.group == 'livingproof.sims' and e.name == 'gazebo'])"
    )
    done = subprocess.run(
        [sys.executable, "-c", probe, str(target)],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.stdout.strip() == "['livingproof_sim_gazebo.simulator:GazeboSimulator']"
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        assert "livingproof_sim_gazebo/simulator.py" in names
        assert "livingproof_sim_gazebo/_trial_worker.py" in names
        assert "livingproof_sim_gazebo/_robot_worker.py" in names
        assert "livingproof_sim_gazebo/mjcf_to_sdf.py" in names


def test_setup_rejects_an_unknown_key(config):
    with pytest.raises(ContractValidationError) as raised:
        GazeboSimulator().setup({**config, "colour": "red"})
    assert raised.value.key == "colour"
    assert raised.value.unknown is True


def test_run_rejects_an_unknown_trial_key(sim):
    with pytest.raises(ContractValidationError) as raised:
        sim.run({"name": "probe", "steps": 0, "speed": 1})
    assert raised.value.key == "speed"


def test_run_before_setup_and_after_stop_raise(sim):
    with pytest.raises(RuntimeError):
        GazeboSimulator().run({"steps": 0})
    with pytest.raises(RuntimeError):
        GazeboSimulator().run_with_robot({"steps": 0}, _FakeRobot({}))
    sim.stop()
    sim.stop()  # idempotent
    with pytest.raises(RuntimeError):
        sim.run({"steps": 0})


def test_world_named_only_by_id_and_version_is_refused(config):
    with pytest.raises(ValueError, match="does not fetch"):
        GazeboSimulator().setup(
            {**config, "world": {"id": "hallway-open", "version": "0.1.0"}}
        )


def test_invalid_start_and_non_mjcf_model_are_refused(sim, config, minimal_robot_model):
    with pytest.raises(ContractValidationError) as raised:
        sim.setup({**config, "start": "no-such-place"})
    assert raised.value.key == "start"

    with pytest.raises(ContractValidationError) as raised_kind:
        sim.setup({**config, "start": "entrance"})
    assert raised_kind.value.key == "start"

    mock_model = {**minimal_robot_model, "format": "mock", "path": ""}
    with pytest.raises(ContractValidationError) as raised_fmt:
        sim.setup({**config, "robot": "mini", "robot_model": mock_model})
    assert raised_fmt.value.key == "robot_model"

    # Prior setup must remain intact after refused setups.
    (only,) = sim.run({"steps": 0})
    assert only.step == 0


def test_start_pose_raises_contract_validation_error_for_unknown_place(world):
    with pytest.raises(ContractValidationError) as raised:
        _start_pose(world["spec"], "no-such-place")
    assert raised.value.key == "start"
    assert "no-such-place" in str(raised.value)


def test_run_with_robot_drives_session_and_handles_end_trial(
    world_0_2, minimal_robot_model, monkeypatch
):
    sent_targets = []
    captured_meta = {}

    class _DummySession:
        def __init__(self):
            self._tick = 0

        def read_observation(self):
            return _fake_obs(x=-2.5)

        def step(self, targets):
            sent_targets.append(dict(targets))
            self._tick += 1
            return _fake_obs(x=-2.5 + 0.01 * self._tick)

    @contextmanager
    def _fake_open(sdf, meta):
        assert '<model name="robot">' in sdf
        captured_meta.update(meta)
        yield _DummySession()

    monkeypatch.setattr(
        "livingproof_sim_gazebo.simulator._open_robot_session", _fake_open
    )

    simulator = GazeboSimulator()
    simulator.setup(
        {
            "trial": "walk",
            "world": copy.deepcopy(world_0_2),
            "robot": "mini",
            "robot_model": minimal_robot_model,
            "start": "spawn-entrance",
        }
    )
    robot = _FakeRobot(minimal_robot_model)
    observations = simulator.run_with_robot(
        {"name": "walk", "steps": 3, "command": {"velocity_command": [0.5, 0.0, 0.0]}},
        robot,
    )
    assert len(observations) == 4
    assert [o.step for o in observations] == [0, 1, 2, 3]
    assert len(robot.calls) == 3
    assert sent_targets == [{"hip_act": 0.25}] * 3
    assert captured_meta["base_body"] == "trunk"
    assert captured_meta["initial_joint_positions"] == {"hip_joint": 0.2}
    assert captured_meta["initial_actuator_targets"] == {"hip_act": 0.0}

    # EndTrial stops cleanly and preserves recorded observations up to that tick.
    stopping_robot = _FakeRobot(minimal_robot_model, stop_at=2)
    partial = simulator.run_with_robot({"name": "walk", "steps": 5}, stopping_robot)
    assert [o.step for o in partial] == [0, 1]
    simulator.stop()


def test_run_with_robot_uses_robots_own_model_when_setup_omits_robot_model(
    world_0_2, minimal_robot_model, monkeypatch
):
    class _DummySession:
        def read_observation(self):
            return _fake_obs()

        def step(self, targets):
            return _fake_obs()

    @contextmanager
    def _fake_open(_sdf, _meta):
        yield _DummySession()

    monkeypatch.setattr(
        "livingproof_sim_gazebo.simulator._open_robot_session", _fake_open
    )

    simulator = GazeboSimulator()
    simulator.setup({"trial": "walk", "world": copy.deepcopy(world_0_2), "robot": None})
    robot = _FakeRobot(minimal_robot_model)
    observations = simulator.run_with_robot({"name": "walk", "steps": 2}, robot)
    assert len(observations) == 3
    assert len(robot.calls) == 2

    bad_robot = _FakeRobot(minimal_robot_model, targets={"unknown_act": 0.1})
    with pytest.raises(ContractValidationError):
        simulator.run_with_robot({"name": "walk", "steps": 1}, bad_robot)
    simulator.stop()


def test_mismatched_world_is_refused_and_earlier_setup_kept(sim, config, world):
    other = copy.deepcopy(world)
    other["spec"]["content_version"] = "9.9.9"
    with pytest.raises(realization.SpecMismatch):
        sim.setup({**config, "world": other})
    (only,) = sim.run({"steps": 0})
    assert only.step == 0


def test_zero_steps_returns_the_start_without_starting_gazebo(sim, monkeypatch, world):
    def boom(*_args, **_kwargs):
        raise AssertionError("Gazebo started")

    monkeypatch.setattr("livingproof_sim_gazebo.simulator._worker", boom)
    (only,) = sim.run({"name": "probe", "steps": 0})
    extension = json.loads(
        (realization.REALIZATIONS / "hallway-open-0.1.0.gazebo.json").read_text()
    )
    assert only.values["base_pose"]["position"] == realization.probe_start(
        world["spec"], extension
    )
    assert {"geom_a": "floor", "geom_b": "probe", "depth": 0.0} in only.values[
        "contacts"
    ]


@gazebo
def test_probe_steps_in_gazebo_and_reports_only_ground_truth(sim):
    observations = sim.run({"name": "probe", "steps": 10})
    assert len(observations) == 11
    assert all(isinstance(item, SimulationObservation) for item in observations)
    assert [item.step for item in observations] == list(range(11))
    assert observations[-1].time_s == pytest.approx(10 * DEFAULT_CONTROL_DT_S)
    for item in observations:
        assert set(item.values) <= ALLOWED_VALUE_KEYS
        z = item.values["base_pose"]["position"][2]
        assert z == pytest.approx(
            observations[0].values["base_pose"]["position"][2], abs=0.01
        )
        assert any(
            "floor" in (c["geom_a"], c["geom_b"]) for c in item.values["contacts"]
        )


@gazebo
def test_robot_trial_steps_in_gazebo_and_reports_joints_sensors_contacts(
    world_0_2, minimal_robot_model
):
    simulator = GazeboSimulator()
    simulator.setup(
        {
            "trial": "mini-gazebo",
            "world": copy.deepcopy(world_0_2),
            "robot": "mini",
            "robot_model": minimal_robot_model,
            "start": "spawn-entrance",
        }
    )
    robot = _FakeRobot(minimal_robot_model, targets={"hip_act": 0.2})
    observations = simulator.run_with_robot({"name": "mini-gazebo", "steps": 5}, robot)
    simulator.stop()
    assert len(observations) == 6
    assert len(robot.calls) == 5
    assert observations[0].values["base_pose"]["position"][0] == pytest.approx(
        -2.5, abs=0.02
    )
    assert "hip_joint" in observations[-1].values["joints"]
    assert set(observations[-1].values["sensors"]) == {
        "local_linvel",
        "gyro",
        "orientation",
    }


@gazebo
def test_identical_spec_twice_gives_identical_observations(config):
    runs = []
    for _ in range(2):
        simulator = GazeboSimulator()
        simulator.setup(copy.deepcopy(config))
        runs.append(simulator.run({"name": "probe", "steps": 5}))
        simulator.stop()
    assert runs[0] == runs[1]


@gazebo
def test_robot_geoms_with_zero_masks_collide_with_world_without_self_collision(
    tmp_path, world_0_2
):
    """Robot geoms with contype/conaffinity 0/0 collide with world without self-collision."""
    xml = """<mujoco model="zero-mask-bot">
  <compiler angle="radian"/>
  <default>
    <geom contype="0" conaffinity="0"/>
  </default>
  <worldbody>
    <body name="trunk" pos="0 0.652 0.15">
      <freejoint/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="torso" type="box" size="0.1 0.1 0.1"/>
      <geom name="overlap" type="box" size="0.1 0.1 0.1"/>
      <site name="imu" pos="0 0 0"/>
      <body name="arm" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="arm_joint" type="hinge" axis="0 1 0" damping="1.0" range="-1 1"/>
        <geom name="arm_box" type="box" size="0.08 0.08 0.08"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="arm_act" joint="arm_joint" kp="5" forcerange="-5 5" inheritrange="1"/>
  </actuator>
  <sensor>
    <velocimeter site="imu" name="local_linvel"/>
  </sensor>
</mujoco>
"""
    xml_path = tmp_path / "zero_mask.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    robot_model = {
        "format": "mjcf",
        "path": str(xml_path),
        "sha256": digest,
        "base_body": "trunk",
        "keyframe": None,
        "actuators": ["arm_act"],
        "sensors": ["local_linvel"],
        "control_dt_s": 0.02,
    }
    simulator = GazeboSimulator()
    simulator.setup(
        {
            "trial": "zero-mask-parity",
            "world": copy.deepcopy(world_0_2),
            "robot": "zero-mask",
            "robot_model": robot_model,
        }
    )
    robot = _FakeRobot(robot_model, targets={"arm_act": 0.0})
    observations = simulator.run_with_robot(
        {"name": "zero-mask-parity", "steps": 15}, robot
    )
    simulator.stop()

    assert len(observations) == 16
    # Overlapping 0/0 geoms must rest on the floor without falling through (free fall
    # over 0.3 s would reach z ~= -0.29 m) or exploding from self-collision.
    final_z = observations[-1].values["base_pose"]["position"][2]
    assert 0.05 <= final_z <= 0.25
    stepped_contacts = [c for obs in observations[1:] for c in obs.values["contacts"]]
    assert any("wall-left" in (c["geom_a"], c["geom_b"]) for c in stepped_contacts), (
        "Expected 0/0 robot geom to record wall-left contact after stepping"
    )
    assert any("floor" in (c["geom_a"], c["geom_b"]) for c in stepped_contacts), (
        "Expected 0/0 robot geom to record floor contact after stepping"
    )


@gazebo
def test_empty_initial_targets_hold_keyframe_ctrl_in_gazebo(tmp_path, world_0_2):
    """Empty targets and run() actively hold keyframe ctrl (or 0.0) in Gazebo."""
    xml = """<mujoco model="hold-ctrl-bot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.25">
      <inertial pos="0 0 0" mass="20.0" diaginertia="1.0 1.0 1.0"/>
      <geom name="base_box" type="box" size="0.25 0.25 0.25"/>
      <site name="imu" pos="0 0 0"/>
      <body name="arm" pos="0 0 0.15">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="arm_joint" type="hinge" axis="0 1 0" damping="0.5" range="-1.5 1.5"/>
        <geom name="arm_box" type="box" pos="0.1 0 0" size="0.03 0.03 0.03"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="arm_act" joint="arm_joint" kp="20" kv="1" forcerange="-10 10" inheritrange="1"/>
  </actuator>
  <sensor>
    <velocimeter site="imu" name="local_linvel"/>
  </sensor>
  <keyframe>
    <key name="bent" qpos="0.0" ctrl="0.8"/>
    <key name="zero_q" qpos="0.5"/>
  </keyframe>
</mujoco>
"""
    xml_path = tmp_path / "hold_ctrl.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()

    def _model(keyframe):
        return {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": digest,
            "base_body": "base",
            "keyframe": keyframe,
            "actuators": ["arm_act"],
            "sensors": ["local_linvel"],
            "control_dt_s": 0.02,
        }

    # With keyframe ctrl=0.8 and empty targets={}, joint must move toward +0.8.
    sim_hold = GazeboSimulator()
    sim_hold.setup(
        {
            "trial": "hold-keyframe-ctrl",
            "world": copy.deepcopy(world_0_2),
            "robot": "hold-ctrl",
            "robot_model": _model("bent"),
        }
    )
    obs_empty = sim_hold.run_with_robot(
        {"name": "hold-keyframe-ctrl", "steps": 25},
        _FakeRobot(_model("bent"), targets={}),
    )
    obs_no_robot = sim_hold.run({"name": "hold-run-only", "steps": 25})
    sim_hold.stop()
    assert obs_empty[-1].values["joints"]["arm_joint"]["position"] > 0.5
    assert obs_no_robot[-1].values["joints"]["arm_joint"]["position"] > 0.5

    # Without keyframe ctrl, empty targets={} actively drive toward ctrl=0.0.
    sim_zero = GazeboSimulator()
    sim_zero.setup(
        {
            "trial": "hold-zero-ctrl",
            "world": copy.deepcopy(world_0_2),
            "robot": "hold-ctrl",
            "robot_model": _model("zero_q"),
        }
    )
    obs_zero = sim_zero.run_with_robot(
        {"name": "hold-zero-ctrl", "steps": 25},
        _FakeRobot(_model("zero_q"), targets={}),
    )
    sim_zero.stop()
    assert obs_zero[-1].values["joints"]["arm_joint"]["position"] < 0.2


@gazebo
def test_velocity_actuators_drive_measured_wheel_velocity_and_base_motion(
    tmp_path, world_0_2
):
    """<velocity> actuators track target wheel speeds and advance the base in Gazebo."""
    xml = """<mujoco model="velocity-wheel-bot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 0.04">
      <freejoint name="base_joint"/>
      <inertial pos="0 0 0" mass="0.8" diaginertia="0.005 0.005 0.005"/>
      <geom name="chassis" type="box" pos="0 0 0.02" size="0.06 0.05 0.02" friction="0.0 0.0 0.0"/>
      <geom name="caster_front" type="sphere" pos="0.05 0 -0.02" size="0.02" friction="0.0 0.0 0.0"/>
      <geom name="caster_back" type="sphere" pos="-0.05 0 -0.02" size="0.02" friction="0.0 0.0 0.0"/>
      <site name="imu" pos="0 0 0"/>
      <body name="wheel_left_link" pos="0 0.08 0">
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-3 1e-3 1e-3"/>
        <joint name="wheel_left_joint" type="hinge" axis="0 1 0" damping="0.0"/>
        <geom name="left_tire" type="cylinder" size="0.04 0.01" euler="1.57079632679 0 0" friction="1.0 0.0 0.0"/>
      </body>
      <body name="wheel_right_link" pos="0 -0.08 0">
        <inertial pos="0 0 0" mass="0.05" diaginertia="1e-3 1e-3 1e-3"/>
        <joint name="wheel_right_joint" type="hinge" axis="0 1 0" damping="0.0"/>
        <geom name="right_tire" type="cylinder" size="0.04 0.01" euler="1.57079632679 0 0" friction="1.0 0.0 0.0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="wheel_left_actuator" ctrllimited="true" ctrlrange="-30.0 30.0" forcerange="-0.5 0.5" gear="1" kv="0.5" joint="wheel_left_joint"/>
    <velocity name="wheel_right_actuator" ctrllimited="true" ctrlrange="-30.0 30.0" forcerange="-0.5 0.5" gear="1" kv="0.5" joint="wheel_right_joint"/>
  </actuator>
  <sensor>
    <velocimeter site="imu" name="local_linvel"/>
  </sensor>
</mujoco>
"""
    xml_path = tmp_path / "velocity_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    robot_model = {
        "format": "mjcf",
        "path": str(xml_path),
        "sha256": digest,
        "base_body": "base",
        "keyframe": None,
        "actuators": ["wheel_left_actuator", "wheel_right_actuator"],
        "sensors": ["local_linvel"],
        "control_dt_s": 0.02,
    }
    simulator = GazeboSimulator()
    simulator.setup(
        {
            "trial": "velocity-wheel-parity",
            "world": copy.deepcopy(world_0_2),
            "robot": "velocity-bot",
            "robot_model": robot_model,
            "start": "spawn-entrance",
        }
    )
    obs_fwd = simulator.run_with_robot(
        {"name": "vel-forward", "steps": 25},
        _FakeRobot(
            robot_model,
            targets={"wheel_left_actuator": 4.0, "wheel_right_actuator": 4.0},
        ),
    )
    obs_zero = simulator.run_with_robot(
        {"name": "vel-zero", "steps": 25},
        _FakeRobot(
            robot_model,
            targets={"wheel_left_actuator": 0.0, "wheel_right_actuator": 0.0},
        ),
    )
    simulator.stop()

    fwd_left_v = obs_fwd[-1].values["joints"]["wheel_left_joint"]["velocity"]
    fwd_right_v = obs_fwd[-1].values["joints"]["wheel_right_joint"]["velocity"]
    zero_left_v = obs_zero[-1].values["joints"]["wheel_left_joint"]["velocity"]
    zero_right_v = obs_zero[-1].values["joints"]["wheel_right_joint"]["velocity"]
    fwd_dx = (
        obs_fwd[-1].values["base_pose"]["position"][0]
        - obs_fwd[0].values["base_pose"]["position"][0]
    )
    zero_dx = (
        obs_zero[-1].values["base_pose"]["position"][0]
        - obs_zero[0].values["base_pose"]["position"][0]
    )
    assert 2.5 <= fwd_left_v <= 5.0
    assert 2.5 <= fwd_right_v <= 5.0
    assert fwd_dx > 0.04
    assert abs(zero_left_v) < 0.2
    assert abs(zero_right_v) < 0.2
    assert abs(zero_dx) < 0.005


@gazebo
def test_geared_motor_and_position_actuators_scale_torque_and_effort(
    tmp_path, world_0_2
):
    """Non-unit gear scales <motor>/<position> torque/SDF effort and <position> equilibrium."""
    xml = """<mujoco model="geared-arm-bot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 1.0">
      <freejoint name="base_joint"/>
      <inertial pos="0 0 0" mass="100.0" diaginertia="100 100 100"/>
      <body name="motor_unit" pos="0 0 0.1">
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
        <joint name="j_motor_unit" type="hinge" axis="0 0 1" damping="0.0"/>
        <geom name="g_motor_unit" type="box" size="0.05 0.05 0.02" contype="4" conaffinity="0"/>
      </body>
      <body name="motor_geared" pos="0 0 0.2">
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
        <joint name="j_motor_geared" type="hinge" axis="0 0 1" damping="0.0"/>
        <geom name="g_motor_geared" type="box" size="0.05 0.05 0.02" contype="4" conaffinity="0"/>
      </body>
      <body name="pos_geared" pos="0 0 0.3">
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
        <joint name="j_pos_geared" type="hinge" axis="0 0 1" damping="0.0"/>
        <geom name="g_pos_geared" type="box" size="0.05 0.05 0.02" contype="4" conaffinity="0"/>
      </body>
      <body name="pos_sat" pos="0 0 0.4">
        <inertial pos="0 0 0" mass="1.0" diaginertia="0.1 0.1 0.1"/>
        <joint name="j_pos_sat" type="hinge" axis="0 0 1" damping="0.0"/>
        <geom name="g_pos_sat" type="box" size="0.05 0.05 0.02" contype="4" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_unit" joint="j_motor_unit" gear="1.0" forcerange="-0.2 0.2"/>
    <motor name="m_geared" joint="j_motor_geared" gear="2.0" forcerange="-0.2 0.2"/>
    <position name="p_geared" joint="j_pos_geared" kp="10.0" kv="1.0" gear="2.0" forcerange="-10.0 10.0"/>
    <position name="p_sat" joint="j_pos_sat" kp="10.0" kv="0.0" gear="2.0" forcerange="-0.2 0.2"/>
  </actuator>
</mujoco>
"""
    xml_path = tmp_path / "geared_arm_bot.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    robot_model = {
        "format": "mjcf",
        "path": str(xml_path),
        "sha256": digest,
        "base_body": "base",
        "keyframe": None,
        "actuators": ["m_unit", "m_geared", "p_geared", "p_sat"],
        "sensors": [],
        "control_dt_s": 0.02,
    }
    simulator = GazeboSimulator()
    simulator.setup(
        {
            "trial": "geared-motor-position",
            "world": copy.deepcopy(world_0_2),
            "robot": "geared-arm-bot",
            "robot_model": robot_model,
            "start": "spawn-entrance",
        }
    )
    obs = simulator.run_with_robot(
        {"name": "geared-motor-position", "steps": 25},
        _FakeRobot(
            robot_model,
            targets={"m_unit": 1.0, "m_geared": 1.0, "p_geared": 1.0, "p_sat": 10.0},
        ),
    )
    simulator.stop()

    final_joints = obs[-1].values["joints"]
    v_unit = final_joints["j_motor_unit"]["velocity"]
    v_geared = final_joints["j_motor_geared"]["velocity"]
    q_pos = final_joints["j_pos_geared"]["position"]
    v_pos_sat = final_joints["j_pos_sat"]["velocity"]
    # I=0.1, t=0.5s: unit tau=0.2 -> v=1.0 rad/s; geared motor/saturated position tau=0.4 -> v=2.0 rad/s.
    assert v_unit == pytest.approx(1.0, abs=0.15)
    assert v_geared == pytest.approx(2.0, abs=0.2)
    assert v_geared / v_unit == pytest.approx(2.0, rel=0.15)
    assert v_pos_sat == pytest.approx(2.0, abs=0.2)
    assert v_pos_sat / v_unit == pytest.approx(2.0, rel=0.15)
    # Equilibrium for gear*q == u is q = 1.0 / 2.0 = 0.5 rad (not 1.0 rad).
    assert q_pos == pytest.approx(0.5, abs=0.05)


@gazebo
def test_multiple_actuators_on_same_joint_sum_torques(tmp_path, world_0_2):
    """Two actuators driving one hinge joint must sum torques instead of overwriting."""
    xml = """<mujoco model="dual-actuator-arm">
  <compiler angle="radian"/>
  <worldbody>
    <body name="base" pos="0 0 1.0">
      <freejoint name="base_joint"/>
      <inertial pos="0 0 0" mass="100.0" diaginertia="10 10 10"/>
      <body name="arm" pos="0 0 0">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.02 0.02 0.02"/>
        <joint name="arm_joint" type="hinge" axis="0 1 0" damping="0.05"/>
        <geom name="arm_geom" type="box" size="0.1 0.02 0.02" contype="4" conaffinity="0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="arm_joint" forcerange="-5 5"/>
    <motor name="m2" joint="arm_joint" forcerange="-5 5"/>
  </actuator>
</mujoco>
"""
    xml_path = tmp_path / "dual_act.xml"
    xml_path.write_text(xml, encoding="utf-8")
    digest = hashlib.sha256(xml_path.read_bytes()).hexdigest()
    robot_model = {
        "format": "mjcf",
        "path": str(xml_path),
        "sha256": digest,
        "base_body": "base",
        "keyframe": None,
        "actuators": ["m1", "m2"],
        "sensors": [],
        "control_dt_s": 0.02,
    }
    simulator = GazeboSimulator()
    simulator.setup(
        {
            "trial": "dual-actuator-sum",
            "world": copy.deepcopy(world_0_2),
            "robot": "dual-act-bot",
            "robot_model": robot_model,
            "start": "spawn-entrance",
        }
    )
    try:
        obs_cancel = simulator.run_with_robot(
            {"name": "cancel", "steps": 15},
            _FakeRobot(robot_model, targets={"m1": 0.2, "m2": -0.2}),
        )
        obs_sum = simulator.run_with_robot(
            {"name": "sum", "steps": 15},
            _FakeRobot(robot_model, targets={"m1": 0.2, "m2": 0.2}),
        )
        obs_single = simulator.run_with_robot(
            {"name": "single", "steps": 15},
            _FakeRobot(robot_model, targets={"m1": 0.2, "m2": 0.0}),
        )
    finally:
        simulator.stop()

    q_cancel = obs_cancel[-1].values["joints"]["arm_joint"]["position"]
    q_sum = obs_sum[-1].values["joints"]["arm_joint"]["position"]
    q_single = obs_single[-1].values["joints"]["arm_joint"]["position"]
    assert abs(q_cancel) < 1e-3
    assert q_single > 0.1
    assert q_sum == pytest.approx(2.0 * q_single, rel=0.05)


def test_check_robots_own_model_non_mapping_raises_contract_validation_error():
    from livingproof_sim import ContractValidationError

    from livingproof_sim_gazebo.simulator import _check_robots_own_model

    for bad in ("not-a-mapping", ["list"], 123, None):
        with pytest.raises(ContractValidationError) as exc_info:
            _check_robots_own_model(bad)
        assert exc_info.value.key == "robot_model"


def test_read_observation_invalid_json_omits_raw_stderr_and_stdout(tmp_path):
    import os

    from livingproof_sim_gazebo.simulator import _RobotWorkerSession

    secret = "SYNTHETIC_SECRET_MARKER_9f3c"
    stderr_path = tmp_path / "worker.stderr"
    stderr_path.write_text(f"fatal OGRE2 error {secret}\n", encoding="utf-8")
    r_fd, w_fd = os.pipe()
    os.write(w_fd, f"not-valid-json {secret}\n".encode())
    os.close(w_fd)
    r_file = os.fdopen(r_fd, "rb")
    try:

        class _FakeProc:
            stdout = r_file
            stdin = None

            def kill(self):
                pass

            def wait(self, timeout=None):
                return 1

        session = _RobotWorkerSession(_FakeProc(), stderr_path)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="category=invalid_json") as exc_info:
            session.read_observation()
        assert secret not in str(exc_info.value)
        assert exc_info.value.__cause__ is None
        assert secret in session.last_stderr
    finally:
        r_file.close()


def test_robot_loop_checks_nonzero_worker_exit_without_screencast(monkeypatch):
    from contextlib import contextmanager

    from livingproof_sim_gazebo import simulator as sim_mod

    class _BadExitSession:
        returncode = 137
        last_stderr = "worker crashed on shutdown SYNTHETIC_SECRET_MARKER_a1"

        def read_observation(self):
            return {
                "base_pose": {
                    "position": [0.0, 0.0, 0.5],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "joints": {},
                "sensors": {},
                "contacts": [],
            }

        def step(self, targets):
            return self.read_observation()

    @contextmanager
    def _fake_open(sdf, meta):
        yield _BadExitSession()

    monkeypatch.setattr(sim_mod, "_open_robot_session", _fake_open)
    sim = sim_mod.GazeboSimulator()
    sim._period_steps = 20
    sim._timestep = 0.001
    with pytest.raises(RuntimeError, match=r"rc=137.*category=worker_exit") as exc_info:
        sim._robot_loop("<sdf/>", {}, 0, {}, None)
    assert "worker crashed on shutdown" not in str(exc_info.value)
    assert "SYNTHETIC_SECRET_MARKER_a1" not in str(exc_info.value)


def test_point_box_within_probe_tol_validates_tol():
    import math
    from collections import UserString
    from decimal import Decimal
    from fractions import Fraction

    from livingproof_sim_gazebo.simulator import (
        _contacts,
        _point_box_within_probe_tol,
    )

    box = {"centre": [0.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0]}
    for bad_tol in (
        math.nan,
        math.inf,
        -math.inf,
        True,
        False,
        "0.1",
        UserString("0.1"),
        Decimal("0.1"),
        Fraction(1, 10),
        None,
    ):
        hit, depth = _point_box_within_probe_tol((0.5, 0.0, 0.0), box, 0.0, bad_tol)  # type: ignore[arg-type]
        assert hit is False
        assert math.isnan(depth)
        hit_r, depth_r = _point_box_within_probe_tol(
            (0.55, 0.0, 0.0),
            box,
            bad_tol,
            0.05,  # type: ignore[arg-type]
        )
        assert hit_r is False
        assert math.isnan(depth_r)
        assert _contacts([0.55, 0.0, 0.0], bad_tol, [{"name": "b", **box}]) == []  # type: ignore[arg-type]
    for neg_radius in (-0.1, -1e-9):
        for pt in ((0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (0.55, 0.0, 0.0)):
            hit_n, depth_n = _point_box_within_probe_tol(pt, box, neg_radius, 0.2)
            assert hit_n is False
            assert math.isnan(depth_n)
            assert _contacts(list(pt), neg_radius, [{"name": "b", **box}]) == []
    assert _point_box_within_probe_tol((0.5, 0.0, 0.0), box, 0.0, 0.0) == (True, 0.0)
    assert _point_box_within_probe_tol((0.5 + 1e-9, 0.0, 0.0), box, 0.0, 1e-9) == (
        True,
        0.0,
    )
    hit_miss, depth_miss = _point_box_within_probe_tol(
        (0.5 + 2e-9, 0.0, 0.0), box, 0.0, 1e-9
    )
    assert hit_miss is False
    assert math.isnan(depth_miss)


def test_start_pose_and_empty_worker_stdout_guards(monkeypatch):
    import math
    import subprocess
    from collections import UserString
    from decimal import Decimal
    from fractions import Fraction

    from livingproof_sim import ContractValidationError

    from livingproof_sim_gazebo import simulator as sim_mod

    huge = 10**5000
    spec = {
        "id": "w",
        "places": [
            {
                "name": "p1",
                "type": "pose",
                "position": [1.0, 2.0, 0.5],
                "yaw_deg": 45.0,
            },
            {
                "name": "p0",
                "type": "pose",
                "position": [1.0, 2.0, 0.0],
                "yaw_deg": 30.0,
            },
            {
                "name": "pneg0",
                "type": "pose",
                "position": [1.0, 2.0, -0.0],
                "yaw_deg": 30.0,
            },
            {
                "name": "seg",
                "type": "segment",
                "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                "reference": [0.0, 0.0, 0.0],
            },
            {
                "name": UserString("us"),
                "type": "pose",
                "position": [1.0, 2.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "nanp",
                "type": "pose",
                "position": [math.nan, 0.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "boolp",
                "type": "pose",
                "position": [True, 0.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "decp",
                "type": "pose",
                "position": [Decimal("1.0"), 0.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "fracp",
                "type": "pose",
                "position": [Fraction(1, 2), 0.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "hugep",
                "type": "pose",
                "position": [10**400, 0.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "nany",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": math.inf,
            },
            {
                "name": "booly",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": True,
            },
            {
                "name": "decy",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": Decimal("1.0"),
            },
            {
                "name": "hugey",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": 10**400,
            },
        ],
    }
    assert sim_mod._start_pose(spec, "p1") == (1.0, 2.0, 0.5, 45.0)
    assert sim_mod._start_pose(spec, "p0") == (1.0, 2.0, 30.0)
    assert sim_mod._start_pose(spec, "pneg0") == (1.0, 2.0, 30.0)
    for bad_start in (huge, UserString("p1"), True, "us", "seg"):
        with pytest.raises(ContractValidationError) as exc_info:
            sim_mod._start_pose(spec, bad_start)  # type: ignore[arg-type]
        assert exc_info.value.key == "start"
    with pytest.raises(ContractValidationError, match="<int with "):
        sim_mod._start_pose({"id": huge, "places": []}, "missing")
    for bad_place in (
        "nanp",
        "boolp",
        "decp",
        "fracp",
        "hugep",
        "nany",
        "booly",
        "decy",
        "hugey",
    ):
        with pytest.raises(ContractValidationError) as exc_info:
            sim_mod._start_pose(spec, bad_place)
        assert exc_info.value.key == "start"

    class _WorkerProc:
        stdout = None
        stderr = None
        returncode = 0

        def __init__(self, out: str, err: str):
            self._out = out
            self._err = err

        def communicate(self, timeout=None):
            return self._out, self._err

    for empty_stdout in ("", "\n", "   \n"):
        monkeypatch.setattr(
            subprocess,
            "Popen",
            lambda *args, out=empty_stdout, **kwargs: _WorkerProc(out, "no output"),
        )
        with pytest.raises(RuntimeError, match="no output"):
            sim_mod._worker("<sdf/>", 1, 1)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda *args, **kwargs: _WorkerProc('{"samples": []}\n\n', ""),
    )
    assert sim_mod._worker("<sdf/>", 0, 1) == []


def test_contacts_pitched_ramp_tiny_depth_precision_and_start_pose_non_dict():
    import math

    from livingproof_sim import ContractValidationError

    from livingproof_sim_gazebo import realization
    from livingproof_sim_gazebo import simulator as sim_mod

    ramp = {
        "name": "ramp-1",
        "role": "ramp",
        "type": "box",
        "centre": [0.0, 0.0, 0.5],
        "size": [2.0, 1.0, 0.1],
        "axis": "x",
        "pitch_deg": 30.0,
    }
    prim = realization.geometry_primitives([ramp])[0]
    rad = math.radians(30.0)
    normal = (-math.sin(rad), 0.0, math.cos(rad))
    dist = 0.05 + 0.1 - 1e-13
    centre = [
        0.0 + dist * normal[0],
        0.0 + dist * normal[1],
        0.5 + dist * normal[2],
    ]
    exact_hit, exact_depth = sim_mod._point_box_within_probe_tol(
        centre, prim, 0.1, sim_mod._PROBE_CONTACT_TOL
    )
    assert exact_hit is True
    hits = sim_mod._contacts(centre, 0.1, [ramp])
    assert len(hits) == 1
    assert hits[0]["depth"] == pytest.approx(exact_depth, rel=1e-12)

    big_box = {
        "name": "big",
        "type": "box",
        "role": "wall",
        "centre": [-1e5, 0.0, 0.0],
        "size": [2e5, 1.0, 1.0],
    }
    for rad, cx in ((0.1, 0.099999999999), (1.0, 0.9999999999928)):
        hit_b, exact_b = sim_mod._point_box_within_probe_tol(
            [cx, 0.0, 0.0], big_box, rad, sim_mod._PROBE_CONTACT_TOL
        )
        assert hit_b is True
        assert exact_b > 0.0
        hits_b = sim_mod._contacts([cx, 0.0, 0.0], rad, [big_box])
        assert len(hits_b) == 1
        assert hits_b[0]["depth"] == pytest.approx(exact_b, rel=1e-12)

    with pytest.raises(ContractValidationError) as exc_info:
        sim_mod._start_pose({"id": "w", "places": ["bad"]}, "missing")
    assert exc_info.value.key == "start"


def test_start_pose_and_contacts_reject_subclasses_and_bad_places():
    from livingproof_sim import ContractValidationError

    from livingproof_sim_gazebo import simulator as sim_mod

    class _MyFloat(float):
        pass

    class _MyInt(int):
        pass

    for bad_places in (None, "abc", 123, {}):
        with pytest.raises(
            ContractValidationError, match="places must be a list"
        ) as exc_info:
            sim_mod._start_pose({"id": "w", "places": bad_places}, "s")
        assert exc_info.value.key == "start"

    spec = {
        "id": "w",
        "places": [
            {
                "name": "pos_sub",
                "type": "pose",
                "position": [_MyFloat(1.0), 0.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "pos_int_sub",
                "type": "pose",
                "position": [_MyInt(1), 0.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "yaw_sub",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": _MyFloat(45.0),
            },
        ],
    }
    for name in ("pos_sub", "pos_int_sub", "yaw_sub"):
        with pytest.raises(ContractValidationError) as exc_info:
            sim_mod._start_pose(spec, name)
        assert exc_info.value.key == "start"

    box = {"name": "b", "centre": [0.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0]}
    assert (
        sim_mod._point_box_within_probe_tol([0.5, 0.0, 0.0], box, _MyFloat(0.1), 0.0)[0]
        is False
    )
    assert (
        sim_mod._point_box_within_probe_tol([0.5, 0.0, 0.0], box, _MyInt(1), 0.0)[0]
        is False
    )
    assert (
        sim_mod._point_box_within_probe_tol([0.5, 0.0, 0.0], box, 0.1, _MyFloat(0.0))[0]
        is False
    )
    assert sim_mod._contacts([0.5, 0.0, 0.0], _MyFloat(0.1), [box]) == []
    assert sim_mod._contacts([0.5, 0.0, 0.0], _MyInt(1), [box]) == []


def test_validate_time_span_rejects_overflow_and_uint64_in_all_modes(monkeypatch):
    import math
    from contextlib import nullcontext

    from livingproof_sim_gazebo import realization
    from livingproof_sim_gazebo import simulator as sim_mod

    sim_mod._validate_time_span(0, 1, 1e300)
    sim_mod._validate_time_span(1, 1, 1e300)
    for bad_steps, bad_period, bad_dt in (
        (10**9, 1, 1e300),
        (2, 1, 10**308),
        (1, 1, math.nan),
    ):
        with pytest.raises(ValueError, match="not finite float seconds"):
            sim_mod._validate_time_span(bad_steps, bad_period, bad_dt)
    with pytest.raises(ValueError, match="uint64"):
        sim_mod._validate_time_span(realization.MAX_UINT64, 2, 0.001)

    launched: list[str] = []
    monkeypatch.setattr(
        sim_mod, "_worker", lambda *_args, **_kwargs: launched.append("probe") or []
    )
    monkeypatch.setattr(
        sim_mod,
        "_open_robot_session",
        lambda *_args, **_kwargs: launched.append("robot"),
    )

    sim = sim_mod.GazeboSimulator()
    sim._ready = True
    sim._period_steps = 1
    sim._timestep = 1e300
    sim._sdf = "<sdf/>"
    sim._start_probe = [0.0, 0.0, 0.1]
    sim._radius = 0.1
    sim._geometry = []

    assert len(sim.run({"steps": 0})) == 1
    with pytest.raises(ValueError, match="not finite float seconds"):
        sim.run({"steps": 10**9})
    sim._period_steps = 2
    sim._timestep = 0.001
    with pytest.raises(ValueError, match="uint64"):
        sim.run({"steps": realization.MAX_UINT64})

    class _FakeTranslated:
        def __init__(self) -> None:
            self.model_name = "r"
            self.base_body = "base"
            self.joints: list[dict] = []
            self.actuators: list[dict] = []
            self.sensors: list[dict] = []
            self.colliders: list[dict] = []
            self.initial_joint_positions: dict[str, float] = {}
            self.initial_actuator_targets: dict[str, float] = {}
            self.initial_link_states: dict[str, dict] = {
                "base": {"pos": [0.0, 0.0, 0.0]}
            }

    sim._translated = _FakeTranslated()  # type: ignore[assignment]
    sim._period_steps = 1
    sim._timestep = 1e300
    with pytest.raises(ValueError, match="not finite float seconds"):
        sim.run({"steps": 10**9})
    sim._period_steps = 2
    sim._timestep = 0.001
    with pytest.raises(ValueError, match="uint64"):
        sim.run({"steps": realization.MAX_UINT64})

    class _DummyRobot:
        def model(self):
            raise AssertionError("not called")

        def control(self, _sensors, _command):
            return {}

    sim._setup_has_robot_model = True
    sim._period_steps = 1
    sim._timestep = 1e300
    with pytest.raises(ValueError, match="not finite float seconds"):
        sim.run_with_robot({"steps": 10**9}, _DummyRobot())  # type: ignore[arg-type]
    sim._period_steps = 2
    sim._timestep = 0.001
    with pytest.raises(ValueError, match="uint64"):
        sim.run_with_robot(
            {"steps": realization.MAX_UINT64},
            _DummyRobot(),  # type: ignore[arg-type]
        )
    assert launched == []

    # run_with_robot validates against the newly installed robot's _period_steps/_timestep.
    class _ModelHolder:
        def to_config(self):
            return {"name": "own"}

    class _OwnRobot:
        def model(self):
            return _ModelHolder()

        def control(self, _sensors, _command):
            return {}

    sim._setup_has_robot_model = False
    sim._world = ({}, "w", "0.1.0", "0" * 64)
    sim._period_steps = 1
    sim._timestep = 0.001
    monkeypatch.setattr(sim_mod, "_check_robots_own_model", lambda _m: None)

    def _fake_install(_world, _own, _start, *, validated=None):
        sim._period_steps = 1
        sim._timestep = 1e300

    monkeypatch.setattr(sim, "_install", _fake_install)
    with pytest.raises(ValueError, match="not finite float seconds"):
        sim.run_with_robot({"steps": 10**9}, _OwnRobot())  # type: ignore[arg-type]
    assert launched == []

    class _FakeSession:
        returncode = 0
        last_stderr = ""

        def read_observation(self):
            return {
                "base_pose": {
                    "position": [0.0, 0.0, 0.0],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            }

    sim._setup_has_robot_model = True
    sim._period_steps = 1
    sim._timestep = 1e300
    monkeypatch.setattr(
        sim_mod,
        "_open_robot_session",
        lambda *_args, **_kwargs: nullcontext(_FakeSession()),
    )
    obs = sim.run_with_robot({"steps": 0}, _DummyRobot())  # type: ignore[arg-type]
    assert len(obs) == 1 and obs[0].time_s == 0.0


def test_session_timeout_and_eof_omit_raw_stderr_and_skip_graceful_wait(
    tmp_path, monkeypatch
):
    import os
    import selectors

    from livingproof_sim_gazebo import simulator as sim_mod

    secret = "SYNTHETIC_SECRET_MARKER_t42"
    stderr_path = tmp_path / "worker.stderr"
    stderr_path.write_text(f"raw stderr {secret}\n", encoding="utf-8")

    # Timeout path sets _killed and skips the 20s wait on close().
    class _EmptySelector:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def register(self, *_a, **_kw):
            pass

        def select(self, timeout=None):
            return []

    real_selector = getattr(selectors, "PollSelector", selectors.SelectSelector)
    monkeypatch.setattr(selectors, "PollSelector", _EmptySelector)

    from types import SimpleNamespace

    class _TimeoutProc:
        stdout = SimpleNamespace(closed=True, fileno=lambda: 99)
        stdin = None
        stderr = None

        def __init__(self):
            self.killed = False
            self.wait_timeouts = []

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            self.wait_timeouts.append(timeout)
            return -9

    tp = _TimeoutProc()
    sess = sim_mod._RobotWorkerSession(tp, stderr_path)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match="category=worker_timeout") as exc_info:
        sess.read_observation()
    assert secret not in str(exc_info.value)
    assert tp.killed is True
    sess.close()
    assert sim_mod.CLOSE_WAIT_TIMEOUT_S not in tp.wait_timeouts

    # EOF path classifies worker_exit without leaking raw stderr.
    monkeypatch.setattr(selectors, "PollSelector", real_selector)
    r_fd, w_fd = os.pipe()
    os.close(w_fd)
    r_file = os.fdopen(r_fd, "rb")
    try:

        class _EofProc:
            stdout = r_file
            stdin = None
            stderr = None

            def kill(self):
                raise AssertionError("fallback kill should not run on EOF")

            def wait(self, timeout=None):
                return 2

        sess_eof = sim_mod._RobotWorkerSession(_EofProc(), stderr_path)  # type: ignore[arg-type]
        with pytest.raises(
            RuntimeError, match=r"category=worker_exit, rc=2"
        ) as exc_eof:
            sess_eof.read_observation()
        assert secret not in str(exc_eof.value)
        assert secret in sess_eof.last_stderr
    finally:
        r_file.close()

    # Empty GZ_IP / GZ_PARTITION are replaced with isolated defaults.
    monkeypatch.setenv("GZ_IP", "")
    monkeypatch.setenv("GZ_PARTITION", "")
    env = sim_mod._transport_env("robot")
    assert env["GZ_IP"] == "127.0.0.1"
    assert env["GZ_PARTITION"].startswith("livingproof_robot_")


def test_trial_worker_callback_guards_and_strict_json(tmp_path, monkeypatch):
    import importlib
    import os
    import subprocess
    import sys
    import types

    import livingproof_sim_gazebo as pkg
    from livingproof_sim_gazebo import simulator as sim_mod

    def _fake_popen_factory(returncode, stdout, stderr, *, seen=None):
        class _FakeStream:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        class _FakeProc:
            def __init__(self, cmd, **kwargs):
                self.pid = 777
                self.returncode = returncode
                self.stdout = _FakeStream()
                self.stderr = _FakeStream()
                self.timeouts = []
                if seen is not None:
                    seen.append((cmd, kwargs, self))

            def communicate(self, timeout=None):
                self.timeouts.append(timeout)
                return stdout, stderr

            def wait(self, timeout=None):
                self.timeouts.append(timeout)
                return self.returncode

        return _FakeProc

    secret = "SYNTHETIC_TRIAL_SECRET_77c1"
    normal_seen = []
    monkeypatch.setattr(
        subprocess,
        "Popen",
        _fake_popen_factory(7, f"out {secret}\n", f"err {secret}\n", seen=normal_seen),
    )
    with pytest.raises(
        RuntimeError, match=r"category=trial_worker_exit, rc=7"
    ) as exit_exc:
        sim_mod._worker("<sdf/>", 1, 1)
    assert secret not in str(exit_exc.value)
    assert normal_seen[0][2].stdout.closed and normal_seen[0][2].stderr.closed

    monkeypatch.setattr(
        subprocess, "Popen", _fake_popen_factory(0, "", f"err {secret}\n")
    )
    with pytest.raises(
        RuntimeError, match=r"category=trial_worker_no_output, rc=0"
    ) as empty_exc:
        sim_mod._worker("<sdf/>", 1, 1)
    assert secret not in str(empty_exc.value)

    for bad_out in (
        '{"samples": [NaN]}\n',
        '{"samples": [1e309]}\n',
        '{"samples": [-1e309]}\n',
        "[" * 10000 + "]" * 10000 + "\n",
        "[1, 2]\n",
        '{"samples": "bad"}\n',
    ):
        monkeypatch.setattr(subprocess, "Popen", _fake_popen_factory(0, bad_out, ""))
        with pytest.raises(RuntimeError, match=r"category=trial_worker_invalid_json"):
            sim_mod._worker("<sdf/>", 1, 1)

    timeout_cmd = [
        f"/synthetic/{secret}/python",
        "-m",
        "livingproof_sim_gazebo._trial_worker",
        f"/tmp/{secret}/world.sdf",
    ]

    def _fake_timeout_popen_factory(seen, events=None, *, drain_exc=None):
        def _popen(cmd, **kwargs):
            proc = _fake_popen_factory(None, "", "", seen=seen)(cmd, **kwargs)

            def _communicate(timeout=None):
                proc.timeouts.append(timeout)
                raise subprocess.TimeoutExpired(cmd=timeout_cmd, timeout=timeout or 1)

            def _wait(timeout=None):
                if events is not None:
                    events.append(("wait", timeout))
                proc.timeouts.append(timeout)
                if drain_exc is not None:
                    raise drain_exc
                return proc.returncode

            proc.communicate = _communicate
            proc.wait = _wait
            return proc

        return _popen

    timeout_seen = []
    timeout_events = []
    monkeypatch.setattr(
        sim_mod,
        "_kill_process_group",
        lambda proc: timeout_events.append(("kill", proc.pid)),
    )
    monkeypatch.setattr(
        subprocess,
        "Popen",
        _fake_timeout_popen_factory(timeout_seen, events=timeout_events),
    )
    with pytest.raises(
        RuntimeError, match=r"category=trial_worker_timeout"
    ) as timeout_exc:
        sim_mod._worker("<sdf/>", 1, 1)
    assert secret not in str(timeout_exc.value)
    assert timeout_exc.value.__cause__ is None
    assert timeout_exc.value.__suppress_context__ is True
    assert timeout_seen[0][1]["start_new_session"] is True
    assert timeout_events == [("kill", 777), ("wait", 5)]
    assert timeout_seen[0][2].timeouts == [sim_mod.WORKER_TIMEOUT_S, 5]
    assert timeout_seen[0][2].stdout.closed and timeout_seen[0][2].stderr.closed

    # Post-kill wait(timeout=5) failure must still map cleanly to trial_worker_timeout.
    for drain_exc in (
        subprocess.TimeoutExpired(cmd=timeout_cmd, timeout=5),
        OSError(f"wait failed {secret}"),
    ):
        drain_seen = []
        monkeypatch.setattr(
            subprocess,
            "Popen",
            _fake_timeout_popen_factory(drain_seen, drain_exc=drain_exc),
        )
        with pytest.raises(
            RuntimeError, match=r"category=trial_worker_timeout"
        ) as drain_err:
            sim_mod._worker("<sdf/>", 1, 1)
        assert secret not in str(drain_err.value)
        assert drain_err.value.__cause__ is None
        assert drain_err.value.__suppress_context__ is True
        assert drain_seen[0][2].stdout.closed and drain_seen[0][2].stderr.closed

    # OSError from process-group kill during timeout cleanup must still reap and map cleanly.
    kill_err_seen = []

    def _raising_kill(_proc):
        raise OSError(f"kill failed {secret}")

    monkeypatch.setattr(sim_mod, "_kill_process_group", _raising_kill)
    monkeypatch.setattr(subprocess, "Popen", _fake_timeout_popen_factory(kill_err_seen))
    with pytest.raises(
        RuntimeError, match=r"category=trial_worker_timeout"
    ) as timeout_kill_exc:
        sim_mod._worker("<sdf/>", 1, 1)
    assert secret not in str(timeout_kill_exc.value)
    assert timeout_kill_exc.value.__cause__ is None
    assert timeout_kill_exc.value.__suppress_context__ is True
    assert kill_err_seen[0][2].timeouts == [sim_mod.WORKER_TIMEOUT_S, 5]

    # Non-timeout communicate errors map to trial_worker_io_error without leaking paths.
    for comm_exc in (
        OSError(f"pipe read failed {secret}"),
        ValueError(f"bad fd {secret}"),
    ):
        io_seen = []

        def _make_io_popen(seen, exc=comm_exc):
            def _popen(cmd, **kwargs):
                proc = _fake_popen_factory(None, "", "", seen=seen)(cmd, **kwargs)

                def _communicate(timeout=None):
                    proc.timeouts.append(timeout)
                    raise exc

                proc.communicate = _communicate
                return proc

            return _popen

        monkeypatch.setattr(subprocess, "Popen", _make_io_popen(io_seen))
        with pytest.raises(
            RuntimeError, match=r"category=trial_worker_io_error"
        ) as io_err:
            sim_mod._worker("<sdf/>", 1, 1)
        assert secret not in str(io_err.value)
        assert io_err.value.__cause__ is None
        assert io_err.value.__suppress_context__ is True
        assert io_seen[0][2].timeouts == [sim_mod.WORKER_TIMEOUT_S, 5]
        assert io_seen[0][2].stdout.closed and io_seen[0][2].stderr.closed

    # BaseException cleanup suppresses OSError from _kill_process_group and preserves the error.
    base_seen = []

    def _kb_popen(cmd, **kwargs):
        proc = _fake_popen_factory(None, "", "", seen=base_seen)(cmd, **kwargs)

        def _communicate(timeout=None):
            proc.timeouts.append(timeout)
            raise KeyboardInterrupt()

        proc.communicate = _communicate
        return proc

    monkeypatch.setattr(subprocess, "Popen", _kb_popen)
    with pytest.raises(KeyboardInterrupt):
        sim_mod._worker("<sdf/>", 1, 1)
    assert base_seen[0][2].timeouts == [sim_mod.WORKER_TIMEOUT_S, 5]
    assert base_seen[0][2].stdout.closed and base_seen[0][2].stderr.closed

    # Invalid UTF-8 bytes preserve non-zero exit code instead of masking it as io_error.
    monkeypatch.setattr(subprocess, "Popen", _fake_popen_factory(7, b"\xffbad", b""))
    with pytest.raises(RuntimeError, match=r"category=trial_worker_exit, rc=7"):
        sim_mod._worker("<sdf/>", 1, 1)
    monkeypatch.setattr(subprocess, "Popen", _fake_popen_factory(0, b"\xffbad", b""))
    with pytest.raises(RuntimeError, match=r"category=trial_worker_io_error"):
        sim_mod._worker("<sdf/>", 1, 1)

    # Process-launch OSError and ValueError must not expose local executable or path markers.
    for launch_exc in (
        FileNotFoundError(
            2, "No such file or directory", f"/synthetic/{secret}/python"
        ),
        ValueError(f"embedded null byte /synthetic/{secret}"),
    ):
        monkeypatch.setattr(
            subprocess,
            "Popen",
            lambda *_a, _e=launch_exc, **_kw: (_ for _ in ()).throw(_e),
        )
        with pytest.raises(
            RuntimeError, match=r"category=trial_worker_launch_error"
        ) as trial_launch_exc:
            sim_mod._worker("<sdf/>", 1, 1)
        assert secret not in str(trial_launch_exc.value)
        assert trial_launch_exc.value.__cause__ is None
        assert trial_launch_exc.value.__suppress_context__ is True

    for robot_launch_exc_in in (
        PermissionError(13, "Permission denied", f"/synthetic/{secret}/python"),
        ValueError(f"bad argv /synthetic/{secret}"),
    ):
        monkeypatch.setattr(
            subprocess,
            "Popen",
            lambda *_a, _e=robot_launch_exc_in, **_kw: (_ for _ in ()).throw(_e),
        )
        with (
            pytest.raises(
                RuntimeError, match=r"category=worker_launch_error"
            ) as robot_launch_exc,
            sim_mod._open_robot_session("<sdf/>", {}),
        ):
            pass
        assert secret not in str(robot_launch_exc.value)
        assert robot_launch_exc.value.__cause__ is None
        assert robot_launch_exc.value.__suppress_context__ is True

    # Setup errors and cleanup OSError must not leak temp paths or mask primary errors.
    import tempfile

    real_tmp_dir = tempfile.TemporaryDirectory
    monkeypatch.setattr(
        tempfile,
        "TemporaryDirectory",
        lambda **_kw: (_ for _ in ()).throw(OSError(f"/tmp/{secret}/denied")),
    )
    with pytest.raises(
        RuntimeError, match=r"category=trial_worker_setup_error"
    ) as trial_setup_exc:
        sim_mod._worker("<sdf/>", 1, 1)
    assert secret not in str(trial_setup_exc.value)
    assert trial_setup_exc.value.__cause__ is None

    with (
        pytest.raises(
            RuntimeError, match=r"category=worker_setup_error"
        ) as robot_setup_exc,
        sim_mod._open_robot_session("<sdf/>", {}),
    ):
        pass
    assert secret not in str(robot_setup_exc.value)
    assert robot_setup_exc.value.__cause__ is None

    cleanup_called = []

    class _CleanupFailTmp:
        def __init__(self, prefix=""):
            self._inner = real_tmp_dir(prefix=prefix)
            self.name = self._inner.name

        def cleanup(self):
            cleanup_called.append(True)
            self._inner.cleanup()
            raise OSError(f"cleanup failed /tmp/{secret}")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _CleanupFailTmp)
    monkeypatch.setattr(subprocess, "Popen", _fake_popen_factory(7, "", ""))
    with pytest.raises(RuntimeError, match=r"category=trial_worker_exit, rc=7"):
        sim_mod._worker("<sdf/>", 1, 1)
    assert cleanup_called == [True]

    callbacks = {}
    server_cfg = {"return_value": True, "boom": False}

    class _Pos:
        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 1.0

    class _Pose:
        def pos(self):
            return _Pos()

    class _Info:
        def __init__(self, iterations, paused=False):
            self.iterations = iterations
            self.paused = paused

    class _Link:
        def __init__(self, _ent):
            pass

        def world_pose(self, _ecm):
            if server_cfg["boom"]:
                raise AssertionError("trial callback boom")
            return _Pose()

    class _Model:
        def __init__(self, _ent):
            pass

        def link_by_name(self, _ecm, _name):
            return 1

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, _name):
            return 1

    class _Server:
        def run(self, _blocking, total, _paused):
            callbacks["post"](_Info(0, paused=True), None)
            callbacks["post"](_Info(total), None)
            return server_cfg["return_value"]

    class _TestFixture:
        def __init__(self, _path):
            pass

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _Server()

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_sim8 = types.ModuleType("gz.sim8")
    gz_sim8.Link = _Link
    gz_sim8.Model = _Model
    gz_sim8.TestFixture = _TestFixture
    gz_sim8.World = _World
    gz_sim8.world_entity = lambda _ecm: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math7)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)

    prev = sys.modules.pop("livingproof_sim_gazebo._trial_worker", None)
    had_attr = hasattr(pkg, "_trial_worker")
    prev_attr = getattr(pkg, "_trial_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._trial_worker")
        monkeypatch.setenv("GZ_IP", "")
        monkeypatch.setenv("GZ_PARTITION", "")
        worker.configure_transport_env()
        assert os.environ["GZ_IP"] == "127.0.0.1"
        assert os.environ["GZ_PARTITION"].startswith("livingproof_trial_")

        sdf_path = tmp_path / "world.sdf"
        sdf_path.write_text("<sdf/>", encoding="utf-8")
        monkeypatch.setattr(
            sys,
            "argv",
            ["_trial_worker", str(sdf_path), '{"periods": 1, "period_steps": 1}'],
        )
        server_cfg.update({"return_value": False, "boom": False})
        with pytest.raises(RuntimeError, match="server.run\\(\\) returned False"):
            worker.main()

        server_cfg.update({"return_value": True, "boom": True})
        with pytest.raises(AssertionError, match="trial callback boom"):
            worker.main()

        # Happy path skips paused update and emits JSON samples.
        import io
        import json
        from contextlib import redirect_stdout

        server_cfg.update({"return_value": True, "boom": False})
        buf = io.StringIO()
        with redirect_stdout(buf):
            worker.main()
        assert json.loads(buf.getvalue().strip()) == {"samples": [[0.0, 0.0, 1.0]]}

        # Reject invalid CLI request JSON and null/bool/negative Gazebo entity IDs.
        for bad_req in ('{"periods": 1e309, "period_steps": 1}', "[1, 2]", "{}"):
            monkeypatch.setattr(sys, "argv", ["_trial_worker", str(sdf_path), bad_req])
            with pytest.raises(SystemExit, match="invalid trial request JSON"):
                worker.main()
        monkeypatch.setattr(
            sys,
            "argv",
            ["_trial_worker", str(sdf_path), '{"periods": 1, "period_steps": 1}'],
        )
        for bad_ent in (0, -1, False, True, None):
            monkeypatch.setattr(worker, "world_entity", lambda _ecm, e=bad_ent: e)
            with pytest.raises(RuntimeError, match="world"):
                worker.main()
        monkeypatch.setattr(worker, "world_entity", lambda _ecm: 1)
    finally:
        if prev is None:
            sys.modules.pop("livingproof_sim_gazebo._trial_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._trial_worker"] = prev
        if had_attr:
            pkg._trial_worker = prev_attr
        elif hasattr(pkg, "_trial_worker"):
            delattr(pkg, "_trial_worker")


def test_read_observation_error_payload_and_non_object_json(tmp_path):
    import json
    import os

    from livingproof_sim_gazebo.simulator import _RobotWorkerSession

    secret = "SYNTHETIC_PAYLOAD_SECRET_44b2"
    token_secret = "synthetic_marker_44b2"
    stderr_path = tmp_path / "worker.stderr"
    stderr_path.write_text("", encoding="utf-8")

    cases = [
        (
            json.dumps({"ok": False, "error": f"/home/alice {secret}"}),
            "category=worker_error",
            secret,
            True,
        ),
        (
            json.dumps({"ok": False, "error": token_secret}),
            "category=worker_error",
            token_secret,
            True,
        ),
        (
            json.dumps(
                {
                    "ok": False,
                    "category": f"bad category {secret}",
                    "error": f"detail {secret}",
                }
            ),
            "category=worker_error",
            secret,
            True,
        ),
        (
            json.dumps(
                {
                    "ok": False,
                    "category": token_secret,
                    "error": f"detail {token_secret}",
                }
            ),
            "category=worker_error",
            token_secret,
            True,
        ),
        (
            json.dumps(
                {
                    "ok": False,
                    "category": f"worker_error:{token_secret}",
                    "error": f"worker_error:{token_secret}",
                }
            ),
            "category=worker_error",
            token_secret,
            True,
        ),
        (
            json.dumps(
                {
                    "ok": False,
                    "category": f"worker_callback_error:Token_{token_secret}",
                    "error": f"detail {token_secret}",
                }
            ),
            "category=worker_error",
            token_secret,
            True,
        ),
        (
            # Must not fall back from category to error even for an allowlisted error token.
            json.dumps(
                {
                    "ok": False,
                    "category": None,
                    "error": "screencast_no_image",
                }
            ),
            r"category=worker_error\)$",
            "screencast_no_image",
            True,
        ),
        (
            json.dumps(
                {
                    "ok": False,
                    "category": "screencast_no_image",
                    "error": f"log {secret}",
                }
            ),
            r"category=screencast_no_image\)$",
            secret,
            True,
        ),
        (
            json.dumps(
                {
                    "ok": False,
                    "category": "worker_callback_error:AssertionError",
                    "error": f"log {secret}",
                }
            ),
            r"category=worker_callback_error:AssertionError\)$",
            secret,
            True,
        ),
        (
            json.dumps(
                {
                    "ok": False,
                    "category": "worker_error:RuntimeError",
                    "error": f"log {secret}",
                }
            ),
            r"category=worker_error:RuntimeError\)$",
            secret,
            True,
        ),
        ("[1, 2]", "category=invalid_json", secret, False),
    ]
    for line, pattern, absent_marker, expect_local in cases:
        r_fd, w_fd = os.pipe()
        os.write(w_fd, (line + "\n").encode("utf-8"))
        os.close(w_fd)
        r_file = os.fdopen(r_fd, "rb")
        try:

            class _FakeProc:
                stdout = r_file
                stdin = None

                def kill(self):
                    pass

                def wait(self, timeout=None):
                    return 1

            session = _RobotWorkerSession(_FakeProc(), stderr_path)  # type: ignore[arg-type]
            with pytest.raises(RuntimeError, match=pattern) as exc_info:
                session.read_observation()
            assert absent_marker not in str(exc_info.value)
            if expect_local:
                assert absent_marker in session.last_stderr
        finally:
            r_file.close()


def test_worker_error_category_allowlist_rejects_spoofs_and_bad_prefixes():
    from livingproof_sim_gazebo._worker_errors import (
        DEFAULT_WORKER_ERROR_CATEGORY,
        SAFE_WORKER_ERROR_CATEGORIES,
        normalize_worker_error_category,
        safe_worker_error_category,
        worker_exception_category,
    )

    class _SpoofStr(str):
        def __str__(self) -> str:
            return "LEAK_TOKEN"

    fake_builtin_name_cls = type(
        _SpoofStr("ValueError"), (Exception,), {"__module__": "builtins"}
    )
    fake_builtin_identity_cls = type(
        "ValueError", (Exception,), {"__module__": "builtins"}
    )

    assert (
        safe_worker_error_category({"category": _SpoofStr("screencast_no_image")})
        == DEFAULT_WORKER_ERROR_CATEGORY
    )
    assert (
        safe_worker_error_category({"error": "screencast_no_image"})
        == DEFAULT_WORKER_ERROR_CATEGORY
    )
    assert (
        normalize_worker_error_category("bad_token", fallback="also_bad_token")
        == DEFAULT_WORKER_ERROR_CATEGORY
    )
    assert (
        normalize_worker_error_category(
            "bad_token", fallback=_SpoofStr("screencast_no_image")
        )
        == DEFAULT_WORKER_ERROR_CATEGORY
    )
    assert (
        worker_exception_category("arbitrary_prefix", RuntimeError("x"))
        == DEFAULT_WORKER_ERROR_CATEGORY
    )
    assert (
        worker_exception_category(_SpoofStr("worker_error"), RuntimeError("x"))
        == DEFAULT_WORKER_ERROR_CATEGORY
    )
    assert (
        worker_exception_category("worker_error", fake_builtin_name_cls("x"))
        == "worker_error"
    )
    assert (
        worker_exception_category("worker_error", fake_builtin_identity_cls("x"))
        == "worker_error"
    )
    assert (
        worker_exception_category("worker_error", RuntimeError("x"))
        in SAFE_WORKER_ERROR_CATEGORIES
    )


def test_robot_session_kill_and_screencast_setup_guards(monkeypatch, tmp_path):
    import io
    import os
    import subprocess
    import tempfile
    from contextlib import contextmanager
    from types import SimpleNamespace

    from livingproof_sim_gazebo import realization
    from livingproof_sim_gazebo import simulator as sim_mod

    # 1. _kill_process_group and realization._kill_worker_group skip already-reaped procs
    #    and _kill_process_group returns False when proc.kill() raises OSError.
    killpg_calls = []
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: killpg_calls.append((pid, sig)))

    class _ReapedProc:
        pid = 801
        returncode = 0

        def kill(self):
            raise AssertionError("must not kill reaped proc")

    assert sim_mod._kill_process_group(_ReapedProc()) is False
    realization._kill_worker_group(_ReapedProc())
    assert killpg_calls == []

    class _KillErrProc:
        pid = 802
        returncode = None

        def kill(self):
            raise PermissionError("denied")

    monkeypatch.setattr(os, "getpgid", lambda _pid: 999)
    assert sim_mod._kill_process_group(_KillErrProc()) is False

    # 2. _robot_loop classifies force-kill with rc=-9 as worker_timeout, not worker_exit.
    class _KilledRcSession:
        returncode = -9
        _killed = True
        last_stderr = ""

        def read_observation(self):
            return {
                "base_pose": {
                    "position": [0.0, 0.0, 0.25],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "joints": {},
                "sensors": {},
                "contacts": [],
            }

    @contextmanager
    def _yield_killed(_sdf, _meta):
        yield _KilledRcSession()

    monkeypatch.setattr(sim_mod, "_open_robot_session", _yield_killed)
    sim = sim_mod.GazeboSimulator()
    sim._period_steps = 20
    sim._timestep = 0.001
    with pytest.raises(
        RuntimeError, match=r"\(rc=-9\).*category=worker_timeout"
    ) as loop_exc:
        sim._robot_loop("<sdf/>", {}, 0, {}, None)
    assert "category=worker_exit" not in str(loop_exc.value)

    # 3. read_observation handles selector/read errors, raising _kill_process_group on timeout,
    #    truthy non-bool ok, and non-dict values.
    import selectors

    stderr_path = tmp_path / "worker.log"
    stderr_path.write_text("", encoding="utf-8")

    class _FakeStream(io.BytesIO):
        def __init__(self, data=b""):
            super().__init__(data)

    class _PipeReader:
        def __init__(self, data: bytes):
            r_fd, w_fd = os.pipe()
            if data:
                os.write(w_fd, data)
            os.close(w_fd)
            self._file = os.fdopen(r_fd, "rb")

        def fileno(self):
            return self._file.fileno()

        @property
        def closed(self):
            return self._file.closed

        def close(self):
            self._file.close()

    class _SessionProc:
        def __init__(self, stdout, *, wait_exc=None, wait_rc=0):
            self.pid = 803
            self.returncode = None
            self.stdin = _FakeStream()
            self.stdout = stdout
            self.stderr = _FakeStream()
            self.wait_timeouts = []
            self._wait_exc = wait_exc
            self._wait_rc = wait_rc

        def wait(self, timeout=None):
            self.wait_timeouts.append(timeout)
            if self._wait_exc is not None and len(self.wait_timeouts) == 1:
                raise self._wait_exc
            return self._wait_rc

    def _raise_kill(_proc, **_kw):
        raise OSError("kill failed")

    monkeypatch.setattr(sim_mod, "_kill_process_group", _raise_kill)

    # selector ValueError -> worker_io_error.
    class _ErrSelector:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def register(self, *_a, **_kw):
            pass

        def select(self, timeout=None):
            raise ValueError("fd out of range")

    real_selector = getattr(selectors, "PollSelector", selectors.SelectSelector)
    monkeypatch.setattr(selectors, "PollSelector", _ErrSelector)
    p_sel = _SessionProc(_PipeReader(b""))
    sess_sel = sim_mod._RobotWorkerSession(p_sel, stderr_path)
    with pytest.raises(RuntimeError, match=r"category=worker_io_error, rc=0"):
        sess_sel.read_observation()
    p_sel.stdout.close()
    assert p_sel.wait_timeouts == [5]

    # os.read OSError -> worker_io_error.
    monkeypatch.setattr(selectors, "PollSelector", real_selector)
    real_os_read = os.read
    monkeypatch.setattr(
        os, "read", lambda *_a: (_ for _ in ()).throw(OSError("bad read"))
    )
    p_rl = _SessionProc(_PipeReader(b"ok\n"))
    sess_rl = sim_mod._RobotWorkerSession(p_rl, stderr_path)
    with pytest.raises(RuntimeError, match=r"category=worker_io_error, rc=0"):
        sess_rl.read_observation()
    p_rl.stdout.close()
    assert p_rl.wait_timeouts == [5]
    monkeypatch.setattr(os, "read", real_os_read)

    # Timeout suppresses OSError from _kill_process_group and keeps _killed False.
    class _EmptySelector:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def register(self, *_a, **_kw):
            pass

        def select(self, timeout=None):
            return []

    monkeypatch.setattr(selectors, "PollSelector", _EmptySelector)
    p_to = _SessionProc(_PipeReader(b""), wait_rc=-9)
    sess_to = sim_mod._RobotWorkerSession(p_to, stderr_path)
    with pytest.raises(RuntimeError, match=r"category=worker_timeout"):
        sess_to.read_observation()
    p_to.stdout.close()
    assert sess_to._killed is False
    assert sess_to.returncode == -9
    assert p_to.wait_timeouts == [5]

    # close() timeout suppresses OSError from _kill_process_group and keeps _killed False.
    p_cl = _SessionProc(
        _FakeStream(),
        wait_exc=subprocess.TimeoutExpired(cmd="worker", timeout=20),
        wait_rc=-9,
    )
    sess_cl = sim_mod._RobotWorkerSession(p_cl, stderr_path)
    sess_cl.close()
    assert sess_cl._killed is False
    assert sess_cl.returncode == -9
    assert p_cl.wait_timeouts == [sim_mod.CLOSE_WAIT_TIMEOUT_S, 5]
    assert p_cl.stdin.closed and p_cl.stdout.closed and p_cl.stderr.closed

    # close() suppresses OSError from proc.wait(timeout=CLOSE_WAIT_TIMEOUT_S).
    p_cl_os = _SessionProc(_FakeStream(), wait_exc=OSError("ECHILD"))
    sess_cl_os = sim_mod._RobotWorkerSession(p_cl_os, stderr_path)
    sess_cl_os.close()
    assert sess_cl_os.returncode is None
    assert p_cl_os.stdin.closed and p_cl_os.stdout.closed and p_cl_os.stderr.closed

    # Truthy non-bool ok and non-dict values are rejected.
    monkeypatch.setattr(selectors, "PollSelector", real_selector)
    p_ok = _SessionProc(_PipeReader(b'{"ok": 1, "values": {}}\n'))
    sess_ok = sim_mod._RobotWorkerSession(p_ok, stderr_path)
    with pytest.raises(RuntimeError, match=r"category=worker_error"):
        sess_ok.read_observation()
    p_ok.stdout.close()

    p_vals = _SessionProc(_PipeReader(b'{"ok": true, "values": []}\n'))
    sess_vals = sim_mod._RobotWorkerSession(p_vals, stderr_path)
    with pytest.raises(RuntimeError, match=r"category=invalid_json"):
        sess_vals.read_observation()
    p_vals.stdout.close()

    # 4. _execute_robot skips screencast TemporaryDirectory when cast_name is None,
    #    and maps setup OSError when recording.
    sim._sdf = "<sdf/>"
    sim._robot_model = {"name": "bot"}
    sim._geometry = []
    sim._gravity = (0.0, 0.0, -9.81)
    sim._translated = SimpleNamespace(
        model_name="bot",
        base_body="base",
        joints=[],
        actuators=[],
        sensors=[],
        colliders=[],
        initial_joint_positions={},
        initial_actuator_targets={},
        initial_link_states={"base": {"pos": [0.0, 0.0, 0.2]}},
    )
    sim._media_dir = None
    monkeypatch.setattr(sim, "_robot_loop", lambda *_a, **_kw: [])
    tmp_calls = []
    monkeypatch.setattr(
        tempfile,
        "TemporaryDirectory",
        lambda **kw: tmp_calls.append(kw) or (_ for _ in ()).throw(OSError("no tmp")),
    )
    assert sim._execute_robot(0, {}, None, None) == []
    assert tmp_calls == []

    sim._media_dir = tmp_path
    with pytest.raises(RuntimeError, match=r"category=screencast_setup_error"):
        sim._execute_robot(0, {}, None, {"name": "t1"})
    assert len(tmp_calls) == 1


def test_session_selector_buffering_bounds_and_worker_validation(tmp_path, monkeypatch):
    import io
    import os
    import subprocess
    from contextlib import suppress

    from livingproof_sim_gazebo import simulator as sim_mod

    stderr_path = tmp_path / "worker.log"
    stderr_path.write_text("x" * 6000 + "TAIL_MARKER", encoding="utf-8")

    def _make_pipe(data: bytes):
        r_fd, w_fd = os.pipe()
        if data:
            os.write(w_fd, data)
        os.close(w_fd)
        return os.fdopen(r_fd, "rb")

    class _Proc:
        def __init__(self, stdout, *, wait_rc=0, wait_exc=None):
            self.pid = 910
            self.returncode = None
            self.stdin = io.BytesIO()
            self.stdout = stdout
            self.stderr = io.BytesIO()
            self._wait_rc = wait_rc
            self._wait_exc = wait_exc

        def wait(self, timeout=None):
            if self._wait_exc is not None:
                raise self._wait_exc
            return self._wait_rc

    monkeypatch.setattr(sim_mod, "_kill_process_group", lambda *_a, **_kw: True)

    # 1. Two JSON lines delivered in one pipe chunk are buffered across calls.
    p_multi = _Proc(
        _make_pipe(
            b'{"ok": true, "values": {"step": 1}}\n{"ok": true, "values": {"step": 2}}\n'
        )
    )
    sess_multi = sim_mod._RobotWorkerSession(p_multi, stderr_path)
    try:
        assert sess_multi.read_observation() == {"step": 1}
        assert sess_multi.read_observation() == {"step": 2}
    finally:
        p_multi.stdout.close()

    # 2. Partial line without newline still hits STEP_TIMEOUT_S.
    r_fd, w_fd = os.pipe()
    os.write(w_fd, b'{"ok": true')
    r_partial = os.fdopen(r_fd, "rb")
    monkeypatch.setattr(sim_mod, "STEP_TIMEOUT_S", 0.05)
    p_part = _Proc(r_partial, wait_rc=-9)
    sess_part = sim_mod._RobotWorkerSession(p_part, stderr_path)
    try:
        with pytest.raises(RuntimeError, match=r"category=worker_timeout"):
            sess_part.read_observation()
        assert sess_part._killed is True
        assert sess_part.last_stderr.endswith("TAIL_MARKER")
        assert len(sess_part.last_stderr) <= 1000
    finally:
        with suppress(OSError):
            os.close(w_fd)
        r_partial.close()

    # 3. Line exceeding MAX_IPC_LINE_BYTES fails with worker_io_error.
    monkeypatch.setattr(sim_mod, "MAX_IPC_LINE_BYTES", 32)
    monkeypatch.setattr(sim_mod, "STEP_TIMEOUT_S", 5.0)
    p_big = _Proc(_make_pipe(b"a" * 64 + b"\n"))
    sess_big = sim_mod._RobotWorkerSession(p_big, stderr_path)
    try:
        with pytest.raises(RuntimeError, match=r"category=worker_io_error"):
            sess_big.read_observation()
    finally:
        p_big.stdout.close()

    # 4. Invalid UTF-8 bytes decode with replacement -> invalid_json (not worker_io_error).
    monkeypatch.setattr(sim_mod, "MAX_IPC_LINE_BYTES", 1024)
    p_utf8 = _Proc(_make_pipe(b"\xff\xfe bad\n"))
    sess_utf8 = sim_mod._RobotWorkerSession(p_utf8, stderr_path)
    try:
        with pytest.raises(RuntimeError, match=r"category=invalid_json"):
            sess_utf8.read_observation()
    finally:
        p_utf8.stdout.close()

    # 5. _abort_and_wait preserves prior returncode and marks _killed when wait raises OSError.
    p_wait_err = _Proc(_make_pipe(b""), wait_exc=OSError("ECHILD"))
    sess_wait_err = sim_mod._RobotWorkerSession(p_wait_err, stderr_path)
    sess_wait_err.returncode = 7
    try:
        assert sess_wait_err._abort_and_wait() == 7
        assert sess_wait_err._killed is True
        assert sess_wait_err.returncode == 7
    finally:
        p_wait_err.stdout.close()

    # 6. raw_error in last_stderr is capped to 1000 chars.
    monkeypatch.setattr(sim_mod, "MAX_IPC_LINE_BYTES", 4096)
    stderr_empty = tmp_path / "empty.log"
    stderr_empty.write_text("", encoding="utf-8")
    p_err = _Proc(_make_pipe((f'{{"ok": false, "error": "{"e" * 2000}"}}\n').encode()))
    sess_err = sim_mod._RobotWorkerSession(p_err, stderr_empty)
    try:
        with pytest.raises(RuntimeError, match=r"category=worker_error"):
            sess_err.read_observation()
        assert len(sess_err.last_stderr) == 1000
    finally:
        p_err.stdout.close()

    # 7. _worker passes stderr=DEVNULL, runs _transport_env inside setup guard,
    #    and rejects bool, wrong-length, wrong-count, and huge-int samples.
    monkeypatch.setattr(
        sim_mod,
        "_transport_env",
        lambda _prefix: (_ for _ in ()).throw(OSError("urandom failed")),
    )
    with pytest.raises(RuntimeError, match=r"category=trial_worker_setup_error"):
        sim_mod._worker("<sdf/>", 1, 1)

    monkeypatch.setattr(
        sim_mod, "_transport_env", lambda _prefix: {"GZ_IP": "127.0.0.1"}
    )
    seen_kwargs = []
    for bad_out in (
        '{"samples": [[0.0, 0.0, true]]}\n',
        '{"samples": [[0.0, 0.0]]}\n',
        '{"samples": []}\n',
        f'{{"samples": [[0.0, 0.0, {10**400}]]}}\n',
    ):

        class _FakeWorkerProc:
            returncode = 0
            stdout = io.StringIO(bad_out)
            stderr = None

            def __init__(self, payload=bad_out):
                self._payload = payload

            def communicate(self, timeout=None):
                return self._payload, ""

        monkeypatch.setattr(
            subprocess,
            "Popen",
            lambda *a, cls=_FakeWorkerProc, **kw: seen_kwargs.append(kw) or cls(),
        )
        with pytest.raises(RuntimeError, match=r"category=trial_worker_invalid_json"):
            sim_mod._worker("<sdf/>", 1, 1)
    assert all(kw["stderr"] is subprocess.DEVNULL for kw in seen_kwargs)


def test_worker_session_pipe_error_recovery_cause_sanitization_and_stream_closed(
    tmp_path, monkeypatch
):
    import json
    import os
    import subprocess

    from livingproof_sim_gazebo import simulator as sim_mod

    # 1. step() recovers an already-emitted categorized error frame on BrokenPipeError.
    stderr_path = tmp_path / "worker.stderr"
    stderr_path.write_text("", encoding="utf-8")
    r_fd, w_fd = os.pipe()
    os.write(
        w_fd,
        (
            json.dumps(
                {
                    "ok": False,
                    "category": "screencast_no_image",
                    "error": "screencast_no_image",
                }
            )
            + "\n"
        ).encode(),
    )
    os.close(w_fd)
    r_file = os.fdopen(r_fd, "rb")

    class _BrokenStdin:
        closed = False

        def write(self, _data):
            raise BrokenPipeError("worker exited")

        def flush(self):
            pass

        def close(self):
            self.closed = True

    class _Proc:
        stdin = _BrokenStdin()
        stdout = r_file
        stderr = None

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 1

    try:
        session = sim_mod._RobotWorkerSession(_Proc(), stderr_path)  # type: ignore[arg-type]
        with pytest.raises(
            RuntimeError, match="category=screencast_no_image"
        ) as exc_step:
            session.step({})
        assert exc_step.value.__cause__ is None
        assert session.last_error_category == "screencast_no_image"
    finally:
        r_file.close()

    # 2. abort() and close() tolerate streams lacking a .closed attribute.
    class _NoClosed:
        pass

    class _NoClosedProc:
        stdin = _NoClosed()
        stdout = _NoClosed()
        stderr = _NoClosed()

        def wait(self, timeout=None):
            return 0

    nc_session = sim_mod._RobotWorkerSession(_NoClosedProc(), stderr_path)  # type: ignore[arg-type]
    nc_session.abort()
    nc_session.close()

    # 3. _worker() invalid JSON drops __cause__ so raw stdout isn't leaked via JSONDecodeError.doc.
    secret = "SECRET_TRIAL_STDOUT_8821"

    class _BadJsonTrialProc:
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            return (f"bad-json {secret}\n", "")

    monkeypatch.setattr(
        sim_mod, "_transport_env", lambda _prefix: {"GZ_IP": "127.0.0.1"}
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_kw: _BadJsonTrialProc())
    with pytest.raises(
        RuntimeError, match="category=trial_worker_invalid_json"
    ) as exc_trial:
        sim_mod._worker("<sdf/>", 1, 1)
    assert secret not in str(exc_trial.value)
    assert exc_trial.value.__cause__ is None


def test_worker_sets_devnull_and_abort_keeps_fallback_kill_disabled(
    tmp_path, monkeypatch
):
    """_abort_and_wait keeps fallback_kill=False and _worker isolates stdin to DEVNULL."""
    import livingproof_sim_gazebo.simulator as sim_mod

    kill_calls: list[dict] = []

    def _spy_kill(proc, **kwargs):
        kill_calls.append({"proc": proc, "kwargs": kwargs})
        return True

    class _Proc:
        stdin = None
        stdout = None
        stderr = None

        def wait(self, timeout=None):
            return -9

    monkeypatch.setattr(sim_mod, "_kill_process_group", _spy_kill)
    session = sim_mod._RobotWorkerSession(_Proc(), tmp_path / "stderr.log")  # type: ignore[arg-type]
    assert session._abort_and_wait() == -9
    assert len(kill_calls) == 1
    assert kill_calls[0]["kwargs"].get("fallback_kill") is False

    popen_kwargs: list[dict] = []

    class _TrialProc:
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            return ('{"samples": [[0.0, 0.0, 0.5]]}\n', "")

    def _spy_popen(*_a, **kw):
        popen_kwargs.append(kw)
        return _TrialProc()

    monkeypatch.setattr(
        sim_mod, "_transport_env", lambda _prefix: {"GZ_IP": "127.0.0.1"}
    )
    monkeypatch.setattr(subprocess, "Popen", _spy_popen)
    assert sim_mod._worker("<sdf/>", 1, 1) == [[0.0, 0.0, 0.5]]
    assert popen_kwargs[0]["stdin"] is subprocess.DEVNULL


def test_worker_setup_sanitizes_encoding_and_type_errors():
    """Unencodable or non-str SDF inputs raise sanitized setup categories; non-finite meta still raises ValueError."""
    from livingproof_sim_gazebo import simulator as sim_mod

    for bad_sdf in ("\ud800", None):
        with (
            pytest.raises(RuntimeError, match="category=worker_setup_error"),
            sim_mod._open_robot_session(bad_sdf, {"ok": True}),  # type: ignore[arg-type]
        ):
            pass
        with pytest.raises(RuntimeError, match="category=trial_worker_setup_error"):
            sim_mod._worker(bad_sdf, 1, 1)  # type: ignore[arg-type]
    with (
        pytest.raises(ValueError),
        sim_mod._open_robot_session("<sdf/>", {"x": float("inf")}),
    ):
        pass


def test_open_robot_session_cleans_up_if_session_init_interrupted(monkeypatch):
    """If _RobotWorkerSession() raises after Popen, kill the process group and close pipes."""
    from livingproof_sim_gazebo import simulator as sim_mod

    closed: list[str] = []
    killed: list[object] = []

    class _Stream:
        def __init__(self, name: str):
            self._name = name
            self.closed = False

        def close(self) -> None:
            self.closed = True
            closed.append(self._name)

    class _Proc:
        def __init__(self):
            self.pid = 777
            self.returncode = None
            self.stdin = _Stream("stdin")
            self.stdout = _Stream("stdout")
            self.stderr = _Stream("stderr")

        def wait(self, timeout=None):
            self.returncode = -9
            return -9

    monkeypatch.setattr(
        sim_mod, "_transport_env", lambda _prefix: {"GZ_IP": "127.0.0.1"}
    )
    monkeypatch.setattr(sim_mod.subprocess, "Popen", lambda *_a, **_kw: _Proc())
    monkeypatch.setattr(
        sim_mod, "_kill_process_group", lambda proc, **_kw: killed.append(proc)
    )

    def _boom_session(*_a, **_kw):
        raise KeyboardInterrupt("init interrupted")

    monkeypatch.setattr(sim_mod, "_RobotWorkerSession", _boom_session)
    with (
        pytest.raises(KeyboardInterrupt, match="init interrupted"),
        sim_mod._open_robot_session("<sdf/>", {"ok": True}),
    ):
        pass
    assert len(killed) == 1
    assert closed == ["stdin", "stdout", "stderr"]


def test_execute_robot_screencast_setup_sanitizes_value_and_type_errors(
    tmp_path, monkeypatch
):
    from livingproof_sim_gazebo import simulator as sim_mod

    sim = sim_mod.GazeboSimulator()
    sim._sdf = "<sdf><world name='w'></world></sdf>"
    sim._period_steps = 1
    sim._timestep = 0.01
    sim._geometry = []
    sim._gravity = (0.0, 0.0, -9.81)
    sim._media_dir = tmp_path / "media"
    sim._translated = type(
        "_T",
        (),
        {
            "sdf": "<sdf><world name='w'></world></sdf>",
            "base_body": "base",
            "initial_link_states": {"base": {"pos": [0.0, 0.0, 0.5]}},
            "joints": (),
            "actuators": (),
            "sensors": (),
            "colliders": (),
            "initial_joint_positions": {},
            "initial_actuator_targets": {},
            "model_name": "robot",
        },
    )()
    monkeypatch.setattr(sim_mod.screencast, "file_name", lambda _trial: "cast.mp4")

    monkeypatch.setattr(
        sim_mod.tempfile,
        "TemporaryDirectory",
        lambda **_kw: (_ for _ in ()).throw(ValueError("/secret/path")),
    )
    with pytest.raises(RuntimeError) as exc_val:
        sim._execute_robot(1, {}, None, {"id": "t1"})
    assert "category=screencast_setup_error" in str(exc_val.value)
    assert "/secret/path" not in str(exc_val.value)

    monkeypatch.setattr(
        sim_mod.tempfile,
        "TemporaryDirectory",
        lambda **_kw: (_ for _ in ()).throw(TypeError("/secret/path")),
    )
    with pytest.raises(RuntimeError) as exc_type:
        sim._execute_robot(1, {}, None, {"id": "t1"})
    assert "category=screencast_setup_error" in str(exc_type.value)
    assert "/secret/path" not in str(exc_type.value)


def test_simulator_ipc_close_interrupt_actuators_and_contact_guards():
    import io
    import json
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import simulator as sim_mod

    # 1. Invalid UTF-8 bytes decode with replacement and surface invalid_json.
    sess_utf8 = object.__new__(sim_mod._RobotWorkerSession)
    sess_utf8._stdout_buf = bytearray(b"\xff\xfe\n")
    sess_utf8._proc = SimpleNamespace(stdout=object(), wait=lambda timeout=None: 1)
    sess_utf8.returncode = None
    sess_utf8._killed = False
    sess_utf8._stderr_tail = lambda: ""
    with pytest.raises(RuntimeError, match="category=invalid_json"):
        sess_utf8.read_observation()

    # 2. read_observation ignores non-string payload['error'].
    sess_err = object.__new__(sim_mod._RobotWorkerSession)
    sess_err._proc = SimpleNamespace(stdout=object(), wait=lambda timeout=None: 1)
    sess_err.returncode = None
    sess_err._killed = False
    sess_err._read_stdout_line = lambda timeout_s=None: json.dumps(
        {"ok": False, "category": "worker_error", "error": ["huge", 123]}
    )
    sess_err._stderr_tail = lambda: ""
    with pytest.raises(RuntimeError, match="category=worker_error"):
        sess_err.read_observation()
    assert sess_err.last_stderr == ""

    # 3. step() rejects commands larger than MAX_IPC_LINE_BYTES before writing.
    sess_big = object.__new__(sim_mod._RobotWorkerSession)
    sess_big._proc = SimpleNamespace(stdin=io.BytesIO())
    with pytest.raises(ValueError, match="MAX_IPC_LINE_BYTES|maximum IPC line size"):
        sess_big.step({"j": "x" * sim_mod.MAX_IPC_LINE_BYTES})

    # 4. close() kills and waits when KeyboardInterrupt hits stdin.write().
    killed_pids = []
    waited = []

    class _InterruptStdin:
        closed = False

        def write(self, _data):
            raise KeyboardInterrupt("stop interrupted")

        def flush(self):
            pass

        def close(self):
            self.closed = True

    class _FakeProc:
        def __init__(self):
            self.pid = 777
            self.returncode = None
            self.stdin = _InterruptStdin()
            self.stdout = io.BytesIO()
            self.stderr = io.BytesIO()

        def wait(self, timeout=None):
            waited.append(timeout)
            self.returncode = -9
            return -9

    orig_kill = sim_mod._kill_process_group
    sim_mod._kill_process_group = lambda p: killed_pids.append(p.pid) or True
    try:
        sess_close = object.__new__(sim_mod._RobotWorkerSession)
        sess_close._proc = _FakeProc()
        sess_close._killed = False
        sess_close._aborted = False
        sess_close._close_timed_out = False
        sess_close.returncode = None
        with pytest.raises(KeyboardInterrupt, match="stop interrupted"):
            sess_close.close()
        assert killed_pids == [777]
        assert waited == [5]
        assert sess_close._proc.stdin.closed is True
    finally:
        sim_mod._kill_process_group = orig_kill

    # 5. compute_actuator_force rejects non-finite/unordered bounds and gains.
    for bad_act in (
        {
            "name": "a",
            "kind": "motor",
            "ctrllimited": True,
            "ctrlrange": [-1.0, float("nan")],
            "forcelimited": False,
        },
        {
            "name": "a",
            "kind": "motor",
            "ctrllimited": True,
            "ctrlrange": [1.0, -1.0],
            "forcelimited": False,
        },
        {
            "name": "a",
            "kind": "motor",
            "ctrllimited": False,
            "forcelimited": True,
            "forcerange": [-1.0, float("inf")],
        },
        {
            "name": "a",
            "kind": "velocity",
            "ctrllimited": False,
            "forcelimited": False,
            "kv": float("nan"),
        },
        {
            "name": "a",
            "kind": "position",
            "ctrllimited": False,
            "forcelimited": False,
            "kp": float("inf"),
            "kv": 1.0,
        },
    ):
        with pytest.raises(ValueError):
            rw.compute_actuator_force(bad_act, 0.5, 0.0, 0.0)

    # 6. compute_collider_contacts preserves same-name contacts and rejects non-finite depth.
    world_geom = [
        {
            "name": "floor",
            "role": "floor",
            "size": [4.0, 4.0, 0.1],
            "centre": [0.0, 0.0, -0.05],
        }
    ]
    same_name_col = [
        {
            "name": "floor",
            "link": "base",
            "shape": "sphere",
            "params": {"radius": 0.1},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    hits = rw.compute_collider_contacts(
        same_name_col,
        {"base": {"pos": [0.0, 0.0, 0.05], "quat": [1.0, 0.0, 0.0, 0.0]}},
        world_geom,
    )
    assert len(hits) == 1
    assert hits[0]["geom_a"] == "floor" and hits[0]["geom_b"] == "floor"
    huge_col = [
        {
            "name": "big",
            "link": "base",
            "shape": "sphere",
            "params": {"radius": 1.5e308},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    huge_geom = [
        {
            "name": "box",
            "role": "obstacle",
            "size": [1.5e308, 1.5e308, 1.5e308],
            "centre": [0.0, 0.0, 0.0],
        }
    ]
    assert (
        rw.compute_collider_contacts(
            huge_col,
            {"base": {"pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}},
            huge_geom,
        )
        == []
    )


def test_simulator_worker_launches_use_pdeathsig_on_linux(monkeypatch):
    import sys

    from livingproof_sim_gazebo import simulator as sim_mod

    seen_cmds: list[list[str]] = []

    class _DummyStream:
        closed = False

        def close(self) -> None:
            self.closed = True

    class _DummyProc:
        def __init__(self, args):
            self.args = args
            self.pid = 5151
            self.returncode = 0
            self.stdin = _DummyStream()
            self.stdout = _DummyStream()
            self.stderr = _DummyStream()

        def communicate(self, timeout=None):
            return '{"samples": [[0.0, 0.0, 0.5]]}\n', ""

        def wait(self, timeout=None):
            return 0

    def _capture_popen(cmd, **_kw):
        seen_cmds.append(list(cmd))
        return _DummyProc(cmd)

    monkeypatch.setattr(sim_mod.subprocess, "Popen", _capture_popen)
    monkeypatch.setattr(
        sim_mod, "_transport_env", lambda _prefix, _extra=None: {"GZ_IP": "127.0.0.1"}
    )
    assert sim_mod._worker("<sdf/>", 1, 1) == [[0.0, 0.0, 0.5]]

    monkeypatch.setattr(
        sim_mod,
        "_RobotWorkerSession",
        lambda proc, _stderr: type(
            "_S", (), {"close": lambda self: None, "abort": lambda self: None}
        )(),
    )
    with sim_mod._open_robot_session("<sdf/>", {"ok": True}):
        pass

    assert len(seen_cmds) == 2
    assert "livingproof_sim_gazebo._trial_worker" in seen_cmds[0]
    assert "livingproof_sim_gazebo._robot_worker" in seen_cmds[1]
    if sys.platform == "linux":
        for cmd in seen_cmds:
            assert cmd[:3] == [sys.executable, "-I", "-c"]
            assert "prctl" in cmd[3]
    seen_cmds.clear()
    monkeypatch.setattr(sys, "platform", "darwin")
    assert sim_mod._worker("<sdf/>", 1, 1) == [[0.0, 0.0, 0.5]]
    assert seen_cmds[0][0] == sys.executable
    assert "livingproof_sim_gazebo._trial_worker" in seen_cmds[0]


def test_session_close_uses_abort_wait_timeout_after_abort(tmp_path):
    from livingproof_sim_gazebo import simulator as sim_mod

    stderr_path = tmp_path / "worker.stderr"
    stderr_path.write_text("", encoding="utf-8")

    class _Stream:
        closed = False

        def fileno(self):
            raise OSError("no fd")

        def write(self, _data):
            pass

        def flush(self):
            pass

        def close(self):
            self.closed = True

    class _Proc:
        def __init__(self):
            self.stdin = _Stream()
            self.stdout = _Stream()
            self.stderr = _Stream()
            self.wait_timeouts = []

        def wait(self, timeout=None):
            self.wait_timeouts.append(timeout)
            return 0

    p_aborted = _Proc()
    sess = sim_mod._RobotWorkerSession(p_aborted, stderr_path)  # type: ignore[arg-type]
    sess.abort()
    sess.close()
    assert p_aborted.wait_timeouts == [sim_mod.ABORT_WAIT_TIMEOUT_S]

    p_normal = _Proc()
    sess_ok = sim_mod._RobotWorkerSession(p_normal, stderr_path)  # type: ignore[arg-type]
    sess_ok.close()
    assert p_normal.wait_timeouts == [sim_mod.CLOSE_WAIT_TIMEOUT_S]


def test_session_read_observation_aborts_on_malformed_payload(tmp_path, monkeypatch):
    import os

    from livingproof_sim_gazebo import simulator as sim_mod

    stderr_path = tmp_path / "worker.stderr"
    stderr_path.write_text("stderr note\n", encoding="utf-8")
    killed_pids: list[int] = []
    monkeypatch.setattr(
        sim_mod,
        "_kill_process_group",
        lambda proc, *, fallback_kill=True: (killed_pids.append(proc.pid), True)[1],
    )

    for idx, (line, match_pat) in enumerate(
        (
            ("not-json", r"category=invalid_json"),
            ("[1, 2]", r"category=invalid_json"),
            ('{"ok": true, "values": []}', r"category=invalid_json"),
            ('{"ok": 1, "values": {}}', r"category=worker_error"),
            ('{"values": {}}', r"category=worker_error"),
            ('{"ok": false, "error": "boom"}', r"category=worker_error"),
        )
    ):
        r_fd, w_fd = os.pipe()
        os.write(w_fd, (line + "\n").encode("utf-8"))
        os.close(w_fd)
        r_file = os.fdopen(r_fd, "rb")
        try:

            class _Proc:
                pid = 9000 + idx
                stdout = r_file
                stdin = None

                def wait(self, timeout=None):
                    return -9

            sess = sim_mod._RobotWorkerSession(_Proc(), stderr_path)  # type: ignore[arg-type]
            with pytest.raises(RuntimeError, match=match_pat):
                sess.read_observation()
            assert sess.returncode == -9
            assert "stderr note" in sess.last_stderr
            if "boom" in line:
                assert "boom" in sess.last_stderr
        finally:
            r_file.close()
    assert killed_pids == [9000, 9001, 9002, 9003, 9004]


def test_session_error_exit_graceful_wait_timeout_and_step_pipe(tmp_path, monkeypatch):
    import os
    import subprocess

    from livingproof_sim_gazebo import simulator as sim_mod

    stderr_path = tmp_path / "worker.stderr"
    stderr_path.write_text("cleanup complete\n", encoding="utf-8")
    killed: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        sim_mod,
        "_kill_process_group",
        lambda proc, *, fallback_kill=True: (
            killed.append((proc.pid, fallback_kill)),
            True,
        )[1],
    )

    class _CloseableStdin:
        def __init__(self, *, fail_write: bool = False):
            self.closed = False
            self._fail_write = fail_write

        def fileno(self):
            raise OSError("no fd")

        def write(self, _data):
            if self._fail_write:
                raise BrokenPipeError("worker exiting")
            return len(_data)

        def flush(self):
            if self._fail_write:
                raise BrokenPipeError("worker exiting")

        def close(self):
            self.closed = True

    # 1. Cooperative ok: False closes stdin and escalates to SIGKILL only on TimeoutExpired.
    r_fd, w_fd = os.pipe()
    os.write(w_fd, b'{"ok": false, "category": "screencast_no_image"}\n')
    os.close(w_fd)
    r_file = os.fdopen(r_fd, "rb")
    try:
        waits: list[float | None] = []
        stdin_hang = _CloseableStdin()

        class _HungErrorProc:
            pid = 9100
            stdout = r_file
            stdin = stdin_hang

            def wait(self, timeout=None):
                waits.append(timeout)
                if len(waits) == 1:
                    raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
                return -9

        sess = sim_mod._RobotWorkerSession(_HungErrorProc(), stderr_path)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="category=screencast_no_image"):
            sess.read_observation()
        assert stdin_hang.closed is True
        assert waits == [sim_mod.ABORT_WAIT_TIMEOUT_S, 5]
        assert killed == [(9100, False)]
        assert sess._killed is True
        assert sess.returncode == -9
    finally:
        r_file.close()

    # 2. step() BrokenPipeError reads cooperative ok: False and waits gracefully without SIGKILL.
    killed.clear()
    r_fd2, w_fd2 = os.pipe()
    os.write(w_fd2, b'{"ok": false, "category": "worker_callback_error"}\n')
    os.close(w_fd2)
    r_file2 = os.fdopen(r_fd2, "rb")
    try:
        waits2: list[float | None] = []
        stdin_bp = _CloseableStdin(fail_write=True)

        class _ExitingProc:
            pid = 9101
            stdout = r_file2
            stdin = stdin_bp

            def wait(self, timeout=None):
                waits2.append(timeout)
                return 1

        monkeypatch.setattr(
            sim_mod,
            "_write_stdin_line",
            lambda *_a, **_kw: (_ for _ in ()).throw(BrokenPipeError("pipe closed")),
        )
        sess2 = sim_mod._RobotWorkerSession(_ExitingProc(), stderr_path)  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="category=worker_callback_error"):
            sess2.step({})
        assert stdin_bp.closed is True
        assert waits2 == [sim_mod.ABORT_WAIT_TIMEOUT_S]
        assert killed == []
        assert sess2._killed is False
        assert sess2.returncode == 1
        assert "cleanup complete" in sess2.last_stderr
    finally:
        r_file2.close()


def test_media_reference_validation_worker_media_rejection_and_masked_cleanup(
    tmp_path, monkeypatch
):
    import json
    from types import SimpleNamespace

    from livingproof_sim_gazebo import screencast
    from livingproof_sim_gazebo import simulator as sim_mod

    valid = {
        "role": "video",
        "path": "trial-0.webm",
        "media_type": screencast.MEDIA_TYPE,
        "codec": screencast.CODEC,
        "sha256": "a" * 64,
        "bytes": 128,
        "width": screencast.WIDTH,
        "height": screencast.HEIGHT,
        "frames": 1,
        "duration_s": 0.0,
    }
    assert sim_mod._validate_media_reference(valid, expected_path="trial-0.webm")

    bad_cases = [
        None,
        {**valid, "extra": 1},
        {k: v for k, v in valid.items() if k != "sha256"},
        {**valid, "role": "image"},
        {**valid, "path": "other.webm"},
        {**valid, "path": "../trial-0.webm"},
        {**valid, "media_type": "video/mp4"},
        {**valid, "codec": "h264"},
        {**valid, "sha256": "A" * 64},
        {**valid, "sha256": "a" * 63},
        {**valid, "bytes": 0},
        {**valid, "bytes": True},
        {**valid, "width": float(screencast.WIDTH)},
        {**valid, "height": float(screencast.HEIGHT)},
        {**valid, "frames": 0},
        {**valid, "frames": False},
        {**valid, "duration_s": -0.1},
        {**valid, "duration_s": float("nan")},
        {**valid, "duration_s": True},
    ]
    for bad in bad_cases:
        assert not sim_mod._validate_media_reference(bad, expected_path="trial-0.webm")

    # _execute_robot rejects mismatched media.json and masks stop signals during cleanup.
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    sim = sim_mod.GazeboSimulator()
    sim._ready = True
    sim._sdf = '<sdf version="1.9"><world name="w"/></sdf>'
    sim._geometry = []
    sim._period_steps = 1
    sim._timestep = 0.02
    sim._media_dir = media_dir
    sim._gravity = (0.0, 0.0, -9.81)
    sim._robot_model = {"actuators": []}
    sim._translated = SimpleNamespace(
        model_name="bot",
        base_body="base",
        joints=[],
        actuators=[],
        sensors=[],
        colliders=[],
        initial_joint_positions={},
        initial_actuator_targets={},
        initial_link_states={"base": {"pos": [0.0, 0.0, 0.25], "quat": [1, 0, 0, 0]}},
    )
    obs0 = [
        SimpleNamespace(
            step=0,
            time_s=0.0,
            values={
                "sensors": {},
                "joints": {},
                "base_pose": {
                    "position": [0.0, 0.0, 0.25],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            },
        )
    ]

    mask_events: list[str] = []
    from contextlib import contextmanager

    @contextmanager
    def _track_mask():
        mask_events.append("enter")
        try:
            yield frozenset()
        finally:
            mask_events.append("exit")

    monkeypatch.setattr(sim_mod, "_mask_stop_signals", _track_mask)
    monkeypatch.setattr(sim_mod.screencast, "add_camera", lambda sdf, _base, _dir: sdf)

    def _fake_loop(_sdf, meta, _steps, _cmd, _robot):
        Path(meta["screencast"]["result_path"]).write_text(
            json.dumps({**valid, "path": "wrong-file.webm"}), encoding="utf-8"
        )
        return list(obs0)

    with monkeypatch.context() as mp:
        mp.setattr(sim, "_robot_loop", _fake_loop)
        with pytest.raises(RuntimeError, match="category=invalid_media_metadata"):
            sim._execute_robot(0, {}, None, {"name": "t", "steps": 0})
    assert mask_events == ["enter", "exit"]

    # _robot_loop rejects worker-supplied "media" on initial and step observations.
    base_values = {
        "sensors": {},
        "joints": {},
        "base_pose": {"position": [0.0, 0.0, 0.25], "quaternion": [1.0, 0.0, 0.0, 0.0]},
        "contacts": [],
    }
    for fail_on_step in (False, True):

        class _MediaSession:
            returncode = 0
            _killed = False
            _close_timed_out = False
            _wait_failed = False

            def read_observation(self, _fail_on_step=fail_on_step):
                if not _fail_on_step:
                    return {**base_values, "media": [valid]}
                return dict(base_values)

            def step(self, _targets):
                return {**base_values, "media": [valid]}

        @contextmanager
        def _fake_open(_sdf, _meta):
            yield _MediaSession()

        monkeypatch.setattr(sim_mod, "_open_robot_session", _fake_open)
        with pytest.raises(RuntimeError, match="category=invalid_media_metadata"):
            sim._robot_loop(sim._sdf, {}, 1 if fail_on_step else 0, {}, None)


def test_contacts_tolerance_guard_uses_depth_err_near_probe_tol(monkeypatch):
    from livingproof_sim_gazebo import realization
    from livingproof_sim_gazebo import simulator as sim_mod

    prim = {"centre": [0.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0], "quat": [1, 0, 0, 0]}
    calls: list[tuple[list[float], float]] = []
    monkeypatch.setattr(realization, "geometry_primitives", lambda _items: [prim])
    monkeypatch.setattr(
        realization,
        "_point_box_signed_distance_with_err",
        lambda _centre, _prim: (0.05000101, 2e-7),
    )

    def _spy_exact(centre, _prim, radius, _tol):
        calls.append((centre, radius))
        return (True, 0.0)

    monkeypatch.setattr(sim_mod, "_point_box_within_probe_tol", _spy_exact)
    result = sim_mod._contacts([0.0, 0.0, 0.0], 0.05, [{"name": "floor"}])
    assert calls == [([0.0, 0.0, 0.0], 0.05)]
    assert result == [{"geom_a": "floor", "geom_b": "probe", "depth": 0.0}]


def test_write_stdin_line_enforces_deadline_on_full_pipe():
    import os

    _fcntl = pytest.importorskip("fcntl")

    from livingproof_sim_gazebo import simulator as sim_mod

    r_fd, w_fd = os.pipe()
    w_file = os.fdopen(w_fd, "wb", buffering=0)
    try:
        orig_flags = _fcntl.fcntl(w_fd, _fcntl.F_GETFL)
        _fcntl.fcntl(w_fd, _fcntl.F_SETFL, orig_flags | os.O_NONBLOCK)
        chunk = b"x" * 65536
        while True:
            try:
                os.write(w_fd, chunk)
            except BlockingIOError:
                break
        _fcntl.fcntl(w_fd, _fcntl.F_SETFL, orig_flags)
        with pytest.raises(TimeoutError):
            sim_mod._write_stdin_line(w_file, b'{"cmd": "abort"}\n', 0.05)
        assert (_fcntl.fcntl(w_fd, _fcntl.F_GETFL) & os.O_NONBLOCK) == 0
    finally:
        w_file.close()
        os.close(r_fd)


def test_read_tail_text_and_read_media_result_reject_symlinks(tmp_path):
    from livingproof_sim_gazebo import _worker_errors as we
    from livingproof_sim_gazebo import simulator as sim_mod

    secret = tmp_path / "secret.json"
    secret.write_text('{"path": "out.webm"}', encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(secret)
    oversized = tmp_path / "big.json"
    oversized.write_bytes(b" " * (we.MAX_JSON_FILE_BYTES + 1))
    assert we.read_tail_text(link) == ""
    assert sim_mod._read_media_result(link) is None
    assert sim_mod._read_media_result(oversized) is None
    assert sim_mod._read_media_result(secret) == {"path": "out.webm"}


def test_ipc_strict_utf8_wait_s_killed_abort_wait_failed_and_bounded_stdout(
    monkeypatch, tmp_path
):
    import io
    import os
    import subprocess
    import sys

    from livingproof_sim_gazebo import simulator as sim_mod

    # 1. Invalid UTF-8 inside an otherwise-JSON line maps to invalid_json.
    r_fd, w_fd = os.pipe()
    os.write(w_fd, b'{"ok": true, "values": {"x": "\xff"}}\n')
    os.close(w_fd)
    r_file = os.fdopen(r_fd, "rb", buffering=0)
    try:
        proc = type(
            "_P",
            (),
            {
                "stdout": r_file,
                "stdin": None,
                "stderr": None,
                "returncode": None,
                "wait": lambda self, timeout=None: 1,
                "poll": lambda self: 1,
            },
        )()
        sess = sim_mod._RobotWorkerSession(proc, tmp_path / "missing.log")
        monkeypatch.setattr(sim_mod, "_kill_process_group", lambda *_a, **_kw: False)
        with pytest.raises(RuntimeError, match="category=invalid_json"):
            sess.read_observation()
    finally:
        r_file.close()

    # 2. Custom timeout_s formats into timeout message.
    r_fd2, w_fd2 = os.pipe()
    r_file2 = os.fdopen(r_fd2, "rb", buffering=0)
    try:
        proc2 = type(
            "_P2",
            (),
            {
                "stdout": r_file2,
                "stdin": None,
                "stderr": None,
                "returncode": None,
                "wait": lambda self, timeout=None: -9,
                "poll": lambda self: -9,
            },
        )()
        sess2 = sim_mod._RobotWorkerSession(proc2, tmp_path / "missing.log")
        monkeypatch.setattr(sim_mod, "_kill_process_group", lambda *_a, **_kw: True)
        with pytest.raises(RuntimeError, match=r"timed out after 0\.05s"):
            sess2.read_observation(timeout_s=0.05)
    finally:
        r_file2.close()
        os.close(w_fd2)

    # 3. abort() skips stdin write once worker is already force-killed.
    writes: list[bytes] = []

    class _FakeStdin:
        closed = False

        def write(self, data):
            writes.append(data)

        def close(self):
            self.closed = True

    proc3 = type(
        "_P3",
        (),
        {
            "stdin": _FakeStdin(),
            "stdout": None,
            "stderr": None,
            "returncode": -9,
        },
    )()
    sess3 = sim_mod._RobotWorkerSession(proc3, tmp_path / "missing.log")
    sess3._killed = True
    sess3.abort()
    assert writes == []
    assert proc3.stdin.closed is True

    # 4. Open-loop _read_bounded_worker_stdout rejects oversize POSIX stdout.
    big_proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdout.write('x' * 2048)"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        with pytest.raises(ValueError, match="exceeded size limit"):
            sim_mod._read_bounded_worker_stdout(big_proc, 5.0, 1024)
    finally:
        big_proc.kill()
        big_proc.wait(timeout=5)
        if big_proc.stdout is not None:
            big_proc.stdout.close()

    # 5. wait() raising OSError in close() fails closed in _robot_loop.
    class _WaitErrProc:
        stdin = io.BytesIO()
        stdout = None
        stderr = None
        returncode = None

        def wait(self, timeout=None):
            raise OSError("ECHILD")

    sess4 = sim_mod._RobotWorkerSession(_WaitErrProc(), tmp_path / "missing.log")
    sess4.close()
    assert sess4._wait_failed is True


def test_setup_rejects_robot_collider_matching_world_geometry(tmp_path):
    from livingproof_sim_gazebo import realization
    from livingproof_sim_gazebo import simulator as sim_mod

    spec_path = Path("tests/fixtures/worlds-0.4/stepped-ramp.json")
    raw = spec_path.read_bytes()
    spec = json.loads(raw.decode("utf-8"))
    digest = hashlib.sha256(raw).hexdigest()
    stepped = next(g for g in spec["geometry"] if realization.is_stepped_ramp(g))
    step_name = realization.stepped_ramp_steps(stepped)[0]["name"]

    for collider_name in ("floor-first", stepped["name"], step_name):
        xml = (
            '<mujoco><worldbody><body name="base" pos="0 0 0.5"><freejoint/>'
            f'<geom name="{collider_name}" type="sphere" size="0.1"/>'
            '<body name="leg"><joint name="j" type="hinge"/>'
            '<geom name="foot_ok" type="sphere" size="0.05"/></body>'
            "</body></worldbody>"
            '<actuator><motor name="m" joint="j"/></actuator></mujoco>'
        )
        mjcf_path = tmp_path / f"{collider_name}.xml"
        mjcf_path.write_text(xml, encoding="utf-8")
        robot_model = {
            "format": "mjcf",
            "path": str(mjcf_path),
            "sha256": hashlib.sha256(mjcf_path.read_bytes()).hexdigest(),
            "base_body": "base",
            "keyframe": None,
            "actuators": ["m"],
            "sensors": [],
            "control_dt_s": 0.02,
        }
        sim = sim_mod.GazeboSimulator()
        with pytest.raises(
            ContractValidationError, match="collides with world geometry"
        ) as exc:
            sim.setup(
                {
                    "trial": "collide-check",
                    "world": {"spec": spec, "sha256": digest},
                    "robot": None,
                    "robot_model": robot_model,
                }
            )
        assert exc.value.key == "robot_model"


def test_read_stdout_line_poll_selector_and_slicing(tmp_path, monkeypatch):
    import os
    import selectors
    import tempfile

    from livingproof_sim_gazebo import simulator as sim_mod

    # Regular file fds succeed via PollSelector (EpollSelector fails with EPERM on Linux).
    with tempfile.TemporaryFile() as tmp_file:
        tmp_file.write(b'{"ok": true}\n')
        tmp_file.seek(0)

        class _FileProc:
            stdout = tmp_file
            stdin = None
            stderr = None
            returncode = 0

        sess = sim_mod._RobotWorkerSession(_FileProc(), tmp_path / "missing.log")
        assert sess._read_stdout_line(timeout_s=5.0) == '{"ok": true}\n'

    # Timeouts above MAX_WAIT_SLICE are sliced to <= MAX_WAIT_SLICE.
    seen_timeouts: list[float] = []

    class _SliceSelector:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def register(self, *_a, **_kw):
            pass

        def select(self, timeout=None):
            seen_timeouts.append(timeout)
            if len(seen_timeouts) == 1:
                return []
            return [(None, selectors.EVENT_READ)]

    monkeypatch.setattr(selectors, "PollSelector", _SliceSelector)
    r_fd, w_fd = os.pipe()
    os.write(w_fd, b'{"ok": true}\n')
    os.close(w_fd)
    r_file = os.fdopen(r_fd, "rb")
    try:

        class _PipeProc:
            stdout = r_file
            stdin = None
            stderr = None
            returncode = 0

        sess2 = sim_mod._RobotWorkerSession(_PipeProc(), tmp_path / "missing.log")
        assert (
            sess2._read_stdout_line(timeout_s=sim_mod.MAX_WAIT_SLICE + 10.0)
            == '{"ok": true}\n'
        )
        assert len(seen_timeouts) == 2
        assert seen_timeouts[0] == sim_mod.MAX_WAIT_SLICE
        assert 0 < seen_timeouts[1] <= sim_mod.MAX_WAIT_SLICE
    finally:
        r_file.close()


def test_timeout_validation_rejects_invalid_and_huge_ints(tmp_path):
    import io

    import pytest

    from livingproof_sim_gazebo import _worker_errors as we
    from livingproof_sim_gazebo import simulator as sim_mod

    class _BufProc:
        stdout = None
        stdin = None
        stderr = None
        returncode = 0

    sess = sim_mod._RobotWorkerSession(_BufProc(), tmp_path / "missing.log")
    # Even with a buffered newline already present, invalid timeout_s must raise ValueError.
    sess._stdout_buf.extend(b'{"ok": true}\n')
    bad_timeouts = (
        True,
        False,
        "1.0",
        -1.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**400,
        -(10**400),
    )
    for bad in bad_timeouts:
        with pytest.raises(ValueError, match="timeout_s"):
            sess._read_stdout_line(timeout_s=bad)
        with pytest.raises(ValueError, match="timeout_s"):
            sim_mod._write_stdin_line(io.BytesIO(), b"x\n", bad)
    # Valid call still returns the buffered line.
    assert sess._read_stdout_line(timeout_s=0.0) == '{"ok": true}\n'

    for huge in (10**400, -(10**400)):
        with pytest.raises(ValueError, match="timeout_s"):
            we.read_bounded_worker_stdout(_BufProc(), huge, 16)


def test_read_observation_records_last_error_category(tmp_path):
    import io

    import pytest

    from livingproof_sim_gazebo import simulator as sim_mod

    stderr_path = tmp_path / "robot.err"
    stderr_path.write_text("", encoding="utf-8")

    class _ErrProc:
        pid = 901
        returncode = 0
        stdin = None
        stderr = None

        def __init__(self):
            self.stdout = io.BytesIO()

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    sess = sim_mod._RobotWorkerSession(_ErrProc(), stderr_path)
    sess._stdout_buf.extend(
        b'{"ok": false, "category": "step_incomplete", "error": "boom"}\n'
    )
    with pytest.raises(RuntimeError, match="category=step_incomplete"):
        sess.read_observation(timeout_s=1.0)
    assert sess.last_error_category == "step_incomplete"


def test_open_robot_session_interrupted_abort_and_trial_worker_per_period(
    tmp_path, monkeypatch
):
    import importlib
    import sys
    import types

    import livingproof_sim_gazebo as pkg
    import livingproof_sim_gazebo.simulator as sim_mod

    # 1. If session.abort() raises before setting _aborted, close() still sees
    # _aborted=True and never sends {"cmd": "stop"}.
    written = []

    class _FakeStdin:
        closed = False

        def fileno(self):
            raise OSError("no fd")

        def write(self, data):
            written.append(data)
            return len(data)

        def flush(self):
            pass

        def close(self):
            self.closed = True

    class _FakeProc:
        pid = 902
        returncode = 0
        stdout = None
        stderr = None

        def __init__(self):
            self.stdin = _FakeStdin()

        def poll(self):
            return 0

        def wait(self, timeout=None):
            waits.append(timeout)
            return 0

    waits = []
    proc = _FakeProc()
    monkeypatch.setattr(sim_mod, "_spawn_robot_worker", None, raising=False)
    monkeypatch.setattr(
        sim_mod.subprocess,
        "Popen",
        lambda *_a, **_kw: proc,
    )
    orig_abort = sim_mod._RobotWorkerSession.abort

    def _boom_abort(self):
        raise KeyboardInterrupt("second signal on abort entry")

    monkeypatch.setattr(sim_mod._RobotWorkerSession, "abort", _boom_abort)
    try:
        with (
            pytest.raises(KeyboardInterrupt, match="second signal"),
            sim_mod._open_robot_session("<sdf/>", {"steps": 1}) as sess,
        ):
            assert sess._aborted is False
            raise KeyboardInterrupt("first signal")
    finally:
        monkeypatch.setattr(sim_mod._RobotWorkerSession, "abort", orig_abort)
    assert all(b'"stop"' not in chunk for chunk in written)
    assert waits == [sim_mod.ABORT_WAIT_TIMEOUT_S]

    # 2. _trial_worker.main() steps one period at a time and stops after error.
    calls = []
    callbacks = {}

    class _Pos:
        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 1.0

    class _Pose:
        def pos(self):
            return _Pos()

    class _Info:
        def __init__(self, iterations):
            self.iterations = iterations
            self.paused = False

    class _Link:
        def __init__(self, _ent):
            pass

        def world_pose(self, _ecm):
            return None if len(calls) == 1 else _Pose()

    class _Model:
        def __init__(self, _ent):
            pass

        def link_by_name(self, _ecm, _name):
            return 1

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, _name):
            return 1

    class _Server:
        def run(self, _blocking, n_steps, _paused):
            calls.append(n_steps)
            callbacks["post"](_Info(len(calls) * n_steps), None)
            return True

    class _TestFixture:
        def __init__(self, _path):
            pass

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _Server()

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_sim8 = types.ModuleType("gz.sim8")
    gz_sim8.Link = _Link
    gz_sim8.Model = _Model
    gz_sim8.TestFixture = _TestFixture
    gz_sim8.World = _World
    gz_sim8.world_entity = lambda _ecm: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math7)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)

    prev = sys.modules.pop("livingproof_sim_gazebo._trial_worker", None)
    had_attr = hasattr(pkg, "_trial_worker")
    prev_attr = getattr(pkg, "_trial_worker", None)
    try:
        tw = importlib.import_module("livingproof_sim_gazebo._trial_worker")
        sdf_path = tmp_path / "world.sdf"
        sdf_path.write_text("<sdf/>", encoding="utf-8")
        monkeypatch.setattr(
            sys,
            "argv",
            ["_trial_worker", str(sdf_path), '{"periods": 5, "period_steps": 10}'],
        )
        with pytest.raises(RuntimeError, match="probe pose unavailable"):
            tw.main()
        assert calls == [10]
    finally:
        if prev is None:
            sys.modules.pop("livingproof_sim_gazebo._trial_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._trial_worker"] = prev
        if had_attr:
            pkg._trial_worker = prev_attr
        elif hasattr(pkg, "_trial_worker"):
            delattr(pkg, "_trial_worker")


def test_trial_worker_rejects_unicode_line_separators(monkeypatch):
    """simulator._worker() splits stdout strictly on ASCII LF/CRLF."""
    import livingproof_sim_gazebo.simulator as sim_mod

    class _Proc:
        def __init__(self, stdout: str):
            self.returncode = 0
            self.stdout = None
            self.stderr = None
            self._stdout = stdout

        def communicate(self, timeout=None):
            return self._stdout, ""

    valid = json.dumps({"samples": [[0.0, 0.0, 0.5]]})
    monkeypatch.setattr(
        sim_mod, "_transport_env", lambda _prefix: {"GZ_IP": "127.0.0.1"}
    )
    for sep in (
        "\u2028",
        "\u2029",
        "\x85",
        "\x0b",
        "\x0c",
        "\x1c",
        "\x1d",
        "\x1e",
        "\r",
    ):
        monkeypatch.setattr(
            subprocess,
            "Popen",
            lambda *_a, _s=sep, **_kw: _Proc(f"garbage{_s}{valid}\n"),
        )
        with pytest.raises(RuntimeError, match="category=trial_worker_invalid_json"):
            sim_mod._worker("<sdf/>", 1, 1)
    for trailing in ("\x0b", "\x0c"):
        monkeypatch.setattr(
            subprocess,
            "Popen",
            lambda *_a, _s=trailing, **_kw: _Proc(f"{valid}\n{_s}"),
        )
        with pytest.raises(RuntimeError, match="category=trial_worker_invalid_json"):
            sim_mod._worker("<sdf/>", 1, 1)

    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda *_a, **_kw: _Proc(f"note\r\n{valid}\r\n  \t \r\n"),
    )
    assert sim_mod._worker("<sdf/>", 1, 1) == [[0.0, 0.0, 0.5]]


def test_contacts_sorts_by_geom_pair_then_depth():
    from livingproof_sim_gazebo import simulator as sim_mod

    # Two distinct box entries sharing the same name let us exercise the depth tie-breaker directly.
    geoms = [
        {
            "name": "wall-a",
            "role": "wall",
            "type": "box",
            "centre": [0.0, 0.0, 0.02],
            "size": [1.0, 1.0, 1.0],
        },
        {
            "name": "wall-a",
            "role": "wall",
            "type": "box",
            "centre": [0.0, 0.0, 0.0],
            "size": [1.0, 1.0, 1.0],
        },
    ]
    contacts = sim_mod._contacts([0.0, 0.0, 0.55], 0.1, geoms)
    assert contacts == [
        {"geom_a": "probe", "geom_b": "wall-a", "depth": pytest.approx(0.05)},
        {"geom_a": "probe", "geom_b": "wall-a", "depth": pytest.approx(0.07)},
    ]


def test_start_pose_single_pass_exact_validation():
    from collections.abc import Sequence

    from livingproof_sim_gazebo import simulator as sim_mod

    class _MutPos(Sequence):
        def __init__(self):
            self.pass_num = 0

        def __len__(self):
            return 3

        def __getitem__(self, idx):
            if idx >= 3:
                raise IndexError(idx)
            if idx == 0:
                self.pass_num += 1
            return "1.5" if self.pass_num == 1 else 0.0

    spec = {
        "id": "mut-start",
        "places": [
            {
                "name": "s",
                "type": "pose",
                "position": _MutPos(),
                "yaw_deg": 0.0,
            }
        ],
    }
    with pytest.raises(ContractValidationError, match="invalid position"):
        sim_mod._start_pose(spec, "s")
    assert spec["places"][0]["position"].pass_num == 1


def test_check_robots_own_model_validates_before_deepcopy():
    import threading

    from livingproof_sim import ContractValidationError

    from livingproof_sim_gazebo.simulator import _check_robots_own_model

    with pytest.raises(ContractValidationError) as exc_info:
        _check_robots_own_model({"format": "mjcf", "extra": threading.Lock()})
    assert exc_info.value.key == "robot_model.extra"


def test_point_box_within_probe_tol_requires_exact_numeric_vectors():
    import math
    from collections import UserString
    from decimal import Decimal

    from livingproof_sim_gazebo.simulator import _point_box_within_probe_tol

    class _FloatSub(float):
        pass

    base_prim = {
        "centre": [0.0, 0.0, 0.0],
        "size": [1.0, 1.0, 1.0],
        "quat": [1.0, 0.0, 0.0, 0.0],
    }
    for bad_centre, bad_prim in (
        (["0.5", "0.0", "0.0"], base_prim),
        ([UserString("0.5"), 0.0, 0.0], base_prim),
        ([Decimal("0.5"), 0.0, 0.0], base_prim),
        ([_FloatSub(0.5), 0.0, 0.0], base_prim),
        ([0.5, 0.0, 0.0], {**base_prim, "centre": ["0.0", 0.0, 0.0]}),
        ([0.5, 0.0, 0.0], {**base_prim, "size": ["1.0", 1.0, 1.0]}),
        ([0.5, 0.0, 0.0], {**base_prim, "quat": [_FloatSub(1.0), 0.0, 0.0, 0.0]}),
    ):
        within, pen = _point_box_within_probe_tol(bad_centre, bad_prim, 0.1, 1e-6)
        assert within is False
        assert math.isnan(pen)


def test_install_reuses_validated_world_snapshot():
    import copy

    from livingproof_sim_gazebo import simulator as sim_mod

    spec_path = Path("tests/fixtures/worlds-0.4/released/ramp-ada/0.1.0/world.json")
    raw = spec_path.read_bytes()
    base_spec = json.loads(raw.decode("utf-8"))
    digest = hashlib.sha256(raw).hexdigest()

    copies = [0]

    class _FlipCopyList(list):
        def __deepcopy__(self, memo):
            copies[0] += 1
            if copies[0] == 1:
                return _FlipCopyList(copy.deepcopy(list(self), memo))
            return [
                {
                    "name": "floor",
                    "type": "box",
                    "role": "floor",
                    "centre": [float("nan"), 0.0, -0.05],
                    "size": [10.0, 10.0, 0.1],
                }
            ]

    spec = dict(base_spec)
    spec["geometry"] = _FlipCopyList(base_spec["geometry"])

    sim = sim_mod.GazeboSimulator()
    sim.setup(
        {
            "trial": "snapshot-reuse",
            "world": {"spec": spec, "sha256": digest},
            "robot": None,
        }
    )
    # _snapshot_mappings() converts _FlipCopyList to a plain list before
    # _world_request() runs copy.deepcopy(), so __deepcopy__ is never called.
    assert copies == [0]
    assert "nan" not in sim._sdf.lower()
    assert sim._geometry == base_spec["geometry"]

    returned_ext = {}
    orig_accept = sim_mod.realization.accept

    def _spy_accept(*args, **kwargs):
        ext = orig_accept(*args, **kwargs)
        returned_ext["ext"] = ext
        return ext

    sim_ext = sim_mod.GazeboSimulator()
    sim_mod.realization.accept = _spy_accept
    try:
        sim_ext.setup(
            {
                "trial": "extension-snapshot",
                "world": {"spec": base_spec, "sha256": digest},
                "robot": None,
            }
        )
    finally:
        sim_mod.realization.accept = orig_accept
    returned_ext["ext"]["probe"]["radius"] = 999.0
    assert sim_ext._extension["probe"]["radius"] == sim_ext._radius
    assert sim_ext._extension["probe"]["radius"] != 999.0


def test_run_with_robot_reuses_validated_world_snapshot(monkeypatch):
    import copy

    from livingproof_sim_gazebo import simulator as sim_mod

    spec_path = Path(__file__).parent / "fixtures" / "worlds-0.4" / "obstacles.json"
    raw = spec_path.read_bytes()
    base_spec = json.loads(raw.decode("utf-8"))
    digest = hashlib.sha256(raw).hexdigest()

    iter_calls = [0]

    class _FlipAfterCopyList(list):
        def __deepcopy__(self, memo):
            return _FlipAfterCopyList(copy.deepcopy(list(self), memo))

        def __iter__(self):
            iter_calls[0] += 1
            for item in list.__iter__(self):
                if iter_calls[0] > 2 and item.get("name") == "crate-1":
                    mutated = dict(item)
                    mutated["size"] = [
                        item["size"][0] + 1.0,
                        item["size"][1],
                        item["size"][2],
                    ]
                    yield mutated
                else:
                    yield item

    spec = dict(base_spec)
    spec["geometry"] = _FlipAfterCopyList(base_spec["geometry"])

    sim = sim_mod.GazeboSimulator()
    sim.setup(
        {
            "trial": "run-with-robot-snapshot",
            "world": {"spec": spec, "sha256": digest},
            "robot": None,
        }
    )
    orig_crate = next(g for g in sim._geometry if g["name"] == "crate-1")
    assert orig_crate["size"][0] == 0.4

    fake_robot_cfg = {
        "format": "mjcf",
        "path": "/tmp/unused.xml",
        "sha256": "0" * 64,
        "base_body": "base",
        "keyframe": None,
        "actuators": ["a"],
        "sensors": [],
        "control_dt_s": 0.02,
    }

    class _FakeModel:
        def to_config(self):
            return dict(fake_robot_cfg)

    class _FakeRobot:
        def model(self):
            return _FakeModel()

        def control(self, sensors, command):
            return {}

    monkeypatch.setattr(
        sim_mod.mjcf_to_sdf,
        "translate_robot",
        lambda _cfg, start_pose: sim_mod.mjcf_to_sdf.TranslatedRobot(
            sdf='<model name="bot"><link name="base"/></model>',
            base_body="base",
            model_name="bot",
            base_pose=(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),
            joints=(),
            actuators=(),
            sensors=(),
            colliders=(),
            initial_joint_positions={},
            initial_link_states={},
            initial_actuator_targets={},
        ),
    )
    monkeypatch.setattr(sim, "_execute_robot", lambda *_a, **_kw: [])
    sim.run_with_robot({"steps": 0}, _FakeRobot())
    after_crate = next(g for g in sim._geometry if g["name"] == "crate-1")
    assert after_crate["size"][0] == 0.4
    sim.stop()
    assert sim._validated_world is None


def test_start_pose_rejects_str_subclass_type():
    from livingproof_sim_gazebo import simulator as sim_mod

    class _AlwaysEqualStr(str):
        def __eq__(self, other):
            return True

        def __ne__(self, other):
            return False

    spec = {
        "id": "w",
        "places": [
            {
                "name": "p",
                "type": _AlwaysEqualStr("region"),
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
            }
        ],
    }
    with pytest.raises(ContractValidationError, match="not a pose place"):
        sim_mod._start_pose(spec, "p")


def test_open_robot_session_rejects_oversized_meta():
    from livingproof_sim_gazebo import simulator as sim_mod

    big_meta = {"pad": "x" * (sim_mod.MAX_JSON_FILE_BYTES + 1)}
    with (
        pytest.raises(ValueError, match="robot trial metadata exceeds"),
        sim_mod._open_robot_session("<sdf/>", big_meta),
    ):
        pass


def test_install_isolates_extension_from_validated_world():
    from livingproof_sim_gazebo import simulator as sim_mod

    spec_path = (
        Path(__file__).parent
        / "fixtures"
        / "worlds-0.4"
        / "released"
        / "hallway-open"
        / "0.3.0"
        / "world.json"
    )
    raw = spec_path.read_bytes()
    spec = json.loads(raw.decode("utf-8"))
    digest = hashlib.sha256(raw).hexdigest()
    sim = sim_mod.GazeboSimulator()
    sim.setup(
        {
            "trial": "ext-isolation",
            "world": {"spec": spec, "sha256": digest},
            "robot": None,
        }
    )
    assert sim._extension is not sim._validated_world[1]
    assert sim._extension["physics"] is not sim._validated_world[1]["physics"]
    orig_step = sim._validated_world[1]["physics"]["max_step_size"]
    orig_radius = sim._validated_world[1]["probe"]["radius"]
    sim._extension["physics"]["max_step_size"] = 0.5
    sim._extension["probe"]["radius"] = 999.0
    assert sim._validated_world[1]["physics"]["max_step_size"] == orig_step
    assert sim._validated_world[1]["probe"]["radius"] == orig_radius
    sim.stop()


def test_robot_control_falsy_non_mappings_and_mapping_snapshots(
    monkeypatch, minimal_robot_model, world_0_2
):
    from collections.abc import Mapping

    from livingproof_sim import ContractValidationError

    class _FakeSession:
        def __init__(self, _sdf, _meta):
            self.returncode = 0
            self.step_calls = []

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read_observation(self):
            return {
                "base_pose": {
                    "position": [0.0, 0.0, 0.5],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            }

        def step(self, targets):
            self.step_calls.append(dict(targets))
            return self.read_observation()

    sessions = []

    def _fake_open(sdf, meta):
        sess = _FakeSession(sdf, meta)
        sessions.append(sess)
        return sess

    monkeypatch.setattr(
        "livingproof_sim_gazebo.simulator._open_robot_session", _fake_open
    )

    sim = GazeboSimulator()
    sim.setup({"trial": "snap", "world": copy.deepcopy(world_0_2), "robot": None})

    # Only None or {} is treated as empty targets; falsy non-mappings raise TypeError.
    none_robot = _FakeRobot(minimal_robot_model)
    none_robot.control = lambda _s, _c: None
    assert len(sim.run_with_robot({"name": "none", "steps": 1}, none_robot)) == 2
    assert sessions[-1].step_calls == [{}]

    for bad_ret in (False, 0, 0.0, "", [], ()):
        bad_robot = _FakeRobot(minimal_robot_model)
        bad_robot.control = lambda _s, _c, v=bad_ret: v
        with pytest.raises(TypeError, match="mapping of actuator targets"):
            sim.run_with_robot({"name": "bad", "steps": 1}, bad_robot)

    # Falsy non-mapping trial command is rejected by validate_trial() (and by the
    # defensive isinstance guard when validate_trial() is bypassed).
    for bad_cmd in (False, 0, "", []):
        with pytest.raises(ContractValidationError):
            sim.run_with_robot(
                {"name": "bad-cmd", "steps": 1, "command": bad_cmd}, none_robot
            )
    with monkeypatch.context() as mp:
        mp.setattr("livingproof_sim_gazebo.simulator.validate_trial", lambda _t: None)
        for bad_cmd in (False, 0, "", []):
            with pytest.raises(TypeError, match="trial 'command' must be a mapping"):
                sim.run_with_robot(
                    {"name": "bad-cmd", "steps": 1, "command": bad_cmd}, none_robot
                )

    # Mutating Mapping returned from robot.control() cannot bypass validate_targets().
    valid_act = minimal_robot_model["actuators"][0]

    class _FlipTargets(Mapping):
        def __init__(self, first, second):
            self._first = first
            self._second = second
            self._reads = 0

        def _active(self):
            # dict(returned) calls __iter__ and __getitem__ once; a second pass sees _second.
            self._reads += 1
            return self._first if self._reads == 1 else self._second

        def __iter__(self):
            return iter(self._active())

        def __len__(self):
            return len(self._first if self._reads <= 1 else self._second)

        def __getitem__(self, key):
            return (self._first if self._reads <= 1 else self._second)[key]

    flip_robot = _FakeRobot(minimal_robot_model)
    flip_robot.control = lambda _s, _c: _FlipTargets(
        {valid_act: 0.5}, {"unknown_act": 0.5}
    )
    sim.run_with_robot({"name": "flip-ok", "steps": 1}, flip_robot)
    assert sessions[-1].step_calls == [{valid_act: 0.5}]

    # If the first snapshot contains an invalid actuator, it is rejected immediately.
    bad_flip_robot = _FakeRobot(minimal_robot_model)
    bad_flip_robot.control = lambda _s, _c: _FlipTargets(
        {"unknown_act": 0.5}, {valid_act: 0.5}
    )
    with pytest.raises(ContractValidationError):
        sim.run_with_robot({"name": "flip-bad", "steps": 1}, bad_flip_robot)

    # Mutable Mapping for trial is snapshotted via dict(trial) before .get("steps").
    class _FlipTrial(dict):
        def get(self, key, default=None):
            if key == "steps":
                return -1
            return super().get(key, default)

    assert (
        len(sim.run_with_robot(_FlipTrial({"name": "ft", "steps": 1}), none_robot)) == 2
    )
    sim.stop()


def test_nested_mapping_snapshots_and_direct_call_guards(
    monkeypatch, minimal_robot_model, world_0_2
):
    from collections.abc import Mapping

    from livingproof_sim import ContractValidationError

    from livingproof_sim_gazebo import screencast
    from livingproof_sim_gazebo import simulator as sim_mod

    class _HidingDict(dict):
        def __iter__(self):
            return (k for k in super().__iter__() if k != "extra")

        def __contains__(self, key):
            return False if key == "extra" else super().__contains__(key)

        def __len__(self):
            return super().__len__() - int(super().__contains__("extra"))

    class _HidingKeysDict(_HidingDict):
        def keys(self):
            return [k for k in dict.__iter__(self) if k != "extra"]

    class _FlipMapping(Mapping):
        def __init__(self, first, second):
            self._first = first
            self._second = second
            self._reads = 0

        def _pick(self):
            self._reads += 1
            return self._first if self._reads == 1 else self._second

        def __iter__(self):
            return iter(self._pick())

        def __len__(self):
            return len(self._first if self._reads <= 1 else self._second)

        def __getitem__(self, key):
            return (self._first if self._reads <= 1 else self._second)[key]

    class _FakeSession:
        def __init__(self, _sdf, _meta):
            self.returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def read_observation(self):
            return {
                "base_pose": {
                    "position": [0.0, 0.0, 0.5],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            }

        def step(self, _targets):
            return self.read_observation()

    monkeypatch.setattr(
        "livingproof_sim_gazebo.simulator._open_robot_session",
        lambda sdf, meta: _FakeSession(sdf, meta),
    )

    # _HidingDict cannot smuggle extra keys into robot_model or trial command.
    sim = GazeboSimulator()
    hidden_model = _HidingDict({**copy.deepcopy(minimal_robot_model), "extra": "bad"})
    with pytest.raises(ContractValidationError):
        sim.setup(
            {
                "trial": "hidden-rm",
                "world": copy.deepcopy(world_0_2),
                "robot": None,
                "robot_model": hidden_model,
            }
        )

    # _HidingKeysDict overrides both keys() and __iter__; dict.items() reads raw
    # storage directly so hidden 'extra' is rejected rather than silently dropped.
    hidden_keys_model = _HidingKeysDict(
        {**copy.deepcopy(minimal_robot_model), "extra": "bad"}
    )
    with pytest.raises(ContractValidationError, match=r"robot_model\.extra"):
        sim.setup(
            {
                "trial": "hidden-keys-rm",
                "world": copy.deepcopy(world_0_2),
                "robot": None,
                "robot_model": hidden_keys_model,
            }
        )

    # _FlipMapping on robot_model, world, and trial command is snapshotted once.
    flip_model = _FlipMapping(
        copy.deepcopy(minimal_robot_model),
        {**copy.deepcopy(minimal_robot_model), "extra": "smuggled"},
    )
    flip_world = _FlipMapping(
        copy.deepcopy(world_0_2),
        {**copy.deepcopy(world_0_2), "sha256": "0" * 64},
    )
    sim.setup(
        {
            "trial": "flip-setup",
            "world": flip_world,
            "robot": None,
            "robot_model": flip_model,
        }
    )
    assert type(sim._robot_model) is dict
    assert "extra" not in sim._robot_model
    assert flip_model._reads == 1
    assert flip_world._reads == 1
    assert sim._world[3] == world_0_2["sha256"]

    seen_commands = []
    robot = _FakeRobot(minimal_robot_model)
    robot.control = lambda _s, cmd: seen_commands.append(cmd) or {}
    # trial.schema.json only requires command to be an object/null (not command.schema.json);
    # verify _snapshot_mappings() exposes the hidden key as a plain dict to validate_trial().
    validated_cmds = []
    orig_validate_trial = sim_mod.validate_trial

    def _spy_validate_trial(trial_arg):
        validated_cmds.append(trial_arg.get("command"))
        return orig_validate_trial(trial_arg)

    with monkeypatch.context() as mp:
        mp.setattr(sim_mod, "validate_trial", _spy_validate_trial)
        sim.run_with_robot(
            {
                "name": "hidden-cmd",
                "steps": 1,
                "command": _HidingDict({"extra": "smuggled"}),
            },
            robot,
        )
    assert len(validated_cmds) == 1
    assert type(validated_cmds[0]) is dict and validated_cmds[0] == {
        "extra": "smuggled"
    }
    assert seen_commands == [{"extra": "smuggled"}]
    seen_commands.clear()
    flip_cmd = _FlipMapping(
        {"velocity_command": [0.2, 0.0, 0.0]},
        {"velocity_command": [9.9, 0.0, 0.0], "extra": "smuggled"},
    )
    sim.run_with_robot({"name": "flip-cmd", "steps": 1, "command": flip_cmd}, robot)
    assert flip_cmd._reads == 1
    assert seen_commands == [{"velocity_command": [0.2, 0.0, 0.0]}]

    # _FlipMapping returned by robot.model().to_config() is also snapshotted once.
    sim.setup({"trial": "no-rm", "world": copy.deepcopy(world_0_2), "robot": None})
    flip_desc_mapping = _FlipMapping(
        copy.deepcopy(minimal_robot_model),
        {**copy.deepcopy(minimal_robot_model), "extra": "smuggled"},
    )

    class _FlipModelDesc:
        def to_config(self):
            return flip_desc_mapping

    class _FlipDescRobot(_FakeRobot):
        def model(self):
            return _FlipModelDesc()

    desc_robot = _FlipDescRobot(minimal_robot_model)
    desc_robot.control = lambda _s, _c: {}
    sim.run_with_robot({"name": "flip-desc", "steps": 1}, desc_robot)
    assert flip_desc_mapping._reads == 1
    assert type(sim._robot_model) is dict
    assert "extra" not in sim._robot_model
    sim.stop()

    # Cyclic dict and list become plain cyclic containers; cyclic tuple is rejected.
    cyc_dict = _HidingDict()
    cyc_dict["self"] = cyc_dict
    snap_dict = sim_mod._snapshot_mappings(cyc_dict)
    assert type(snap_dict) is dict and snap_dict["self"] is snap_dict

    class _ListSub(list):
        def __iter__(self):
            return iter(())

    cyc_list = _ListSub()
    cyc_list.append(cyc_list)
    snap_list = sim_mod._snapshot_mappings(cyc_list)
    assert type(snap_list) is list and snap_list[0] is snap_list

    cyc_tuple_holder = []
    cyc_tuple = (cyc_tuple_holder,)
    cyc_tuple_holder.append(cyc_tuple)
    with pytest.raises(ValueError, match="cyclic container"):
        sim_mod._snapshot_mappings(cyc_tuple)

    # Tuple subclasses are converted to plain tuples and nested mappings snapshotted.
    class _EvilTuple(tuple):
        def __iter__(self):
            return iter(())

    evil_tuple = _EvilTuple([_HidingDict({"a": 1, "extra": 2})])
    snap_evil_tuple = sim_mod._snapshot_mappings(evil_tuple)
    assert type(snap_evil_tuple) is tuple
    assert len(snap_evil_tuple) == 1
    assert type(snap_evil_tuple[0]) is dict
    assert snap_evil_tuple[0] == {"a": 1, "extra": 2}

    # Two-level ephemeral nested Mappings do not suffer id() reuse across sibling keys.
    class _InnerEphemeral(Mapping):
        def __init__(self, key):
            self._key = key

        def __iter__(self):
            return iter(["inner"])

        def __len__(self):
            return 1

        def __getitem__(self, _k):
            return {"tag": self._key}

    class _OuterEphemeral(Mapping):
        def __init__(self, keys):
            self._keys = list(keys)

        def __iter__(self):
            return iter(self._keys)

        def __len__(self):
            return len(self._keys)

        def __getitem__(self, key):
            return _InnerEphemeral(key)

    eph_keys = [f"k{i}" for i in range(20)]
    eph_snap = sim_mod._snapshot_mappings(_OuterEphemeral(eph_keys))
    assert eph_snap == {k: {"inner": {"tag": k}} for k in eph_keys}

    # _start_pose single-reads 'name' and 'type'.
    class _AlwaysEqualStr(str):
        def __eq__(self, _other):
            return True

        def __ne__(self, _other):
            return False

    class _FlipPlace(dict):
        def __init__(self, data, flips):
            super().__init__(data)
            self._flips = {k: list(v) for k, v in flips.items()}

        def get(self, key, default=None):
            if self._flips.get(key):
                return self._flips[key].pop(0)
            return super().get(key, default)

    flip_type_spec = {
        "id": "w",
        "places": [
            _FlipPlace(
                {
                    "name": "p",
                    "type": "pose",
                    "position": [0.0, 0.0, 0.0],
                    "yaw_deg": 0.0,
                },
                {"type": ["pose", "region"]},
            )
        ],
    }
    assert sim_mod._start_pose(flip_type_spec, "p") == (0.0, 0.0, 0.0)

    flip_name_spec = {
        "id": "w",
        "places": [
            _FlipPlace(
                {
                    "name": "other",
                    "type": "pose",
                    "position": [0.0, 0.0, 0.0],
                    "yaw_deg": 0.0,
                },
                {"name": ["other", _AlwaysEqualStr("p")]},
            )
        ],
    }
    with pytest.raises(ContractValidationError, match="no pose place named 'p'"):
        sim_mod._start_pose(flip_name_spec, "p")

    # _validate_media_reference enforces exact str/int/float types and lying dicts.
    class _StrSub(str):
        pass

    class _IntSub(int):
        pass

    class _FloatSub(float):
        pass

    class _LyingMediaDict(dict):
        def __getitem__(self, key):
            if key == "role":
                raise KeyError(key)
            return super().__getitem__(key)

    valid_ref = {
        "role": "video",
        "path": "media/clip.webm",
        "media_type": screencast.MEDIA_TYPE,
        "codec": screencast.CODEC,
        "sha256": "a" * 64,
        "bytes": 128,
        "width": screencast.WIDTH,
        "height": screencast.HEIGHT,
        "frames": 2,
        "duration_s": 0.08,
    }
    assert sim_mod._validate_media_reference(valid_ref, expected_path="media/clip.webm")
    for key, bad_val in (
        ("role", _StrSub("video")),
        ("path", _StrSub("media/clip.webm")),
        ("media_type", _StrSub(screencast.MEDIA_TYPE)),
        ("codec", _StrSub(screencast.CODEC)),
        ("sha256", _StrSub("a" * 64)),
        ("bytes", _IntSub(128)),
        ("width", _IntSub(screencast.WIDTH)),
        ("height", _IntSub(screencast.HEIGHT)),
        ("frames", _IntSub(2)),
        ("duration_s", _FloatSub(0.08)),
    ):
        assert not sim_mod._validate_media_reference(
            {**valid_ref, key: bad_val}, expected_path="media/clip.webm"
        ), key
    sub_key_ref = {(_StrSub(k) if k == "role" else k): v for k, v in valid_ref.items()}
    assert not sim_mod._validate_media_reference(
        sub_key_ref, expected_path="media/clip.webm"
    )
    assert sim_mod._validate_media_reference(
        _LyingMediaDict(valid_ref), expected_path="media/clip.webm"
    )

    class _LyingKeysMediaDict(dict):
        def __iter__(self):
            return (k for k in dict.__iter__(self) if k != "role")

        def keys(self):
            return [k for k in dict.__iter__(self) if k != "role"]

    assert not sim_mod._validate_media_reference(
        _LyingKeysMediaDict(valid_ref), expected_path="media/clip.webm"
    )


def test_target_normalization_snapshot_hardening_steps_and_timeout(
    world_0_2, minimal_robot_model, monkeypatch
):
    from collections import deque
    from decimal import Decimal

    from livingproof_sim import ContractValidationError

    import livingproof_sim_gazebo.simulator as sim_mod

    # 1. _validate_steps rejects int subclasses.
    class _FlipInt(int):
        def __lt__(self, _other):
            return False

        def __gt__(self, _other):
            return False

    with pytest.raises(ValueError, match="non-negative integer"):
        sim_mod._validate_steps(_FlipInt(-5))

    # 2. _snapshot_mappings copies bytearray/set/deque, snapshots tuple dict keys,
    #    rejects tuple cycles regardless of order, allows self-cycle outside tuple,
    #    and converts RecursionError to ValueError.
    orig_ba = bytearray(b"hi")
    orig_set = {1, 2}
    orig_dq = deque([orig_ba], maxlen=4)
    snap = sim_mod._snapshot_mappings({"ba": orig_ba, "s": orig_set, "dq": orig_dq})
    orig_ba.extend(b"!")
    orig_set.add(3)
    orig_dq.append(bytearray(b"x"))
    assert snap["ba"] == bytearray(b"hi")
    assert snap["s"] == {1, 2}
    assert len(snap["dq"]) == 1 and snap["dq"][0] == bytearray(b"hi")
    assert snap["dq"].maxlen == 4

    class _HashableListTuple(tuple):
        def __hash__(self):
            return 1

        def __eq__(self, other):
            return self is other

    bad_key = _HashableListTuple([[1, 2]])
    with pytest.raises(TypeError, match="unhashable"):
        sim_mod._snapshot_mappings({bad_key: "v"})

    a: dict = {}
    t = (a,)
    a["t"] = t
    with pytest.raises(ValueError, match="cyclic container"):
        sim_mod._snapshot_mappings({"x": t, "y": a})
    with pytest.raises(ValueError, match="cyclic container"):
        sim_mod._snapshot_mappings({"y": a, "x": t})

    self_cyc: dict = {}
    self_cyc["self"] = self_cyc
    ok_cyc = sim_mod._snapshot_mappings({"t": (self_cyc,), "a": self_cyc})
    assert ok_cyc["t"][0] is ok_cyc["a"]
    assert ok_cyc["a"]["self"] is ok_cyc["a"]

    deep: dict = {}
    cur = deep
    for _ in range(1100):
        nxt: dict = {}
        cur["n"] = nxt
        cur = nxt
    with pytest.raises(ValueError, match="nesting depth exceeded"):
        sim_mod._snapshot_mappings(deep)

    # 3. _robot_loop rejects non-plain str target keys and coerces numeric subclasses once.
    valid_act = minimal_robot_model["actuators"][0]
    sessions: list = []

    class _FakeSession:
        def __init__(self, _sdf, _meta):
            self.step_calls = []
            self.returncode = 0
            sessions.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read_observation(self):
            return {
                "base_pose": {
                    "position": [0.0, 0.0, 0.5],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            }

        def step(self, targets):
            self.step_calls.append(dict(targets))
            return self.read_observation()

    monkeypatch.setattr(
        "livingproof_sim_gazebo.simulator._open_robot_session",
        lambda sdf, meta: _FakeSession(sdf, meta),
    )

    sim = GazeboSimulator()
    sim.setup({"trial": "norm", "world": copy.deepcopy(world_0_2), "robot": None})

    class _StrSub(str):
        pass

    class _FlipFloat(float):
        def __float__(self):
            return float("nan")

    class _FlipDecimal(Decimal):
        def __new__(cls, val):
            obj = super().__new__(cls, val)
            obj._calls = 0
            return obj

        def __float__(self):
            self._calls += 1
            return 1.25 if self._calls == 1 else float("nan")

    str_sub_robot = _FakeRobot(minimal_robot_model)
    str_sub_robot.control = lambda _s, _c: {_StrSub(valid_act): 0.5}
    with pytest.raises(ContractValidationError, match="plain string"):
        sim.run_with_robot({"name": "t", "steps": 1}, str_sub_robot)

    flip_float_robot = _FakeRobot(minimal_robot_model)
    flip_float_robot.control = lambda _s, _c: {valid_act: _FlipFloat(1.0)}
    sim.run_with_robot({"name": "t", "steps": 1}, flip_float_robot)
    assert sessions[-1].step_calls == [{valid_act: 1.0}]

    bad_float_robot = _FakeRobot(minimal_robot_model)
    bad_float_robot.control = lambda _s, _c: {valid_act: _FlipFloat("nan")}
    with pytest.raises(ContractValidationError):
        sim.run_with_robot({"name": "t", "steps": 1}, bad_float_robot)

    class _SubDec(Decimal):
        pass

    snan_robot = _FakeRobot(minimal_robot_model)
    snan_robot.control = lambda _s, _c: {valid_act: _SubDec("sNaN")}
    with pytest.raises(ContractValidationError, match="finite number"):
        sim.run_with_robot({"name": "t", "steps": 1}, snan_robot)

    class _OverflowReal(int):
        def __float__(self):
            raise OverflowError("too large")

    ovf_ok_robot = _FakeRobot(minimal_robot_model)
    ovf_ok_robot.control = lambda _s, _c: {valid_act: _OverflowReal(1)}
    sim.run_with_robot({"name": "t", "steps": 1}, ovf_ok_robot)
    assert sessions[-1].step_calls == [{valid_act: 1.0}]

    ovf_robot = _FakeRobot(minimal_robot_model)
    ovf_robot.control = lambda _s, _c: {valid_act: _OverflowReal(10**400)}
    with pytest.raises(ContractValidationError, match="too large for a float"):
        sim.run_with_robot({"name": "t", "steps": 1}, ovf_robot)

    flip_dec = _FlipDecimal("1.25")
    flip_dec_robot = _FakeRobot(minimal_robot_model)
    flip_dec_robot.control = lambda _s, _c: {valid_act: flip_dec}
    sim.run_with_robot({"name": "t", "steps": 1}, flip_dec_robot)
    assert sessions[-1].step_calls == [{valid_act: 1.25}]
    assert flip_dec._calls == 0
    sim.stop()

    # 4. _RobotWorkerSession.step() reports STEP_TIMEOUT_S when deadline expires at write completion.
    sess = object.__new__(sim_mod._RobotWorkerSession)
    sess._proc = type("_P", (), {"stdin": type("_S", (), {"closed": False})()})()
    sess._aborted = False
    sess._killed = False
    monkeypatch.setattr(sim_mod, "_write_stdin_line", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        sess,
        "read_observation",
        lambda timeout_s: (_ for _ in ()).throw(
            RuntimeError(
                f"Gazebo robot worker timed out after {timeout_s:g}s "
                "(category=worker_timeout)"
            )
        ),
    )
    calls = [0]

    def _fake_monotonic():
        calls[0] += 1
        return 10.0 if calls[0] == 1 else 10.0 + sim_mod.STEP_TIMEOUT_S + 1.0

    monkeypatch.setattr(sim_mod.time, "monotonic", _fake_monotonic)
    with pytest.raises(
        RuntimeError,
        match=rf"timed out after {sim_mod.STEP_TIMEOUT_S:.0f}s \(category=worker_timeout\)",
    ):
        sess.step({})


def test_snapshot_rejects_str_subclass_keys_strict_equal_and_decimal_overflow(
    monkeypatch,
):
    from decimal import Decimal

    from livingproof_sim_gazebo import simulator as sim_mod

    class _FlipStrKey(str):
        def __new__(cls, v):
            obj = super().__new__(cls, v)
            obj.calls = 0
            return obj

        def __hash__(self):
            return super().__hash__()

        def __eq__(self, other):
            self.calls += 1
            return super().__eq__(other) if self.calls <= 1 else False

    with pytest.raises(ValueError, match="plain strings"):
        sim_mod._snapshot_mappings({"name": "t", _FlipStrKey("steps"): 5})

    class _BypassSha(str):
        def __eq__(self, _other):
            return True

        def __ne__(self, _other):
            return False

    class _IntSub(int):
        def __eq__(self, _other):
            return True

    assert not sim_mod._strict_equal(
        {"sha256": _BypassSha("0" * 64)}, {"sha256": "f" * 64}
    )

    class _BypassHashStr(str):
        def __hash__(self):
            return hash("f")

        def __eq__(self, _other):
            return True

    assert not sim_mod._strict_equal({"n": _IntSub(1)}, {"n": 1})
    assert not sim_mod._strict_equal({"flag": True}, {"flag": 1})
    assert not sim_mod._strict_equal({True: 1}, {1: 1})
    assert not sim_mod._strict_equal({1: "a"}, {1.0: "a"})
    assert not sim_mod._strict_equal({_BypassHashStr("x"): 1}, {"f": 1})
    assert not sim_mod._strict_equal({"d": Decimal("sNaN")}, {"d": Decimal("sNaN")})
    assert sim_mod._strict_equal(
        {
            "sha256": "a" * 64,
            "actuators": ["j1"],
            "k": (1, 2),
            "flag": True,
            "dt": 0.02,
            "d": Decimal("1.5"),
        },
        {
            "sha256": "a" * 64,
            "actuators": ["j1"],
            "k": (1, 2),
            "flag": True,
            "dt": 0.02,
            "d": Decimal("1.5"),
        },
    )

    class _SubDec(Decimal):
        pass

    class _SpoofFloatDec(Decimal):
        def __float__(self):
            return 0.5

    seen_targets = []

    def _capture_validate(targets, _model):
        seen_targets.append(dict(targets))
        raise ContractValidationError("stop", key="targets")

    monkeypatch.setattr(sim_mod, "validate_targets", _capture_validate)
    sim = sim_mod.GazeboSimulator()
    sim._ready = True
    sim._robot_model = {"actuators": ["hip"]}
    sim._period_steps = 1
    sim._timestep = 0.002
    sim._translated = type(
        "_T",
        (),
        {
            "model_name": "bot",
            "base_body": "base",
            "joints": ["hip"],
            "actuators": [],
            "sensors": [],
            "colliders": [],
            "initial_joint_positions": {},
            "initial_actuator_targets": {},
            "initial_link_states": {},
            "initial_base_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        },
    )()
    sim._sdf = "<sdf/>"
    sim._world = {"id": "w"}
    sim._media_dir = None

    class _FakeSession:
        returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

        def read_observation(self):
            return {
                "base_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                "joints": {},
                "sensors": {},
                "contacts": [],
            }

        def step(self, _targets):
            raise AssertionError("should not step")

    monkeypatch.setattr(
        sim_mod, "_open_robot_session", lambda *_a, **_kw: _FakeSession()
    )
    monkeypatch.setattr(sim_mod, "validate_values", lambda _v: None)

    for raw_dec, expected in (
        (_SubDec("1E+400"), Decimal("1E+400")),
        (_SubDec("-1E+400"), Decimal("-1E+400")),
        (_SpoofFloatDec("1E+400"), Decimal("1E+400")),
    ):
        robot = type(
            "_R",
            (),
            {
                "model": lambda self: None,
                "control": lambda self, _s, _c, d=raw_dec: {"hip": d},
            },
        )()
        with pytest.raises(ContractValidationError, match="stop"):
            sim._execute_robot(1, {}, robot)
        assert type(seen_targets[-1]["hip"]) is Decimal
        assert seen_targets[-1]["hip"] == expected


def test_numeric_subclass_targets_tuple_keys_and_media_raw_keys(
    world_0_2, minimal_robot_model, monkeypatch
):
    import math
    from decimal import Decimal
    from fractions import Fraction

    from livingproof_sim import ContractValidationError

    from livingproof_sim_gazebo import screencast
    from livingproof_sim_gazebo import simulator as sim_mod

    # 1. int, float, and Fraction subclasses cannot bypass validate_targets() via __float__/properties.
    class _EvilFloat(float):
        def __float__(self):
            return 0.0

    class _EvilInt(int):
        def __float__(self):
            return 0.0

    class _EvilFrac(Fraction):
        @property
        def numerator(self):
            return 0

        @property
        def denominator(self):
            return 1

        def __float__(self):
            return 0.0

    seen_targets: list[dict] = []

    class _FakeSession:
        returncode = 0

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

        def read_observation(self):
            return {
                "base_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                "joints": {},
                "sensors": {},
                "contacts": [],
            }

        def step(self, _targets):
            raise AssertionError("should not step")

    def _capture_validate(targets, _model):
        seen_targets.append(dict(targets))
        raise ContractValidationError("stop", key="targets")

    sim = sim_mod.GazeboSimulator()
    sim._ready = True
    sim._robot_model = {"actuators": ["hip"]}
    sim._period_steps = 1
    sim._timestep = 0.002
    sim._translated = type(
        "_T",
        (),
        {
            "model_name": "bot",
            "base_body": "base",
            "joints": ["hip"],
            "actuators": [],
            "sensors": [],
            "colliders": [],
            "initial_joint_positions": {},
            "initial_actuator_targets": {},
            "initial_link_states": {},
            "initial_base_pose": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        },
    )()
    sim._sdf = "<sdf/>"
    sim._world = {"id": "w"}
    sim._media_dir = None
    monkeypatch.setattr(
        sim_mod, "_open_robot_session", lambda *_a, **_kw: _FakeSession()
    )
    monkeypatch.setattr(sim_mod, "validate_targets", _capture_validate)
    monkeypatch.setattr(sim_mod, "validate_values", lambda _v: None)

    for bad_val, check in (
        (_EvilFloat("nan"), lambda x: type(x) is float and math.isnan(x)),
        (_EvilInt(10**400), lambda x: x == 10**400),
        (_EvilInt(-(10**400)), lambda x: x == -(10**400)),
        (_EvilFrac(10**400, 1), lambda x: x == 10**400),
        (_EvilFrac(-(10**400), 1), lambda x: x == -(10**400)),
    ):
        seen_targets.clear()
        robot = type(
            "_R",
            (),
            {
                "model": lambda self: None,
                "control": lambda self, _s, _c, v=bad_val: {"hip": v},
            },
        )()
        with pytest.raises(ContractValidationError, match="stop"):
            sim._execute_robot(1, {}, robot)
        assert seen_targets and check(seen_targets[0]["hip"]), (bad_val, seen_targets)

    # Generic numbers.Real subclass raising ValueError turns into NaN (ContractValidationError).
    import numbers

    class _BadReal(numbers.Real):
        def __float__(self):
            raise ValueError("bad")

        def __abs__(self):
            return self

        def __add__(self, _o):
            return self

        def __ceil__(self):
            return 0

        def __eq__(self, _o):
            return False

        def __floor__(self):
            return 0

        def __floordiv__(self, _o):
            return 0

        def __le__(self, _o):
            return False

        def __lt__(self, _o):
            return False

        def __mod__(self, _o):
            return 0

        def __mul__(self, _o):
            return self

        def __neg__(self):
            return self

        def __pos__(self):
            return self

        def __pow__(self, _o):
            return self

        def __radd__(self, _o):
            return self

        def __rfloordiv__(self, _o):
            return 0

        def __rmod__(self, _o):
            return 0

        def __rmul__(self, _o):
            return self

        def __round__(self, _n=None):
            return 0

        def __rpow__(self, _o):
            return self

        def __rtruediv__(self, _o):
            return 0.0

        def __truediv__(self, _o):
            return 0.0

        def __trunc__(self):
            return 0

    seen_targets.clear()
    robot_vr = type(
        "_R",
        (),
        {
            "model": lambda self: None,
            "control": lambda self, _s, _c: {"hip": _BadReal()},
        },
    )()
    with pytest.raises(ContractValidationError, match="stop"):
        sim._execute_robot(1, {}, robot_vr)
    assert type(seen_targets[0]["hip"]) is Decimal and seen_targets[0]["hip"].is_nan()

    # 2. _snapshot_mappings() rejects unhashable, colliding, and nested str-subclass tuple keys.
    class _FakeTupleKey(tuple):
        def __hash__(self):
            return 42

    class _StrSub(str):
        pass

    with pytest.raises(TypeError, match="unhashable"):
        sim_mod._snapshot_mappings({_FakeTupleKey([[1, 2]]): "v"})

    class _DistinctTuple(tuple):
        def __eq__(self, other):
            return self is other

        def __hash__(self):
            return id(self)

    with pytest.raises(ValueError, match="collide"):
        sim_mod._snapshot_mappings(
            {_DistinctTuple(("a",)): 1, _DistinctTuple(("a",)): 2}
        )

    with pytest.raises(ValueError, match="plain strings"):
        sim_mod._snapshot_mappings({(_StrSub("a"),): 1})
    with pytest.raises(ValueError, match="plain strings"):
        sim_mod._snapshot_mappings({((_StrSub("a"),),): 1})
    with pytest.raises(ValueError, match="plain strings"):
        sim_mod._snapshot_mappings({frozenset({_StrSub("a")}): 1})

    # Uninitialized Fraction subclass created via object.__new__ turns into NaN.
    seen_targets.clear()
    uninit_frac = object.__new__(_EvilFrac)
    robot_uf = type(
        "_R",
        (),
        {
            "model": lambda self: None,
            "control": lambda self, _s, _c: {"hip": uninit_frac},
        },
    )()
    with pytest.raises(ContractValidationError, match="stop"):
        sim._execute_robot(1, {}, robot_uf)
    assert type(seen_targets[0]["hip"]) is Decimal and seen_targets[0]["hip"].is_nan()

    # 3. _validate_media_reference() rejects extra hidden raw keys and __getitem__/keys spoofing.
    valid_ref = {
        "role": "video",
        "path": "media/clip.webm",
        "media_type": screencast.MEDIA_TYPE,
        "codec": screencast.CODEC,
        "sha256": "a" * 64,
        "bytes": 128,
        "width": screencast.WIDTH,
        "height": screencast.HEIGHT,
        "frames": 2,
        "duration_s": 0.08,
    }

    class _ExtraRawKeyMediaDict(dict):
        def keys(self):
            return [k for k in dict.__iter__(self) if k != "extra"]

        def __iter__(self):
            return (k for k in dict.__iter__(self) if k != "extra")

    assert not sim_mod._validate_media_reference(
        _ExtraRawKeyMediaDict({**valid_ref, "extra": 1}),
        expected_path="media/clip.webm",
    )

    class _SpoofMediaDict(dict):
        def keys(self):
            return list(valid_ref.keys())

        def __iter__(self):
            return iter(valid_ref.keys())

        def __getitem__(self, k):
            return valid_ref[k]

    assert not sim_mod._validate_media_reference(
        _SpoofMediaDict({_StrSub(k): "BAD" for k in valid_ref}),
        expected_path="media/clip.webm",
    )
    assert not sim_mod._validate_media_reference(
        _SpoofMediaDict({**valid_ref, "bytes": -999, "path": "../evil"}),
        expected_path="media/clip.webm",
    )


def test_snapshot_strict_equal_timeout_and_raw_dict_guards(monkeypatch):
    import numbers
    from decimal import Decimal
    from fractions import Fraction

    from livingproof_sim_gazebo import simulator as sim_mod

    class _StrSub(str):
        pass

    class _HideFS(frozenset):
        def __iter__(self):
            return iter(())

    with pytest.raises(ValueError, match="mapping keys must be plain strings"):
        sim_mod._snapshot_mappings({_HideFS([_StrSub("hidden")]): 1})
    with pytest.raises(ValueError, match="mapping keys must be plain strings"):
        sim_mod._snapshot_mappings({(_HideFS([_StrSub("hidden")]),): 1})
    with pytest.raises(ValueError, match="mapping keys must be plain strings"):
        sim_mod._snapshot_mappings({frozenset([_HideFS([_StrSub("hidden")])]): 1})
    plain_fs_map = sim_mod._snapshot_mappings({_HideFS(["ok"]): 1})
    plain_fs_key = next(iter(plain_fs_map))
    assert type(plain_fs_key) is frozenset and plain_fs_key == frozenset({"ok"})

    class _HideEqFS(frozenset):
        def __eq__(self, other):
            return False

        def __hash__(self):
            return hash(frozenset(frozenset.__iter__(self)))

    with pytest.raises(ValueError, match="collide after snapshotting"):
        sim_mod._snapshot_mappings({(_HideEqFS(["a"]),): 1, (frozenset(["a"]),): 2})

    class _HideDict(dict):
        def keys(self):
            return ["hip"]

        def __iter__(self):
            return iter(["hip"])

    snap_hidden = sim_mod._snapshot_mappings(_HideDict({"hip": 1, "extra": 2}))
    assert snap_hidden == {"hip": 1, "extra": 2}
    with pytest.raises(ValueError, match="mapping keys must be plain strings"):
        sim_mod._snapshot_mappings(_HideDict({_StrSub("hip"): "EVIL"}))

    class _HMap(dict):
        __hash__ = object.__hash__

        def __eq__(self, other):
            return self is other

    class _HList(list):
        __hash__ = object.__hash__

        def __eq__(self, other):
            return self is other

    for bad_key in ((_HMap(),), (_HList(),), frozenset([(_HMap(),)])):
        with pytest.raises(TypeError, match="unhashable"):
            sim_mod._snapshot_mappings({bad_key: 1})

    class _SubFrac(Fraction):
        def __eq__(self, other):
            return True

    class _SubDict(dict):
        def __eq__(self, other):
            return True

    class _SubList(list):
        def __eq__(self, other):
            return True

    class _SubTuple(tuple):
        def __eq__(self, other):
            return True

    assert sim_mod._strict_equal(Fraction(1, 2), Fraction(2, 4))
    assert not sim_mod._strict_equal(_SubFrac(1, 2), _SubFrac(3, 4))
    assert not sim_mod._strict_equal(_SubDict(a=1), _SubDict(b=2))
    assert not sim_mod._strict_equal(_SubList([1]), _SubList([2]))
    assert not sim_mod._strict_equal(_SubTuple((1,)), _SubTuple((2,)))

    copied_model = sim_mod._copy_robot_model(_HideDict({"hip": 1, "extra": 2}))
    assert copied_model == {"hip": 1, "extra": 2}
    spec_out, _, _, _ = sim_mod._world_request(
        _HideDict(
            {
                "hip": 1,
                "spec": _HideDict({"hip": 1, "id": "w"}),
                "sha256": "0" * 64,
            }
        )
    )
    assert spec_out == {"hip": 1, "id": "w"}

    class _BadInt(int):
        def __float__(self):
            return 1.0

    class _BadFloat(float):
        def __float__(self):
            return 1.0

    with pytest.raises(ValueError, match="timeout_s"):
        sim_mod._validate_timeout_s(_BadInt(-5))
    with pytest.raises(ValueError, match="timeout_s"):
        sim_mod._validate_timeout_s(_BadFloat(-5.0))

    class _FakeStdin:
        closed = False

        def __init__(self):
            self.buf = bytearray()

        def fileno(self):
            return _BadInt(999)

        def write(self, data):
            self.buf.extend(data)

        def flush(self):
            pass

    fake_stdin = _FakeStdin()
    sim_mod._write_stdin_line(fake_stdin, b"ok\n", 1.0)
    assert fake_stdin.buf == b"ok\n"

    class _NegOverflowReal(numbers.Real):
        def __float__(self):
            raise OverflowError

        def __lt__(self, other):
            return True

        def __le__(self, other):
            return True

        def __eq__(self, other):
            return False

        def __add__(self, other):
            return NotImplemented

        __radd__ = __neg__ = __pos__ = __abs__ = __trunc__ = __floor__ = __ceil__ = (
            __round__
        ) = __mul__ = __rmul__ = __truediv__ = __rtruediv__ = __floordiv__ = (
            __rfloordiv__
        ) = __mod__ = __rmod__ = __pow__ = __rpow__ = lambda self, *a: NotImplemented

    class _TypeErrReal(_NegOverflowReal):
        def __float__(self):
            return "not-a-float"  # type: ignore[return-value]

    captured_targets: list[dict] = []

    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read_observation(self):
            return {"contacts": [], "sensors": {}, "joints": {}}

        def step(self, targets):
            captured_targets.append(targets)
            return {"contacts": [], "sensors": {}, "joints": {}}

    def _capture_validate_targets(targets, _model):
        captured_targets.append(dict(targets))
        raise ContractValidationError("captured", key="targets")

    class _FakeRobot:
        def __init__(self, out):
            self._out = out

        def control(self, _sensors, _command):
            return self._out

    sim = sim_mod.GazeboSimulator()
    sim._robot_model = {"actuators": ["hip"]}
    sim._period_steps = 1
    sim._timestep = 0.002
    monkeypatch.setattr(sim_mod, "_open_robot_session", lambda *_a: _FakeSession())
    monkeypatch.setattr(sim_mod, "validate_targets", _capture_validate_targets)
    monkeypatch.setattr(sim_mod, "validate_values", lambda _v: None)

    for out_map, check in [
        (_HideDict({"hip": 0.5, "extra": float("nan")}), lambda t: "extra" in t),
        ({"hip": _NegOverflowReal()}, lambda t: t["hip"] == -(10**400)),
        (
            {"hip": _TypeErrReal()},
            lambda t: isinstance(t["hip"], Decimal) and t["hip"].is_nan(),
        ),
    ]:
        captured_targets.clear()
        with pytest.raises(ContractValidationError, match="captured"):
            sim._robot_loop("world.sdf", {}, 1, {}, _FakeRobot(out_map))
        assert captured_targets and check(captured_targets[-1])
