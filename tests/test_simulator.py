# SPDX-License-Identifier: Apache-2.0
"""GazeboSimulator against the livingproof-sim simulator contract."""

import copy
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
from livingproof_sim import ContractValidationError, Simulator, load_sim
from livingproof_sim.contract import DEFAULT_CONTROL_DT_S, SimulationObservation

from livingproof_sim_gazebo import realization
from livingproof_sim_gazebo.simulator import GazeboSimulator, UnsupportedSetup

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = (
    ROOT / "tests" / "fixtures" / "worlds" / "hallway-open" / "0.1.0" / "world.json"
)
# The observation keys a run may report. None of them is a scenario or grading term.
ALLOWED_VALUE_KEYS = {"base_pose", "contacts"}

gazebo = pytest.mark.usefixtures("gz_bindings")


@pytest.fixture
def gz_bindings():
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")


@pytest.fixture(scope="module")
def world():
    raw = SPEC_PATH.read_bytes()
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


def test_registered_as_gazebo_and_satisfies_the_contract():
    loaded = load_sim("gazebo")
    assert isinstance(loaded, GazeboSimulator)
    assert isinstance(loaded, Simulator)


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
        assert "livingproof_sim_gazebo/simulator.py" in archive.namelist()
        assert "livingproof_sim_gazebo/_trial_worker.py" in archive.namelist()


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
    sim.stop()
    sim.stop()  # idempotent
    with pytest.raises(RuntimeError):
        sim.run({"steps": 0})


def test_world_named_only_by_id_and_version_is_refused(config):
    with pytest.raises(ValueError, match="does not fetch"):
        GazeboSimulator().setup(
            {**config, "world": {"id": "hallway-open", "version": "0.1.0"}}
        )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("robot", "g1"),
        (
            "robot_model",
            {"path": "/robot.xml", "actuators": [], "sensors": [], "base_body": "b"},
        ),
        ("start", "spawn-centre"),
    ],
)
def test_robot_spawning_is_refused_not_faked(config, key, value):
    with pytest.raises((UnsupportedSetup, ContractValidationError)) as raised:
        GazeboSimulator().setup({**config, key: value})
    assert raised.value.key.split(".")[0] == key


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
        # The probe rests on the floor: it stays within a centimetre of its start height.
        z = item.values["base_pose"]["position"][2]
        assert z == pytest.approx(
            observations[0].values["base_pose"]["position"][2], abs=0.01
        )
        assert any(
            "floor" in (c["geom_a"], c["geom_b"]) for c in item.values["contacts"]
        )


@gazebo
def test_identical_spec_twice_gives_identical_observations(config):
    runs = []
    for _ in range(2):
        simulator = GazeboSimulator()
        simulator.setup(copy.deepcopy(config))
        runs.append(simulator.run({"name": "probe", "steps": 5}))
        simulator.stop()
    assert runs[0] == runs[1]
