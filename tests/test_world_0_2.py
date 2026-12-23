# SPDX-License-Identifier: Apache-2.0
"""hallway-open 0.2.0: boundaries are checked for shape and build nothing."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

from livingproof_sim_gazebo import realization
from livingproof_sim_gazebo.simulator import GazeboSimulator

WORLDS = Path(__file__).parent / "fixtures" / "worlds" / "hallway-open"


def _load(version):
    raw = (WORLDS / version / "world.json").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _translate(document, digest):
    return realization.translate(
        document,
        sha256=digest,
        world_id=document["id"],
        content_version=document["content_version"],
    )


def test_fixture_matches_its_provenance():
    provenance = json.loads((WORLDS / "0.2.0" / "PROVENANCE.json").read_text())
    assert _load("0.2.0")[1] == provenance["sha256"]


def test_0_2_0_builds_the_same_sdf_as_0_1_0():
    # 0.2.0 only adds boundaries; geometry and places are unchanged, so the SDF is too.
    assert _translate(*_load("0.2.0")) == _translate(*_load("0.1.0"))


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (lambda b: b.update(margin=0.1), "boundaries has an unknown field 'margin'"),
        (
            lambda b: b.update(vertices=b["vertices"][:2], edges=b["edges"][:2]),
            "at least 3",
        ),
        (
            lambda b: b["vertices"][0].append(0.0),
            "vertices[0] must be a list of 2 finite numbers",
        ),
        (lambda b: b["edges"].pop(), "one edge per vertex"),
        (lambda b: b["edges"][1].update(kind="door"), "edges[1] kind must be one of"),
        (
            lambda b: b["edges"][2].update(name=""),
            "edges[2] name must be a non-empty string",
        ),
    ],
)
def test_malformed_boundaries_are_unsupported(edit, problem):
    document, digest = _load("0.2.0")
    document = copy.deepcopy(document)
    edit(document["boundaries"])
    with pytest.raises(realization.Unsupported) as raised:
        _translate(document, digest)
    assert raised.value.world == "hallway-open"
    assert raised.value.version == "0.2.0"
    assert problem in raised.value.feature


def test_boundaries_on_a_0_1_0_realization_are_still_refused_by_identity():
    document, digest = _load("0.2.0")
    with pytest.raises(realization.SpecMismatch):
        realization.translate(
            document, sha256=digest, world_id="hallway-open", content_version="0.1.0"
        )


def _config(version):
    document, digest = _load(version)
    return {
        "trial": "probe",
        "world": {"spec": document, "sha256": digest},
        "robot": None,
    }


def test_simulator_sets_up_hallway_open_0_2_0():
    simulator = GazeboSimulator()
    simulator.setup(_config("0.2.0"))
    (start,) = simulator.run({"name": "probe", "steps": 0})
    (start_0_1,) = _run_zero("0.1.0")
    assert start == start_0_1


def _run_zero(version):
    simulator = GazeboSimulator()
    simulator.setup(_config(version))
    return simulator.run({"name": "probe", "steps": 0})


def test_simulator_steps_hallway_open_0_2_0_in_gazebo():
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    runs = {}
    for version in ("0.1.0", "0.2.0"):
        simulator = GazeboSimulator()
        simulator.setup(_config(version))
        runs[version] = simulator.run({"name": "probe", "steps": 5})
        simulator.stop()
    assert len(runs["0.2.0"]) == 6
    assert runs["0.2.0"] == runs["0.1.0"]
