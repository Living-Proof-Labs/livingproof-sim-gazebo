# SPDX-License-Identifier: Apache-2.0
"""hallway-corner 0.3.0: livingproof-world/0.3 and traversals validation."""

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from livingproof_sim_gazebo import realization
from livingproof_sim_gazebo.simulator import GazeboSimulator

CORNER_DIR = Path(__file__).parent / "fixtures" / "worlds" / "hallway-corner" / "0.3.0"
OPEN_0_1 = Path(__file__).parent / "fixtures" / "worlds" / "hallway-open" / "0.1.0"


def _load(directory: Path = CORNER_DIR):
    raw = (directory / "world.json").read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _translate(document, digest):
    return realization.translate(
        document,
        sha256=digest,
        world_id=document["id"],
        content_version=document["content_version"],
    )


def test_fixture_matches_its_provenance():
    provenance = json.loads((CORNER_DIR / "PROVENANCE.json").read_text())
    assert _load()[1] == provenance["sha256"]


def test_corner_0_3_0_builds_expected_geometry_and_places():
    document, digest = _load()
    sdf = _translate(document, digest)
    root = ET.fromstring(sdf)
    world = root.find("world")
    assert world is not None
    assert world.attrib["name"] == "hallway-corner"
    models = {model.attrib["name"] for model in world.findall("model")}
    for geom in document["geometry"]:
        assert geom["name"] in models
    places_model = next(
        model for model in world.findall("model") if model.attrib["name"] == "places"
    )
    links = {link.attrib["name"] for link in places_model.findall("link")}
    assert "<!-- livingproof:world" not in sdf
    for expected in (
        "end-west",
        "end-north",
        "spawn-west",
        "spawn-north",
        "route-forward--0",
        "route-reverse--0",
        "corner--min",
        "corner--max",
    ):
        assert expected in links


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (lambda d: d.pop("traversals"), "traversals must be a non-empty list"),
        (lambda d: d.update(traversals=[]), "traversals must be a non-empty list"),
        (lambda d: d.update(traversals="bad"), "traversals must be a non-empty list"),
        (lambda d: d.update(traversals=["bad"]), "traversals[0] must be an object"),
        (
            lambda d: d["traversals"][0].update(extra=1),
            "traversals[0] must have exactly",
        ),
        (
            lambda d: d["traversals"][0].pop("finish"),
            "traversals[0] must have exactly",
        ),
        (
            lambda d: d["traversals"][0].update(name=""),
            "traversals[0].name must be a non-empty string",
        ),
        (
            lambda d: d["traversals"][1].update(name="forward"),
            "traversals[1].name 'forward' is duplicated",
        ),
        (
            lambda d: d["traversals"][0].update(start="missing-pose"),
            "traversals[0].start names unknown place 'missing-pose'",
        ),
        (
            lambda d: d["traversals"][1].update(route=""),
            "traversals[1].route must be a non-empty string",
        ),
    ],
)
def test_malformed_traversals_are_unsupported(edit, problem):
    document, digest = _load()
    document = copy.deepcopy(document)
    edit(document)
    with pytest.raises(realization.Unsupported) as raised:
        _translate(document, digest)
    assert raised.value.world == "hallway-corner"
    assert raised.value.version == "0.3.0"
    assert problem in raised.value.feature


def test_traversals_on_format_0_1_0_are_unsupported():
    document, digest = _load(OPEN_0_1)
    document = copy.deepcopy(document)
    document["traversals"] = [
        {
            "name": "forward",
            "from": "entrance",
            "start": "spawn-entrance",
            "route": "passage-centreline",
            "finish": "exit",
        }
    ]
    with pytest.raises(realization.Unsupported) as raised:
        _translate(document, digest)
    assert "traversals in world format" in raised.value.feature


def test_corner_0_3_0_refuses_mismatched_identity():
    document, digest = _load()
    with pytest.raises(realization.SpecMismatch):
        realization.translate(
            document, sha256=digest, world_id="hallway-open", content_version="0.2.0"
        )
    with pytest.raises(realization.SpecMismatch):
        realization.translate(
            document, sha256=digest, world_id="hallway-corner", content_version="0.1.0"
        )


def _config(start: str | None = None):
    document, digest = _load()
    cfg = {
        "trial": "probe",
        "world": {"spec": document, "sha256": digest},
        "robot": None,
    }
    if start is not None:
        cfg["start"] = start
    return cfg


def test_simulator_sets_up_hallway_corner_0_3_0_with_start_places():
    expected = {
        None: ([-2.5, 0.0, 0.1], "floor-first"),
        "spawn-west": ([-2.5, 0.0, 0.1], "floor-first"),
        "spawn-north": ([0.0, 2.5, 0.1], "floor-second"),
    }
    for start, (expected_pos, expected_floor) in expected.items():
        simulator = GazeboSimulator()
        simulator.setup(_config(start=start))
        (obs0,) = simulator.run({"name": "probe", "steps": 0})
        assert obs0.step == 0
        assert obs0.time_s == 0.0
        assert obs0.values["base_pose"]["position"] == pytest.approx(expected_pos)
        assert obs0.values["base_pose"]["quaternion"] == [1.0, 0.0, 0.0, 0.0]
        assert len(obs0.values["contacts"]) == 1
        contact = obs0.values["contacts"][0]
        assert contact["geom_a"] == expected_floor
        assert contact["geom_b"] == "probe"
        assert contact["depth"] == pytest.approx(0.0, abs=1e-12)


def test_simulator_steps_hallway_corner_0_3_0_in_gazebo(tmp_path):
    import math
    import shutil

    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    if shutil.which("gz") is None:
        pytest.skip("Gazebo CLI is not installed in this environment")
    document, digest = _load()
    sdf = _translate(document, digest)
    sdf_path = tmp_path / "corner.sdf"
    sdf_path.write_text(sdf, encoding="utf-8")
    checked = realization.sdf_check(sdf_path)
    assert checked["status"] == "PASS", checked
    simulator = GazeboSimulator()
    simulator.setup(_config(start="spawn-west"))
    samples = simulator.run({"name": "probe", "steps": 5})
    simulator.stop()
    assert [sample.step for sample in samples] == [0, 1, 2, 3, 4, 5]
    assert all(
        samples[i].time_s < samples[i + 1].time_s for i in range(len(samples) - 1)
    )
    assert samples[0].values["base_pose"]["position"] == pytest.approx([-2.5, 0.0, 0.1])
    assert samples[0].values["contacts"] == [
        {
            "geom_a": "floor-first",
            "geom_b": "probe",
            "depth": pytest.approx(0.0, abs=1e-12),
        }
    ]
    for sample in samples:
        pos = sample.values["base_pose"]["position"]
        assert len(pos) == 3 and all(math.isfinite(coord) for coord in pos)
        assert all(contact["depth"] >= 0.0 for contact in sample.values["contacts"])
