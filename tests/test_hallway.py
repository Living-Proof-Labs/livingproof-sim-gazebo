# SPDX-License-Identifier: Apache-2.0
"""Caller-supplied world spec: translation, refusal, and Gazebo probe checks."""

import copy
import hashlib
import itertools
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from livingproof_sim_gazebo import realization

FIXTURES = Path(__file__).parent / "fixtures" / "worlds"
SPEC_PATH = FIXTURES / "hallway-open" / "0.1.0" / "world.json"
WORLD_ID, VERSION = "hallway-open", "0.1.0"


@pytest.fixture(scope="module")
def spec_bytes():
    return SPEC_PATH.read_bytes()


@pytest.fixture(scope="module")
def document(spec_bytes):
    return json.loads(spec_bytes)


@pytest.fixture(scope="module")
def digest(spec_bytes):
    return hashlib.sha256(spec_bytes).hexdigest()


@pytest.fixture(scope="module")
def extension():
    path = realization.REALIZATIONS / "hallway-open-0.1.0.gazebo.json"
    return json.loads(path.read_text())


def translate(document, digest, **overrides):
    kwargs = {"sha256": digest, "world_id": WORLD_ID, "content_version": VERSION}
    kwargs.update(overrides)
    return realization.translate(document, **kwargs)


def test_fixture_names_the_worlds_commit(spec_bytes):
    provenance = json.loads((FIXTURES / "PROVENANCE.json").read_text())
    assert provenance["repository"] == "Living-Proof-Labs/livingproof-worlds"
    assert provenance["tag"] == "v1.1.0"
    assert provenance["commit"] == "9b3e7119aa93a3370383227fb30bd39a9dd72b4b"
    assert provenance["path"] == "worlds/hallway-open/0.1.0/world.json"
    assert hashlib.sha256(spec_bytes).hexdigest() == provenance["sha256"]


def test_extension_holds_no_geometry_or_places(extension):
    assert not {"geometry", "places", "dimensions"} & set(extension)
    assert extension["world_id"] == WORLD_ID
    assert extension["world_version"] == VERSION
    assert extension["world_format"] == "livingproof-world/0.1"


def test_translate_uses_the_caller_spec_and_does_not_start_gazebo(
    monkeypatch, document, digest
):
    def refuse(*args, **kwargs):
        raise AssertionError("Gazebo started during translation")

    monkeypatch.setattr(realization, "_worker", refuse)
    monkeypatch.setattr(realization.subprocess, "run", refuse)
    sdf = translate(document, digest)
    world = ET.fromstring(sdf).find("world")
    assert world.get("name") == document["id"]
    assert [float(v) for v in world.find("gravity").text.split()] == pytest.approx(
        [0.0, 0.0, -9.81]
    )
    assert "probe" not in {model.get("name") for model in world.findall("model")}


def test_sdf_copies_geometry_and_places(document, extension):
    sdf = realization.to_sdf(document, extension)
    world = ET.fromstring(sdf).find("world")
    models = {model.get("name"): model for model in world.findall("model")}
    for geometry in document["geometry"]:
        model = models[geometry["name"]]
        pose = [float(value) for value in model.find("pose").text.split()]
        size = [
            float(value)
            for value in model.find("link/collision/geometry/box/size").text.split()
        ]
        assert pose == pytest.approx([*geometry["centre"], 0, 0, 0])
        assert size == pytest.approx(geometry["size"])
    links = {link.get("name") for link in models["places"].findall("link")}
    assert {
        "entrance",
        "spawn-exit",
        "passage--min",
        "passage--max",
        "passage-centreline--1",
    } <= links
    assert not world.findall(".//sensor")


@pytest.mark.skipif(
    shutil.which("gz") is None, reason="Gazebo CLI is not installed in this environment"
)
def test_sdf_passes_gz_sdf_check(document, extension, tmp_path):
    path = tmp_path / "world.sdf"
    path.write_text(realization.to_sdf(document, extension))
    check = realization.sdf_check(path)
    assert check["status"] == "PASS", check


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "hallway-closed"),
        ("content_version", "0.2.0"),
        ("format", "livingproof-world/0.2"),
    ],
)
def test_mismatching_spec_is_refused_before_gazebo(
    monkeypatch, document, digest, field, value
):
    calls = []

    def record(*args, **kwargs):
        calls.append(args)
        raise AssertionError("Gazebo started")

    monkeypatch.setattr(realization, "_worker", record)
    monkeypatch.setattr(realization.subprocess, "run", record)
    edited = copy.deepcopy(document)
    edited[field] = value
    with pytest.raises(realization.SpecMismatch) as info:
        translate(edited, digest)
    text = str(info.value)
    assert "expected id 'hallway-open'" in text
    assert "version '0.1.0'" in text
    assert "format 'livingproof-world/0.1'" in text
    assert "received id" in text and "received" in text
    assert "version" in text and "format" in text
    assert repr(value) in text
    assert calls == []
    assert info.value.expected == {
        "id": "hallway-open",
        "version": "0.1.0",
        "format": "livingproof-world/0.1",
    }


def test_request_for_an_undeclared_world_is_refused_before_gazebo(
    monkeypatch, document, digest
):
    monkeypatch.setattr(
        realization,
        "_worker",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Gazebo started")),
    )
    with pytest.raises(realization.SpecMismatch) as info:
        translate(document, digest, world_id="hallway-closed")
    assert info.value.expected["id"] == "hallway-open"
    assert info.value.received == {
        "id": "hallway-closed",
        "version": "0.1.0",
        "format": "livingproof-world/0.1",
    }


def test_bad_sha256_is_refused_before_gazebo(monkeypatch, document):
    monkeypatch.setattr(
        realization,
        "_worker",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Gazebo started")),
    )
    with pytest.raises(
        realization.SpecError, match="64-character lowercase hexadecimal"
    ):
        translate(document, "not-a-digest")


@pytest.mark.parametrize(
    "edit,feature",
    [
        (
            lambda world: world.update(format="livingproof-world/0.2"),
            "world format 'livingproof-world/0.2'",
        ),
        (lambda world: world.update(lights=[]), "top-level field 'lights'"),
        (
            lambda world: world["geometry"][1].update(type="mesh"),
            "geometry 'wall-left' type 'mesh'",
        ),
        (
            lambda world: world["geometry"][2].update(rotation=[0, 0, 5]),
            "geometry 'wall-right' field 'rotation'",
        ),
        (
            lambda world: world["geometry"][0].update(role="ceiling"),
            "geometry 'floor' role 'ceiling'",
        ),
        (
            lambda world: world["places"].append({"name": "door", "type": "door"}),
            "place 'door' type 'door'",
        ),
        (
            lambda world: world["places"][4].update(pitch_deg=5),
            "place 'spawn-entrance' field 'pitch_deg'",
        ),
        (lambda world: world.update(units="ft"), "units 'ft'"),
    ],
)
def test_unmapped_world_feature_is_unsupported(document, extension, edit, feature):
    world = copy.deepcopy(document)
    edit(world)
    with pytest.raises(realization.Unsupported) as info:
        realization.to_sdf(world, extension)
    assert str(info.value) == f"UNSUPPORTED: hallway-open 0.1.0: {feature}"


@pytest.mark.parametrize(
    "edit,feature",
    [
        (lambda extension: extension.update(geometry=[]), "extension field 'geometry'"),
        (lambda extension: extension.update(places=[]), "extension field 'places'"),
        (
            lambda extension: extension["surface"].update(surface_layer=0.0),
            "extension field surface.'surface_layer'",
        ),
        (
            lambda extension: extension["surface"].update(offset=0.0),
            "extension field surface.'offset'",
        ),
        (
            lambda extension: extension["physics"].update(contact_margin=0.0),
            "extension field physics.'contact_margin'",
        ),
        (
            lambda extension: extension["probe"].update(pose=[0, 0, 1]),
            "extension field probe.'pose'",
        ),
        (
            lambda extension: extension["surface"].update(min_depth=0.001),
            "extension surface.min_depth = 0.001 would move the collision boundary (must be 0)",
        ),
        (
            lambda extension: extension["surface"].update(soft_cfm=0.01),
            "extension surface.soft_cfm = 0.01 would move the collision boundary (must be 0)",
        ),
        (
            lambda extension: extension["physics"].update(engine="bullet"),
            "physics engine 'bullet'",
        ),
        (
            lambda extension: extension.update(world_version="0.2.0"),
            "extension written for another world, version, or format",
        ),
    ],
)
def test_extension_outside_allowlist_or_moving_boundary_is_unsupported(
    document, extension, edit, feature
):
    edited = copy.deepcopy(extension)
    edit(edited)
    with pytest.raises(realization.Unsupported) as info:
        realization.to_sdf(document, edited)
    assert str(info.value) == f"UNSUPPORTED: hallway-open 0.1.0: {feature}"


def _shift(left, right):
    return max(abs(a - b) for a, b in zip(left, right))


def test_probe_matches_spec_geometry_places_gravity_and_reset(
    document, digest, extension
):
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    place = next(item for item in document["places"] if item["name"] == "spawn-centre")
    start = realization.probe_start(document, extension)
    assert start == pytest.approx(
        [
            place["position"][0],
            place["position"][1],
            place["position"][2] + extension["probe"]["radius"],
        ]
    )
    # Acceptance is separate from the run: a mismatch never reaches this call.
    realization.translate(
        document, sha256=digest, world_id=WORLD_ID, content_version=VERSION
    )
    sdf = realization.to_sdf(document, extension, probe=start)
    observed = realization.observe(sdf, document, extension)
    assert set(observed) == {"before", "after", "moved_x"}
    tolerance = document["tolerances"]["distance_m"]
    angle = document["tolerances"]["angle_deg"]
    before, after = observed["before"], observed["after"]
    assert before["gravity"] == pytest.approx(extension["physics"]["gravity"])
    assert after["gravity"] == pytest.approx(extension["physics"]["gravity"])
    for geometry in document["geometry"]:
        centre, size = geometry["centre"], geometry["size"]
        low = [centre[i] - size[i] / 2 for i in range(3)]
        high = [centre[i] + size[i] / 2 for i in range(3)]
        box = before["boxes"][geometry["name"]]
        assert box["min"] == pytest.approx(low, abs=tolerance)
        assert box["max"] == pytest.approx(high, abs=tolerance)
        corners = box["min"] + box["max"]
        reloaded = (
            after["boxes"][geometry["name"]]["min"]
            + after["boxes"][geometry["name"]]["max"]
        )
        assert _shift(corners, reloaded) <= tolerance
    for marker, xyz, yaw in realization.place_points(document):
        assert before["places"][marker]["xyz"] == pytest.approx(xyz, abs=tolerance)
        assert (
            _shift(before["places"][marker]["xyz"], after["places"][marker]["xyz"])
            <= tolerance
        )
        if yaw is not None:
            measured = before["places"][marker]["yaw_deg"]
            wrapped = yaw + ((measured - yaw + 180) % 360 - 180)
            assert wrapped == pytest.approx(yaw, abs=angle)
    assert after["probe"] == pytest.approx(start, abs=tolerance)
    assert observed["moved_x"] > 0.05


def test_worker_records_every_second_step(document, extension):
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    sdf = realization.to_sdf(document, extension, probe=[0.0, 0.0, 0.75])
    run = {"name": "floor", "settle": 0.1, "axis": None}
    out = realization._worker(
        sdf,
        {
            "run": run,
            "dt": 0.001,
            "stride": 2,
            "models": [geometry["name"] for geometry in document["geometry"]],
            "markers": [marker for marker, _, _ in realization.place_points(document)],
        },
    )
    times = [sample["t"] for sample in out["samples"]]
    assert out["steps"] == 100 and len(times) == 50
    assert all(abs(b - a - 0.002) < 1e-9 for a, b in itertools.pairwise(times))


def test_worker_drives_from_first_step_with_zero_settle(document, extension):
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    start = realization.probe_start(document, extension)
    sdf = realization.to_sdf(document, extension, probe=start)
    out = realization._worker(
        sdf,
        {
            "run": {
                "name": "floor",
                "settle": 0.0,
                "seconds": 0.002,
                "axis": "x",
                "speed": 0.25,
            },
            "dt": 0.001,
            "stride": 1,
            "models": [geometry["name"] for geometry in document["geometry"]],
            "markers": [marker for marker, _, _ in realization.place_points(document)],
        },
    )
    assert out["steps"] == 2
    assert len(out["samples"]) == 2
    assert out["samples"][0]["t"] == pytest.approx(0.001)
    assert out["samples"][1]["t"] == pytest.approx(0.002)
    assert out["samples"][0]["vx"] > 0.0
    assert out["samples"][0]["x"] > start[0]
    assert out["samples"][1]["x"] > out["samples"][0]["x"]


WALLS = {
    "floor": {"min": [-3.0, -1.0, -0.1], "max": [3.0, 1.0, 0.0]},
    "wall-left": {"min": [-3.0, 0.5, 0.0], "max": [3.0, 0.6, 1.0]},
    "wall-right": {"min": [-3.0, -0.6, 0.0], "max": [3.0, -0.5, 1.0]},
}


def _samples(ys, x=0.0, z=0.1):
    return [{"t": i * 0.002, "x": x, "y": y, "z": z} for i, y in enumerate(ys)]


def test_reach_is_computed_from_position_samples_only():
    radius, tolerance = 0.1, 0.01
    assert realization.boxes_reached(
        _samples([0.0, 0.2, 0.395]), WALLS, radius, tolerance
    ) == ["wall-left"]
    assert realization.boxes_reached(
        _samples([0.0, -0.2, -0.4]), WALLS, radius, tolerance
    ) == ["wall-right"]
    assert (
        realization.boxes_reached(_samples([0.0, 0.2, 0.38]), WALLS, radius, tolerance)
        == []
    )
    assert (
        realization.boxes_reached(_samples([0.0], z=0.1), WALLS, radius, tolerance)
        == []
    )


def test_worker_does_not_wait_on_wall_clock():
    src = Path(realization.__file__).with_name("_world_worker.py").read_text()
    assert "time.sleep" not in src and "import time" not in src
