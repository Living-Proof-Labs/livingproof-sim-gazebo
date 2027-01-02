# SPDX-License-Identifier: Apache-2.0
"""Supported corner finish lines build the extended floor without adding obstacles."""

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from livingproof_sim_gazebo import realization


def _old():
    path = Path(__file__).parent / "fixtures/worlds/hallway-corner/0.3.0/world.json"
    return json.loads(path.read_text())


def _new():
    document = _old()
    document["content_version"] = "0.4.0"
    document["specification"]["document_revision"] = "0.6.0"
    document["specification"]["world_contract_revision"] = "0.6.0"
    geometry = {item["name"]: item for item in document["geometry"]}
    west, north = geometry["floor-first"], geometry["floor-second"]
    west["centre"][0] -= 0.5
    west["size"][0] += 1.0
    north["centre"][1] += 0.5
    north["size"][1] += 1.0
    for edge in document["boundaries"]["edges"]:
        if edge["name"] in {"end-west", "end-north"}:
            edge["kind"] = "finish-line"
    return document


def _translate(document):
    digest = hashlib.sha256(json.dumps(document).encode()).hexdigest()
    return ET.fromstring(
        realization.translate(
            document,
            sha256=digest,
            world_id=document["id"],
            content_version=document["content_version"],
        )
    )


def _collision_extent(root, name, axis):
    model = next(m for m in root.findall("./world/model") if m.attrib["name"] == name)
    collision = model.find("./link/collision")
    assert collision is not None
    size = [float(x) for x in collision.findtext("./geometry/box/size").split()]
    position = [float(x) for x in model.findtext("pose", "0 0 0 0 0 0").split()]
    local = [float(x) for x in collision.findtext("pose", "0 0 0 0 0 0").split()]
    centre = position[axis] + local[axis]
    return centre - size[axis] / 2, centre + size[axis] / 2


def test_extended_corner_supports_both_finish_lines():
    old = _translate(_old())
    new = _translate(_new())

    assert _collision_extent(old, "floor-first", 0)[0] == pytest.approx(-3.0)
    assert _collision_extent(old, "floor-second", 1)[1] == pytest.approx(3.0)
    assert _collision_extent(new, "floor-first", 0)[0] == pytest.approx(-4.0)
    assert _collision_extent(new, "floor-second", 1)[1] == pytest.approx(4.0)

    def walls(root):
        return {
            m.attrib["name"]: ET.tostring(m)
            for m in root.findall("./world/model")
            if m.attrib["name"].startswith("wall-")
        }

    assert walls(new) == walls(old)
    assert {m.attrib["name"] for m in new.findall("./world/model")} == {
        m.attrib["name"] for m in old.findall("./world/model")
    }
    assert ET.tostring(new.find("./world/physics")) == ET.tostring(
        old.find("./world/physics")
    )


@pytest.mark.parametrize("version", ["old", "new"])
def test_finish_line_is_metadata_and_unknown_boundaries_are_rejected(version):
    document = _old() if version == "old" else _new()
    marked = copy.deepcopy(document)
    baseline = copy.deepcopy(document)
    for edge in marked["boundaries"]["edges"]:
        if edge["name"] in {"end-west", "end-north"}:
            edge["kind"] = "finish-line"
    for edge in baseline["boundaries"]["edges"]:
        if edge["name"] in {"end-west", "end-north"}:
            edge["kind"] = "floor-edge"

    def geometry(root):
        return [
            (m.attrib["name"], [ET.tostring(c) for c in m.findall("./link/collision")])
            for m in root.findall("./world/model")
        ]

    assert geometry(_translate(marked)) == geometry(_translate(baseline))

    marked["boundaries"]["edges"][2]["kind"] = "unknown-boundary"
    with pytest.raises(realization.Unsupported):
        _translate(marked)


def _hallway_open_020():
    path = Path(__file__).parent / "fixtures/worlds/hallway-open/0.2.0/world.json"
    return json.loads(path.read_text())


def _hallway_open_090():
    document = _hallway_open_020()
    document["content_version"] = "0.9.0"
    document["specification"]["tag"] = "v5.8.0"
    document["specification"]["commit"] = "876f0e294edffde5d5a90bbe2204ea0c6122d821"
    document["specification"]["document_revision"] = "0.6.0"
    document["specification"]["world_contract_revision"] = "0.6.0"
    floor = next(item for item in document["geometry"] if item["name"] == "floor")
    floor["centre"][0] = 0.5
    floor["size"][0] = 7.0
    for edge in document["boundaries"]["edges"]:
        if edge["name"] == "exit":
            edge["kind"] = "finish-line"
    return document


def _hallway_open_0100():
    path = (
        Path(__file__).parent
        / "fixtures/worlds-0.4/released/hallway-open/0.3.0/world.json"
    )
    document = json.loads(path.read_text())
    document["content_version"] = "0.10.0"
    document["specification"]["tag"] = "v5.8.0"
    document["specification"]["commit"] = "876f0e294edffde5d5a90bbe2204ea0c6122d821"
    document["specification"]["document_revision"] = "0.6.0"
    document["specification"]["world_contract_revision"] = "0.6.0"
    floor = next(item for item in document["geometry"] if item["name"] == "floor")
    floor["centre"][0] = 0.5
    floor["size"][0] = 7.0
    for edge in document["boundaries"]["edges"]:
        if edge["name"] == "exit":
            edge["kind"] = "finish-line"
    return document


@pytest.mark.parametrize(
    ("builder", "expected_version", "expected_format", "expected_path", "expected_x"),
    [
        (
            _hallway_open_020,
            "0.2.0",
            "livingproof-world/0.1",
            "hallway-open-0.2.0.gazebo.json",
            3.0,
        ),
        (
            _hallway_open_090,
            "0.9.0",
            "livingproof-world/0.1",
            "hallway-open-0.9.0.gazebo.json",
            4.0,
        ),
        (
            _hallway_open_0100,
            "0.10.0",
            "livingproof-world/0.4",
            None,
            4.0,
        ),
    ],
)
def test_hallway_open_accept_controls(
    builder, expected_version, expected_format, expected_path, expected_x
):
    document = builder()
    digest = hashlib.sha256(json.dumps(document).encode()).hexdigest()
    accepted = realization.accept(
        document,
        sha256=digest,
        world_id="hallway-open",
        content_version=expected_version,
    )
    assert accepted["world_id"] == "hallway-open"
    assert accepted["world_version"] == expected_version
    assert accepted["world_format"] == expected_format
    assert accepted.get("_path") == expected_path

    root = _translate(document)
    assert _collision_extent(root, "floor", 0) == pytest.approx((-3.0, expected_x))


def test_hallway_open_090_preserves_walls_physics_and_refusals():
    old = _translate(_hallway_open_020())
    new_doc = _hallway_open_090()
    new = _translate(new_doc)

    def walls_and_places(root):
        return {
            m.attrib["name"]: ET.tostring(m)
            for m in root.findall("./world/model")
            if m.attrib["name"].startswith("wall-") or m.attrib["name"] == "places"
        }

    assert walls_and_places(new) == walls_and_places(old)
    assert {m.attrib["name"] for m in new.findall("./world/model")} == {
        m.attrib["name"] for m in old.findall("./world/model")
    }
    assert ET.tostring(new.find("./world/physics")) == ET.tostring(
        old.find("./world/physics")
    )

    as_floor_edge = copy.deepcopy(new_doc)
    for edge in as_floor_edge["boundaries"]["edges"]:
        if edge["name"] == "exit":
            edge["kind"] = "floor-edge"
    assert ET.tostring(_translate(as_floor_edge)) == ET.tostring(new)

    # Explicit 0.9.0 realization cannot be bypassed by declaring format 0.4.
    drift = copy.deepcopy(new_doc)
    drift["format"] = realization.FORMAT_04
    digest = hashlib.sha256(json.dumps(drift).encode()).hexdigest()
    with pytest.raises(realization.SpecMismatch) as exc_info:
        realization.accept(
            drift,
            sha256=digest,
            world_id="hallway-open",
            content_version="0.9.0",
        )
    assert exc_info.value.reason is None
    assert exc_info.value.expected == {
        "id": "hallway-open",
        "version": "0.9.0",
        "format": "livingproof-world/0.1",
    }
    assert exc_info.value.received == {
        "id": "hallway-open",
        "version": "0.9.0",
        "format": realization.FORMAT_04,
    }

    bad = copy.deepcopy(new_doc)
    bad["boundaries"]["edges"][1]["kind"] = "unknown-boundary"
    with pytest.raises(realization.Unsupported):
        _translate(bad)
