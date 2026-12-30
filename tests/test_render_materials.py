# SPDX-License-Identifier: Apache-2.0
"""Screencast rendering materials: translucent walls and tall doorway jambs (#407)."""

from __future__ import annotations

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from livingproof_sim_gazebo import realization

FIXTURES = Path(__file__).parent / "fixtures"
HALLWAY = FIXTURES / "worlds" / "hallway-open" / "0.2.0" / "world.json"
CORNER = FIXTURES / "worlds" / "hallway-corner" / "0.3.0" / "world.json"
DOORWAY = FIXTURES / "worlds-0.4" / "released" / "hallway-open" / "0.6.0" / "world.json"
LOW_OBSTACLES = FIXTURES / "worlds-0.4" / "obstacles.json"


def _sdf(path: Path) -> tuple[dict, ET.Element]:
    raw = path.read_bytes()
    document = json.loads(raw)
    sdf = realization.translate(
        document,
        sha256=hashlib.sha256(raw).hexdigest(),
        world_id=document["id"],
        content_version=document["content_version"],
    )
    return document, ET.fromstring(sdf)


def _visual(root: ET.Element, name: str) -> ET.Element:
    model = root.find(f".//model[@name='{name}']")
    assert model is not None, name
    visual = model.find(".//visual")
    assert visual is not None, name
    return visual


def _alpha(visual: ET.Element) -> float:
    return float(visual.find("material/diffuse").text.split()[3])


def _transparency(visual: ET.Element) -> float:
    element = visual.find("transparency")
    return 0.0 if element is None else float(element.text)


def test_hallway_and_corner_walls_are_translucent_for_ogre2():
    for path in (HALLWAY, CORNER):
        document, root = _sdf(path)
        walls = [g["name"] for g in document["geometry"] if g["role"] == "wall"]
        assert walls
        for name in walls:
            visual = _visual(root, name)
            assert _alpha(visual) == 0.45
            # OGRE2 applies the visual <transparency> (1 - alpha), not diffuse alpha.
            assert _transparency(visual) == 0.55


def test_opaque_roles_stay_opaque():
    document, root = _sdf(HALLWAY)
    for geometry in document["geometry"]:
        if geometry["role"] == "wall":
            continue
        assert _transparency(_visual(root, geometry["name"])) == 0.0


def test_tall_doorway_jambs_are_translucent_and_low_obstacles_stay_opaque():
    document, root = _sdf(DOORWAY)
    jambs = [g["name"] for g in document["geometry"] if g["role"] == "obstacle"]
    assert jambs == ["jamb-left", "jamb-right"]
    walls = [
        _visual(root, g["name"]) for g in document["geometry"] if g["role"] == "wall"
    ]
    assert walls
    for name in jambs:
        visual = _visual(root, name)
        # Jambs stay see-through, but are more visible than the walls.
        assert 0.0 < _transparency(visual) < 1.0
        assert _alpha(visual) < 1.0
        for wall in walls:
            assert _transparency(visual) < _transparency(wall)
            assert _alpha(visual) > _alpha(wall)
        assert _alpha(visual) == pytest.approx(0.65)
        assert _transparency(visual) == pytest.approx(0.35)
        for channel in ("diffuse", "ambient"):
            assert visual.find(f"material/{channel}").text.split()[:3] == [
                "0.80",
                "0.30",
                "0.45",
            ]

    document, root = _sdf(LOW_OBSTACLES)
    low = [g["name"] for g in document["geometry"] if g["role"] == "obstacle"]
    assert low
    for name in low:
        visual = _visual(root, name)
        assert _alpha(visual) == 1.0
        assert _transparency(visual) == 0.0


def test_translucency_only_changes_visuals_not_collisions():
    for path in (HALLWAY, CORNER, DOORWAY, LOW_OBSTACLES):
        document, root = _sdf(path)
        collisions = list(root.iter("collision"))
        assert collisions
        for collision in collisions:
            assert collision.find(".//transparency") is None
        # Every geometry element keeps one collision with its source box size.
        sizes = {
            tuple(float(v) for v in c.find("geometry/box/size").text.split())
            for c in collisions
        }
        for geometry in document["geometry"]:
            assert tuple(float(v) for v in geometry["size"]) in sizes
        assert copy.deepcopy(document) == json.loads(path.read_bytes())
