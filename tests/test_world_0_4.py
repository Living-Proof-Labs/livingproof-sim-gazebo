# SPDX-License-Identifier: Apache-2.0
"""livingproof-world/0.4: raised roles, pitched/stepped ramps, elevated regions, and contacts."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

import pytest

from livingproof_sim_gazebo import realization
from livingproof_sim_gazebo._robot_worker import (
    compute_collider_contacts,
    compute_sensor_values,
)
from livingproof_sim_gazebo.mjcf_to_sdf import (
    quat_from_axis_angle,
    quat_mul,
    quat_rotate,
    translate_robot,
)
from livingproof_sim_gazebo.simulator import _contacts, _start_pose

FIXTURES_04 = Path(__file__).parent / "fixtures" / "worlds-0.4"
CORNER_03 = Path(__file__).parent / "fixtures" / "worlds" / "hallway-corner" / "0.3.0"
OPEN_01 = Path(__file__).parent / "fixtures" / "worlds" / "hallway-open" / "0.1.0"
REALIZATION_03 = (
    Path(__file__).parents[1]
    / "src"
    / "livingproof_sim_gazebo"
    / "realizations"
    / "hallway-corner-0.3.0.gazebo.json"
)

VALID_NAMES = (
    "coaming-and-thresholds.json",
    "obstacles.json",
    "pitched-ramp.json",
    "ramp-decline.json",
    "stairs-and-landing.json",
    "stepped-ramp.json",
)


def _load_fixture(name: str) -> tuple[dict, str]:
    raw = (FIXTURES_04 / name).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def _write_realization(tmp_path: Path, document: dict) -> dict:
    base = json.loads(REALIZATION_03.read_text(encoding="utf-8"))
    ext = {
        **base,
        "world_id": document["id"],
        "world_version": document["content_version"],
        "world_format": document["format"],
    }
    path = tmp_path / f"{document['id']}-{document['content_version']}.gazebo.json"
    path.write_text(json.dumps(ext), encoding="utf-8")
    return ext


def _translate_04(tmp_path: Path, document: dict, digest: str) -> str:
    _write_realization(tmp_path, document)
    return realization.translate(
        document,
        sha256=digest,
        world_id=document["id"],
        content_version=document["content_version"],
        root=tmp_path,
    )


def _quat_from_rpy(
    roll: float, pitch: float, yaw: float
) -> tuple[float, float, float, float]:
    qx = quat_from_axis_angle((1.0, 0.0, 0.0), roll)
    qy = quat_from_axis_angle((0.0, 1.0, 0.0), pitch)
    qz = quat_from_axis_angle((0.0, 0.0, 1.0), yaw)
    return quat_mul(qz, quat_mul(qy, qx))


def _ref_pitched_ramp_corners(g: dict) -> list[tuple[float, float, float]]:
    axis_idx = 0 if g["axis"] == "x" else 1
    c = g["centre"]
    length, width, thickness = g["size"]
    theta = math.radians(g["pitch_deg"])
    cos, sin = math.cos(theta), math.sin(theta)
    out = []
    for su in (-1, 1):
        for sv in (-1, 1):
            for sw in (-1, 1):
                u, v, w = su * length / 2, sv * width / 2, sw * thickness / 2
                along = u * cos - w * sin
                z = c[2] + u * sin + w * cos
                p = [0.0, 0.0, z]
                p[axis_idx] = c[axis_idx] + along
                p[1 - axis_idx] = c[1 - axis_idx] + v
                out.append((p[0], p[1], p[2]))
    return out


def test_0_4_fixtures_match_provenance():
    provenance = json.loads(
        (FIXTURES_04 / "PROVENANCE.json").read_text(encoding="utf-8")
    )
    assert set(provenance["files"]) == set(VALID_NAMES)
    for name, expected in provenance["files"].items():
        _, digest = _load_fixture(name)
        assert digest == expected, name


@pytest.mark.parametrize("name", VALID_NAMES)
def test_valid_0_4_fixtures_translate_to_sdf(tmp_path: Path, name: str):
    document, digest = _load_fixture(name)
    sdf = _translate_04(tmp_path, document, digest)
    root = ET.fromstring(sdf)
    world = root.find("world")
    assert world is not None
    assert world.attrib["name"] == document["id"]
    models = {model.attrib["name"]: model for model in world.findall("model")}
    for g in document["geometry"]:
        assert g["name"] in models
        model = models[g["name"]]
        assert model.findtext("static") == "true"
        link = model.find("link")
        assert link is not None
        if realization.is_pitched_ramp(g):
            pose = [float(v) for v in model.findtext("pose", "").split()]
            assert len(pose) == 6
            assert pose[:3] == pytest.approx(g["centre"], abs=1e-12)
            size_text = link.findtext("collision/geometry/box/size", "")
            local_size = [float(v) for v in size_text.split()]
            quat = _quat_from_rpy(pose[3], pose[4], pose[5])
            hx, hy, hz = (0.5 * v for v in local_size)
            corners = sorted(
                tuple(pose[i] + off[i] for i in range(3))
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
                for off in [quat_rotate(quat, (sx * hx, sy * hy, sz * hz))]
            )
            ref = sorted(_ref_pitched_ramp_corners(g))
            for actual, expected in zip(corners, ref, strict=True):
                assert actual == pytest.approx(expected, abs=1e-12)
        elif realization.is_stepped_ramp(g):
            collisions = link.findall("collision")
            assert len(collisions) == g["steps"]
            assert [c.attrib["name"] for c in collisions] == [
                f"step-{k + 1}" for k in range(g["steps"])
            ]
            visuals = link.findall("visual")
            assert len(visuals) == g["steps"]
            ref_steps = realization.stepped_ramp_steps(g)
            for col, vis, ref_step in zip(collisions, visuals, ref_steps, strict=True):
                expected_offset = [
                    ref_step["centre"][i] - g["centre"][i] for i in range(3)
                ]
                for el in (col, vis):
                    el_pose = [float(v) for v in el.findtext("pose", "").split()]
                    assert el_pose[:3] == pytest.approx(expected_offset, abs=1e-12)
                    assert el_pose[3:] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
                    el_size = [
                        float(v) for v in el.findtext("geometry/box/size", "").split()
                    ]
                    assert el_size == pytest.approx(ref_step["size"], abs=1e-12)
        else:
            size_text = link.findtext("collision/geometry/box/size", "")
            assert [float(v) for v in size_text.split()] == pytest.approx(
                g["size"], abs=1e-12
            )


def test_stepped_ramp_x_axis_negative_uphill(tmp_path: Path):
    document, digest = _load_fixture("stepped-ramp.json")
    document = copy.deepcopy(document)
    ramp = {
        "name": "ramp-x-down",
        "type": "steps",
        "role": "ramp",
        "centre": [-1.5, 0.0, 0.15],
        "size": [1.2, 1.0, 0.3],
        "axis": "x",
        "steps": 3,
        "uphill": "-",
    }
    document["geometry"] = [g for g in document["geometry"] if g["role"] != "ramp"]
    document["geometry"].append(ramp)
    sdf = _translate_04(tmp_path, document, digest)
    world = ET.fromstring(sdf).find("world")
    assert world is not None
    model = next(m for m in world.findall("model") if m.attrib["name"] == "ramp-x-down")
    cols = model.findall("link/collision")
    assert len(cols) == 3
    # Low step (step-1) sits at +x end, high step (step-3) sits at -x end.
    xs = [float(c.findtext("pose", "").split()[0]) for c in cols]
    heights = [float(c.findtext("geometry/box/size", "").split()[2]) for c in cols]
    assert xs == pytest.approx([0.4, 0.0, -0.4], abs=1e-12)
    assert heights == pytest.approx([0.1, 0.2, 0.3], abs=1e-12)


def test_elevated_region_and_pose_markers(tmp_path: Path):
    document, digest = _load_fixture("stairs-and-landing.json")
    sdf = _translate_04(tmp_path, document, digest)
    world = ET.fromstring(sdf).find("world")
    assert world is not None
    places = next(m for m in world.findall("model") if m.attrib["name"] == "places")
    links = {link.attrib["name"]: link for link in places.findall("link")}
    for marker in ("landing--min", "landing--max"):
        pose = [float(v) for v in links[marker].findtext("pose", "").split()]
        assert pose[2] == pytest.approx(0.51)
    slab = [
        float(v) for v in links["region-visual--landing"].findtext("pose", "").split()
    ]
    assert slab[2] == pytest.approx(0.5106)
    corner_slab = [
        float(v) for v in links["region-visual--corner"].findtext("pose", "").split()
    ]
    assert corner_slab[2] == pytest.approx(0.0006)
    spawn = [float(v) for v in links["spawn-north"].findtext("pose", "").split()]
    assert spawn[2] == pytest.approx(0.51)


def test_elevated_start_pose_lifts_robot(tmp_path: Path):
    document, _ = _load_fixture("stairs-and-landing.json")
    assert _start_pose(document, "spawn-north") == (0.0, 2.5, 0.51, -90.0)
    assert _start_pose(document, "spawn-west") == (-2.5, 0.0, 0.0)
    mjcf = """<mujoco model="mini-bot">
      <compiler angle="radian"/>
      <worldbody>
        <body name="base" pos="0 0 0.25">
          <freejoint name="root"/>
          <geom name="body" type="box" size="0.1 0.1 0.05" mass="1"/>
          <body name="child" pos="0 0 0.15">
            <geom name="sensor_pod" type="sphere" size="0.04" mass="0.2"/>
          </body>
        </body>
      </worldbody>
      <keyframe>
        <key name="stand" qpos="0 0 0.35 1 0 0 0"/>
      </keyframe>
    </mujoco>"""
    path = tmp_path / "mini.xml"
    path.write_text(mjcf, encoding="utf-8")
    base_model = {
        "format": "mjcf",
        "path": str(path),
        "sha256": hashlib.sha256(mjcf.encode("utf-8")).hexdigest(),
        "base_body": "base",
        "actuators": [],
        "sensors": [],
        "control_dt_s": 0.02,
    }
    # Without keyframe: shifts MJCF base body pos z (0.25) by +0.51.
    no_key_3 = translate_robot(base_model, start_pose=(0.0, 2.5, -90.0))
    no_key_4 = translate_robot(base_model, start_pose=(0.0, 2.5, 0.51, -90.0))
    assert no_key_3.base_pose[2] == pytest.approx(0.25)
    assert no_key_4.base_pose[2] == pytest.approx(0.76)
    assert no_key_4.initial_link_states["child"]["pos"][2] == pytest.approx(0.91)
    # With keyframe: shifts keyframe z (0.35) by +0.51 on both base and child links.
    key_model = {**base_model, "keyframe": "stand"}
    key_4 = translate_robot(key_model, start_pose=(0.0, 2.5, 0.51, -90.0))
    assert key_4.base_pose[2] == pytest.approx(0.86)
    assert key_4.initial_link_states["base"]["pos"][2] == pytest.approx(0.86)
    assert key_4.initial_link_states["child"]["pos"][2] == pytest.approx(1.01)


def test_contacts_and_rangefinder_cover_0_4_roles_and_ramps():
    coaming_doc, _ = _load_fixture("coaming-and-thresholds.json")
    obs_doc, _ = _load_fixture("obstacles.json")
    ramp_doc, _ = _load_fixture("pitched-ramp.json")
    decline_doc, _ = _load_fixture("ramp-decline.json")
    steps_doc, _ = _load_fixture("stepped-ramp.json")

    # Probe touching coaming-1 and standing on floor-first (distinct from wall-*).
    coaming_hits = _contacts([-2.0, 0.0, 0.39], 0.1, coaming_doc["geometry"])
    names = {
        c["geom_a"] if c["geom_b"] == "probe" else c["geom_b"] for c in coaming_hits
    }
    assert "coaming-1" in names
    assert not any(n.startswith("wall-") for n in names)

    # Robot sphere collider on crate-1 top reports obstacle name verbatim.
    colliders = [
        {
            "name": "foot",
            "link": "base",
            "shape": "sphere",
            "params": {"radius": 0.05},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    link_states = {
        "base": {
            "pos": [-1.8, 0.4, 0.44],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    obs_hits = compute_collider_contacts(colliders, link_states, obs_doc["geometry"])
    assert obs_hits == [
        {"geom_a": "crate-1", "geom_b": "foot", "depth": pytest.approx(0.01)}
    ]

    # Pitched ramp (+y axis) contact and downward rangefinder match top plane.
    ramp = next(g for g in ramp_doc["geometry"] if g["name"] == "ramp-1")
    theta = math.radians(ramp["pitch_deg"])
    top_y = ramp["centre"][1] - 0.5 * ramp["size"][2] * math.sin(theta)
    top_z = ramp["centre"][2] + 0.5 * ramp["size"][2] * math.cos(theta)
    ramp_hits = _contacts([0.0, top_y, top_z + 0.09], 0.1, [ramp])
    assert len(ramp_hits) == 1
    assert ramp_hits[0]["geom_a"] == "probe" and ramp_hits[0]["geom_b"] == "ramp-1"
    assert ramp_hits[0]["depth"] == pytest.approx(
        0.1 - 0.09 * math.cos(theta), abs=1e-6
    )

    # Capsule collider touching pitched ramp reports ramp name and exact depth.
    cap_colliders = [
        {
            "name": "shin",
            "link": "base",
            "shape": "capsule",
            "params": {"radius": 0.05, "length": 0.1},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    cap_state = {
        "base": {
            "pos": [0.0, top_y, top_z + 0.09],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    cap_hits = compute_collider_contacts(cap_colliders, cap_state, [ramp])
    assert len(cap_hits) == 1
    assert cap_hits[0]["geom_a"] == "ramp-1" and cap_hits[0]["geom_b"] == "shin"
    assert cap_hits[0]["depth"] == pytest.approx(
        0.05 - 0.04 * math.cos(theta), abs=1e-6
    )

    # Declining ramp (-x axis): -x end is higher than +x end.
    dec = next(g for g in decline_doc["geometry"] if g["name"] == "ramp-down-1")
    dtheta = math.radians(dec["pitch_deg"])
    high_x = (
        dec["centre"][0]
        - 0.6 * math.cos(dtheta)
        - 0.5 * dec["size"][2] * math.sin(dtheta)
    )
    high_z = (
        dec["centre"][2]
        - 0.6 * math.sin(dtheta)
        + 0.5 * dec["size"][2] * math.cos(dtheta)
    )
    dec_hits = _contacts([high_x, 0.0, high_z + 0.09], 0.1, [dec])
    assert len(dec_hits) == 1
    assert dec_hits[0]["geom_b"] == "ramp-down-1"
    assert dec_hits[0]["depth"] == pytest.approx(
        0.1 - 0.09 * math.cos(dtheta), abs=1e-6
    )
    # Same z near the lower (+x) end should be clear of the ramp.
    low_x = dec["centre"][0] + 0.6 * math.cos(dtheta)
    assert _contacts([low_x, 0.0, high_z + 0.09], 0.1, [dec]) == []

    # Downward rangefinder hits pitched ramp (+y), declining ramp (-x), and stepped ramp.
    sensors = [
        {
            "name": "down",
            "type": "rangefinder",
            "link": "base",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [0.0, 1.0, 0.0, 0.0],  # flips +z to -z
            "cutoff": 5.0,
        }
    ]
    ray_state = {
        "base": {
            "pos": [0.0, top_y, top_z + 0.5],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    reading = compute_sensor_values(sensors, ray_state, (0.0, 0.0, -9.81), [ramp])
    assert reading["down"][0] == pytest.approx(0.5, abs=1e-6)

    dec_ray_state = {"base": {**ray_state["base"], "pos": [high_x, 0.0, high_z + 0.4]}}
    dec_reading = compute_sensor_values(
        sensors, dec_ray_state, (0.0, 0.0, -9.81), [dec]
    )
    assert dec_reading["down"][0] == pytest.approx(0.4, abs=1e-6)

    # Stepped ramp deduplicates riser/tread seam contact under the ramp's declared name.
    step_ramp = next(g for g in steps_doc["geometry"] if g["name"] == "ramp-steps-1")
    step_ray_state = {"base": {**ray_state["base"], "pos": [0.0, 1.85, 0.755]}}
    step_reading = compute_sensor_values(
        sensors, step_ray_state, (0.0, 0.0, -9.81), [step_ramp]
    )
    assert step_reading["down"][0] == pytest.approx(0.5, abs=1e-6)

    # [0.0, 1.7, 0.25] touches both step-2 (top 0.17, max y 1.7) and step-3 (min y 1.7, top 0.255).
    seam_hits = _contacts([0.0, 1.7, 0.25], 0.1, [step_ramp])
    assert len(seam_hits) == 1
    assert seam_hits[0]["geom_b"] == "ramp-steps-1"
    assert seam_hits[0]["depth"] == pytest.approx(0.1, abs=1e-6)


def test_0_4_mismatch_against_0_3_realization(tmp_path: Path):
    document, digest = _load_fixture("coaming-and-thresholds.json")
    # Custom root without a matching 0.4 realization remains strictly refused.
    with pytest.raises(realization.SpecMismatch):
        realization.translate(
            document,
            sha256=digest,
            world_id=document["id"],
            content_version=document["content_version"],
            root=tmp_path,
        )
    # Explicit 0.3 realization cannot be bypassed by declaring format 0.4.
    drift = copy.deepcopy(document)
    drift["id"] = "hallway-corner"
    drift["content_version"] = "0.3.0"
    with pytest.raises(realization.SpecMismatch):
        realization.translate(
            drift,
            sha256=digest,
            world_id="hallway-corner",
            content_version="0.3.0",
        )


@pytest.mark.parametrize(
    ("fixture", "edit", "needle"),
    [
        (
            "coaming-and-thresholds.json",
            lambda d: d.pop("geometry"),
            "geometry must be a non-empty list",
        ),
        (
            "coaming-and-thresholds.json",
            lambda d: d.update(geometry=[]),
            "geometry must be a non-empty list",
        ),
        (
            "coaming-and-thresholds.json",
            lambda d: d.update(geometry={}),
            "geometry must be a non-empty list",
        ),
        (
            "coaming-and-thresholds.json",
            lambda d: d["geometry"][0].update(centre=[-1.05, 0.0, float("nan")]),
            "must be a list of 3 finite numbers",
        ),
        (
            "coaming-and-thresholds.json",
            lambda d: d["geometry"].append(
                {
                    "name": "kerb-1",
                    "type": "box",
                    "role": "kerb",
                    "centre": [0.0, 0.0, 0.05],
                    "size": [0.1, 0.1, 0.1],
                }
            ),
            "role 'kerb'",
        ),
        (
            "coaming-and-thresholds.json",
            lambda d: d["geometry"][-1]["centre"].__setitem__(2, 0.2),
            "must stand on the floor",
        ),
        (
            "coaming-and-thresholds.json",
            lambda d: d["geometry"][-1].update(
                centre=[-0.6, 0.0, 1.25], size=[0.1, 1.5, 2.5]
            ),
            "must be below wall_height",
        ),
        (
            "obstacles.json",
            lambda d: d["geometry"][-1].update(extra=1),
            "field 'extra'",
        ),
        (
            "obstacles.json",
            lambda d: d["geometry"].append(copy.deepcopy(d["geometry"][-1])),
            "is duplicated",
        ),
        (
            "obstacles.json",
            lambda d: d["geometry"][-1].update(size=[1.5, 0.0, 0.06]),
            "values must be positive",
        ),
        (
            "pitched-ramp.json",
            lambda d: d["geometry"][6].update(pitch_deg=0.0),
            "pitch_deg 0.0",
        ),
        (
            "pitched-ramp.json",
            lambda d: d["geometry"][6].update(pitch_deg=1e-12),
            "pitch_deg 1e-12",
        ),
        (
            "pitched-ramp.json",
            lambda d: d["geometry"][6].update(pitch_deg=float("nan")),
            "pitch_deg nan",
        ),
        (
            "pitched-ramp.json",
            lambda d: d["geometry"][6].update(pitch_deg=50.0),
            "pitch_deg 50.0",
        ),
        (
            "pitched-ramp.json",
            lambda d: d["geometry"][6].pop("axis"),
            "axis None",
        ),
        (
            "pitched-ramp.json",
            lambda d: d["geometry"][6].pop("pitch_deg"),
            "pitch_deg None",
        ),
        (
            "pitched-ramp.json",
            lambda d: d["geometry"][6].update(axis="z"),
            "axis 'z'",
        ),
        (
            "pitched-ramp.json",
            lambda d: d["geometry"][6].update(type="wedge"),
            "type 'wedge'",
        ),
        (
            "stepped-ramp.json",
            lambda d: d["geometry"][6].update(steps=1),
            "steps 1",
        ),
        (
            "stepped-ramp.json",
            lambda d: d["geometry"][6].update(steps=2.0),
            "steps 2.0",
        ),
        (
            "stepped-ramp.json",
            lambda d: d["geometry"][6].update(steps=True),
            "steps True",
        ),
        (
            "stepped-ramp.json",
            lambda d: d["geometry"][6].pop("uphill"),
            "uphill None",
        ),
        (
            "stepped-ramp.json",
            lambda d: d["geometry"][6].update(uphill="north"),
            "uphill 'north'",
        ),
        (
            "stairs-and-landing.json",
            lambda d: d["places"][-1].update(z=-0.1),
            "z must be >= 0",
        ),
        (
            "stairs-and-landing.json",
            lambda d: d["places"][-1].update(z=float("inf")),
            "z inf",
        ),
        (
            "stairs-and-landing.json",
            lambda d: d["places"][-1].update(z=5.0),
            "z 5.0",
        ),
        (
            "stairs-and-landing.json",
            lambda d: d["places"][-1].update(z=True),
            "z True",
        ),
        (
            "stairs-and-landing.json",
            lambda d: d["places"][-1].update(x=[0.75, -0.75]),
            "strictly increasing",
        ),
        (
            "stairs-and-landing.json",
            lambda d: d["places"][-1].pop("y"),
            "list of 2 finite numbers",
        ),
        (
            "stairs-and-landing.json",
            lambda d: next(p for p in d["places"] if p["name"] == "spawn-north").update(
                position=[0.0, 2.5, -0.2]
            ),
            "position z must be >= 0",
        ),
        (
            "stairs-and-landing.json",
            lambda d: next(p for p in d["places"] if p["name"] == "spawn-north").update(
                yaw_deg=float("nan")
            ),
            "yaw_deg nan",
        ),
        (
            "stairs-and-landing.json",
            lambda d: d["places"].append(copy.deepcopy(d["places"][-1])),
            "is duplicated",
        ),
        (
            "stairs-and-landing.json",
            lambda d: d["places"].append("bad"),
            "place item must be an object",
        ),
        (
            "stairs-and-landing.json",
            lambda d: d.pop("traversals"),
            "traversals must be a non-empty list",
        ),
        (
            "stairs-and-landing.json",
            lambda d: d.update(places="bad"),
            "places must be a list",
        ),
        (
            "stairs-and-landing.json",
            lambda d: next(p for p in d["places"] if p["name"] == "spawn-north").update(
                position=[0.0, 2.5, 2.5]
            ),
            "must be below wall_height",
        ),
        (
            "stairs-and-landing.json",
            lambda d: next(p for p in d["places"] if p["name"] == "end-west")["points"][
                0
            ].__setitem__(2, -0.05),
            "points[0] z must be >= 0",
        ),
        (
            "stairs-and-landing.json",
            lambda d: next(p for p in d["places"] if p["name"] == "end-west")["points"][
                1
            ].__setitem__(2, 2.5),
            "must be below wall_height",
        ),
        (
            "stairs-and-landing.json",
            lambda d: next(p for p in d["places"] if p["name"] == "end-west")[
                "reference"
            ].__setitem__(2, -0.01),
            "reference z must be >= 0",
        ),
        (
            "stairs-and-landing.json",
            lambda d: next(p for p in d["places"] if p["name"] == "end-west")[
                "reference"
            ].__setitem__(2, 2.5),
            "must be below wall_height",
        ),
        (
            "stairs-and-landing.json",
            lambda d: next(p for p in d["places"] if p["name"] == "route-forward")[
                "points"
            ][1].__setitem__(2, -0.05),
            "points[1] z must be >= 0",
        ),
        (
            "stairs-and-landing.json",
            lambda d: next(p for p in d["places"] if p["name"] == "route-forward")[
                "points"
            ][1].__setitem__(2, 2.5),
            "must be below wall_height",
        ),
    ],
)
def test_invalid_0_4_specs_raise_unsupported(
    tmp_path: Path, fixture: str, edit, needle: str
):
    document, digest = _load_fixture(fixture)
    document = copy.deepcopy(document)
    edit(document)
    with pytest.raises(realization.Unsupported) as raised:
        _translate_04(tmp_path, document, digest)
    assert needle in raised.value.feature


def test_0_4_roles_and_region_z_remain_unsupported_on_0_1_and_0_3():
    raw_03 = (CORNER_03 / "world.json").read_bytes()
    doc_03 = json.loads(raw_03)
    digest_03 = hashlib.sha256(raw_03).hexdigest()
    bad_role = copy.deepcopy(doc_03)
    bad_role["geometry"].append(
        {
            "name": "crate-1",
            "type": "box",
            "role": "obstacle",
            "centre": [-1.8, 0.4, 0.2],
            "size": [0.4, 0.4, 0.4],
        }
    )
    with pytest.raises(realization.Unsupported) as raised_role:
        realization.translate(
            bad_role,
            sha256=digest_03,
            world_id=bad_role["id"],
            content_version=bad_role["content_version"],
        )
    assert "role 'obstacle'" in raised_role.value.feature

    bad_region = copy.deepcopy(doc_03)
    next(p for p in bad_region["places"] if p["type"] == "region")["z"] = 0.2
    with pytest.raises(realization.Unsupported) as raised_z:
        realization.translate(
            bad_region,
            sha256=digest_03,
            world_id=bad_region["id"],
            content_version=bad_region["content_version"],
        )
    assert "field 'z'" in raised_z.value.feature

    raw_01 = (OPEN_01 / "world.json").read_bytes()
    doc_01 = json.loads(raw_01)
    digest_01 = hashlib.sha256(raw_01).hexdigest()
    doc_01["geometry"].append(
        {
            "name": "coaming-1",
            "type": "box",
            "role": "coaming",
            "centre": [0.0, 0.0, 0.15],
            "size": [0.1, 1.0, 0.3],
        }
    )
    with pytest.raises(realization.Unsupported):
        realization.translate(
            doc_01,
            sha256=digest_01,
            world_id=doc_01["id"],
            content_version=doc_01["content_version"],
        )


def _assert_quat_matches(
    actual: list[float], expected: tuple[float, float, float, float]
):
    dot = sum(a * b for a, b in zip(actual, expected, strict=True))
    sign = 1.0 if dot >= 0.0 else -1.0
    assert [sign * a for a in actual] == pytest.approx(list(expected), abs=1e-4)


@pytest.mark.parametrize("name", VALID_NAMES)
def test_0_4_fixtures_pass_gz_sdf_and_read_back_in_gazebo(tmp_path: Path, name: str):
    import shutil

    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    if shutil.which("gz") is None:
        pytest.skip("Gazebo CLI is not installed in this environment")
    document, _digest = _load_fixture(name)
    ext = _write_realization(tmp_path, document)
    sdf = realization.to_sdf(document, ext)
    sdf_path = tmp_path / f"{document['id']}.sdf"
    sdf_path.write_text(sdf, encoding="utf-8")
    checked = realization.sdf_check(sdf_path)
    assert checked["status"] == "PASS", checked

    models = [g["name"] for g in document["geometry"]]
    markers = [m for m, _, _ in realization.place_points(document)]
    read = realization._worker(
        sdf,
        {"models": models, "markers": markers, "dt": ext["physics"]["max_step_size"]},
    )
    for g in document["geometry"]:
        if realization.is_pitched_ramp(g):
            _, _, expected_quat = realization.pitched_ramp_box(g)
            assert read["rotation_deg"][g["name"]] == pytest.approx(
                abs(g["pitch_deg"]), abs=1e-3
            )
            _assert_quat_matches(read["rotation_quat"][g["name"]], expected_quat)
            corners = _ref_pitched_ramp_corners(g)
            expected_min = [min(c[i] for c in corners) for i in range(3)]
            expected_max = [max(c[i] for c in corners) for i in range(3)]
            assert read["boxes"][g["name"]]["min"] == pytest.approx(
                expected_min, abs=1e-3
            )
            assert read["boxes"][g["name"]]["max"] == pytest.approx(
                expected_max, abs=1e-3
            )
        else:
            assert read["rotation_deg"][g["name"]] == pytest.approx(0.0, abs=1e-3)
            _assert_quat_matches(read["rotation_quat"][g["name"]], (1.0, 0.0, 0.0, 0.0))
            expected_min = [g["centre"][i] - 0.5 * g["size"][i] for i in range(3)]
            expected_max = [g["centre"][i] + 0.5 * g["size"][i] for i in range(3)]
            assert read["boxes"][g["name"]]["min"] == pytest.approx(
                expected_min, abs=1e-3
            )
            assert read["boxes"][g["name"]]["max"] == pytest.approx(
                expected_max, abs=1e-3
            )
    for marker, xyz, yaw in realization.place_points(document):
        assert read["places"][marker]["xyz"] == pytest.approx(xyz, abs=1e-3)
        if yaw is not None:
            assert read["places"][marker]["yaw_deg"] == pytest.approx(yaw, abs=1e-2)


def test_0_4_probe_contacts_and_steps_in_gazebo(tmp_path: Path, monkeypatch):
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    from livingproof_sim_gazebo.simulator import GazeboSimulator

    ramp_doc, _ = _load_fixture("pitched-ramp.json")
    ramp = next(g for g in ramp_doc["geometry"] if g["name"] == "ramp-1")
    theta = math.radians(ramp["pitch_deg"])
    ramp_top_y = ramp["centre"][1] - 0.5 * ramp["size"][2] * math.sin(theta)
    ramp_top_z = ramp["centre"][2] + 0.5 * ramp["size"][2] * math.cos(theta)
    decline_doc, _ = _load_fixture("ramp-decline.json")
    decline = next(g for g in decline_doc["geometry"] if g["name"] == "ramp-down-1")
    decline_theta = math.radians(decline["pitch_deg"])
    decline_top_x = decline["centre"][0] - 0.5 * decline["size"][2] * math.sin(
        decline_theta
    )
    decline_top_z = decline["centre"][2] + 0.5 * decline["size"][2] * math.cos(
        decline_theta
    )
    cases = [
        ("coaming-and-thresholds.json", [-2.0, 0.0, 0.3], "coaming-1"),
        ("coaming-and-thresholds.json", [-1.2, 0.0, 0.05], "threshold-1"),
        ("obstacles.json", [-1.8, 0.4, 0.4], "crate-1"),
        ("stairs-and-landing.json", [0.0, 2.38, 0.51], "landing-1"),
        ("pitched-ramp.json", [0.0, ramp_top_y, ramp_top_z], "ramp-1"),
        ("ramp-decline.json", [decline_top_x, 0.0, decline_top_z], "ramp-down-1"),
        ("stepped-ramp.json", [0.0, 1.85, 0.255], "ramp-steps-1"),
    ]
    orig_accept = realization.accept

    def accept_from_tmp(document, *, sha256, world_id, content_version, root=tmp_path):
        return orig_accept(
            document,
            sha256=sha256,
            world_id=world_id,
            content_version=content_version,
            root=tmp_path,
        )

    monkeypatch.setattr(realization, "accept", accept_from_tmp)
    for fixture_name, start_xyz, expected_geom in cases:
        document, _ = _load_fixture(fixture_name)
        document = copy.deepcopy(document)
        document["places"].append(
            {
                "name": "spawn-centre",
                "type": "pose",
                "position": start_xyz,
                "yaw_deg": 0.0,
            }
        )
        raw = json.dumps(document).encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()
        _write_realization(tmp_path, document)
        sim = GazeboSimulator()
        sim.setup(
            {
                "trial": "probe",
                "world": {"spec": document, "sha256": digest},
                "robot": None,
            }
        )
        observations = sim.run({"name": "probe", "steps": 5})
        sim.stop()
        assert len(observations) == 6
        assert observations[-1].values["base_pose"]["position"][2] >= (
            start_xyz[2] + 0.08
        )
        contact_names = {
            c["geom_a"] if c["geom_b"] == "probe" else c["geom_b"]
            for obs in observations[1:]
            for c in obs.values["contacts"]
        }
        assert expected_geom in contact_names, (fixture_name, contact_names)
        assert not any(n.startswith(f"{expected_geom}-step-") for n in contact_names)


def test_segment_box_distance_exact_against_sampling():
    import random

    rng = random.Random(220)
    ramp_doc, _ = _load_fixture("pitched-ramp.json")
    ramp = next(g for g in ramp_doc["geometry"] if g["name"] == "ramp-1")
    ramp_prim = realization.geometry_primitives([ramp])[0]
    box_prim = realization.geometry_primitives(
        [
            {
                "name": "thin-threshold",
                "type": "box",
                "role": "threshold",
                "centre": [0.0, 0.0, 0.02],
                "size": [0.02, 1.0, 0.04],
            }
        ]
    )[0]

    # Degenerate zero-length segment matches point_box_distance.
    pt = (0.3, -0.2, 0.5)
    assert realization.segment_box_distance(pt, pt, ramp_prim) == pytest.approx(
        realization.point_box_distance(pt, ramp_prim), abs=1e-12
    )
    # Segment cutting cleanly through a thin threshold between endpoints gives 0.0.
    assert realization.segment_box_distance(
        (-0.5, 0.0, 0.02), (0.5, 0.0, 0.02), box_prim
    ) == pytest.approx(0.0, abs=1e-12)
    # Random sweep against dense sampling on oriented box.
    for _ in range(40):
        p0 = tuple(rng.uniform(-1.5, 1.5) for _ in range(3))
        p1 = tuple(rng.uniform(-1.5, 1.5) for _ in range(3))
        exact = realization.segment_box_distance(p0, p1, ramp_prim)
        sampled = min(
            realization.point_box_distance(
                tuple(p0[i] + (k / 200) * (p1[i] - p0[i]) for i in range(3)),
                ramp_prim,
            )
            for k in range(201)
        )
        assert exact <= sampled + 1e-12
        assert sampled - exact <= 0.03


def test_exact_collider_contacts_catch_thin_thresholds_and_edge_crossings():
    thin = [
        {
            "name": "threshold-thin",
            "type": "box",
            "role": "threshold",
            "centre": [0.0, 0.0, 0.02],
            "size": [0.01, 1.0, 0.04],
        }
    ]
    st_horizontal = {
        "base": {
            "pos": [0.0, 0.0, 0.02],
            "quat": _quat_from_rpy(0.0, math.pi / 2.0, 0.0),  # z-axis -> +x
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    # Shift along x by 0.25 so the thin threshold sits halfway between centre (0.25) and -axis (-0.25).
    st_straddle = {
        "base": {
            **st_horizontal["base"],
            "pos": [0.25, 0.0, 0.02],
        }
    }
    cap = [
        {
            "name": "leg",
            "link": "base",
            "shape": "capsule",
            "params": {"radius": 0.03, "length": 1.0},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    cap_hits = compute_collider_contacts(cap, st_straddle, thin)
    # Capsule (r=0.03, z in [-0.01, 0.05]) encloses threshold-thin (z in [0.0, 0.04]):
    # true minimum translation depth along +/-z is 0.02 + 0.03 = 0.05 m, matching cylinder.
    assert cap_hits == [
        {"geom_a": "leg", "geom_b": "threshold-thin", "depth": pytest.approx(0.05)}
    ]

    cyl = [{**cap[0], "name": "roller", "shape": "cylinder"}]
    cyl_hits = compute_collider_contacts(cyl, st_straddle, thin)
    # Roller (r=0.03, z in [-0.01, 0.05]) encloses threshold-thin (z in [0.0, 0.04]):
    # true minimum translation depth along +/-z is 0.02 + 0.03 = 0.05 m.
    assert cyl_hits == [
        {"geom_a": "roller", "geom_b": "threshold-thin", "depth": pytest.approx(0.05)}
    ]

    # Upright cylinder endcap sits 0.003 m below floor vs 0.01 m above capsule cap range.
    floor = [
        {
            "name": "floor",
            "type": "box",
            "role": "floor",
            "centre": [0.0, 0.0, -0.05],
            "size": [4.0, 4.0, 0.1],
        }
    ]
    upright_cyl = [
        {
            "name": "foot-cyl",
            "link": "base",
            "shape": "cylinder",
            "params": {"radius": 0.05, "length": 0.2},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    upright_hit = compute_collider_contacts(
        upright_cyl,
        {
            "base": {
                **st_horizontal["base"],
                "pos": [0.0, 0.0, 0.097],
                "quat": [1.0, 0.0, 0.0, 0.0],
            }
        },
        floor,
    )
    assert upright_hit == [
        {"geom_a": "floor", "geom_b": "foot-cyl", "depth": pytest.approx(0.003)}
    ]
    # Point at rim radius 0.04 and z=0.005 above flat top cap is inside a sphere cap
    # (sqrt(0.04^2 + 0.005^2) = 0.0403 < 0.05) but strictly outside the flat cylinder.
    small_box = [
        {
            "name": "above-cap",
            "type": "box",
            "role": "obstacle",
            "centre": [0.04, 0.0, 0.205],
            "size": [0.002, 0.002, 0.002],
        }
    ]
    assert (
        compute_collider_contacts(
            upright_cyl,
            {
                "base": {
                    **st_horizontal["base"],
                    "pos": [0.0, 0.0, 0.1],
                    "quat": [1.0, 0.0, 0.0, 0.0],
                }
            },
            small_box,
        )
        == []
    )

    # Box collider straddling a thin threshold strictly between corners and centre.
    box_col = [
        {
            "name": "chassis",
            "link": "base",
            "shape": "box",
            "params": {"size": [1.0, 0.4, 0.4]},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    box_hits = compute_collider_contacts(
        box_col,
        {
            "base": {
                **st_horizontal["base"],
                "pos": [0.25, 0.0, 0.02],
                "quat": [1.0, 0.0, 0.0, 0.0],
            }
        },
        thin,
    )
    assert len(box_hits) == 1
    assert box_hits[0]["geom_a"] == "chassis"
    assert box_hits[0]["geom_b"] == "threshold-thin"
    assert box_hits[0]["depth"] == pytest.approx(0.22, abs=1e-6)

    # True skew edge-vs-edge SAT pair: all 6 face axes overlap (asserted below)
    # while the cross product of the two long axes separates or sets exact depth.
    from livingproof_sim_gazebo._robot_worker import (
        _cylinder_box_contact_depth,
        _obb_box_contact_depth,
    )

    skew_box = {
        "name": "skew",
        "centre": [0.0, 0.0, 0.0],
        "size": [1.0, 1.0, 0.2],
        "quat": _quat_from_rpy(0.0, 0.0, math.pi / 4.0),
    }
    ha = (0.5, 0.5, 0.1)
    qa = _quat_from_rpy(math.pi / 4.0, 0.0, 0.0)
    edge_box_b = {
        "name": "edge-b",
        "centre": [0.0, 0.0, 0.0],
        "size": [2.0, 0.2, 0.2],
        "quat": _quat_from_rpy(0.0, math.radians(35.0), math.radians(40.0)),
    }
    qa_skew = _quat_from_rpy(math.radians(30.0), 0.0, math.radians(-35.0))
    axes_a = [
        quat_rotate(qa_skew, e)
        for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    axes_b = [
        quat_rotate(edge_box_b["quat"], e)
        for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    ]
    ua, ub = axes_a[0], axes_b[0]
    cross = (
        ua[1] * ub[2] - ua[2] * ub[1],
        ua[2] * ub[0] - ua[0] * ub[2],
        ua[0] * ub[1] - ua[1] * ub[0],
    )
    cnorm = math.sqrt(sum(c * c for c in cross))
    cunit = tuple(c / cnorm for c in cross)
    ext_a = sum(
        0.1 * abs(sum(axes_a[k][i] * cunit[i] for i in range(3))) for k in (1, 2)
    )
    ext_b = sum(
        0.1 * abs(sum(axes_b[k][i] * cunit[i] for i in range(3))) for k in (1, 2)
    )
    sep_shift = ext_a + ext_b + 0.01
    hit_shift = ext_a + ext_b - 0.01
    sep_pos = tuple(sep_shift * c for c in cunit)
    # Confirm all 6 face normals still overlap at the separating position.
    ha_skew = (1.0, 0.1, 0.1)
    for ax in axes_a + axes_b:
        ra = sum(
            ha_skew[k] * abs(sum(axes_a[k][i] * ax[i] for i in range(3)))
            for k in range(3)
        )
        rb = sum(
            ha_skew[k] * abs(sum(axes_b[k][i] * ax[i] for i in range(3)))
            for k in range(3)
        )
        assert abs(sum(sep_pos[i] * ax[i] for i in range(3))) - (ra + rb) < -0.1
    assert _obb_box_contact_depth(sep_pos, ha_skew, qa_skew, edge_box_b) is None
    skew_depth = _obb_box_contact_depth(
        tuple(hit_shift * c for c in cunit), ha_skew, qa_skew, edge_box_b
    )
    assert skew_depth == pytest.approx(0.01, abs=1e-6)

    # Clearly separated rotated box vs pitched ramp returns no contact.
    ramp_doc, _ = _load_fixture("pitched-ramp.json")
    ramp = next(g for g in ramp_doc["geometry"] if g["name"] == "ramp-1")
    assert (
        compute_collider_contacts(
            box_col,
            {
                "base": {
                    **st_horizontal["base"],
                    "pos": [0.0, 0.0, 1.5],
                    "quat": [1.0, 0.0, 0.0, 0.0],
                }
            },
            [ramp],
        )
        == []
    )
    # Keep unused variables exercised via helper sanity check (containment in OBB).
    assert _obb_box_contact_depth((0.0, 0.0, 0.0), ha, qa, skew_box) is not None

    # Tilted cylinder resting on flat floor with exact 0.001 m vertical penetration.
    big_floor = {
        "name": "big-floor",
        "centre": [0.0, 0.0, -0.5],
        "size": [10.0, 10.0, 1.0],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    for deg in (1.0, 5.0, 15.0, 45.0):
        rad = math.radians(deg)
        half_z = 0.05 * math.sin(rad) + 0.2 * math.cos(rad)
        d = _cylinder_box_contact_depth(
            (0.0, 0.0, half_z - 0.001),
            0.05,
            0.2,
            _quat_from_rpy(0.0, rad, 0.0),
            big_floor,
        )
        assert d == pytest.approx(0.001, abs=1e-6), deg

    # Upright cylinder touching pitched ramp with exact 0.001 m normal penetration.
    for deg in (4.763641690726177, 15.0, 30.0, 45.0):
        rad = math.radians(deg)
        normal = (-math.sin(rad), 0.0, math.cos(rad))
        rq = _quat_from_rpy(0.0, -rad, 0.0)
        ramp_box = {
            "name": "slope",
            "centre": [0.0, 0.0, -0.5 * math.cos(rad)],
            "size": [10.0, 10.0, 1.0],
            "quat": rq,
        }
        cyl_ext = 0.1 * abs(normal[0]) + 0.2 * abs(normal[2])
        # Centre offset along ramp normal from ramp centre by (0.5 + cyl_ext - 0.001).
        cpos = tuple(
            ramp_box["centre"][i] + (0.5 + cyl_ext - 0.001) * normal[i]
            for i in range(3)
        )
        d = _cylinder_box_contact_depth(cpos, 0.1, 0.2, (1.0, 0.0, 0.0, 0.0), ramp_box)
        assert d == pytest.approx(0.001, abs=1e-6), deg

    # Cylinder containment inside larger boxes matches true minimum translation depth.
    for bsize, expected_depth in (
        ([2.0, 2.0, 2.0], 1.1),
        ([0.4, 0.4, 2.0], 0.3),
        ([0.25, 0.25, 0.45], 0.225),
    ):
        d = _cylinder_box_contact_depth(
            (0.0, 0.0, 0.0),
            0.1,
            0.2,
            (1.0, 0.0, 0.0, 0.0),
            {"centre": [0.0, 0.0, 0.0], "size": bsize, "quat": (1.0, 0.0, 0.0, 0.0)},
        )
        assert d == pytest.approx(expected_depth, abs=1e-6)

    # Small box completely inside cylinder around its axis.
    small_inside = {
        "centre": [0.0, 0.0, 0.0],
        "size": [0.04, 0.04, 0.04],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 0.1, 0.2, (1.0, 0.0, 0.0, 0.0), small_inside
    ) == pytest.approx(0.12, abs=1e-6)

    # Degenerate zero-length cylinder (flat disk).
    disk_floor = {
        "centre": [0.0, 0.0, -0.5],
        "size": [2.0, 2.0, 1.0],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 0.1, 0.0, (1.0, 0.0, 0.0, 0.0), disk_floor
    ) == pytest.approx(0.0, abs=1e-6)
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, -0.01), 0.1, 0.0, (1.0, 0.0, 0.0, 0.0), disk_floor
    ) == pytest.approx(0.01, abs=1e-6)
    assert (
        _cylinder_box_contact_depth(
            (0.0, 0.0, 0.5e-6), 0.1, 0.0, (1.0, 0.0, 0.0, 0.0), disk_floor
        )
        == 0.0
    )
    assert (
        _cylinder_box_contact_depth(
            (0.0, 0.0, 2e-6), 0.1, 0.0, (1.0, 0.0, 0.0, 0.0), disk_floor
        )
        is None
    )

    # Rotated 45 deg corner penetrating cylinder curved barrel radially by 0.005 m.
    corner_box = {
        "centre": [0.095 + 0.1 * math.sqrt(2.0), 0.0, 0.0],
        "size": [0.2, 0.2, 0.1],
        "quat": _quat_from_rpy(0.0, 0.0, math.pi / 4.0),
    }
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 0.1, 0.2, (1.0, 0.0, 0.0, 0.0), corner_box
    ) == pytest.approx(0.005, abs=1e-6)


def test_place_z_problem_boundaries():
    assert realization._place_z_problem(0.0, "p", 2.5) is None
    assert realization._place_z_problem(2.5 - 1e-6, "p", 2.5) is None
    assert realization._place_z_problem(-1e-10, "p", 2.5) == "p z must be >= 0"
    assert "must be below wall_height" in (
        realization._place_z_problem(2.5 - 1e-10, "p", 2.5) or ""
    )


def test_0_3_non_list_places_raises_unsupported():
    raw_03 = (CORNER_03 / "world.json").read_bytes()
    doc_03 = json.loads(raw_03)
    digest_03 = hashlib.sha256(raw_03).hexdigest()
    doc_03["places"] = "not-a-list"
    with pytest.raises(realization.Unsupported) as raised:
        realization.translate(
            doc_03,
            sha256=digest_03,
            world_id=doc_03["id"],
            content_version=doc_03["content_version"],
        )
    assert "places must be a list" in raised.value.feature


def test_probe_start_uses_surface_normal_on_pitched_ramp():
    ext = {"probe": {"radius": 0.1}}
    ramp_45 = {
        "name": "steep",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.5],
        "size": [1.0, 1.0, 0.1],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    theta = math.radians(45.0)
    top_pt = [
        -0.05 * math.sin(theta),
        0.0,
        0.5 + 0.05 * math.cos(theta),
    ]
    world_on_ramp = {
        "geometry": [ramp_45],
        "places": [
            {"name": "spawn-centre", "type": "pose", "position": top_pt, "yaw_deg": 0.0}
        ],
    }
    start = realization.probe_start(world_on_ramp, ext)
    prim = realization.geometry_primitives([ramp_45])[0]
    assert start == pytest.approx(
        [
            top_pt[0] - 0.1 * math.sin(theta),
            top_pt[1],
            top_pt[2] + 0.1 * math.cos(theta),
        ],
        abs=1e-12,
    )
    assert realization.point_box_distance(start, prim) == pytest.approx(0.1, abs=1e-12)

    # Negative pitch on both x and y axes tilts normal toward +x / +y respectively.
    neg_x = {**ramp_45, "name": "neg-x", "pitch_deg": -20.0}
    tx = math.radians(-20.0)
    nx_top = [-0.05 * math.sin(tx), 0.0, 0.5 + 0.05 * math.cos(tx)]
    nx_start = realization.probe_start(
        {
            "geometry": [neg_x],
            "places": [
                {
                    "name": "spawn-centre",
                    "type": "pose",
                    "position": nx_top,
                    "yaw_deg": 0.0,
                }
            ],
        },
        ext,
    )
    assert nx_start[0] > nx_top[0]
    assert realization.point_box_distance(
        nx_start, realization.geometry_primitives([neg_x])[0]
    ) == pytest.approx(0.1, abs=1e-12)

    neg_y = {**ramp_45, "name": "neg-y", "axis": "y", "pitch_deg": -20.0}
    ny_top = [0.0, -0.05 * math.sin(tx), 0.5 + 0.05 * math.cos(tx)]
    ny_start = realization.probe_start(
        {
            "geometry": [neg_y],
            "places": [
                {
                    "name": "spawn-centre",
                    "type": "pose",
                    "position": ny_top,
                    "yaw_deg": 0.0,
                }
            ],
        },
        ext,
    )
    assert ny_start[1] > ny_top[1]
    assert realization.point_box_distance(
        ny_start, realization.geometry_primitives([neg_y])[0]
    ) == pytest.approx(0.1, abs=1e-12)

    # Point on pitched-ramp.json ramp-1 top plane sits tangent at exact radius 0.1.
    ramp_doc, _ = _load_fixture("pitched-ramp.json")
    ramp = next(g for g in ramp_doc["geometry"] if g["name"] == "ramp-1")
    rtheta = math.radians(ramp["pitch_deg"])
    rtop = [
        0.0,
        ramp["centre"][1] - 0.5 * ramp["size"][2] * math.sin(rtheta),
        ramp["centre"][2] + 0.5 * ramp["size"][2] * math.cos(rtheta),
    ]
    doc_ramp = copy.deepcopy(ramp_doc)
    doc_ramp["places"].append(
        {"name": "spawn-centre", "type": "pose", "position": rtop, "yaw_deg": 0.0}
    )
    rstart = realization.probe_start(doc_ramp, ext)
    assert realization.point_box_distance(
        rstart, realization.geometry_primitives([ramp])[0]
    ) == pytest.approx(0.1, abs=1e-12)

    # Point below a pitched ramp stays purely vertical (no spurious normal shift).
    world_below = {
        "geometry": [ramp_45],
        "places": [
            {
                "name": "spawn-centre",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
            }
        ],
    }
    assert realization.probe_start(world_below, ext) == pytest.approx([0.0, 0.0, 0.1])

    # Flat-floor / pitched-ramp foot junction lifts vertically instead of sinking into floor.
    low_edge_ramp = {
        "name": "steep-foot",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.5 * math.sin(theta) - 0.05 * math.cos(theta)],
        "size": [1.0, 1.0, 0.1],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    foot_pt = [-0.5 * math.cos(theta) - 0.05 * math.sin(theta), 0.0, 0.0]
    floor_geom = {
        "name": "floor",
        "type": "box",
        "role": "floor",
        "centre": [0.0, 0.0, -0.05],
        "size": [4.0, 4.0, 0.1],
    }
    junction_start = realization.probe_start(
        {
            "geometry": [floor_geom, low_edge_ramp],
            "places": [
                {
                    "name": "spawn-centre",
                    "type": "pose",
                    "position": foot_pt,
                    "yaw_deg": 0.0,
                }
            ],
        },
        ext,
    )
    assert junction_start == pytest.approx([foot_pt[0], foot_pt[1], 0.1], abs=1e-12)

    # Adjacent pitched ramps meeting at a crest choose +z (greatest clearance over both faces).
    ramp_left = {
        "name": "ramp-left",
        "type": "box",
        "role": "ramp",
        "centre": [-0.5 * math.cos(theta) + 0.05 * math.sin(theta), 0.0, 0.5],
        "size": [1.0, 1.0, 0.1],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    ramp_right = {
        "name": "ramp-right",
        "type": "box",
        "role": "ramp",
        "centre": [0.5 * math.cos(theta) - 0.05 * math.sin(theta), 0.0, 0.5],
        "size": [1.0, 1.0, 0.1],
        "axis": "x",
        "pitch_deg": -45.0,
    }
    crest = [0.0, 0.0, 0.5 + 0.5 * math.sin(theta) + 0.05 * math.cos(theta)]
    crest_start = realization.probe_start(
        {
            "geometry": [ramp_left, ramp_right],
            "places": [
                {
                    "name": "spawn-centre",
                    "type": "pose",
                    "position": crest,
                    "yaw_deg": 0.0,
                }
            ],
        },
        ext,
    )
    assert crest_start == pytest.approx([crest[0], crest[1], crest[2] + 0.1], abs=1e-12)


def test_world_worker_read_back_guards_missing_place_pose_and_include_probe(
    monkeypatch,
):
    import types

    class _Vec:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Quat:
        def w(self):
            return 1.0

        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.0

    class _Pose:
        def __init__(self, xyz):
            self._xyz = xyz

        def pos(self):
            return _Vec(*self._xyz)

        def rot(self):
            return _Quat()

    class _Box:
        def min(self):
            return _Vec(-0.5, -0.5, -0.5)

        def max(self):
            return _Vec(0.5, 0.5, 0.5)

    no_pose = object()

    class _Link:
        def __init__(self, info):
            self._info = info

        def axis_aligned_box(self, _ecm):
            return _Box()

        def world_pose(self, _ecm):
            return None if self._info is no_pose else self._info

    class _Model:
        def __init__(self, links):
            self._links = links

        def link_by_name(self, _ecm, name):
            return self._links[name]

    class _World:
        def __init__(self, models):
            self._models = models

        def model_by_name(self, _ecm, name):
            return self._models.get(name)

        def gravity(self, _ecm):
            return _Vec(0.0, 0.0, -9.81)

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = object
    gz_sim.Link = _Link
    gz_sim.Model = _Model
    gz_sim.TestFixture = object
    gz_sim.World = _World
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = object
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)
    prev_worker = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    try:
        import livingproof_sim_gazebo._world_worker as worker

        missing_pose_world = _World(
            {
                "floor": {"link": _Pose((0.0, 0.0, 0.0))},
                "places": {"spawn-west": no_pose},
            }
        )
        assert (
            worker.read_back(missing_pose_world, None, ["floor"], ["spawn-west"])
            is None
        )

        complete_world = _World(
            {
                "floor": {"link": _Pose((0.0, 0.0, 0.0))},
                "places": {"spawn-west": _Pose((1.0, 2.0, 0.0))},
                "probe": {"ball": _Pose((1.0, 2.0, 0.1))},
            }
        )
        without_probe = worker.read_back(
            complete_world, None, ["floor"], ["spawn-west"], include_probe=False
        )
        assert without_probe is not None and "probe" not in without_probe
        with_probe = worker.read_back(
            complete_world, None, ["floor"], ["spawn-west"], include_probe=True
        )
        assert with_probe is not None and with_probe["probe"] == [1.0, 2.0, 0.1]
    finally:
        if prev_worker is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev_worker


def test_simulator_install_validates_spec_and_extension_before_use(
    monkeypatch, tmp_path: Path
):
    """Malformed specs/extensions raise Unsupported before _start_pose/probe_start."""
    from livingproof_sim_gazebo.simulator import GazeboSimulator

    valid, digest = _load_fixture("pitched-ramp.json")
    base_ext = _write_realization(tmp_path, valid)
    monkeypatch.setattr(
        realization,
        "accept",
        lambda *_args, **_kwargs: copy.deepcopy(base_ext),
    )

    bad_start_spec = copy.deepcopy(valid)
    for place in bad_start_spec["places"]:
        if place.get("name") == "spawn-west":
            place["position"] = [0.0, 0.0, "bad"]
    sim = GazeboSimulator()
    with pytest.raises(realization.Unsupported) as exc:
        sim._install(
            (bad_start_spec, valid["id"], valid["content_version"], digest),
            None,
            "spawn-west",
        )
    assert "spawn-west" in exc.value.feature

    bad_ramp_spec = copy.deepcopy(valid)
    bad_ramp_spec["geometry"].insert(
        0,
        {
            "name": "bad-ramp",
            "role": "ramp",
            "type": "box",
            "centre": [0.0, 0.0, 0.1],
            "size": [1.0, 1.0, 0.1],
            "axis": "z",
        },
    )
    with pytest.raises(realization.Unsupported) as exc:
        sim._install(
            (bad_ramp_spec, valid["id"], valid["content_version"], digest),
            None,
            None,
        )
    assert "bad-ramp" in exc.value.feature

    bad_places_spec = copy.deepcopy(valid)
    bad_places_spec["places"] = "not-a-list"
    with pytest.raises(realization.Unsupported) as exc:
        sim._install(
            (bad_places_spec, valid["id"], valid["content_version"], digest),
            None,
            None,
        )
    assert "places" in exc.value.feature

    bad_ext = copy.deepcopy(base_ext)
    bad_ext["physics"]["max_step_size"] = "not-a-number"
    monkeypatch.setattr(
        realization,
        "accept",
        lambda *_args, **_kwargs: copy.deepcopy(bad_ext),
    )
    with pytest.raises(realization.Unsupported) as exc:
        sim._install(
            (valid, valid["id"], valid["content_version"], digest),
            None,
            None,
        )
    assert "max_step_size" in exc.value.feature


def test_cylinder_box_skew_rim_edge_depth_matches_mtd():
    """Skew wheel-vs-threshold contacts report tight MTD, not >10x-32x overestimates."""
    from livingproof_sim_gazebo._robot_worker import (
        _cross,
        _cylinder_box_contact_depth,
        _cylinder_box_penetration,
        _dot,
        _min_pen_on_circle,
    )
    from livingproof_sim_gazebo.mjcf_to_sdf import quat_conj, quat_mul, quat_rotate

    threshold = {
        "centre": [0.0, 0.0, 0.025],
        "size": [0.1, 1.5, 0.05],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    for yaw_deg, cx, expected_max in (
        (30.0, -0.120459, 0.001),
        (15.0, -0.120922, 0.002),
    ):
        q = quat_mul(
            _quat_from_rpy(0.0, 0.0, math.radians(yaw_deg)),
            _quat_from_rpy(math.pi / 2.0, 0.0, 0.0),
        )
        depth = _cylinder_box_contact_depth((cx, 0.0, -cx), 0.1, 0.02, q, threshold)
        assert depth is not None
        assert 0.0 < depth <= expected_max, (yaw_deg, depth)

    # Verify the |normal[2]| cusp cut catches narrow minima on edge circles.
    import random

    def _rand_quat(rng: random.Random) -> tuple[float, float, float, float]:
        u1, u2, u3 = rng.random(), rng.random(), rng.random()
        return (
            math.sqrt(u1) * math.cos(2.0 * math.pi * u3),
            math.sqrt(1.0 - u1) * math.sin(2.0 * math.pi * u2),
            math.sqrt(1.0 - u1) * math.cos(2.0 * math.pi * u2),
            math.sqrt(u1) * math.sin(2.0 * math.pi * u3),
        )

    def _fib_sphere(count: int) -> list[tuple[float, float, float]]:
        ga = math.pi * (3.0 - math.sqrt(5.0))
        pts = []
        for idx in range(count):
            z = 1.0 - 2.0 * (idx + 0.5) / count
            rad = math.sqrt(max(0.0, 1.0 - z * z))
            theta = ga * idx
            pts.append((rad * math.cos(theta), rad * math.sin(theta), z))
        return pts

    # Dense great-circle check on random tilted edge circles, including the cusp angle.
    cusp_rng = random.Random(999)
    for _ in range(600):
        bq = _rand_quat(cusp_rng)
        ba = tuple(
            quat_rotate(bq, e)
            for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        )
        hb = (
            cusp_rng.uniform(0.01, 0.25),
            cusp_rng.uniform(0.01, 0.25),
            cusp_rng.uniform(0.01, 0.25),
        )
        bc_c = (
            cusp_rng.uniform(-0.12, 0.12),
            cusp_rng.uniform(-0.12, 0.12),
            cusp_rng.uniform(-0.12, 0.12),
        )
        r = cusp_rng.uniform(0.03, 0.15)
        hl = cusp_rng.uniform(0.01, 0.15)
        edge = ba[0]
        ref = (0.0, 0.0, 1.0) if abs(edge[2]) < 0.9 else (1.0, 0.0, 0.0)
        v1 = _cross(edge, ref)
        v1_norm = math.sqrt(_dot(v1, v1))
        v1 = (v1[0] / v1_norm, v1[1] / v1_norm, v1[2] / v1_norm)
        v2 = _cross(edge, v1)
        got = _min_pen_on_circle(v1, v2, bc_c, ba, hb, r, hl)
        cusp = math.atan2(v2[2], v1[2]) % math.pi
        dense = min(
            _cylinder_box_penetration(
                (
                    math.cos(th) * v1[0] + math.sin(th) * v2[0],
                    math.cos(th) * v1[1] + math.sin(th) * v2[1],
                    math.cos(th) * v1[2] + math.sin(th) * v2[2],
                ),
                bc_c,
                ba,
                hb,
                r,
                hl,
            )
            for th in (cusp, *(math.pi * j / 360.0 for j in range(360)))
        )
        assert got <= dense + 1e-6, (got, dense)

    sphere = _fib_sphere(2000)
    rng = random.Random(220)
    checked = 0
    for _ in range(120):
        cpos = (
            rng.uniform(-0.12, 0.12),
            rng.uniform(-0.12, 0.12),
            rng.uniform(-0.12, 0.12),
        )
        r = rng.uniform(0.03, 0.15)
        hl = rng.uniform(0.01, 0.15)
        cq = _rand_quat(rng)
        bpos = [rng.uniform(-0.12, 0.12) for _ in range(3)]
        bsize = [rng.uniform(0.01, 0.25) for _ in range(3)]
        bq = _rand_quat(rng)
        box = {"centre": bpos, "size": bsize, "quat": bq}
        depth = _cylinder_box_contact_depth(cpos, r, hl, cq, box)
        if depth is None or depth <= 0.0:
            continue
        inv_c = quat_conj(cq)
        bc_c = quat_rotate(
            inv_c, (bpos[0] - cpos[0], bpos[1] - cpos[1], bpos[2] - cpos[2])
        )
        ba = tuple(
            quat_rotate(inv_c, quat_rotate(bq, e))
            for e in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        )
        hb = (0.5 * bsize[0], 0.5 * bsize[1], 0.5 * bsize[2])
        best_fib = min(
            sum(hb[k] * abs(sum(ba[k][j] * n[j] for j in range(3))) for k in range(3))
            + r * math.hypot(n[0], n[1])
            + hl * abs(n[2])
            - abs(sum(bc_c[j] * n[j] for j in range(3)))
            for n in sphere
        )
        assert depth <= best_fib + 1e-5, (depth, best_fib)
        checked += 1
    assert checked >= 20


def test_traversals_validate_place_types_and_distinct_endpoints(tmp_path: Path):
    """Traversals require matching place types and distinct from/finish endpoints."""
    spec, _ = _load_fixture("pitched-ramp.json")
    ext = _write_realization(tmp_path, spec)

    for field, wrong_place, expected in (
        ("from", "corner", "must have type 'segment'"),
        ("finish", "spawn-west", "must have type 'segment'"),
        ("start", "route-forward", "must have type 'pose'"),
        ("route", "spawn-west", "must have type 'polyline'"),
    ):
        bad = copy.deepcopy(spec)
        bad["traversals"][0][field] = wrong_place
        with pytest.raises(realization.Unsupported, match=expected):
            realization.supported(bad, ext)

    same_endpoints = copy.deepcopy(spec)
    same_endpoints["traversals"][0]["finish"] = same_endpoints["traversals"][0]["from"]
    with pytest.raises(realization.Unsupported, match="distinct"):
        realization.supported(same_endpoints, ext)

    corner_raw = (CORNER_03 / "world.json").read_bytes()
    spec_03 = json.loads(corner_raw)
    ext_03 = realization.accept(
        spec_03,
        sha256=hashlib.sha256(corner_raw).hexdigest(),
        world_id=spec_03["id"],
        content_version=spec_03["content_version"],
    )
    bad_03 = copy.deepcopy(spec_03)
    bad_03["traversals"][0]["start"] = "route-forward"
    with pytest.raises(realization.Unsupported, match="must have type 'pose'"):
        realization.supported(bad_03, ext_03)


def test_reserved_model_names_rejected(tmp_path: Path):
    """World geometry cannot collide with injected SDF model names."""
    from livingproof_sim_gazebo.mjcf_to_sdf import ROBOT_MODEL_NAME
    from livingproof_sim_gazebo.screencast import CAMERA_MODEL

    assert ROBOT_MODEL_NAME in realization.RESERVED_MODEL_NAMES
    assert CAMERA_MODEL in realization.RESERVED_MODEL_NAMES
    assert "world" in realization.RESERVED_MODEL_NAMES

    spec_04, _ = _load_fixture("obstacles.json")
    ext_04 = _write_realization(tmp_path, spec_04)
    for reserved in sorted(realization.RESERVED_MODEL_NAMES):
        bad = copy.deepcopy(spec_04)
        bad["geometry"][1]["name"] = reserved
        with pytest.raises(realization.Unsupported, match="reserved"):
            realization.supported(bad, ext_04)

    open_raw = (OPEN_01 / "world.json").read_bytes()
    spec_01 = json.loads(open_raw)
    ext_01 = realization.accept(
        spec_01,
        sha256=hashlib.sha256(open_raw).hexdigest(),
        world_id=spec_01["id"],
        content_version=spec_01["content_version"],
    )
    bad_01 = copy.deepcopy(spec_01)
    bad_01["geometry"][1]["name"] = "probe"
    with pytest.raises(realization.Unsupported, match="reserved"):
        realization.supported(bad_01, ext_01)

    unhashable_01 = copy.deepcopy(spec_01)
    unhashable_01["geometry"][1]["name"] = ["probe"]
    with pytest.raises(realization.Unsupported):
        realization.supported(unhashable_01, ext_01)


def test_world_worker_targeted_y_probe_reads_y_coordinate(monkeypatch, tmp_path: Path):
    """Targeted y-axis probe control reads sample['y'], x reads 'x', bad raises."""
    import types

    velocities: dict[str, list[float]] = {}
    callbacks: dict[str, object] = {}

    class _Vec:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Pose:
        def __init__(self, xyz):
            self._xyz = xyz

        def pos(self):
            return _Vec(*self._xyz)

    class _Link:
        def __init__(self, _name):
            pass

        def enable_bounding_box_checks(self, _ecm, _flag):
            pass

        def enable_velocity_checks(self, _ecm, _flag):
            pass

        def world_pose(self, _ecm):
            return _Pose((0.25, 1.95, 0.1))

        def world_linear_velocity(self, _ecm):
            return _Vec(0.0, 0.0, 0.0)

    class _Joint:
        def __init__(self, name):
            self._name = name

        def set_velocity(self, _ecm, value):
            velocities[self._name] = list(value)

    class _Model:
        def __init__(self, name):
            self._name = name

        def link_by_name(self, _ecm, name):
            return name

        def joint_by_name(self, _ecm, name):
            return name

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, name):
            return name

    class _Server:
        def run(self, _blocking, _steps, _paused):
            class _Info:
                def __init__(self, iterations):
                    self.iterations = iterations

            # First post populates sample (x=0.25, y=1.95); next pre computes velocity.
            callbacks["post"](_Info(1), None)
            callbacks["pre"](_Info(2), None)
            for i in range(2, _steps + 1):
                callbacks["post"](_Info(i), None)

    class _Fixture:
        def __init__(self, _sdf):
            pass

        def on_pre_update(self, cb):
            callbacks["pre"] = cb

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _Server()

    class _Node:
        def subscribe(self, _msg_type, _topic, _cb):
            return True

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = _Joint
    gz_sim.Link = _Link
    gz_sim.Model = _Model
    gz_sim.TestFixture = _Fixture
    gz_sim.World = _World
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _Node
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    sdf_path = tmp_path / "world.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")
    prev_worker = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    try:
        import livingproof_sim_gazebo._world_worker as worker

        def _run_case(axis: str, target: float) -> None:
            velocities.clear()
            callbacks.clear()
            scenario = {
                "models": [],
                "markers": [],
                "dt": 0.01,
                "stride": 1,
                "run": {
                    "axis": axis,
                    "target": target,
                    "speed": 1.0,
                    "settle": 0.0,
                    "seconds": 0.1,
                },
            }
            monkeypatch.setattr(
                sys, "argv", ["_world_worker", str(sdf_path), json.dumps(scenario)]
            )
            worker.main()

        _run_case("y", 2.0)
        assert velocities["probe-x"] == [0.0]
        assert velocities["probe-y"] == [pytest.approx(0.5, abs=1e-9)]

        _run_case("x", 0.30)
        assert velocities["probe-x"] == [pytest.approx(0.5, abs=1e-9)]
        assert velocities["probe-y"] == [0.0]

        with pytest.raises(ValueError, match="unsupported probe run axis"):
            _run_case("z", 1.0)
    finally:
        if prev_worker is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev_worker


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (
            lambda doc, _ext: doc.update(
                {
                    "boundaries": {
                        "vertices": [[0.0, 0.0], [math.nan, 0.0], [1.0, 1.0]],
                        "edges": [
                            {"name": "a", "kind": "wall"},
                            {"name": "b", "kind": "wall"},
                            {"name": "c", "kind": "floor-edge"},
                        ],
                    }
                }
            ),
            "finite numbers",
        ),
        (
            lambda doc, _ext: doc.update(
                {
                    "boundaries": {
                        "vertices": [[0.0, 0.0], [1.0, math.inf], [1.0, 1.0]],
                        "edges": [
                            {"name": "a", "kind": "wall"},
                            {"name": "b", "kind": "wall"},
                            {"name": "c", "kind": "floor-edge"},
                        ],
                    }
                }
            ),
            "finite numbers",
        ),
        (
            lambda _doc, ext: ext["physics"].update({"max_step_size": math.inf}),
            "physics.max_step_size",
        ),
        (
            lambda _doc, ext: ext["physics"].update({"max_step_size": -math.inf}),
            "physics.max_step_size",
        ),
        (
            lambda _doc, ext: ext["physics"].update({"max_step_size": True}),
            "physics.max_step_size",
        ),
        (
            lambda _doc, ext: ext["physics"].update({"max_step_size": math.nan}),
            "physics.max_step_size",
        ),
        (
            lambda _doc, ext: ext["physics"].update({"gravity": [0.0, 0.0, math.nan]}),
            "physics.gravity",
        ),
        (
            lambda _doc, ext: ext["surface"].update({"min_depth": False}),
            "surface.min_depth",
        ),
        (
            lambda _doc, ext: ext["surface"].update({"soft_cfm": False}),
            "surface.soft_cfm",
        ),
        (
            lambda _doc, ext: ext["surface"].update({"mu": math.nan}),
            "surface.mu",
        ),
        (
            lambda _doc, ext: ext["surface"].update({"kp": -1.0}),
            "surface.kp",
        ),
        (
            lambda _doc, ext: ext["probe"].update({"radius": True}),
            "probe.radius",
        ),
        (
            lambda _doc, ext: ext["probe"].update({"max_speed": math.inf}),
            "probe.max_speed",
        ),
    ],
)
def test_non_finite_boundaries_and_extension_values_raise_unsupported(
    tmp_path: Path, mutator, match: str
):
    document, _ = _load_fixture("obstacles.json")
    document = copy.deepcopy(document)
    ext = copy.deepcopy(_write_realization(tmp_path, document))
    mutator(document, ext)
    with pytest.raises(realization.Unsupported, match=match):
        realization.supported(document, ext)


def test_finite_number_handles_overflowing_integers(tmp_path: Path):
    huge = 10**400
    neg_huge = -(10**400)
    assert realization._finite_number(huge) is False
    assert realization._finite_number(neg_huge) is False
    document, _ = _load_fixture("obstacles.json")
    first_geom = document["geometry"][0]["name"]
    cases = [
        (
            lambda d, _e: d["geometry"][0]["centre"].__setitem__(0, huge),
            f"geometry {first_geom!r} centre",
        ),
        (
            lambda d, _e: d["geometry"][0]["size"].__setitem__(0, huge),
            f"geometry {first_geom!r} size",
        ),
        (
            lambda d, _e: d["boundaries"]["vertices"][0].__setitem__(0, neg_huge),
            "boundaries vertices",
        ),
        (
            lambda d, _e: d.update(
                {"dimensions": {**d["dimensions"], "wall_height": huge}}
            ),
            "dimensions.wall_height",
        ),
        (
            lambda d, _e: next(p for p in d["places"] if p["type"] == "pose").update(
                {"yaw_deg": neg_huge}
            ),
            "yaw_deg",
        ),
        (
            lambda d, _e: next(p for p in d["places"] if p["type"] == "region").update(
                {"x": [0.0, huge]}
            ),
            "x must be a list of 2 finite numbers",
        ),
        (
            lambda d, _e: next(p for p in d["places"] if p["type"] == "segment")[
                "points"
            ][0].__setitem__(0, huge),
            "points\\[0\\] must be a list of 3 finite numbers",
        ),
        (
            lambda d, _e: next(p for p in d["places"] if p["type"] == "polyline")[
                "points"
            ][0].__setitem__(1, neg_huge),
            "points\\[0\\] must be a list of 3 finite numbers",
        ),
        (
            lambda d, _e: d["geometry"].append(
                {
                    "name": "ramp-ovf",
                    "type": "box",
                    "role": "ramp",
                    "centre": [0.0, 0.0, 0.5],
                    "size": [1.0, 1.0, 0.1],
                    "axis": "x",
                    "pitch_deg": huge,
                }
            ),
            "pitch_deg",
        ),
        (
            lambda d, _e: d["geometry"].append(
                {
                    "name": "steps-ovf",
                    "type": "steps",
                    "role": "ramp",
                    "centre": [0.0, 0.0, 0.15],
                    "size": [1.0, 1.0, 0.3],
                    "axis": "x",
                    "steps": huge,
                    "uphill": "+",
                }
            ),
            "steps",
        ),
        (
            lambda _d, e: e["physics"].update({"max_step_size": huge}),
            "physics.max_step_size",
        ),
        (
            lambda _d, e: e["surface"].update({"min_depth": huge}),
            "surface.min_depth",
        ),
        (
            lambda _d, e: e["probe"].update({"radius": huge}),
            "probe.radius",
        ),
        (
            lambda _d, e: e["probe"].update({"density": huge}),
            "probe.density",
        ),
    ]
    for mutator, match in cases:
        doc_copy = copy.deepcopy(document)
        ext_copy = copy.deepcopy(_write_realization(tmp_path, doc_copy))
        mutator(doc_copy, ext_copy)
        with pytest.raises(realization.Unsupported, match=match):
            realization.supported(doc_copy, ext_copy)


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda d: d.pop("geometry"), "geometry must be a non-empty list"),
        (lambda d: d.update({"geometry": "bad"}), "geometry must be a non-empty list"),
        (lambda d: d.update({"geometry": []}), "geometry must be a non-empty list"),
        (
            lambda d: d["geometry"].__setitem__(0, "bad"),
            "geometry item must be an object",
        ),
        (
            lambda d: d["geometry"].append(copy.deepcopy(d["geometry"][0])),
            "is duplicated",
        ),
        (
            lambda d: d["geometry"].append(
                {
                    "name": "probe",
                    "type": "box",
                    "role": "wall",
                    "centre": [0.0, 0.0, 0.5],
                    "size": [0.1, 0.1, 1.0],
                }
            ),
            "reserved for Gazebo models",
        ),
        (
            lambda d: d["geometry"][0]["centre"].__setitem__(0, math.nan),
            "centre must be a list of 3 finite numbers",
        ),
        (
            lambda d: d["geometry"][0]["centre"].__setitem__(0, True),
            "centre must be a list of 3 finite numbers",
        ),
        (
            lambda d: d["geometry"][0].pop("centre"),
            "centre must be a list of 3 finite numbers",
        ),
        (
            lambda d: d["geometry"][0]["size"].__setitem__(1, 0.0),
            "size values must be positive",
        ),
        (
            lambda d: d["geometry"][0]["size"].__setitem__(2, math.inf),
            "size must be a list of 3 finite numbers",
        ),
        (lambda d: d.pop("places"), "places must be a list"),
        (lambda d: d.update({"places": []}), "places must be a non-empty list"),
        (lambda d: d["places"].__setitem__(0, "bad"), "place item must be an object"),
        (
            lambda d: d["places"][0].update({"name": ""}),
            "place name must be a non-empty string",
        ),
        (
            lambda d: d["places"].append(copy.deepcopy(d["places"][0])),
            "is duplicated",
        ),
        (
            lambda d: d["places"].append({"name": "u-list", "type": []}),
            "place 'u-list' type \\[\\]",
        ),
        (
            lambda d: d["places"].append({"name": "u-dict", "type": {}}),
            "place 'u-dict' type \\{\\}",
        ),
        (
            lambda d: d["places"].append(
                {"name": "bad-region", "type": "region", "x": [2.0, 1.0], "y": [0, 1]}
            ),
            "strictly increasing",
        ),
        (
            lambda d: d["places"].append(
                {"name": "eq-region", "type": "region", "x": [1.0, 1.0], "y": [0, 1]}
            ),
            "strictly increasing",
        ),
        (
            lambda d: d["places"].append(
                {
                    "name": "span-region",
                    "type": "region",
                    "x": [-1e308, 1e308],
                    "y": [0, 1],
                }
            ),
            "finite span and centre",
        ),
        (
            lambda d: d["places"].append(
                {
                    "name": "ctr-region",
                    "type": "region",
                    "x": [1e308, 1.5e308],
                    "y": [0, 1],
                }
            ),
            "finite span and centre",
        ),
        (
            lambda d: d["places"].append(
                {"name": "no-y-region", "type": "region", "x": [0.0, 1.0]}
            ),
            "y must be a list of 2 finite numbers",
        ),
        (
            lambda d: d["places"].append(
                {
                    "name": "bool-region",
                    "type": "region",
                    "x": [False, 1.0],
                    "y": [0, 1],
                }
            ),
            "x must be a list of 2 finite numbers",
        ),
        (
            lambda d: d["places"].append(
                {
                    "name": "z-region",
                    "type": "region",
                    "x": [0.0, 1.0],
                    "y": [0.0, 1.0],
                    "z": 0.0,
                }
            ),
            "field 'z'",
        ),
        (
            lambda d: d["places"].append(
                {
                    "name": "bad-pose",
                    "type": "pose",
                    "position": [0.0, 0.0, math.nan],
                    "yaw_deg": 0.0,
                }
            ),
            "position must be a list of 3 finite numbers",
        ),
        (
            lambda d: d["places"].append(
                {
                    "name": "bad-pose-yaw",
                    "type": "pose",
                    "position": [0.0, 0.0, 0.0],
                    "yaw_deg": True,
                }
            ),
            "yaw_deg True",
        ),
        (
            lambda d: d["places"].append(
                {
                    "name": "bad-segment-pts",
                    "type": "segment",
                    "points": [[0.0, 0.0, 0.0]],
                    "reference": [0.0, 0.0, 0.0],
                }
            ),
            "points must have 2 points",
        ),
        (
            lambda d: d["places"].append(
                {
                    "name": "bad-segment-ref",
                    "type": "segment",
                    "points": [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    "reference": [0.0, math.inf, 0.0],
                }
            ),
            "reference must be a list of 3 finite numbers",
        ),
        (
            lambda d: d["places"].append(
                {
                    "name": "bad-polyline",
                    "type": "polyline",
                    "points": [[0.0, 0.0, 0.0]],
                }
            ),
            "at least 2 points",
        ),
    ],
)
@pytest.mark.parametrize("world_dir", [OPEN_01, CORNER_03], ids=["0.1", "0.3"])
def test_0_1_and_0_3_geometry_and_place_validation_parity(
    world_dir: Path, mutator, match: str
):
    raw = (world_dir / "world.json").read_bytes()
    doc = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    ext = realization.accept(
        doc,
        sha256=digest,
        world_id=doc["id"],
        content_version=doc["content_version"],
    )
    mutator(doc)
    with pytest.raises(realization.Unsupported, match=match):
        realization.supported(doc, ext)


def test_0_4_unhashable_place_type_and_extreme_region_interval(tmp_path: Path):
    document, _ = _load_fixture("obstacles.json")
    ext = _write_realization(tmp_path, document)
    for place in (
        {"name": "u-list", "type": []},
        {"name": "u-dict", "type": {}},
    ):
        doc_copy = copy.deepcopy(document)
        doc_copy["places"].append(place)
        with pytest.raises(realization.Unsupported, match="type"):
            realization.supported(doc_copy, ext)
    for x_interval in ([-1e308, 1e308], [1e308, 1.5e308]):
        doc_copy = copy.deepcopy(document)
        doc_copy["places"].append(
            {"name": "huge-region", "type": "region", "x": x_interval, "y": [0.0, 1.0]}
        )
        with pytest.raises(realization.Unsupported, match="finite span and centre"):
            realization.supported(doc_copy, ext)


def test_duplicate_place_name_with_mixed_types_checked_before_traversals(
    tmp_path: Path,
):
    raw_03 = (CORNER_03 / "world.json").read_bytes()
    doc_03 = json.loads(raw_03)
    ext_03 = realization.accept(
        doc_03,
        sha256=hashlib.sha256(raw_03).hexdigest(),
        world_id=doc_03["id"],
        content_version=doc_03["content_version"],
    )
    doc_03["places"].append(
        {
            "name": "end-west",
            "type": "pose",
            "position": [0.0, 0.0, 0.0],
            "yaw_deg": 0.0,
        }
    )
    with pytest.raises(
        realization.Unsupported, match="place name 'end-west' is duplicated"
    ):
        realization.supported(doc_03, ext_03)

    doc_04, _ = _load_fixture("obstacles.json")
    doc_04 = copy.deepcopy(doc_04)
    ext_04 = copy.deepcopy(_write_realization(tmp_path, doc_04))
    first_seg = next(p["name"] for p in doc_04["places"] if p["type"] == "segment")
    doc_04["places"].append(
        {
            "name": first_seg,
            "type": "pose",
            "position": [0.0, 0.0, 0.0],
            "yaw_deg": 0.0,
        }
    )
    with pytest.raises(
        realization.Unsupported, match=f"place name {first_seg!r} is duplicated"
    ):
        realization.supported(doc_04, ext_04)


@pytest.mark.parametrize(
    ("radius", "density", "match"),
    [
        (0.0, 1000.0, r"probe\.radius"),
        (-0.0, 1000.0, r"probe\.radius"),
        (-0.1, 1000.0, r"probe\.radius"),
        (True, 1000.0, r"probe\.radius"),
        (0.1, 0.0, r"probe\.density"),
        (0.1, -0.0, r"probe\.density"),
        (0.1, -1.0, r"probe\.density"),
        (0.1, False, r"probe\.density"),
        (1e-120, 1.0, "finite positive mass and inertia"),
        (1e-65, 1.0, "finite positive mass and inertia"),
        (0.1, 1e-322, "finite positive mass and inertia"),
        (1e62, 1.0, "finite positive mass and inertia"),
        (1e100, 1e100, "finite positive mass and inertia"),
        (1e103, 1.0, "finite positive mass and inertia"),
        (10**200, 1.0, "finite positive mass and inertia"),
    ],
)
def test_probe_radius_and_density_produce_finite_positive_mass_and_inertia(
    tmp_path: Path, radius, density, match: str
):
    document, _ = _load_fixture("obstacles.json")
    ext = copy.deepcopy(_write_realization(tmp_path, document))
    ext["probe"]["radius"] = radius
    ext["probe"]["density"] = density
    with pytest.raises(realization.Unsupported, match=match):
        realization.to_sdf(document, ext, probe=[0.0, 0.0, 0.5])


def test_probe_zero_friction_effort_and_speed_remain_allowed(tmp_path: Path):
    document, _ = _load_fixture("obstacles.json")
    ext = copy.deepcopy(_write_realization(tmp_path, document))
    for key in ("mu", "effort_limit", "max_speed"):
        ext["probe"][key] = 0.0
    realization.supported(document, ext)


@pytest.mark.parametrize(
    "control_dt_s,timestep",
    [
        (0.02, 1e-320),
        (1e300, 1e-10),
        (0.02, 1e300),
        (0.02, 0.0),
        (0.02, -0.001),
        (0.0, 0.001),
        (-0.02, 0.001),
        (float("nan"), 0.001),
        (0.02, float("nan")),
        (float("inf"), 0.001),
        (0.02, float("inf")),
        (True, 0.001),
        (1.0, True),
        (True, True),
        (10**400, 0.001),
    ],
)
def test_period_steps_rejects_overflow_and_non_finite_inputs(
    control_dt_s: float, timestep: float
):
    from decimal import Decimal

    from livingproof_sim_gazebo.simulator import _period_steps

    with pytest.raises(ValueError, match="multiple|finite"):
        _period_steps(control_dt_s, timestep)
    with pytest.raises(ValueError, match="finite"):
        _period_steps(Decimal("0.02"), 0.001)  # type: ignore[arg-type]


def test_simulator_install_rejects_subnormal_max_step_size_with_value_error(
    monkeypatch, tmp_path: Path
):
    from livingproof_sim_gazebo.simulator import GazeboSimulator, _period_steps

    assert _period_steps(0.02, 0.001) == 20
    valid, digest = _load_fixture("obstacles.json")
    bad_ext = copy.deepcopy(_write_realization(tmp_path, valid))
    bad_ext["physics"]["max_step_size"] = 1e-320
    monkeypatch.setattr(
        realization, "accept", lambda *_args, **_kwargs: copy.deepcopy(bad_ext)
    )
    sim = GazeboSimulator()
    with pytest.raises(ValueError, match="multiple|finite"):
        sim._install((valid, valid["id"], valid["content_version"], digest), None, None)


def test_world_worker_step_count_rejects_overflow_and_non_finite_inputs(
    monkeypatch, tmp_path: Path, capsys
):
    import importlib
    import types

    server_calls: list[int] = []

    class _Server:
        def run(self, _blocking, steps, _paused):
            server_calls.append(steps)

    class _FailFixture:
        def __init__(self, _sdf):
            raise AssertionError("Gazebo TestFixture must not start on invalid steps")

    class _StubFixture:
        def __init__(self, _sdf):
            pass

        def on_pre_update(self, _cb):
            pass

        def on_post_update(self, _cb):
            pass

        def finalize(self):
            pass

        def server(self):
            return _Server()

    class _Node:
        def subscribe(self, _msg_type, _topic, _cb):
            return True

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    for attr in ("Joint", "Link", "Model", "World"):
        setattr(gz_sim, attr, object)
    gz_sim.TestFixture = _FailFixture
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _Node
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)
    prev_worker = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._world_worker")
        assert worker._step_count(0.0, 0.001, "reset drive") == 0
        assert worker._step_count(1.0, 0.001, "reset drive") == 1000
        assert worker._step_count(0.5, 0.001, "probe run", extra_seconds=0.5) == 1000
        for seconds, dt, extra in (
            (1.0, 1e-320, 0.0),
            (1.0, 0.0, 0.0),
            (-1.0, 0.001, 0.0),
            (-1.0, 0.001, 2.0),
            (2.0, 0.001, -1.0),
            (float("inf"), 0.001, 0.0),
            (float("nan"), 0.001, 0.0),
            (1.0, float("inf"), 0.0),
            (1.0, float("nan"), 0.0),
            (True, 0.001, 0.0),
            (1.0, 0.001, True),
            (10**400, 0.001, 0.0),
            (1.0, 0.001, 10**400),
            (1e308, 1.0, 1e308),
            ("1.0", 0.001, 0.0),
            (None, 0.001, 0.0),
        ):
            with pytest.raises(ValueError, match="finite|>= 0|> 0|multiple"):
                worker._step_count(seconds, dt, "test", extra_seconds=extra)

        sdf_path = tmp_path / "world.sdf"
        sdf_path.write_text("<sdf/>", encoding="utf-8")
        with pytest.raises(ValueError, match="finite|>= 0|> 0|multiple"):
            worker.reset_main(
                sdf_path,
                {
                    "models": [],
                    "markers": [],
                    "reset": {"seconds": 1.0, "speed": 0.1},
                    "dt": 1e-320,
                },
            )
        for bad_run, bad_dt in (
            ({"settle": 1.0, "seconds": 1.0}, 1e-320),
            ({"settle": 10**400, "seconds": 0.0}, 0.001),
            ({"settle": True, "seconds": 0.0}, 0.001),
            ({"settle": 1.0, "seconds": True}, 0.001),
            ({"settle": -1.0, "seconds": 2.0}, 0.001),
            ({"settle": 2.0, "seconds": -1.0}, 0.001),
            ({"settle": "1.0", "seconds": 0.0}, 0.001),
            ({"settle": None, "seconds": 0.0}, 0.001),
        ):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "_world_worker",
                    str(sdf_path),
                    json.dumps(
                        {"models": [], "markers": [], "run": bad_run, "dt": bad_dt}
                    ),
                ],
            )
            with pytest.raises(ValueError, match="finite|>= 0|> 0|multiple"):
                worker.main()

        monkeypatch.setattr(worker, "TestFixture", _StubFixture)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_world_worker",
                str(sdf_path),
                json.dumps(
                    {
                        "models": [],
                        "markers": [],
                        "run": {"settle": 0.0, "seconds": 0.0},
                        "dt": 0.001,
                    }
                ),
            ],
        )
        worker.main()
        assert server_calls == []
        assert json.loads(capsys.readouterr().out)["steps"] == 0
    finally:
        if prev_worker is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev_worker


def test_geometry_name_check_order_matches_across_formats(tmp_path: Path):
    """Reserved and duplicate geometry names fail before type/role/field checks on 0.1/0.3/0.4."""
    spec_04, _ = _load_fixture("obstacles.json")
    ext_04 = _write_realization(tmp_path, spec_04)
    cases = []
    for world_dir in (OPEN_01, CORNER_03):
        raw = (world_dir / "world.json").read_bytes()
        doc = json.loads(raw)
        ext = realization.accept(
            doc,
            sha256=hashlib.sha256(raw).hexdigest(),
            world_id=doc["id"],
            content_version=doc["content_version"],
        )
        cases.append((doc, ext))
    cases.append((spec_04, ext_04))

    for base_doc, ext in cases:
        for extra in ({"type": "mesh"}, {"role": "ceiling"}):
            reserved = copy.deepcopy(base_doc)
            reserved["geometry"].append(
                {
                    "name": "probe",
                    "type": "box",
                    "role": "wall",
                    "centre": [0.0, 0.0, 1.0],
                    "size": [1.0, 1.0, 1.0],
                    **extra,
                }
            )
            with pytest.raises(realization.Unsupported, match="reserved"):
                realization.supported(reserved, ext)

            duplicate = copy.deepcopy(base_doc)
            duplicate["geometry"].append(
                {
                    "name": duplicate["geometry"][0]["name"],
                    "type": "box",
                    "role": "wall",
                    "centre": [0.0, 0.0, 1.0],
                    "size": [1.0, 1.0, 1.0],
                    **extra,
                }
            )
            with pytest.raises(realization.Unsupported, match="duplicated"):
                realization.supported(duplicate, ext)

    for bad_name in ([], {}, ""):
        bad_04 = copy.deepcopy(spec_04)
        bad_04["geometry"][0]["name"] = bad_name
        with pytest.raises(
            realization.Unsupported, match="geometry name must be a non-empty string"
        ):
            realization.supported(bad_04, ext_04)


def test_probe_start_and_simulator_setup_honor_explicit_start_place(
    monkeypatch, tmp_path: Path
):
    from livingproof_sim_gazebo.simulator import GazeboSimulator

    stairs, digest = _load_fixture("stairs-and-landing.json")
    ext = _write_realization(tmp_path, stairs)
    ext["probe"]["radius"] = 0.1

    # Default omits spawn-centre on stairs-and-landing -> falls back to first pose (spawn-west).
    assert realization.probe_start(stairs, ext) == pytest.approx([-2.5, 0.0, 0.1])
    # Explicit elevated pose lifts from that pose's height instead of falling back.
    assert realization.probe_start(stairs, ext, start="spawn-north") == pytest.approx(
        [0.0, 2.5, 0.61]
    )

    with pytest.raises(ValueError, match="no pose place named 'missing'"):
        realization.probe_start(stairs, ext, start="missing")
    with pytest.raises(ValueError, match="no pose place named 'landing'"):
        realization.probe_start(stairs, ext, start="landing")

    monkeypatch.setattr(
        realization, "accept", lambda *_args, **_kwargs: copy.deepcopy(ext)
    )
    sim = GazeboSimulator()
    sim.setup(
        {
            "trial": "probe-elevated",
            "world": {
                "spec": stairs,
                "id": stairs["id"],
                "version": stairs["content_version"],
                "sha256": digest,
            },
            "robot": None,
            "start": "spawn-north",
        }
    )
    (obs0,) = sim.run({"steps": 0})
    assert obs0.values["base_pose"]["position"] == pytest.approx([0.0, 2.5, 0.61])

    # Explicit start on a pitched ramp lifts along that ramp's outward top-face normal.
    ramp_doc, _ = _load_fixture("pitched-ramp.json")
    ramp_ext = _write_realization(tmp_path, ramp_doc)
    ramp_ext["probe"]["radius"] = 0.1
    ramp_item = next(g for g in ramp_doc["geometry"] if g["role"] == "ramp")
    _, _, quat = realization.pitched_ramp_box(ramp_item)
    half_thick = 0.5 * ramp_item["size"][2]
    top_pt = [
        ramp_item["centre"][i] + off
        for i, off in enumerate(quat_rotate(quat, (0.0, 0.0, half_thick)))
    ]
    normal = quat_rotate(quat, (0.0, 0.0, 1.0))
    ramp_doc = copy.deepcopy(ramp_doc)
    ramp_doc["places"].append(
        {"name": "spawn-ramp", "type": "pose", "position": top_pt, "yaw_deg": 0.0}
    )
    expected = [top_pt[i] + 0.1 * normal[i] for i in range(3)]
    assert realization.probe_start(ramp_doc, ramp_ext, start="spawn-ramp") == (
        pytest.approx(expected, abs=1e-9)
    )


def test_control_dt_s_and_period_steps_bounds_and_relative_tolerance(
    monkeypatch, tmp_path: Path
):
    from livingproof_sim_gazebo import mjcf_to_sdf
    from livingproof_sim_gazebo.simulator import GazeboSimulator, _period_steps

    assert _period_steps(1e-10, 5e-11) == 2
    assert _period_steps(0.3, 0.1) == 3
    assert _period_steps(0.02, 0.001) == 20
    # Sub-nanosecond non-multiple must fail under relative tolerance.
    with pytest.raises(ValueError, match="multiple"):
        _period_steps(1.5e-9, 1e-9)
    for dt_s, ts in (
        (1e20, 1.0),
        (1.0, 1e-20),
        (10**5000, 0.001),
        (0.02, 10**5000),
    ):
        with pytest.raises(ValueError, match="multiple|finite"):
            _period_steps(dt_s, ts)

    valid, digest = _load_fixture("obstacles.json")
    ext = _write_realization(tmp_path, valid)
    monkeypatch.setattr(
        realization, "accept", lambda *_args, **_kwargs: copy.deepcopy(ext)
    )
    monkeypatch.setattr(
        mjcf_to_sdf,
        "translate_robot",
        lambda *_args, **_kwargs: type(
            "_T", (), {"sdf": "<model name='bot'/>", "colliders": ()}
        )(),
    )
    sim = GazeboSimulator()
    for bad_dt in (10**400, 10**5000, 0.0, -0.01, float("inf"), True):
        with pytest.raises(ValueError, match="finite"):
            sim._install(
                (valid, valid["id"], valid["content_version"], digest),
                {"control_dt_s": bad_dt},
                None,
            )


def test_simulator_run_rejects_uint64_step_overflow(monkeypatch, tmp_path: Path):
    from livingproof_sim_gazebo.simulator import GazeboSimulator

    valid, digest = _load_fixture("obstacles.json")
    ext = _write_realization(tmp_path, valid)
    monkeypatch.setattr(
        realization, "accept", lambda *_args, **_kwargs: copy.deepcopy(ext)
    )
    sim = GazeboSimulator()
    sim.setup(
        {
            "trial": "bounds",
            "world": {
                "spec": valid,
                "id": valid["id"],
                "version": valid["content_version"],
                "sha256": digest,
            },
            "robot": None,
        }
    )
    with pytest.raises(ValueError, match="uint64"):
        sim.run({"steps": realization.MAX_UINT64 + 1})
    with pytest.raises(ValueError, match="uint64"):
        sim.run({"steps": realization.MAX_UINT64})


def test_trial_and_robot_workers_and_world_worker_uint64_and_safe_repr(
    monkeypatch, tmp_path: Path, capsys
):
    import importlib
    import types

    from livingproof_sim_gazebo._robot_worker import step_control_period

    huge = 10**5000
    for bad_period_steps in (0, True, 1.5, realization.MAX_UINT64 + 1, huge):
        with pytest.raises(RuntimeError, match="period_steps"):
            step_control_period(object(), {}, bad_period_steps)  # type: ignore[arg-type]

    server_calls: list[int] = []

    class _Server:
        def run(self, _blocking, steps, _paused):
            server_calls.append(steps)

    class _FailFixture:
        def __init__(self, _sdf):
            raise AssertionError("Gazebo TestFixture must not start on invalid steps")

    class _StubFixture:
        def __init__(self, _sdf):
            pass

        def on_pre_update(self, _cb):
            pass

        def on_post_update(self, _cb):
            pass

        def finalize(self):
            pass

        def server(self):
            return _Server()

    class _Node:
        def subscribe(self, _msg_type, _topic, _cb):
            return True

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    for attr in ("Joint", "Link", "Model", "World"):
        setattr(gz_sim, attr, object)
    gz_sim.TestFixture = _FailFixture
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _Node
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    sdf_path = tmp_path / "world.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")

    # _world_worker uint64 + huge-int repr
    prev_world = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    try:
        w_worker = importlib.import_module("livingproof_sim_gazebo._world_worker")
        with pytest.raises(ValueError, match="uint64"):
            w_worker._step_count(1e20, 1.0, "probe run")
        with pytest.raises(ValueError, match="uint64"):
            w_worker._step_count(1.0, 1e-20, "probe run")
        with pytest.raises(ValueError, match="finite"):
            w_worker._step_count(huge, 0.001, "probe run")
    finally:
        if prev_world is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev_world

    # _trial_worker validation + zero-step skip
    prev_trial = sys.modules.pop("livingproof_sim_gazebo._trial_worker", None)
    try:
        t_worker = importlib.import_module("livingproof_sim_gazebo._trial_worker")
        assert t_worker._total_steps(0, 20) == 0
        assert t_worker._total_steps(10, 20) == 200
        for periods, psteps in (
            (-1, 1),
            (True, 1),
            (1.5, 1),
            (1, 0),
            (1, True),
            (1, 1.5),
            (1, realization.MAX_UINT64 + 1),
            (realization.MAX_UINT64, 2),
            (huge, 1),
            (1, huge),
        ):
            with pytest.raises(ValueError, match="integer|uint64"):
                t_worker._total_steps(periods, psteps)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_trial_worker",
                str(sdf_path),
                json.dumps({"periods": realization.MAX_UINT64, "period_steps": 2}),
            ],
        )
        with pytest.raises(ValueError, match="uint64"):
            t_worker.main()
        monkeypatch.setattr(t_worker, "TestFixture", _StubFixture)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_trial_worker",
                str(sdf_path),
                json.dumps({"periods": 0, "period_steps": 20}),
            ],
        )
        t_worker.main()
        assert server_calls == []
        assert json.loads(capsys.readouterr().out) == {"samples": []}
    finally:
        if prev_trial is None:
            sys.modules.pop("livingproof_sim_gazebo._trial_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._trial_worker"] = prev_trial

    # _robot_worker.main rejects invalid period_steps before starting Gazebo
    import livingproof_sim_gazebo._robot_worker as r_worker

    meta_path = tmp_path / "meta.json"
    for bad_period_steps in (0, True, 1.5, realization.MAX_UINT64 + 1):
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": "bot",
                    "base_body": "base",
                    "joints": [],
                    "actuators": [],
                    "sensors": [],
                    "colliders": [],
                    "geometry": [],
                    "gravity": [0.0, 0.0, -9.81],
                    "period_steps": bad_period_steps,
                    "initial_joint_positions": {},
                    "initial_link_states": {
                        "base": {"pos": [0, 0, 0], "quat": [1, 0, 0, 0]}
                    },
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            sys, "argv", ["_robot_worker", str(sdf_path), str(meta_path)]
        )
        with pytest.raises(ValueError, match="period_steps"):
            r_worker.main()


def test_supported_handles_huge_int_without_repr_limit(tmp_path: Path):
    huge = 10**5000
    spec, _ = _load_fixture("pitched-ramp.json")
    ext = _write_realization(tmp_path, spec)

    bad = copy.deepcopy(spec)
    bad["dimensions"]["wall_height"] = huge
    with pytest.raises(realization.Unsupported, match="wall_height"):
        realization.supported(bad, ext)

    bad = copy.deepcopy(spec)
    ramp = next(g for g in bad["geometry"] if g["role"] == "ramp")
    ramp["pitch_deg"] = huge
    with pytest.raises(realization.Unsupported, match="pitch_deg"):
        realization.supported(bad, ext)

    stepped_spec, _ = _load_fixture("stepped-ramp.json")
    stepped_ext = _write_realization(tmp_path, stepped_spec)
    bad = copy.deepcopy(stepped_spec)
    ramp = next(g for g in bad["geometry"] if g["role"] == "ramp")
    ramp["steps"] = huge
    with pytest.raises(realization.Unsupported, match="steps"):
        realization.supported(bad, stepped_ext)

    bad = copy.deepcopy(spec)
    for place in bad["places"]:
        if place["type"] == "pose":
            place["yaw_deg"] = huge
            break
    with pytest.raises(realization.Unsupported, match="yaw_deg"):
        realization.supported(bad, ext)

    bad = copy.deepcopy(spec)
    bad["places"].append(
        {"name": "elev", "type": "region", "x": [0.0, 1.0], "y": [0.0, 1.0], "z": huge}
    )
    with pytest.raises(realization.Unsupported, match="z"):
        realization.supported(bad, ext)

    for section, key, val in (
        ("surface", "min_depth", huge),
        ("physics", "max_step_size", huge),
        ("physics", "gravity", [0.0, 0.0, huge]),
        ("surface", "mu", huge),
        ("probe", "radius", huge),
        ("probe", "mu", huge),
    ):
        bad_ext = copy.deepcopy(ext)
        bad_ext[section][key] = val
        with pytest.raises(realization.Unsupported, match=key):
            realization.supported(spec, bad_ext)


RELEASED_04_DIR = FIXTURES_04 / "released"
RELEASED_04_WORLDS = (
    "floor-uneven/0.1.0/world.json",
    "hallway-open/0.3.0/world.json",
    "hallway-open/0.4.0/world.json",
    "hallway-open/0.5.0/world.json",
    "hallway-open/0.6.0/world.json",
    "hallway-open/0.7.0/world.json",
    "hallway-open/0.8.0/world.json",
    "ramp-ada/0.1.0/world.json",
    "ramp-industrial/0.1.0/world.json",
    "stairs-straight/0.1.0/world.json",
)


def _load_released_04(rel_path: str) -> tuple[dict, str]:
    raw = (RELEASED_04_DIR / rel_path).read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def test_default_realization_matches_shipped_files_and_copies():
    shipped = realization.load_realizations()
    assert shipped, "expected shipped realization files"
    for item in shipped:
        expected = {
            k: v
            for k, v in item.items()
            if k not in {"world_id", "world_version", "world_format", "_path"}
        }
        assert expected == realization.DEFAULT_REALIZATION_SETTINGS

    first = realization.default_realization("phase-c-demo", "0.1.0")
    assert first["world_id"] == "phase-c-demo"
    assert first["world_version"] == "0.1.0"
    assert first["world_format"] == realization.FORMAT_04
    assert "_path" not in first
    first["physics"]["gravity"][2] = 0.0
    second = realization.default_realization("phase-c-demo", "0.1.0")
    assert second["physics"]["gravity"] == [0.0, 0.0, -9.81]


def test_released_04_fixtures_match_provenance():
    provenance = json.loads((RELEASED_04_DIR / "PROVENANCE.json").read_text("utf-8"))
    assert provenance["repository"] == "Living-Proof-Labs/livingproof-worlds"
    assert provenance["tag"] == "v2.5.0"
    assert provenance["commit"] == "80352f1df2f71225f90e17a214c6c5b2f001bc19"
    assert sorted(provenance["files"]) == sorted(RELEASED_04_WORLDS)
    for rel_path, expected_sha in provenance["files"].items():
        raw = (RELEASED_04_DIR / rel_path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected_sha, rel_path


@pytest.mark.parametrize("rel_path", RELEASED_04_WORLDS)
def test_released_04_world_translates_and_sets_up_without_per_version_file(
    rel_path: str,
):
    from livingproof_sim_gazebo.simulator import GazeboSimulator

    document, digest = _load_released_04(rel_path)
    ext = realization.accept(
        document,
        sha256=digest,
        world_id=document["id"],
        content_version=document["content_version"],
    )
    assert ext == realization.default_realization(
        document["id"], document["content_version"], world_format=realization.FORMAT_04
    )
    sdf = realization.translate(
        document,
        sha256=digest,
        world_id=document["id"],
        content_version=document["content_version"],
    )
    world = ET.fromstring(sdf).find("world")
    assert world is not None
    assert world.attrib["name"] == document["id"]
    models = {model.attrib["name"] for model in world.findall("model")}
    for geom in document["geometry"]:
        assert geom["name"] in models

    start_names = [None] + [t["start"] for t in document.get("traversals", [])]
    for start_name in start_names:
        cfg = {
            "trial": "probe",
            "world": {"spec": document, "sha256": digest},
            "robot": None,
        }
        if start_name is not None:
            cfg["start"] = start_name
        simulator = GazeboSimulator()
        simulator.setup(cfg)
        (obs0,) = simulator.run({"name": "probe", "steps": 0})
        assert obs0.step == 0
        assert obs0.time_s == 0.0
        expected_pos = realization.probe_start(document, ext, start=start_name)
        assert obs0.values["base_pose"]["position"] == pytest.approx(
            expected_pos, abs=1e-9
        )


@pytest.mark.parametrize("rel_path", RELEASED_04_WORLDS)
def test_released_04_world_passes_sdf_check_and_steps_in_gazebo(
    rel_path: str, tmp_path: Path
):
    import shutil

    from livingproof_sim_gazebo.simulator import GazeboSimulator

    if shutil.which("gz") is None:
        pytest.skip("Gazebo CLI is not installed in this environment")
    document, digest = _load_released_04(rel_path)
    sdf = realization.translate(
        document,
        sha256=digest,
        world_id=document["id"],
        content_version=document["content_version"],
    )
    sdf_path = tmp_path / "world.sdf"
    sdf_path.write_text(sdf, encoding="utf-8")
    checked = realization.sdf_check(sdf_path)
    assert checked["status"] == "PASS", (rel_path, checked)

    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    start_names = (
        list(dict.fromkeys(t["start"] for t in document["traversals"]))
        if document.get("traversals")
        else [None]
    )
    for start_name in start_names:
        cfg = {
            "trial": "probe",
            "world": {"spec": document, "sha256": digest},
            "robot": None,
        }
        if start_name is not None:
            cfg["start"] = start_name
        simulator = GazeboSimulator()
        try:
            simulator.setup(cfg)
            samples = simulator.run({"name": "probe", "steps": 5})
        finally:
            simulator.stop()
        assert len(samples) == 6
        expected_support = "landing-top" if start_name == "spawn-top" else "floor"
        step0_contacts = samples[0].values["contacts"]
        assert [(c["geom_a"], c["geom_b"]) for c in step0_contacts] == [
            (expected_support, "probe")
        ], (rel_path, start_name, step0_contacts)
        assert step0_contacts[0]["depth"] <= 1e-6
        for obs in samples:
            assert all(math.isfinite(v) for v in obs.values["base_pose"]["position"])
        assert (
            abs(
                samples[-1].values["base_pose"]["position"][2]
                - samples[0].values["base_pose"]["position"][2]
            )
            <= 0.01
        ), (rel_path, start_name, samples[0].values, samples[-1].values)


def test_generic_04_accepts_future_world_and_rejects_bad_identities_and_drift(
    tmp_path: Path,
):
    document, digest = _load_fixture("coaming-and-thresholds.json")
    future = copy.deepcopy(document)
    future["id"] = "phase-c-future-world"
    future["content_version"] = "0.1.0"
    ext = realization.accept(
        future,
        sha256=digest,
        world_id="phase-c-future-world",
        content_version="0.1.0",
        root=Path(str(realization.REALIZATIONS)),
    )
    assert ext["world_id"] == "phase-c-future-world"
    assert ext["world_version"] == "0.1.0"
    assert ext["world_format"] == realization.FORMAT_04

    # Caller/document identity mismatch stays refused and preserves document identity
    # when neither identity is declared.
    with pytest.raises(realization.SpecMismatch) as raised_id:
        realization.accept(
            future,
            sha256=digest,
            world_id="other-world",
            content_version="0.1.0",
        )
    assert raised_id.value.expected == {
        "id": "other-world",
        "version": "0.1.0",
        "format": None,
    }
    assert raised_id.value.received == {
        "id": "phase-c-future-world",
        "version": "0.1.0",
        "format": realization.FORMAT_04,
    }

    with pytest.raises(realization.SpecMismatch) as raised_ver:
        realization.accept(
            future,
            sha256=digest,
            world_id="phase-c-future-world",
            content_version="0.2.0",
        )
    assert raised_ver.value.expected == {
        "id": "phase-c-future-world",
        "version": "0.2.0",
        "format": None,
    }
    assert raised_ver.value.received == {
        "id": "phase-c-future-world",
        "version": "0.1.0",
        "format": realization.FORMAT_04,
    }

    # Blank, whitespace, and control-character identities stay refused.
    for bad_id, bad_ver in (
        ("", "0.1.0"),
        ("   ", "0.1.0"),
        (" phase-c-future-world", "0.1.0"),
        ("phase-c-future-world", " 0.1.0"),
        ("phase-c-future-world", ""),
        ("phase c-future-world", "0.1.0"),
        ("phase\nc-future-world", "0.1.0"),
        ("phase\tc-future-world", "0.1.0"),
        ("phase\x00c-future-world", "0.1.0"),
        ("phase\x7fc-future-world", "0.1.0"),
        ("phase\u200bc-future-world", "0.1.0"),
        ("phase-c-future-world", "0.1.0\t1"),
        ("phase-c-future-world", "0.1\n0"),
        ("phase-c-future-world", "0.1\x000"),
        ("phase\u00a0c-future-world", "0.1.0"),
        ("phase\x85c-future-world", "0.1.0"),
        ("phase-c-future-world\n", "0.1.0"),
        ("phase-ce\u0301", "0.1.0"),
        ("phase\u034fworld", "0.1.0"),
        ("phase\u2800world", "0.1.0"),
        ("phase\u3164world", "0.1.0"),
        ("phase\u115fworld", "0.1.0"),
        ("phase\uffa0world", "0.1.0"),
        ("phase/world", "0.1.0"),
        ("phase\\world", "0.1.0"),
        ("phase<world>", "0.1.0"),
        ("phase&world", "0.1.0"),
        ('phase"world', "0.1.0"),
        ("phase'world", "0.1.0"),
        ("phase:world", "0.1.0"),
        (".phase", "0.1.0"),
        ("..", "0.1.0"),
        ("-phase", "0.1.0"),
        ("_phase", "0.1.0"),
        ("+phase", "0.1.0"),
        ("a" * 129, "0.1.0"),
        ("phase-c-future-world", "0.1.0" + "a" * 124),
        ("phase-\u0661", "0.1.0"),
        ("phase-c-future-world", "0.1.\u0660"),
    ):
        bad_doc = copy.deepcopy(future)
        bad_doc["id"] = bad_id
        bad_doc["content_version"] = bad_ver
        with pytest.raises(realization.SpecMismatch) as raised_bad_tok:
            realization.accept(
                bad_doc,
                sha256=digest,
                world_id=bad_id,
                content_version=bad_ver,
            )
        bad_tok_msg = str(raised_bad_tok.value)
        assert "ASCII world_id and content_version tokens" in bad_tok_msg
        assert "format None" not in bad_tok_msg

    # Valid ASCII slugs, semver prerelease/build tags, and length bounds (1 and 128)
    # succeed.
    for good_id, good_ver in (
        ("a", "1"),
        ("a" * 128, "0.1.0"),
        ("PhaseC_World-2", "0.1.0-alpha.1+build.42"),
    ):
        good_doc = copy.deepcopy(future)
        good_doc["id"] = good_id
        good_doc["content_version"] = good_ver
        accepted = realization.accept(
            good_doc,
            sha256=digest,
            world_id=good_id,
            content_version=good_ver,
        )
        assert accepted["world_id"] == good_id
        assert accepted["world_version"] == good_ver
        assert accepted["world_format"] == realization.FORMAT_04

    # Non-string, unhashable, and huge-int identities are refused cleanly without
    # TypeError or Python's 4300-digit integer repr ValueError.
    huge_id = 10**10000
    nan_id = float("nan")
    for bad_id, bad_ver in (
        (None, "0.1.0"),
        (123, "0.1.0"),
        (huge_id, "0.1.0"),
        (nan_id, "0.1.0"),
        (["phase-c-future-world"], "0.1.0"),
        ({"id": "phase-c-future-world"}, "0.1.0"),
        ("phase-c-future-world", None),
        ("phase-c-future-world", 1),
        ("phase-c-future-world", huge_id),
        ("phase-c-future-world", nan_id),
        ("phase-c-future-world", ["0.1.0"]),
        ("phase-c-future-world", {"v": "0.1.0"}),
    ):
        bad_doc = copy.deepcopy(future)
        bad_doc["id"] = bad_id
        bad_doc["content_version"] = bad_ver
        with pytest.raises(realization.SpecMismatch) as raised_bad:
            realization.accept(
                bad_doc,
                sha256=digest,
                world_id=bad_id,
                content_version=bad_ver,
            )
        bad_msg = str(raised_bad.value)
        assert bad_msg
        assert "ASCII world_id and content_version tokens" in bad_msg
        assert "format None" not in bad_msg
        assert raised_bad.value.reason == "invalid_identity"

    # Mismatched non-scalar and NaN identities stay unregistered.
    for req_id, doc_id in ((["a"], ["b"]), (float("nan"), "other-world")):
        bad_doc = copy.deepcopy(future)
        bad_doc["id"] = doc_id
        with pytest.raises(realization.SpecMismatch) as raised_mismatch:
            realization.accept(
                bad_doc,
                sha256=digest,
                world_id=req_id,
                content_version="0.1.0",
            )
        assert raised_mismatch.value.reason == "unregistered"

    # Empty custom root with mismatched undeclared identities also preserves doc identity.
    with pytest.raises(realization.SpecMismatch) as raised_empty:
        realization.accept(
            future,
            sha256=digest,
            world_id="other-world",
            content_version="0.1.0",
            root=tmp_path,
        )
    assert raised_empty.value.expected == {
        "id": "other-world",
        "version": "0.1.0",
        "format": None,
    }
    assert raised_empty.value.received == {
        "id": "phase-c-future-world",
        "version": "0.1.0",
        "format": realization.FORMAT_04,
    }
    empty_msg = str(raised_empty.value)
    assert "no registered realization" in empty_msg
    assert str(tmp_path) in empty_msg
    assert "format None" not in empty_msg
    assert "translate(document" not in empty_msg

    # Explicit 0.1 and 0.3 realizations cannot be bypassed by declaring format 0.4.
    for pinned_id, pinned_ver in (
        ("hallway-open", "0.1.0"),
        ("hallway-open", "0.2.0"),
        ("hallway-corner", "0.3.0"),
    ):
        drift = copy.deepcopy(future)
        drift["id"] = pinned_id
        drift["content_version"] = pinned_ver
        with pytest.raises(realization.SpecMismatch):
            realization.accept(
                drift,
                sha256=digest,
                world_id=pinned_id,
                content_version=pinned_ver,
            )

    # Non-0.4 unknown specs stay refused with accurate unregistered wording.
    non_04 = copy.deepcopy(future)
    non_04["format"] = "livingproof-world/0.3"
    with pytest.raises(realization.SpecMismatch) as raised_non_04:
        realization.accept(
            non_04,
            sha256=digest,
            world_id="phase-c-future-world",
            content_version="0.1.0",
        )
    non_04_msg = str(raised_non_04.value)
    assert "no registered realization" in non_04_msg
    assert "livingproof-world/0.3" in non_04_msg
    assert "format None" not in non_04_msg
    assert "translate(document" not in non_04_msg

    # Custom root without matching realization stays refused even for 0.4.
    with pytest.raises(realization.SpecMismatch):
        realization.accept(
            future,
            sha256=digest,
            world_id="phase-c-future-world",
            content_version="0.1.0",
            root=tmp_path,
        )


def test_accept_spec_mismatch_identity_cases(tmp_path: Path):
    document, digest = _load_fixture("coaming-and-thresholds.json")
    doc = copy.deepcopy(document)
    doc["id"] = "doc-world"
    doc["content_version"] = "0.2.0"

    def write_realization(root: Path, filename: str, world_id: object, version: object):
        root.mkdir(parents=True, exist_ok=True)
        payload = realization.default_realization(
            world_id, version, world_format=realization.FORMAT_04
        )
        (root / filename).write_text(json.dumps(payload), encoding="utf-8")

    # Case (d): single declared realization matches neither request nor doc;
    # received preserves the document identity instead of rewriting to request.
    single_root = tmp_path / "single"
    write_realization(single_root, "only.gazebo.json", "declared-only", "0.1.0")
    with pytest.raises(realization.SpecMismatch) as raised_d:
        realization.accept(
            doc,
            sha256=digest,
            world_id="requested-world",
            content_version="0.9.0",
            root=single_root,
        )
    assert raised_d.value.expected == {
        "id": "declared-only",
        "version": "0.1.0",
        "format": realization.FORMAT_04,
    }
    assert raised_d.value.received == {
        "id": "doc-world",
        "version": "0.2.0",
        "format": realization.FORMAT_04,
    }

    # Case (b): single declared realization matches the document, request differs;
    # received reports the mismatched request identity.
    doc_match_root = tmp_path / "doc-match"
    write_realization(doc_match_root, "doc.gazebo.json", "doc-world", "0.2.0")
    with pytest.raises(realization.SpecMismatch) as raised_b:
        realization.accept(
            doc,
            sha256=digest,
            world_id="requested-world",
            content_version="0.9.0",
            root=doc_match_root,
        )
    assert raised_b.value.expected == {
        "id": "doc-world",
        "version": "0.2.0",
        "format": realization.FORMAT_04,
    }
    assert raised_b.value.received == {
        "id": "requested-world",
        "version": "0.9.0",
        "format": realization.FORMAT_04,
    }

    # Case (e): duplicate realizations declared for the requested identity.
    dup_req_root = tmp_path / "dup-req"
    write_realization(dup_req_root, "a.gazebo.json", "requested-world", "0.9.0")
    write_realization(dup_req_root, "b.gazebo.json", "requested-world", "0.9.0")
    with pytest.raises(realization.SpecMismatch) as raised_e:
        realization.accept(
            doc,
            sha256=digest,
            world_id="requested-world",
            content_version="0.9.0",
            root=dup_req_root,
        )
    assert raised_e.value.expected == {
        "id": "requested-world",
        "version": "0.9.0",
        "format": None,
    }
    assert raised_e.value.received == {
        "id": "doc-world",
        "version": "0.2.0",
        "format": realization.FORMAT_04,
    }
    e_msg = str(raised_e.value)
    assert "duplicate realization files" in e_msg
    assert "no registered realization" not in e_msg
    assert "add a matching" not in e_msg
    assert str(dup_req_root) in e_msg

    # Case (f): duplicate realizations declared for the document identity, none for
    # request.
    dup_doc_root = tmp_path / "dup-doc"
    write_realization(dup_doc_root, "a.gazebo.json", "doc-world", "0.2.0")
    write_realization(dup_doc_root, "b.gazebo.json", "doc-world", "0.2.0")
    with pytest.raises(realization.SpecMismatch) as raised_f:
        realization.accept(
            doc,
            sha256=digest,
            world_id="requested-world",
            content_version="0.9.0",
            root=dup_doc_root,
        )
    assert raised_f.value.expected == {
        "id": "requested-world",
        "version": "0.9.0",
        "format": None,
    }
    assert raised_f.value.received == {
        "id": "doc-world",
        "version": "0.2.0",
        "format": realization.FORMAT_04,
    }
    f_msg = str(raised_f.value)
    assert "duplicate realization files" in f_msg
    assert "received world spec" in f_msg
    assert "requested id 'requested-world'" in f_msg
    assert "no registered realization" not in f_msg
    assert "add a matching" not in f_msg
    assert str(dup_doc_root) in f_msg

    # Malformed realization missing world_format or with null world_format reports
    # invalid_format rather than claiming no realization is registered.
    for case_name, bad_payload in (
        ("missing-fmt", {"world_id": "requested-world", "world_version": "0.9.0"}),
        (
            "null-fmt",
            {
                "world_id": "requested-world",
                "world_version": "0.9.0",
                "world_format": None,
            },
        ),
    ):
        bad_root = tmp_path / case_name
        bad_root.mkdir()
        (bad_root / "bad.gazebo.json").write_text(json.dumps(bad_payload))
        with pytest.raises(realization.SpecMismatch) as raised_fmt:
            realization.accept(
                doc,
                sha256=digest,
                world_id="requested-world",
                content_version="0.9.0",
                root=bad_root,
            )
        fmt_msg = str(raised_fmt.value)
        assert "missing or invalid world_format" in fmt_msg
        assert "no registered realization" not in fmt_msg
        assert "add a matching" not in fmt_msg
        assert str(bad_root) in fmt_msg

    # Case (a): request matches a declared realization (with >= 2 declared), document
    # differs; expected names the requested realization and received keeps the doc.
    req_match_root = tmp_path / "req-match"
    write_realization(req_match_root, "req.gazebo.json", "requested-world", "0.9.0")
    write_realization(req_match_root, "other.gazebo.json", "other-world", "0.1.0")
    with pytest.raises(realization.SpecMismatch) as raised_a:
        realization.accept(
            doc,
            sha256=digest,
            world_id="requested-world",
            content_version="0.9.0",
            root=req_match_root,
        )
    assert raised_a.value.expected == {
        "id": "requested-world",
        "version": "0.9.0",
        "format": realization.FORMAT_04,
    }
    assert raised_a.value.received == {
        "id": "doc-world",
        "version": "0.2.0",
        "format": realization.FORMAT_04,
    }

    # Case (c): >= 2 declared realizations where document matches a unique one and
    # request matches none; expected names the doc's realization and received reports
    # the mismatched request.
    multi_doc_root = tmp_path / "multi-doc"
    write_realization(multi_doc_root, "doc.gazebo.json", "doc-world", "0.2.0")
    write_realization(multi_doc_root, "other.gazebo.json", "other-world", "0.1.0")
    with pytest.raises(realization.SpecMismatch) as raised_c:
        realization.accept(
            doc,
            sha256=digest,
            world_id="requested-world",
            content_version="0.9.0",
            root=multi_doc_root,
        )
    assert raised_c.value.expected == {
        "id": "doc-world",
        "version": "0.2.0",
        "format": realization.FORMAT_04,
    }
    assert raised_c.value.received == {
        "id": "requested-world",
        "version": "0.9.0",
        "format": realization.FORMAT_04,
    }

    # Format drift combined with request mismatch exposes both the declared format
    # and the drifted format alongside the mismatched request identity.
    drift_doc = copy.deepcopy(doc)
    drift_doc["id"] = "hallway-open"
    drift_doc["content_version"] = "0.1.0"
    with pytest.raises(realization.SpecMismatch) as raised_drift:
        realization.accept(
            drift_doc,
            sha256=digest,
            world_id="requested-world",
            content_version="0.9.0",
        )
    assert raised_drift.value.expected == {
        "id": "hallway-open",
        "version": "0.1.0",
        "format": realization.SUPPORTED_FORMAT,
    }
    assert raised_drift.value.received == {
        "id": "requested-world",
        "version": "0.9.0",
        "format": realization.FORMAT_04,
    }

    # Non-string realization metadata cannot match, and bool/int values (True/1,
    # False/0) never equate in identity matching or SpecMismatch rewriting.
    for int_id, bool_id in ((1, True), (0, False)):
        nonstr_root = tmp_path / f"nonstr-{int_id}"
        write_realization(nonstr_root, "int.gazebo.json", int_id, "0.1.0")
        int_doc = copy.deepcopy(doc)
        int_doc["id"] = int_id
        int_doc["content_version"] = "0.1.0"
        bool_doc = copy.deepcopy(doc)
        bool_doc["id"] = bool_id
        bool_doc["content_version"] = "0.1.0"

        with pytest.raises(realization.SpecMismatch) as raised_int:
            realization.accept(
                int_doc,
                sha256=digest,
                world_id=int_id,
                content_version="0.1.0",
                root=nonstr_root,
            )
        assert type(raised_int.value.expected["id"]) is int
        assert raised_int.value.expected["id"] == int_id
        assert type(raised_int.value.received["id"]) is int
        assert raised_int.value.received["id"] == int_id

        with pytest.raises(realization.SpecMismatch) as raised_bool_match:
            realization.accept(
                bool_doc,
                sha256=digest,
                world_id=bool_id,
                content_version="0.1.0",
                root=nonstr_root,
            )
        assert type(raised_bool_match.value.expected["id"]) is int
        assert raised_bool_match.value.expected["id"] == int_id
        assert type(raised_bool_match.value.received["id"]) is bool
        assert raised_bool_match.value.received["id"] is bool_id

        with pytest.raises(realization.SpecMismatch) as raised_bool_doc:
            realization.accept(
                bool_doc,
                sha256=digest,
                world_id=int_id,
                content_version="0.1.0",
                root=nonstr_root,
            )
        assert type(raised_bool_doc.value.expected["id"]) is int
        assert raised_bool_doc.value.expected["id"] == int_id
        assert type(raised_bool_doc.value.received["id"]) is bool
        assert raised_bool_doc.value.received["id"] is bool_id

        # Dual direction: bool realization matches bool_doc while int_id is requested;
        # expected keeps bool_id and received rewrites to int_id.
        bool_root = tmp_path / f"bool-decl-{int_id}"
        write_realization(bool_root, "bool.gazebo.json", bool_id, "0.1.0")
        with pytest.raises(realization.SpecMismatch) as raised_dual:
            realization.accept(
                bool_doc,
                sha256=digest,
                world_id=int_id,
                content_version="0.1.0",
                root=bool_root,
            )
        assert type(raised_dual.value.expected["id"]) is bool
        assert raised_dual.value.expected["id"] is bool_id
        assert type(raised_dual.value.received["id"]) is int
        assert raised_dual.value.received["id"] == int_id

        # With a second declared file, bool_doc + bool request must not match int_id.
        write_realization(nonstr_root, "other.gazebo.json", "other-world", "0.1.0")
        with pytest.raises(realization.SpecMismatch) as raised_multi_bool:
            realization.accept(
                bool_doc,
                sha256=digest,
                world_id=bool_id,
                content_version="0.1.0",
                root=nonstr_root,
            )
        assert raised_multi_bool.value.expected == {
            "id": bool_id,
            "version": "0.1.0",
            "format": None,
        }
        assert type(raised_multi_bool.value.expected["id"]) is bool
        assert type(raised_multi_bool.value.received["id"]) is bool
        assert raised_multi_bool.value.received["id"] is bool_id

        # supported() also rejects bool/int identity mismatches directly.
        int_ext = realization.default_realization(
            int_id, "0.1.0", world_format=realization.FORMAT_04
        )
        with pytest.raises(
            realization.Unsupported,
            match="extension written for another world, version, or format",
        ):
            realization.supported(bool_doc, int_ext)

    # Nested containers containing bool/int values never equate in _declared_expected.
    list_root = tmp_path / "list-nonstr"
    write_realization(list_root, "int.gazebo.json", [1], "0.1.0")
    write_realization(list_root, "other.gazebo.json", "other-world", "0.1.0")
    bool_list_doc = copy.deepcopy(doc)
    bool_list_doc["id"] = [True]
    bool_list_doc["content_version"] = "0.1.0"
    with pytest.raises(realization.SpecMismatch) as raised_list:
        realization.accept(
            bool_list_doc,
            sha256=digest,
            world_id=[True],
            content_version="0.1.0",
            root=list_root,
        )
    assert raised_list.value.expected == {
        "id": [True],
        "version": "0.1.0",
        "format": None,
    }
    assert type(raised_list.value.expected["id"][0]) is bool
    assert raised_list.value.expected["id"][0] is True
    assert type(raised_list.value.received["id"][0]) is bool
    assert raised_list.value.received["id"][0] is True

    # str subclasses with custom __eq__ cannot bypass exact-type identity checks.
    class AlwaysEqualStr(str):
        def __eq__(self, other: object) -> bool:
            return True

        def __ne__(self, other: object) -> bool:
            return False

    evil_doc = copy.deepcopy(doc)
    evil_doc["id"] = AlwaysEqualStr("doc-world")
    evil_doc["content_version"] = "0.1.0"
    with pytest.raises(realization.SpecMismatch):
        realization.accept(
            evil_doc,
            sha256=digest,
            world_id=AlwaysEqualStr("other-world"),
            content_version="0.1.0",
        )
    evil_ext = realization.default_realization(
        AlwaysEqualStr("other-world"), "0.1.0", world_format=realization.FORMAT_04
    )
    with pytest.raises(
        realization.Unsupported,
        match="extension written for another world, version, or format",
    ):
        realization.supported(evil_doc, evil_ext)


def test_geometry_bounds_overflow_and_max_ramp_steps_refused():
    # Base/raised box horizontal overflow on 0.4.
    coaming_doc, _ = _load_fixture("coaming-and-thresholds.json")
    ext_04 = realization.default_realization(
        coaming_doc["id"],
        coaming_doc["content_version"],
        world_format=realization.FORMAT_04,
    )
    bad_box = copy.deepcopy(coaming_doc)
    bad_box["geometry"][0]["centre"] = [1.7e308, 0.0, 0.1]
    bad_box["geometry"][0]["size"] = [1.7e308, 0.5, 0.2]
    with pytest.raises(realization.Unsupported, match="overflow finite floats"):
        realization.supported(bad_box, ext_04)

    # Box horizontal overflow on 0.1.
    open_doc = json.loads((OPEN_01 / "world.json").read_text(encoding="utf-8"))
    ext_01 = realization.default_realization(
        open_doc["id"],
        open_doc["content_version"],
        world_format=realization.SUPPORTED_FORMAT,
    )
    bad_01 = copy.deepcopy(open_doc)
    bad_01["geometry"][0]["centre"] = [1.7e308, 0.0, -0.05]
    bad_01["geometry"][0]["size"] = [1.7e308, 2.0, 0.1]
    with pytest.raises(realization.Unsupported, match="overflow finite floats"):
        realization.supported(bad_01, ext_01)

    # Pitched ramp horizontal corner overflow.
    ramp_doc, _ = _load_fixture("pitched-ramp.json")
    ext_ramp = realization.default_realization(
        ramp_doc["id"],
        ramp_doc["content_version"],
        world_format=realization.FORMAT_04,
    )
    bad_pitched = copy.deepcopy(ramp_doc)
    ramp = next(g for g in bad_pitched["geometry"] if g["role"] == "ramp")
    ramp["centre"] = [1.7e308, 0.0, ramp["centre"][2]]
    ramp["size"] = [1.0, 1.7e308, ramp["size"][2]]
    with pytest.raises(realization.Unsupported, match="corners overflow finite floats"):
        realization.supported(bad_pitched, ext_ramp)

    # Stepped ramp horizontal overflow.
    steps_doc, _ = _load_fixture("stepped-ramp.json")
    ext_steps = realization.default_realization(
        steps_doc["id"],
        steps_doc["content_version"],
        world_format=realization.FORMAT_04,
    )
    bad_step_pos = copy.deepcopy(steps_doc)
    stepped = next(g for g in bad_step_pos["geometry"] if g["role"] == "ramp")
    stepped["centre"] = [0.0, 1.7e308, 0.15]
    stepped["size"] = [1.0, 1.7e308, 0.3]
    with pytest.raises(realization.Unsupported, match="overflow finite floats"):
        realization.supported(bad_step_pos, ext_steps)

    # Stepped ramp unbounded steps count rejected; exact MAX_RAMP_STEPS accepted.
    for too_many in (realization.MAX_RAMP_STEPS + 1, 10**12):
        bad_count = copy.deepcopy(steps_doc)
        stepped = next(g for g in bad_count["geometry"] if g["role"] == "ramp")
        stepped["steps"] = too_many
        with pytest.raises(realization.Unsupported, match="steps"):
            realization.supported(bad_count, ext_steps)

    # Stepped ramp subnormal underflow rejected (run/rise rounds to 0.0).
    subnormal = copy.deepcopy(steps_doc)
    stepped_sub = next(g for g in subnormal["geometry"] if g["role"] == "ramp")
    stepped_sub["size"] = [1.0, 5e-324, 0.3]
    stepped_sub["steps"] = 2
    with pytest.raises(realization.Unsupported, match="underflow"):
        realization.supported(subnormal, ext_steps)

    # int subclass overriding comparisons cannot bypass MAX_RAMP_STEPS.
    class EvilInt(int):
        def __lt__(self, other: object) -> bool:
            return False

        def __gt__(self, other: object) -> bool:
            return False

    evil_steps = copy.deepcopy(steps_doc)
    next(g for g in evil_steps["geometry"] if g["role"] == "ramp")["steps"] = EvilInt(
        realization.MAX_RAMP_STEPS + 1
    )
    with pytest.raises(realization.Unsupported, match="steps"):
        realization.supported(evil_steps, ext_steps)

    max_ok = copy.deepcopy(steps_doc)
    stepped_ok = next(g for g in max_ok["geometry"] if g["role"] == "ramp")
    stepped_ok["steps"] = realization.MAX_RAMP_STEPS
    sdf = realization.to_sdf(max_ok, ext_steps)
    assert f'name="step-{realization.MAX_RAMP_STEPS}"' in sdf


def test_duplicate_place_link_names_refused():
    doc, _ = _load_fixture("stairs-and-landing.json")
    ext = realization.default_realization(
        doc["id"], doc["content_version"], world_format=realization.FORMAT_04
    )
    region = next(p for p in doc["places"] if p["type"] == "region")
    polyline = next(p for p in doc["places"] if p["type"] == "polyline")
    for colliding_name in (
        f"region-visual--{region['name']}",
        f"{region['name']}--min",
        f"{polyline['name']}--0",
    ):
        bad = copy.deepcopy(doc)
        bad["places"].append(
            {
                "name": colliding_name,
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
            }
        )
        with pytest.raises(realization.Unsupported, match="place link name"):
            realization.supported(bad, ext)


def test_sdf_records_world_provenance_comment(tmp_path: Path):
    import re

    def extract_provenance(sdf: str) -> dict:
        matches = re.findall(r"<!-- livingproof:world (\{.*?\}) -->", sdf)
        assert len(matches) == 1, matches
        return json.loads(matches[0])

    doc, digest = _load_fixture("pitched-ramp.json")
    sdf = _translate_04(tmp_path, doc, digest)
    assert extract_provenance(sdf) == {
        "world_id": doc["id"],
        "world_version": doc["content_version"],
        "world_format": doc["format"],
        "sha256": digest,
    }
    ext = realization.default_realization(
        doc["id"], doc["content_version"], world_format=realization.FORMAT_04
    )
    direct = realization.to_sdf(doc, ext)
    assert extract_provenance(direct) == {
        "world_id": doc["id"],
        "world_version": doc["content_version"],
        "world_format": doc["format"],
    }
    cam_sdf = realization.to_sdf(doc, ext, cameras='<model name="cam"/>')
    assert cam_sdf.index("<gravity>") < cam_sdf.index("gz-sim-sensors-system")
    with pytest.raises(realization.SpecError):
        realization.to_sdf(doc, ext, sha256="not-a-sha")

    # "--" and DEL in world_id are JSON-escaped inside the provenance comment.
    dash_doc = copy.deepcopy(doc)
    dash_doc["id"] = "ramp--edge\x7fcase"
    dash_ext = realization.default_realization(
        dash_doc["id"], dash_doc["content_version"], world_format=realization.FORMAT_04
    )
    dash_sdf = realization.to_sdf(dash_doc, dash_ext, sha256=digest)
    raw_comment = re.findall(r"<!-- livingproof:world (\{.*?\}) -->", dash_sdf)
    assert len(raw_comment) == 1
    assert "\x7f" not in raw_comment[0]
    assert "\\u007f" in raw_comment[0]
    ET.fromstring(dash_sdf)
    assert json.loads(raw_comment[0])["world_id"] == "ramp--edge\x7fcase"

    # Legacy 0.1 worlds keep byte-identical SDF (no provenance comment) and Sensors order.
    open_doc = json.loads((OPEN_01 / "world.json").read_text(encoding="utf-8"))
    open_ext = realization.default_realization(
        open_doc["id"],
        open_doc["content_version"],
        world_format=realization.SUPPORTED_FORMAT,
    )
    open_sdf = realization.to_sdf(open_doc, open_ext, cameras='<model name="cam"/>')
    assert "livingproof:world" not in open_sdf
    assert open_sdf.index("<gravity>") < open_sdf.index("gz-sim-sensors-system")


def test_always_equal_str_cannot_bypass_format_or_units():
    class AlwaysEqualStr(str):
        def __eq__(self, other: object) -> bool:
            return True

        def __ne__(self, other: object) -> bool:
            return False

    doc, _ = _load_fixture("coaming-and-thresholds.json")
    raw = json.dumps(doc).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()

    bad_format_doc = copy.deepcopy(doc)
    bad_format_doc["id"] = "synthetic-always-equal-format"
    bad_format_doc["format"] = AlwaysEqualStr("livingproof-world/0.5")
    with pytest.raises(realization.SpecMismatch):
        realization.accept(
            bad_format_doc,
            sha256=digest,
            world_id="synthetic-always-equal-format",
            content_version=bad_format_doc["content_version"],
        )

    ext = realization.default_realization(
        doc["id"], doc["content_version"], world_format=realization.FORMAT_04
    )
    with pytest.raises(realization.Unsupported, match="world format"):
        realization.supported(
            {**doc, "format": AlwaysEqualStr("livingproof-world/0.5")}, ext
        )
    with pytest.raises(realization.Unsupported, match="units"):
        realization.supported({**doc, "units": AlwaysEqualStr("cm")}, ext)

    # str subclasses cannot bypass role, type, axis, uphill, engine, or sha256.
    bad_role = copy.deepcopy(doc)
    bad_role["geometry"][0]["role"] = AlwaysEqualStr("kerb")
    with pytest.raises(realization.Unsupported, match="role"):
        realization.supported(bad_role, ext)

    bad_type = copy.deepcopy(doc)
    bad_type["geometry"][0]["type"] = AlwaysEqualStr("mesh")
    with pytest.raises(realization.Unsupported, match="type"):
        realization.supported(bad_type, ext)

    steps_doc, _ = _load_fixture("stepped-ramp.json")
    steps_ext = realization.default_realization(
        steps_doc["id"],
        steps_doc["content_version"],
        world_format=realization.FORMAT_04,
    )
    bad_axis = copy.deepcopy(steps_doc)
    next(g for g in bad_axis["geometry"] if g["role"] == "ramp")["axis"] = (
        AlwaysEqualStr("z")
    )
    with pytest.raises(realization.Unsupported, match="axis"):
        realization.supported(bad_axis, steps_ext)

    bad_uphill = copy.deepcopy(steps_doc)
    next(g for g in bad_uphill["geometry"] if g["role"] == "ramp")["uphill"] = (
        AlwaysEqualStr("?")
    )
    with pytest.raises(realization.Unsupported, match="uphill"):
        realization.supported(bad_uphill, steps_ext)

    bad_engine_ext = copy.deepcopy(ext)
    bad_engine_ext["physics"]["engine"] = AlwaysEqualStr("bullet")
    with pytest.raises(realization.Unsupported, match="physics engine"):
        realization.supported(doc, bad_engine_ext)

    class DigestSubclass(str):
        pass

    with pytest.raises(realization.SpecError):
        realization.to_sdf(doc, ext, sha256=DigestSubclass(digest))

    int_doc = {**doc, "id": 123}
    int_ext = realization.default_realization(
        123, doc["content_version"], world_format=realization.FORMAT_04
    )
    with pytest.raises(realization.Unsupported, match="non-empty strings"):
        realization.supported(int_doc, int_ext)


def test_supported_refuses_subclass_names_missing_identity_and_subclass_zero():
    class NeverEqualStr(str):
        def __eq__(self, other: object) -> bool:
            return False

        def __hash__(self) -> int:
            return id(self)

    class AlwaysEqualStr(str):
        def __eq__(self, other: object) -> bool:
            return True

        def __ne__(self, other: object) -> bool:
            return False

    class EvilZero(int):
        def __eq__(self, other: object) -> bool:
            return other == 0

        def __ne__(self, other: object) -> bool:
            return other != 0

        def __float__(self) -> float:
            return 0.01

    doc_01 = {
        "format": realization.SUPPORTED_FORMAT,
        "id": "hallway-open",
        "content_version": "0.1.0",
        "units": "m",
        "geometry": [
            {
                "name": "floor",
                "type": "box",
                "role": "floor",
                "centre": [0.0, 0.0, -0.05],
                "size": [4.0, 2.0, 0.1],
            }
        ],
        "places": [
            {
                "name": "spawn",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
            }
        ],
    }
    ext_01 = realization.default_realization(
        "hallway-open", "0.1.0", world_format=realization.SUPPORTED_FORMAT
    )
    realization.supported(doc_01, ext_01)

    q_doc = copy.deepcopy(doc_01)
    q_doc["id"] = "?"
    q_literal_ext = copy.deepcopy(ext_01)
    q_literal_ext["world_id"] = "?"
    realization.supported(q_doc, q_literal_ext)

    for bad_name in (NeverEqualStr("floor"), AlwaysEqualStr("not-reserved")):
        bad_doc = copy.deepcopy(doc_01)
        bad_doc["geometry"].append(
            {
                "name": bad_name,
                "type": "box",
                "role": "wall",
                "centre": [0.0, 1.0, 0.5],
                "size": [4.0, 0.1, 1.0],
            }
        )
        with pytest.raises(
            realization.Unsupported, match="geometry name must be a non-empty string"
        ):
            realization.supported(bad_doc, ext_01)

    doc_04, _ = _load_fixture("coaming-and-thresholds.json")
    ext_04 = realization.default_realization(
        doc_04["id"], doc_04["content_version"], world_format=realization.FORMAT_04
    )
    bad_04 = copy.deepcopy(doc_04)
    bad_04["geometry"][0]["name"] = NeverEqualStr("floor")
    with pytest.raises(
        realization.Unsupported, match="geometry name must be a non-empty string"
    ):
        realization.supported(bad_04, ext_04)

    for missing_key, ext_key in (
        ("id", "world_id"),
        ("content_version", "world_version"),
    ):
        missing_doc = copy.deepcopy(doc_01)
        del missing_doc[missing_key]
        q_ext = copy.deepcopy(ext_01)
        q_ext[ext_key] = "?"
        with pytest.raises(realization.Unsupported, match="non-empty strings"):
            realization.supported(missing_doc, q_ext)

    for field in ("min_depth", "soft_cfm"):
        evil_ext = copy.deepcopy(ext_01)
        evil_ext["surface"][field] = EvilZero(0)
        with pytest.raises(realization.Unsupported, match=f"surface.{field}"):
            realization.supported(doc_01, evil_ext)


def test_0_4_run_with_robot_contacts_in_gazebo(tmp_path: Path, monkeypatch):
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    from livingproof_sim_gazebo.simulator import GazeboSimulator

    def make_robot_cfg(tag: str, geom_xml: str, base_z: float) -> dict:
        mjcf = f"""<mujoco model="drop-bot-{tag}">
      <compiler angle="radian"/>
      <worldbody>
        <body name="base" pos="0 0 {base_z}">
          <freejoint name="root"/>
          <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
          {geom_xml}
          <site name="imu" pos="0 0 0"/>
          <body name="nub" pos="0 0 0.02">
            <inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
            <joint name="j" type="hinge" axis="0 1 0" range="-0.5 0.5"/>
          </body>
        </body>
      </worldbody>
      <actuator>
        <position name="a" joint="j" kp="5" forcerange="-2 2" inheritrange="1"/>
      </actuator>
      <sensor>
        <gyro site="imu" name="gyro"/>
      </sensor>
    </mujoco>"""
        xml_path = tmp_path / f"drop_bot_{tag}.xml"
        xml_path.write_text(mjcf, encoding="utf-8")
        return {
            "format": "mjcf",
            "path": str(xml_path),
            "sha256": hashlib.sha256(xml_path.read_bytes()).hexdigest(),
            "base_body": "base",
            "keyframe": None,
            "actuators": ["a"],
            "sensors": ["gyro"],
            "control_dt_s": 0.02,
        }

    sphere_cfg = make_robot_cfg(
        "sphere",
        '<geom name="body" type="sphere" size="0.05" contype="0" conaffinity="1"/>',
        0.055,
    )
    box_cfg = make_robot_cfg(
        "box",
        '<geom name="body" type="box" size="0.05 0.05 0.05" contype="0" conaffinity="1"/>',
        0.055,
    )
    capsule_cfg = make_robot_cfg(
        "capsule",
        '<geom name="body" type="capsule" size="0.05 0.06" quat="0.7071068 0.7071068 0 0" contype="0" conaffinity="1"/>',
        0.055,
    )

    class _ModelRef:
        def __init__(self, cfg: dict) -> None:
            self._cfg = cfg

        def to_config(self):
            return copy.deepcopy(self._cfg)

    class _HoldRobot:
        def __init__(self, cfg: dict) -> None:
            self._cfg = cfg

        def model(self):
            return _ModelRef(self._cfg)

        def control(self, sensors, command):
            return {"a": 0.0}

    orig_accept = realization.accept

    def accept_from_tmp(document, *, sha256, world_id, content_version, root=tmp_path):
        return orig_accept(
            document,
            sha256=sha256,
            world_id=world_id,
            content_version=content_version,
            root=tmp_path,
        )

    monkeypatch.setattr(realization, "accept", accept_from_tmp)
    ramp_doc, _ = _load_fixture("pitched-ramp.json")
    ramp = next(g for g in ramp_doc["geometry"] if g["name"] == "ramp-1")
    theta = math.radians(ramp["pitch_deg"])
    ramp_top_y = ramp["centre"][1] - 0.5 * ramp["size"][2] * math.sin(theta)
    ramp_top_z = ramp["centre"][2] + 0.5 * ramp["size"][2] * math.cos(theta)
    decline_doc, _ = _load_fixture("ramp-decline.json")
    decline = next(g for g in decline_doc["geometry"] if g["name"] == "ramp-down-1")
    decline_theta = math.radians(decline["pitch_deg"])
    decline_top_x = decline["centre"][0] - 0.5 * decline["size"][2] * math.sin(
        decline_theta
    )
    decline_top_z = decline["centre"][2] + 0.5 * decline["size"][2] * math.cos(
        decline_theta
    )
    cases = [
        (
            "coaming-and-thresholds.json",
            "spawn-coaming",
            [-2.0, 0.0, 0.3],
            "coaming-1",
            sphere_cfg,
        ),
        (
            "coaming-and-thresholds.json",
            "spawn-threshold",
            [-1.2, 0.0, 0.05],
            "threshold-1",
            sphere_cfg,
        ),
        ("obstacles.json", "spawn-crate", [-1.8, 0.4, 0.4], "crate-1", sphere_cfg),
        ("stairs-and-landing.json", "spawn-north", None, "landing-1", sphere_cfg),
        (
            "pitched-ramp.json",
            "spawn-ramp",
            [0.0, ramp_top_y, ramp_top_z],
            "ramp-1",
            sphere_cfg,
        ),
        (
            "ramp-decline.json",
            "spawn-decline",
            [decline_top_x, 0.0, decline_top_z],
            "ramp-down-1",
            sphere_cfg,
        ),
        (
            "stepped-ramp.json",
            "spawn-stepped",
            [0.0, 1.85, 0.255],
            "ramp-steps-1",
            sphere_cfg,
        ),
        ("obstacles.json", "spawn-crate-box", [-1.8, 0.4, 0.4], "crate-1", box_cfg),
        (
            "stepped-ramp.json",
            "spawn-stepped-cap",
            [0.0, 1.85, 0.255],
            "ramp-steps-1",
            capsule_cfg,
        ),
    ]
    for fixture_name, start_name, custom_pos, expected_geom, robot_cfg in cases:
        document, _ = _load_fixture(fixture_name)
        document = copy.deepcopy(document)
        wall_names = {
            g["name"] for g in document["geometry"] if g.get("role") == "wall"
        }
        if custom_pos is not None:
            document["places"].append(
                {
                    "name": start_name,
                    "type": "pose",
                    "position": custom_pos,
                    "yaw_deg": 0.0,
                }
            )
        digest = hashlib.sha256(json.dumps(document).encode("utf-8")).hexdigest()
        _write_realization(tmp_path, document)
        sim = GazeboSimulator()
        try:
            sim.setup(
                {
                    "trial": "drop-04",
                    "world": {"spec": document, "sha256": digest},
                    "robot": "drop-bot",
                    "robot_model": robot_cfg,
                    "start": start_name,
                }
            )
            observations = sim.run_with_robot(
                {"name": "drop-04", "steps": 6}, _HoldRobot(robot_cfg)
            )
        finally:
            sim.stop()
        assert len(observations) == 7
        contacts = [c for obs in observations[1:] for c in obs.values["contacts"]]
        contact_names = {
            c["geom_a"] if c["geom_b"] == "body" else c["geom_b"] for c in contacts
        }
        assert expected_geom in contact_names, (fixture_name, start_name, contact_names)
        assert not any(n.startswith(f"{expected_geom}-step-") for n in contact_names)
        assert all(c["depth"] >= 0.0 for c in contacts)
        wall_hits = sorted(contact_names & wall_names)
        assert wall_hits == [], (fixture_name, start_name, wall_hits)


def test_distance_overflow_stepped_ramp_collapse_and_exact_str_checks():
    far_box = {"centre": [1e200, 0.0, 0.0], "size": [1.0, 1.0, 1.0]}
    dist = realization.point_box_distance([0.0, 0.0, 0.0], far_box)
    assert math.isfinite(dist) and dist == pytest.approx(1e200)
    seg_dist = realization.segment_box_distance(
        [0.0, 0.0, 0.0], [0.0, 1e200, 0.0], far_box
    )
    assert math.isfinite(seg_dist) and seg_dist == pytest.approx(1e200)
    unit_box = {"centre": [0.0, 0.0, 0.0], "size": [2.0, 2.0, 2.0]}
    assert (
        realization.segment_box_distance([0.0, 0.0, 0.0], [0.0, 0.0, 0.0], unit_box)
        == 0.0
    )
    sub_box = {"centre": [2e-320, 0.0, 0.0], "size": [2e-320, 2e-320, 2e-320]}
    sub_dist = realization.segment_box_distance(
        [0.0, 0.0, 0.0], [0.0, 1e-320, 0.0], sub_box
    )
    assert math.isfinite(sub_dist) and sub_dist == pytest.approx(1e-320, abs=0.0)
    assert (
        realization.boxes_reached(
            [{"x": 0.0, "y": 0.0, "z": 0.0}],
            {"far": {"min": [1e200 - 0.5, -0.5, -0.5], "max": [1e200 + 0.5, 0.5, 0.5]}},
            0.1,
            0.01,
        )
        == []
    )

    doc, _ = _load_fixture("stairs-and-landing.json")
    ext = realization.default_realization(doc["id"], doc["content_version"])

    for axis, centre, uphill in (
        ("x", [1e16, 0.0, 0.1], "+"),
        ("y", [0.0, 1e16, 0.1], "-"),
    ):
        collapsed = copy.deepcopy(doc)
        collapsed["geometry"].append(
            {
                "name": "collapsed-ramp",
                "type": "steps",
                "role": "ramp",
                "centre": centre,
                "size": [1.0, 1.0, 0.2],
                "axis": axis,
                "steps": 2,
                "uphill": uphill,
            }
        )
        with pytest.raises(realization.Unsupported, match="collapse"):
            realization.supported(collapsed, ext)

    class AlwaysEqualStr(str):
        def __eq__(self, other: object) -> bool:
            return True

        def __ne__(self, other: object) -> bool:
            return False

    bad_place_name = copy.deepcopy(doc)
    bad_place_name["places"][0]["name"] = AlwaysEqualStr(doc["places"][0]["name"])
    with pytest.raises(realization.Unsupported, match="place name"):
        realization.supported(bad_place_name, ext)

    bad_place_type = copy.deepcopy(doc)
    bad_place_type["places"][0]["type"] = AlwaysEqualStr(doc["places"][0]["type"])
    with pytest.raises(realization.Unsupported, match="type"):
        realization.supported(bad_place_type, ext)

    bad_boundary_name = copy.deepcopy(doc)
    bad_boundary_name["boundaries"] = {
        "vertices": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
        "edges": [
            {"name": AlwaysEqualStr("e0"), "kind": "wall"},
            {"name": "e1", "kind": "wall"},
            {"name": "e2", "kind": "floor-edge"},
        ],
    }
    with pytest.raises(realization.Unsupported, match="name"):
        realization.supported(bad_boundary_name, ext)

    bad_boundary = copy.deepcopy(doc)
    bad_boundary["boundaries"] = {
        "vertices": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
        "edges": [
            {"name": "e0", "kind": AlwaysEqualStr("wall")},
            {"name": "e1", "kind": "wall"},
            {"name": "e2", "kind": "floor-edge"},
        ],
    }
    with pytest.raises(realization.Unsupported, match="kind"):
        realization.supported(bad_boundary, ext)

    bad_traversal = copy.deepcopy(doc)
    bad_traversal["traversals"][0]["name"] = AlwaysEqualStr(
        doc["traversals"][0]["name"]
    )
    with pytest.raises(realization.Unsupported, match="name"):
        realization.supported(bad_traversal, ext)

    bad_trav_ref = copy.deepcopy(doc)
    bad_trav_ref["traversals"][0]["start"] = AlwaysEqualStr(
        doc["traversals"][0]["start"]
    )
    with pytest.raises(realization.Unsupported, match="start"):
        realization.supported(bad_trav_ref, ext)

    assert realization._traversals_problem(bad_place_name) is not None


def test_segment_and_cylinder_overflow_ray_nan_stepped_bounds_and_escaping(
    monkeypatch, tmp_path: Path, capsys
):
    from livingproof_sim_gazebo import _robot_worker, screencast

    # 1. segment_box_distance overflow cases (including capsule contacts and pitched box).
    unit_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [2.0, 2.0, 2.0],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    assert (
        realization.segment_box_distance(
            [-1e308, 0.0, 0.0], [1e308, 0.0, 0.0], unit_box
        )
        == 0.0
    )
    assert (
        realization.segment_box_distance(
            [-1e308, 2.0, 0.0], [1e308, 2.0, 0.0], unit_box
        )
        == 1.0
    )
    shifted_box = {
        "centre": [-0.5e308, 0.0, 0.0],
        "size": [2.0, 2.0, 2.0],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    assert (
        realization.segment_box_distance(
            [-1e308, 2.0, 0.0], [1e308, 2.0, 0.0], shifted_box
        )
        == 1.0
    )
    half_angle = math.radians(45.0) * 0.5
    pitched_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [2.0, 2.0, 2.0],
        "quat": (math.cos(half_angle), 0.0, math.sin(half_angle), 0.0),
    }
    assert (
        realization.segment_box_distance(
            [-0.8e308, 0.0, 0.8e308], [0.8e308, 0.0, -0.8e308], pitched_box
        )
        == 0.0
    )
    assert (
        realization.segment_box_distance(
            [-0.3e308, 0.0, 0.3e308], [0.7e308, 0.0, -0.7e308], pitched_box
        )
        == 0.0
    )
    # Exact distance exceeding float64 max returns inf instead of OverflowError.
    assert (
        realization.segment_box_distance(
            [1e308, 0.0, 0.0],
            [1e308, 0.0, 0.0],
            {**unit_box, "centre": [-1e308, 0.0, 0.0]},
        )
        == math.inf
    )
    assert (
        realization.segment_box_distance(
            [-1e308, 1.5e308, 0.0],
            [1e308, 1.5e308, 0.0],
            {**unit_box, "centre": [0.0, -1e308, 0.0]},
        )
        == math.inf
    )
    # Non-finite inputs return NaN instead of crashing in Fraction.
    for bad_p0, bad_box in (
        ([math.nan, 0.0, 0.0], unit_box),
        ([math.inf, 0.0, 0.0], unit_box),
        ([0.0, 0.0, 0.0], {**unit_box, "size": [math.nan, 2.0, 2.0]}),
        ([0.0, 0.0, 0.0], {**unit_box, "quat": (math.inf, 0.0, 0.0, 0.0)}),
        ([0.0, 0.0, 0.0], {**unit_box, "centre": [math.nan, 0.0, 0.0]}),
    ):
        assert math.isnan(
            realization.segment_box_distance(bad_p0, [0.0, 0.0, 0.0], bad_box)
        )
    cap_half_angle = math.radians(90.0) * 0.5
    cap_quat = (math.cos(cap_half_angle), 0.0, math.sin(cap_half_angle), 0.0)
    cap_contacts = _robot_worker.compute_collider_contacts(
        [
            {
                "name": "huge_cap",
                "link": "base",
                "shape": "capsule",
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": list(cap_quat),
                "params": {"radius": 0.1, "length": 1.5e308},
            }
        ],
        {
            "base": {
                "pos": [0.0, 0.0, 0.0],
                "quat": [1.0, 0.0, 0.0, 0.0],
            }
        },
        [
            {
                "name": "floor",
                "type": "box",
                "role": "floor",
                "centre": [0.0, 0.0, -0.05],
                "size": [10.0, 10.0, 0.1],
            }
        ],
    )
    assert cap_contacts == [
        {"geom_a": "floor", "geom_b": "huge_cap", "depth": pytest.approx(0.1)}
    ]

    # 2. _convex_hull_2d and _closest_point_on_convex_2d_to_origin on huge boxes.
    assert _robot_worker._closest_point_on_convex_2d_to_origin(
        [(-1e200, 0.5), (1.5e200, 0.5)]
    ) == pytest.approx((0.0, 0.5))
    assert _robot_worker._closest_point_on_convex_2d_to_origin(
        [(-0.5e150, 0.5), (1.0e150, 0.5)]
    ) == pytest.approx((0.0, 0.5))
    # Non-finite points never crash Fraction.
    assert _robot_worker._closest_point_on_convex_2d_to_origin(
        [(-1e200, 0.0), (math.inf, 0.0), (0.0, 1.0)]
    ) == (0.0, 1.0)
    assert _robot_worker._closest_point_on_convex_2d_to_origin(
        [(-1e200, 0.0), (math.nan, 0.0), (0.0, 1.0)]
    ) == (0.0, 1.0)
    ang = math.radians(10.0)
    ca, sa = math.cos(ang), math.sin(ang)
    rot_square = [
        (sx * 1e200 * ca - sy * 1e200 * sa, sx * 1e200 * sa + sy * 1e200 * ca)
        for sx, sy in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    ]
    assert len(_robot_worker._convex_hull_2d(rot_square)) == 4
    assert _robot_worker._closest_point_on_convex_2d_to_origin(rot_square) == (
        0.0,
        0.0,
    )
    for huge_len, offset_x in (
        (1e100, -0.25e100),
        (1e140, -0.1e140),
        (1e150, -0.25e150),
        (1e160, 0.0),
        (1e200, 0.0),
        (1.5e308, 0.0),
    ):
        cyl_contacts = _robot_worker.compute_collider_contacts(
            [
                {
                    "name": "wheel",
                    "link": "base",
                    "shape": "cylinder",
                    "local_pos": [0.0, 0.0, 0.0],
                    "local_quat": [1.0, 0.0, 0.0, 0.0],
                    "params": {"radius": 0.1, "length": 0.6},
                }
            ],
            {
                "base": {
                    "pos": [offset_x, 1.05, -0.5],
                    "quat": [1.0, 0.0, 0.0, 0.0],
                }
            },
            [
                {
                    "name": "big",
                    "type": "box",
                    "role": "floor",
                    "centre": [0.0, 0.0, -0.5],
                    "size": [huge_len, 2.0, 1.0],
                }
            ],
        )
        assert cyl_contacts == [
            {"geom_a": "big", "geom_b": "wheel", "depth": pytest.approx(0.05)}
        ]

    # 3. ray_box_distance returns None on non-finite ray or box values.
    far_box = {
        "centre": [5.0, 0.0, 0.0],
        "size": [1.0, 1.0, 1.0],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    assert (
        realization.ray_box_distance((0.0, 0.0, 0.0), (float("nan"), 0.0, 0.0), far_box)
        is None
    )
    assert (
        realization.ray_box_distance((float("inf"), 0.0, 0.0), (1.0, 0.0, 0.0), far_box)
        is None
    )
    assert (
        realization.ray_box_distance(
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 0.0),
            {**far_box, "centre": [float("nan"), 0.0, 0.0]},
        )
        is None
    )
    assert realization.ray_box_distance(
        (0.0, 0.0, 0.0), ("1.0", 0.0, 0.0), far_box
    ) == pytest.approx(4.5)
    assert realization.ray_box_distance(
        (0.0, 0.0, 0.0),
        ("1.0", 0.0, 0.0),
        {**far_box, "quat": (math.cos(half_angle), 0.0, 0.0, math.sin(half_angle))},
    ) == pytest.approx(5.0 - math.sqrt(0.5))

    # 4. Stepped ramps with distinct centres that overlap or exceed bounds fail.
    doc, digest = _load_fixture("stairs-and-landing.json")
    ext = realization.default_realization(doc["id"], doc["content_version"])
    for axis, centre, size, uphill in (
        ("x", [1e10, 0.0, 0.5], [1e-5, 1.0, 1.0], "+"),
        ("y", [0.0, 1e10, 0.5], [1.0, 1e-5, 1.0], "-"),
    ):
        bad_ramp = copy.deepcopy(doc)
        bad_ramp["geometry"].append(
            {
                "name": "drift-ramp",
                "type": "steps",
                "role": "ramp",
                "centre": centre,
                "size": size,
                "axis": axis,
                "steps": 4,
                "uphill": uphill,
            }
        )
        with pytest.raises(realization.Unsupported, match="overlap or separate"):
            realization.supported(bad_ramp, ext)

    # 5. Provenance JSON escapes --, <, >, and DEL so </world> cannot break add_camera().
    import re

    tag_doc = copy.deepcopy(doc)
    tag_doc["id"] = "</world><injected>--edge\x7f"
    tag_ext = realization.default_realization(
        tag_doc["id"], tag_doc["content_version"], world_format=realization.FORMAT_04
    )
    tag_sdf = realization.to_sdf(tag_doc, tag_ext, sha256=digest)
    raw_comment = re.findall(r"<!-- livingproof:world (\{.*?\}) -->", tag_sdf)
    assert len(raw_comment) == 1
    assert json.loads(raw_comment[0])["world_id"] == tag_doc["id"]
    with_cam = screencast.add_camera(tag_sdf, (0.0, 0.0, 0.5), str(tmp_path / "frames"))
    cam_root = ET.fromstring(with_cam)
    assert any(
        m.get("name") == "livingproof_screencast_camera"
        for m in cam_root.findall("./world/model")
    )
    assert "\\u003c/world\\u003e" in tag_sdf
    assert "\\u002d\\u002d" in tag_sdf
    assert "\\u007f" in tag_sdf

    # 6. _world_worker preserves geometry names containing "::" via rsplit("::", 2)[0].
    import types

    captured_cb = {}

    class _ContactEnd:
        def __init__(self, name):
            self.name = name

    class _ContactItem:
        def __init__(self, c1, c2):
            self.collision1 = _ContactEnd(c1)
            self.collision2 = _ContactEnd(c2)

    class _ContactsMsg:
        contact = (
            _ContactItem("ramp::1::link::step-1", "probe::ball::collision"),
            _ContactItem("probe::1::link::collision", "probe::ball::collision"),
            _ContactItem("floor::link::collision", "probe::ball::collision"),
        )

    class _Vec:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Pose:
        def pos(self):
            return _Vec(0.0, 0.0, 0.1)

    class _Link:
        def __init__(self, _name):
            pass

        def enable_bounding_box_checks(self, _ecm, _flag):
            pass

        def enable_velocity_checks(self, _ecm, _flag):
            pass

        def world_pose(self, _ecm):
            return _Pose()

        def world_linear_velocity(self, _ecm):
            return _Vec(0.0, 0.0, 0.0)

    class _Joint:
        def __init__(self, _name):
            pass

        def set_velocity(self, _ecm, _value):
            pass

    class _Model:
        def __init__(self, _name):
            pass

        def link_by_name(self, _ecm, name):
            return name

        def joint_by_name(self, _ecm, name):
            return name

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, name):
            return name

    class _Server:
        def run(self, _blocking, _steps, _paused):
            captured_cb["on_contacts"](_ContactsMsg())
            for i in range(1, _steps + 1):
                captured_cb["post"](types.SimpleNamespace(iterations=i), None)

    class _Fixture:
        def __init__(self, _sdf):
            pass

        def on_pre_update(self, _cb):
            pass

        def on_post_update(self, cb):
            captured_cb["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _Server()

    class _Node:
        def subscribe(self, _msg_type, _topic, cb):
            captured_cb["on_contacts"] = cb
            return True

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = _Joint
    gz_sim.Link = _Link
    gz_sim.Model = _Model
    gz_sim.TestFixture = _Fixture
    gz_sim.World = _World
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _Node
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    sdf_path = tmp_path / "world.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "_world_worker.py",
            str(sdf_path),
            json.dumps(
                {
                    "models": ["ramp::1", "probe::1", "floor"],
                    "markers": [],
                    "dt": 0.001,
                    "run": {"settle": 0.001, "seconds": 0.0, "axis": None},
                }
            ),
        ],
    )
    prev_worker = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    try:
        import livingproof_sim_gazebo._world_worker as worker

        worker.main()
    finally:
        sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        if prev_worker is not None:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev_worker

    payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert payload["contacts"] == ["floor", "probe::1", "ramp::1"]


def test_point_box_signed_distance_and_capsule_box_contact_depth():
    from livingproof_sim_gazebo._robot_worker import (
        _capsule_box_contact_depth,
        _cross,
        _dot,
        compute_collider_contacts,
    )
    from livingproof_sim_gazebo.mjcf_to_sdf import (
        quat_from_axis_angle,
        quat_rotate,
    )

    unit_box = {"centre": [0.0, 0.0, 0.0], "size": [0.2, 2.0, 2.0]}
    # Public unsigned helper stays 0.0 inside; signed helper reports negative margin.
    assert realization.point_box_distance([0.0, 0.0, 0.0], unit_box) == 0.0
    assert realization.point_box_signed_distance(
        [0.0, 0.0, 0.0], unit_box
    ) == pytest.approx(-0.1, abs=1e-12)
    assert realization.point_box_signed_distance(
        [0.06, 0.0, 0.0], unit_box
    ) == pytest.approx(-0.04, abs=1e-12)
    assert realization.point_box_signed_distance(
        [0.1, 0.0, 0.0], unit_box
    ) == pytest.approx(0.0, abs=1e-12)
    assert realization.point_box_signed_distance(
        [0.25, 0.0, 0.0], unit_box
    ) == pytest.approx(0.15, abs=1e-12)
    assert math.isnan(
        realization.point_box_signed_distance([math.nan, 0.0, 0.0], unit_box)
    )

    # Sphere contact depth continues past radius when centre lies inside box.
    contacts = compute_collider_contacts(
        colliders=[
            {
                "name": "ball",
                "link": "trunk",
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": [1.0, 0.0, 0.0, 0.0],
                "shape": "sphere",
                "params": {"radius": 0.05},
            }
        ],
        link_states={"trunk": {"pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}},
        geometry=[
            {
                "name": "wall",
                "type": "box",
                "centre": [0.0, 0.0, 0.0],
                "size": [0.2, 2.0, 2.0],
            }
        ],
    )
    assert contacts == [
        {"geom_a": "ball", "geom_b": "wall", "depth": pytest.approx(0.15)}
    ]

    # Capsule exact analytical MTV cases (one-sided penetration, interior, through-wall,
    # touching edge, degenerate point, and outside).
    assert _capsule_box_contact_depth(
        (-0.05, 0.0, 0.0), (0.20, 0.0, 0.0), 0.05, unit_box
    ) == pytest.approx(0.20, abs=1e-12)
    assert _capsule_box_contact_depth(
        (-0.5, 0.0, 0.0), (0.5, 0.0, 0.0), 0.05, unit_box
    ) == pytest.approx(0.65, abs=1e-12)
    assert _capsule_box_contact_depth(
        (-0.05, 0.0, 0.0), (0.05, 0.0, 0.0), 0.05, unit_box
    ) == pytest.approx(0.20, abs=1e-12)
    assert _capsule_box_contact_depth(
        (0.1, 1.0, -0.5), (0.1, 1.0, 0.5), 0.05, unit_box
    ) == pytest.approx(0.05, abs=1e-12)
    assert _capsule_box_contact_depth(
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.05, unit_box
    ) == pytest.approx(0.15, abs=1e-12)
    assert (
        _capsule_box_contact_depth((0.2, 0.0, 0.0), (0.4, 0.0, 0.0), 0.05, unit_box)
        is None
    )

    # Validate rotated capsules vs rotated boxes against Fibonacci directional sampling.
    import random

    rng = random.Random(251)
    n_dirs = 600
    golden = math.pi * (3.0 - math.sqrt(5.0))
    dirs = []
    for i in range(n_dirs):
        y = 1.0 - (i / (n_dirs - 1)) * 2.0
        rad = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i
        dirs.append((math.cos(theta) * rad, y, math.sin(theta) * rad))

    def _rand_quat():
        ax = (rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0))
        norm = math.sqrt(_dot(ax, ax))
        return quat_from_axis_angle(
            (ax[0] / norm, ax[1] / norm, ax[2] / norm), rng.uniform(0.0, math.pi)
        )

    for _ in range(150):
        bquat = _rand_quat()
        box = {
            "centre": [rng.uniform(-0.3, 0.3) for _ in range(3)],
            "size": [rng.uniform(0.1, 0.8) for _ in range(3)],
            "quat": list(bquat),
        }
        mid = tuple(rng.uniform(-0.4, 0.4) for _ in range(3))
        cquat = _rand_quat()
        hlen = rng.uniform(0.05, 0.5)
        haxis = quat_rotate(cquat, (0.0, 0.0, hlen))
        p0 = (mid[0] - haxis[0], mid[1] - haxis[1], mid[2] - haxis[2])
        p1 = (mid[0] + haxis[0], mid[1] + haxis[1], mid[2] + haxis[2])
        radius = rng.uniform(0.02, 0.15)
        exact = _capsule_box_contact_depth(p0, p1, radius, box)
        if exact is None:
            continue
        if realization.segment_box_distance(p0, p1, box) > 0.0:
            continue
        # When segment intersects box, exact MTV must never exceed any directional
        # support penetration, and must match candidate face normals closely.
        hb = (0.5 * box["size"][0], 0.5 * box["size"][1], 0.5 * box["size"][2])
        baxes = (
            quat_rotate(bquat, (1.0, 0.0, 0.0)),
            quat_rotate(bquat, (0.0, 1.0, 0.0)),
            quat_rotate(bquat, (0.0, 0.0, 1.0)),
        )
        delta = (
            box["centre"][0] - mid[0],
            box["centre"][1] - mid[1],
            box["centre"][2] - mid[2],
        )
        sample_min = min(
            hb[0] * abs(_dot(baxes[0], d))
            + hb[1] * abs(_dot(baxes[1], d))
            + hb[2] * abs(_dot(baxes[2], d))
            + abs(_dot(haxis, d))
            + radius
            - abs(_dot(delta, d))
            for d in dirs
        )
        assert exact <= sample_min + 1e-9
        # Also include the 6 exact zonotope normals in a cross-check.
        edge_axes = [_cross(haxis, ba) for ba in baxes]
        normed = []
        for ea in edge_axes:
            en = math.sqrt(_dot(ea, ea))
            if en > 1e-12:
                normed.append((ea[0] / en, ea[1] / en, ea[2] / en))
        assert all(
            exact
            <= hb[0] * abs(_dot(baxes[0], d))
            + hb[1] * abs(_dot(baxes[1], d))
            + hb[2] * abs(_dot(baxes[2], d))
            + abs(_dot(haxis, d))
            + radius
            - abs(_dot(delta, d))
            + 1e-9
            for d in (*baxes, *normed)
        )

    # Overflow, huge coordinates, non-unit quat, negative size, and -0.0 cases.
    assert (
        realization.point_box_signed_distance(
            [1e308, 0.0, 0.0], {"centre": [-1e308, 0.0, 0.0], "size": [1.0, 1.0, 1.0]}
        )
        == math.inf
    )
    assert math.isnan(
        realization.point_box_signed_distance(
            [0.0, 0.0, 0.0], {"centre": [0.0, 0.0, 0.0], "size": [-1.0, 1.0, 1.0]}
        )
    )
    on_face = realization.point_box_signed_distance([0.1, 0.0, 0.0], unit_box)
    assert on_face == 0.0 and not math.copysign(1.0, on_face) < 0.0
    non_unit_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [0.2, 2.0, 2.0],
        "quat": [
            2.0 * math.cos(math.pi / 4.0),
            2.0 * math.sin(math.pi / 4.0),
            0.0,
            0.0,
        ],
    }
    assert realization.point_box_signed_distance(
        [0.0, 0.0, 0.0], non_unit_box
    ) == pytest.approx(-0.1, abs=1e-12)
    assert _capsule_box_contact_depth(
        (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.05, non_unit_box
    ) == pytest.approx(0.15, abs=1e-12)

    s45 = math.sqrt(0.5)
    rot_y45 = (s45, 0.0, s45, 0.0)
    corner_box = {"centre": [0.0, 0.0, 0.0], "size": [2.0, 2.0, 2.0]}
    # 1e155 axis-aligned capsule offset orthogonally at x=0.95 avoids float64 loss of 0.95.
    assert _capsule_box_contact_depth(
        (0.95, 0.0, -1e155),
        (0.95, 0.0, 1e155),
        0.1,
        corner_box,
    ) == pytest.approx(0.15, abs=1e-9)
    # 2e6 tilted 45 deg capsule enters exact rational path while keeping 0.95 precise.
    h2e6 = (s45 * 2e6, 0.0, -s45 * 2e6)
    assert _capsule_box_contact_depth(
        (0.95 - h2e6[0], 0.0, 0.95 - h2e6[2]),
        (0.95 + h2e6[0], 0.0, 0.95 + h2e6[2]),
        0.1,
        corner_box,
    ) == pytest.approx(0.1 + 0.1 * s45, abs=1e-6)
    assert _capsule_box_contact_depth(
        (1e308, 0.0, 0.0),
        (1e308, 0.0, 0.0),
        0.05,
        {"centre": [1e308, 0.0, 0.0], "size": [2.0, 2.0, 2.0]},
    ) == pytest.approx(1.05, abs=1e-9)
    assert _capsule_box_contact_depth(
        (-1e308, 0.0, 0.0),
        (1e308, 0.0, 0.0),
        0.05,
        corner_box,
    ) == pytest.approx(1.05, abs=1e-9)
    # Asymmetric huge tilted segment matches exact edge-cross MTV (u x b_1).
    u_len = math.hypot(0.3, 0.5, 0.8)
    ha_huge = (0.3 / u_len * 1e307, 0.5 / u_len * 1e307, 0.8 / u_len * 1e307)
    huge_res = _capsule_box_contact_depth(
        (-ha_huge[0], -ha_huge[1], -ha_huge[2]),
        (ha_huge[0], ha_huge[1], ha_huge[2]),
        0.1,
        corner_box,
    )
    assert huge_res == pytest.approx(1.1 / math.hypot(0.8, 0.3) + 0.1, abs=1e-9)
    # Large-coordinate rotated box intersection (1e10) uses exact rational fallback.
    offset = 1e10
    far_rot_box = {
        "centre": [offset, 0.0, 0.0],
        "size": [2.0, 2.0, 2.0],
        "quat": list(rot_y45),
    }
    assert _capsule_box_contact_depth(
        (offset - 0.1, 0.0, 0.0), (offset + 0.1, 0.0, 0.0), 0.05, far_rot_box
    ) == pytest.approx(1.05, abs=1e-9)


def test_distance_helpers_normalize_quats_and_harden_obb_and_capsule_exact():
    from livingproof_sim_gazebo._robot_worker import (
        _capsule_box_contact_depth_exact,
        _obb_box_contact_depth,
    )

    # Non-unit quaternion (norm sqrt(2)) representing +90 deg rotation around X.
    ununit_box = {
        "centre": (0.0, 0.0, 0.0),
        "size": (1.0, 4.0, 0.2),
        "quat": (1.0, 1.0, 0.0, 0.0),
    }
    assert realization.point_box_distance((0.0, 0.0, 1.5), ununit_box) == pytest.approx(
        0.0, abs=1e-12
    )
    assert realization.segment_box_distance(
        (0.0, 0.0, 1.5), (0.0, 0.0, 2.5), ununit_box
    ) == pytest.approx(0.0, abs=1e-12)
    far_ununit_box = {**ununit_box, "centre": (1e7, 0.0, 0.0)}
    assert realization.segment_box_distance(
        (1e7, 0.0, 1.5), (1e7, 0.0, 2.5), far_ununit_box
    ) == pytest.approx(0.0, abs=1e-12)
    assert realization.ray_box_distance(
        (0.0, 1.0, 0.0), (0.0, -1.0, 0.0), ununit_box
    ) == pytest.approx(0.9, abs=1e-12)

    # _obb_box_contact_depth rejects NaN/inf/negative sizes and normalizes quats.
    unit_box = {"centre": (0.0, 0.0, 0.0), "size": (1.0, 1.0, 1.0)}
    assert (
        _obb_box_contact_depth(
            (math.nan, 0.0, 0.0), (0.1, 0.1, 0.1), (1.0, 0.0, 0.0, 0.0), unit_box
        )
        is None
    )
    assert (
        _obb_box_contact_depth(
            (math.inf, 0.0, 0.0), (0.1, 0.1, 0.1), (1.0, 0.0, 0.0, 0.0), unit_box
        )
        is None
    )
    assert (
        _obb_box_contact_depth(
            (0.0, 0.0, 0.0), (-0.1, 0.1, 0.1), (1.0, 0.0, 0.0, 0.0), unit_box
        )
        is None
    )
    assert (
        _obb_box_contact_depth(
            (0.0, 0.0, 0.0),
            (0.1, 0.1, 0.1),
            (1.0, 0.0, 0.0, 0.0),
            {"centre": (0.0, 0.0, 0.0), "size": (1.0, -1.0, 1.0)},
        )
        is None
    )
    assert _obb_box_contact_depth(
        (0.0, 0.0, 1.5), (0.1, 0.1, 0.1), (2.0, 0.0, 0.0, 0.0), ununit_box
    ) == pytest.approx(0.2, abs=1e-12)

    # NaN in any quaternion component must propagate NaN, never become identity.
    nan_box = {**ununit_box, "quat": (0.0, math.nan, 0.0, 0.0)}
    assert math.isnan(realization.point_box_distance((2.0, 0.0, 0.0), nan_box))
    # Exact fallback preserves rational non-unit quaternion (3, 4, 0, 0) without float rounding.
    rat_far_box = {
        "centre": (1e7, 0.0, 0.0),
        "size": (1.0, 2.0, 2.0),
        "quat": (3.0, 4.0, 0.0, 0.0),
    }
    assert realization.segment_box_distance(
        (1e7, 0.0, 1.0), (1e7, 0.0, 2.0), rat_far_box
    ) == pytest.approx(0.0, abs=1e-12)

    # _capsule_box_contact_depth_exact retains overflowing overlap axes instead of skipping.
    ident = (1.0, 0.0, 0.0, 0.0)
    assert _capsule_box_contact_depth_exact(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        1.5e308,
        (0.0, 0.0, 0.0),
        (1e308, 1.0, 1.0),
        ident,
        1e-6,
    ) == pytest.approx(1.5e308, rel=1e-12)
    huge_overlap = _capsule_box_contact_depth_exact(
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        1.5e308,
        (0.0, 0.0, 0.0),
        (1e308, 1e308, 1e308),
        ident,
        1e-6,
    )
    assert huge_overlap == math.inf
    assert (
        _capsule_box_contact_depth_exact(
            (1.5e308, 0.0, 0.0),
            (1.5e308, 0.0, 0.0),
            0.5e308,
            (-1.5e308, 0.0, 0.0),
            (1e308, 1.0, 1.0),
            ident,
            1e-6,
        )
        is None
    )
    # Rotated rational quaternion (3, 0, 0, 1): x'=(0.8, 0.6, 0), denom_s=1.25 causes
    # num/max_c to overflow even when exact penetration is finite. Scale by s = 2**1020 so
    # all IEEE 754 float64 coordinates and projections are bit-exact.
    rot_345 = (3.0, 0.0, 0.0, 1.0)
    s = 2.0**1020
    eps = 2.0**1000
    # box_proj = 7*s, cap_proj = 7*s -> num = 14*s, num/max_c overflows; z' yields 7*s.
    assert _capsule_box_contact_depth_exact(
        (-5.6 * s, -4.2 * s, 0.0),
        (5.6 * s, 4.2 * s, 0.0),
        0.0,
        (0.0, 0.0, 0.0),
        (14 * s, 14 * s, 14 * s),
        rot_345,
        1e-6,
    ) == pytest.approx(7 * s, rel=1e-12)
    # box_proj = 7*s, delta = 20*s -> num = -13*s (num/max_c = -16.25*s overflows).
    assert _capsule_box_contact_depth_exact(
        (8 * s, 6 * s, 0.0),
        (8 * s, 6 * s, 0.0),
        14 * s,
        (-8 * s, -6 * s, 0.0),
        (14 * s, 14 * s, 14 * s),
        rot_345,
        1e-6,
    ) == pytest.approx(s, rel=1e-12)
    # Exact separation (num = -13*s, r = 13*s) respects tol on overflowing axis.
    assert (
        _capsule_box_contact_depth_exact(
            (8 * s, 6 * s, 0.0),
            (8 * s, 6 * s, 0.0),
            13 * s - eps,
            (-8 * s, -6 * s, 0.0),
            (14 * s, 14 * s, 14 * s),
            rot_345,
            eps,
        )
        == 0.0
    )
    assert (
        _capsule_box_contact_depth_exact(
            (8 * s, 6 * s, 0.0),
            (8 * s, 6 * s, 0.0),
            13 * s - eps,
            (-8 * s, -6 * s, 0.0),
            (14 * s, 14 * s, 14 * s),
            rot_345,
            eps / 2,
        )
        is None
    )
    assert (
        _capsule_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            10 * s,
            (0.0, 0.0, 0.0),
            (14 * s, 14 * s, 14 * s),
            rot_345,
            1e-6,
        )
        == math.inf
    )


def test_world_04_normals_validation_and_contact_bounds() -> None:
    """Regression coverage for #220 world-loader normals, validation, and contact helpers."""
    import json

    from livingproof_sim_gazebo._robot_worker import (
        _capsule_box_contact_depth,
        _cylinder_box_contact_depth,
        _obb_box_contact_depth,
        compute_collider_contacts,
    )

    ident = (1.0, 0.0, 0.0, 0.0)

    # 1. _surface_normal_at ignores non-walkable box tops adjacent to a pitched ramp.
    c30 = math.cos(math.radians(30.0))
    s30 = math.sin(math.radians(30.0))
    ramp_pt = (-0.05 * s30, 0.0, 0.5 + 0.05 * c30)
    ramp = {
        "name": "r-up",
        "role": "ramp",
        "type": "box",
        "centre": [0.0, 0.0, 0.5],
        "size": [1.0, 1.0, 0.1],
        "axis": "x",
        "pitch_deg": 30.0,
    }
    for non_walkable_role in ("wall", "threshold", "coaming", "obstacle"):
        blocker = {
            "name": "adj",
            "role": non_walkable_role,
            "type": "box",
            "centre": [ramp_pt[0] + 0.5, 0.0, ramp_pt[2] / 2.0],
            "size": [1.0, 1.0, ramp_pt[2]],
        }
        normal = realization._surface_normal_at(ramp_pt, [blocker, ramp], 0.1)
        assert normal == pytest.approx((-s30, 0.0, c30), abs=1e-12)
    # Walkable flat step top still prefers straight up.
    flat_step = {
        "name": "adj-step",
        "role": "step",
        "type": "box",
        "centre": [ramp_pt[0] + 0.5, 0.0, ramp_pt[2] / 2.0],
        "size": [1.0, 1.0, ramp_pt[2]],
    }
    assert realization._surface_normal_at(ramp_pt, [flat_step, ramp], 0.1) == (
        0.0,
        0.0,
        1.0,
    )

    # 2. _surface_normal_at ranks competing ramp normals by signed clearance when penetrating.
    c45 = math.sqrt(0.5)
    r_left = {
        "name": "r-l",
        "role": "ramp",
        "type": "box",
        "centre": [-0.5 * c45 - 0.5 * c45, 0.0, 0.5 * c45 - 0.5 * c45],
        "size": [1.0, 1.0, 1.0],
        "axis": "x",
        "pitch_deg": -45.0,
    }
    r_right = {
        "name": "r-r",
        "role": "ramp",
        "type": "box",
        "centre": [0.5 * c45 + 0.5 * c45, 0.0, 0.5 * c45 - 0.5 * c45],
        "size": [1.0, 1.0, 1.0],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    low_wall = {
        "name": "wall-low",
        "role": "wall",
        "type": "box",
        "centre": [0.0, 0.0, 0.1],
        "size": [0.5, 0.5, 0.1],
    }
    seam_normal = realization._surface_normal_at(
        (0.0, 0.0, 0.0), [r_left, r_right, low_wall], 0.1
    )
    assert abs(seam_normal[0]) == pytest.approx(c45, abs=1e-12)
    assert seam_normal[2] == pytest.approx(c45, abs=1e-12)

    # 3. _obb_box_contact_depth exact fallback handles overflowing delta/sums and huge ints.
    assert _obb_box_contact_depth(
        (0.9e308, 0.0, 0.0),
        (1.0e308, 1.0, 1.0),
        ident,
        {"centre": (-0.9e308, 0.0, 0.0), "size": (1.7e308, 2.0, 2.0)},
    ) == pytest.approx(2.0, rel=1e-12)
    assert _obb_box_contact_depth(
        (0.0, 0.0, 0.0),
        (1.5e308, 1.5e308, 1.5e308),
        ident,
        {"centre": (1.5e308, 0.0, 0.0), "size": (1.5e308, 1.5e308, 1.5e308)},
    ) == pytest.approx(7.5e307, rel=1e-12)
    assert (
        _obb_box_contact_depth(
            (0.0, 0.0, 0.0),
            (1.5e308, 1.5e308, 1.5e308),
            ident,
            {"centre": (0.0, 0.0, 0.0), "size": (1.5e308, 1.5e308, 1.5e308)},
        )
        == math.inf
    )
    assert (
        _obb_box_contact_depth(
            (10**400, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            ident,
            {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 2.0)},
        )
        is None
    )

    # 4. _cylinder_box_contact_depth guards NaN, negatives, huge ints, and scales overflow.
    unit_box = {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 2.0)}
    assert (
        _cylinder_box_contact_depth((0.0, 0.0, 0.0), float("nan"), 0.2, ident, unit_box)
        is None
    )
    assert (
        _cylinder_box_contact_depth((0.0, 0.0, 0.0), 0.1, -0.2, ident, unit_box) is None
    )
    assert (
        _cylinder_box_contact_depth(
            (0.0, 0.0, 0.0),
            0.2,
            0.2,
            ident,
            {"centre": (0.0, 0.0, 0.0), "size": (-0.1, 1.0, 1.0)},
        )
        is None
    )
    assert (
        _cylinder_box_contact_depth((10**400, 0.0, 0.0), 0.2, 0.2, ident, unit_box)
        is None
    )
    assert _cylinder_box_contact_depth(
        (-1e308, 0.0, 0.0),
        1.5e308,
        1.5e308,
        ident,
        {"centre": (1e308, 0.0, 0.0), "size": (1.5e308, 1.5e308, 1.5e308)},
    ) == pytest.approx(2.5e307, rel=1e-12)
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, 1.1), 0.2, 0.2, (2.0, 0.0, 0.0, 0.0), unit_box
    ) == pytest.approx(0.1, abs=1e-12)

    fmax = sys.float_info.max
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, 0.0),
        0.1 * fmax,
        0.3,
        ident,
        {"centre": (0.0, 0.0, 0.1 * fmax), "size": (2.0, 2.0, fmax)},
    ) == pytest.approx(0.1 * fmax, rel=1e-12)

    # 5. _capsule_box_contact_depth guards negative radius and huge ints.
    assert (
        _capsule_box_contact_depth((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), -0.1, unit_box)
        is None
    )
    assert (
        _capsule_box_contact_depth((10**400, 0.0, 0.0), (0.0, 0.0, 1.0), 0.1, unit_box)
        is None
    )

    # 6. compute_collider_contacts omits non-finite depths consistently for all shapes.
    huge_world = [
        {
            "name": "box1",
            "role": "wall",
            "type": "box",
            "centre": [0.0, 0.0, 0.0],
            "size": [1.7e308, 1.7e308, 1.7e308],
        }
    ]
    link_states = {"b": {"pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}}
    colliders = [
        {
            "name": "s",
            "link": "b",
            "shape": "sphere",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 1e308},
        },
        {
            "name": "c",
            "link": "b",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 1e308, "length": 1.0},
        },
        {
            "name": "y",
            "link": "b",
            "shape": "cylinder",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 1.5e308, "length": 3e308},
        },
        {
            "name": "k",
            "link": "b",
            "shape": "box",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"size": [3e308, 3e308, 3e308]},
        },
    ]
    contacts = compute_collider_contacts(colliders, link_states, huge_world)
    assert contacts == []
    json.dumps(contacts, allow_nan=False)

    # 7. Distance helpers reject negative box sizes, huge ints, zero ray dirs, and inf hits.
    neg_box = {"centre": [0.0, 0.0, 0.0], "size": [-2.0, 2.0, 2.0], "quat": ident}
    assert math.isnan(realization.point_box_distance((0.0, 0.0, 0.0), neg_box))
    assert math.isnan(realization.point_box_signed_distance((0.0, 0.0, 0.0), neg_box))
    assert math.isnan(
        realization.segment_box_distance((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), neg_box)
    )
    assert (
        realization.ray_box_distance((-5.0, 0.0, 0.0), (1.0, 0.0, 0.0), neg_box) is None
    )
    assert math.isnan(
        realization.point_box_signed_distance((10**400, 0.0, 0.0), unit_box)
    )
    assert math.isnan(
        realization.segment_box_distance((10**400, 0.0, 0.0), (0.0, 0.0, 0.0), unit_box)
    )
    assert (
        realization.ray_box_distance((10**400, 0.0, 0.0), (1.0, 0.0, 0.0), unit_box)
        is None
    )
    assert (
        realization.ray_box_distance((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), unit_box) is None
    )
    assert (
        realization.ray_box_distance((0.0, 0.0, 0.0), (1e-11, 0.0, 0.0), unit_box)
        == 0.0
    )
    # Nonzero tiny directions are preserved (no unscaled 1e-12 cutoff), matching segment_box_distance.
    assert (
        realization.ray_box_distance((0.0, 0.0, 0.0), (9e-13, 9e-13, 9e-13), unit_box)
        == 0.0
    )
    assert (
        realization.ray_box_distance(
            (0.0, 0.0, 0.0),
            (1e-11, 0.0, 0.0),
            {"centre": [1e307, 0.0, 0.0], "size": [2.0, 2.0, 2.0]},
        )
        is None
    )

    # Rotated huge-coordinate OBB exact fallback and negative-tolerance separation.
    # rot_345 rotates (1, 0, 0) to (0.8, 0.6, 0); with s = 2**1021, delta_x overflows
    # float64 while delta . (-0.6, 0.8, 0) is exactly 0 in rational arithmetic.
    rot_345 = (3.0, 0.0, 0.0, 1.0)
    s_obb = 2.0**1021
    assert _obb_box_contact_depth(
        (4.0 * s_obb, 3.0 * s_obb, 0.0),
        (7.0 * s_obb, 2.0, 2.0),
        rot_345,
        {
            "centre": (-4.0 * s_obb, -3.0 * s_obb, 0.0),
            "size": (7.0 * s_obb, 4.0, 4.0),
            "quat": rot_345,
        },
    ) == pytest.approx(4.0, rel=1e-12)
    assert (
        _obb_box_contact_depth(
            (0.9e308, 0.0, 0.0),
            (1.0e308, 1.0, 1.0),
            ident,
            {"centre": (-0.9e308, 0.0, 0.0), "size": (1.7e308, 2.0, 2.0)},
            tol=-1e307,
        )
        is None
    )

    # 8. Stepped-ramp z-axis collapse is rejected; valid near-floor 1024-step ramp passes.
    tiny_z = {
        "name": "tiny-z",
        "type": "steps",
        "role": "ramp",
        "centre": [0.0, 0.0, 1e-6],
        "size": [1.0, 1.0, 1e-22],
        "axis": "x",
        "steps": 3,
        "uphill": "+",
    }
    problem = realization._world_04_geometry_problem(tiny_z, 2.0)
    assert problem is not None and "collapse" in problem
    valid_dense = {
        "name": "dense-ramp",
        "type": "steps",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.5 + 5e-7],
        "size": [10.0, 1.0, 1.0],
        "axis": "x",
        "steps": 1024,
        "uphill": "+",
    }
    assert realization._world_04_geometry_problem(valid_dense, 2.0) is None

    # 9. Region z (omitted or explicit) uses _place_z_problem bounds and messages.
    assert (
        realization._world_04_places_problem(
            [{"name": "reg", "type": "region", "x": [0, 1], "y": [0, 1]}], 5e-10
        )
        == "place 'reg' z 0.0 must be below wall_height 5e-10"
    )
    assert (
        realization._world_04_places_problem(
            [{"name": "reg", "type": "region", "x": [0, 1], "y": [0, 1], "z": -0.1}],
            1.0,
        )
        == "place 'reg' z must be >= 0"
    )
    assert (
        realization._world_04_places_problem(
            [{"name": "reg", "type": "region", "x": [0, 1], "y": [0, 1], "z": 1.0}],
            1.0,
        )
        == "place 'reg' z 1.0 must be below wall_height 1.0"
    )
    assert (
        realization._world_04_places_problem(
            [
                {
                    "name": "reg",
                    "type": "region",
                    "x": [0, 1],
                    "y": [0, 1],
                    "z": math.nan,
                }
            ],
            1.0,
        )
        == "place 'reg' z nan"
    )
    assert (
        realization._world_04_places_problem(
            [{"name": "reg", "type": "region", "x": [0, 1], "y": [0, 1]}], 1.0
        )
        is None
    )

    # 10. Invalid XML 1.0 control characters are rejected before SDF emission.
    doc, _ = _load_fixture("stairs-and-landing.json")
    ext = realization.default_realization(doc["id"], doc["content_version"])
    bad_id = copy.deepcopy(doc)
    bad_id["id"] = "bad\x0bid"
    with pytest.raises(realization.Unsupported, match="invalid XML"):
        realization.supported(bad_id, ext)
    bad_geom = copy.deepcopy(doc)
    bad_geom["geometry"][0]["name"] = "g\x0bname"
    with pytest.raises(realization.Unsupported, match="invalid XML"):
        realization.supported(bad_geom, ext)
    bad_place = copy.deepcopy(doc)
    bad_place["places"][0]["name"] = "p\x0bname"
    with pytest.raises(realization.Unsupported, match="invalid XML"):
        realization.supported(bad_place, ext)


def test_world_04_contact_depth_edge_cases() -> None:
    """Regression coverage for #220 contact-depth helper edge cases."""
    from livingproof_sim_gazebo._robot_worker import (
        _capsule_box_contact_depth,
        _cylinder_box_contact_depth,
        _min_pen_on_circle,
        _slab_projection_points,
        compute_collider_contacts,
    )

    ident = (1.0, 0.0, 0.0, 0.0)
    unit_box = {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 2.0)}

    # 1. Zero-radius cylinder strictly inside a box reports true interior depth.
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 0.0, 0.0, ident, unit_box
    ) == pytest.approx(1.0, abs=1e-12)
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 0.0, 0.5, ident, unit_box
    ) == pytest.approx(1.0, abs=1e-12)
    rot_box = {
        "centre": (0.1, -0.2, 0.05),
        "size": (1.2, 0.8, 1.4),
        "quat": (math.cos(0.4), math.sin(0.4) * 0.6, math.sin(0.4) * 0.8, 0.0),
    }
    expected_pt = -realization.point_box_signed_distance((0.0, 0.0, 0.0), rot_box)
    assert expected_pt > 0.1
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 0.0, 0.0, (0.8, 0.6, 0.0, 0.0), rot_box
    ) == pytest.approx(expected_pt, abs=1e-9)
    # Near-touch within tolerance still returns 0.0, and beyond tolerance returns None.
    assert (
        _cylinder_box_contact_depth(
            (1.0 + 5e-7, 0.0, 0.0), 0.0, 0.0, ident, unit_box, tol=1e-6
        )
        == 0.0
    )
    assert (
        _cylinder_box_contact_depth(
            (1.0 + 2e-6, 0.0, 0.0), 0.0, 0.0, ident, unit_box, tol=1e-6
        )
        is None
    )

    # 2. _slab_projection_points keeps nonzero edges with |dz| <= 1e-15
    # and does not duplicate intersections when half_z == 0.0.
    thin_corners = [
        (sx, sy, sz)
        for sx in (-0.2, 0.2)
        for sy in (-0.2, 0.2)
        for sz in (-0.5e-15, 0.5e-15)
    ]
    thin_pts = _slab_projection_points(thin_corners, 0.0)
    assert len(thin_pts) == 4
    assert len(set(thin_pts)) == 4
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, 0.0),
        0.5,
        0.0,
        ident,
        {"centre": (0.0, 0.0, 0.0), "size": (0.4, 0.4, 1e-15)},
        tol=0.0,
    ) == pytest.approx(0.5e-15, abs=1e-18)
    assert _cylinder_box_contact_depth(
        (0.0, 0.0, 0.0),
        0.5,
        0.0,
        ident,
        {"centre": (0.0, 0.0, 0.0), "size": (1.0, 1.0, 0.5e-15)},
        tol=0.0,
    ) == pytest.approx(0.25e-15, abs=1e-18)

    # 3. _min_pen_on_circle propagates non-finite evaluations instead of swallowing NaN.
    # At theta = pi/4 with 1.5e308, box_ext and |dot(bc_c, normal)| both overflow (inf - inf).
    nan_pen = _min_pen_on_circle(
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.5e308, 1.5e308, 0.0),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (1.5e308, 1.5e308, 1.0),
        0.5,
        0.5,
    )
    assert math.isnan(nan_pen)

    # 4. Sub-1e-12 non-zero quaternions are preserved in capsule, collider, and sensor helpers.
    q_sub90 = (1e-320, 1e-320, 0.0, 0.0)
    tall_box = {"centre": (0.0, 0.0, 0.0), "size": (1.0, 1.0, 10.0), "quat": q_sub90}
    assert _capsule_box_contact_depth(
        (0.0, 1.0, 0.0), (0.0, 1.0, 0.0), 0.5, tall_box
    ) == pytest.approx(1.0, abs=1e-12)
    far_tall_box = {
        "centre": (1e7, 0.0, 0.0),
        "size": (1.0, 1.0, 10.0),
        "quat": q_sub90,
    }
    assert _capsule_box_contact_depth(
        (1e7, 1.0, 0.0), (1e7, 1.0, 0.0), 0.5, far_tall_box
    ) == pytest.approx(1.0, abs=1e-12)
    # In compute_collider_contacts, pairing subnormal link quat with huge local quat
    # rotates cleanly without collapsing or overflowing.
    world_tall = [
        {
            "name": "tall",
            "role": "wall",
            "type": "box",
            "centre": [0.0, 0.0, 0.0],
            "size": [1.0, 1.0, 10.0],
        }
    ]
    contacts = compute_collider_contacts(
        [
            {
                "name": "cap",
                "link": "b",
                "shape": "capsule",
                "local_pos": [0.0, 0.0, 0.8],
                "local_quat": [1e308, -1e308, 0.0, 0.0],
                "params": {"radius": 0.5, "length": 2.0},
            }
        ],
        {"b": {"pos": [0.0, 0.0, 0.0], "quat": list(q_sub90)}},
        world_tall,
    )
    assert len(contacts) == 1
    assert contacts[0]["geom_a"] == "cap"
    assert contacts[0]["geom_b"] == "tall"
    assert contacts[0]["depth"] == pytest.approx(0.2, abs=1e-9)

    # compute_sensor_values preserves sub-1e-12 link and local_quat rotations and avoids
    # overflow when pairing subnormal link quat with huge local_quat ([1.5e308, -1.5e308]
    # overflows quat_mul() without pre-normalizing local_quat).
    sensor_state = {
        "b": {
            "pos": [0.0, 0.0, 0.0],
            "quat": list(q_sub90),
            "linvel": [0.0, 0.0, 1.0],
            "angvel": [0.0, 1.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
        "u": {
            "pos": [0.0, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 1.0],
            "angvel": [0.0, 1.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        },
    }
    sensor_out = compute_sensor_values(
        [
            {
                "name": "q_link",
                "type": "framequat",
                "link": "b",
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": [1.0, 0.0, 0.0, 0.0],
            },
            {
                "name": "vel_link",
                "type": "velocimeter",
                "link": "b",
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": [1.0, 0.0, 0.0, 0.0],
            },
            {
                "name": "q_local",
                "type": "framequat",
                "link": "u",
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": list(q_sub90),
            },
            {
                "name": "vel_local",
                "type": "velocimeter",
                "link": "u",
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": list(q_sub90),
            },
            {
                "name": "q_pair",
                "type": "framequat",
                "link": "b",
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": [1.5e308, -1.5e308, 0.0, 0.0],
            },
            {
                "name": "acc_pair",
                "type": "accelerometer",
                "link": "b",
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": [1.5e308, -1.5e308, 0.0, 0.0],
            },
        ],
        sensor_state,
        (0.0, 0.0, -9.81),
    )
    inv_sqrt2 = math.sqrt(0.5)
    assert sensor_out["q_link"] == pytest.approx(
        [inv_sqrt2, inv_sqrt2, 0.0, 0.0], abs=1e-12
    )
    assert sensor_out["vel_link"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)
    assert sensor_out["q_local"] == pytest.approx(
        [inv_sqrt2, inv_sqrt2, 0.0, 0.0], abs=1e-12
    )
    assert sensor_out["vel_local"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)
    assert sensor_out["q_pair"] == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-12)
    assert sensor_out["acc_pair"] == pytest.approx([0.0, 0.0, 9.81], abs=1e-12)

    # Exact and subnormal 3:4:5 quaternions at large coordinates must not lose precision
    # through float normalization before exact rational fallbacks run.
    from unittest.mock import patch

    sub_scale = 5e-324 * 1000.0
    for q_exact_34 in (
        (3.0, 4.0, 0.0, 0.0),
        (3.0 * sub_scale, 4.0 * sub_scale, 0.0, 0.0),
    ):
        box_34 = {
            "centre": (0.0, 0.0, 0.0),
            "size": (2.0, 6e16, 2.0),
            "quat": q_exact_34,
        }
        pt_34 = (0.0, -7e15, 24e15)
        assert _capsule_box_contact_depth(pt_34, pt_34, 0.5, box_34) == pytest.approx(
            1.5, abs=1e-9
        )
        assert _capsule_box_contact_depth(pt_34, pt_34, 2.0, box_34) == pytest.approx(
            3.0, abs=1e-9
        )
        # Direct rational fallback for point_box_signed_distance matches exact face 0.0.
        assert (
            realization._point_box_signed_distance_exact(
                pt_34, (0.0, 0.0, 0.0), (10.0, 5e16, 10.0), q_exact_34
            )
            == 0.0
        )

    # point_box_signed_distance forwards qf_raw (not float-rounded qf) on both overflow paths
    # and matches the exact rational output (which diverges from float-normalized qf by 1 ULP).
    q_raw_34 = (3.0 * sub_scale, 4.0 * sub_scale, 0.0, 0.0)
    q_raw_13 = (1.0, 3.0, 0.0, 0.0)
    seen_quats: list[tuple[float, float, float, float]] = []
    orig_exact_pt = realization._point_box_signed_distance_exact

    def _capture_exact_pt(pt, centre, size, quat):
        seen_quats.append(quat)
        return orig_exact_pt(pt, centre, size, quat)

    with patch.object(
        realization, "_point_box_signed_distance_exact", _capture_exact_pt
    ):
        # Triggers rel overflow fallback (pt - centre overflows).
        d_rel = realization.point_box_signed_distance(
            (0.0, 1e308, 0.5e308),
            {
                "centre": (0.0, -1e308, -0.5e308),
                "size": (0.0, 1.7e308, 1.7e308),
                "quat": q_raw_34,
            },
        )
        # Triggers _quat_rotate overflow fallback (rel finite, rotated intermediate overflows).
        d_rot = realization.point_box_signed_distance(
            (0.0, -3.5e307, 1.2e308),
            {
                "centre": (0.0, 0.0, 0.0),
                "size": (2.0, 1.5e308, 1.5e308),
                "quat": q_raw_13,
            },
        )
    assert seen_quats == [q_raw_34, q_raw_13]
    assert d_rel == orig_exact_pt(
        (0.0, 1e308, 0.5e308),
        (0.0, -1e308, -0.5e308),
        (0.0, 1.7e308, 1.7e308),
        q_raw_34,
    )
    assert d_rel != orig_exact_pt(
        (0.0, 1e308, 0.5e308),
        (0.0, -1e308, -0.5e308),
        (0.0, 1.7e308, 1.7e308),
        realization._normalize_quat_float(q_raw_34),
    )
    assert d_rot == orig_exact_pt(
        (0.0, -3.5e307, 1.2e308),
        (0.0, 0.0, 0.0),
        (2.0, 1.5e308, 1.5e308),
        q_raw_13,
    )
    assert d_rot != orig_exact_pt(
        (0.0, -3.5e307, 1.2e308),
        (0.0, 0.0, 0.0),
        (2.0, 1.5e308, 1.5e308),
        realization._normalize_quat_float(q_raw_13),
    )

    # _cylinder_box_contact_depth_scaled maps NaN from _min_pen_on_circle to _CYL_OVERFLOW
    # on a finite unit box (exercising both rim-vs-edge and rim-vs-vertex loops), and
    # golden-section NaN evaluations propagate cleanly without being swallowed by min().
    import livingproof_sim_gazebo._robot_worker as worker_mod

    orig_min_pen = worker_mod._min_pen_on_circle
    for nan_at in (1, 4):
        min_pen_calls = 0

        def _min_pen_fail(*args, _nan_at=nan_at, **kwargs):
            nonlocal min_pen_calls
            min_pen_calls += 1
            if min_pen_calls == _nan_at:
                return math.nan
            return orig_min_pen(*args, **kwargs)

        with patch.object(worker_mod, "_min_pen_on_circle", _min_pen_fail):
            got = worker_mod._cylinder_box_contact_depth_scaled(
                0.5,
                0.5,
                (0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                1e-6,
            )
        assert min_pen_calls == nan_at
        assert got is worker_mod._CYL_OVERFLOW
    orig_pen = worker_mod._cylinder_box_penetration
    circle_args = (
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0),
        ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        (1.0, 1.0, 1.0),
        0.5,
        0.5,
    )
    total_calls = 0

    def _pen_count(*args, **kwargs):
        nonlocal total_calls
        total_calls += 1
        return orig_pen(*args, **kwargs)

    with patch.object(worker_mod, "_cylinder_box_penetration", _pen_count):
        _min_pen_on_circle(*circle_args)
    assert total_calls > 10
    short_circuited = 0
    for fail_at in range(1, total_calls + 1):
        calls = 0

        def _pen_fail(*args, _fail_at=fail_at, **kwargs):
            nonlocal calls
            calls += 1
            if calls == _fail_at:
                return math.nan
            return orig_pen(*args, **kwargs)

        with patch.object(worker_mod, "_cylinder_box_penetration", _pen_fail):
            got = _min_pen_on_circle(*circle_args)
        assert calls >= fail_at
        if calls == fail_at < total_calls:
            short_circuited += 1
        assert math.isnan(got)
    assert short_circuited > 0


def test_slab_projection_straddling_edges_and_cylinder_depth():
    import livingproof_sim_gazebo._robot_worker as worker_mod

    q45 = (math.cos(math.pi / 8.0), 0.0, math.sin(math.pi / 8.0), 0.0)
    ramp = {"centre": (0.0, 0.0, 0.5), "size": (1.0, 1.0, 1.0), "quat": q45}
    for hl in (0.0, 1e-17, 1e-16):
        depth = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.5), 0.5, hl, (1.0, 0.0, 0.0, 0.0), ramp, 1e-6
        )
        assert depth is not None
        assert depth == pytest.approx(math.sqrt(0.5), abs=1e-12)

    # Ordinary non-degenerate cylinder inside a huge 45-degree rotated box:
    # overflow rescaling produces a tiny half_len that previously dropped slab points.
    huge = {"centre": (0.0, 0.0, 0.0), "size": (1e200, 1e200, 1e200), "quat": q45}
    huge_depth = worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 0.2, 0.2, (1.0, 0.0, 0.0, 0.0), huge, 1e-6
    )
    assert huge_depth is not None
    assert huge_depth == pytest.approx(0.5e200, rel=1e-12)

    # Tilted thin cylinder centered inside an axis-aligned unit cube.
    cube = {
        "centre": (0.0, 0.0, 0.0),
        "size": (1.0, 1.0, 1.0),
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    for hl in (0.0, 1e-17):
        tilted_depth = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 0.2, hl, q45, cube, 1e-6
        )
        assert tilted_depth is not None
        assert tilted_depth == pytest.approx(0.5 + 0.2 * math.sqrt(0.5), abs=1e-12)

    # Offset 45-degree rotated cube overlapping upright thin cylinder.
    offcube = {"centre": (-0.6, 0.0, 0.0), "size": (1.0, 1.0, 1.0), "quat": q45}
    for hl in (0.0, 1e-17, 1e-16):
        off_depth = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 0.5, hl, (1.0, 0.0, 0.0, 0.0), offcube, 1e-6
        )
        assert off_depth is not None
        assert off_depth == pytest.approx(
            0.5 + (0.5 - 0.6) * math.sqrt(0.5),
            abs=1e-12,
        )

    # Direct closer-endpoint checks: bz=-1e-17 rounds t from ca to 1.0 (dropped
    # pre-PR), and bz=-0.5*ulp(sqrt(0.5)) loses precision without closer-endpoint
    # interpolation (~1.11e-16 vs exact ~7.85e-17).
    for bz in (-1e-17, -5.551115123125783e-17):
        corners = [
            (0.0, 1.0, math.sqrt(0.5)),
            (1.0, 0.0, bz),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
        ]
        pts = worker_mod._slab_projection_points(corners, 0.0)
        assert any(
            abs(x - 1.0) < 1e-15
            and y == pytest.approx(abs(bz) / math.sqrt(0.5), rel=1e-12, abs=0.0)
            for x, y in pts
        )


def test_scale_invariant_convex_hull_and_cylinder_contact():
    from unittest.mock import patch

    import livingproof_sim_gazebo._robot_worker as worker_mod

    # 1. _pow2_scale maps [1, 2) to 1.0, handles 1e308 without OverflowError,
    #    and preserves minimum subnormals when max_coord == 1.0.
    assert worker_mod._pow2_scale(1.0) == 1.0
    assert math.isfinite(worker_mod._pow2_scale(1e308))
    assert (
        len(worker_mod._convex_hull_2d([(1.0, 0.0), (-1.0, 0.0), (0.0, 5e-324)])) == 3
    )
    assert worker_mod._closest_point_on_convex_2d_to_origin(
        [(1.0, 5e-324), (-1.0, 5e-324), (0.0, 1e-323)]
    ) == (0.0, 5e-324)
    assert worker_mod._closest_point_on_convex_2d_to_origin(
        [(1.0, 5e-324), (1.0, -5e-324)]
    ) == (1.0, 0.0)
    assert worker_mod._closest_point_on_convex_2d_to_origin(
        [(-5e-324, 1.0), (1e-323, 1.0)]
    ) == (0.0, 1.0)
    for sub_xy in ((5e-324, 5e-324), (1e-323, 1e-323), (1e-320, 1e-320)):
        ux, uy = worker_mod._unit_xy(*sub_xy)
        assert math.hypot(ux, uy) == pytest.approx(1.0, rel=1e-12, abs=0.0)

    # 2. _convex_hull_2d preserves extreme vertices even when raw float cross
    #    products would underflow to 0.0 (<= 1e-162).
    for scale in (1e-16, 1e-200, 1e-320):
        diamond = [
            (-2.0 * scale, 1.0 * scale),
            (0.0, 3.0 * scale),
            (2.0 * scale, 1.0 * scale),
            (0.0, -1.0 * scale),
        ]
        assert len(worker_mod._convex_hull_2d(diamond)) == 4
        assert worker_mod._closest_point_on_convex_2d_to_origin(diamond) == (0.0, 0.0)

        # Tiny segment straddling the y-axis: previously collapsed to (-scale, scale).
        seg = [(-scale, scale), (scale, scale)]
        cp = worker_mod._closest_point_on_convex_2d_to_origin(seg)
        assert cp[0] == pytest.approx(0.0, abs=1e-15 * scale)
        assert cp[1] == pytest.approx(scale, rel=1e-12, abs=0.0)

        # Exterior triangle in quadrant 1 must not be misclassified as containing origin.
        tri_q1 = [
            (scale, scale),
            (2.0 * scale, scale),
            (scale, 2.0 * scale),
        ]
        assert worker_mod._closest_point_on_convex_2d_to_origin(tri_q1) == (
            scale,
            scale,
        )

    # 3. Tiny asymmetric edge inside a unit-scale segment projects to 0 < t < 1,
    #    and max_coord == 1e6 vs > 1e6 boundaries behave consistently.
    asym_tiny_edge = [(-0.25e-16, 1.0), (0.75e-16, 1.0)]
    cp_asym = worker_mod._closest_point_on_convex_2d_to_origin(asym_tiny_edge)
    assert cp_asym[0] == pytest.approx(0.0, abs=1e-30)
    assert cp_asym[1] == 1.0
    for bound in (1e6, 1e6 + 1.0):
        assert worker_mod._closest_point_on_convex_2d_to_origin(
            [(-bound, 0.5 * bound), (bound, 0.5 * bound)]
        ) == (0.0, 0.5 * bound)

    # 4. _cylinder_box_contact_depth detects real overlaps, matches exact
    #    analytical depth, and avoids false positives across small finite scales.
    for scale in (1e-13, 1e-16, 1e-20, 1e-100, 1e-200):
        box = {
            "centre": [0.0, 1.5 * scale, 0.0],
            "size": [2.0 * scale, 1.0 * scale, 2.0 * scale],
            "quat": (1.0, 0.0, 0.0, 0.0),
        }
        depth = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0),
            1.2 * scale,
            1.0 * scale,
            (1.0, 0.0, 0.0, 0.0),
            box,
            tol=0.0,
        )
        assert depth is not None
        assert depth == pytest.approx(0.2 * scale, rel=1e-12, abs=0.0)

        rot_in = {
            "centre": [0.0, 0.5 * scale, 0.0],
            "size": [4.0 * scale, 3.0 * scale, 2.0 * scale],
            "quat": (
                math.cos(0.39269908169872414),
                0.0,
                0.0,
                math.sin(0.39269908169872414),
            ),
        }
        depth_in = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0),
            0.1 * scale,
            1.0 * scale,
            (1.0, 0.0, 0.0, 0.0),
            rot_in,
            tol=0.0,
        )
        assert depth_in is not None
        assert depth_in == pytest.approx(
            (1.5 + 0.1 - 0.5 * math.sqrt(0.5)) * scale, rel=1e-12, abs=0.0
        )

        rot_out = {
            "centre": [1.5 * scale, 1.5 * scale, 0.0],
            "size": [1.0 * scale, 1.0 * scale, 1.0 * scale],
            "quat": (math.cos(0.15), 0.0, 0.0, math.sin(0.15)),
        }
        assert (
            worker_mod._cylinder_box_contact_depth(
                (0.0, 0.0, 0.0),
                0.1 * scale,
                1.0 * scale,
                (1.0, 0.0, 0.0, 0.0),
                rot_out,
                tol=0.0,
            )
            is None
        )

    # 5. Tilted box at 1e-16 exercises scaled rad_axis and corner-azimuth checks
    #    (base 494bb29 over-reported depth as 0.26366*1e-16 vs exact 0.20668*1e-16).
    q_tilted = worker_mod.quat_mul(
        (math.cos(0.115), 0.0, 0.0, math.sin(0.115)),
        (math.cos(0.59), math.sin(0.59), 0.0, 0.0),
    )
    tilted_unit = worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.0),
        0.6,
        0.4,
        (1.0, 0.0, 0.0, 0.0),
        {"centre": (0.45, 0.65, 0.29), "size": (0.5, 0.5, 0.5), "quat": q_tilted},
        tol=0.0,
    )
    assert tilted_unit is not None
    tilted_tiny = worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.0),
        0.6 * 1e-16,
        0.4 * 1e-16,
        (1.0, 0.0, 0.0, 0.0),
        {
            "centre": (0.45 * 1e-16, 0.65 * 1e-16, 0.29 * 1e-16),
            "size": (0.5 * 1e-16, 0.5 * 1e-16, 0.5 * 1e-16),
            "quat": q_tilted,
        },
        tol=0.0,
    )
    assert tilted_tiny is not None
    assert tilted_tiny == pytest.approx(tilted_unit * 1e-16, rel=1e-12, abs=0.0)

    # 6. _min_pen_on_circle evaluates the same bc_c cusp cut and call count at
    #    1e-16 and 1e-200 as at unit scale.
    v1 = (1.0, 0.0, 0.0)
    v2 = (0.0, 0.0, 1.0)
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    orig_pen = worker_mod._cylinder_box_penetration

    def _run_circle(
        scale: float,
    ) -> tuple[float, int, list[tuple[float, float, float]]]:
        normals: list[tuple[float, float, float]] = []

        def _spy(normal, *args, **kwargs):
            normals.append(normal)
            return orig_pen(normal, *args, **kwargs)

        with patch.object(worker_mod, "_cylinder_box_penetration", _spy):
            val = worker_mod._min_pen_on_circle(
                v1,
                v2,
                (0.3 * scale, 0.0, 0.2 * scale),
                axes,
                (0.5 * scale, 0.5 * scale, 0.5 * scale),
                0.4 * scale,
                0.3 * scale,
            )
        return val, len(normals), normals

    unit_pen, unit_calls, _ = _run_circle(1.0)
    cusp_theta = math.atan2(-0.3, 0.2) % math.pi
    cusp_normal = (math.cos(cusp_theta), 0.0, math.sin(cusp_theta))
    for scale in (1e-16, 1e-200):
        tiny_pen, tiny_calls, tiny_normals = _run_circle(scale)
        assert tiny_pen == pytest.approx(unit_pen * scale, rel=1e-12, abs=0.0)
        assert tiny_calls == unit_calls
        assert any(
            math.hypot(n[0] - cusp_normal[0], n[2] - cusp_normal[2]) < 1e-12
            for n in tiny_normals
        )


def test_capsule_scale_cutoffs_and_pitched_ramp_normal_priority():
    import math

    from livingproof_sim_gazebo import _robot_worker as worker_mod

    # 1. Sub-picometer capsule includes edge-cross axes matching exact rational MTV.
    hl = 1e-12
    s = hl / math.sqrt(3.0)
    p0, p1, r = (-s, -s, -s), (s, s, s), 5e-13
    box = {
        "centre": (0.2e-12, -0.3e-12, 0.0),
        "size": (0.6e-12, 0.6e-12, 0.6e-12),
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    got = worker_mod._capsule_box_contact_depth(p0, p1, r, box, tol=0.0)
    expected = worker_mod._capsule_box_contact_depth_exact(
        p0, p1, r, box["centre"], box["size"], box["quat"], 0.0
    )
    assert got is not None and expected is not None
    assert got == pytest.approx(expected, rel=1e-12, abs=0.0)

    # Also check hl = 8e-13 and default tol=_CONTACT_TOL.
    s2 = 8e-13 / math.sqrt(3.0)
    got2 = worker_mod._capsule_box_contact_depth(
        (-s2, -s2, -s2), (s2, s2, s2), 5e-13, box
    )
    expected2 = worker_mod._capsule_box_contact_depth_exact(
        (-s2, -s2, -s2),
        (s2, s2, s2),
        5e-13,
        box["centre"],
        box["size"],
        box["quat"],
        worker_mod._CONTACT_TOL,
    )
    assert got2 is not None and expected2 is not None
    assert got2 == pytest.approx(expected2, rel=1e-12, abs=0.0)

    # Subnormal capsule half_len (1e-320) still runs the edge-cross branch cleanly.
    sub_box = {
        "centre": (0.2e-320, -0.3e-320, 0.0),
        "size": (0.6e-320, 0.6e-320, 0.6e-320),
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    sub_s = 1e-320 / math.sqrt(3.0)
    sub_got = worker_mod._capsule_box_contact_depth(
        (-sub_s, -sub_s, -sub_s), (sub_s, sub_s, sub_s), 5e-321, sub_box, tol=0.0
    )
    sub_exp = worker_mod._capsule_box_contact_depth_exact(
        (-sub_s, -sub_s, -sub_s),
        (sub_s, sub_s, sub_s),
        5e-321,
        sub_box["centre"],
        sub_box["size"],
        sub_box["quat"],
        0.0,
    )
    assert sub_got is not None and sub_exp is not None
    assert sub_got == pytest.approx(sub_exp, rel=1e-2, abs=0.0)

    # 2. Tiny segment crossing a small box hits exact distance 0.0 and interior MTV.
    tiny_box = {
        "centre": (2e-16, -0.6e-16, 0.0),
        "size": (1e-17, 1e-17, 1e-17),
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    tp0, tp1 = (0.0, -1e-16, 0.0), (1e-15, 1e-16, 0.0)
    assert realization.segment_box_distance(tp0, tp1, tiny_box) == 0.0
    cap_got = worker_mod._capsule_box_contact_depth(tp0, tp1, 1e-17, tiny_box, tol=0.0)
    cap_exact = worker_mod._capsule_box_contact_depth_exact(
        tp0, tp1, 1e-17, tiny_box["centre"], tiny_box["size"], tiny_box["quat"], 0.0
    )
    assert cap_got is not None and cap_exact is not None
    assert cap_got == pytest.approx(cap_exact, rel=1e-12, abs=0.0)

    # Overflowing num / d[i] breakpoint is ignored safely without raising or NaN.
    overflow_dist = realization.segment_box_distance(
        (1.0, 0.0, 0.0),
        (1.0 + 1e-320, 0.0, 0.0),
        {
            "centre": (0.0, 0.0, 0.0),
            "size": (1.0, 1.0, 1.0),
            "quat": (1.0, 0.0, 0.0, 0.0),
        },
    )
    assert overflow_dist == pytest.approx(0.5, rel=1e-12, abs=0.0)

    # 3. Point strictly on a pitched ramp within 1 mm of a floor lifts along ramp normal,
    #    while an exact floor-to-ramp junction and points inside a flat slab lift straight up (+z).
    c45 = math.sqrt(0.5)
    floor = {
        "name": "floor",
        "role": "floor",
        "type": "box",
        "centre": [0.0, 0.0, -0.05],
        "size": [10.0, 2.0, 0.1],
    }
    r45 = {
        "name": "r45",
        "role": "ramp",
        "type": "box",
        "centre": [c45 + 0.01 * c45, 0.0, c45 - 0.01 * c45],
        "size": [2.0, 1.0, 0.02],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    # Point 0.9 mm up the 45-degree ramp (touching r45, 0.9 mm above floor).
    on_ramp = [0.0009, 0.0, 0.0009]
    ramp_normal = realization._surface_normal_at(on_ramp, [floor, r45], 0.1)
    assert ramp_normal == pytest.approx((-c45, 0.0, c45), abs=1e-12)
    ext = realization.default_realization("ramp-probe-test", "0.1.0")
    pos = realization.probe_start(
        {
            "geometry": [floor, r45],
            "places": [
                {
                    "name": "spawn-centre",
                    "type": "pose",
                    "position": on_ramp,
                    "yaw_deg": 0.0,
                }
            ],
        },
        ext,
    )
    prims = realization.geometry_primitives([floor, r45])
    assert realization.point_box_signed_distance(tuple(pos), prims[1]) == pytest.approx(
        0.1, abs=1e-12
    )
    assert realization.point_box_signed_distance(tuple(pos), prims[0]) == pytest.approx(
        0.0009 + 0.1 * c45, abs=1e-12
    )

    # Exact junction at z=0 and flat_dist == 0.0 with nonzero ramp distance lift straight up.
    assert realization._surface_normal_at([0.0, 0.0, 0.0], [floor, r45], 0.1) == (
        0.0,
        0.0,
        1.0,
    )
    assert realization._surface_normal_at([0.0009, 0.0, 0.0], [floor, r45], 0.1) == (
        0.0,
        0.0,
        1.0,
    )

    # _EPS boundary on flat_dist (0.5e-6 and 1.0e-6 lift +z; 1.1e-6 lifts along ramp normal).
    for z_flat in (0.5e-6, 1.0e-6):
        assert realization._surface_normal_at(
            [z_flat, 0.0, z_flat], [floor, r45], 0.1
        ) == (0.0, 0.0, 1.0)
    assert realization._surface_normal_at(
        [1.1e-6, 0.0, 1.1e-6], [floor, r45], 0.1
    ) == pytest.approx((-c45, 0.0, c45), abs=1e-12)

    # min_ramp_dist + _EPS tie boundary (0.0008005 -> +z, 0.0008015 -> ramp normal).
    r45_off = {
        **r45,
        "centre": [(0.01 + 0.0008) * c45, 0.0, -(0.01 + 0.0008) * c45],
    }
    assert realization._surface_normal_at(
        [0.0008005, 0.0, 0.0008005], [floor, r45_off], 0.1
    ) == (0.0, 0.0, 1.0)
    assert realization._surface_normal_at(
        [0.0008015, 0.0, 0.0008015], [floor, r45_off], 0.1
    ) == pytest.approx((-c45, 0.0, c45), abs=1e-12)

    # A closer flat top (0.2 mm) beats a farther pitched ramp (0.8 mm).
    near_flat = [0.0009, 0.0, 0.0002]
    assert realization._surface_normal_at(near_flat, [floor, r45], 0.1) == (
        0.0,
        0.0,
        1.0,
    )

    # Point inside an overlapping flat landing slab (within 1 mm top band) keeps +z priority
    # for both stopping and continuous pitched ramps.
    landing = {
        "name": "landing",
        "role": "step",
        "type": "box",
        "centre": [0.0, 0.0, 0.25],
        "size": [2.0, 2.0, 0.5],
    }
    r45_stopping = {
        **r45,
        "centre": [-c45 + 0.01 * c45, 0.0, 0.5 - c45 - 0.01 * c45],
    }
    r45_through = {
        **r45,
        "centre": [0.01 * c45, 0.0, 0.5 - 0.01 * c45],
    }
    p_below = [-0.0009, 0.0, 0.5 - 0.0009]
    assert realization._surface_normal_at(p_below, [landing, r45_stopping], 0.1) == (
        0.0,
        0.0,
        1.0,
    )
    assert realization._surface_normal_at(p_below, [landing, r45_through], 0.1) == (
        0.0,
        0.0,
        1.0,
    )

    # When two pitched ramps meet at a V-valley seam (0.0 away) and a flat top is 0.9 mm away,
    # a third pitched ramp 0.8 mm away that WOULD win the clearance tie-break (clearing low_wall)
    # must be excluded by dist <= min_ramp_dist + _EPS.
    floor_below = {
        "name": "floor-below",
        "role": "floor",
        "type": "box",
        "centre": [0.0, 0.0, -0.0509],
        "size": [10.0, 2.0, 0.1],
    }
    rad10 = math.radians(10.0)
    c10, s10 = math.cos(rad10), math.sin(rad10)
    r_left = {
        "name": "r-l",
        "role": "ramp",
        "type": "box",
        "centre": [-0.5 * c10 - 0.5 * s10, 0.0, 0.5 * s10 - 0.5 * c10],
        "size": [1.0, 1.0, 1.0],
        "axis": "x",
        "pitch_deg": -10.0,
    }
    r_right = {
        "name": "r-r",
        "role": "ramp",
        "type": "box",
        "centre": [0.5 * c10 + 0.5 * s10, 0.0, 0.5 * s10 - 0.5 * c10],
        "size": [1.0, 1.0, 1.0],
        "axis": "x",
        "pitch_deg": 10.0,
    }
    r_far = {
        "name": "r-far",
        "role": "ramp",
        "type": "box",
        "centre": [(0.5 + 0.0008) * c45, 0.0, -(0.5 + 0.0008) * c45],
        "size": [2.0, 1.0, 1.0],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    low_wall = {
        "name": "wall-low",
        "role": "wall",
        "type": "box",
        "centre": [0.0, 0.0, 0.11],
        "size": [0.1, 0.5, 0.1],
    }
    seam = realization._surface_normal_at(
        (0.0, 0.0, 0.0), [floor_below, r_left, r_right, r_far, low_wall], 0.1
    )
    assert abs(seam[0]) == pytest.approx(s10, abs=1e-12)
    assert seam[2] == pytest.approx(c10, abs=1e-12)

    # Confirm r_far alone IS within the 1 mm band and actually has strictly better
    # clearance than r_left, r_right, and +z against low_wall.
    seam_prims = realization.geometry_primitives(
        [floor_below, r_left, r_right, r_far, low_wall]
    )
    far_clear = min(
        realization.point_box_signed_distance((-0.1 * c45, 0.0, 0.1 * c45), p)
        for p in seam_prims
    )
    left_clear = min(
        realization.point_box_signed_distance((0.1 * s10, 0.0, 0.1 * c10), p)
        for p in seam_prims
    )
    assert far_clear > left_clear + 1e-3

    # A single pitched ramp at 0.0 away ignores a farther pitched ramp (0.8 mm away),
    # keeping its exact normal rather than entering the clearance tie-break.
    single_vs_far = realization._surface_normal_at(
        (0.0, 0.0, 0.0), [r_left, r_far], 0.1
    )
    assert single_vs_far == pytest.approx((s10, 0.0, c10), abs=1e-12)


def test_stepped_ramp_expanded_name_collisions_refused():
    """Stepped-ramp expanded names (<name>-step-<k>) cannot collide with other geometry."""
    from livingproof_sim_gazebo.simulator import GazeboSimulator

    base_doc, _ = _load_fixture("stepped-ramp.json")
    floor = next(g for g in base_doc["geometry"] if g["role"] == "floor")

    def _ramp(name: str, *, steps: int = 2, x: float = 1.0) -> dict:
        return {
            "name": name,
            "role": "ramp",
            "type": "steps",
            "centre": [x, 0.0, 0.1],
            "size": [1.0, 1.0, 0.2],
            "axis": "x",
            "steps": steps,
            "uphill": "+",
        }

    def _box(name: str, *, x: float = 3.0) -> dict:
        return {
            "name": name,
            "role": "obstacle",
            "type": "box",
            "centre": [x, 0.0, 0.1],
            "size": [0.2, 0.2, 0.2],
        }

    def _pitched_ramp(name: str, *, x: float = 3.0) -> dict:
        return {
            "name": name,
            "role": "ramp",
            "type": "box",
            "centre": [x, 0.0, 0.25],
            "size": [1.0, 1.0, 0.05],
            "axis": "x",
            "pitch_deg": 10.0,
        }

    def _doc(geoms: list[dict]) -> tuple[dict, dict, str]:
        doc = copy.deepcopy(base_doc)
        doc["geometry"] = geoms
        ext = realization.default_realization(doc["id"], doc["content_version"])
        digest = hashlib.sha256(json.dumps(doc).encode("utf-8")).hexdigest()
        return doc, ext, digest

    # Colliding orders: ramp-before-box, box-before-ramp, pitched-ramp-vs-ramp,
    # ramp-before-ramp, nested stepped ramp reversed, and multi-digit step index.
    collision_cases = [
        (
            "ramp_then_box",
            [floor, _ramp("ramp"), _box("ramp-step-1")],
            r"'ramp-step-1' collides",
        ),
        (
            "box_then_ramp",
            [floor, _box("ramp-step-1"), _ramp("ramp")],
            r"'ramp-step-1' collides",
        ),
        (
            "ramp_then_pitched_ramp",
            [floor, _ramp("ramp"), _pitched_ramp("ramp-step-1")],
            r"'ramp-step-1' collides",
        ),
        (
            "pitched_ramp_then_ramp",
            [floor, _pitched_ramp("ramp-step-1"), _ramp("ramp")],
            r"'ramp-step-1' collides",
        ),
        (
            "ramp_then_stepped_ramp",
            [floor, _ramp("r"), _ramp("r-step-1", x=3.0)],
            r"'r-step-1' collides",
        ),
        (
            "stepped_ramp_then_ramp",
            [floor, _ramp("r-step-1", x=3.0), _ramp("r")],
            r"'r-step-1' collides",
        ),
        (
            "multi_digit_step",
            [floor, _ramp("ramp", steps=10), _box("ramp-step-10")],
            r"'ramp-step-10' collides",
        ),
        (
            "colliding_name_before_type_check",
            [
                floor,
                _ramp("ramp"),
                {**_box("ramp-step-1"), "type": "mesh"},
            ],
            r"'ramp-step-1' collides",
        ),
    ]
    for label, geoms, match in collision_cases:
        doc, ext, digest = _doc(geoms)
        with pytest.raises(realization.Unsupported, match=match):
            realization.supported(doc, ext)
        with pytest.raises(realization.Unsupported, match=match):
            realization.to_sdf(doc, ext, sha256=digest)
        sim = GazeboSimulator()
        with pytest.raises(realization.Unsupported, match=match):
            sim.setup(
                {
                    "trial": f"collision-{label}",
                    "world": {"spec": doc, "sha256": digest},
                    "robot": None,
                }
            )

    # Raw name errors (duplicate, reserved) still win before collision checks.
    dup_doc, dup_ext, _ = _doc([floor, _ramp("ramp"), _box("ramp")])
    with pytest.raises(realization.Unsupported, match="duplicated"):
        realization.supported(dup_doc, dup_ext)
    res_doc, res_ext, _ = _doc([floor, _ramp("ramp"), _box("probe")])
    with pytest.raises(realization.Unsupported, match="reserved"):
        realization.supported(res_doc, res_ext)

    # Adjacent non-colliding names remain accepted (matching livingproof-sim-mujoco).
    ok_doc, ok_ext, ok_digest = _doc(
        [
            floor,
            _ramp("ramp", steps=2),
            _box("ramp-step-3", x=3.0),
            _box("ramp-step-01", x=4.0),
        ]
    )
    realization.supported(ok_doc, ok_ext)
    sdf = realization.to_sdf(ok_doc, ok_ext, sha256=ok_digest)
    assert 'name="ramp"' in sdf
    assert 'name="ramp-step-3"' in sdf
    assert 'name="ramp-step-01"' in sdf
    ok_sim = GazeboSimulator()
    ok_sim.setup(
        {
            "trial": "non-colliding-adjacent",
            "world": {"spec": ok_doc, "sha256": ok_digest},
            "robot": None,
        }
    )
    ok_sim.stop()

    # Invalid stepped ramp still fails geometry validation without crashing
    # (both alone and after a box named like one of its expanded steps).
    bad_ramp = _ramp("ramp", steps=2)
    bad_ramp["size"] = [1.0, -1.0, 0.2]
    for bad_geoms in ([floor, bad_ramp], [floor, _box("ramp-step-1"), bad_ramp]):
        bad_doc, bad_ext, _ = _doc(bad_geoms)
        with pytest.raises(realization.Unsupported, match="positive"):
            realization.supported(bad_doc, bad_ext)


def test_exact_large_coord_contacts_and_ray_cutoffs() -> None:
    """Exact Fraction fallbacks prevent cancellation, and ray_box_distance keeps tiny directions."""
    from fractions import Fraction

    import livingproof_sim_gazebo._robot_worker as worker_mod

    ident = (1.0, 0.0, 0.0, 0.0)
    unit_box = {"centre": [0.0, 0.0, 0.0], "size": [2.0, 2.0, 2.0], "quat": ident}

    # 1. ray_box_distance preserves tiny nonzero and grazing directions.
    assert (
        realization.ray_box_distance((-5.0, 0.0, 0.0), (0.0, 0.0, 0.0), unit_box)
        is None
    )
    assert realization.ray_box_distance(
        (-5.0, 0.0, 0.0), (1e-13, 0.0, 0.0), unit_box
    ) == pytest.approx(4e13, rel=1e-12, abs=0.0)
    far_box = {"centre": [1e6, 0.0, 0.0], "size": [2.0, 2.0, 2.0], "quat": ident}
    assert realization.ray_box_distance(
        (0.0, 0.0, 1.0 + 1e-7), (1.0, 0.0, -5e-13), far_box
    ) == pytest.approx(999999.0, rel=1e-12, abs=0.0)
    assert (
        realization.ray_box_distance(
            (-5.0, 0.0, 1.0 + 1e-10), (1.0, 0.0, -1e-13), unit_box
        )
        is None
    )
    assert realization.ray_box_distance(
        (1e100, 0.0, 0.0), (-1.0, 0.0, 0.0), unit_box
    ) == pytest.approx(1e100, rel=1e-12, abs=0.0)
    assert (
        realization.ray_box_distance(
            (1e307, 0.0, 0.0),
            (-1.0, 0.0, 0.0),
            {"centre": [-1e307, 0.0, 0.0], "size": [2.0, 2.0, 2.0], "quat": ident},
        )
        == 2e307
    )
    assert (
        realization.ray_box_distance((0.0, 0.0, 0.0), (1e-320, 0.0, 0.0), unit_box)
        == 0.0
    )
    assert (
        realization.ray_box_distance((-2.0, 0.0, 0.0), (1e-320, 0.0, 0.0), unit_box)
        is None
    )
    q45_z = (math.cos(math.pi / 8.0), 0.0, 0.0, math.sin(math.pi / 8.0))
    normal_tiny_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [1e-300, 1e-300, 1e-300],
        "quat": q45_z,
    }
    assert realization.ray_box_distance(
        (-1e-300, 0.0, 0.0), (1e-300, 0.0, 0.0), normal_tiny_box
    ) == pytest.approx(1.0 - math.sqrt(0.5), rel=1e-12, abs=0.0)
    tiny_rot_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [1e-320, 1e-320, 1e-320],
        "quat": q45_z,
    }
    tiny_rot_hit = realization.ray_box_distance(
        (-1e-320, 0.0, 0.0), (1e-320, 0.0, 0.0), tiny_rot_box
    )
    assert tiny_rot_hit is not None
    # Subnormal 1e-320 has reduced float mantissa precision after rotation;
    # the exact helper matches 1 - sqrt(0.5) to full float precision.
    assert tiny_rot_hit == pytest.approx(1.0 - math.sqrt(0.5), rel=1e-2, abs=0.0)
    assert realization._ray_box_distance_exact(
        (-1e-320, 0.0, 0.0),
        (1e-320, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (1e-320, 1e-320, 1e-320),
        q45_z,
    ) == pytest.approx(1.0 - math.sqrt(0.5), rel=1e-12, abs=0.0)

    # 2. _obb_box_contact_depth and _cylinder_box_contact_depth avoid large-box cancellation.
    for exp in (7, 8, 10, 12, 100, 307):
        span = 10.0**exp
        huge_box = {
            "centre": [span, 0.0, 0.0],
            "size": [2.0 * span, 2.0, 2.0],
            "quat": ident,
        }
        obb_depth = worker_mod._obb_box_contact_depth(
            (0.0, 0.0, 0.0), (0.5, 0.5, 0.5), ident, huge_box
        )
        assert obb_depth == 0.5
        cyl_depth = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 0.1, 0.5, ident, huge_box
        )
        assert cyl_depth == 0.1

    # Non-power-of-two depth matches exact Fraction arithmetic at 1e12.
    box_12 = {
        "centre": [1e12 + 0.1 - 0.0001, 0.0, 0.0],
        "size": [2e12, 2.0, 2.0],
        "quat": ident,
    }
    expected_12 = float(
        (Fraction(0.1) + Fraction(2e12) / 2) - Fraction(box_12["centre"][0])
    )
    assert (
        worker_mod._cylinder_box_contact_depth((0.0, 0.0, 0.0), 0.1, 0.5, ident, box_12)
        == expected_12
    )

    # 3. OBB boundary around 1e6 vs 1e6 + 1.0 remains consistent.
    for bound in (1e6, 1e6 + 1.0):
        b = {
            "centre": [bound, 0.0, 0.0],
            "size": [2.0 * bound, 2.0, 2.0],
            "quat": ident,
        }
        assert (
            worker_mod._obb_box_contact_depth(
                (0.0, 0.0, 0.0), (0.5, 0.5, 0.5), ident, b
            )
            == 0.5
        )

    # 4. Tilted cylinder against 2e100 shifted box matches exact analytic penetration.
    q45_y = (math.cos(math.pi / 8.0), 0.0, math.sin(math.pi / 8.0), 0.0)
    huge_shift = {"centre": [1e100, 0.0, 0.0], "size": [2e100, 2.0, 2.0], "quat": ident}
    assert worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 0.1, 0.5, q45_y, huge_shift, 1e-6
    ) == pytest.approx(0.6 * math.sqrt(0.5), rel=1e-12, abs=0.0)

    # 5. Fast path matches exact Fraction path on a tilted cylinder and rotated box.
    tilted_box = {"centre": [0.25, -0.1, 0.15], "size": [0.8, 0.6, 0.5], "quat": q45_z}
    d_fast = worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 0.2, 0.4, q45_y, tilted_box, 1e-6
    )
    d_exact = worker_mod._cylinder_box_contact_depth_exact(
        (0.0, 0.0, 0.0),
        0.2,
        0.4,
        q45_y,
        (0.25, -0.1, 0.15),
        (0.8, 0.6, 0.5),
        q45_z,
        1e-6,
    )
    assert d_fast is not None and d_exact is not None
    assert d_fast == pytest.approx(d_exact, rel=1e-12, abs=1e-12)

    # 6. Empty-slab exact tolerance boundaries and zero-radius cylinder contact.
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.1,
            0.5,
            ident,
            (0.0, 0.0, 1.0 + 0.5e-6),
            (1.0, 1.0, 1.0),
            ident,
            1e-6,
        )
        == 0.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.1,
            0.5,
            ident,
            (0.6 + 0.8e-6, 0.0, 1.0 + 0.8e-6),
            (1.0, 1.0, 1.0),
            ident,
            1e-6,
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.1,
            0.5,
            ident,
            (0.6 + 0.6e-6, 0.0, 1.0 + 0.6e-6),
            (1.0, 1.0, 1.0),
            ident,
            1e-6,
        )
        == 0.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.0,
            0.5,
            ident,
            (1e100, 0.0, 0.0),
            (2e100, 2.0, 2.0),
            ident,
            1e-6,
        )
        == 0.0
    )

    # 7. compute_sensor_values rangefinder sees grazing ray hit on a box at 1e6.
    # Rotate slightly past +x around +y so z component is -5e-13 while x is ~1.0.
    half_down = 0.5 * math.atan2(1.0, -5e-13)
    sensors = [
        {
            "name": "rf",
            "type": "rangefinder",
            "link": "base",
            "local_pos": [0.0, 0.0, 1.0 + 1e-7],
            "local_quat": [math.cos(half_down), 0.0, math.sin(half_down), 0.0],
        }
    ]
    link_states = {
        "base": {
            "pos": [0.0, 0.0, 0.0],
            "quat": list(ident),
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 0.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    rf_geom = [
        {
            "name": "target",
            "type": "box",
            "role": "obstacle",
            "centre": [1e6, 0.0, 0.0],
            "size": [2.0, 2.0, 2.0],
        }
    ]
    reading = worker_mod.compute_sensor_values(
        sensors, link_states, (0.0, 0.0, -9.81), rf_geom
    )
    assert reading["rf"][0] == pytest.approx(999999.0, rel=1e-12, abs=0.0)

    # 8. Rotated subnormal ray direction flips and +0.0 sign normalization.
    for ox, oy, expected_hit in (
        (-1e-322, 0.0, 5.85786437626905),
        (-1.5e-322, 0.0, 15.85786437626905),
        (-1e-322, -5e-323, 15.857864376269049),
    ):
        got_sub = realization.ray_box_distance(
            (ox, oy, 0.0),
            (5e-324, 0.0, 0.0),
            {
                "centre": [0.0, 0.0, 0.0],
                "size": [1e-322, 1e-322, 1e-322],
                "quat": q45_z,
            },
        )
        assert got_sub == pytest.approx(expected_hit, rel=1e-12, abs=0.0)
    zero_box = {"centre": [0.0, 0.0, 0.0], "size": [0.0, 0.0, 0.0], "quat": ident}
    zero_hit = realization.ray_box_distance((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), zero_box)
    assert zero_hit == 0.0 and math.copysign(1.0, zero_hit) > 0.0

    # 9. Large-radius cylinder vs rotated box avoids 53-bit xy_len cancellation.
    baxes_q45 = tuple(
        realization._quat_rotate_rational(tuple(Fraction(v) for v in q45_z), e)
        for e in (
            (Fraction(1), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(1), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(1)),
        )
    )
    b0 = baxes_q45[0]
    b0_xy_sq = b0[0] * b0[0] + b0[1] * b0[1]
    for r_val in (1e10, 1e16, 1e20, 1e50, 1e100):
        c_val = (r_val + 0.5) / math.sqrt(2.0)
        box_lr = {"centre": [c_val, c_val, 0.0], "size": [2.0, 2.0, 2.0], "quat": q45_z}
        got_lr = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), r_val, r_val, ident, box_lr, 1e-6
        )
        bc_q = (Fraction(c_val), Fraction(c_val), Fraction(0))
        num_q = Fraction(1) - abs(worker_mod._dot_exact(bc_q, b0))
        r_q = Fraction(r_val)
        diff_q = r_q * r_q * b0_xy_sq - num_q * num_q
        s_q = max(abs(num_q), r_q)
        denom_q = math.sqrt(float((r_q / s_q) ** 2 * b0_xy_sq)) - float(num_q / s_q)
        exp_lr = float((diff_q / s_q) / Fraction(denom_q))
        assert got_lr is not None
        assert got_lr == pytest.approx(exp_lr, rel=1e-12, abs=0.0)

    # 10. Non-axis-aligned long box (2e16 and 2e100) preserves exact rim-vs-edge orthogonality.
    q_arb1 = (
        math.cos(0.37),
        0.1 * math.sin(0.37),
        0.2 * math.sin(0.37),
        math.sqrt(0.95) * math.sin(0.37),
    )
    q_arb1_f = tuple(Fraction(v) for v in q_arb1)
    arb_axes = tuple(
        realization._quat_rotate_rational(q_arb1_f, e)
        for e in (
            (Fraction(1), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(1), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(1)),
        )
    )
    n_ex = tuple(arb_axes[1][i] + arb_axes[2][i] for i in range(3))
    n_ex_len = math.sqrt(float(worker_mod._dot_exact(n_ex, n_ex)))
    n_ex_u = tuple(float(c) / n_ex_len for c in n_ex)
    cext = 0.5 * math.hypot(n_ex_u[0], n_ex_u[1]) + 0.5 * abs(n_ex_u[2])
    edge_pt = tuple(arb_axes[1][i] + arb_axes[2][i] for i in range(3))
    cyl_pos = tuple(float(edge_pt[i]) + (cext - 0.15) * n_ex_u[i] for i in range(3))
    # Compare against a dense scan on the exact (arb_axes[1], arb_axes[2]) circle.
    dense_min = math.inf
    for k in range(3600):
        th = math.pi * k / 3600.0
        n_sc = tuple(
            math.cos(th) * float(arb_axes[1][i]) + math.sin(th) * float(arb_axes[2][i])
            for i in range(3)
        )
        be_sc = abs(sum(float(arb_axes[1][i]) * n_sc[i] for i in range(3))) + abs(
            sum(float(arb_axes[2][i]) * n_sc[i] for i in range(3))
        )
        ce_sc = 0.5 * math.hypot(n_sc[0], n_sc[1]) + 0.5 * abs(n_sc[2])
        dense_min = min(
            dense_min,
            be_sc + ce_sc - abs(sum((-cyl_pos[i]) * n_sc[i] for i in range(3))),
        )
    got_longs = []
    for long_len in (2e16, 2e100):
        long_box = {
            "centre": [0.0, 0.0, 0.0],
            "size": [long_len, 2.0, 2.0],
            "quat": q_arb1,
        }
        got_long = worker_mod._cylinder_box_contact_depth(
            cyl_pos, 0.5, 0.5, ident, long_box, 1e-6
        )
        assert got_long is not None
        assert got_long <= dense_min + 1e-12
        assert got_long == pytest.approx(dense_min, rel=1e-6, abs=0.0)
        assert got_long < 0.15  # strictly below edge direction and 0.16488 face normal
        got_longs.append(got_long)
    assert got_longs[0] == got_longs[1]

    # 11. OBB boundary around 1e6 vs 1e6 + 1.0 remains consistent for tol == 0.0.
    for bound in (1e6, 1e6 + 1.0):
        rot_box = {
            "centre": [bound, 0.0, 0.0],
            "size": [bound, bound, bound],
            "quat": q45_z,
        }
        cx_sep = bound - 0.5 * bound * math.sqrt(2.0) - 0.5
        if bound > 1e6:
            assert (
                worker_mod._obb_box_contact_depth(
                    (cx_sep, 0.0, 0.0), (0.5, 0.5, 0.5), ident, rot_box, 0.0
                )
                is None
            )

    # 12. Distinct narrow corner azimuths (1e10, +-4, z) are not merged by a 1e-9 tolerance.
    narrow_box = {
        "centre": [1e10, 0.0, 0.0],
        "size": [2e10 - 2.0, 8.0, 2.0],
        "quat": ident,
    }
    narrow_depth = worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 1.5, 0.5, ident, narrow_box, 1e-6
    )
    assert narrow_depth == pytest.approx(0.5, rel=1e-12, abs=0.0)


def test_cylinder_tilted_tolerance_and_odd_half_extents():
    import random

    import livingproof_sim_gazebo._robot_worker as worker_mod

    ident = (1.0, 0.0, 0.0, 0.0)
    ang75 = math.radians(75.0)
    q_m75 = (math.cos(-0.5 * ang75), 0.0, math.sin(-0.5 * ang75), 0.0)
    q_m75_neg = (q_m75[0], q_m75[1], -q_m75[2], q_m75[3])

    # 1. Empty-slab 75-degree tilted box (true min distance ~0.101862 > tol=0.1)
    # must not report a false-positive contact on either +z or -z cylinder cap.
    hx, hy, hz = 0.001, 0.01, 1.0
    corners_rel = [
        realization._quat_rotate(q_m75, (sx * hx, sy * hy, sz * hz))
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ]
    low = min(corners_rel, key=lambda c: c[2])
    bc = (1.095 - low[0], -low[1], 1.08 - low[2])
    box_empty_pos = {
        "centre": bc,
        "size": (2.0 * hx, 2.0 * hy, 2.0 * hz),
        "quat": q_m75,
    }
    box_empty_neg = {
        "centre": (bc[0], bc[1], -bc[2]),
        "size": (2.0 * hx, 2.0 * hy, 2.0 * hz),
        "quat": q_m75_neg,
    }
    for box_case in (box_empty_pos, box_empty_neg):
        assert (
            worker_mod._cylinder_box_contact_depth(
                (0.0, 0.0, 0.0), 1.0, 1.0, ident, box_case, tol=0.1
            )
            is None
        )
        assert (
            worker_mod._cylinder_box_contact_depth_exact(
                (0.0, 0.0, 0.0),
                1.0,
                1.0,
                ident,
                box_case["centre"],
                box_case["size"],
                box_case["quat"],
                0.1,
            )
            is None
        )
        assert (
            worker_mod._cylinder_box_contact_depth(
                (0.0, 0.0, 0.0), 1.0, 1.0, ident, box_case, tol=0.105
            )
            == 0.0
        )
        assert (
            worker_mod._cylinder_box_contact_depth_exact(
                (0.0, 0.0, 0.0),
                1.0,
                1.0,
                ident,
                box_case["centre"],
                box_case["size"],
                box_case["quat"],
                0.105,
            )
            == 0.0
        )

    # 2. Non-empty slab 15-degree pitched ramp passing close above cylinder top rim
    # must not be rejected prematurely when slab distance > radius + tol.
    box_ramp = {"centre": (1.02, 0.0, 1.0), "size": (0.002, 0.02, 2.0), "quat": q_m75}
    for tol, expected in ((0.01, 0.0), (0.0042, 0.0), (0.0041, None), (0.0, None)):
        assert (
            worker_mod._cylinder_box_contact_depth(
                (0.0, 0.0, 0.0), 1.0, 1.0, ident, box_ramp, tol=tol
            )
            == expected
        )
        assert (
            worker_mod._cylinder_box_contact_depth_exact(
                (0.0, 0.0, 0.0),
                1.0,
                1.0,
                ident,
                box_ramp["centre"],
                box_ramp["size"],
                box_ramp["quat"],
                tol,
            )
            == expected
        )
    box_ramp_default_tol = {
        "centre": (1.0 + 2e-6, 0.0, 1.0),
        "size": (2e-9, 0.02, 2.0),
        "quat": q_m75,
    }
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 1.0, 1.0, ident, box_ramp_default_tol
        )
        == 0.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            1.0,
            1.0,
            ident,
            box_ramp_default_tol["centre"],
            box_ramp_default_tol["size"],
            box_ramp_default_tol["quat"],
            worker_mod._CONTACT_TOL,
        )
        == 0.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 1.0, 1.0, ident, box_ramp_default_tol, tol=5e-7
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            1.0,
            1.0,
            ident,
            box_ramp_default_tol["centre"],
            box_ramp_default_tol["size"],
            box_ramp_default_tol["quat"],
            5e-7,
        )
        is None
    )

    # 3. Disjoint boxes inside tol_half disk (including radius=0) agree with exact.
    box_r0 = {"centre": (0.05, 0.0, 1.05), "size": (0.01, 0.01, 0.01), "quat": ident}
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 0.0, 1.0, ident, box_r0, tol=0.1
        )
        == 0.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.0,
            1.0,
            ident,
            box_r0["centre"],
            box_r0["size"],
            ident,
            0.1,
        )
        == 0.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 0.0, 1.0, ident, box_r0, tol=0.05
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.0,
            1.0,
            ident,
            box_r0["centre"],
            box_r0["size"],
            ident,
            0.05,
        )
        is None
    )
    box_above = {"centre": (0.2, 0.1, 1.08), "size": (0.1, 0.1, 0.02), "quat": q_m75}
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 1.0, 1.0, ident, box_above, tol=0.1
        )
        == 0.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            1.0,
            1.0,
            ident,
            box_above["centre"],
            box_above["size"],
            q_m75,
            0.1,
        )
        == 0.0
    )

    # 4. Scaled and exact cylinder-vs-OBB paths agree on random 3D poses and tolerances.
    rng = random.Random(42)
    for _ in range(40):
        r = rng.uniform(0.1, 1.5)
        hl = rng.uniform(0.1, 1.5)
        qcn = realization._normalize_quat_float(
            tuple(rng.gauss(0.0, 1.0) for _ in range(4))
        )
        qbn = realization._normalize_quat_float(
            tuple(rng.gauss(0.0, 1.0) for _ in range(4))
        )
        bs = tuple(rng.uniform(0.05, 1.5) for _ in range(3))
        bc = tuple(rng.uniform(-1.5, 1.5) for _ in range(3))
        tol = rng.choice((0.0, 1e-6, 0.05, 0.2))
        got_s = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), r, hl, qcn, {"centre": bc, "size": bs, "quat": qbn}, tol
        )
        got_e = worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0), r, hl, qcn, bc, bs, qbn, tol
        )
        assert (got_s is None) == (got_e is None)
        if got_s is not None:
            assert got_s == pytest.approx(got_e, abs=1e-6)

    # 5. Odd subnormal and odd normal (< 2 * DBL_MIN) box sizes route to exact fallback
    # so 0.5 * size rounding cannot move box boundaries by 1-2 ULPs or produce -0.0.
    sub = math.nextafter(0.0, 1.0)
    s_odd3 = sys.float_info.min + 3.0 * sub
    o_odd3 = 0.5 * sys.float_info.min + 2.0 * sub
    box_odd3 = {"centre": (0.0, 0.0, 0.0), "size": (s_odd3, 1.0, 1.0), "quat": ident}
    s_odd1 = sys.float_info.min + sub
    box_odd1 = {"centre": (0.0, 0.0, 0.0), "size": (s_odd1, 1.0, 1.0), "quat": ident}
    box_3sub = {"centre": (0.0, 0.0, 0.0), "size": (3.0 * sub, 1.0, 1.0), "quat": ident}
    box_1sub = {"centre": (0.0, 0.0, 0.0), "size": (sub, 1.0, 1.0), "quat": ident}

    assert (
        realization.ray_box_distance((o_odd3, 0.0, 0.0), (1.0, 0.0, 0.0), box_odd3)
        is None
    )
    assert (
        realization.ray_box_distance((2.0 * sub, 0.0, 0.0), (1.0, 0.0, 0.0), box_3sub)
        is None
    )
    assert (
        realization.ray_box_distance((sub, 0.0, 0.0), (1.0, 0.0, 0.0), box_3sub) == 0.0
    )
    assert (
        realization.ray_box_distance((sub, 0.0, 0.0), (-1.0, 0.0, 0.0), box_1sub) == 0.0
    )

    pt_in = realization.point_box_signed_distance(
        (0.5 * sys.float_info.min, 0.0, 0.0), box_odd1
    )
    assert pt_in == 0.0 and math.copysign(1.0, pt_in) > 0.0
    assert (
        realization.point_box_signed_distance(
            (0.5 * sys.float_info.min + sub, 0.0, 0.0), box_odd1
        )
        == 0.0
    )
    assert (
        realization.segment_box_distance(
            (0.5 * sys.float_info.min + sub, 0.0, 0.0),
            (0.5 * sys.float_info.min + sub, 0.0, 0.0),
            box_odd1,
        )
        == 0.0
    )

    assert (
        worker_mod._obb_box_contact_depth(
            (o_odd3, 0.0, 0.0), (0.0, 0.0, 0.0), ident, box_odd3, 0.0
        )
        is None
    )
    assert (
        worker_mod._obb_box_contact_depth(
            (2.0 * sub, 0.0, 0.0), (0.0, 0.0, 0.0), ident, box_3sub, 0.0
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth(
            (2.0 * sub, 0.0, 0.0), 0.0, 0.0, ident, box_3sub, 0.0
        )
        is None
    )
    assert (
        worker_mod._capsule_box_contact_depth(
            (2.0 * sub, 0.0, 0.0), (2.0 * sub, 0.0, 0.0), 0.0, box_3sub, 0.0
        )
        is None
    )
    assert (
        worker_mod._capsule_box_contact_depth(
            (sub, 0.0, 0.0), (sub, 0.0, 0.0), 0.0, box_3sub, 0.0
        )
        == 0.0
    )

    # 6. Huge-coordinate and huge-tolerance cylinder-box separation cases remain None
    # without overflowing or dropping -inf separation.
    box_huge_sep = {
        "centre": (1e308, 0.0, 0.0),
        "size": (1.0, 1.0, 1.0),
        "quat": (0.8, 0.2, 0.4, 0.3),
    }
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 0.5, 0.5, (0.9, 0.1, 0.2, 0.3), box_huge_sep, tol=1e-6
        )
        is None
    )
    box_huge_tol = {
        "centre": (1e308, 1e308, 1e308),
        "size": (1e307, 1e307, 1e307),
        "quat": (0.7, 0.3, 0.4, 0.5),
    }
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 1e307, 1e307, (0.8, 0.2, 0.4, 0.3), box_huge_tol, tol=1e308
        )
        is None
    )


def test_capsule_odd_half_endpoints_and_dbl_min_minus_sub():
    import livingproof_sim_gazebo._robot_worker as worker_mod

    sub = math.nextafter(0.0, 1.0)
    dbl_min = sys.float_info.min
    dbl_min_minus_sub = math.nextafter(dbl_min, 0.0)
    two_min_minus_sub = math.nextafter(2.0 * dbl_min, 0.0)
    ident = (1.0, 0.0, 0.0, 0.0)

    capsule_cases = [
        (
            (sub, 0.0, 0.0),
            (sub, 0.0, 0.0),
            0.0,
            (0.0, 0.0, 0.0),
            (2.0 * sub, 2.0 * sub, 2.0 * sub),
            ident,
            0.0,
            0.0,
        ),
        (
            (sub, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            0.0,
            (sub, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            ident,
            0.0,
            0.0,
        ),
        (
            (0.0, 0.0, 0.0),
            (sub, 0.0, 0.0),
            0.0,
            (sub, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            ident,
            0.0,
            0.0,
        ),
        (
            (-sub, 0.0, 0.0),
            (-sub, 0.0, 0.0),
            0.0,
            (0.0, 0.0, 0.0),
            (2.0 * sub, 2.0 * sub, 2.0 * sub),
            ident,
            0.0,
            0.0,
        ),
        (
            (sub, 0.0, 0.0),
            (sub, 0.0, 0.0),
            sub,
            (2.0 * sub, 0.0, 0.0),
            (2.0 * sub, 2.0 * sub, 2.0 * sub),
            ident,
            0.0,
            sub,
        ),
        (
            (sub, 0.0, 0.0),
            (sub, 0.0, 0.0),
            sub,
            (0.0, 0.0, 0.0),
            (2.0 * sub, 2.0 * sub, 2.0 * sub),
            ident,
            0.0,
            sub,
        ),
        (
            (two_min_minus_sub, 0.0, 0.0),
            (two_min_minus_sub, 0.0, 0.0),
            0.0,
            (two_min_minus_sub, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            ident,
            0.0,
            0.0,
        ),
        (
            (two_min_minus_sub, 0.0, 0.0),
            (two_min_minus_sub, 0.0, 0.0),
            0.0,
            (dbl_min, 0.0, 0.0),
            (2.0 * dbl_min, 2.0 * dbl_min, 2.0 * dbl_min),
            ident,
            0.0,
            sub,
        ),
        (
            (dbl_min_minus_sub, 0.0, 0.0),
            (dbl_min_minus_sub, 0.0, 0.0),
            0.0,
            (0.0, 0.0, 0.0),
            (2.0 * dbl_min, 2.0 * dbl_min, 2.0 * dbl_min),
            ident,
            0.0,
            sub,
        ),
    ]
    for p0, p1, r, bc, bs, bq, tol, want in capsule_cases:
        box = {"centre": bc, "size": bs, "quat": bq}
        got = worker_mod._capsule_box_contact_depth(p0, p1, r, box, tol=tol)
        expected = worker_mod._capsule_box_contact_depth_exact(
            p0, p1, r, bc, bs, bq, tol
        )
        assert got == expected == want

    # Odd box sizes just below DBL_MIN and 2 * DBL_MIN route to exact fallbacks.
    for size_x in (dbl_min_minus_sub, two_min_minus_sub):
        half_ceil = 0.5 * math.nextafter(size_x, math.inf)
        box = {"centre": (0.0, 0.0, 0.0), "size": (size_x, 1.0, 1.0), "quat": ident}
        assert (
            realization.ray_box_distance((half_ceil, 0.0, 0.0), (1.0, 0.0, 0.0), box)
            is None
        )
        assert (
            realization.ray_box_distance(
                (half_ceil - sub, 0.0, 0.0), (1.0, 0.0, 0.0), box
            )
            == 0.0
        )
        assert realization.point_box_signed_distance((half_ceil, 0.0, 0.0), box) == 0.0
        assert (
            realization.point_box_signed_distance((half_ceil + sub, 0.0, 0.0), box)
            == 2.0 * sub
        )
        assert (
            realization.segment_box_distance(
                (half_ceil, 0.0, 0.0), (half_ceil, 0.0, 0.0), box
            )
            == 0.0
        )
        assert (
            worker_mod._obb_box_contact_depth(
                (half_ceil, 0.0, 0.0), (0.0, 0.0, 0.0), ident, box, 0.0
            )
            is None
        )
        assert (
            worker_mod._cylinder_box_contact_depth(
                (half_ceil, 0.0, 0.0), 0.0, 0.0, ident, box, 0.0
            )
            is None
        )
        assert (
            worker_mod._capsule_box_contact_depth(
                (half_ceil, 0.0, 0.0), (half_ceil, 0.0, 0.0), 0.0, box, 0.0
            )
            is None
        )


def test_negative_tol_contact_depth_parity():
    import livingproof_sim_gazebo._robot_worker as worker_mod

    ident = (1.0, 0.0, 0.0, 0.0)
    unit_box = {"centre": (0.0, 0.0, 0.0), "size": (1.0, 1.0, 1.0), "quat": ident}
    pt_box = {"centre": (0.0, 0.0, 0.0), "size": (0.0, 0.0, 0.0), "quat": ident}

    # Capsule: dist == 0.0 still checks real SAT depth when tol < -radius (or r == 0).
    for r, tol, expected in (
        (0.1, -0.5, 0.6),
        (0.1, -1.0, None),
        (0.0, -0.5, 0.5),
        (0.0, -0.6, None),
        (0.0, -0.0, 0.5),
    ):
        got_c = worker_mod._capsule_box_contact_depth(
            (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), r, unit_box, tol=tol
        )
        got_ce = worker_mod._capsule_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            r,
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            ident,
            tol,
        )
        if expected is None:
            assert got_c is None and got_ce is None
        else:
            assert got_c == pytest.approx(expected)
            assert got_ce == pytest.approx(expected)

    assert (
        worker_mod._capsule_box_contact_depth(
            (0.05, 0.0, 0.0), (0.05, 0.0, 0.0), 0.1, pt_box, tol=-0.15
        )
        is None
    )
    assert worker_mod._capsule_box_contact_depth(
        (0.05, 0.0, 0.0), (0.05, 0.0, 0.0), 0.1, pt_box, tol=-0.02
    ) == pytest.approx(0.05)

    # Cylinder: dist_2d == 0.0 still checks real depth when tol < -radius.
    for r, tol, expected in (
        (0.1, -0.15, 0.6),
        (0.1, -0.5, 0.6),
        (0.1, -1.0, None),
        (0.0, -0.5, 0.5),
        (0.0, -0.0, 0.5),
    ):
        got_s = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), r, 0.1, ident, unit_box, tol=tol
        )
        got_e = worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0), r, 0.1, ident, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), ident, tol
        )
        if expected is None:
            assert got_s is None and got_e is None
        else:
            assert got_s == pytest.approx(expected)
            assert got_e == pytest.approx(expected)

    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.55, 0.0, 0.0), 0.1, 0.1, ident, unit_box, tol=-0.15
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.55, 0.0, 0.0),
            0.1,
            0.1,
            ident,
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            ident,
            -0.15,
        )
        is None
    )
    assert worker_mod._cylinder_box_contact_depth(
        (0.55, 0.0, 0.0), 0.1, 0.1, ident, unit_box, tol=-0.02
    ) == pytest.approx(0.05)
    assert worker_mod._cylinder_box_contact_depth_exact(
        (0.55, 0.0, 0.0),
        0.1,
        0.1,
        ident,
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        ident,
        -0.02,
    ) == pytest.approx(0.05)


def test_disjoint_slab_tol_pts_skip_and_tilted_tangent(monkeypatch):
    import livingproof_sim_gazebo._robot_worker as worker_mod

    ident = (1.0, 0.0, 0.0, 0.0)
    yaw_45 = (math.cos(math.pi / 8.0), 0.0, 0.0, math.sin(math.pi / 8.0))

    scaled_calls = 0
    exact_calls = 0
    orig_scaled = worker_mod._slab_projection_points
    orig_exact = worker_mod._slab_projection_points_exact

    def count_scaled(*args, **kwargs):
        nonlocal scaled_calls
        scaled_calls += 1
        return orig_scaled(*args, **kwargs)

    def count_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_exact(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "_slab_projection_points", count_scaled)
    monkeypatch.setattr(worker_mod, "_slab_projection_points_exact", count_exact)

    # Non-empty-slab disjoint upright boxes (identity and pure yaw) skip tol_pts.
    for bquat in (ident, yaw_45):
        scaled_calls = exact_calls = 0
        box = {"centre": (2.0, 0.0, 0.0), "size": (1.0, 1.0, 1.0), "quat": bquat}
        assert (
            worker_mod._cylinder_box_contact_depth(
                (0.0, 0.0, 0.0), 0.2, 0.5, ident, box, tol=0.1
            )
            is None
        )
        assert scaled_calls == 1
        assert (
            worker_mod._cylinder_box_contact_depth_exact(
                (0.0, 0.0, 0.0),
                0.2,
                0.5,
                ident,
                (2.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                bquat,
                0.1,
            )
            is None
        )
        assert exact_calls == 1

    # Non-orthogonal float box_axes_c (q_cyl == q_box where ax2 has x=y=0.0 while
    # ax0[2] and ax1[2] are ~1e-16): slope amplification across the 10 m edge
    # shifts float slab_pts by ~5.13 m, so _slab_projection_err delegates to
    # exact (which resolves dist_2d = 0.6 <= 1.0 in 1 slab call) and returns 0.0.
    q_round = (
        0.5250216001503025,
        0.07875806023925147,
        0.5572529572611165,
        0.06070734439035497,
    )
    bc_round = (1.3017839590691693, -1.4487671940846414, 5.344757444566994)
    box_round = {"centre": bc_round, "size": (10.0, 1.0, 1.0), "quat": q_round}
    scaled_calls = exact_calls = 0
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 0.5, 0.5, q_round, box_round, tol=0.5
        )
        == 0.0
    )
    assert scaled_calls == 1
    assert exact_calls == 1
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.5,
            0.5,
            q_round,
            bc_round,
            (10.0, 1.0, 1.0),
            q_round,
            0.5,
        )
        == 0.0
    )

    # Empty-slab upright box still computes tol_pts and finds a near-touch contact.
    scaled_calls = exact_calls = 0
    box_above = {"centre": (0.0, 0.0, 1.05), "size": (1.0, 1.0, 1.0), "quat": ident}
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 0.2, 0.5, ident, box_above, tol=0.1
        )
        == 0.0
    )
    assert scaled_calls == 2
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.2,
            0.5,
            ident,
            (0.0, 0.0, 1.05),
            (1.0, 1.0, 1.0),
            ident,
            0.1,
        )
        == 0.0
    )
    assert exact_calls == 2

    # Non-empty-slab tilted box whose expanded slice reaches exact tangent d2_sq == r_q^2.
    # All inputs are exact dyadic rationals; q=(3, 0, 1, 0) rotates around Y by (cos=4/5, sin=3/5).
    # In slab [-1.5, 1.5], min x is 4.0 - 0.5 = 3.5 > r + tol = 2.75 (is_disjoint=True);
    # in expanded slab [-3.75, 3.75], min x is 4.0 - 3.5 = 0.5 == r (exact tangent).
    tilt_y = (3.0, 0.0, 1.0, 0.0)
    exact_calls = 0
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.5,
            1.5,
            ident,
            (4.0, 0.0, 4.875),
            (6.0, 6.0, 6.0),
            tilt_y,
            2.25,
        )
        == 0.0
    )
    assert exact_calls == 2
    scaled_calls = 0
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0),
            0.5,
            1.5,
            ident,
            {"centre": (4.0, 0.0, 4.875), "size": (6.0, 6.0, 6.0), "quat": tilt_y},
            tol=2.25,
        )
        == 0.0
    )
    assert scaled_calls == 2


def test_capsule_and_obb_mixed_magnitude_cancellation_and_tol_fallback(monkeypatch):
    import livingproof_sim_gazebo._robot_worker as worker_mod

    ident = (1.0, 0.0, 0.0, 0.0)
    unit_box = {"centre": (0.0, 0.0, 0.0), "size": (1.0, 1.0, 1.0), "quat": ident}

    # Mixed-magnitude cancellation in mid, half_axis, delta, and SAT penetration.
    capsule_cases = [
        ((1e5, 0.0, 0.0), (-1e-12, 0.0, 0.0), 0.1, unit_box, 0.0),
        (
            (1e5, 0.0, 0.0),
            (1e5 + 1e-11, 1e-11, 0.0),
            0.0,
            {"centre": (1e5, 0.0, 0.0), "size": (1e-11, 1e-11, 1.0), "quat": ident},
            0.0,
        ),
        (
            (1e6, 0.0, 0.0),
            (-1e6, 1e-12, 0.0),
            0.0,
            {"centre": (0.0, 1e-12, 0.0), "size": (1.0, 1e-12, 1.0), "quat": ident},
            0.0,
        ),
        (
            (0.0, 0.0, 0.0),
            (1e-12, 0.0, 0.0),
            1e-12,
            {"centre": (1e5, 0.0, 0.0), "size": (2e5 + 1e-12, 1.0, 1.0), "quat": ident},
            0.0,
        ),
    ]
    for p0, p1, radius, box, tol in capsule_cases:
        got = worker_mod._capsule_box_contact_depth(p0, p1, radius, box, tol=tol)
        expected = worker_mod._capsule_box_contact_depth_exact(
            p0, p1, radius, box["centre"], box["size"], box["quat"], tol
        )
        assert got == expected

    # OBB mixed-magnitude SAT gap cancellation (previously returned 0.0 vs exact 1e-12).
    obb_box = {
        "centre": (1e5, 0.0, 0.0),
        "size": (2e5 + 1e-12, 1.0, 1.0),
        "quat": ident,
    }
    assert worker_mod._obb_box_contact_depth(
        (0.0, 0.0, 0.0), (1e-12, 0.5, 0.5), ident, obb_box, tol=0.0
    ) == worker_mod._obb_box_contact_depth_exact(
        (0.0, 0.0, 0.0),
        (1e-12, 0.5, 0.5),
        ident,
        obb_box["centre"],
        obb_box["size"],
        ident,
        0.0,
    )

    # Capsule dist == 0.0 with |tol_f| > 1e6 routes to exact fallback.
    exact_calls = 0
    orig_cap_exact = worker_mod._capsule_box_contact_depth_exact

    def spy_cap_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_cap_exact(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "_capsule_box_contact_depth_exact", spy_cap_exact)
    big_box = {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 2.0), "quat": ident}
    for tol in (-1e308, 1e308, -1e7, 1e7):
        exact_calls = 0
        got = worker_mod._capsule_box_contact_depth(
            (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0.5, big_box, tol=tol
        )
        expected = orig_cap_exact(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            0.5,
            (0.0, 0.0, 0.0),
            (2.0, 2.0, 2.0),
            ident,
            tol,
        )
        assert got == expected
        assert exact_calls == 1

    # Capsule dist > 0.0 preserves Euclidean corner distance even when r_f > 1e6,
    # while checking the r_f + tol_f boundary with exact Fraction arithmetic.
    exact_calls = 0
    corner_pt = (2.0, 2.0, 2.0)
    corner_depth = worker_mod._capsule_box_contact_depth(
        corner_pt, corner_pt, 1e7, big_box, tol=0.0
    )
    assert corner_depth == pytest.approx(1e7 - math.sqrt(3.0), rel=0.0, abs=1e-9)
    assert exact_calls == 0

    assert (
        worker_mod._capsule_box_contact_depth(
            (2.0, 0.0, 0.0), (2.0, 0.0, 0.0), 1e-16, big_box, tol=1.0
        )
        == 0.0
    )
    assert (
        worker_mod._capsule_box_contact_depth(
            (2.0, 0.0, 0.0),
            (2.0, 0.0, 0.0),
            1.0,
            big_box,
            tol=-math.ldexp(1.0, -54),
        )
        is None
    )
    assert (
        worker_mod._capsule_box_contact_depth(
            (2.0 + math.ldexp(1.0, -51), 0.0, 0.0),
            (2.0 + math.ldexp(1.0, -51), 0.0, 0.0),
            1e-16,
            big_box,
            tol=1.0,
        )
        is None
    )
    # Exact depth for point at origin vs box spanning [1e308 - 1, 1e308 + 1]
    # with radius 1e308 is 1e308 - (1e308 - 1.0) == 1.0 (not lossy float64 0.0).
    assert (
        worker_mod._capsule_box_contact_depth(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            1e308,
            {"centre": (1e308, 0.0, 0.0), "size": (2.0, 2.0, 2.0), "quat": ident},
            tol=1e308,
        )
        == 1.0
    )
    assert exact_calls == 0

    # Ordinary robot-scale capsule and OBB contacts stay on the float64 fast path.
    orig_obb_exact = worker_mod._obb_box_contact_depth_exact
    obb_exact_calls = 0

    def spy_obb_exact(*args, **kwargs):
        nonlocal obb_exact_calls
        obb_exact_calls += 1
        return orig_obb_exact(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "_obb_box_contact_depth_exact", spy_obb_exact)
    floor = {"centre": (0.0, 0.0, -0.05), "size": (10.0, 10.0, 0.1), "quat": ident}
    assert worker_mod._capsule_box_contact_depth(
        (1.0, 0.2, 0.04), (1.0, 0.2, 0.34), 0.05, floor, tol=1e-6
    ) == pytest.approx(0.01)
    assert worker_mod._obb_box_contact_depth(
        (1.0, 0.2, 0.04), (0.1, 0.05, 0.05), ident, floor, tol=1e-6
    ) == pytest.approx(0.01)
    assert exact_calls == 0
    assert obb_exact_calls == 0


def test_cylinder_relative_tilt_collapse_and_boundary_rounding():
    import livingproof_sim_gazebo._robot_worker as worker_mod
    from livingproof_sim_gazebo.mjcf_to_sdf import quat_rotate
    from livingproof_sim_gazebo.realization import _normalize_quat_float

    ident = (1.0, 0.0, 0.0, 0.0)
    yaw_45 = (math.cos(math.pi / 8.0), 0.0, 0.0, math.sin(math.pi / 8.0))
    rot_x_90 = (1.0, 1.0, 0.0, 0.0)
    rot_y_90 = (1.0, 0.0, 1.0, 0.0)
    assert worker_mod._is_relative_upright_exact(ident, ident) is True
    assert worker_mod._is_relative_upright_exact(ident, yaw_45) is True
    assert worker_mod._is_relative_upright_exact(ident, rot_x_90) is True
    assert worker_mod._is_relative_upright_exact(ident, rot_y_90) is True
    assert (
        worker_mod._is_relative_upright_exact(
            yaw_45, (-2.0 * yaw_45[0], 0.0, 0.0, -2.0 * yaw_45[3])
        )
        is True
    )

    # qa != qb differing by ~1e-16 collapses float64 box_axes_c to axis-aligned,
    # previously triggering the upright tol_pts short-circuit and returning None.
    qa = (math.cos(0.4), math.sin(0.4), 0.0, 0.0)
    qb = (math.cos(0.4 + 1e-16), math.sin(0.4 + 1e-16), 0.0, 0.0)
    assert worker_mod._is_relative_upright_exact(qa, qb) is False
    qa_norm = _normalize_quat_float(qa)
    for factor, expected in ((499.1, 0.0), (499.5, 0.0), (499.9, None)):
        cy_v = 2.0 + factor * 2.909848664937122e-16
        bc_w = quat_rotate(qa_norm, (0.0, -cy_v, 0.0))
        box = {"centre": bc_w, "size": (2.0, 2.0, 1000.0), "quat": qb}
        got = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 0.0, 499.0, qa, box, tol=1.0
        )
        exact = worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0), 0.0, 499.0, qa, bc_w, (2.0, 2.0, 1000.0), qb, 1.0
        )
        assert got == expected
        assert exact == expected

    # Boundary-rounding false positive (float dist_2d rounded -1.0000000000000002 to -1.0).
    qb_y = (1.0, 0.0, -1e-16, 0.0)
    cx_y = 1.0 + 2.0 * abs(qb_y[2]) * 499.5 + 1.0
    box_y = {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 1000.0), "quat": qb_y}
    assert (
        worker_mod._cylinder_box_contact_depth(
            (cx_y, 0.0, 0.0), 0.0, 499.0, ident, box_y, tol=1.0
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (cx_y, 0.0, 0.0),
            0.0,
            499.0,
            ident,
            (0.0, 0.0, 0.0),
            (2.0, 2.0, 1000.0),
            qb_y,
            1.0,
        )
        is None
    )


def test_review_counterexamples_obb_sat_and_cylinder_slope():
    from fractions import Fraction

    import livingproof_sim_gazebo._robot_worker as worker_mod
    from livingproof_sim_gazebo.mjcf_to_sdf import quat_rotate
    from livingproof_sim_gazebo.realization import (
        _normalize_quat_float,
        _quat_rotate_rational,
    )

    ident = (1.0, 0.0, 0.0, 0.0)

    # 1. OBB per-axis early return with large ||delta|| nearly orthogonal to axis.
    t = 4.0
    qa = qb = (math.cos(t), 0.0, 0.0, math.sin(t))
    qa_n = _normalize_quat_float(qa)
    ax0 = quat_rotate(qa_n, (1.0, 0.0, 0.0))
    ax1 = quat_rotate(qa_n, (0.0, 1.0, 0.0))
    tax1 = _quat_rotate_rational(
        tuple(Fraction(v) for v in qa), (Fraction(0), Fraction(1), Fraction(0))
    )
    cx = 9e5 * ax0[0]
    cy0 = float(-Fraction(cx) * tax1[0] / tax1[1])
    cy = cy0 - 2.0 * worker_mod._dot((cx, cy0, 0.0), ax1)
    c_b = (cx, cy, 0.0)
    f2 = abs(worker_mod._dot(c_b, ax1))
    e2 = abs(float(Fraction(cx) * tax1[0] + Fraction(cy) * tax1[1]))
    ha_y = 0.5 * (f2 + e2)
    obb_box = {"centre": c_b, "size": (0.0, 0.0, 2.0), "quat": qb}
    assert worker_mod._obb_box_contact_depth(
        (0.0, 0.0, 0.0), (1e6, ha_y, 1.0), qa, obb_box, tol=0.0
    ) == worker_mod._obb_box_contact_depth_exact(
        (0.0, 0.0, 0.0), (1e6, ha_y, 1.0), qa, c_b, (0.0, 0.0, 2.0), qb, 0.0
    )

    # 2. _sat_needs_exact must not let large tol_f suppress |pen| <= err_bound fallback.
    assert worker_mod._sat_needs_exact(-5e-7, 1.0, 1e-6) is True
    assert worker_mod._sat_needs_exact(-2e-6, 1.0, 1e-6) is False
    cap_box = {"centre": (0.0, 0.0, 0.0), "size": (0.0, 1.0, 1.0), "quat": ident}
    cap_p0 = (1e6, 0.0, 0.0)
    cap_p1 = (-0.9 * math.ulp(5e5), 0.0, 0.0)
    for tol in (1.0, 1e6):
        assert worker_mod._capsule_box_contact_depth(
            cap_p0, cap_p1, 0.0, cap_box, tol=tol
        ) == worker_mod._capsule_box_contact_depth_exact(
            cap_p0, cap_p1, 0.0, (0.0, 0.0, 0.0), (0.0, 1.0, 1.0), ident, tol
        )
    obb_box2 = {"centre": (1e6, 0.0, 0.0), "size": (1e6, 1.0, 1.0), "quat": ident}
    obb_c = (0.4 * math.ulp(1e6), 0.0, 0.0)
    assert worker_mod._obb_box_contact_depth(
        obb_c, (5e5, 0.5, 0.5), ident, obb_box2, tol=1.0
    ) == worker_mod._obb_box_contact_depth_exact(
        obb_c, (5e5, 0.5, 0.5), ident, (1e6, 0.0, 0.0), (1e6, 1.0, 1.0), ident, 1.0
    )

    # Nonzero err_rt inside <= 1e6 on dist > 0.0.
    big_box = {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 2.0), "quat": ident}
    r_big = 1e5
    tol_big = 1e5 - math.ulp(1e5)
    assert (
        worker_mod._capsule_box_contact_depth(
            (2.0, 0.0, 0.0), (2.0, 0.0, 0.0), r_big, big_box, tol=tol_big
        )
        == r_big - 1.0
    )

    # 3. Cylinder slab-projection slope amplification (long nearly flat tilted box).
    qa_s = (0.9210609940028851, 0.0, 0.3894183423086505, 0.0)
    qb_s = (0.9210609940028831, 0.0, 0.38941834230865513, 0.0)
    bc_tol = (348.71203271903426, 0.0, -358.32969209508605)
    box_tol = {"centre": bc_tol, "size": (1000.0, 2.0, 0.0), "quat": qb_s}
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0), 751.0, 0.0, qa_s, box_tol, tol=0.5
        )
        == 0.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0), 751.0, 0.0, qa_s, bc_tol, (1000.0, 2.0, 0.0), qb_s, 0.5
        )
        == 0.0
    )

    bc_slab = (348.3533546735845, 0.0, -358.6780454497596)
    box_slab = {"centre": bc_slab, "size": (1000.0, 2.0, 0.0), "quat": qb_s}
    assert worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 751.785070, 0.0, qa_s, box_slab, tol=0.0
    ) == worker_mod._cylinder_box_contact_depth_exact(
        (0.0, 0.0, 0.0), 751.785070, 0.0, qa_s, bc_slab, (1000.0, 2.0, 0.0), qb_s, 0.0
    )

    # Direct-call overflow guard in _cylinder_box_contact_depth_scaled.
    basis = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    assert (
        worker_mod._cylinder_box_contact_depth_scaled(
            1e308, 1e308, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), basis, 1e308
        )
        is worker_mod._CYL_OVERFLOW
    )


def test_realization_distance_cancellation_tilt_and_fast_path(monkeypatch) -> None:
    """Realization distance helpers guard bool, cancellation, tiny tilts, subnormals, and overflow."""
    # 1. _safe_float rejects booleans while preserving numeric scalars.
    assert realization._safe_float(True) is None
    assert realization._safe_float(False) is None
    assert realization._safe_float(1) == 1.0
    assert realization._safe_float(2.5) == 2.5

    # 2. ray_box_distance: 11% error on a standard box with a 1e-16 tilt.
    q_ray = (1.0, 0.0, -1e-16, 0.0)
    box_ray = {"centre": [0.0, 0.0, 0.0], "size": [2.0, 1.0, 1.0], "quat": q_ray}
    assert realization.ray_box_distance(
        (1.0, 0.0, 1.0), (0.0, 0.0, -1.0), box_ray
    ) == realization._ray_box_distance_exact(
        (1.0, 0.0, 1.0), (0.0, 0.0, -1.0), (0.0, 0.0, 0.0), (2.0, 1.0, 1.0), q_ray
    )

    # 3. Robot-scale near-face sign flip, false-zero segment, and false-hit ray cases.
    cases = [
        (
            [48.84321369958755, 0.0, 100.0],
            [0.03, 10.0, 100.0],
            (0.9514110162121672, 0.30792381887429787, 0.0, 0.0),
            [48.83527198837343, 21.344339553685092, 79.01311609340323],
            [49.03527198837343, 21.34433955368609, 79.21311609340323],
            [1.0, 1.0, 1.0],
        ),
        (
            [0.0, 0.0, 0.0],
            [2.0, 1.0, 0.1],
            (0.9992547982473473, 0.038598551522734795, 0.0, 0.0),
            [0.8147662776617828, -0.11620261281724824, 0.0411588205480391],
            [0.8147662776617828, -0.31620261281724826, 0.0411588205490391],
            [1.0, 0.0, 0.0],
        ),
    ]
    for centre, size, quat, p0, p1, direction in cases:
        box = {"centre": centre, "size": size, "quat": quat}
        exp_pb = realization._point_box_signed_distance_exact(p0, centre, size, quat)
        got_pb = realization.point_box_signed_distance(p0, box)
        assert got_pb == exp_pb
        assert exp_pb > 0.0

        exp_seg = realization._segment_box_distance_exact(p0, p1, centre, size, quat)
        got_seg = realization.segment_box_distance(p0, p1, box)
        assert got_seg == exp_seg
        assert exp_seg > 0.0

        assert (
            realization.ray_box_distance(p0, direction, box)
            == realization._ray_box_distance_exact(p0, direction, centre, size, quat)
            is None
        )

    # 4. Mixed-magnitude 1e5-scale segment, 1e6-scale point, subnormal quat, and 1e308 overflow.
    mix_box = {
        "centre": [0.0, 100000.0, 3.400341005454605],
        "size": [1.0, 1e-12, 100000.0],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    mix_p0 = [-0.499999999999, 100000.0, 50003.40034100546]
    mix_p1 = [-0.49999899999900005, 100001.0, 50003.40034100546]
    assert realization.segment_box_distance(
        mix_p0, mix_p1, mix_box
    ) == realization._segment_box_distance_exact(
        mix_p0, mix_p1, mix_box["centre"], mix_box["size"], mix_box["quat"]
    )
    assert realization.segment_box_distance(mix_p0, mix_p1, mix_box) > 0.0

    big_pt_box = {
        "centre": [-1000000.0, 3.4843276185579573, -4.437537645382591],
        "size": [100000.0, 1e-6, 1000000.0],
        "quat": (1.0, 0.0, 5e-17, 0.0),
    }
    big_pt = [-950000.0, 3.4843281175579572, 499995.5624623546]
    assert realization.point_box_signed_distance(
        big_pt, big_pt_box
    ) == realization._point_box_signed_distance_exact(
        big_pt, big_pt_box["centre"], big_pt_box["size"], big_pt_box["quat"]
    )
    assert realization.point_box_signed_distance(big_pt, big_pt_box) < 0.0

    q_sub = (1e-320, 0.0, 1e-320, 0.0)
    sub_box = {"centre": [0.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0], "quat": q_sub}
    assert realization.point_box_signed_distance((1.0, 0.0, 0.0), sub_box) == 0.5
    assert realization.ray_box_distance((-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), sub_box) == (
        realization._ray_box_distance_exact(
            (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), q_sub
        )
    )

    huge_box = {
        "centre": (1e308, 0.0, 0.0),
        "size": (2.0, 2.0, 2.0),
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    assert realization.point_box_signed_distance((1e308, 0.0, 0.0), huge_box) == -1.0
    assert (
        realization.segment_box_distance((1e308, 0.0, 0.0), (1e308, 1.0, 0.0), huge_box)
        == 0.0
    )
    assert (
        realization.ray_box_distance((1e308, 0.0, 0.0), (1.0, 0.0, 0.0), huge_box)
        == 0.0
    )

    # 5. Review regressions: collapsed/subnormal qf, zero-d drift, div ulp, dropped slab err.
    q_collapse = (1e308, 0.0, -1e-16, 0.0)
    assert (
        realization.ray_box_distance(
            (1.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
            {"centre": [0.0, 0.0, 0.0], "size": [2.0, 1.0, 1.0], "quat": q_collapse},
        )
        == realization._ray_box_distance_exact(
            (1.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
            (0.0, 0.0, 0.0),
            (2.0, 1.0, 1.0),
            q_collapse,
        )
        == 1.0
    )
    assert (
        realization.ray_box_distance(
            (1.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
            {"centre": [0.0, 0.0, 0.0], "size": [2.0, 1.0, 0.0], "quat": q_collapse},
        )
        is None
    )
    tall_collapse_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [2.0, 1.0, 2e6],
        "quat": q_collapse,
    }
    assert realization.point_box_signed_distance(
        (1.0, 0.0, 100.0), tall_collapse_box
    ) == realization._point_box_signed_distance_exact(
        (1.0, 0.0, 100.0), (0.0, 0.0, 0.0), (2.0, 1.0, 2e6), q_collapse
    )
    assert (
        realization.point_box_signed_distance((1.0, 0.0, 100.0), tall_collapse_box)
        > 0.0
    )
    assert realization.segment_box_distance(
        (1.0, 0.0, 100.0), (1.0, 0.0, 100.0), tall_collapse_box
    ) == realization._segment_box_distance_exact(
        (1.0, 0.0, 100.0),
        (1.0, 0.0, 100.0),
        (0.0, 0.0, 0.0),
        (2.0, 1.0, 2e6),
        q_collapse,
    )
    assert (
        realization.segment_box_distance(
            (1.0, 0.0, 100.0), (1.0, 0.0, 100.0), tall_collapse_box
        )
        > 0.0
    )

    q_sub_norm = (1e308, 0.0, 1.0, 0.0)
    sub_norm_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [2.0, 1.0, 1.0],
        "quat": q_sub_norm,
    }
    assert realization.point_box_signed_distance(
        (1.0, 0.0, 0.0), sub_norm_box
    ) == realization._point_box_signed_distance_exact(
        (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (2.0, 1.0, 1.0), q_sub_norm
    )
    assert realization.segment_box_distance(
        (1.0, 0.0, 0.0), (1.0, 0.0, 0.1), sub_norm_box
    ) == realization._segment_box_distance_exact(
        (1.0, 0.0, 0.0),
        (1.0, 0.0, 0.1),
        (0.0, 0.0, 0.0),
        (2.0, 1.0, 1.0),
        q_sub_norm,
    )
    assert realization.ray_box_distance(
        (-2.0, 0.0, 0.0), (1.0, 0.0, 0.0), sub_norm_box
    ) == realization._ray_box_distance_exact(
        (-2.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (2.0, 1.0, 1.0),
        q_sub_norm,
    )

    # Finding 2: rotated d == 0.0 with nonzero exact drift into an elongated box.
    drift_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [2.0, 2.0, 200.0],
        "quat": (3.0, 0.0, 4.0, 0.0),
    }
    drift_o = (0.2800000000000058, 0.0, 0.9600000000000192)
    drift_d = (0.96, 0.0, -0.28000000000000025)
    assert realization.ray_box_distance(
        drift_o, drift_d, drift_box
    ) == realization._ray_box_distance_exact(
        drift_o, drift_d, (0.0, 0.0, 0.0), (2.0, 2.0, 200.0), (3.0, 0.0, 4.0, 0.0)
    )
    assert realization.ray_box_distance(drift_o, drift_d, drift_box) is not None

    # Finding 3: IEEE-754 division rounding turning a miss into a false hit.
    div_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [2.0, 2.0, 2.0],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    div_o = (-2.0, 2.220446049250313e-16, 0.0)
    div_d = (3.0, -3.000000000000001, 0.0)
    assert (
        realization.ray_box_distance(div_o, div_d, div_box)
        == realization._ray_box_distance_exact(
            div_o, div_d, (0.0, 0.0, 0.0), (2.0, 2.0, 2.0), (1.0, 0.0, 0.0, 0.0)
        )
        is None
    )

    # Finding 4: losing slab candidate with larger error bound must widen tmin interval.
    slab_q = (0.955336489125606, 0.1, -0.2, 0.29552020666133955)
    slab_box = {"centre": [0.0, 0.0, 0.0], "size": [2.0, 2.0, 2.0], "quat": slab_q}
    slab_o = (-2.090947710434738, -0.18446926780569634, -0.7710440009901878)
    slab_d = (1.065283392352068, 0.7939630982859234, -0.4845554483638455)
    assert (
        realization.ray_box_distance(slab_o, slab_d, slab_box)
        == realization._ray_box_distance_exact(
            slab_o, slab_d, (0.0, 0.0, 0.0), (2.0, 2.0, 2.0), slab_q
        )
        is None
    )

    # 6. Ordinary robot-scale floor and pitched-ramp poses stay on the float64 fast path.
    pb_calls = 0
    seg_calls = 0
    ray_calls = 0
    orig_pb = realization._point_box_signed_distance_exact
    orig_seg = realization._segment_box_distance_exact
    orig_ray = realization._ray_box_distance_exact

    def _count_pb(*args):
        nonlocal pb_calls
        pb_calls += 1
        return orig_pb(*args)

    def _count_seg(*args):
        nonlocal seg_calls
        seg_calls += 1
        return orig_seg(*args)

    def _count_ray(*args):
        nonlocal ray_calls
        ray_calls += 1
        return orig_ray(*args)

    monkeypatch.setattr(realization, "_point_box_signed_distance_exact", _count_pb)
    monkeypatch.setattr(realization, "_segment_box_distance_exact", _count_seg)
    monkeypatch.setattr(realization, "_ray_box_distance_exact", _count_ray)

    floor = {
        "centre": [0.0, 0.0, -0.05],
        "size": [10.0, 2.0, 0.1],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    ramp = {
        "centre": [2.0, 0.0, 0.3],
        "size": [3.0, 1.5, 0.2],
        "quat": (math.cos(0.1), 0.0, -math.sin(0.1), 0.0),
    }
    assert realization.point_box_signed_distance(
        (0.0, 0.0, 0.1), floor
    ) == pytest.approx(0.1)
    assert realization.segment_box_distance(
        (0.0, 0.0, 0.05), (0.0, 0.0, 0.35), floor
    ) == pytest.approx(0.05)
    assert (
        realization.segment_box_distance((0.0, 0.0, -0.05), (0.2, 0.0, -0.05), floor)
        == 0.0
    )
    assert realization.ray_box_distance(
        (0.0, 0.0, 1.0), (0.0, 0.0, -1.0), floor
    ) == pytest.approx(1.0)
    got_ramp_pb = realization.point_box_signed_distance((2.0, 0.0, 0.8), ramp)
    got_ramp_seg = realization.segment_box_distance(
        (2.0, 0.0, 0.6), (2.2, 0.0, 0.9), ramp
    )
    got_ramp_ray = realization.ray_box_distance((2.0, 0.0, 1.0), (0.0, 0.0, -1.0), ramp)
    assert (pb_calls, seg_calls, ray_calls) == (0, 0, 0)
    assert got_ramp_pb == pytest.approx(
        orig_pb((2.0, 0.0, 0.8), ramp["centre"], ramp["size"], ramp["quat"]), rel=1e-12
    )
    assert got_ramp_seg == pytest.approx(
        orig_seg(
            (2.0, 0.0, 0.6),
            (2.2, 0.0, 0.9),
            ramp["centre"],
            ramp["size"],
            ramp["quat"],
        ),
        rel=1e-12,
    )
    assert got_ramp_ray == pytest.approx(
        orig_ray(
            (2.0, 0.0, 1.0),
            (0.0, 0.0, -1.0),
            ramp["centre"],
            ramp["size"],
            ramp["quat"],
        ),
        rel=1e-12,
    )


def test_cylinder_sat_slab_bool_and_quat_guards(monkeypatch) -> None:
    """_robot_worker reuses hardened scalar/error helpers and guards cylinder SAT/slab/quat."""
    import livingproof_sim_gazebo._robot_worker as worker_mod

    ident = (1.0, 0.0, 0.0, 0.0)

    # 1. Reused realization._safe_float rejects booleans and _two_sum_err flags overflow.
    assert worker_mod._safe_float(True) is None
    assert worker_mod._safe_float(False) is None
    assert worker_mod._safe_float(1) == 1.0
    assert worker_mod._two_sum_err(1e308, 1e308) == math.inf

    # 2. _slab_projection_err handles zero/non-finite corner_err, (2ce, 4ce], and collapsed dz==0.
    assert worker_mod._slab_projection_err([], 0.5, 0.0) == 0.0
    assert worker_mod._slab_projection_err([], 0.5, math.inf) == math.inf
    narrow_dz_corners = [
        (-10.0, 0.0, 0.5 - 2.5e-6),
        (10.0, 0.0, 0.5 + 0.5e-6),
        *([(0.0, 0.0, -2.0)] * 6),
    ]
    assert worker_mod._slab_projection_err(narrow_dz_corners, 0.5, 1e-6) == 20.0 + 1e-6
    collapsed_out = [
        (-10.0, 0.0, 0.5 + 1e-7),
        (10.0, 0.0, 0.5 + 1e-7),
        *([(0.0, 0.0, 2.0)] * 6),
    ]
    assert worker_mod._slab_projection_err(collapsed_out, 0.5, 1e-6) == 20.0 + 1e-6
    collapsed_flush = [
        (-10.0, 0.0, 0.5),
        (10.0, 0.0, 0.5),
        *([(0.0, 0.0, 0.5)] * 6),
    ]
    assert worker_mod._slab_projection_err(collapsed_flush, 0.5, 1e-6) == 1e-6

    # 3. Cylinder z-boundary and SAT cancellation on large boxes / high offsets match exact.
    box_z = {"centre": (0.0, 0.0, 1e5), "size": (1.0, 1.0, 2e5), "quat": ident}
    for tol in (0.0, 1e-6):
        for dz in (
            -5e-12,
            -1e-12,
            0.0,
            1e-12,
            5e-12,
            1e-11,
            -1e-6 - 5e-12,
            -1e-6 + 5e-12,
        ):
            assert worker_mod._cylinder_box_contact_depth(
                (0.0, 0.0, -0.5 + dz), 0.5, 0.5, ident, box_z, tol=tol
            ) == worker_mod._cylinder_box_contact_depth_exact(
                (0.0, 0.0, -0.5 + dz),
                0.5,
                0.5,
                ident,
                box_z["centre"],
                box_z["size"],
                ident,
                tol,
            )

    box_big2 = {
        "centre": (0.0, 0.0, 1e5 + 0.1),
        "size": (10.0, 10.0, 2e5),
        "quat": ident,
    }
    for dz in (-2e-11, -1e-11, -5e-12, 0.0, 5e-12, 1e-11, 2e-11):
        assert worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, -0.4 + dz), 0.5, 0.5, ident, box_big2, tol=0.0
        ) == worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, -0.4 + dz),
            0.5,
            0.5,
            ident,
            box_big2["centre"],
            box_big2["size"],
            ident,
            0.0,
        )

    box_rel = {"centre": (0.0, 0.0, 1e5 + 1.0), "size": (1.0, 1.0, 2.0), "quat": ident}
    for dz in (-5e-12, -1e-12, 0.0, 1e-12, 5e-12, 1e-11):
        assert worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 1e5 - 0.5 + dz), 0.5, 0.5, ident, box_rel, tol=0.0
        ) == worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 1e5 - 0.5 + dz),
            0.5,
            0.5,
            ident,
            box_rel["centre"],
            box_rel["size"],
            ident,
            0.0,
        )

    # 4. Collapsed/subnormal quaternions escalate to exact in OBB, cylinder, and capsule SAT.
    q_subn = (1e308, 0.0, 1.0, 0.0)
    q_col = (1e308, 0.0, -1e-16, 0.0)
    for q_collapsed in (
        q_col,
        (-1e308, 0.0, -1e-16, 0.0),
        (-1e200, 0.0, 1e-130, 0.0),
        (1e-130, 1e200, 0.0, 0.0),
        (1e-16, 0.0, 1e308, 0.0),
        (1e200, 1e200, 1e-130, 0.0),
    ):
        assert (
            worker_mod._quat_needs_exact(
                q_collapsed, realization._normalize_quat_float(q_collapsed)
            )
            is True
        )
    assert worker_mod._quat_needs_exact((0.0, 0.0, 0.0, 0.0), ident) is False
    assert worker_mod._quat_needs_exact((-0.0, 0.0, 0.0, 0.0), ident) is False
    sub_box = {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 2.0), "quat": q_subn}
    neg_col_box = {
        "centre": (0.0, 0.0, 0.0),
        "size": (2.0, 2.0, 2.0),
        "quat": (-1e200, 0.0, 1e-130, 0.0),
    }
    unit_box = {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 2.0), "quat": ident}
    assert (
        worker_mod._capsule_box_contact_depth(
            (0.5, 0.0, 0.0), (0.5, 0.0, 0.0), 0.1, sub_box, tol=0.0
        )
        == 0.6
    )
    assert (
        worker_mod._capsule_box_contact_depth(
            (0.5, 0.0, 0.0), (0.5, 0.0, 0.0), 0.1, neg_col_box, tol=0.0
        )
        == 0.6
    )
    # Golden-section refinement + circle_err prevent false-positive 0.0 vs None.
    gs_hb = (4.3554531328131425, 1.0271759507447153, 1.9117667028486443)
    gs_size = (2.0 * gs_hb[0], 2.0 * gs_hb[1], 2.0 * gs_hb[2])
    gs_bc = (-1.6519398392899012, 3.920618762688086, -3.254703813337927)
    gs_qb = (
        0.9856736933699799,
        0.15998105706783816,
        -0.008558010088088508,
        0.0527275264086223,
    )
    gs_tol = 1.9529543830805607
    gs_box = {"centre": gs_bc, "size": gs_size, "quat": gs_qb}
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.0),
            0.5872653127061657,
            1.2851729020689835,
            ident,
            gs_box,
            tol=gs_tol,
        )
        == worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.5872653127061657,
            1.2851729020689835,
            ident,
            gs_bc,
            gs_size,
            gs_qb,
            gs_tol,
        )
        is None
    )

    # Empty-slab tol_pts must still escalate when z_min/z_max lies near +/-half_len.
    basis = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    assert (
        worker_mod._cylinder_box_contact_depth_scaled(
            1.0, 0.5, (0.0, 0.0, 1.5 + 5e-10), (0.5, 0.5, 1.0), basis, 0.5, rel_err=1e-9
        )
        is worker_mod._CYL_OVERFLOW
    )
    es_q = (
        0.5250216001503025,
        0.07875806023925147,
        0.5572529572611165,
        0.06070734439035497,
    )
    es_bc = (36285.84004279021, 870139.5738515174, 227025.2405177421)
    es_hl = 0.49999999997431804
    es_box = {"centre": es_bc, "size": (2.0, 2.0, 2.0), "quat": es_q}
    assert worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), 9e5 + 1.0, es_hl, es_q, es_box, tol=0.5
    ) == worker_mod._cylinder_box_contact_depth_exact(
        (0.0, 0.0, 0.0), 9e5 + 1.0, es_hl, es_q, es_bc, (2.0, 2.0, 2.0), es_q, 0.5
    )

    # Near-cusp golden-section refinement stays well within circle_err.
    eps0 = 1e-10
    nrm = math.hypot(eps0, 1.0)
    cusp_got = worker_mod._min_pen_on_circle(
        (1.0, 0.0, 0.0),
        (0.0, eps0 / nrm, 1.0 / nrm),
        (0.5, 0.0, 0.0),
        basis,
        (0.0, 0.0, 0.0),
        1.0,
        0.0,
    )
    cusp_exact = math.sqrt(3.0) * 0.5 * eps0 / nrm
    assert abs(cusp_got - cusp_exact) < 256.0 * worker_mod._FLOAT64_EPS

    obb_calls = 0
    cyl_calls = 0
    cap_calls = 0
    orig_obb = worker_mod._obb_box_contact_depth_exact
    orig_cyl = worker_mod._cylinder_box_contact_depth_exact
    orig_cap = worker_mod._capsule_box_contact_depth_exact

    def _count_obb(*args, **kwargs):
        nonlocal obb_calls
        obb_calls += 1
        return orig_obb(*args, **kwargs)

    def _count_cyl(*args, **kwargs):
        nonlocal cyl_calls
        cyl_calls += 1
        return orig_cyl(*args, **kwargs)

    def _count_cap(*args, **kwargs):
        nonlocal cap_calls
        cap_calls += 1
        return orig_cap(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "_obb_box_contact_depth_exact", _count_obb)
    monkeypatch.setattr(worker_mod, "_cylinder_box_contact_depth_exact", _count_cyl)
    monkeypatch.setattr(worker_mod, "_capsule_box_contact_depth_exact", _count_cap)

    worker_mod._obb_box_contact_depth(
        (0.5, 0.0, 0.0), (0.1, 0.1, 0.1), q_col, unit_box, tol=0.0
    )
    worker_mod._cylinder_box_contact_depth(
        (0.5, 0.0, 0.0), 0.1, 0.1, q_col, unit_box, tol=0.0
    )
    worker_mod._capsule_box_contact_depth(
        (0.5, 0.0, 0.0), (0.5, 0.0, 0.0), 0.1, sub_box, tol=0.0
    )
    assert (obb_calls, cyl_calls, cap_calls) == (1, 1, 1)

    # 5. Ordinary robot-scale floor, distant flush, and pitched-ramp cylinder contacts stay fast.
    cyl_calls = 0
    floor = {"centre": (0.0, 0.0, -0.05), "size": (10.0, 10.0, 0.1), "quat": ident}
    ramp = {
        "centre": (0.0, 0.0, 0.0),
        "size": (10.0, 2.0, 0.1),
        "quat": (math.cos(0.001), 0.0, math.sin(0.001), 0.0),
    }
    assert worker_mod._cylinder_box_contact_depth(
        (1.0, 0.2, 0.14), 0.05, 0.15, ident, floor, tol=1e-6
    ) == pytest.approx(0.01)
    assert (
        worker_mod._cylinder_box_contact_depth(
            (50.0, 0.0, 0.15), 0.05, 0.15, ident, floor, tol=1e-6
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, 0.19), 0.05, 0.15, ident, ramp, tol=1e-6
        )
        > 0.0
    )
    assert cyl_calls == 0


def test_obb_tiny_cross_axis_and_cylinder_circle_refinement(monkeypatch):
    from fractions import Fraction

    import livingproof_sim_gazebo._robot_worker as worker_mod
    from livingproof_sim_gazebo.mjcf_to_sdf import quat_rotate
    from livingproof_sim_gazebo.realization import _quat_rotate_rational

    ident = (1.0, 0.0, 0.0, 0.0)

    # 1. Near-parallel cross axes (0 < norm <= 1e-9) must match exact SAT.
    ang = 5e-10
    s = math.sin(ang * 0.5)
    qb_tiny_tilt = (
        math.cos(ang * 0.5),
        s / math.sqrt(2.0),
        s / math.sqrt(2.0),
        0.0,
    )
    for ha_v, d, tol in (
        (1.0, 9.5e-7, 1e-6),
        (1.0, 9.9e-7, 1e-6),
        (10.0, 9.9e-7, 1e-6),
        (1.0, -1.5e-6, -1e-6),
    ):
        ha = (ha_v, ha_v, ha_v)
        sb = (2.0 * ha_v, 2.0 * ha_v, 2.0 * ha_v)
        bc = (2.0 * ha_v + d, 2.0 * ha_v + d, 2.0 * ha_v + d)
        box = {"centre": bc, "size": sb, "quat": qb_tiny_tilt}
        assert worker_mod._obb_box_contact_depth(
            (0.0, 0.0, 0.0), ha, ident, box, tol=tol
        ) == worker_mod._obb_box_contact_depth_exact(
            (0.0, 0.0, 0.0), ha, ident, bc, sb, qb_tiny_tilt, tol
        )

    # Oblique separating cross axis with norm ~4.1e-10 and gap ~1.3e-6 > tol=1e-6.
    qb_oblique = (
        1.0,
        -1.814049344287879e-10,
        -1.420023198937494e-10,
        -9.70957821415556e-11,
    )
    bc_oblique = (20000.0 + 1e-7, 20000.0 + 1e-7, 20000.0 + 1e-7)
    box_oblique = {
        "centre": bc_oblique,
        "size": (20000.0, 20000.0, 20000.0),
        "quat": qb_oblique,
    }
    assert (
        worker_mod._obb_box_contact_depth(
            (0.0, 0.0, 0.0), (10000.0, 10000.0, 10000.0), ident, box_oblique, tol=1e-6
        )
        is None
    )

    # Cross axis just above 1e-9 (norm ~1.05e-9) still needs O(eps / norm) error bound.
    ha_cancel = (3257.9427893741786, 8856.639457537445, 1469.0090783414462)
    sb_cancel = (
        2.0 * 9645.803637090256,
        2.0 * 3392.880396203575,
        2.0 * 6829.244024051025,
    )
    bc_cancel = (-16322.062405015862, -7206.895106002965, -6064.135624801176)
    qa_cancel = (
        -0.7141219204775963,
        0.2079173191074354,
        0.33603390001813305,
        0.5778247910458412,
    )
    qb_cancel = (
        -0.8808866002010677,
        0.32068516217664356,
        0.23088832946567564,
        0.26055787008358394,
    )
    assert (
        worker_mod._obb_box_contact_depth(
            (0.0, 0.0, 0.0),
            ha_cancel,
            qa_cancel,
            {"centre": bc_cancel, "size": sb_cancel, "quat": qb_cancel},
            tol=1e-6,
        )
        is None
    )

    # Sub-1e-154 cross products are scaled before computing their norm.
    qb_sub = (1.0, 1e-200, 1e-200, 0.0)
    bc_sub = (2.0 + 9.5e-7, 2.0 + 9.5e-7, 2.0 + 9.5e-7)
    box_sub = {"centre": bc_sub, "size": (2.0, 2.0, 2.0), "quat": qb_sub}
    assert (
        worker_mod._obb_box_contact_depth(
            (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), ident, box_sub, tol=1e-6
        )
        is None
    )

    # 2. Ordinary 0/45/90/180/270-deg yaw floor boxes stay on the float64 fast path,
    # while negative tol and subnormal geom_scale with tiny cross axis escalate.
    orig_obb_exact = worker_mod._obb_box_contact_depth_exact
    exact_calls = 0

    def _spy_obb_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_obb_exact(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "_obb_box_contact_depth_exact", _spy_obb_exact)
    floor = {"centre": (0.0, 0.0, -0.05), "size": (10.0, 10.0, 0.1), "quat": ident}
    for yaw in (0.0, math.pi * 0.25, math.pi * 0.5, math.pi, 1.5 * math.pi):
        qy = (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))
        assert worker_mod._obb_box_contact_depth(
            (1.0, 0.2, 0.04), (0.1, 0.05, 0.05), qy, floor, tol=1e-6
        ) == pytest.approx(0.01)
        assert (
            worker_mod._obb_box_contact_depth(
                (1.0, 0.2, 0.055), (0.1, 0.05, 0.05), qy, floor, tol=1e-6
            )
            is None
        )
    assert exact_calls == 0

    bc_neg = (2.0 - 1.5e-6, 2.0 - 1.5e-6, 2.0 - 1.5e-6)
    box_neg = {"centre": bc_neg, "size": (2.0, 2.0, 2.0), "quat": qb_tiny_tilt}
    assert worker_mod._obb_box_contact_depth(
        (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), ident, box_neg, tol=-1e-6
    ) == orig_obb_exact(
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        ident,
        bc_neg,
        (2.0, 2.0, 2.0),
        qb_tiny_tilt,
        -1e-6,
    )
    assert exact_calls == 1

    gs_sub = math.ldexp(1.0, -1050)
    box_gs_sub = {
        "centre": (2.0 * gs_sub, 2.0 * gs_sub, 2.0 * gs_sub),
        "size": (2.0 * gs_sub, 2.0 * gs_sub, 2.0 * gs_sub),
        "quat": qb_tiny_tilt,
    }
    assert worker_mod._obb_box_contact_depth(
        (0.0, 0.0, 0.0), (gs_sub, gs_sub, gs_sub), ident, box_gs_sub, tol=0.0
    ) == orig_obb_exact(
        (0.0, 0.0, 0.0),
        (gs_sub, gs_sub, gs_sub),
        ident,
        box_gs_sub["centre"],
        box_gs_sub["size"],
        qb_tiny_tilt,
        0.0,
    )
    assert exact_calls == 2

    # 3. Exact cylinder-box refinement handles large-radius tilted rims accurately.
    r = 1e8
    hl = 10.0
    tilt = 1e-4
    ax = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0)
    qa = (
        math.cos(tilt * 0.5),
        ax[0] * math.sin(tilt * 0.5),
        ax[1] * math.sin(tilt * 0.5),
        0.0,
    )
    u = quat_rotate(qa, (0.0, 0.0, 1.0))
    proj = (u[2] * u[0], u[2] * u[1], -1.0 + u[2] * u[2])
    pn = math.sqrt(sum(v * v for v in proj))
    pd = tuple(v / pn for v in proj)
    c_rim = tuple(
        hl * u[i] - r * pd[i] + (0.0 if i < 2 else 1.0 - 0.01) for i in range(3)
    )
    u_f = _quat_rotate_rational(
        tuple(Fraction(v) for v in qa), (Fraction(0), Fraction(0), Fraction(1))
    )
    hz_exact = hl * abs(float(u_f[2])) + r * math.sqrt(
        float(u_f[0] * u_f[0] + u_f[1] * u_f[1])
    )
    z_pen_exact = (1.0 + hz_exact) - c_rim[2]
    unit_box = {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 2.0), "quat": ident}
    got = worker_mod._cylinder_box_contact_depth(c_rim, r, hl, qa, unit_box, tol=1e-6)
    assert got is not None
    assert abs(got - z_pen_exact) < 1e-12


def test_compute_collider_contacts_exact_pose_and_param_guards():
    from fractions import Fraction

    from livingproof_sim_gazebo import _robot_worker
    from livingproof_sim_gazebo.realization import _quat_rotate_rational

    floor = [
        {
            "name": "floor",
            "role": "floor",
            "type": "box",
            "centre": [0.0, 0.0, -0.5],
            "size": [10.0, 10.0, 1.0],
        }
    ]
    ident = [1.0, 0.0, 0.0, 0.0]

    # 1. Exact cancellation with non-unit quaternion (3, 4, 0, 0) at 2**60 and 2**1000.
    for exp in (60, 1000):
        scale = math.ldexp(1.0, exp)
        st = {
            "pos": [0.0, 7.0 * scale, -24.0 * scale],
            "quat": [3.0, 4.0, 0.0, 0.0],
        }
        col = {
            "name": "foot",
            "link": "b",
            "shape": "sphere",
            "local_pos": [0.0, 25.0 * scale, 0.0],
            "local_quat": ident,
            "params": {"radius": 0.1},
        }
        hits = compute_collider_contacts([col], {"b": st}, floor)
        assert hits == [{"geom_a": "floor", "geom_b": "foot", "depth": 0.1}]

    # 2. Exact cancellation with (1, 1, 0, 0) at 2**1020 across all 4 collider shapes.
    lp = math.ldexp(1.0, 1020)
    st_rot90 = {"pos": [0.0, 0.0, -lp], "quat": [1.0, 1.0, 0.0, 0.0]}
    shapes_expected = [
        ("sphere", {"radius": 0.1}, 0.1),
        ("capsule", {"radius": 0.1, "length": 0.2}, 0.1),
        ("cylinder", {"radius": 0.1, "length": 0.2}, 0.1),
        ("box", {"size": [0.2, 0.2, 0.2]}, 0.1),
    ]
    for shape, params, expected in shapes_expected:
        col = {
            "name": f"c_{shape}",
            "link": "b",
            "shape": shape,
            "local_pos": [0.0, lp, 0.0],
            "local_quat": ident,
            "params": params,
        }
        hits = compute_collider_contacts([col], {"b": st_rot90}, floor)
        assert len(hits) == 1, f"{shape}: {hits}"
        assert hits[0]["geom_a"] == f"c_{shape}"
        assert hits[0]["geom_b"] == "floor"
        assert hits[0]["depth"] == pytest.approx(expected, abs=1e-12)

    # 3. Capsule endpoint cancellation with non-unit quaternion (3, 4, 0, 0).
    # q=(3, 4, 0, 0) maps +z to (0, -24/25, -7/25), so p1 lands at (0, 0, 0).
    cap_scale = math.ldexp(1.0, 60)
    st_cap = {
        "pos": [0.0, 24.0 * cap_scale, 7.0 * cap_scale],
        "quat": [3.0, 4.0, 0.0, 0.0],
    }
    col_cap = {
        "name": "cap_cancel",
        "link": "b",
        "shape": "capsule",
        "local_pos": [0.0, 0.0, 0.0],
        "local_quat": ident,
        "params": {"radius": 0.1, "length": 50.0 * cap_scale},
    }
    cap_hits = compute_collider_contacts([col_cap], {"b": st_cap}, floor)
    assert len(cap_hits) == 1
    assert cap_hits[0]["geom_a"] == "cap_cancel"
    assert cap_hits[0]["geom_b"] == "floor"
    assert cap_hits[0]["depth"] == pytest.approx(0.1, abs=1e-12)

    # 4. Inverse non-unit quaternions cancel to exact identity in box orientation.
    col_box_inv = {
        "name": "box_inv",
        "link": "b",
        "shape": "box",
        "local_pos": [0.0, 25.0 * cap_scale, 0.0],
        "local_quat": [3.0, -4.0, 0.0, 0.0],
        "params": {"size": [0.2, 0.2, 0.4]},
    }
    st_inv = {
        "pos": [0.0, 7.0 * cap_scale, -24.0 * cap_scale],
        "quat": [3.0, 4.0, 0.0, 0.0],
    }
    box_hits = compute_collider_contacts([col_box_inv], {"b": st_inv}, floor)
    assert len(box_hits) == 1
    assert box_hits[0]["geom_a"] == "box_inv"
    assert box_hits[0]["geom_b"] == "floor"
    assert box_hits[0]["depth"] == pytest.approx(0.2, abs=1e-12)

    # 5. Subnormal link quat paired with huge local_quat works across box and cylinder.
    q_sub90 = (math.ldexp(1.0, -1040), math.ldexp(1.0, -1040), 0.0, 0.0)
    st_sub = {"pos": [0.0, 0.0, 0.0], "quat": list(q_sub90)}
    for shape, params, expected in (
        ("cylinder", {"radius": 0.2, "length": 0.4}, 0.2),
        ("box", {"size": [0.2, 0.2, 0.4]}, 0.2),
    ):
        col = {
            "name": f"sub_{shape}",
            "link": "b",
            "shape": shape,
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1e308, -1e308, 0.0, 0.0],
            "params": params,
        }
        hits = compute_collider_contacts([col], {"b": st_sub}, floor)
        assert len(hits) == 1
        assert hits[0]["geom_a"] == "floor"
        assert hits[0]["geom_b"] == f"sub_{shape}"
        assert hits[0]["depth"] == pytest.approx(expected, abs=1e-12)

    # 6. Invalid sphere radius and capsule radius/length return no contacts.
    st_zero = {"pos": [0.0, 0.0, 0.0], "quat": ident}
    invalid_colliders = [
        {
            "name": "s_bool",
            "link": "b",
            "shape": "sphere",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": True},
        },
        {
            "name": "s_neg",
            "link": "b",
            "shape": "sphere",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": -0.1},
        },
        {
            "name": "s_inf",
            "link": "b",
            "shape": "sphere",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": math.inf},
        },
        {
            "name": "s_nan",
            "link": "b",
            "shape": "sphere",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": math.nan},
        },
        {
            "name": "c_bool_len",
            "link": "b",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": 0.1, "length": True},
        },
        {
            "name": "c_neg_len",
            "link": "b",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": 0.1, "length": -0.2},
        },
        {
            "name": "c_inf_r",
            "link": "b",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": math.inf, "length": 0.2},
        },
        {
            "name": "c_nan_len",
            "link": "b",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": 0.1, "length": math.nan},
        },
        {
            "name": "s_false",
            "link": "b",
            "shape": "sphere",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": False},
        },
        {
            "name": "s_none",
            "link": "b",
            "shape": "sphere",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": None},
        },
        {
            "name": "s_huge_int",
            "link": "b",
            "shape": "sphere",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": 10**400},
        },
        {
            "name": "s_str",
            "link": "b",
            "shape": "sphere",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": "bad"},
        },
        {
            "name": "c_bool_r",
            "link": "b",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": True, "length": 0.2},
        },
        {
            "name": "c_neg_r",
            "link": "b",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": -0.1, "length": 0.2},
        },
        {
            "name": "c_nan_r",
            "link": "b",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": math.nan, "length": 0.2},
        },
        {
            "name": "c_inf_len",
            "link": "b",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": 0.1, "length": math.inf},
        },
        {
            "name": "y_bool_r",
            "link": "b",
            "shape": "cylinder",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": True, "length": 0.2},
        },
        {
            "name": "y_bool_len",
            "link": "b",
            "shape": "cylinder",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": 0.1, "length": True},
        },
        {
            "name": "y_none_r",
            "link": "b",
            "shape": "cylinder",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": None, "length": 0.2},
        },
        {
            "name": "y_huge_r",
            "link": "b",
            "shape": "cylinder",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": 10**400, "length": 0.2},
        },
        {
            "name": "y_neg_len",
            "link": "b",
            "shape": "cylinder",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"radius": 0.1, "length": -0.2},
        },
        {
            "name": "k_bool_size",
            "link": "b",
            "shape": "box",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"size": [True, 0.2, 0.2]},
        },
        {
            "name": "k_none_size",
            "link": "b",
            "shape": "box",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"size": [None, 0.2, 0.2]},
        },
        {
            "name": "k_huge_size",
            "link": "b",
            "shape": "box",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"size": [10**400, 0.2, 0.2]},
        },
        {
            "name": "k_neg_size",
            "link": "b",
            "shape": "box",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"size": [0.2, -0.2, 0.2]},
        },
        {
            "name": "k_str_size",
            "link": "b",
            "shape": "box",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": {"size": ["bad", 0.2, 0.2]},
        },
    ]
    assert compute_collider_contacts(invalid_colliders, {"b": st_zero}, floor) == []

    # 7. Subnormal/underflowing exact quat ratio stays exact for box and cylinder.
    huge_floor = [
        {
            "name": "floor",
            "role": "floor",
            "type": "box",
            "centre": [0.0, 0.0, -0.5],
            "size": [1.7e308, 1.7e308, 1.0],
        }
    ]
    st_under = {
        "pos": [0.0, 0.0, 1e-6 + 2e-16],
        "quat": [math.ldexp(1.0, 100), math.ldexp(1.0, -975), 0.0, 0.0],
    }
    for shape, params in (
        ("box", {"size": [1.0, 1.5e308, 0.0]}),
        ("cylinder", {"radius": 1.5e308, "length": 0.0}),
    ):
        col = {
            "name": f"u_{shape}",
            "link": "b",
            "shape": shape,
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": ident,
            "params": params,
        }
        hits = compute_collider_contacts([col], {"b": st_under}, huge_floor)
        assert hits == [{"geom_a": "floor", "geom_b": f"u_{shape}", "depth": 0.0}]

    # 8. Inexact ratio rounding on subnormal quat (3*2**-1040, 2**-1040, 0, 0).
    st_ratio = {
        "pos": [0.0, 0.0, 0.0],
        "quat": [3.0 * math.ldexp(1.0, -1040), math.ldexp(1.0, -1040), 0.0, 0.0],
    }
    for radius, extra in ((1e8, 1.0), (1e12, 1.0), (1e14, 0.0)):
        z_top = -0.6 * radius + extra
        r_floor = [
            {
                "name": "floor",
                "role": "floor",
                "type": "box",
                "centre": [0.0, 0.0, z_top - 5.0 * radius],
                "size": [10.0 * radius, 10.0 * radius, 10.0 * radius],
            }
        ]
        for shape, params in (
            ("box", {"size": [1.0, 2.0 * radius, 0.0]}),
            ("cylinder", {"radius": radius, "length": 0.0}),
        ):
            col = {
                "name": f"r_{shape}",
                "link": "b",
                "shape": shape,
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": ident,
                "params": params,
            }
            hits = compute_collider_contacts([col], {"b": st_ratio}, r_floor)
            assert len(hits) == 1
            assert hits[0]["depth"] == pytest.approx(extra, abs=1e-12)

    # 9. quat_mul relative cancellation does not drop box/cylinder contacts.
    q_a = [1.0, 1.0, 0.0, 0.0]
    q_b = [1.0, -1.0 + math.ldexp(1.0, -49), 0.0, 0.0]
    q_exact = _robot_worker._frame_quat_exact(tuple(q_a), tuple(q_b))
    r_cancel = 1e12
    pt_q = _quat_rotate_rational(
        q_exact, (Fraction(0), Fraction(r_cancel), Fraction(0))
    )
    z_top_c = float(-abs(pt_q[2])) + 1e-5
    cancel_floor = [
        {
            "name": "floor",
            "role": "floor",
            "type": "box",
            "centre": [0.0, 0.0, z_top_c - 10.0],
            "size": [1e13, 1e13, 20.0],
        }
    ]
    for shape, params in (
        ("box", {"size": [1.0, 2.0 * r_cancel, 0.0]}),
        ("cylinder", {"radius": r_cancel, "length": 0.0}),
    ):
        col = {
            "name": f"qm_{shape}",
            "link": "b",
            "shape": shape,
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": q_b,
            "params": params,
        }
        hits = compute_collider_contacts(
            [col], {"b": {"pos": [0.0, 0.0, 0.0], "quat": q_a}}, cancel_floor
        )
        assert len(hits) == 1
        assert hits[0]["depth"] == pytest.approx(1e-5, abs=1e-12)

    # 10. Non-cancelling 3D large-coordinate rotation rounding and 1e16+0.4 sum loss.
    q_3d = [1.0, 2.0, 3.0, 4.0]
    wall_3d = [
        {
            "name": "wall",
            "role": "wall",
            "type": "box",
            "centre": [2e11 - 10.0, 1e12, 1.4e12],
            "size": [20.0, 1e13, 1e13],
        }
    ]
    hits_3d = compute_collider_contacts(
        [
            {
                "name": "s3d",
                "link": "b",
                "shape": "sphere",
                "local_pos": [1e12, 1e12, 1e12],
                "local_quat": ident,
                "params": {"radius": 5e-5},
            }
        ],
        {"b": {"pos": [0.0, 0.0, 0.0], "quat": q_3d}},
        wall_3d,
    )
    assert len(hits_3d) == 1
    assert hits_3d[0]["depth"] == pytest.approx(5e-5, abs=1e-12)

    # lpos=(1e16, 1e16, 1e16) + local_pos=(0.4, 0.4, 0.4) preserves the 0.4 offset.
    sum_wall = [
        {
            "name": "wall",
            "role": "wall",
            "type": "box",
            "centre": [1e16 - 10.0, 1e16, 1e16],
            "size": [20.0, 100.0, 100.0],
        }
    ]
    hits_sum = compute_collider_contacts(
        [
            {
                "name": "s16",
                "link": "b",
                "shape": "sphere",
                "local_pos": [0.4, 0.4, 0.4],
                "local_quat": ident,
                "params": {"radius": 0.1},
            }
        ],
        {"b": {"pos": [1e16, 1e16, 1e16], "quat": ident}},
        sum_wall,
    )
    assert hits_sum == []

    # 11. Capsule 3D endpoint rounding and 1e308 endpoint overflow stay exact.
    p0_3d = _quat_rotate_rational(
        tuple(Fraction(v) for v in q_3d), (Fraction(0), Fraction(0), Fraction(-1e12))
    )
    p0_3d_ex = Fraction(1e12) + p0_3d[2]
    p0_3d_z = float(p0_3d_ex)
    expected_cap3d = float(Fraction(5e-5) - (p0_3d_ex - Fraction(p0_3d_z)))
    floor_cap3d = [
        {
            "name": "floor",
            "role": "floor",
            "type": "box",
            "centre": [1e12, 1e12, p0_3d_z - 10.0],
            "size": [1e13, 1e13, 20.0],
        }
    ]
    hits_cap3d = compute_collider_contacts(
        [
            {
                "name": "c3d",
                "link": "b",
                "shape": "capsule",
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": ident,
                "params": {"radius": 5e-5, "length": 2e12},
            }
        ],
        {"b": {"pos": [1e12, 1e12, 1e12], "quat": q_3d}},
        floor_cap3d,
    )
    assert len(hits_cap3d) == 1
    assert hits_cap3d[0]["depth"] == pytest.approx(expected_cap3d, abs=1e-12)

    ovf_s = math.ldexp(1.0, 1019)
    floor_ovf = [
        {
            "name": "floor",
            "role": "floor",
            "type": "box",
            "centre": [0.0, 0.0, 3.0 * ovf_s],
            "size": [10.0, 10.0, 2.0 * ovf_s],
        }
    ]
    hits_cap_ovf = compute_collider_contacts(
        [
            {
                "name": "covf",
                "link": "b",
                "shape": "capsule",
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": ident,
                "params": {"radius": 0.1, "length": 28.0 * ovf_s},
            }
        ],
        {"b": {"pos": [0.0, 0.0, 18.0 * ovf_s], "quat": ident}},
        floor_ovf,
    )
    assert len(hits_cap_ovf) == 1
    assert hits_cap_ovf[0]["depth"] == pytest.approx(0.1, abs=1e-12)

    # 12. Ordinary robot poses stay on the fast path without Fraction escalation.
    orig_frame_off = _robot_worker._frame_off_exact
    exact_calls = 0

    def _spy_frame_off(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_frame_off(*args, **kwargs)

    _robot_worker._frame_off_exact = _spy_frame_off
    try:
        for px in (0.0, 10.0, 100.0, 1000.0, 20000.0):
            st_ok = {"pos": [px, 0.0, 0.3], "quat": [0.5, 0.5, 0.5, 0.5]}
            col_ok = {
                "name": "ok",
                "link": "b",
                "shape": "box",
                "local_pos": [0.1, 0.0, -0.2],
                "local_quat": ident,
                "params": {"size": [0.2, 0.2, 0.2]},
            }
            compute_collider_contacts([col_ok], {"b": st_ok}, floor)
    finally:
        _robot_worker._frame_off_exact = orig_frame_off
    assert exact_calls == 0


def test_segment_box_distance_subnormal_and_underflow(monkeypatch):
    """segment_box_distance escalates subnormals, zero underflow, and collapsed midpoints."""
    sub = math.ldexp(1.0, -1074)
    origin_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [0.0, 0.0, 0.0],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }

    # Counterexample 1: identity-quaternion subnormal segment through origin returned 5e-324 != 0.0.
    p0_touch = (5.0 * sub, 3.0 * sub, 0.0)
    p1_touch = (-5.0 * sub, -2.0 * sub, 0.0)
    assert realization.segment_box_distance(p0_touch, p1_touch, origin_box) == 0.0
    assert realization.segment_box_distance(
        p0_touch, p1_touch, origin_box
    ) == realization._segment_box_distance_exact(
        p0_touch, p1_touch, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    )

    # Counterexample 2: identity-quaternion subnormal segment returned 5e-324 != 1e-323 (50% error).
    p0_err = (sub, 2.0 * sub, 0.0)
    p1_err = (2.0 * sub, -sub, 0.0)
    assert realization.segment_box_distance(p0_err, p1_err, origin_box) == 2.0 * sub
    assert realization.segment_box_distance(
        p0_err, p1_err, origin_box
    ) == realization._segment_box_distance_exact(
        p0_err, p1_err, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)
    )

    # 1,000 mixed/subnormal differential fuzz cases match exact Fraction arithmetic.
    import random

    rng = random.Random(12345)
    for idx in range(1000):
        scale = rng.choice([sub, 1e-320, 1e-308, 1e-16, 1e-6, 1.0, 1e5])
        centre = [rng.choice([0.0, scale * rng.randint(-10, 10)]) for _ in range(3)]
        size = [rng.choice([0.0, scale * rng.randint(0, 10)]) for _ in range(3)]
        quat = (
            (1.0, 0.0, 0.0, 0.0)
            if idx % 2 == 0
            else (
                1.0,
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
                rng.uniform(-1.0, 1.0),
            )
        )
        p0 = [
            centre[j] + rng.randint(-5, 5) * scale + rng.choice([0.0, sub, -sub])
            for j in range(3)
        ]
        p1 = [
            centre[j] + rng.randint(-5, 5) * scale + rng.choice([0.0, sub, -sub])
            for j in range(3)
        ]
        box = {"centre": centre, "size": size, "quat": quat}
        got = realization.segment_box_distance(p0, p1, box)
        exp = realization._segment_box_distance_exact(p0, p1, centre, size, quat)
        if exp == 0.0:
            assert got == 0.0
        else:
            assert got == pytest.approx(exp, rel=1e-9, abs=0.0)

    # Strictly normal inputs that hit mid-loop subnormal, zero-underflow, or collapsed-mid guards.
    orig_seg = realization._segment_box_distance_exact
    exact_calls = 0

    def _spy_seg(*args):
        nonlocal exact_calls
        exact_calls += 1
        return orig_seg(*args)

    monkeypatch.setattr(realization, "_segment_box_distance_exact", _spy_seg)
    min_norm = sys.float_info.min
    eps = math.ldexp(1.0, -52)
    normal_to_sub = [
        # t subnormal
        ((-min_norm, 0.0, 0.0), (1e6, 0.0, 0.0), origin_box),
        # mid subnormal
        ((-3.0 * min_norm, 2.0, 0.0), (2.0 - 3.0 * min_norm, 2.0, 0.0), origin_box),
        # mid collapsed to endpoint
        ((-1.0, -1.0 - eps, 0.0), (1.0, 1.0, 0.0), origin_box),
        # td zero underflow with normal inputs
        ((-1e-16, 2.5 * min_norm, 0.0), (1.0, 0.0, 0.0), origin_box),
        # raw_t subnormal
        (
            (math.ldexp(1.0, -520), 0.0, 0.0),
            (math.ldexp(2.0, -520), 1.0, 0.0),
            origin_box,
        ),
    ]
    for p0, p1, box in normal_to_sub:
        before = exact_calls
        got = realization.segment_box_distance(p0, p1, box)
        assert exact_calls == before + 1
        exp = orig_seg(p0, p1, box["centre"], box["size"], box["quat"])
        assert got == exp

    # Ordinary world-0.4 floor and pitched-ramp segments stay on the float64 fast path.
    exact_calls = 0
    floor = {
        "centre": [0.0, 0.0, -0.05],
        "size": [10.0, 2.0, 0.1],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    ramp = {
        "centre": [2.0, 0.0, 0.3],
        "size": [3.0, 1.5, 0.2],
        "quat": (math.cos(0.1), 0.0, -math.sin(0.1), 0.0),
    }
    assert realization.segment_box_distance(
        (0.0, 0.0, 0.05), (0.0, 0.0, 0.35), floor
    ) == pytest.approx(0.05)
    assert realization.segment_box_distance(
        (2.0, 0.0, 0.6), (2.2, 0.0, 0.9), ramp
    ) == pytest.approx(
        orig_seg(
            (2.0, 0.0, 0.6),
            (2.2, 0.0, 0.9),
            ramp["centre"],
            ramp["size"],
            ramp["quat"],
        ),
        rel=1e-12,
    )
    assert exact_calls == 0


def test_capsule_cross_axis_exact_tol_and_box_size_guards(monkeypatch):
    """Capsule SAT, exact -tol guards, dist fallback, and box size type validation."""
    import random
    from fractions import Fraction

    from livingproof_sim_gazebo import _robot_worker

    def fr3(v):
        return (Fraction(float(v[0])), Fraction(float(v[1])), Fraction(float(v[2])))

    def fr4(v):
        return (
            Fraction(float(v[0])),
            Fraction(float(v[1])),
            Fraction(float(v[2])),
            Fraction(float(v[3])),
        )

    # 1. Near-parallel capsule edge cross-axes match exact Fraction SAT (axis-aligned & rotated).
    for h, eps, r in (
        (1000.0, 5e-13, 1.0),
        (500000.0, 5e-13, 100.0),
    ):
        d = h * eps * 0.5
        box = {
            "centre": [0.0, 0.0, 0.0],
            "size": [2.0 * h, 2.0 * h, 2.0 * h],
            "quat": (1.0, 0.0, 0.0, 0.0),
        }
        p0 = (-h, h - d - h * eps, h - d + h * eps)
        p1 = (h, h - d + h * eps, h - d - h * eps)
        got = _robot_worker._capsule_box_contact_depth(p0, p1, r, box, tol=1e-9)
        exp = _robot_worker._capsule_box_contact_depth_from_fractions(
            fr3(p0), fr3(p1), Fraction(r), box, 1e-9
        )
        assert got == exp

    bq_rot = (1.0, 0.2, -0.3, 0.4)
    bx = realization._quat_rotate_rational(
        fr4(bq_rot), (Fraction(1), Fraction(0), Fraction(0))
    )
    by = realization._quat_rotate_rational(
        fr4(bq_rot), (Fraction(0), Fraction(1), Fraction(0))
    )
    bz = realization._quat_rotate_rational(
        fr4(bq_rot), (Fraction(0), Fraction(0), Fraction(1))
    )

    def _rot_lin(x, y, z):
        xf, yf, zf = Fraction(x), Fraction(y), Fraction(z)
        return (
            float(xf * bx[0] + yf * by[0] + zf * bz[0]),
            float(xf * bx[1] + yf * by[1] + zf * bz[1]),
            float(xf * bx[2] + yf * by[2] + zf * bz[2]),
        )

    for h, eps, r in (
        (1000.0, 5e-13, 1.0),
        (3100.0, 5.99e-10, 1.0),
    ):
        d = h * eps * 0.5
        box_rot = {
            "centre": [0.0, 0.0, 0.0],
            "size": [2.0 * h, 2.0 * h, 2.0 * h],
            "quat": bq_rot,
        }
        p0 = _rot_lin(-h, h - d - h * eps, h - d + h * eps)
        p1 = _rot_lin(h, h - d + h * eps, h - d - h * eps)
        got = _robot_worker._capsule_box_contact_depth(p0, p1, r, box_rot, tol=1e-9)
        exp = _robot_worker._capsule_box_contact_depth_from_fractions(
            fr3(p0), fr3(p1), Fraction(r), box_rot, 1e-9
        )
        assert got == pytest.approx(exp, rel=1e-12, abs=1e-15)

    # 2. Non-finite segment_box_distance still falls back to exact Fraction check.
    far_box = {
        "centre": [1e308, 0.0, 0.0],
        "size": [1.0, 1.0, 1.0],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    assert (
        _robot_worker._capsule_box_contact_depth(
            (-1e308, 0.0, 0.0), (-1e308, 0.0, 0.0), 1e308, far_box, tol=1.5e308
        )
        == 0.0
    )

    # 3. Disjoint-to-touching ULP and rotated-box segment_box_distance error boundaries.
    origin_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [0.0, 0.0, 0.0],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    assert (
        _robot_worker._capsule_box_contact_depth(
            (1.0, 1.0, 0.0),
            (1.0, 1.0, 0.0),
            math.sqrt(2.0) - 1e-9,
            origin_box,
            tol=1e-9,
        )
        == 0.0
    )
    # Realistic pitched ramp where segment_box_distance error exceeds 4 * ulp(dist).
    flip_ramp = {
        "centre": [2.0, 0.0, 0.3],
        "size": [3.0, 1.5, 0.2],
        "quat": (math.cos(0.1), 0.0, -math.sin(0.1), 0.0),
    }
    flip_pt = (1.2653812138747305, -0.37020306607642306, 0.03789627542363738)
    flip_r = 0.01093287775601156
    flip_got = _robot_worker._capsule_box_contact_depth(
        flip_pt, flip_pt, flip_r, flip_ramp, tol=0.0
    )
    flip_exp = _robot_worker._capsule_box_contact_depth_from_fractions(
        fr3(flip_pt), fr3(flip_pt), Fraction(flip_r), flip_ramp, 0.0
    )
    assert flip_got is not None and flip_exp is not None
    assert flip_got == pytest.approx(flip_exp, rel=1e-12, abs=0.0)

    # Large rotated box where float dist error exceeds 4*ulp(dist) and hurts r - dist rel_err.
    large_rot_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [1e5, 1e5, 1e5],
        "quat": (1.0, 0.2, -0.3, 0.4),
    }
    rng_dist = random.Random(99)
    n_rot = realization._quat_rotate_rational(
        fr4(large_rot_box["quat"]), (Fraction(1), Fraction(0), Fraction(0))
    )
    for _ in range(50):
        dist_target = 100.0 + rng_dist.uniform(-1e-6, 1e-6)
        u_off = rng_dist.uniform(-1000.0, 1000.0)
        v_off = rng_dist.uniform(-1000.0, 1000.0)
        bx_rot = realization._quat_rotate_rational(
            fr4(large_rot_box["quat"]), (Fraction(0), Fraction(1), Fraction(0))
        )
        by_rot = realization._quat_rotate_rational(
            fr4(large_rot_box["quat"]), (Fraction(0), Fraction(0), Fraction(1))
        )
        pt_d = tuple(
            float(
                (Fraction(50000) + Fraction(dist_target)) * n_rot[k]
                + Fraction(u_off) * bx_rot[k]
                + Fraction(v_off) * by_rot[k]
            )
            for k in range(3)
        )
        r_d = dist_target + rng_dist.choice([-1e-12, 0.0, 1e-12, 5e-4])
        got_d = _robot_worker._capsule_box_contact_depth(
            pt_d, pt_d, r_d, large_rot_box, tol=0.0
        )
        exp_d = _robot_worker._capsule_box_contact_depth_from_fractions(
            fr3(pt_d), fr3(pt_d), Fraction(r_d), large_rot_box, 0.0
        )
        if exp_d is None:
            assert got_d is None
        elif exp_d == 0.0:
            assert got_d == 0.0
        else:
            assert got_d == pytest.approx(exp_d, rel=1e-10, abs=0.0)

    # 4. Exact -tol acceptance, negative-tol rejection, cancellation-free & extreme-scale depth.
    assert (
        _robot_worker._capsule_box_core_sat_exact(
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(0)),
            Fraction(10**6),
            (
                Fraction(10**6)
                + Fraction(1)
                + Fraction(1, 10**9)
                - Fraction(1, 10**13),
                Fraction(0),
                Fraction(0),
            ),
            (Fraction(1), Fraction(1), Fraction(1)),
            (Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
            tol=1e-9,
        )
        == 0.0
    )
    assert _robot_worker._capsule_box_core_sat_exact(
        (Fraction(0), Fraction(0), Fraction(0)),
        (Fraction(0), Fraction(0), Fraction(0)),
        Fraction(10**6),
        (
            Fraction(10**6) + Fraction(1) - Fraction(1, 10**13),
            Fraction(0),
            Fraction(0),
        ),
        (Fraction(1), Fraction(1), Fraction(1)),
        (Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
        tol=1e-9,
    ) == pytest.approx(1e-13, rel=1e-12, abs=0.0)
    assert (
        _robot_worker._capsule_box_core_sat_exact(
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(0)),
            Fraction(1),
            (Fraction(1, 2), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(1), Fraction(1)),
            (Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
            tol=-2.0,
        )
        is None
    )
    sub = math.ldexp(1.0, -1074)
    assert (
        _robot_worker._capsule_box_core_sat_exact(
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(0)),
            Fraction(sub),
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(1), Fraction(1)),
            (Fraction(1), Fraction(1), Fraction(0), Fraction(0)),
            tol=0.0,
        )
        > 0.0
    )
    assert (
        _robot_worker._capsule_box_core_sat_exact(
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(0)),
            Fraction(1e308),
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(1e308), Fraction(1e308), Fraction(1e308)),
            (Fraction(1), Fraction(1), Fraction(0), Fraction(0)),
            tol=0.0,
        )
        == math.inf
    )
    assert (
        _robot_worker._capsule_box_core_sat_exact(
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(0)),
            Fraction(10**400),
            (Fraction(10**400) + Fraction(1, 2), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(1), Fraction(1)),
            (Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
            tol=0.0,
        )
        == 0.5
    )
    assert (
        _robot_worker._capsule_box_core_sat_exact(
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(0), Fraction(0), Fraction(0)),
            Fraction(10**400),
            (Fraction(2), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(1), Fraction(1)),
            (Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
            tol=0.0,
        )
        == math.inf
    )

    qa = (Fraction(1), Fraction(1), Fraction(1), Fraction(0))
    ax = realization._quat_rotate_rational(qa, (Fraction(1), Fraction(0), Fraction(0)))
    dist_obb = Fraction(2) + Fraction(1, 10**9) - Fraction(1, 10**16)
    assert (
        _robot_worker._obb_box_sat_exact(
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(1), Fraction(1)),
            qa,
            (dist_obb * ax[0], dist_obb * ax[1], dist_obb * ax[2]),
            (Fraction(1), Fraction(1), Fraction(1)),
            qa,
            tol=1e-9,
        )
        == 0.0
    )
    assert (
        _robot_worker._obb_box_sat_exact(
            (Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(1), Fraction(1)),
            (Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(1), Fraction(1)),
            (Fraction(1), Fraction(0), Fraction(0), Fraction(0)),
            tol=-1.5,
        )
        is None
    )

    # 5. Non-sequence / str / bytes / bytearray / memoryview / range / dict box size values are ignored.
    link_states = {"base": {"pos": [0.0, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}}
    floor_geom = [
        {
            "name": "floor",
            "role": "floor",
            "type": "box",
            "centre": [0.0, 0.0, -0.5],
            "size": [10.0, 10.0, 1.0],
        }
    ]
    for bad_size in (
        "123",
        b"123",
        bytearray(b"123"),
        memoryview(b"123"),
        memoryview(bytearray(24)).cast("d"),
        range(1, 4),
        {0: 1.0, 1: 1.0, 2: 1.0},
        {1.0, 2.0, 3.0},
        123,
        None,
    ):
        bad_col = {
            "name": "badbox",
            "link": "base",
            "shape": "box",
            "params": {"size": bad_size},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
        assert (
            _robot_worker.compute_collider_contacts([bad_col], link_states, floor_geom)
            == []
        )
    for good_size in ([1.0, 1.0, 1.0], (1.0, 1.0, 1.0)):
        ok_col = {
            "name": "okbox",
            "link": "base",
            "shape": "box",
            "params": {"size": good_size},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
        hits = _robot_worker.compute_collider_contacts(
            [ok_col], link_states, floor_geom
        )
        assert len(hits) == 1 and hits[0]["depth"] == pytest.approx(0.5)

    # 6. Differential fuzz on rotated near-parallel and mixed-scale capsules.
    rng = random.Random(2026)
    for i in range(300):
        mode = i % 3
        if mode == 0:
            h = 10.0 ** rng.uniform(0, 5.5)
            eps = 10.0 ** rng.uniform(-14, -8)
            d = h * eps * rng.uniform(-0.2, 2.0)
            p0 = _rot_lin(-h, h - d - h * eps, h - d + h * eps)
            p1 = _rot_lin(h, h - d + h * eps, h - d - h * eps)
            r = rng.choice([0.0, 1e-6, 1.0, 10.0])
            tol = rng.choice([0.0, 1e-9, -1e-9])
            box = {
                "centre": [0.0, 0.0, 0.0],
                "size": [2.0 * h, 2.0 * h, 2.0 * h],
                "quat": bq_rot,
            }
        else:
            s = (
                10.0 ** rng.uniform(-320, -290)
                if mode == 1
                else 10.0 ** rng.uniform(-4, 6)
            )
            bc = [rng.uniform(-s, s) for _ in range(3)]
            bs = [rng.uniform(0.0, 2.0 * s) for _ in range(3)]
            bq = tuple(rng.uniform(-1.0, 1.0) for _ in range(4))
            p0 = tuple(bc[j] + rng.uniform(-2.0 * s, 2.0 * s) for j in range(3))
            p1 = tuple(bc[j] + rng.uniform(-2.0 * s, 2.0 * s) for j in range(3))
            r = rng.uniform(0.0, s)
            tol = rng.choice([0.0, 1e-9, -1e-9, s * 1e-10])
            box = {"centre": bc, "size": bs, "quat": bq}
        got = _robot_worker._capsule_box_contact_depth(p0, p1, r, box, tol=tol)
        exp = _robot_worker._capsule_box_contact_depth_from_fractions(
            fr3(p0), fr3(p1), Fraction(r), box, tol
        )
        if exp is None:
            assert got is None
        elif not math.isfinite(exp) or exp == 0.0:
            assert got == exp
        else:
            assert got == pytest.approx(exp, rel=1e-10, abs=0.0)

    # 7. Ordinary floor and pitched-ramp capsules stay on the float64 fast path.
    orig_exact = _robot_worker._capsule_box_contact_depth_exact
    orig_frac = _robot_worker._capsule_box_contact_depth_from_fractions
    exact_calls = 0

    def _spy_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_exact(*args, **kwargs)

    def _spy_frac(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_frac(*args, **kwargs)

    monkeypatch.setattr(_robot_worker, "_capsule_box_contact_depth_exact", _spy_exact)
    monkeypatch.setattr(
        _robot_worker, "_capsule_box_contact_depth_from_fractions", _spy_frac
    )
    floor = {
        "centre": [0.0, 0.0, -0.05],
        "size": [10.0, 2.0, 0.1],
        "quat": (1.0, 0.0, 0.0, 0.0),
    }
    ramp = {
        "centre": [2.0, 0.0, 0.3],
        "size": [3.0, 1.5, 0.2],
        "quat": (math.cos(0.1), 0.0, -math.sin(0.1), 0.0),
    }
    assert _robot_worker._capsule_box_contact_depth(
        (0.0, 0.0, 0.05), (0.0, 0.0, 0.35), 0.1, floor
    ) == pytest.approx(0.05)
    assert _robot_worker._capsule_box_contact_depth(
        (0.0, 0.0, -0.02), (0.0, 0.0, 0.30), 0.1, floor
    ) == pytest.approx(0.12)
    ramp_hit = _robot_worker._capsule_box_contact_depth(
        (2.0, 0.0, 0.35), (2.2, 0.0, 0.65), 0.08, ramp
    )
    assert ramp_hit is not None and ramp_hit > 0.0
    assert exact_calls == 0


def test_stepped_ramp_midpoint_overflow_contacts_tol_and_worker_initial_pos(
    monkeypatch, capsys, tmp_path: Path
):
    import types
    from fractions import Fraction

    from livingproof_sim_gazebo import simulator

    # 1. Stepped-ramp midpoints stay finite across axes, directions, steps > 2, and opposite signs.
    for axis, c_val, s_val, uphill, steps_n, expected in (
        ("x", 1e308, 1e308, "+", 2, [7.5e307, 1.25e308]),
        ("x", 1e308, 1e308, "-", 2, [1.25e308, 7.5e307]),
        ("x", -1e308, 1e308, "+", 2, [-1.25e308, -7.5e307]),
        ("x", -1e308, 1e308, "-", 2, [-7.5e307, -1.25e308]),
        (
            "y",
            1e308,
            1e308,
            "+",
            3,
            [2.0 * (1e308 / 3.0), 1e308, 4.0 * (1e308 / 3.0)],
        ),
        ("x", 1.0, 1.5, "+", 3, [0.5, 1.0, 1.5]),
    ):
        centre = [c_val, 0.0, 0.5] if axis == "x" else [0.0, c_val, 0.5]
        size = [s_val, 1.0, 1.0] if axis == "x" else [1.0, s_val, 1.0]
        axis_idx = 0 if axis == "x" else 1
        ramp = {
            "name": "big-ramp",
            "type": "steps",
            "role": "ramp",
            "centre": centre,
            "size": size,
            "axis": axis,
            "steps": steps_n,
            "uphill": uphill,
        }
        assert (
            realization._box_bounds_problem(ramp["centre"], ramp["size"], "big-ramp")
            is None
        )
        steps = realization.stepped_ramp_steps(ramp)
        assert [s["centre"][axis_idx] for s in steps] == pytest.approx(
            expected, rel=1e-15, abs=0.0
        )
        assert all(math.isfinite(s["centre"][axis_idx]) for s in steps)
        assert realization._world_04_geometry_problem(ramp, 2.5) is None
    # Unvalidated opposite-sign extreme direct call stays finite (0.5 * (lo + hi)).
    opp_ramp = {
        "name": "opp-ramp",
        "type": "steps",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.5],
        "size": [1.5e308, 1.0, 1.0],
        "axis": "x",
        "steps": 2,
        "uphill": "+",
    }
    assert all(
        math.isfinite(s["centre"][0]) for s in realization.stepped_ramp_steps(opp_ramp)
    )

    # 2. simulator._contacts() matches exact Fraction -1e-6 tolerance boundary,
    # rejects non-finite depths and bool/non-finite/huge-int radii, and avoids cancellation.
    exact_calls = 0
    orig_exact = simulator._point_box_within_probe_tol

    def _spy_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_exact(*args, **kwargs)

    monkeypatch.setattr(simulator, "_point_box_within_probe_tol", _spy_exact)

    small_floor = {
        "name": "floor",
        "type": "box",
        "role": "floor",
        "centre": [0.0, 0.0, -1e-6],
        "size": [10.0, 2.0, 2e-6],
    }
    for rad in (1e-9, 1e-12):
        z_miss = rad + 1e-6
        assert realization._probe_mass_inertia(rad, 1000.0) is not None
        margins = realization._point_box_margins_fraction(
            (Fraction(0.0), Fraction(0.0), Fraction(z_miss)),
            small_floor["centre"],
            small_floor["size"],
            realization._IDENTITY_QUAT,
        )
        assert Fraction(rad) + margins[2] < -Fraction(1e-6)
        assert _contacts([0.0, 0.0, z_miss], rad, [small_floor]) == []
        z_hit = math.nextafter(z_miss, 0.0)
        assert _contacts([0.0, 0.0, z_hit], rad, [small_floor]) == [
            {"geom_a": "floor", "geom_b": "probe", "depth": 0.0}
        ]
    assert exact_calls > 0

    floor_exact = {
        "name": "floor",
        "type": "box",
        "role": "floor",
        "centre": [0.0, 0.0, -0.125],
        "size": [10.0, 2.0, 0.25],
    }
    assert _contacts([0.0, 0.0, 1e-9 + 1e-6], 1e-9, [floor_exact]) == []
    # Overflowing inside-box depth_f is excluded (strict JSON compliance), and never
    # shadows a finite contact from another step on the same geometry.
    huge_floor = {
        "name": "floor",
        "type": "box",
        "role": "floor",
        "centre": [0.0, 0.0, -0.5e308],
        "size": [1e308, 1e308, 1e308],
    }
    assert _contacts([0.0, 0.0, -0.5e308], 1.5e308, [huge_floor]) == []
    finite_then_huge = _contacts(
        [0.0, 0.0, -0.5e308], 1.5e308, [floor_exact, huge_floor]
    )
    assert finite_then_huge == [
        {"geom_a": "floor", "geom_b": "probe", "depth": 1.0e308}
    ]
    json.dumps(finite_then_huge, allow_nan=False)
    orig_gp = realization.geometry_primitives
    pen_prim = {
        "name": "r",
        "collision_name": "step-1",
        "role": "ramp",
        "centre": [0.0, 0.0, -0.5e308],
        "size": [10.0, 10.0, 1e308],
        "quat": realization._IDENTITY_QUAT,
    }
    huge_prim = {
        "name": "r",
        "collision_name": "step-2",
        "role": "ramp",
        "centre": [0.0, 0.0, -0.5e308],
        "size": [1e308, 1e308, 1e308],
        "quat": realization._IDENTITY_QUAT,
    }
    monkeypatch.setattr(
        realization, "geometry_primitives", lambda _items: [pen_prim, huge_prim]
    )
    mixed_ramp = _contacts([0.0, 0.0, -0.5e308], 1.5e308, [{"name": "r"}])
    monkeypatch.setattr(realization, "geometry_primitives", orig_gp)
    assert mixed_ramp == [{"geom_a": "probe", "geom_b": "r", "depth": 1.5e308}]
    json.dumps(mixed_ramp, allow_nan=False)
    # Outside-box large-radius exact penetration avoids catastrophic cancellation (0.25, not 0.0).
    assert _contacts([0.0, 0.0, -1e308], 1e308, [floor_exact]) == [
        {"geom_a": "floor", "geom_b": "probe", "depth": pytest.approx(0.25, rel=1e-12)}
    ]
    # 2-axis diagonal large-radius cancellation using an exact binary 3-4-5 triple at 2^1020.
    unit = math.ldexp(1.0, 1020)
    diag_exact_box = {
        "name": "diag",
        "type": "box",
        "role": "obstacle",
        "centre": [0.0, 0.0, 0.0],
        "size": [0.5, 0.5, 0.5],
    }
    diag_res = _contacts([3.0 * unit, 4.0 * unit, 0.0], 5.0 * unit, [diag_exact_box])
    assert diag_res == [
        {"geom_a": "diag", "geom_b": "probe", "depth": pytest.approx(0.35, rel=1e-12)}
    ]
    json.dumps(diag_res, allow_nan=False)

    # bool, non-finite, huge-int, and negative radii are rejected; zero radius is accepted.
    for bad_rad in (math.nan, math.inf, -math.inf, True, False, 10**400):
        assert _contacts([0.0, 0.0, 0.1], bad_rad, [floor_exact]) == []  # type: ignore[arg-type]
    assert _contacts([0.0, 0.0, 0.0], 0.0, [floor_exact]) == [
        {"geom_a": "floor", "geom_b": "probe", "depth": 0.0}
    ]
    assert _contacts([0.0, 0.0, 0.0], -5e-7, [floor_exact]) == []
    assert _contacts([0.0, 0.0, 0.0], -2e-6, [floor_exact]) == []

    # Ordinary probe radius touching/penetrating floor stays on the float64 fast path.
    exact_calls = 0
    assert _contacts([0.0, 0.0, 0.1], 0.1, [floor_exact]) == [
        {"geom_a": "floor", "geom_b": "probe", "depth": 0.0}
    ]
    assert _contacts([0.0, 0.0, 0.05], 0.1, [floor_exact]) == [
        {"geom_a": "floor", "geom_b": "probe", "depth": pytest.approx(0.05)}
    ]
    assert exact_calls == 0

    # 3. _world_worker reads live probe pose before the first sampled stride.
    velocities: dict[str, list[float]] = {}
    callbacks: dict[str, object] = {}
    probe_pose: list[tuple[float, float, float] | None] = [(2.5, 2.5, 0.1)]
    run_post_first = [False]

    class _Vec:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Pose:
        def __init__(self, xyz):
            self._xyz = xyz

        def pos(self):
            return _Vec(*self._xyz)

    class _Link:
        def __init__(self, _name):
            pass

        def enable_bounding_box_checks(self, _ecm, _flag):
            pass

        def enable_velocity_checks(self, _ecm, _flag):
            pass

        def world_pose(self, _ecm):
            return None if probe_pose[0] is None else _Pose(probe_pose[0])

        def world_linear_velocity(self, _ecm):
            return _Vec(0.0, 0.0, 0.0)

    class _Joint:
        def __init__(self, name):
            self._name = name

        def set_velocity(self, _ecm, value):
            velocities[self._name] = list(value)

    class _Model:
        def __init__(self, name):
            self._name = name

        def link_by_name(self, _ecm, name):
            return name

        def joint_by_name(self, _ecm, name):
            return name

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, name):
            return name

    class _Server:
        def run(self, _blocking, _steps, _paused):
            class _Info:
                def __init__(self, iterations):
                    self.iterations = iterations

            if run_post_first[0]:
                for i in range(1, 11):
                    callbacks["post"](_Info(i), None)
                # Mutate pose after sampling to prove pre reads state["samples"][-1].
                probe_pose[0] = (9.0, 9.0, 0.1)
                callbacks["pre"](_Info(11), None)
                for i in range(11, _steps + 1):
                    callbacks["post"](_Info(i), None)
            else:
                # Iteration 1 precedes stride=10 so state["samples"] is still empty.
                callbacks["pre"](_Info(1), None)
                if probe_pose[0] is None:
                    probe_pose[0] = (0.0, 0.0, 0.1)
                for i in range(1, _steps + 1):
                    callbacks["post"](_Info(i), None)

    class _Fixture:
        def __init__(self, _sdf):
            pass

        def on_pre_update(self, cb):
            callbacks["pre"] = cb

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _Server()

    class _Node:
        def subscribe(self, _msg_type, _topic, _cb):
            return True

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = _Joint
    gz_sim.Link = _Link
    gz_sim.Model = _Model
    gz_sim.TestFixture = _Fixture
    gz_sim.World = _World
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _Node
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    sdf_path = tmp_path / "world.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")
    prev_worker = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    try:
        import livingproof_sim_gazebo._world_worker as worker

        def _run_case(
            axis: str,
            target: float | None,
            pose: tuple[float, float, float] | None,
            *,
            post_first: bool = False,
            stride: int = 10,
        ):
            velocities.clear()
            callbacks.clear()
            probe_pose[0] = pose
            run_post_first[0] = post_first
            scenario = {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "stride": stride,
                "run": {
                    "axis": axis,
                    "target": target,
                    "speed": 0.25,
                    "settle": 0.0,
                    "seconds": 0.1,
                },
            }
            monkeypatch.setattr(
                sys, "argv", ["_world_worker", str(sdf_path), json.dumps(scenario)]
            )
            worker.main()
            capsys.readouterr()

        _run_case("y", 1.0, (2.5, 2.5, 0.1))
        assert velocities["probe-x"] == [0.0]
        assert velocities["probe-y"] == [-0.25]

        _run_case("x", 1.0, (2.5, 2.5, 0.1))
        assert velocities["probe-x"] == [-0.25]
        assert velocities["probe-y"] == [0.0]

        _run_case("y", 3.0, (2.5, 2.5, 0.1))
        assert velocities["probe-x"] == [0.0]
        assert velocities["probe-y"] == [0.25]

        _run_case("y", None, (2.5, 2.5, 0.1))
        assert velocities["probe-x"] == [0.0]
        assert velocities["probe-y"] == [0.25]

        _run_case("y", None, None)
        assert velocities["probe-x"] == [0.0]
        assert velocities["probe-y"] == [0.25]

        _run_case("y", 1.0, None)
        assert velocities["probe-x"] == [0.0]
        assert velocities["probe-y"] == [0.0]

        # When stride == 1 and samples exist, pre reuses state["samples"][-1][coord] (2.5).
        _run_case("y", 2.51, (2.5, 2.5, 0.1), post_first=True, stride=1)
        assert velocities["probe-x"] == [0.0]
        assert velocities["probe-y"] == [pytest.approx(0.1, abs=1e-9)]

        # When stride > 1, pre reads live probe pose (mutated 9.0, not stale 2.5).
        _run_case("y", 2.51, (2.5, 2.5, 0.1), post_first=True, stride=10)
        assert velocities["probe-x"] == [0.0]
        assert velocities["probe-y"] == [-0.25]

        for bad_pose in (
            (0.0, math.nan, 0.1),
            (0.0, math.inf, 0.1),
            (0.0, -math.inf, 0.1),
        ):
            with pytest.raises(RuntimeError, match="non-finite probe state"):
                _run_case("y", 1.0, bad_pose)
    finally:
        if prev_worker is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev_worker


def test_sphere_capsule_subnormal_and_segment_error_bounds(monkeypatch) -> None:
    """Cover sphere -_CONTACT_TOL fallback, capsule depth<=0 exact, subnormals, and seg errs."""
    import random
    from decimal import Decimal, getcontext
    from fractions import Fraction

    import livingproof_sim_gazebo._robot_worker as worker_mod

    ident = (1.0, 0.0, 0.0, 0.0)
    getcontext().prec = 100

    # 1. Sphere-vs-box near -_CONTACT_TOL on pitched ramps and rotated local_pos.
    geom_fn = [
        {
            "name": "ramp",
            "type": "box",
            "role": "ramp",
            "centre": [0.3, -0.7, 0.5],
            "size": [4.0, 2.0, 0.2],
            "axis": "x",
            "pitch_deg": 40.270473063673876,
        }
    ]
    col_fn = [
        {
            "name": "s",
            "link": "b",
            "shape": "sphere",
            "params": {"radius": 0.5},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    ls_fn = {
        "b": {
            "pos": [-0.08783864145051917, -0.7, 0.9578016909086461],
            "quat": [1.0, 0.0, 0.0, 0.0],
        }
    }
    assert worker_mod.compute_collider_contacts(col_fn, ls_fn, geom_fn) == [
        {"geom_a": "ramp", "geom_b": "s", "depth": 0.0}
    ]

    geom_fp = [
        {
            "name": "ramp",
            "type": "box",
            "role": "ramp",
            "centre": [0.3, -0.7, 0.5],
            "size": [4.0, 2.0, 0.2],
            "axis": "x",
            "pitch_deg": -18.935164230149137,
        }
    ]
    col_fp = [
        {
            "name": "s",
            "link": "b",
            "shape": "sphere",
            "params": {"radius": 1.0},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    ls_fp = {
        "b": {
            "pos": [0.6569481240949526, -0.7, 1.5404759664240661],
            "quat": [1.0, 0.0, 0.0, 0.0],
        }
    }
    assert worker_mod.compute_collider_contacts(col_fp, ls_fp, geom_fp) == []

    q_15 = (math.cos(math.radians(7.5)), 0.0, math.sin(math.radians(7.5)), 0.0)
    off = worker_mod.quat_rotate(q_15, (100.0, 0.0, 0.0))
    geom_rot = [
        {
            "name": "w",
            "type": "box",
            "role": "wall",
            "centre": [0.0, 0.0, 0.0],
            "size": [2.0, 2.0, 2.0],
        }
    ]
    col_rot = [
        {
            "name": "s",
            "link": "b",
            "shape": "sphere",
            "params": {"radius": 0.5},
            "local_pos": [100.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    ls_rot = {"b": {"pos": [-95.09258162890683, -off[1], -off[2]], "quat": list(q_15)}}
    assert worker_mod.compute_collider_contacts(col_rot, ls_rot, geom_rot) == []

    # Non-finite link pose produces no contact.
    assert (
        worker_mod.compute_collider_contacts(
            col_fn,
            {"b": {"pos": [math.nan, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}},
            geom_fn,
        )
        == []
    )

    # Subnormal local_pos escalates via needs_exact (verified by spy below).
    sub_col = [
        {
            "name": "s",
            "link": "b",
            "shape": "sphere",
            "params": {"radius": 0.5},
            "local_pos": [2e-320, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    sub_geom = [
        {
            "name": "w",
            "type": "box",
            "role": "wall",
            "centre": [0.0, 0.0, 0.0],
            "size": [2.0, 2.0, 2.0],
        }
    ]
    sub_ls = {"b": {"pos": [1.5, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}}
    sub_calls = 0
    orig_sphere_sub = worker_mod._sphere_box_contact_depth_from_fractions

    def _spy_sub(*args, **kwargs):
        nonlocal sub_calls
        sub_calls += 1
        return orig_sphere_sub(*args, **kwargs)

    monkeypatch.setattr(
        worker_mod, "_sphere_box_contact_depth_from_fractions", _spy_sub
    )
    assert worker_mod.compute_collider_contacts(sub_col, sub_ls, sub_geom) == [
        {"geom_a": "s", "geom_b": "w", "depth": 0.0}
    ]
    assert sub_calls == 1
    monkeypatch.setattr(
        worker_mod, "_sphere_box_contact_depth_from_fractions", orig_sphere_sub
    )
    # Exact Fraction check for subnormal local_pos near 1.5 + _CONTACT_TOL.
    sub_ls_tol = {
        "b": {"pos": [1.5 + worker_mod._CONTACT_TOL, 0.0, 0.0], "quat": list(ident)}
    }
    sub_cf = worker_mod._frame_pos_exact(
        tuple(sub_ls_tol["b"]["pos"]),
        worker_mod._frame_off_exact(ident, tuple(sub_col[0]["local_pos"])),
    )
    sub_exp = worker_mod._sphere_box_contact_depth_from_fractions(
        sub_cf, Fraction(0.5), sub_geom[0], worker_mod._CONTACT_TOL
    )
    assert bool(
        worker_mod.compute_collider_contacts(sub_col, sub_ls_tol, sub_geom)
    ) == (sub_exp is not None)
    sub_ls_out = {
        "b": {
            "pos": [math.nextafter(1.5 + worker_mod._CONTACT_TOL, math.inf), 0.0, 0.0],
            "quat": list(ident),
        }
    }
    assert worker_mod.compute_collider_contacts(sub_col, sub_ls_out, sub_geom) == []

    # Seeded sphere-vs-ramp sweep matches exact Fraction classification and depth.
    rng = random.Random(20261225)
    for i in range(200):
        pitch = rng.uniform(-45.0, 45.0)
        axis = "x" if i % 2 == 0 else "y"
        g = [
            {
                "name": "ramp",
                "type": "box",
                "role": "ramp",
                "centre": [0.3, -0.7, 0.5],
                "size": [4.0, 2.0, 0.2],
                "axis": axis,
                "pitch_deg": pitch,
            }
        ]
        pr = realization.geometry_primitives(g)[0]
        r = rng.choice([0.05, 0.2, 0.5, 1.0, 5.0, 50.0])
        local = [
            rng.uniform(-2.2, 2.2),
            rng.uniform(-1.2, 1.2),
            0.1 + r + 1e-6 + rng.uniform(-2e-13, 2e-13),
        ]
        off_w = worker_mod.quat_rotate(tuple(pr["quat"]), tuple(local))
        pos = [pr["centre"][k] + off_w[k] for k in range(3)]
        lp = [rng.uniform(-50.0, 50.0) for _ in range(3)]
        lq = ident if i % 2 == 0 else tuple(rng.uniform(-1.0, 1.0) for _ in range(4))
        lqn = realization._normalize_quat_float(lq)
        bpos_off = worker_mod.quat_rotate(lqn, tuple(lp))
        bpos = [pos[k] - bpos_off[k] for k in range(3)]
        c = [
            {
                "name": "s",
                "link": "b",
                "shape": "sphere",
                "params": {"radius": r},
                "local_pos": lp,
                "local_quat": [1.0, 0.0, 0.0, 0.0],
            }
        ]
        lst = {"b": {"pos": bpos, "quat": list(lq)}}
        got = worker_mod.compute_collider_contacts(c, lst, g)
        cf = worker_mod._frame_pos_exact(
            tuple(bpos), worker_mod._frame_off_exact(lq, tuple(lp))
        )
        exp = worker_mod._sphere_box_contact_depth_from_fractions(
            cf, Fraction(r), pr, worker_mod._CONTACT_TOL
        )
        assert bool(got) == (exp is not None)
        if exp is not None:
            assert got[0]["depth"] == exp

    # Ordinary floor and pitched-ramp sphere contacts stay on the fast path.
    sphere_exact_calls = 0
    orig_sphere_exact = worker_mod._sphere_box_contact_depth_from_fractions

    def _spy_sphere_exact(*args, **kwargs):
        nonlocal sphere_exact_calls
        sphere_exact_calls += 1
        return orig_sphere_exact(*args, **kwargs)

    monkeypatch.setattr(
        worker_mod, "_sphere_box_contact_depth_from_fractions", _spy_sphere_exact
    )
    floor_g = [
        {
            "name": "floor",
            "type": "box",
            "role": "floor",
            "centre": [0.0, 0.0, -0.05],
            "size": [10.0, 10.0, 0.1],
        }
    ]
    assert (
        worker_mod.compute_collider_contacts(
            col_fn,
            {"b": {"pos": [0.0, 0.0, 1.0], "quat": [1.0, 0.0, 0.0, 0.0]}},
            floor_g,
        )
        == []
    )
    assert worker_mod.compute_collider_contacts(
        col_fn,
        {"b": {"pos": [0.0, 0.0, 0.45], "quat": [1.0, 0.0, 0.0, 0.0]}},
        floor_g,
    )[0]["depth"] == pytest.approx(0.05)
    g_ramp_fast = [
        {
            "name": "ramp",
            "type": "box",
            "role": "ramp",
            "centre": [0.0, 0.0, 0.0],
            "size": [4.0, 2.0, 0.2],
            "axis": "x",
            "pitch_deg": 10.0,
        }
    ]
    p_ramp_fast = realization.geometry_primitives(g_ramp_fast)[0]
    pos_rf = list(worker_mod.quat_rotate(tuple(p_ramp_fast["quat"]), (0.0, 0.0, 0.55)))
    assert worker_mod.compute_collider_contacts(
        col_fn,
        {"b": {"pos": pos_rf, "quat": [1.0, 0.0, 0.0, 0.0]}},
        g_ramp_fast,
    )[0]["depth"] == pytest.approx(0.05)
    assert sphere_exact_calls == 0
    monkeypatch.setattr(
        worker_mod, "_sphere_box_contact_depth_from_fractions", orig_sphere_exact
    )

    # Sphere depth≈0.0 must also guard against point_box_signed_distance error.
    g_big1 = [
        {
            "name": "ramp",
            "type": "box",
            "role": "ramp",
            "centre": [0.0, 0.0, 0.0],
            "size": [1.8e6, 1.8e6, 1.8e6],
            "axis": "x",
            "pitch_deg": 23.4567,
        }
    ]
    p_big1 = realization.geometry_primitives(g_big1)[0]
    pos_big1 = list(
        worker_mod.quat_rotate(tuple(p_big1["quat"]), (0.0, 0.0, 9e5 + 200.0))
    )
    r_big1 = 199.9999999999948
    c_big1 = [
        {
            "name": "s",
            "link": "b",
            "shape": "sphere",
            "params": {"radius": r_big1},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    got_big1 = worker_mod.compute_collider_contacts(
        c_big1, {"b": {"pos": pos_big1, "quat": [1.0, 0.0, 0.0, 0.0]}}, g_big1
    )
    exp_big1 = worker_mod._sphere_box_contact_depth_from_fractions(
        tuple(Fraction(v) for v in pos_big1),
        Fraction(r_big1),
        p_big1,
        worker_mod._CONTACT_TOL,
    )
    assert got_big1 and got_big1[0]["depth"] == exp_big1 and exp_big1 > 0.0

    g_big2 = [
        {
            "name": "ramp",
            "type": "box",
            "role": "ramp",
            "centre": [0.0, 0.0, 0.0],
            "size": [2e5, 2e5, 2e5],
            "axis": "x",
            "pitch_deg": 23.4567,
        }
    ]
    p_big2 = realization.geometry_primitives(g_big2)[0]
    pos_big2 = list(
        worker_mod.quat_rotate(tuple(p_big2["quat"]), (0.0, 0.0, 1e5 + 100.0))
    )
    d_big2 = realization.point_box_signed_distance(pos_big2, p_big2)
    m_big2 = realization._point_box_margins_fraction(
        tuple(Fraction(v) for v in pos_big2),
        p_big2["centre"],
        p_big2["size"],
        tuple(p_big2["quat"]),
    )
    ex_big2 = [max(Fraction(0), -m) for m in m_big2]
    dsq_big2 = sum(e * e for e in ex_big2)
    true_d_big2 = float(
        (Decimal(dsq_big2.numerator) / Decimal(dsq_big2.denominator)).sqrt()
    )
    r_big2 = (d_big2 + true_d_big2) / 2.0
    c_big2 = [{**c_big1[0], "params": {"radius": r_big2}}]
    assert worker_mod.compute_collider_contacts(
        c_big2, {"b": {"pos": pos_big2, "quat": [1.0, 0.0, 0.0, 0.0]}}, g_big2
    ) == [{"geom_a": "ramp", "geom_b": "s", "depth": 0.0}]

    # 0 < 4 * pose_err < dist_err must still escalate to exact.
    g_big3 = [
        {
            "name": "ramp",
            "type": "box",
            "role": "ramp",
            "centre": [0.0, 0.0, 0.0],
            "size": [1.8e6, 1.8e6, 1.8e6],
            "axis": "x",
            "pitch_deg": 23.0,
        }
    ]
    p_big3 = realization.geometry_primitives(g_big3)[0]
    lq_big3 = realization._normalize_quat_float((1.0, 0.1, 0.2, 0.3))
    lp_big3 = (1.0, 0.0, 0.0)
    target_big3 = worker_mod.quat_rotate(tuple(p_big3["quat"]), (0.0, 0.0, 9e5 + 200.0))
    off_big3 = worker_mod.quat_rotate(lq_big3, lp_big3)
    bpos_big3 = [target_big3[k] - off_big3[k] for k in range(3)]
    r_big3 = 200.0000000000098
    c_big3 = [
        {
            "name": "s",
            "link": "b",
            "shape": "sphere",
            "params": {"radius": r_big3},
            "local_pos": list(lp_big3),
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    cf_big3 = worker_mod._frame_pos_exact(
        tuple(bpos_big3), worker_mod._frame_off_exact(lq_big3, lp_big3)
    )
    exp_big3 = worker_mod._sphere_box_contact_depth_from_fractions(
        cf_big3, Fraction(r_big3), p_big3, worker_mod._CONTACT_TOL
    )
    got_big3 = worker_mod.compute_collider_contacts(
        c_big3, {"b": {"pos": bpos_big3, "quat": list(lq_big3)}}, g_big3
    )
    assert bool(got_big3) == (exp_big3 is not None)
    if exp_big3 is not None:
        assert got_big3[0]["depth"] == exp_big3

    # 2. Capsule depth <= 0.0 within tol_f still escalates to exact instead of clamping to 0.0,
    #    while clearly negative depth < -4*seg_err stays on the fast path.
    box_c = {
        "centre": (0.49 * math.ulp(5e5), 0.0, 0.0),
        "size": (2.0, 2.0, 2.0),
        "quat": ident,
    }
    p0 = (5e5, 0.0, 0.0)
    r_cap = 5e5 - 1.0
    got_cap = worker_mod._capsule_box_contact_depth(p0, p0, r_cap, box_c, tol=1e-5)
    exp_cap = worker_mod._capsule_box_contact_depth_from_fractions(
        tuple(Fraction(v) for v in p0),
        tuple(Fraction(v) for v in p0),
        Fraction(r_cap),
        box_c,
        1e-5,
    )
    assert got_cap == exp_cap and got_cap > 0.0

    q_r = realization._normalize_quat_float((1.0, 0.2, 0.3, 0.4))
    d_vec = worker_mod.quat_rotate(q_r, (1.0, 0.0, 0.0))
    p0r = tuple(1001.0 * x for x in d_vec)
    p1r = tuple(p0r[k] + 0.1 * d_vec[k] for k in range(3))
    box_r = {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 2.0), "quat": q_r}
    rr = realization._segment_box_distance_with_err(p0r, p1r, box_r)[0]
    assert worker_mod._capsule_box_contact_depth(
        p0r, p1r, rr, box_r, tol=1e-4
    ) == worker_mod._capsule_box_contact_depth_from_fractions(
        tuple(Fraction(v) for v in p0r),
        tuple(Fraction(v) for v in p1r),
        Fraction(rr),
        box_r,
        1e-4,
    )

    cap_exact_calls = 0
    orig_cap_exact = worker_mod._capsule_box_contact_depth_from_fractions

    def _spy_cap_exact(*args, **kwargs):
        nonlocal cap_exact_calls
        cap_exact_calls += 1
        return orig_cap_exact(*args, **kwargs)

    monkeypatch.setattr(
        worker_mod, "_capsule_box_contact_depth_from_fractions", _spy_cap_exact
    )
    assert (
        worker_mod._capsule_box_contact_depth(
            (0.0, 0.0, 1.0 + 5e-7),
            (0.0, 0.0, 1.0 + 5e-7),
            1.0,
            {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 0.0), "quat": ident},
            tol=1e-6,
        )
        == 0.0
    )
    assert cap_exact_calls == 0

    # 3. Even subnormal OBB, cylinder, and axis-aligned point-box escalate to exact.
    sub = 2e-320
    q_rot = (math.cos(math.pi / 8.0), 0.0, 0.0, math.sin(math.pi / 8.0))
    obb_exact_calls = 0
    cyl_exact_calls = 0
    orig_obb_exact = worker_mod._obb_box_contact_depth_exact
    orig_cyl_exact = worker_mod._cylinder_box_contact_depth_exact

    def _spy_obb_exact(*args, **kwargs):
        nonlocal obb_exact_calls
        obb_exact_calls += 1
        return orig_obb_exact(*args, **kwargs)

    def _spy_cyl_exact(*args, **kwargs):
        nonlocal cyl_exact_calls
        cyl_exact_calls += 1
        return orig_cyl_exact(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "_obb_box_contact_depth_exact", _spy_obb_exact)
    monkeypatch.setattr(worker_mod, "_cylinder_box_contact_depth_exact", _spy_cyl_exact)
    b_sub = {
        "centre": (2.414 * sub, 0.0, 0.0),
        "size": (2.0 * sub, 2.0 * sub, 2.0 * sub),
        "quat": q_rot,
    }
    assert worker_mod._obb_box_contact_depth(
        (0.0, 0.0, 0.0), (sub, sub, sub), ident, b_sub, tol=0.0
    ) == orig_obb_exact(
        (0.0, 0.0, 0.0),
        (sub, sub, sub),
        ident,
        b_sub["centre"],
        b_sub["size"],
        q_rot,
        0.0,
    )
    b_sub2 = {
        "centre": (2.4 * sub, 0.0, 0.0),
        "size": (2.0 * sub, 2.0 * sub, 2.0 * sub),
        "quat": q_rot,
    }
    assert worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), sub, sub, ident, b_sub2, tol=0.0
    ) == orig_cyl_exact(
        (0.0, 0.0, 0.0), sub, sub, ident, b_sub2["centre"], b_sub2["size"], q_rot, 0.0
    )
    assert (obb_exact_calls, cyl_exact_calls) == (1, 1)

    pt_exact_calls = 0
    orig_pt_exact = realization._point_box_signed_distance_exact

    def _spy_pt_exact(*args, **kwargs):
        nonlocal pt_exact_calls
        pt_exact_calls += 1
        return orig_pt_exact(*args, **kwargs)

    monkeypatch.setattr(realization, "_point_box_signed_distance_exact", _spy_pt_exact)
    realization.point_box_signed_distance(
        (0.0, 0.0, 0.0),
        {
            "centre": (0.0, 0.0, 0.0),
            "size": (2.0 * sub, 2.0 * sub, 2.0 * sub),
            "quat": ident,
        },
    )
    assert pt_exact_calls == 1

    # 4. _segment_box_distance_with_err exact/fast error bounds and sub-subnormal underflow.
    p0_e = (157.46450165307266, 1.0000042794403066, 51591.838688475844)
    p1_e = (1.000004375255686, 1.0457038576308186, -11.48807068301575)
    box_e = {"centre": (0.0, 0.0, 0.0), "size": (2.0, 2.0, 2.0)}
    d_e, err_e = realization._segment_box_distance_with_err(p0_e, p1_e, box_e)
    ex_e = realization._segment_box_excess_fraction(
        tuple(Fraction(v) for v in p0_e),
        tuple(Fraction(v) for v in p1_e),
        box_e["centre"],
        box_e["size"],
        ident,
    )
    dsq_e = sum(x * x for x in ex_e)
    true_e = (Decimal(dsq_e.numerator) / Decimal(dsq_e.denominator)).sqrt()
    assert abs(Decimal(d_e) - true_e) <= Decimal(err_e)

    off_f = 900000.0
    cv_f = -1.49 * math.ulp(off_f)
    sz_f = 2.0 * (off_f - 10.0)
    p_f = (off_f, off_f, off_f)
    box_f = {"centre": (cv_f, cv_f, cv_f), "size": (sz_f, sz_f, sz_f), "quat": ident}
    d_f, err_f = realization._segment_box_distance_with_err(p_f, p_f, box_f)
    ex_f = realization._segment_box_excess_fraction(
        tuple(Fraction(v) for v in p_f),
        tuple(Fraction(v) for v in p_f),
        box_f["centre"],
        box_f["size"],
        ident,
    )
    dsq_f = sum(x * x for x in ex_f)
    true_f = (Decimal(dsq_f.numerator) / Decimal(dsq_f.denominator)).sqrt()
    assert abs(Decimal(d_f) - true_f) <= Decimal(err_f)

    tiny = math.nextafter(0.0, 1.0)
    b_u = {
        "centre": (0.0, 0.0, 0.0),
        "size": (2e-25, 2.0, 0.0),
        "quat": (1.0, 0.0, 1e-300, 0.0),
    }
    assert realization._segment_box_distance_with_err(
        (1e-25, 0.0, 0.0), (1e-25, 0.0, 0.0), b_u
    ) == (0.0, tiny)
    assert realization.point_box_signed_distance((1e-25, 0.0, 0.0), b_u) == 0.0
    b_i = {
        "centre": (0.0, 0.0, 0.0),
        "size": (2e-25, 2.0, 2.0),
        "quat": (1.0, 0.0, 1e-200, 0.0),
    }
    assert realization.point_box_signed_distance((1e-25, 0.0, 0.0), b_i) == 0.0

    for i in range(200):
        scale = 10.0 ** rng.uniform(-3.0, 5.0)
        c = tuple(rng.uniform(-scale, scale) for _ in range(3))
        s = tuple(rng.uniform(0.0, 2.0 * scale) for _ in range(3))
        q = ident if i % 3 == 0 else tuple(rng.uniform(-1.0, 1.0) for _ in range(4))
        sp0 = tuple(rng.uniform(-2.0 * scale, 2.0 * scale) for _ in range(3))
        sp1 = (
            sp0
            if i % 4 == 0
            else tuple(rng.uniform(-2.0 * scale, 2.0 * scale) for _ in range(3))
        )
        d, err = realization._segment_box_distance_with_err(
            sp0, sp1, {"centre": c, "size": s, "quat": q}
        )
        ex = realization._segment_box_excess_fraction(
            tuple(Fraction(v) for v in sp0),
            tuple(Fraction(v) for v in sp1),
            c,
            s,
            q,
        )
        dsq = sum(x * x for x in ex)
        true_d = (Decimal(dsq.numerator) / Decimal(dsq.denominator)).sqrt()
        assert abs(Decimal(d) - true_d) <= Decimal(err)


def test_world_worker_validates_inputs_and_reset_drive_guards(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    """_world_worker validates stride/axis/speed/target pre-launch and hardens reset_main."""
    import importlib
    import types

    fixture_calls = 0
    callbacks: dict[str, object] = {}
    velocities: dict[str, list[float]] = {}
    read_queue: list[dict | None] = []
    drive_poses: list[tuple[float, float, float] | None] = []
    drive_idx = 0

    class _Vec:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Pose:
        def __init__(self, xyz):
            self._xyz = xyz

        def pos(self):
            return _Vec(*self._xyz)

    class _Link:
        def __init__(self, _name):
            pass

        def enable_bounding_box_checks(self, _ecm, _flag):
            pass

        def enable_velocity_checks(self, _ecm, _flag):
            pass

        def world_pose(self, _ecm):
            nonlocal drive_idx
            if not drive_poses:
                return _Pose((0.0, 0.0, 0.1))
            val = drive_poses[min(drive_idx, len(drive_poses) - 1)]
            drive_idx += 1
            return None if val is None else _Pose(val)

        def world_linear_velocity(self, _ecm):
            return _Vec(0.0, 0.0, 0.0)

    class _Joint:
        def __init__(self, name):
            self._name = name

        def set_velocity(self, _ecm, value):
            velocities[self._name] = list(value)

    class _Model:
        def __init__(self, name):
            self._name = name

        def link_by_name(self, _ecm, name):
            return name

        def joint_by_name(self, _ecm, name):
            return name

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, name):
            return name

    class _Server:
        def run(self, _blocking, steps, _paused):
            class _Info:
                def __init__(self, iterations):
                    self.iterations = iterations

            for idx in range(1, steps + 1):
                if "pre" in callbacks:
                    callbacks["pre"](_Info(idx), None)
                if "post" in callbacks:
                    callbacks["post"](_Info(idx), None)

    class _Fixture:
        def __init__(self, _sdf):
            nonlocal fixture_calls
            fixture_calls += 1

        def on_pre_update(self, cb):
            callbacks["pre"] = cb

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _Server()

    class _Node:
        def subscribe(self, _msg_type, _topic, _cb):
            return True

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = _Joint
    gz_sim.Link = _Link
    gz_sim.Model = _Model
    gz_sim.TestFixture = _Fixture
    gz_sim.World = _World
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _Node
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    sdf_path = tmp_path / "world.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")
    prev_worker = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._world_worker")

        # 1. main() rejects invalid stride, axis, speed, and target before TestFixture.
        base_scenario = {
            "models": [],
            "markers": [],
            "dt": 0.01,
            "run": {"settle": 0.0, "seconds": 0.1, "axis": "x", "speed": 0.25},
        }
        for bad_stride in (0, -1, True, False, 1.5, "2", None):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "_world_worker",
                    str(sdf_path),
                    json.dumps({**base_scenario, "stride": bad_stride}),
                ],
            )
            with pytest.raises(ValueError, match="stride"):
                worker.main()
        for bad_axis in ("z", 1, ["x"], "", 0, False, [], {}):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "_world_worker",
                    str(sdf_path),
                    json.dumps(
                        {
                            **base_scenario,
                            "run": {**base_scenario["run"], "axis": bad_axis},
                        }
                    ),
                ],
            )
            with pytest.raises(ValueError, match="unsupported probe run axis"):
                worker.main()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_world_worker",
                str(sdf_path),
                json.dumps({"models": [], "markers": [], "stride": 0}),
            ],
        )
        with pytest.raises(ValueError, match="stride"):
            worker.main()
        for bad_speed in (
            None,
            True,
            False,
            math.nan,
            math.inf,
            -math.inf,
            10**400,
            "0.25",
        ):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "_world_worker",
                    str(sdf_path),
                    json.dumps(
                        {
                            **base_scenario,
                            "run": {**base_scenario["run"], "speed": bad_speed},
                        }
                    ),
                ],
            )
            if isinstance(bad_speed, float) and not math.isfinite(bad_speed):
                with pytest.raises(SystemExit, match="invalid scenario JSON"):
                    worker.main()
            else:
                with pytest.raises(ValueError, match="probe run speed"):
                    worker.main()
        for bad_target in (True, False, math.nan, math.inf, -math.inf, 10**400, "1.0"):
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "_world_worker",
                    str(sdf_path),
                    json.dumps(
                        {
                            **base_scenario,
                            "run": {**base_scenario["run"], "target": bad_target},
                        }
                    ),
                ],
            )
            if isinstance(bad_target, float) and not math.isfinite(bad_target):
                with pytest.raises(SystemExit, match="invalid scenario JSON"):
                    worker.main()
            else:
                with pytest.raises(ValueError, match="probe run target"):
                    worker.main()
        assert fixture_calls == 0

        # Valid extreme finite targets clamp cleanly to +/-abs(speed); target=0.0 != None.
        for pose_x, target_val, expected_vx in (
            (-1e308, 1e308, 0.25),
            (1e308, -1e308, -0.25),
            (1.0, 0.0, -0.25),
            (1.0, None, 0.25),
        ):
            velocities.clear()
            callbacks.clear()
            drive_poses[:] = [(pose_x, 0.0, 0.1)]
            drive_idx = 0
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "_world_worker",
                    str(sdf_path),
                    json.dumps(
                        {
                            **base_scenario,
                            "stride": 10,
                            "run": {
                                **base_scenario["run"],
                                "speed": 0.25,
                                "target": target_val,
                            },
                        }
                    ),
                ],
            )
            worker.main()
            capsys.readouterr()
            assert velocities["probe-x"] == [expected_vx]
            assert velocities["probe-y"] == [0.0]

        # 2. reset_main() rejects invalid drive speed before TestFixture.
        before_calls = fixture_calls
        for bad_speed in (
            None,
            True,
            False,
            math.nan,
            math.inf,
            -math.inf,
            10**400,
            "0.1",
        ):
            with pytest.raises(ValueError, match="reset drive speed"):
                worker.reset_main(
                    sdf_path,
                    {
                        "models": [],
                        "markers": [],
                        "dt": 0.01,
                        "reset": {"seconds": 0.02, "speed": bad_speed},
                    },
                )
        assert fixture_calls == before_calls

        # 3. reset_main() guards missing before/probe, non-finite coords, and None poses.
        def _fake_read_back(*_args, **_kwargs):
            return read_queue.pop(0) if read_queue else None

        monkeypatch.setattr(worker, "read_back", _fake_read_back)

        def _run_reset(
            read_items: list[dict | None],
            poses: list[tuple[float, float, float] | None],
            seconds: float = 0.02,
        ) -> dict:
            nonlocal drive_idx
            callbacks.clear()
            velocities.clear()
            read_queue[:] = list(read_items)
            drive_poses[:] = list(poses)
            drive_idx = 0
            worker.reset_main(
                sdf_path,
                {
                    "models": [],
                    "markers": [],
                    "dt": 0.01,
                    "reset": {"seconds": seconds, "speed": 0.25},
                },
            )
            return json.loads(capsys.readouterr().out)

        with pytest.raises(RuntimeError, match="loaded world readback failed"):
            _run_reset([None], [])
        with pytest.raises(RuntimeError, match="no probe pose"):
            _run_reset([{"boxes": {}}], [])
        for bad_probe in (
            [math.nan, 0.0, 0.1],
            [0.0, math.nan, 0.1],
            [0.0, 0.0, math.inf],
        ):
            with pytest.raises(RuntimeError, match="non-finite probe state"):
                _run_reset([{"boxes": {}, "probe": bad_probe}], [])
        with pytest.raises(RuntimeError, match="probe pose unavailable"):
            _run_reset([{"boxes": {}, "probe": [0.0, 0.0, 0.1]}], [None, None])
        with pytest.raises(RuntimeError, match="non-finite probe state"):
            _run_reset(
                [{"boxes": {}, "probe": [0.0, 0.0, 0.1]}], [(math.inf, 0.0, 0.1)]
            )
        with pytest.raises(RuntimeError, match="non-finite probe state"):
            _run_reset(
                [{"boxes": {}, "probe": [-1e308, 0.0, 0.1]}], [(1e308, 0.0, 0.1)]
            )

        # Transient None on step 1 or step 2 preserves finite driven_x; readback-only returns 0.0.
        out = _run_reset(
            [{"boxes": {}, "probe": [1.0, 0.0, 0.1]}],
            [None, (1.25, 0.0, 0.1)],
            seconds=0.02,
        )
        assert out["moved_x"] == pytest.approx(0.25)
        out_trail = _run_reset(
            [{"boxes": {}, "probe": [1.0, 0.0, 0.1]}],
            [(1.5, 0.0, 0.1), None],
            seconds=0.02,
        )
        assert out_trail["moved_x"] == pytest.approx(0.5)
        out_zero = _run_reset(
            [{"boxes": {}, "probe": [1.0, 0.0, 0.1]}], [], seconds=0.0
        )
        assert out_zero["moved_x"] == 0.0
        assert velocities["probe-x"] == [0.0]
        assert velocities["probe-y"] == [0.0]
    finally:
        if prev_worker is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev_worker


def test_contact_validation_sphere_precision_and_subnormal_capsule(monkeypatch) -> None:
    """Reject bad vectors, tighten sphere precision, and escalate (0.0, tiny)."""
    from collections import UserString
    from fractions import Fraction

    from livingproof_sim_gazebo import _robot_worker as worker_mod
    from livingproof_sim_gazebo import simulator as sim_mod

    ident = (1.0, 0.0, 0.0, 0.0)
    unit_box = {"centre": [0.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0], "quat": ident}

    # 1. _safe_vec rejects strings, bytes, ranges, bool elements, and wrong lengths
    #    while preserving _safe_float's numeric-string scalar contract (lines 4678-4685).
    assert realization._safe_float(True) is None
    assert realization._safe_float(1) == 1.0
    assert realization._safe_float("1.0") == 1.0

    for bad_vec3 in (
        "123",
        UserString("123"),
        b"123",
        bytearray(b"123"),
        memoryview(b"123"),
        range(3),
    ):
        assert realization._safe_vec(bad_vec3, 3) is None
        assert math.isnan(realization.point_box_signed_distance(bad_vec3, unit_box))
        assert math.isnan(realization.point_box_distance(bad_vec3, unit_box))
        assert math.isnan(
            realization.segment_box_distance(bad_vec3, (0, 0, 0), unit_box)
        )
        assert realization.ray_box_distance(bad_vec3, (1, 0, 0), unit_box) is None
        assert (
            worker_mod._obb_box_contact_depth(
                bad_vec3, (0.5, 0.5, 0.5), ident, unit_box
            )
            is None
        )
        assert (
            worker_mod._cylinder_box_contact_depth(bad_vec3, 0.5, 0.5, ident, unit_box)
            is None
        )
        assert (
            worker_mod._capsule_box_contact_depth(bad_vec3, (0, 0, 0), 0.5, unit_box)
            is None
        )
        hit, d_probe = sim_mod._point_box_within_probe_tol(
            bad_vec3, unit_box, 0.1, 1e-6
        )
        assert hit is False and math.isnan(d_probe)

    for bad_vec3 in ([1, 2], [1, 2, 3, 4], [True, 0, 0], ["bad", 0, 0]):
        assert realization._safe_vec(bad_vec3, 3) is None
        assert math.isnan(realization.point_box_signed_distance(bad_vec3, unit_box))

    for bad_quat in ("1000", [1, 0, 0], [True, 0, 0, 0], ["bad", 0, 0, 0]):
        assert realization._safe_vec(bad_quat, 4) is None
        q_box = {**unit_box, "quat": bad_quat}
        assert math.isnan(realization.point_box_signed_distance((0, 0, 0), q_box))
        assert math.isnan(realization.segment_box_distance((0, 0, 0), (0, 0, 0), q_box))
        assert realization.ray_box_distance((0, 0, 0), (1, 0, 0), q_box) is None
        assert worker_mod._box_fractions(q_box) is None
        assert (
            worker_mod._ray_box_distance_exact_from_fractions(
                (Fraction(0), Fraction(0), Fraction(0)),
                (Fraction(1), Fraction(0), Fraction(0)),
                q_box,
            )
            is None
        )

    # 2. Sphere relative precision just above depth_guard matches exact Fraction depth.
    q = (math.cos(0.3), 0.0, 0.0, math.sin(0.3))
    off = realization._quat_rotate(q, (500.0, 0.0, 0.0))
    col_s = {
        "name": "s",
        "link": "body",
        "shape": "sphere",
        "params": {"radius": 1.0},
        "local_pos": [500.0, 0.0, 0.0],
        "local_quat": [1.0, 0.0, 0.0, 0.0],
    }
    ls_s = {"body": {"pos": [0.0, 0.0, 0.0], "quat": list(q)}}
    geom_s = [
        {
            "name": "wall",
            "type": "box",
            "role": "wall",
            "centre": [off[0] + 1.5 - 4e-11, off[1], off[2]],
            "size": [1.0, 10.0, 10.0],
        }
    ]
    got_s = worker_mod.compute_collider_contacts([col_s], ls_s, geom_s)
    off_f = worker_mod._frame_off_exact(q, (500.0, 0.0, 0.0))
    cen_f = worker_mod._frame_pos_exact((0.0, 0.0, 0.0), off_f)
    exp_s = worker_mod._sphere_box_contact_depth_from_fractions(
        cen_f, Fraction(1.0), geom_s[0], 1e-6
    )
    assert len(got_s) == 1 and got_s[0]["depth"] == exp_s

    # 3. Rotationally invariant sphere ignores non-finite col_lquat_raw without crashing
    #    or suppressing exact fallback.
    col_nanq = {**col_s, "local_quat": [math.nan, 0.0, 0.0, 0.0]}
    got_nanq = worker_mod.compute_collider_contacts([col_nanq], ls_s, geom_s)
    assert got_nanq == got_s

    # Force needs_exact=True via large local_pos with NaN col_lquat_raw.
    col_nanq_exact = {
        **col_s,
        "local_pos": [1e6, 0.0, 0.0],
        "local_quat": [math.nan, 0.0, 0.0, 0.0],
    }
    off_big = realization._quat_rotate(q, (1e6, 0.0, 0.0))
    geom_big = [
        {
            "name": "wall",
            "type": "box",
            "role": "wall",
            "centre": [off_big[0] + 0.5, off_big[1], off_big[2]],
            "size": [2.0, 2.0, 2.0],
        }
    ]
    got_big_nanq = worker_mod.compute_collider_contacts(
        [col_nanq_exact], ls_s, geom_big
    )
    got_big_ok = worker_mod.compute_collider_contacts(
        [{**col_nanq_exact, "local_quat": [1.0, 0.0, 0.0, 0.0]}], ls_s, geom_big
    )
    assert got_big_nanq == got_big_ok and len(got_big_ok) == 1

    # 4. _capsule_box_contact_depth escalates (0.0, tiny) to exact instead of core SAT.
    tiny = math.nextafter(0.0, 1.0)
    monkeypatch.setattr(
        worker_mod, "_segment_box_distance_with_err", lambda *_a, **_k: (0.0, tiny)
    )
    exact_calls = 0
    orig_cap_exact = worker_mod._capsule_box_contact_depth_from_fractions

    def _spy_cap_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_cap_exact(*args, **kwargs)

    monkeypatch.setattr(
        worker_mod, "_capsule_box_contact_depth_from_fractions", _spy_cap_exact
    )
    res_tiny = worker_mod._capsule_box_contact_depth(
        (0.5, 0.0, 0.0), (0.6, 0.0, 0.0), 0.1, unit_box
    )
    assert exact_calls == 1 and res_tiny == 0.1
    res_out = worker_mod._capsule_box_contact_depth(
        (0.5 + 1e-10, 0.0, 0.0), (0.6, 0.0, 0.0), 0.0, unit_box, tol=0.0
    )
    assert exact_calls == 2 and res_out is None

    # 5. Additive error bounds in _segment_box_distance_with_err enclose exact distance
    #    on a non-intersecting rotated fast-path segment.
    seg_exact_calls = 0
    orig_seg_exact = realization._segment_box_distance_exact

    def _spy_seg_exact(*args, **kwargs):
        nonlocal seg_exact_calls
        seg_exact_calls += 1
        return orig_seg_exact(*args, **kwargs)

    monkeypatch.setattr(realization, "_segment_box_distance_exact", _spy_seg_exact)
    q_seg = (math.cos(0.35), 0.1, -0.2, math.sin(0.35))
    box_seg = {
        "centre": [1000.0, 0.0, 0.0],
        "size": [2.0, 2.0, 2.0],
        "quat": q_seg,
    }
    p0_seg = (1005.0, 2.0, 1.0)
    p1_seg = (1005.0, -2.0, -1.0)
    d_seg, err_seg = realization._segment_box_distance_with_err(p0_seg, p1_seg, box_seg)
    assert seg_exact_calls == 0 and d_seg > 0.0 and err_seg > 0.0
    d_seg_ex = orig_seg_exact(p0_seg, p1_seg, box_seg["centre"], box_seg["size"], q_seg)
    assert abs(d_seg - d_seg_ex) <= err_seg


def test_unsupported_huge_int_boxes_reached_exact_and_thin_ramp_underside(
    monkeypatch,
) -> None:
    """Guard Unsupported formatting, boxes_reached exactness, and ramp undersides."""
    from collections import UserString
    from fractions import Fraction

    # 1. Unsupported formats non-str world/version without str() digit limits.
    doc, _ = _load_fixture("released/hallway-open/0.3.0/world.json")
    ext = realization.default_realization(doc["id"], doc["content_version"])
    for field in ("id", "content_version", "format", "units"):
        bad = copy.deepcopy(doc)
        bad[field] = 10**5000
        with pytest.raises(realization.Unsupported, match="<int with 16610 bits>"):
            realization.supported(bad, ext)

    class EvilStr(str):
        def __str__(self) -> str:
            raise AssertionError("custom __str__ must not run")

    class EvilInt(int):
        def __repr__(self) -> str:
            raise ValueError("repr overflow")

    err = realization.Unsupported(EvilStr("w"), EvilInt(42), "bad feature")
    assert str(err) == "UNSUPPORTED: 'w' <int with 6 bits>: bad feature"
    assert str(realization.Unsupported(None, "1.0.0", "feat")) == (
        "UNSUPPORTED: None 1.0.0: feat"
    )
    assert str(realization.Unsupported("w", "1.0.0", "feat")) == (
        "UNSUPPORTED: w 1.0.0: feat"
    )

    # 2. boxes_reached escalates near boundaries, subnormals, and overflow.
    exact_calls = 0
    orig_exact = realization._aabb_within_tol_exact

    def _spy_exact(*args, **kwargs):
        nonlocal exact_calls
        exact_calls += 1
        return orig_exact(*args, **kwargs)

    monkeypatch.setattr(realization, "_aabb_within_tol_exact", _spy_exact)

    obs = {"obs": {"min": [1.0, -1.0, 0.0], "max": [2.0, 1.0, 1.0]}}
    assert realization.boxes_reached(
        [{"x": -0.1, "y": 0.0, "z": 0.5}], obs, 1.0, 0.1
    ) == ["obs"]
    assert exact_calls == 1
    assert (
        realization.boxes_reached(
            [{"x": math.nextafter(-0.1, -math.inf), "y": 0.0, "z": 0.5}],
            obs,
            1.0,
            0.1,
        )
        == []
    )
    assert exact_calls == 2

    # Well-separated query stays on the float fast path.
    assert (
        realization.boxes_reached([{"x": -10.0, "y": 0.0, "z": 0.5}], obs, 0.1, 0.01)
        == []
    )
    assert exact_calls == 2

    # Subnormal, subtraction overflow, hypot overflow, and opposite-sign margin.
    sub_boxes = {"sub": {"min": [2e-320, 0.0, 0.0], "max": [3e-320, 1e-320, 1e-320]}}
    assert realization.boxes_reached(
        [{"x": 0.0, "y": 0.0, "z": 0.0}], sub_boxes, 1e-320, 1e-320
    ) == ["sub"]
    assert exact_calls == 3

    huge_boxes = {"huge": {"min": [1e308, 0.0, 0.0], "max": [1e308, 1.0, 1.0]}}
    assert realization.boxes_reached(
        [{"x": -1e308, "y": 0.0, "z": 0.0}], huge_boxes, 1e308, 1e308
    ) == ["huge"]
    assert exact_calls == 4
    assert (
        realization.boxes_reached(
            [{"x": -1e308, "y": 0.0, "z": 0.0}], huge_boxes, 0.1, 0.01
        )
        == []
    )
    assert exact_calls == 5

    diag_huge = {
        "diag": {"min": [1.5e308, 1.5e308, 0.0], "max": [1.5e308, 1.5e308, 0.0]}
    }
    assert (
        realization.boxes_reached(
            [{"x": 0.0, "y": 0.0, "z": 0.0}], diag_huge, 1.5e308, 0.0
        )
        == []
    )
    assert exact_calls == 6
    assert (
        realization.boxes_reached([{"x": 0.0, "y": 0.0, "z": 0.0}], obs, -1e308, 1e308)
        == []
    )
    assert exact_calls == 7
    assert realization.boxes_reached(
        [{"x": 1.0, "y": 0.0, "z": 0.5}], obs, 0.5, -0.5
    ) == ["obs"]
    assert exact_calls == 8
    assert (
        realization.boxes_reached([{"x": 0.5, "y": 0.0, "z": 0.5}], obs, 1.0, -0.6)
        == []
    )
    assert (
        realization.boxes_reached([{"x": 0.5, "y": 0.0, "z": 0.5}], obs, -1.0, 0.5)
        == []
    )

    # Sorted multi-hit output and skip behavior.
    multi = {
        "floor": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 0.0]},
        "zeta": {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]},
        "alpha": {"min": [-1.0, 0.0, 0.0], "max": [0.0, 1.0, 1.0]},
    }
    assert realization.boxes_reached(
        [{"x": 0.0, "y": 0.5, "z": 0.5}], multi, 0.1, 0.0
    ) == ["alpha", "zeta"]

    # Invalid inputs are ignored safely instead of crashing or matching.
    assert (
        realization.boxes_reached([{"x": 1.0, "y": 0.0, "z": 0.5}], obs, True, 0.1)
        == []
    )
    assert (
        realization.boxes_reached([{"x": 1.0, "y": 0.0, "z": 0.5}], obs, 0.1, math.nan)
        == []
    )
    assert (
        realization.boxes_reached([{"x": 1.0, "y": 0.0, "z": 0.5}], obs, math.inf, 0.1)
        == []
    )
    assert (
        realization.boxes_reached([{"x": 1.0, "y": 0.0, "z": 0.5}], obs, 0.1, 10**400)
        == []
    )
    bad_boxes = {
        "inv": {"min": [2.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]},
        "str": {"min": "123", "max": "456"},
        "bytes": {"min": b"123", "max": b"456"},
        "range": {"min": range(3), "max": range(3)},
        "ustr": {"min": UserString("123"), "max": UserString("456")},
        "nan": {"min": [math.nan, 0.0, 0.0], "max": [1.0, 1.0, 1.0]},
    }
    assert (
        realization.boxes_reached(
            [
                {"x": True, "y": 0.0, "z": 0.0},
                {"x": -math.inf, "y": 0.0, "z": 0.0},
                {"x": 10**400, "y": 0.0, "z": 0.0},
                {"x": 1.5, "y": 0.5, "z": 0.5},
            ],
            bad_boxes,
            1.0,
            1.0,
        )
        == []
    )

    # 3. _surface_normal_at rejects undersides and midplanes of thin pitched ramps.
    for axis, thickness, pitch_deg in (
        ("x", 0.0005, 10.0),
        ("y", 0.0004, -15.0),
        ("x", 0.001999, 45.0),
        ("y", 0.002, -45.0),
        ("x", 0.0021, 45.0),
    ):
        ramp = {
            "name": f"thin-{axis}-{thickness}",
            "type": "box",
            "role": "ramp",
            "centre": [0.0, 0.0, 0.5],
            "size": [2.0, 1.0, thickness],
            "axis": axis,
            "pitch_deg": pitch_deg,
        }
        _, _, quat = realization.pitched_ramp_box(ramp)
        expected_top = realization._quat_rotate(quat, (0.0, 0.0, 1.0))
        hz = 0.5 * thickness
        under = [
            ramp["centre"][i] + realization._quat_rotate(quat, (0.0, 0.0, -hz))[i]
            for i in range(3)
        ]
        mid = list(ramp["centre"])
        top = [
            ramp["centre"][i] + realization._quat_rotate(quat, (0.0, 0.0, hz))[i]
            for i in range(3)
        ]
        assert realization._surface_normal_at(under, [ramp], 0.1) == (0.0, 0.0, 1.0)
        assert realization._surface_normal_at(mid, [ramp], 0.1) == (0.0, 0.0, 1.0)
        assert realization._surface_normal_at(top, [ramp], 0.1) == pytest.approx(
            expected_top, abs=1e-12
        )
        world_under = {
            "id": "thin-ramp-world",
            "geometry": [ramp],
            "places": [
                {
                    "name": "spawn-centre",
                    "type": "pose",
                    "position": under,
                    "yaw_deg": 0.0,
                }
            ],
        }
        assert realization.probe_start(world_under, ext) == pytest.approx(
            [under[0], under[1], under[2] + ext["probe"]["radius"]], abs=1e-12
        )

    # Exact rational sign check rejects an off-centre point with negative local z.
    ramp_45 = {
        "name": "ultra-thin",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.5],
        "size": [2.0, 1.0, 1e-16],
        "axis": "x",
        "pitch_deg": -45.0,
    }
    _, _, q45 = realization.pitched_ramp_box(ramp_45)
    off_pt = [
        ramp_45["centre"][i] + realization._quat_rotate(q45, (-0.9, 0.0, -5e-17))[i]
        for i in range(3)
    ]
    assert realization._local_z_is_positive(
        off_pt,
        ramp_45["centre"],
        q45,
        realization._quat_rotate(
            realization._quat_conj(q45),
            tuple(off_pt[i] - ramp_45["centre"][i] for i in range(3)),
        ),
    ) is (
        realization._quat_rotate_rational(
            tuple(Fraction(v) for v in realization._quat_conj(q45)),
            tuple(
                Fraction(off_pt[i]) - Fraction(ramp_45["centre"][i]) for i in range(3)
            ),
        )[2]
        > 0
    )
    assert realization._surface_normal_at([math.nan, 0.0, 0.0], [ramp_45], 0.1) == (
        0.0,
        0.0,
        1.0,
    )
    assert realization._surface_normal_at([math.inf, 0.0, 0.0], [ramp_45], 0.1) == (
        0.0,
        0.0,
        1.0,
    )


def test_collider_guards_ray_box_and_safe_repr():
    """Sphere omitted local_quat, box UserString size, ray-box reuse, and safe repr."""
    from collections import UserString
    from fractions import Fraction

    from livingproof_sim_gazebo import _robot_worker

    floor = [
        {
            "name": "floor",
            "role": "floor",
            "type": "box",
            "centre": [0.0, 0.0, -0.5],
            "size": [10.0, 10.0, 1.0],
        }
    ]
    st = {"pos": [0.0, 0.0, 0.1], "quat": [1.0, 0.0, 0.0, 0.0]}

    # 1. Sphere collider omitting local_quat or carrying NaN local_quat stays valid.
    sphere_omitted = {
        "name": "s_omitted",
        "link": "base",
        "shape": "sphere",
        "local_pos": [0.0, 0.0, 0.0],
        "params": {"radius": 0.5},
    }
    assert _robot_worker.compute_collider_contacts(
        [sphere_omitted], {"base": st}, floor
    ) == [{"geom_a": "floor", "geom_b": "s_omitted", "depth": pytest.approx(0.4)}]
    sphere_nan_quat = {
        **sphere_omitted,
        "name": "s_nan_q",
        "local_quat": [math.nan, 0.0, 0.0, 0.0],
    }
    assert _robot_worker.compute_collider_contacts(
        [sphere_nan_quat], {"base": st}, floor
    ) == [{"geom_a": "floor", "geom_b": "s_nan_q", "depth": pytest.approx(0.4)}]

    # 2. Box collider rejects UserString size via _safe_vec.
    box_user_string = {
        "name": "b_user_str",
        "link": "base",
        "shape": "box",
        "local_pos": [0.0, 0.0, 0.0],
        "local_quat": [1.0, 0.0, 0.0, 0.0],
        "params": {"size": UserString("123")},
    }
    assert (
        _robot_worker.compute_collider_contacts([box_user_string], {"base": st}, floor)
        == []
    )
    box_ok = {
        **box_user_string,
        "name": "b_ok",
        "params": {"size": [0.4, 0.4, 0.4]},
    }
    assert _robot_worker.compute_collider_contacts([box_ok], {"base": st}, floor) == [
        {"geom_a": "b_ok", "geom_b": "floor", "depth": pytest.approx(0.1)}
    ]

    # 3. _ray_box_distance_exact_from_fractions delegates to _box_fractions.
    zero_quat_box = {
        "centre": [0.0, 0.0, 0.0],
        "size": [2.0, 2.0, 2.0],
        "quat": [0.0, 0.0, 0.0, 0.0],
    }
    assert _robot_worker._ray_box_distance_exact_from_fractions(
        (Fraction(-3), Fraction(0), Fraction(0)),
        (Fraction(1), Fraction(0), Fraction(0)),
        zero_quat_box,
    ) == Fraction(2)
    assert (
        _robot_worker._ray_box_distance_exact_from_fractions(
            (Fraction(-3), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(0), Fraction(0)),
            {**zero_quat_box, "size": UserString("222")},
        )
        is None
    )
    assert (
        _robot_worker._ray_box_distance_exact_from_fractions(
            (Fraction(-3), Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(0), Fraction(0)),
            {**zero_quat_box, "size": [2.0, -1.0, 2.0]},
        )
        is None
    )

    # 4. Oversized ints in untrusted metadata raise SpecError / Unsupported, not ValueError.
    huge = 10**5000
    huge_label = f"<int with {huge.bit_length()} bits>"
    with pytest.raises(realization.SpecError, match="<int with "):
        realization._require_sha256(huge)  # type: ignore[arg-type]
    assert realization._safe_repr((huge, "x")) == f"({huge_label}, 'x')"
    assert realization._safe_repr((huge,)) == f"({huge_label},)"
    assert realization._safe_repr([huge, [huge]]) == f"[{huge_label}, [{huge_label}]]"
    cyclic: list = [huge]
    cyclic.append(cyclic)
    assert realization._safe_repr(cyclic) == f"[{huge_label}, [...]]"
    long_list = [huge, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert realization._safe_repr(long_list) == (
        f"[{huge_label}, 1, 2, 3, 4, 5, 6, 7, ... (10 items)]"
    )
    deep = [[[[[huge]]]]]
    assert realization._safe_repr(deep) == "[[[[<list>]]]]"

    class _TupleSub(tuple):
        pass

    class _ListSub(list):
        pass

    assert realization._safe_repr(_TupleSub((huge,))) == "<_TupleSub>"
    assert realization._safe_repr(_ListSub([huge])) == "<_ListSub>"

    shared = [huge]
    assert realization._safe_repr([shared, shared]) == (
        f"[[{huge_label}], [{huge_label}]]"
    )
    ind_list: list = [huge]
    ind_list.append((ind_list,))
    assert realization._safe_repr(ind_list) == f"[{huge_label}, ([...],)]"

    class _BadRepr:
        def __repr__(self):
            raise ValueError("boom")

    assert realization._safe_repr(_BadRepr()) == "<_BadRepr>"

    grow: list = [huge]

    class _Grow:
        def __repr__(self):
            grow.extend([1, 2, 3, 4, 5, 6, 7, 8])
            return "'g'"

    grow.append(_Grow())
    assert realization._safe_repr(grow) == f"[{huge_label}, 'g']"

    shrink: list = [huge]

    class _Shrink:
        def __repr__(self):
            shrink.clear()
            return "'s'"

    shrink.extend([_Shrink(), 1, 2, 3, 4, 5, 6, 7, 8])
    assert realization._safe_repr(shrink) == (
        f"[{huge_label}, 's', 1, 2, 3, 4, 5, 6, ... (10 items)]"
    )

    def _base_v04():
        return {
            "format": "livingproof-world/0.4",
            "id": "w",
            "content_version": "0.1.0",
            "units": "m",
            "dimensions": {"wall_height": 2.0},
            "geometry": [
                {
                    "name": "floor",
                    "type": "box",
                    "role": "floor",
                    "centre": [0.0, 0.0, -0.1],
                    "size": [10.0, 10.0, 0.2],
                }
            ],
            "places": [
                {
                    "name": "spawn",
                    "type": "pose",
                    "position": [0.0, 0.0, 0.0],
                    "yaw_deg": 0.0,
                }
            ],
            "traversals": [
                {
                    "name": "t",
                    "from": "spawn",
                    "start": "spawn",
                    "route": "r",
                    "finish": "spawn",
                }
            ],
        }

    ext_v04 = realization.default_realization(
        "w", "0.1.0", world_format="livingproof-world/0.4"
    )
    for bad_world in (
        {
            **_base_v04(),
            "geometry": [
                {
                    "name": "g",
                    "type": "box",
                    "role": huge,
                    "centre": [0.0, 0.0, -0.1],
                    "size": [1.0, 1.0, 0.2],
                }
            ],
        },
        {
            **_base_v04(),
            "geometry": [
                {
                    "name": "g",
                    "type": huge,
                    "role": "floor",
                    "centre": [0.0, 0.0, -0.1],
                    "size": [1.0, 1.0, 0.2],
                }
            ],
        },
        {
            **_base_v04(),
            "geometry": [
                {
                    "name": "g",
                    "type": huge,
                    "role": "ramp",
                    "centre": [0.0, 0.0, 0.5],
                    "size": [1.0, 1.0, 0.1],
                }
            ],
        },
        {
            **_base_v04(),
            "geometry": [
                {
                    "name": "g",
                    "type": "box",
                    "role": "ramp",
                    "centre": [0.0, 0.0, 0.5],
                    "size": [1.0, 1.0, 0.1],
                    "axis": huge,
                    "pitch_deg": 10.0,
                }
            ],
        },
        {
            **_base_v04(),
            "geometry": [
                {
                    "name": "g",
                    "type": "steps",
                    "role": "ramp",
                    "centre": [0.0, 0.0, 0.5],
                    "size": [1.0, 1.0, 1.0],
                    "axis": huge,
                    "steps": 2,
                    "uphill": "+",
                }
            ],
        },
        {
            **_base_v04(),
            "geometry": [
                {
                    "name": "g",
                    "type": "steps",
                    "role": "ramp",
                    "centre": [0.0, 0.0, 0.5],
                    "size": [1.0, 1.0, 1.0],
                    "axis": "x",
                    "steps": 2,
                    "uphill": huge,
                }
            ],
        },
        {
            **_base_v04(),
            "places": [{"name": "p", "type": huge}],
        },
    ):
        with pytest.raises(realization.Unsupported, match="<int with "):
            realization.supported(bad_world, ext_v04)

    bad_engine_world = _base_v04()
    bad_engine_world["places"].append(
        {
            "name": "start-line",
            "type": "segment",
            "points": [[0.0, -0.5, 0.0], [0.0, 0.5, 0.0]],
            "reference": [0.0, 0.0, 0.0],
        }
    )
    bad_engine_world["places"].append(
        {
            "name": "r",
            "type": "polyline",
            "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
        }
    )
    bad_engine_world["places"].append(
        {
            "name": "end",
            "type": "segment",
            "points": [[1.0, -0.5, 0.0], [1.0, 0.5, 0.0]],
            "reference": [1.0, 0.0, 0.0],
        }
    )
    bad_engine_world["traversals"][0]["from"] = "start-line"
    bad_engine_world["traversals"][0]["finish"] = "end"
    bad_engine_ext = {**ext_v04, "physics": {**ext_v04["physics"], "engine": huge}}
    with pytest.raises(realization.Unsupported, match="<int with "):
        realization.supported(bad_engine_world, bad_engine_ext)

    ext_v03 = realization.default_realization(
        "w", "0.1.0", world_format="livingproof-world/0.3"
    )
    for key in ("type", "role"):
        bad_v03 = {
            **bad_engine_world,
            "format": "livingproof-world/0.3",
            "geometry": [
                {
                    "name": "floor",
                    "type": huge if key == "type" else "box",
                    "role": huge if key == "role" else "floor",
                    "centre": [0.0, 0.0, -0.1],
                    "size": [10.0, 10.0, 0.2],
                }
            ],
        }
        del bad_v03["dimensions"]
        with pytest.raises(realization.Unsupported, match="<int with "):
            realization.supported(bad_v03, ext_v03)


def test_world_04_unknown_keys_probe_and_worker_guards(monkeypatch):
    """Guard unknown-key sorting/repr, to_sdf probe, probe_start, boxes_reached, and _world_worker."""
    import math
    import subprocess
    import types
    from collections import UserString
    from decimal import Decimal
    from fractions import Fraction

    huge = 10**5000

    def _base_v04():
        return {
            "format": "livingproof-world/0.4",
            "id": "w",
            "content_version": "0.1.0",
            "units": "m",
            "dimensions": {"wall_height": 2.0},
            "geometry": [
                {
                    "name": "floor",
                    "type": "box",
                    "role": "floor",
                    "centre": [0.0, 0.0, -0.1],
                    "size": [10.0, 10.0, 0.2],
                }
            ],
            "places": [
                {
                    "name": "spawn",
                    "type": "pose",
                    "position": [0.0, 0.0, 0.0],
                    "yaw_deg": 0.0,
                },
                {
                    "name": "end",
                    "type": "segment",
                    "points": [[1.0, -0.5, 0.0], [1.0, 0.5, 0.0]],
                    "reference": [1.0, 0.0, 0.0],
                },
                {
                    "name": "start-line",
                    "type": "segment",
                    "points": [[0.0, -0.5, 0.0], [0.0, 0.5, 0.0]],
                    "reference": [0.0, 0.0, 0.0],
                },
                {
                    "name": "r",
                    "type": "polyline",
                    "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                },
            ],
            "traversals": [
                {
                    "name": "t",
                    "from": "start-line",
                    "start": "spawn",
                    "route": "r",
                    "finish": "end",
                }
            ],
            "boundaries": {
                "vertices": [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0]],
                "edges": [
                    {"name": "e1", "kind": "wall"},
                    {"name": "e2", "kind": "wall"},
                    {"name": "e3", "kind": "wall"},
                ],
            },
        }

    ext_v04 = realization.default_realization(
        "w", "0.1.0", world_format="livingproof-world/0.4"
    )
    ext_v03 = realization.default_realization(
        "w", "0.1.0", world_format="livingproof-world/0.3"
    )

    # 1. supported() rejects non-dict world/extension cleanly.
    with pytest.raises(realization.Unsupported, match="world must be an object"):
        realization.supported(None, ext_v04)  # type: ignore[arg-type]
    with pytest.raises(realization.Unsupported, match="extension must be an object"):
        realization.supported(_base_v04(), None)  # type: ignore[arg-type]

    # 2. All 9 unknown-key validation sites handle huge ints and mixed key types.
    def _with_extra(d: dict, extras: dict) -> dict:
        return {**d, **extras}

    def _case_pairs(mutate):
        return (
            mutate({huge: 1}),
            mutate({1: 1, "extra": 1}),
        )

    def _v03_base():
        w = _base_v04()
        w["format"] = "livingproof-world/0.3"
        del w["dimensions"]
        return w

    cases = [
        *_case_pairs(lambda ex: (_with_extra(_base_v04(), ex), ext_v04)),
        *_case_pairs(
            lambda ex: (
                {
                    **_base_v04(),
                    "geometry": [_with_extra(_base_v04()["geometry"][0], ex)],
                },
                ext_v04,
            )
        ),
        *_case_pairs(
            lambda ex: (
                {
                    **_base_v04(),
                    "geometry": [
                        *_base_v04()["geometry"],
                        _with_extra(
                            {
                                "name": "ramp-1",
                                "role": "ramp",
                                "type": "box",
                                "centre": [0.0, 0.0, 0.2],
                                "size": [1.0, 1.0, 0.1],
                                "axis": "x",
                                "pitch_deg": 5.0,
                            },
                            ex,
                        ),
                    ],
                },
                ext_v04,
            )
        ),
        *_case_pairs(
            lambda ex: (
                {
                    **_base_v04(),
                    "geometry": [
                        *_base_v04()["geometry"],
                        _with_extra(
                            {
                                "name": "ramp-steps",
                                "role": "ramp",
                                "type": "steps",
                                "centre": [0.0, 0.0, 0.1],
                                "size": [1.0, 1.0, 0.2],
                                "axis": "x",
                                "steps": 2,
                                "uphill": "+",
                            },
                            ex,
                        ),
                    ],
                },
                ext_v04,
            )
        ),
        *_case_pairs(
            lambda ex: (
                {
                    **_base_v04(),
                    "places": [
                        _with_extra(_base_v04()["places"][0], ex),
                        *_base_v04()["places"][1:],
                    ],
                },
                ext_v04,
            )
        ),
        *_case_pairs(
            lambda ex: (
                {
                    **_base_v04(),
                    "boundaries": _with_extra(_base_v04()["boundaries"], ex),
                },
                ext_v04,
            )
        ),
        *_case_pairs(
            lambda ex: (
                {
                    **_v03_base(),
                    "geometry": [_with_extra(_v03_base()["geometry"][0], ex)],
                },
                ext_v03,
            )
        ),
        *_case_pairs(lambda ex: (_base_v04(), _with_extra(ext_v04, ex))),
        *_case_pairs(
            lambda ex: (
                _base_v04(),
                {**ext_v04, "physics": _with_extra(ext_v04["physics"], ex)},
            )
        ),
    ]
    for idx, (bad_w, bad_ext) in enumerate(cases):
        expected = "<int with " if idx % 2 == 0 else "'extra'"
        with pytest.raises(realization.Unsupported, match=expected):
            realization.supported(bad_w, bad_ext)

    # 3. to_sdf validates probe vectors strictly.
    for bad_probe in (
        [math.nan, 0.0, 0.0],
        [0.0, 0.0],
        [True, 0.0, 0.0],
        [10**400, 0.0, 0.0],
        ["0.0", 0.0, 0.0],
        UserString("012"),
        [Decimal("0.0"), 0.0, 0.0],
        [Fraction(0), 0.0, 0.0],
    ):
        with pytest.raises(ValueError, match="probe must be a sequence of 3 finite"):
            realization.to_sdf(_base_v04(), ext_v04, probe=bad_probe)  # type: ignore[arg-type]

    # 4. probe_start rejects UserString and formats huge ints safely.
    with pytest.raises(ValueError, match="has no pose place named"):
        realization.probe_start(_base_v04(), ext_v04, start=UserString("spawn"))  # type: ignore[arg-type]
    user_str_world = _base_v04()
    user_str_world["places"] = [
        {**user_str_world["places"][0], "name": UserString("spawn")},
        *user_str_world["places"][1:],
    ]
    with pytest.raises(ValueError, match="has no pose place named"):
        realization.probe_start(user_str_world, ext_v04, start="spawn")
    with pytest.raises(ValueError, match="<int with "):
        realization.probe_start(_base_v04(), ext_v04, start=huge)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="<int with "):
        realization.probe_start({**_base_v04(), "id": huge}, ext_v04, start="missing")

    # 5. boxes_reached rejects non-numeric radius/tol and bare str/bytes skip.
    obs = {"o": {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}}
    for bad_num in ("0.1", UserString("0.1"), Decimal("0.1"), Fraction(1, 10)):
        assert (
            realization.boxes_reached(
                [{"x": 0.0, "y": 0.0, "z": 0.0}], obs, bad_num, 0.0
            )  # type: ignore[arg-type]
            == []
        )
        assert (
            realization.boxes_reached(
                [{"x": 0.0, "y": 0.0, "z": 0.0}], obs, 0.0, bad_num
            )  # type: ignore[arg-type]
            == []
        )
    for bad_skip in (
        "floor",
        b"floor",
        UserString("floor"),
        memoryview(b"floor"),
        range(3),
    ):
        with pytest.raises(TypeError, match="skip must be a collection"):
            realization.boxes_reached(
                [{"x": 0.0, "y": 0.0, "z": 0.0}],
                obs,
                0.1,
                0.0,
                skip=bad_skip,  # type: ignore[arg-type]
            )

    # 6. realization._worker guards empty stdout cleanly.
    class _EmptyPopen:
        returncode = 0

        def communicate(self, timeout=None):
            return "", "empty"

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "Popen", lambda *args, **kwargs: _EmptyPopen())
        with pytest.raises(RuntimeError, match="category=world_worker_no_output"):
            realization._worker("<sdf/>", {"models": [], "markers": []})

    # 7. _world_worker normalizes non-unit/subnormal/huge quaternions, rejects NaN/Inf, and formats axis safely.
    import livingproof_sim_gazebo as pkg

    worker_name = "livingproof_sim_gazebo._world_worker"
    prev_worker = sys.modules.get(worker_name)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    stubbed = False
    try:
        try:
            from livingproof_sim_gazebo import _world_worker as ww
        except ModuleNotFoundError:
            stubbed = True
            fake_gz = types.ModuleType("gz")
            fake_math = types.ModuleType("gz.math7")
            fake_msgs = types.ModuleType("gz.msgs10")
            fake_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
            fake_contacts.Contacts = object  # type: ignore[attr-defined]
            fake_sim = types.ModuleType("gz.sim8")
            for attr in (
                "Joint",
                "Link",
                "Model",
                "TestFixture",
                "World",
                "world_entity",
            ):
                setattr(fake_sim, attr, object)
            fake_transport = types.ModuleType("gz.transport13")
            fake_transport.Node = object  # type: ignore[attr-defined]
            stubs = {
                "gz": fake_gz,
                "gz.math7": fake_math,
                "gz.msgs10": fake_msgs,
                "gz.msgs10.contacts_pb2": fake_contacts,
                "gz.sim8": fake_sim,
                "gz.transport13": fake_transport,
            }
            for mod_name, mod in stubs.items():
                monkeypatch.setitem(sys.modules, mod_name, mod)
            import importlib

            ww = importlib.import_module(worker_name)

        class _Vec:
            def __init__(self, x, y, z):
                self._v = (x, y, z)

            def x(self):
                return self._v[0]

            def y(self):
                return self._v[1]

            def z(self):
                return self._v[2]

        class _Quat:
            def __init__(self, w, x, y, z):
                self._q = (w, x, y, z)

            def w(self):
                return self._q[0]

            def x(self):
                return self._q[1]

            def y(self):
                return self._q[2]

            def z(self):
                return self._q[3]

        class _Box:
            def __init__(self, lo=(-1.0, -0.5, -0.1), hi=(1.0, 0.5, 0.1)):
                self._lo = lo
                self._hi = hi

            def min(self):
                return _Vec(*self._lo)

            def max(self):
                return _Vec(*self._hi)

        class _Pose:
            def __init__(self, pos, quat):
                self._p = pos
                self._q = quat

            def pos(self):
                return self._p

            def rot(self):
                return self._q

        scaled = ww.world_aabb(
            _Box(), _Pose(_Vec(0.0, 0.0, 0.0), _Quat(0.0, 2.0, 0.0, 0.0))
        )
        assert scaled["min"] == pytest.approx([-1.0, -0.5, -0.1])
        assert scaled["max"] == pytest.approx([1.0, 0.5, 0.1])
        assert ww.rotation_deg(
            _Pose(_Vec(0.0, 0.0, 0.0), _Quat(0.0, 2.0, 0.0, 0.0))
        ) == pytest.approx(180.0)

        # Subnormal and huge finite quaternions normalize via _normalize_quat_float.
        sub_q = _Quat(5e-324, 5e-324, 0.0, 0.0)
        sub_aabb = ww.world_aabb(
            _Box(lo=(0.0, 0.0, 0.0), hi=(0.0, 1.0, 0.0)),
            _Pose(_Vec(0.0, 0.0, 0.0), sub_q),
        )
        assert sub_aabb["min"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
        assert sub_aabb["max"] == pytest.approx([0.0, 0.0, 1.0], abs=1e-12)
        assert ww.rotation_deg(_Pose(_Vec(0.0, 0.0, 0.0), sub_q)) == pytest.approx(90.0)

        huge_q = _Quat(1e308, 1e308, 1e308, 1e308)
        huge_aabb = ww.world_aabb(
            _Box(lo=(0.0, 0.0, 0.0), hi=(1.0, 0.0, 0.0)),
            _Pose(_Vec(0.0, 0.0, 0.0), huge_q),
        )
        assert huge_aabb["min"] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
        assert huge_aabb["max"] == pytest.approx([0.0, 1.0, 0.0], abs=1e-12)
        assert ww.rotation_deg(_Pose(_Vec(0.0, 0.0, 0.0), huge_q)) == pytest.approx(
            120.0
        )

        # Tiny rotations retain full precision via atan2(hypot(x, y, z), abs(w))
        # instead of collapsing to 0.0 under acos.
        tiny_q = _Quat(1.0, 1e-12, 0.0, 0.0)
        assert ww.rotation_deg(_Pose(_Vec(0.0, 0.0, 0.0), tiny_q)) == pytest.approx(
            math.degrees(2.0 * math.atan2(1e-12, 1.0)), rel=1e-12
        )
        sub_angle_q = _Quat(1.0, 5e-324, 0.0, 0.0)
        assert ww.rotation_deg(
            _Pose(_Vec(0.0, 0.0, 0.0), sub_angle_q)
        ) == pytest.approx(math.degrees(2.0 * math.atan2(5e-324, 1.0)), rel=1e-12)
        near_pi_q = _Quat(1e-12, 1.0, 0.0, 0.0)
        assert ww.rotation_deg(_Pose(_Vec(0.0, 0.0, 0.0), near_pi_q)) == pytest.approx(
            math.degrees(2.0 * math.atan2(1.0, 1e-12)), rel=1e-12
        )

        for bad_quat in (
            _Quat(math.nan, 0.0, 0.0, 0.0),
            _Quat(math.inf, 0.0, 0.0, 0.0),
            _Quat(0.0, 0.0, 0.0, 0.0),
        ):
            assert math.isnan(ww.rotation_deg(_Pose(_Vec(0.0, 0.0, 0.0), bad_quat)))

        with pytest.raises(ValueError, match="non-finite bounding box or pose"):
            ww.world_aabb(
                _Box(), _Pose(_Vec(math.nan, 0.0, 0.0), _Quat(1.0, 0.0, 0.0, 0.0))
            )
        with pytest.raises(ValueError, match="non-finite bounding box or pose"):
            ww.world_aabb(
                _Box(lo=(-math.inf, -0.5, -0.1)),
                _Pose(_Vec(0.0, 0.0, 0.0), _Quat(1.0, 0.0, 0.0, 0.0)),
            )
        with pytest.raises(ValueError, match="invalid pose quaternion"):
            ww.world_aabb(_Box(), _Pose(_Vec(0.0, 0.0, 0.0), _Quat(0.0, 0.0, 0.0, 0.0)))
        with pytest.raises(ValueError, match="non-finite transformed bounding box"):
            ww.world_aabb(
                _Box(lo=(0.0, 0.0, 0.0), hi=(1e308, 0.0, 0.0)),
                _Pose(_Vec(1e308, 0.0, 0.0), _Quat(1.0, 0.0, 0.0, 0.0)),
            )

        # _world_worker.main handles huge int axis cleanly via _safe_repr.
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_world_worker",
                "dummy.sdf",
                '{"models":[],"markers":[],"dt":0.001,"run":{"settle":0.0,"axis":1}}',
            ],
        )
        with pytest.raises(ValueError, match="unsupported probe run axis 1"):
            ww.main()
        import json as _json

        monkeypatch.setattr(
            _json,
            "loads",
            lambda _s, **_kw: {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "run": {"settle": 0.0, "axis": huge},
            },
        )
        with pytest.raises(ValueError, match="<int with "):
            ww.main()
    finally:
        if stubbed:
            if prev_worker is None:
                sys.modules.pop(worker_name, None)
            else:
                sys.modules[worker_name] = prev_worker
            if had_attr:
                pkg._world_worker = prev_attr
            else:
                delattr(pkg, "_world_worker")


def test_collider_pose_err_propagation_and_yaw_deg(monkeypatch):
    """Propagate pose rounding errors for box/cylinder/capsule, catch even subnormals, and normalize yaw_deg."""
    import importlib
    import math
    import types
    from fractions import Fraction

    from livingproof_sim_gazebo import _robot_worker

    # 1. Offset sum_err false-positive flip and depth error at lpos=[1e5, 0, 0].
    obstacle_gap = [
        {
            "name": "obstacle-1",
            "role": "obstacle",
            "type": "box",
            "centre": [100000.700001, 0.0, 0.0],
            "size": [1.0, 1.0, 1.0],
        }
    ]
    wc = math.nextafter(100000.7, 0.0)
    obstacle_depth = [
        {
            "name": "obstacle-1",
            "role": "obstacle",
            "type": "box",
            "centre": [wc, 0.0, 0.0],
            "size": [1.0, 1.0, 1.0],
        }
    ]
    st_offset = {"pos": [1e5, 0.0, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]}
    colliders = [
        {
            "name": "c_sph",
            "link": "base",
            "shape": "sphere",
            "local_pos": [0.1, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 0.1},
        },
        {
            "name": "c_box",
            "link": "base",
            "shape": "box",
            "local_pos": [0.1, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"size": [0.2, 0.2, 0.2]},
        },
        {
            "name": "c_cyl",
            "link": "base",
            "shape": "cylinder",
            "local_pos": [0.1, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 0.1, "length": 0.2},
        },
        {
            "name": "c_cap",
            "link": "base",
            "shape": "capsule",
            "local_pos": [0.1, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 0.1, "length": 0.2},
        },
    ]
    assert (
        _robot_worker.compute_collider_contacts(
            colliders, {"base": st_offset}, obstacle_gap
        )
        == []
    )
    depth_hits = _robot_worker.compute_collider_contacts(
        colliders, {"base": st_offset}, obstacle_depth
    )
    assert len(depth_hits) == 4
    expected_depth = float(
        Fraction(wc) - Fraction(0.5) - (Fraction(1e5) + Fraction(0.1) + Fraction(0.1))
    )
    assert expected_depth < 0.0
    for hit in depth_hits:
        assert hit["geom_b"] == "obstacle-1"
        assert hit["depth"] == pytest.approx(-expected_depth, rel=1e-12)

    # 2. cap_sum_err false-positive flip with local_pos=[0, 0, 0] and identity quat.
    ceil_box = [
        {
            "name": "ceil",
            "role": "obstacle",
            "type": "box",
            "centre": [0.0, 0.0, 100000.700001],
            "size": [1.0, 1.0, 1.0],
        }
    ]
    cap_zero_off = [
        {
            "name": "c_cap4",
            "link": "base",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 0.1, "length": 0.2},
        }
    ]
    assert (
        _robot_worker.compute_collider_contacts(
            cap_zero_off,
            {"base": {"pos": [0.0, 0.0, 1e5], "quat": [1.0, 0.0, 0.0, 0.0]}},
            ceil_box,
        )
        == []
    )

    # 3. Composed link+collider rotations on upright cylinder still escalate in the
    #    disjoint Z-overlapping case (is_disjoint + not exact_quats), while the
    #    clearly penetrating case is now soundly bounded on S^1_xy in float64.
    ang = math.radians(45.0)
    q_pos = [math.cos(ang / 2), 0.0, 0.0, math.sin(ang / 2)]
    q_neg = [math.cos(ang / 2), 0.0, 0.0, -math.sin(ang / 2)]
    cyl_comp = [
        {
            "name": "c_cyl_comp",
            "link": "base",
            "shape": "cylinder",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": q_neg,
            "params": {"radius": 0.1, "length": 0.2},
        }
    ]
    side_box_disjoint = [
        {
            "name": "wall-x",
            "role": "wall",
            "type": "box",
            "centre": [0.600002, 0.0, 0.0],
            "size": [1.0, 1.0, 0.1],
        }
    ]
    side_box_pen = [
        {
            "name": "wall-x",
            "role": "wall",
            "type": "box",
            "centre": [0.59, 0.0, 0.0],
            "size": [1.0, 1.0, 0.1],
        }
    ]
    q_exact = _robot_worker._frame_quat_exact(tuple(q_pos), tuple(q_neg))
    orig_cyl_comp = _robot_worker._cylinder_box_contact_depth_from_fractions
    comp_calls = 0

    def _spy_cyl_comp(*args, **kwargs):
        nonlocal comp_calls
        comp_calls += 1
        return orig_cyl_comp(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(
            _robot_worker, "_cylinder_box_contact_depth_from_fractions", _spy_cyl_comp
        )
        assert (
            orig_cyl_comp(
                (Fraction(0), Fraction(0), Fraction(0)),
                Fraction(0.1),
                Fraction(0.2) / 2,
                q_exact,
                side_box_disjoint[0],
                _robot_worker._CONTACT_TOL,
            )
            is None
        )
        comp_calls = 0
        assert (
            _robot_worker.compute_collider_contacts(
                cyl_comp,
                {"base": {"pos": [0.0, 0.0, 0.0], "quat": q_pos}},
                side_box_disjoint,
            )
            == []
        )
        assert comp_calls == 1
        comp_calls = 0
        pen_hits = _robot_worker.compute_collider_contacts(
            cyl_comp,
            {"base": {"pos": [0.0, 0.0, 0.0], "quat": q_pos}},
            side_box_pen,
        )
        assert comp_calls == 0
        assert len(pen_hits) == 1
        assert pen_hits[0]["depth"] == pytest.approx(0.01, rel=1e-12)

    # 4. Direct helper _defer_exact=True returns _POSE_NEEDS_EXACT on invalid/ambiguous _pose_err.
    prim_box = {
        "name": "b",
        "type": "box",
        "centre": [0.0, 0.0, 0.0],
        "size": [1.0, 1.0, 1.0],
    }
    for bad_err in (-1.0, math.nan, math.inf):
        assert (
            _robot_worker._obb_box_contact_depth(
                (0.0, 0.0, 0.0),
                (0.1, 0.1, 0.1),
                (1.0, 0.0, 0.0, 0.0),
                prim_box,
                _pose_err=bad_err,
                _defer_exact=True,
            )
            is _robot_worker._POSE_NEEDS_EXACT
        )
        assert (
            _robot_worker._cylinder_box_contact_depth(
                (0.0, 0.0, 0.0),
                0.1,
                0.1,
                (1.0, 0.0, 0.0, 0.0),
                prim_box,
                _pose_err=bad_err,
                _defer_exact=True,
            )
            is _robot_worker._POSE_NEEDS_EXACT
        )
        assert (
            _robot_worker._capsule_box_contact_depth(
                (0.0, 0.0, -0.1),
                (0.0, 0.0, 0.1),
                0.1,
                prim_box,
                _pose_err=bad_err,
                _defer_exact=True,
            )
            is _robot_worker._POSE_NEEDS_EXACT
        )
    assert (
        _robot_worker._obb_box_contact_depth(
            (0.600001, 0.0, 0.0),
            (0.1, 0.1, 0.1),
            (1.0, 0.0, 0.0, 0.0),
            prim_box,
            _pose_err=1e-10,
            _defer_exact=True,
        )
        is _robot_worker._POSE_NEEDS_EXACT
    )

    # 5. Even-subnormal lengths/sizes escalate to exact Fraction geometry.
    tiny = 1e-320
    assert 2.0 * (0.5 * tiny) == tiny
    exact_calls = {"cap": 0, "cyl": 0, "box": 0}
    orig_cap = _robot_worker._capsule_box_contact_depth_from_fractions
    orig_cyl = _robot_worker._cylinder_box_contact_depth_from_fractions
    orig_box = _robot_worker._obb_box_contact_depth_from_fractions

    def _spy_cap(*args, **kwargs):
        exact_calls["cap"] += 1
        return orig_cap(*args, **kwargs)

    def _spy_cyl(*args, **kwargs):
        exact_calls["cyl"] += 1
        return orig_cyl(*args, **kwargs)

    def _spy_box(*args, **kwargs):
        exact_calls["box"] += 1
        return orig_box(*args, **kwargs)

    monkeypatch.setattr(
        _robot_worker, "_capsule_box_contact_depth_from_fractions", _spy_cap
    )
    monkeypatch.setattr(
        _robot_worker, "_cylinder_box_contact_depth_from_fractions", _spy_cyl
    )
    monkeypatch.setattr(
        _robot_worker, "_obb_box_contact_depth_from_fractions", _spy_box
    )
    tiny_colliders = [
        {
            "name": "t_cap",
            "link": "base",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 0.1, "length": tiny},
        },
        {
            "name": "t_cyl",
            "link": "base",
            "shape": "cylinder",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 0.1, "length": tiny},
        },
        {
            "name": "t_box",
            "link": "base",
            "shape": "box",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"size": [tiny, 0.2, 0.2]},
        },
    ]
    _robot_worker.compute_collider_contacts(
        tiny_colliders,
        {"base": {"pos": [0.0, 0.0, 1e-304], "quat": [1.0, 0.0, 0.0, 0.0]}},
        [prim_box],
    )
    assert exact_calls == {"cap": 1, "cyl": 1, "box": 1}

    # 6. Fast path remains intact for well-separated / deeply penetrating rotated colliders.
    exact_calls = {"cap": 0, "cyl": 0, "box": 0}
    rot_q = [math.cos(0.3 / 2), 0.0, math.sin(0.3 / 2), 0.0]
    normal_colliders = [
        {
            "name": "n_cap",
            "link": "base",
            "shape": "capsule",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 0.1, "length": 0.2},
        },
        {
            "name": "n_cyl",
            "link": "base",
            "shape": "cylinder",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"radius": 0.1, "length": 0.2},
        },
        {
            "name": "n_box",
            "link": "base",
            "shape": "box",
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
            "params": {"size": [0.2, 0.2, 0.2]},
        },
    ]
    deep_hits = _robot_worker.compute_collider_contacts(
        normal_colliders, {"base": {"pos": [0.0, 0.0, 0.52], "quat": rot_q}}, [prim_box]
    )
    assert len(deep_hits) == 3
    assert (
        _robot_worker.compute_collider_contacts(
            normal_colliders,
            {"base": {"pos": [0.0, 0.0, 2.0], "quat": rot_q}},
            [prim_box],
        )
        == []
    )
    assert exact_calls == {"cap": 0, "cyl": 0, "box": 0}

    # 7. _world_worker.yaw_deg normalizes and guards non-finite / zero quaternions.
    import livingproof_sim_gazebo as pkg

    worker_name = "livingproof_sim_gazebo._world_worker"
    stubbed = False
    prev_worker = sys.modules.get(worker_name)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        try:
            ww = importlib.import_module(worker_name)
        except ModuleNotFoundError:
            stubbed = True
            gz_mod = types.ModuleType("gz")
            gz_math = types.ModuleType("gz.math7")
            gz_msgs = types.ModuleType("gz.msgs10")
            gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
            gz_contacts.Contacts = object  # type: ignore[attr-defined]
            gz_sim = types.ModuleType("gz.sim8")
            for attr in (
                "Joint",
                "Link",
                "Model",
                "TestFixture",
                "World",
                "world_entity",
            ):
                setattr(gz_sim, attr, object)
            gz_transport = types.ModuleType("gz.transport13")
            gz_transport.Node = object  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "gz", gz_mod)
            monkeypatch.setitem(sys.modules, "gz.math7", gz_math)
            monkeypatch.setitem(sys.modules, "gz.msgs10", gz_msgs)
            monkeypatch.setitem(sys.modules, "gz.msgs10.contacts_pb2", gz_contacts)
            monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim)
            monkeypatch.setitem(sys.modules, "gz.transport13", gz_transport)
            sys.modules.pop(worker_name, None)
            ww = importlib.import_module(worker_name)

        class _Quat:
            def __init__(self, w, x, y, z):
                self._v = (w, x, y, z)

            def w(self):
                return self._v[0]

            def x(self):
                return self._v[1]

            def y(self):
                return self._v[2]

            def z(self):
                return self._v[3]

        class _Pose:
            def __init__(self, q):
                self._q = q

            def rot(self):
                return self._q

        assert ww.yaw_deg(
            _Pose(_Quat(math.sqrt(2.0), 0.0, 0.0, math.sqrt(2.0)))
        ) == pytest.approx(90.0)
        assert ww.yaw_deg(_Pose(_Quat(1e200, 0.0, 0.0, 1e200))) == pytest.approx(90.0)
        assert ww.yaw_deg(_Pose(_Quat(5e-324, 0.0, 0.0, 5e-324))) == pytest.approx(90.0)
        assert math.isnan(ww.yaw_deg(_Pose(_Quat(0.0, 0.0, 0.0, 0.0))))
        assert math.isnan(ww.yaw_deg(_Pose(_Quat(math.inf, 0.0, 0.0, 1.0))))
        assert math.isnan(ww.yaw_deg(_Pose(_Quat(math.nan, 0.0, 0.0, 1.0))))
    finally:
        if stubbed:
            if prev_worker is None:
                sys.modules.pop(worker_name, None)
            else:
                sys.modules[worker_name] = prev_worker
            if had_attr:
                pkg._world_worker = prev_attr
            elif hasattr(pkg, "_world_worker"):
                delattr(pkg, "_world_worker")


def test_read_back_guards_and_realization_validation_hardening(
    tmp_path: Path, monkeypatch
):
    import importlib
    import json
    import math
    import types

    import livingproof_sim_gazebo as pkg

    class _MyFloat(float):
        pass

    class _MyInt(int):
        pass

    class _FakeTitleKey(str):
        def __eq__(self, other):
            return other == "title" or super().__eq__(other)

        def __hash__(self):
            return hash("title")

    class _FakeNameKey(str):
        def __eq__(self, other):
            return other == "name" or super().__eq__(other)

        def __hash__(self):
            return hash("name")

    # 1. load_realizations() rejects non-object JSON files with SpecError.
    bad_dir = tmp_path / "bad_realizations"
    bad_dir.mkdir()
    (bad_dir / "bad.gazebo.json").write_text("[]", encoding="utf-8")
    with pytest.raises(realization.SpecError, match="must contain a JSON object"):
        realization.load_realizations(bad_dir)

    # 2. _first_unknown_key(), boundaries edges, and traversals reject str-subclass keys.
    document, _ = _load_fixture("obstacles.json")
    ext = copy.deepcopy(_write_realization(tmp_path, document))
    bad_world = copy.deepcopy(document)
    bad_world.pop("title", None)
    bad_world[_FakeTitleKey("evil")] = 123
    with pytest.raises(realization.Unsupported, match="top-level field"):
        realization.supported(bad_world, ext)

    bad_boundary_world = copy.deepcopy(document)
    bad_boundary_world["boundaries"] = {
        "vertices": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
        "edges": [
            {_FakeNameKey("evil"): "e0", "kind": "wall"},
            {"name": "e1", "kind": "wall"},
            {"name": "e2", "kind": "wall"},
        ],
    }
    with pytest.raises(realization.Unsupported, match="boundaries edges\\[0\\]"):
        realization.supported(bad_boundary_world, ext)

    corner_path = (
        Path(__file__).resolve().parent
        / "fixtures"
        / "worlds"
        / "hallway-corner"
        / "0.3.0"
        / "world.json"
    )
    corner_doc = json.loads(corner_path.read_text(encoding="utf-8"))
    corner_ext = next(
        r
        for r in realization.load_realizations()
        if r["world_id"] == "hallway-corner" and r["world_version"] == "0.3.0"
    )
    bad_corner = copy.deepcopy(corner_doc)
    trav = dict(bad_corner["traversals"][0])
    trav_name = trav.pop("name")
    trav[_FakeNameKey("evil")] = trav_name
    bad_corner["traversals"][0] = trav
    with pytest.raises(realization.Unsupported, match="traversals\\[0\\]"):
        realization.supported(bad_corner, corner_ext)

    # 3. supported() rejects non-string note/_path and non-string or empty probe.drive.
    for bad_note in (123, None, []):
        bad_ext = copy.deepcopy(ext)
        bad_ext["note"] = bad_note
        with pytest.raises(realization.Unsupported, match="extension note"):
            realization.supported(document, bad_ext)
    for bad_path in (123, None):
        bad_ext = copy.deepcopy(ext)
        bad_ext["_path"] = bad_path
        with pytest.raises(realization.Unsupported, match="extension _path"):
            realization.supported(document, bad_ext)
    for bad_drive in ("", 123, None):
        bad_ext = copy.deepcopy(ext)
        bad_ext["probe"]["drive"] = bad_drive
        with pytest.raises(realization.Unsupported, match="extension probe\\.drive"):
            realization.supported(document, bad_ext)

    # 4. _probe_mass_inertia() avoids intermediate radius**3 overflow/underflow and subnormal loss.
    res_big_r = realization._probe_mass_inertia(1e103, 1e-300)
    assert res_big_r is not None
    expected_mass = (4.0 / 3.0 * math.pi) * 1e9
    expected_inertia = 0.4 * expected_mass * 1e206
    assert res_big_r[0] == pytest.approx(expected_mass, rel=1e-14)
    assert res_big_r[1] == pytest.approx(expected_inertia, rel=1e-14)

    res_small_r = realization._probe_mass_inertia(1e-120, 1e300)
    assert res_small_r is not None
    expected_small_mass = (4.0 / 3.0 * math.pi) * 1e-60
    expected_small_inertia = 0.4 * expected_small_mass * 1e-240
    assert res_small_r[0] == pytest.approx(expected_small_mass, rel=1e-14)
    assert res_small_r[1] == pytest.approx(expected_small_inertia, rel=1e-14)

    res_sub_r3 = realization._probe_mass_inertia(1.3521e-108, 1e300)
    assert res_sub_r3 is not None
    assert res_sub_r3[0] == pytest.approx(1.0354164194714962e-23, rel=1e-14)
    assert res_sub_r3[1] == pytest.approx(7.57168720708646e-240, rel=1e-14)

    res_sub_d = realization._probe_mass_inertia(1e5, 5e-324)
    assert res_sub_d is not None
    assert res_sub_d[0] == pytest.approx(2.0695373378212756e-308, rel=1e-14)
    assert res_sub_d[1] == pytest.approx(8.278149351285102e-299, rel=1e-14)

    assert realization._probe_mass_inertia(1e103, 1.0) is None
    assert realization._probe_mass_inertia(1e-120, 1.0) is None

    # 5. to_sdf(..., probe=...) and boxes_reached() reject int/float subclasses;
    # boxes_reached() does not exhaust single-pass skip iterators and preserves sets.
    for bad_probe in ([_MyFloat(0.0), 0.0, 0.1], [_MyInt(0), 0.0, 0.1]):
        with pytest.raises(ValueError, match="probe must be a sequence"):
            realization.to_sdf(document, ext, probe=bad_probe)

    boxes = {
        "b": {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]},
        "a": {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]},
    }
    samples = [{"x": 0.5, "y": 0.5, "z": 0.5}]
    assert realization.boxes_reached(
        samples, boxes, 0.0, 0.0, skip=(name for name in ("a",))
    ) == ["b"]
    assert realization.boxes_reached(samples, boxes, 0.0, 0.0, skip={"a"}) == ["b"]
    assert realization.boxes_reached(samples, boxes, _MyFloat(0.1), 0.0, skip=()) == []
    assert realization.boxes_reached(samples, boxes, 0.0, _MyFloat(0.1), skip=()) == []
    assert realization.boxes_reached(samples, boxes, _MyInt(1), 0.0, skip=()) == []

    # 6. _world_worker.read_back() guards place pose, gravity, and probe pose.
    worker_name = "livingproof_sim_gazebo._world_worker"
    stubbed = False
    prev_worker = sys.modules.get(worker_name)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        try:
            ww = importlib.import_module(worker_name)
        except ModuleNotFoundError:
            stubbed = True
            gz_mod = types.ModuleType("gz")
            gz_math = types.ModuleType("gz.math7")
            gz_msgs = types.ModuleType("gz.msgs10")
            gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
            gz_contacts.Contacts = object  # type: ignore[attr-defined]
            gz_sim = types.ModuleType("gz.sim8")
            for attr in (
                "Joint",
                "Link",
                "Model",
                "TestFixture",
                "World",
                "world_entity",
            ):
                setattr(gz_sim, attr, object)
            gz_transport = types.ModuleType("gz.transport13")
            gz_transport.Node = object  # type: ignore[attr-defined]
            monkeypatch.setitem(sys.modules, "gz", gz_mod)
            monkeypatch.setitem(sys.modules, "gz.math7", gz_math)
            monkeypatch.setitem(sys.modules, "gz.msgs10", gz_msgs)
            monkeypatch.setitem(sys.modules, "gz.msgs10.contacts_pb2", gz_contacts)
            monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim)
            monkeypatch.setitem(sys.modules, "gz.transport13", gz_transport)
            sys.modules.pop(worker_name, None)
            ww = importlib.import_module(worker_name)

        class _Vec:
            def __init__(self, x, y, z):
                self._v = (x, y, z)

            def x(self):
                return self._v[0]

            def y(self):
                return self._v[1]

            def z(self):
                return self._v[2]

        class _Quat:
            def __init__(self, w, x, y, z):
                self._v = (w, x, y, z)

            def w(self):
                return self._v[0]

            def x(self):
                return self._v[1]

            def y(self):
                return self._v[2]

            def z(self):
                return self._v[3]

        class _Pose:
            def __init__(self, pos, rot=(1.0, 0.0, 0.0, 0.0)):
                self._p = _Vec(*pos)
                self._r = _Quat(*rot)

            def pos(self):
                return self._p

            def rot(self):
                return self._r

        class _FakeLink:
            def __init__(self, pose):
                self._pose = pose

            def world_pose(self, ecm):
                return self._pose

        class _FakeModel:
            def __init__(self, links):
                self._links = links

            def link_by_name(self, ecm, name):
                return self._links[name]

        class _FakeWorld:
            def __init__(self, place_pose, gravity, probe_pose):
                self._place_pose = place_pose
                self._gravity = gravity
                self._probe_pose = probe_pose

            def model_by_name(self, ecm, name):
                if name == "places":
                    return {"spawn": self._place_pose}
                if name == "probe":
                    return {"ball": self._probe_pose}
                raise KeyError(name)

            def gravity(self, ecm):
                return self._gravity

        monkeypatch.setattr(ww, "Model", _FakeModel)
        monkeypatch.setattr(ww, "Link", _FakeLink)

        valid = ww.read_back(
            _FakeWorld(
                _Pose((1.0, 2.0, 0.0)), _Vec(0.0, 0.0, -9.81), _Pose((0.0, 0.0, 0.1))
            ),
            None,
            [],
            ["spawn"],
        )
        assert valid is not None
        assert json.loads(json.dumps(valid, allow_nan=False))["gravity"] == [
            0.0,
            0.0,
            -9.81,
        ]

        with pytest.raises(ValueError, match="non-finite place pose"):
            ww.read_back(
                _FakeWorld(
                    _Pose((math.nan, 0.0, 0.0)),
                    _Vec(0.0, 0.0, -9.81),
                    _Pose((0.0, 0.0, 0.1)),
                ),
                None,
                [],
                ["spawn"],
            )
        with pytest.raises(ValueError, match="invalid place pose quaternion"):
            ww.read_back(
                _FakeWorld(
                    _Pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)),
                    _Vec(0.0, 0.0, -9.81),
                    _Pose((0.0, 0.0, 0.1)),
                ),
                None,
                [],
                ["spawn"],
            )
        with pytest.raises(ValueError, match="non-finite world gravity"):
            ww.read_back(
                _FakeWorld(
                    _Pose((0.0, 0.0, 0.0)),
                    _Vec(0.0, 0.0, math.inf),
                    _Pose((0.0, 0.0, 0.1)),
                ),
                None,
                [],
                ["spawn"],
            )
        with pytest.raises(ValueError, match="non-finite probe pose"):
            ww.read_back(
                _FakeWorld(
                    _Pose((0.0, 0.0, 0.0)),
                    _Vec(0.0, 0.0, -9.81),
                    _Pose((0.0, math.inf, 0.1)),
                ),
                None,
                [],
                ["spawn"],
            )
    finally:
        if stubbed:
            if prev_worker is None:
                sys.modules.pop(worker_name, None)
            else:
                sys.modules[worker_name] = prev_worker
            if had_attr:
                pkg._world_worker = prev_attr
            elif hasattr(pkg, "_world_worker"):
                delattr(pkg, "_world_worker")


def test_cylinder_exact_sep_and_scaled_error_bounds():
    from fractions import Fraction

    from livingproof_sim_gazebo import _robot_worker as worker_mod

    ident = (1.0, 0.0, 0.0, 0.0)
    basis = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    # 1. Exact 3-4-5 touch at default _CONTACT_TOL = 1e-6 via public path.
    point_box = {
        "role": "obstacle",
        "shape": "box",
        "centre": [6e-7, 0.0, 8e-7],
        "size": [0.0, 0.0, 0.0],
        "quat": ident,
    }
    assert (
        worker_mod._cylinder_box_contact_depth(
            (-1.0, 0.0, -1.0), 1.0, 1.0, ident, point_box, tol=1e-6
        )
        == 0.0
    )
    contacts = worker_mod.compute_collider_contacts(
        [
            {
                "name": "cyl",
                "link": "base",
                "shape": "cylinder",
                "params": {"radius": 1.0, "length": 2.0},
                "local_pos": [0.0, 0.0, 0.0],
                "local_quat": [1.0, 0.0, 0.0, 0.0],
            }
        ],
        {"base": {"pos": [-1.0, 0.0, -1.0], "quat": [1.0, 0.0, 0.0, 0.0]}},
        [{"name": "obs", **point_box}],
    )
    assert contacts == [{"geom_a": "cyl", "geom_b": "obs", "depth": 0.0}]

    # Previously misclassified rim-vs-vertex cases near float sqrt boundary.
    hit_cases = [
        ((6.0, 0.0, 6.0), 5.0 * math.sqrt(2.0)),
        ((10.0, 0.0, 10.0), 9.0 * math.sqrt(2.0)),
        ((3.0, 4.0, 12.0), math.sqrt(137.0)),
    ]
    for bc, tol in hit_cases:
        box = {"centre": bc, "size": (0.0, 0.0, 0.0), "quat": ident}
        assert (
            worker_mod._cylinder_box_contact_depth(
                (0.0, 0.0, 0.0), 1.0, 1.0, ident, box, tol=tol
            )
            == 0.0
        )
        assert (
            worker_mod._cylinder_box_contact_depth_exact(
                (0.0, 0.0, 0.0), 1.0, 1.0, ident, bc, (0.0, 0.0, 0.0), ident, tol
            )
            == 0.0
        )

    miss_cases = [
        ((24.0, 0.0, 24.0), 23.0 * math.sqrt(2.0)),
        ((3.0, 4.0, 19.0), math.sqrt(340.0)),
    ]
    for bc, tol in miss_cases:
        box = {"centre": bc, "size": (0.0, 0.0, 0.0), "quat": ident}
        assert (
            worker_mod._cylinder_box_contact_depth(
                (0.0, 0.0, 0.0), 1.0, 1.0, ident, box, tol=tol
            )
            is None
        )
        assert (
            worker_mod._cylinder_box_contact_depth_exact(
                (0.0, 0.0, 0.0), 1.0, 1.0, ident, bc, (0.0, 0.0, 0.0), ident, tol
            )
            is None
        )

    # Sweep exact rim distance against sqrt(16 + k^2) (previously 60 misses / 20 false hits).
    for k in range(1, 61):
        tol = math.sqrt(16 + k * k)
        d_sq = Fraction(4) ** 2 + Fraction(k) ** 2
        expected = 0.0 if Fraction(tol) * Fraction(tol) >= d_sq else None
        bc = (3.0, 4.0, float(k + 1))
        assert (
            worker_mod._cylinder_box_contact_depth_exact(
                (0.0, 0.0, 0.0), 1.0, 1.0, ident, bc, (0.0, 0.0, 0.0), ident, tol
            )
            == expected
        )

    # Cover r==0, tol==0, and negative tol branches of exact rational predicate.
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.0,
            1.0,
            ident,
            (0.0, 0.0, 1.5),
            (2.0, 2.0, 2.0),
            ident,
            0.0,
        )
        == 0.5
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.0,
            1.0,
            ident,
            (0.0, 0.0, 1.5),
            (2.0, 2.0, 2.0),
            ident,
            -0.6,
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            1.0,
            1.0,
            ident,
            (0.5, 0.0, 0.5),
            (1.0, 1.0, 1.0),
            ident,
            -0.2,
        )
        == 1.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            1.0,
            1.0,
            ident,
            (0.5, 0.0, 0.5),
            (1.0, 1.0, 1.0),
            ident,
            -2.0,
        )
        is None
    )
    # Negative tol with a >= 0 and b_sq > 0 (box axis pen = 1.2 vs -tol).
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            1.0,
            1.0,
            ident,
            (0.0, 0.0, 0.0),
            (0.4, 0.4, 10.0),
            ident,
            -1.1,
        )
        == 1.2
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            1.0,
            1.0,
            ident,
            (0.0, 0.0, 0.0),
            (0.4, 0.4, 10.0),
            ident,
            -1.3,
        )
        is None
    )

    # 2. _cylinder_box_contact_depth_scaled retains circle_err even when cand >= best.
    assert (
        worker_mod._cylinder_box_contact_depth_scaled(
            1.0, 1.0, (0.0, 0.0, 1.9985), (1.0, 1.0, 1.0), basis, 1e-6
        )
        is worker_mod._CYL_OVERFLOW
    )

    # 3. _axis_err includes dir_err_fac for tiny cross_norm on binding caxis and tiny dist_2d on raxis.
    ang = 2e-9
    ct, st = math.cos(ang), math.sin(ang)
    tilted_axes = (
        (1.0, 0.0, 0.0),
        (0.0, ct, st),
        (0.0, -st, ct),
    )
    # For box_axes_c[2], cross_norm = 2e-9 -> caxis = (1, 0, 0) with dir_err_fac ~ 1.07e-5.
    # At bc_c = (1.99, 0, 0), caxis achieves best ~ 0.01 (so c - e <= upper) and must escalate.
    assert (
        worker_mod._cylinder_box_contact_depth_scaled(
            1.0,
            1.0,
            (1.99, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            tilted_axes,
            1e-6,
            exact_quats=False,
        )
        is worker_mod._CYL_OVERFLOW
    )
    # Tiny dist_2d on binding raxis (rel_err=1e-12, dist_2d=1e-9 -> proj_err/dist_2d ~ 1e-3).
    assert (
        worker_mod._cylinder_box_contact_depth_scaled(
            1.0,
            1.0,
            (1.0 + 1e-9, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            basis,
            1e-6,
            rel_err=1e-12,
        )
        is worker_mod._CYL_OVERFLOW
    )

    # 4. Horizontal rim-vs-edge sweep (edge_q[2] == 0) uses exact Q(sqrt(k2)) check.
    for k in range(1, 61):
        tol = math.sqrt(16 + k * k)
        d_sq = Fraction(4) ** 2 + Fraction(k) ** 2
        expected = 0.0 if Fraction(tol) * Fraction(tol) >= d_sq else None
        assert (
            worker_mod._cylinder_box_contact_depth_exact(
                (0.0, 0.0, 0.0),
                1.0,
                1.0,
                ident,
                (5.0, 0.0, float(k + 1)),
                (0.0, 2.0, 0.0),
                ident,
                tol,
            )
            == expected
        )

    # 5. Cover remaining _pen_lt_neg_tol branches and rotated-box vertex_k2 cone rejection.
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            1.0,
            1.0,
            ident,
            (3.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
            ident,
            0.0,
        )
        is None
    )
    assert worker_mod._cylinder_box_contact_depth_exact(
        (0.0, 0.0, 0.0),
        1.0,
        1.0,
        ident,
        (0.9, 0.0, 0.0),
        (0.0, 0.0, 10.0),
        ident,
        -0.05,
    ) == pytest.approx(0.1)
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            1.0,
            1.0,
            ident,
            (0.9, 0.0, 0.0),
            (0.0, 0.0, 10.0),
            ident,
            -0.15,
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.0,
            1.0,
            ident,
            (0.0, 0.0, 1.5),
            (2.0, 2.0, 0.5),
            ident,
            0.25,
        )
        == 0.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.0,
            1.0,
            ident,
            (0.0, 0.0, 1.5),
            (2.0, 2.0, 0.5),
            ident,
            0.24,
        )
        is None
    )
    q_rot = (math.cos(0.35), math.sin(0.35) * 0.6, math.sin(0.35) * 0.8, 0.0)
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.8,
            1.0,
            ident,
            (3.0, 1.0, 5.0),
            (1.2, 0.9, 0.7),
            q_rot,
            0.1,
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.8,
            1.0,
            ident,
            (0.2, 0.1, 0.3),
            (1.2, 0.9, 0.7),
            q_rot,
            -0.1,
        )
        > 0.0
    )


def test_world_worker_step_count_overflow_and_dimensions_keys(
    monkeypatch, tmp_path: Path
) -> None:
    """Reject rounded count * dt overflow in _world_worker and bad dimensions keys in 0.4."""
    import types

    # 1. _world_worker._step_count rejects rounded-up count * dt overflowing float64
    #    both directly and pre-launch in main() / reset_main().
    launched: list[bool] = []

    class _FailFixture:
        def __init__(self, _sdf):
            launched.append(True)
            raise AssertionError("TestFixture must not launch on overflow")

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = object
    gz_sim.Link = object
    gz_sim.Model = object
    gz_sim.TestFixture = _FailFixture
    gz_sim.World = object
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = object
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    prev_worker = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    import livingproof_sim_gazebo as pkg

    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        import livingproof_sim_gazebo._world_worker as worker

        with pytest.raises(ValueError, match="overflows finite float seconds"):
            worker._step_count(1.5e308, 1.0e308, "probe run", extra_seconds=0.0)
        with pytest.raises(ValueError, match="overflows finite float seconds"):
            worker._step_count(1.5e308, 10**308, "probe run", extra_seconds=0.0)
        assert worker._step_count(1.0e308, 1.0e308, "probe run") == 1

        sdf_path = tmp_path / "world.sdf"
        sdf_path.write_text("<sdf/>", encoding="utf-8")
        for dt_val in (1.0e308, 10**308):
            for scenario in (
                {
                    "models": ["floor"],
                    "markers": [],
                    "dt": dt_val,
                    "run": {
                        "settle": 1.5e308,
                        "seconds": 0.0,
                        "axis": "x",
                        "speed": 0.25,
                    },
                },
                {
                    "models": ["floor"],
                    "markers": [],
                    "dt": dt_val,
                    "reset": {"seconds": 1.5e308, "speed": 0.25},
                },
            ):
                monkeypatch.setattr(
                    sys, "argv", ["_world_worker", str(sdf_path), json.dumps(scenario)]
                )
                with pytest.raises(ValueError, match="overflows finite float seconds"):
                    worker.main()
        assert launched == []
    finally:
        if prev_worker is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev_worker
        if had_attr:
            pkg._world_worker = prev_attr
        elif hasattr(pkg, "_world_worker"):
            delattr(pkg, "_world_worker")

    # 2. realization.supported() rejects str-subclass keys and unknown or legacy 0.1
    #    keys inside livingproof-world/0.4 dimensions, while accepting {"wall_height": 2.0}.
    class _WallHeightSub(str):
        def __eq__(self, other: object) -> bool:
            return other == "wall_height" or super().__eq__(other)

        def __hash__(self) -> int:
            return hash("wall_height")

    class _ClearWidthSub(str):
        def __eq__(self, other: object) -> bool:
            return other == "clear_width" or super().__eq__(other)

        def __hash__(self) -> int:
            return hash("clear_width")

    base_world = {
        "format": realization.FORMAT_04,
        "id": "dims-check",
        "content_version": "0.1.0",
        "units": "m",
        "dimensions": {"wall_height": 2.0},
        "geometry": [
            {
                "name": "floor",
                "type": "box",
                "role": "floor",
                "centre": [0.0, 0.0, -0.05],
                "size": [2.0, 2.0, 0.1],
            }
        ],
        "places": [
            {
                "name": "spawn-centre",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
            }
        ],
        "traversals": [],
    }
    # Use a valid traversal so only dimensions differs across cases.
    base_world["places"].extend(
        [
            {
                "name": "start-line",
                "type": "segment",
                "points": [[-0.5, -0.5, 0.0], [-0.5, 0.5, 0.0]],
                "reference": [-0.5, 0.0, 0.0],
            },
            {
                "name": "path",
                "type": "polyline",
                "points": [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]],
            },
            {
                "name": "finish-line",
                "type": "segment",
                "points": [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
                "reference": [0.5, 0.0, 0.0],
            },
        ]
    )
    base_world["traversals"] = [
        {
            "name": "cross",
            "from": "start-line",
            "start": "spawn-centre",
            "route": "path",
            "finish": "finish-line",
        }
    ]
    ext = realization.default_realization("dims-check", "0.1.0")
    realization.supported(base_world, ext)

    bad_subclass = copy.deepcopy(base_world)
    bad_subclass["dimensions"] = {_WallHeightSub("evil"): 2.0}
    with pytest.raises(realization.Unsupported, match="dimensions field"):
        realization.supported(bad_subclass, ext)

    bad_cw_subclass = copy.deepcopy(base_world)
    bad_cw_subclass["dimensions"] = {
        "wall_height": 2.0,
        _ClearWidthSub("clear_width"): 1.5,
    }
    with pytest.raises(realization.Unsupported, match="dimensions field"):
        realization.supported(bad_cw_subclass, ext)

    for forbidden in ("extra", "length", "exterior_width"):
        bad_extra = copy.deepcopy(base_world)
        bad_extra["dimensions"] = {"wall_height": 2.0, forbidden: 1.0}
        with pytest.raises(
            realization.Unsupported, match=f"dimensions field '{forbidden}'"
        ):
            realization.supported(bad_extra, ext)

    bad_missing = copy.deepcopy(base_world)
    bad_missing["dimensions"] = {"clear_width": 1.5}
    with pytest.raises(realization.Unsupported, match="dimensions.wall_height"):
        realization.supported(bad_missing, ext)

    bad_non_dict = copy.deepcopy(base_world)
    bad_non_dict["dimensions"] = None
    with pytest.raises(realization.Unsupported, match="dimensions.wall_height"):
        realization.supported(bad_non_dict, ext)


def test_cylinder_tilted_edge_exact_separation():
    from decimal import Decimal, getcontext
    from fractions import Fraction

    from livingproof_sim_gazebo import _robot_worker as worker_mod

    getcontext().prec = 80
    ident = (1.0, 0.0, 0.0, 0.0)
    # q = (2, 0, 1, 0) rotates local x to (3/5, 0, -4/5), so edge_q[2] != 0.
    tilted_q = (2.0, 0.0, 1.0, 0.0)
    bs = (20.0, 0.0, 0.0)
    r, hl = 1.0, 1.0

    # Previously misclassified tilted rim-vs-edge separation boundaries (returned 0.0).
    for k, tol in ((77, 76.023548041643139), (89, 88.020360922582441)):
        bc = (2.0, float(k), 1.5)
        box = {"centre": bc, "size": bs, "quat": tilted_q}
        assert (
            worker_mod._cylinder_box_contact_depth(
                (0.0, 0.0, 0.0), r, hl, ident, box, tol=tol
            )
            is None
        )
        assert (
            worker_mod._cylinder_box_contact_depth_exact(
                (0.0, 0.0, 0.0), r, hl, ident, bc, bs, tilted_q, tol
            )
            is None
        )

    # Verify both sides of the exact irrational boundary across k = 1..60.
    phi = (Decimal(5).sqrt() - 1) / 2
    bcu = Decimal(5) / 2
    for k in range(1, 61):
        bc = (2.0, float(k), 1.5)
        bcv = Decimal(k)

        def pen_dec(t: Decimal, _bcv: Decimal = bcv) -> Decimal:
            return (
                -bcu + Decimal(3) / 5 - _bcv * t + (Decimal(16) / 25 + t * t).sqrt()
            ) / (1 + t * t).sqrt()

        lo, hi = Decimal(0), Decimal(max(20, k + 5))
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        fc, fd = pen_dec(c), pen_dec(d)
        for _ in range(250):
            if fc < fd:
                hi, d, fd = d, c, fc
                c = hi - phi * (hi - lo)
                fc = pen_dec(c)
            else:
                lo, c, fc = c, d, fd
                d = lo + phi * (hi - lo)
                fd = pen_dec(d)
        mp = min(fc, fd)
        for tol_f in (
            math.nextafter(float(-mp), 0.0),
            float(-mp),
            math.nextafter(float(-mp), math.inf),
        ):
            expected = None if mp < -Decimal.from_float(tol_f) else 0.0
            assert (
                worker_mod._cylinder_box_contact_depth_exact(
                    (0.0, 0.0, 0.0), r, hl, ident, bc, bs, tilted_q, tol_f
                )
                == expected
            )

    # Exercise tilted-circle path with r == 0 and negative tol via _cylinder_box_contact_depth_exact.
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0), 0.0, 1.0, ident, (2.0, 5.0, 1.5), bs, tilted_q, 5.0
        )
        is None
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0), 1.0, 1.0, ident, (0.0, 0.5, 1.0), bs, tilted_q, -0.499
        )
        == 0.5
    )

    # Exercise every branch of _cone_has_sep_exact directly, including tangent double roots.
    def cone_sep(
        lin_q: tuple[Fraction, Fraction],
        q_q: tuple[Fraction, Fraction, Fraction],
        g_q: tuple[Fraction, Fraction, Fraction],
        r_q: Fraction,
        tol_q: Fraction,
    ) -> bool:
        l0, l1 = lin_q
        r2, t2 = r_q * r_q, tol_q * tol_q
        a_q = (l0 * l0, 2 * l0 * l1, l1 * l1)
        b_q = (r2 * q_q[0], r2 * q_q[1], r2 * q_q[2])
        c_q = (t2 * g_q[0], t2 * g_q[1], t2 * g_q[2])
        return worker_mod._cone_has_sep_exact(
            lin_q, a_q, b_q, c_q, r_is_zero=(r_q == 0), tol_q=tol_q
        )

    f0, f1 = Fraction(0), Fraction(1)
    # Zero linear form.
    assert cone_sep((f0, f0), (f1, f0, f0), (f1, f0, f0), f0, f0) is False
    assert cone_sep((f0, f0), (f1, f0, f0), (f1, f0, f0), f0, Fraction(-1)) is True
    assert cone_sep((f0, f0), (f1, f0, f0), (f0, f0, f0), f0, Fraction(-1)) is False
    assert (
        cone_sep((f0, f0), (f1, f0, f0), (Fraction(4), f0, f0), f1, Fraction(-1))
        is True
    )
    assert (
        cone_sep((f0, f0), (Fraction(4), f0, f0), (f1, f0, f0), f1, Fraction(-1))
        is False
    )
    # r == 0 branches.
    assert (
        cone_sep((Fraction(-1), Fraction(2)), (f1, f0, f0), (f1, f0, f0), f0, f0)
        is True
    )
    assert cone_sep((f1, f0), (f1, f0, f0), (f1, f0, f0), f0, f0) is False
    assert cone_sep((Fraction(-2), f0), (f1, f0, f0), (f1, f0, f0), f0, f1) is True
    assert cone_sep((Fraction(-1), f0), (f1, f0, f0), (f1, f0, f0), f0, f1) is False
    assert (
        cone_sep(
            (Fraction(-1), Fraction(2)), (f1, f0, f0), (f1, f0, f0), f0, Fraction(-1)
        )
        is True
    )
    assert (
        cone_sep((f1, Fraction(-1, 2)), (f1, f0, f0), (f1, f0, f0), f0, Fraction(-3, 5))
        is True
    )
    assert (
        cone_sep((f1, Fraction(-1, 2)), (f1, f0, f0), (f1, f0, f0), f0, Fraction(-1, 2))
        is False
    )
    assert cone_sep((f1, f0), (f1, f0, f0), (f1, f0, f0), f0, Fraction(-1)) is False
    # Tangent double root where Q(s) = (2s - 1)^2 vanishes at s = 1/2, plus tol == 0 False.
    q_dbl = (f1, Fraction(-4), Fraction(4))
    g_dbl = (Fraction(2), Fraction(-4), Fraction(4))
    assert cone_sep((Fraction(-1), f0), q_dbl, g_dbl, f1, f1) is False
    assert cone_sep((Fraction(-2), f0), q_dbl, g_dbl, f1, f1) is True
    assert cone_sep((Fraction(-1), f0), q_dbl, (f1, f0, f0), f1, f0) is True
    assert cone_sep((Fraction(-1), f0), (f1, f0, f0), (f1, f0, f0), f1, f0) is False
    # Negative tol with r > 0 across S < 0, S > 0 & P4 < 0, L > 0 & T > 0 & P4 > 0, and misses.
    assert (
        cone_sep((Fraction(-1), Fraction(2)), q_dbl, (f1, f0, f0), f1, Fraction(-1))
        is True
    )
    assert (
        cone_sep(
            (Fraction(-1), f0), (Fraction(3), f0, f0), (f1, f0, f0), f1, Fraction(-1)
        )
        is True
    )
    assert (
        cone_sep(
            (Fraction(-1), Fraction(2)),
            (Fraction(4), f0, f0),
            (f1, f0, f0),
            f1,
            Fraction(-2),
        )
        is True
    )
    assert (
        cone_sep(
            (Fraction(-1), Fraction(2)),
            (Fraction(9), f0, f0),
            (f1, f0, f0),
            f1,
            Fraction(-2),
        )
        is False
    )
    assert (
        cone_sep((f1, f0), (f1, f0, f0), (Fraction(5), f0, f0), f1, Fraction(-1))
        is True
    )
    assert (
        cone_sep((f1, f0), (f1, f0, f0), (Fraction(4), f0, f0), f1, Fraction(-1))
        is False
    )
    # Open Sturm interval root count with roots at both endpoints 0 and 1.
    sqf_ep = worker_mod._poly_sqf((0, -1, 1))
    assert (
        worker_mod._sturm_count_open(worker_mod._sturm_seq(sqf_ep), (0, 1), (1, 1)) == 0
    )
    assert (
        worker_mod._sturm_count_open(worker_mod._sturm_seq(sqf_ep), (-1, 1), (2, 1))
        == 2
    )
    # Pseudo-remainder sign preservation (negative lb/lead and zero intermediate lead).
    assert worker_mod._poly_pseudo_rem_pos((-1, 0, 2), (1, -3)) == (-1,)
    assert worker_mod._poly_pseudo_rem_pos((1, 0, 0, -4), (2, -3)) == (-1,)
    assert worker_mod._poly_pseudo_rem_pos((2, 0, 3), (1, -2)) == (1,)
    with pytest.raises(ZeroDivisionError):
        worker_mod._poly_exact_div((1, 2), ())
    # Multi-root Sturm bisection with closely spaced roots (2e-30 apart near 1/3) and shared root.
    # -(d*s - (d//3 - 1))*(d*s - (d//3 + 1)) > 0 on ((d//3 - 1)/d, (d//3 + 1)/d).
    d_sep = 10**30
    r1 = d_sep // 3 - 1
    r2 = d_sep // 3 + 1
    bump_poly = (-(r1 * r2), d_sep * (r1 + r2), -(d_sep * d_sep))
    assert worker_mod._exists_polys_pos_open([bump_poly], (0, 1), (1, 1)) is True
    # Shared root at s = 1/2 with opposite signs on both sides: never both positive.
    assert (
        worker_mod._exists_polys_pos_open([(-1, 2), (1, -2)], (0, 1), (1, 1)) is False
    )


def test_world_04_dimensions_optional_value_validation():
    class _IntSub(int):
        pass

    class _FloatSub(float):
        pass

    world = {
        "format": realization.FORMAT_04,
        "id": "dims-opt-check",
        "content_version": "0.1.0",
        "units": "m",
        "dimensions": {"wall_height": 2.0},
        "geometry": [
            {
                "name": "floor",
                "type": "box",
                "role": "floor",
                "centre": [0.0, 0.0, -0.05],
                "size": [2.0, 2.0, 0.1],
            }
        ],
        "places": [
            {
                "name": "spawn-centre",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "start-line",
                "type": "segment",
                "points": [[-0.5, -0.5, 0.0], [-0.5, 0.5, 0.0]],
                "reference": [-0.5, 0.0, 0.0],
            },
            {
                "name": "path",
                "type": "polyline",
                "points": [[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]],
            },
            {
                "name": "finish-line",
                "type": "segment",
                "points": [[0.5, -0.5, 0.0], [0.5, 0.5, 0.0]],
                "reference": [0.5, 0.0, 0.0],
            },
        ],
        "traversals": [
            {
                "name": "cross",
                "from": "start-line",
                "start": "spawn-centre",
                "route": "path",
                "finish": "finish-line",
            }
        ],
    }
    ext = realization.default_realization("dims-opt-check", "0.1.0")
    # Minimal dimensions object (wall_height only) and tiny positive optional values pass.
    realization.supported(world, ext)
    tiny = copy.deepcopy(world)
    tiny["dimensions"].update(
        {
            "clear_width": 1e-323,
            "wall_thickness": 0.15,
            "floor_thickness": 1,
        }
    )
    realization.supported(tiny, ext)

    bad_values = (
        "bogus",
        -1.0,
        0.0,
        -0.0,
        0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        None,
        10**400,
        _IntSub(1),
        _FloatSub(1.0),
    )
    for key in ("clear_width", "wall_thickness", "floor_thickness"):
        for bad in bad_values:
            candidate = copy.deepcopy(world)
            candidate["dimensions"][key] = bad
            with pytest.raises(realization.Unsupported, match=rf"dimensions\.{key} "):
                realization.supported(candidate, ext)

    # wall_height error keeps precedence when both wall_height and an optional key are invalid.
    both_bad = copy.deepcopy(world)
    both_bad["dimensions"] = {"wall_height": 0.0, "clear_width": "bogus"}
    with pytest.raises(realization.Unsupported, match=r"dimensions\.wall_height "):
        realization.supported(both_bad, ext)


def test_cylinder_exact_sat_prefilters_and_float_search(monkeypatch):
    from livingproof_sim_gazebo import _robot_worker as worker_mod
    from livingproof_sim_gazebo.mjcf_to_sdf import quat_mul
    from livingproof_sim_gazebo.realization import _normalize_quat_float

    floor = {
        "name": "floor",
        "type": "box",
        "role": "floor",
        "centre": [0.0, 0.0, -0.05],
        "size": [6.0, 2.0, 0.1],
    }
    col90x = (math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0)

    def _qtilt(ang: float) -> tuple[float, float, float, float]:
        return _normalize_quat_float(
            (
                math.cos(ang / 2.0),
                math.sin(ang / 2.0) * 0.6,
                math.sin(ang / 2.0) * 0.8,
                0.0,
            )
        )

    ident = (1.0, 0.0, 0.0, 0.0)
    # 1. Exact depth matches float fast path across upright and tilted col_rot contacts,
    #    including the tiny-tilt cases that hit _cylinder_box_sat_exact.
    d_upright = worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.099), 0.05, 0.1, ident, floor
    )
    assert d_upright == pytest.approx(0.001, rel=1e-12, abs=0.0)
    for ang, z, exp in (
        (0.01, 0.050, 0.0005990900219499808),
        (1e-6, 0.0495, 0.0005000599999909923),
        (1e-8, 0.0499, 0.00010000059999998572),
    ):
        qa = _normalize_quat_float(quat_mul(_qtilt(ang), col90x))
        got = worker_mod._cylinder_box_contact_depth(
            (0.0, 0.0, z), 0.05, 0.1, qa, floor
        )
        got_ex = worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, z), 0.05, 0.1, qa, floor["centre"], floor["size"], ident, 1e-6
        )
        assert got == pytest.approx(exp, rel=1e-10, abs=0.0)
        assert got_ex == pytest.approx(exp, rel=1e-10, abs=0.0)

    # 2. Disjoint tolerance-accepted cylinder returns 0.0 (and separated returns None)
    #    with zero false positives when the cylinder is strictly outside the box.
    q_tilted = _normalize_quat_float(quat_mul(_qtilt(0.05), col90x))
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.055),
            0.05,
            0.1,
            q_tilted,
            floor["centre"],
            floor["size"],
            ident,
            0.01,
        )
        == 0.0
    )
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.055),
            0.05,
            0.1,
            q_tilted,
            floor["centre"],
            floor["size"],
            ident,
            0.0001,
        )
        is None
    )

    # 3. Verify _cone_has_sep_exact pre-filters skip Sturm work when tol >= 0
    #    (both l_min >= 0 at bc=0 and q_min at offset bc=(0.8, 0.3, 0.0)), while
    #    still calling _cone_has_sep_exact for a disjoint positive-tol tilted box
    #    and when tol < 0.
    cone_calls = 0
    orig_cone = worker_mod._cone_has_sep_exact

    def _spy_cone(*args, **kwargs):
        nonlocal cone_calls
        cone_calls += 1
        return orig_cone(*args, **kwargs)

    monkeypatch.setattr(worker_mod, "_cone_has_sep_exact", _spy_cone)
    qb_tilted = _normalize_quat_float((0.8, 0.3, 0.4, 0.2))
    deep = worker_mod._cylinder_box_contact_depth_exact(
        (0.0, 0.0, 0.0),
        0.5,
        0.5,
        ident,
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        qb_tilted,
        0.0,
    )
    assert deep is not None and deep > 0.4
    assert cone_calls == 0

    offset_hit = worker_mod._cylinder_box_contact_depth_exact(
        (0.0, 0.0, 0.0),
        0.5,
        0.5,
        ident,
        (0.8, 0.3, 0.0),
        (1.0, 1.0, 1.0),
        qb_tilted,
        0.0,
    )
    assert offset_hit == pytest.approx(0.37402913817999794, rel=1e-12, abs=0.0)
    assert cone_calls == 0

    # Disjoint tilted box inside r + tol enters _min_pen_circle, runs Sturm, and returns 0.0.
    disjoint_hit = worker_mod._cylinder_box_contact_depth_exact(
        (0.0, 0.0, 0.0),
        0.3,
        0.3,
        ident,
        (0.55, 0.55, 0.7),
        (0.6, 0.6, 0.6),
        qb_tilted,
        0.3,
    )
    assert disjoint_hit == 0.0
    assert cone_calls > 0

    # Negative tol disables the tol_q >= 0 pre-filters and still decides exact separation.
    cone_calls = 0
    neg_hit = worker_mod._cylinder_box_contact_depth_exact(
        (0.0, 0.0, 0.0),
        0.5,
        0.5,
        ident,
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        qb_tilted,
        -0.5,
    )
    assert neg_hit == pytest.approx(deep, rel=1e-12, abs=0.0)
    assert cone_calls > 0
    assert (
        worker_mod._cylinder_box_contact_depth_exact(
            (0.0, 0.0, 0.0),
            0.5,
            0.5,
            ident,
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            qb_tilted,
            -2.0,
        )
        is None
    )


def test_world_04_cutoff_repr_subnormal_bounds_and_pose_yaw():
    from livingproof_sim_gazebo import _robot_worker as worker_mod

    # 1. Oversized integer cutoff uses _safe_repr instead of hitting Python's 4300-digit limit.
    with pytest.raises(
        ValueError,
        match=r"Rangefinder sensor 'rf' requires finite numeric cutoff, got <int with 16610 bits>\.",
    ):
        worker_mod.compute_sensor_values(
            [
                {
                    "name": "rf",
                    "type": "rangefinder",
                    "link": None,
                    "local_pos": [0.0, 0.0, 0.0],
                    "local_quat": [1.0, 0.0, 0.0, 0.0],
                    "cutoff": 10**5000,
                }
            ],
            {},
            (0.0, 0.0, -9.81),
            (),
        )

    # 2. Odd subnormal half-extents use exact Fraction in pitched_ramp_corners and bounds checks.
    sub_ramp = {
        "name": "rp",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.0],
        "size": [5e-324, 5e-324, 5e-324],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    corners = realization.pitched_ramp_corners(sub_ramp)
    assert any(c[2] != 0.0 for c in corners)
    assert max(c[2] for c in corners) == pytest.approx(5e-324, abs=0.0)

    # Raised box at exact -1e-6 bottom minus 2.5e-324 exceeds float _EPS = 1e-6.
    raised_err = realization._world_04_geometry_problem(
        {
            "name": "st",
            "type": "box",
            "role": "step",
            "centre": [0.0, 0.0, -1e-6],
            "size": [1.0, 1.0, 5e-324],
        },
        2.0,
    )
    assert raised_err is not None
    assert "must stand on the floor" in raised_err
    assert "rounded from exact extent" in raised_err

    # Raised box just above exact wall_height - _BOUND_EPS is rejected consistently for odd/even subnormals,
    # while float-rounded 1e-6 - 1e-9 (strictly below exact limit) is accepted.
    for sz in (5e-324, 1e-323):
        top_err = realization._world_04_geometry_problem(
            {
                "name": "st-top",
                "type": "box",
                "role": "step",
                "centre": [0.0, 0.0, math.nextafter(1e-6 - 1e-9, math.inf)],
                "size": [1.0, 1.0, sz],
            },
            1e-6,
        )
        assert top_err is not None and "must be below wall_height" in top_err
        assert (
            realization._world_04_geometry_problem(
                {
                    "name": "st-below",
                    "type": "box",
                    "role": "step",
                    "centre": [0.0, 0.0, 1e-6 - 1e-9],
                    "size": [1.0, 1.0, sz],
                },
                1e-6,
            )
            is None
        )

    # Mixed sys.float_info.max + odd subnormal pitched ramps report corner overflow cleanly.

    for axis, centre in (
        ("x", [sys.float_info.max, 0.0, 0.0]),
        ("y", [0.0, sys.float_info.max, 0.0]),
        ("x", [0.0, 0.0, sys.float_info.max]),
    ):
        ovf_err = realization._world_04_geometry_problem(
            {
                "name": "r-ovf",
                "type": "box",
                "role": "ramp",
                "centre": centre,
                "size": [sys.float_info.max, 5e-324, 5e-324],
                "axis": axis,
                "pitch_deg": 45.0,
            },
            2.0,
        )
        assert ovf_err == "geometry 'r-ovf' (ramp) corners overflow finite floats"

    # Direct pitched_ramp_corners call with non-finite size stays non-finite instead of crashing.
    nan_corners = realization.pitched_ramp_corners(
        {
            "name": "r-nan",
            "type": "box",
            "role": "ramp",
            "centre": [0.0, 0.0, 0.0],
            "size": [math.nan, 5e-324, 5e-324],
            "axis": "x",
            "pitch_deg": 45.0,
        }
    )
    assert all(math.isnan(coord) for corner in nan_corners for coord in corner)

    # Raised box centered on z = 0 with thickness 5e-324 still satisfies floor and wall limits.
    assert (
        realization._world_04_geometry_problem(
            {
                "name": "st-zero",
                "type": "box",
                "role": "step",
                "centre": [0.0, 0.0, 0.0],
                "size": [1.0, 1.0, 5e-324],
            },
            2.0,
        )
        is None
    )

    # Stepped ramp whose step 1 exact z_lo (-2.5e-324) extends below decl_base (0) fails bounds.
    step_err = realization._world_04_geometry_problem(
        {
            "name": "sr",
            "type": "steps",
            "role": "ramp",
            "centre": [0.0, 0.0, 5e-324],
            "size": [1.0, 1.0, 1e-323],
            "axis": "x",
            "steps": 2,
            "uphill": "+",
        },
        2.0,
    )
    assert step_err is not None and "deviate from declared bounds" in step_err

    # 3. realization._pose normalizes finite yaw_deg into [-pi, pi] without -0.0.
    assert realization._pose([0.0, 0.0, 0.0], 450.0) == (
        f"0.0 0.0 0.0 0 0 {math.radians(90.0)!r}"
    )
    assert realization._pose([0.0, 0.0, 0.0], -360.0) == "0.0 0.0 0.0 0 0 0.0"
    assert realization._pose([0.0, 0.0, 0.0], -5e-324) == "0.0 0.0 0.0 0 0 0.0"
    assert realization._pose([0.0, 0.0, 0.0], -1e-322) == "0.0 0.0 0.0 0 0 0.0"
    huge_pose_yaw = float(realization._pose([0.0, 0.0, 0.0], 1e308).split()[-1])
    assert -math.pi <= huge_pose_yaw <= math.pi
    assert huge_pose_yaw == pytest.approx(
        math.radians(math.remainder(1e308, 360.0)), abs=0.0
    )


def test_world_04_exact_pitched_ramp_and_span_bounds() -> None:
    # 1. Pitched ramp max_z with subnormal thickness strictly below wall_height - 1e-9 passes.
    assert (
        realization._world_04_geometry_problem(
            {
                "name": "r-sub-top",
                "type": "box",
                "role": "ramp",
                "centre": [0.0, 0.0, 1.749999999],
                "size": [1.0, 1.0, 5e-324],
                "axis": "x",
                "pitch_deg": 30.0,
            },
            2.0,
        )
        is None
    )

    # Normal-dimension pitched ramps whose exact min_z >= -1e-6 pass on both axes.
    for axis, centre in (
        ("x", [0.0, 0.0, 0.999999]),
        ("y", [0.0, 0.999999, 0.999999]),
    ):
        assert (
            realization._world_04_geometry_problem(
                {
                    "name": f"r-min-ok-{axis}",
                    "type": "box",
                    "role": "ramp",
                    "centre": centre,
                    "size": [2.80842712474619, 1.0, 0.02],
                    "axis": axis,
                    "pitch_deg": 45.0,
                },
                10.0,
            )
            is None
        )

    # Normal-dimension pitched ramp whose exact min_z < -1e-6 is rejected even if float rounds up.
    for axis, pitch_deg in (("x", 45.0), ("x", -45.0), ("y", 45.0), ("y", -45.0)):
        min_err = realization._world_04_geometry_problem(
            {
                "name": f"r-min-bad-{axis}-{pitch_deg}",
                "type": "box",
                "role": "ramp",
                "centre": [0.0, 0.0, 9.999998999999997],
                "size": [28.264271247461895, 1.0, 0.02],
                "axis": axis,
                "pitch_deg": pitch_deg,
            },
            100.0,
        )
        assert min_err is not None
        assert "extends below floor" in min_err
        assert "rounded from exact extent" in min_err

    # Pitched ramp whose exact max_z >= wall_height - 1e-9 is rejected for both axes and pitch signs.
    for axis, pitch_deg in (("x", 30.0), ("x", -30.0), ("y", 30.0), ("y", -30.0)):
        max_err = realization._world_04_geometry_problem(
            {
                "name": f"r-max-bad-{axis}-{pitch_deg}",
                "type": "box",
                "role": "ramp",
                "centre": [0.0, 0.0, 1.749999999],
                "size": [1.0, 1.0, 1e-15],
                "axis": axis,
                "pitch_deg": pitch_deg,
            },
            2.0,
        )
        assert max_err is not None
        assert "must be below wall_height" in max_err

    # 2. _span_exact_if_needed falls back to Fraction when centre +/- half rounds or overflows.
    lo_round, hi_round = realization._span_exact_if_needed(1e7, 1e-4)
    assert isinstance(lo_round, Fraction) and isinstance(hi_round, Fraction)
    assert lo_round == Fraction(1e7) - Fraction(1e-4) / 2
    assert hi_round == Fraction(1e7) + Fraction(1e-4) / 2

    lo_ovf, hi_ovf = realization._span_exact_if_needed(sys.float_info.max, 1e295)
    assert isinstance(lo_ovf, Fraction) and isinstance(hi_ovf, Fraction)
    assert not math.isfinite(realization._fraction_to_float(hi_ovf))

    tiny_err = realization._world_04_geometry_problem(
        {
            "name": "box-tiny-rounded",
            "type": "box",
            "role": "step",
            "centre": [0.0, 0.0, 1e-6 + 1e-16],
            "size": [1.0, 1.0, 1e-16],
        },
        2.0,
    )
    assert tiny_err is not None
    assert "must stand on the floor" in tiny_err
    assert "rounded from exact extent" in tiny_err

    # Stepped ramps whose float-rounded SDF boxes have gaps exceeding 1e-6 * run are rejected.
    for uphill in ("+", "-"):
        for cx, sx in ((1e7, 1e-4), (1e5, 1e-6)):
            gap_err = realization._world_04_geometry_problem(
                {
                    "name": f"sr-gap-{uphill}",
                    "type": "steps",
                    "role": "ramp",
                    "centre": [cx, 0.0, 0.1],
                    "size": [sx, 1.0, 0.2],
                    "axis": "x",
                    "steps": 2,
                    "uphill": uphill,
                },
                1.0,
            )
            assert gap_err is not None
            assert (
                "steps overlap or separate" in gap_err
                or "deviate from declared bounds" in gap_err
            )

    # Raised box and stepped ramp whose exact top is strictly below wall_height - 1e-9 pass.
    for role in ("threshold", "coaming", "obstacle", "step"):
        assert (
            realization._world_04_geometry_problem(
                {
                    "name": f"box-{role}",
                    "type": "box",
                    "role": role,
                    "centre": [0.0, 0.0, 0.999999999500001],
                    "size": [1.0, 1.0, 1.9999999989999977],
                },
                2.0,
            )
            is None
        )
    assert (
        realization._world_04_geometry_problem(
            {
                "name": "sr-top-ok",
                "type": "steps",
                "role": "ramp",
                "centre": [0.0, 0.0, 0.999999999500001],
                "size": [1.0, 1.0, 1.9999999989999977],
                "axis": "x",
                "steps": 2,
                "uphill": "+",
            },
            2.0,
        )
        is None
    )


def test_pitched_ramp_corners_exact_cancellation_and_zero_quat() -> None:
    # Direct _pitched_ramp_corners_exact treats zero quaternions as identity instead of dividing by zero.
    for zero_q in ((0.0, 0.0, 0.0, 0.0), (-0.0, 0.0, -0.0, 0.0)):
        corners_f = realization._pitched_ramp_corners_exact(
            [2.0, 4.0, 6.0], zero_q, (1.0, -2.0, 3.0)
        )
        assert corners_f is not None
        got = sorted(tuple(float(v) for v in corner) for corner in corners_f)
        expected = sorted(
            (1.0 + sx, -2.0 + sy, 3.0 + sz)
            for sx in (-1.0, 1.0)
            for sy in (-2.0, 2.0)
            for sz in (-3.0, 3.0)
        )
        assert got == expected

    # Cancelling pitched ramps match exact rational rotation instead of flipping sign in float64.
    for size, axis, pitch_deg in (
        ([1.7e308, 1.0, 1.7e308], "x", 45.0),
        ([1.7e308, 1.0, 1.7e308], "y", -45.0),
        ([1e5, 1.0, 1e5], "x", 45.0),
        ([1e5, 1.0, 1e5], "x", -45.0),
        ([1e5, 1.0, 1e5], "y", 45.0),
        ([1e5, 1.0, 1e5], "y", -45.0),
    ):
        geom = {
            "name": "r-cancel",
            "type": "box",
            "role": "ramp",
            "centre": [0.0, 0.0, 0.0],
            "size": size,
            "axis": axis,
            "pitch_deg": pitch_deg,
        }
        local_size, _, quat = realization.pitched_ramp_box(geom)
        exact = realization._pitched_ramp_corners_exact(
            local_size, quat, (0.0, 0.0, 0.0)
        )
        assert exact is not None
        expected_corners = [
            tuple(realization._fraction_to_float(coord) for coord in corner)
            for corner in exact
        ]
        assert realization.pitched_ramp_corners(geom) == expected_corners

    # Translation cancellation near zero also matches exact rational corners.
    geom_trans = {
        "name": "r-trans-cancel",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.9330127018922193],
        "size": [2.0, 1.0, 1.0],
        "axis": "x",
        "pitch_deg": 30.0,
    }
    ls, _, q = realization.pitched_ramp_box(geom_trans)
    exact_t = realization._pitched_ramp_corners_exact(
        ls, q, (0.0, 0.0, 0.9330127018922193)
    )
    assert exact_t is not None
    assert realization.pitched_ramp_corners(geom_trans) == [
        tuple(realization._fraction_to_float(coord) for coord in corner)
        for corner in exact_t
    ]

    # Nonzero tiny subnormal quaternions rotate exactly without underflow, and non-finite inputs return None.
    sub_corners = realization._pitched_ramp_corners_exact(
        [2.0, 4.0, 6.0], (0.0, 5e-324, 0.0, 0.0), (0.0, 0.0, 0.0)
    )
    assert sub_corners is not None
    # First local corner (-1, -2, -3) rotated 180 deg around +x becomes (-1, +2, +3).
    assert tuple(float(v) for v in sub_corners[0]) == (-1.0, 2.0, 3.0)
    assert sorted(tuple(float(v) for v in corner) for corner in sub_corners) == sorted(
        (sx, sy, sz) for sx in (-1.0, 1.0) for sy in (-2.0, 2.0) for sz in (-3.0, 3.0)
    )
    assert (
        realization._pitched_ramp_corners_exact(
            [math.nan, 1.0, 1.0], (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        )
        is None
    )

    # Even subnormals and large centres also route through exact rational corners.
    even_sub = math.ldexp(2.0, -1056)
    for centre, size in (
        ([0.0, 0.0, 0.0], [even_sub, 1.0, even_sub]),
        ([2e6, 0.0, 0.0], [2.0, 1.0, 1.0]),
    ):
        geom_edge = {
            "name": "r-edge",
            "type": "box",
            "role": "ramp",
            "centre": centre,
            "size": size,
            "axis": "x",
            "pitch_deg": 45.0,
        }
        ls_e, _, q_e = realization.pitched_ramp_box(geom_edge)
        exact_e = realization._pitched_ramp_corners_exact(ls_e, q_e, tuple(centre))
        assert exact_e is not None
        assert realization.pitched_ramp_corners(geom_edge) == [
            tuple(realization._fraction_to_float(coord) for coord in corner)
            for corner in exact_e
        ]


def test_world_04_exact_wall_limit_bounds():
    """Exact wall_height - _BOUND_EPS avoids float64 rounding false rejects and accepts."""
    # At wh = 1e7 and 2**24, nextafter(wh, 0.0) is 1.86e-9 below wh (> 1e-9),
    # yet float64 wh - 1e-9 rounds down to nextafter(wh, 0.0).
    for wh in (10_000_000.0, float(2**24)):
        top = math.nextafter(wh, 0.0)
        assert realization._at_or_above_wall_limit(top, wh) is False
        assert realization._at_or_above_wall_limit(wh, wh) is True
        assert (
            realization._world_04_geometry_problem(
                {
                    "name": "obs-ok",
                    "type": "box",
                    "role": "obstacle",
                    "centre": [0.0, 0.0, 0.5 * top],
                    "size": [1.0, 1.0, top],
                },
                wh,
            )
            is None
        )
        assert (
            realization._world_04_geometry_problem(
                {
                    "name": "steps-ok",
                    "type": "steps",
                    "role": "ramp",
                    "centre": [0.0, 0.0, 0.5 * top],
                    "size": [2.0, 1.0, top],
                    "axis": "x",
                    "steps": 2,
                    "uphill": "+",
                },
                wh,
            )
            is None
        )
        assert realization._place_z_problem(top, "pose 'p'", wh) is None
        assert (
            realization._world_04_places_problem(
                [
                    {
                        "name": "reg",
                        "type": "region",
                        "x": [0.0, 1.0],
                        "y": [0.0, 1.0],
                        "z": top,
                    }
                ],
                wh,
            )
            is None
        )

    # At wh = 1.0, float64 1.0 - 1e-9 rounds UP by +2.83e-17 above exact limit.
    # Reject at exact round-up value and accept one ULP below.
    round_up = 1.0 - 1e-9
    one_below = math.nextafter(round_up, 0.0)
    assert realization._at_or_above_wall_limit(round_up, 1.0) is True
    assert realization._at_or_above_wall_limit(one_below, 1.0) is False
    assert realization._place_z_problem(round_up, "pose 'p'", 1.0) is not None
    assert realization._place_z_problem(one_below, "pose 'p'", 1.0) is None
    assert (
        realization._world_04_places_problem(
            [
                {
                    "name": "reg",
                    "type": "region",
                    "x": [0.0, 1.0],
                    "y": [0.0, 1.0],
                    "z": round_up,
                }
            ],
            1.0,
        )
        is not None
    )
    assert (
        realization._world_04_places_problem(
            [
                {
                    "name": "reg",
                    "type": "region",
                    "x": [0.0, 1.0],
                    "y": [0.0, 1.0],
                    "z": one_below,
                }
            ],
            1.0,
        )
        is None
    )

    # Pitched ramp max_z uses the exact limit in both directions:
    # - At wh = 10_000_000.0, float64 rejects max_z (clearance 1.78e-9 > 1e-9), exact accepts.
    # - At wh = 1.0, float64 accepts max_z (2.83e-17 above exact 1.0 - 1e-9), exact rejects.
    top_10m = math.nextafter(10_000_000.0, 0.0)
    ramp_ok = {
        "name": "ramp-exact-ok",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, top_10m - 0.5],
        "size": [1.0, 1.0, 1.0],
        "axis": "x",
        "pitch_deg": 1e-8,
    }
    assert realization._world_04_geometry_problem(ramp_ok, 10_000_000.0) is None
    ramp_high = {
        "name": "ramp-exact-high",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, round_up - 0.5],
        "size": [1e-16, 1.0, 1.0],
        "axis": "x",
        "pitch_deg": 1e-8,
    }
    high_err = realization._world_04_geometry_problem(ramp_high, 1.0)
    assert high_err is not None and "must be below wall_height" in high_err

    # Omitted region z against exact boundary: wh == 1e-9 is rejected, nextafter(1e-9, inf) is accepted.
    assert (
        realization._world_04_places_problem(
            [{"name": "reg", "type": "region", "x": [0.0, 1.0], "y": [0.0, 1.0]}],
            1e-9,
        )
        == "place 'reg' z 0.0 must be below wall_height 1e-09"
    )
    assert (
        realization._world_04_places_problem(
            [{"name": "reg", "type": "region", "x": [0.0, 1.0], "y": [0.0, 1.0]}],
            math.nextafter(1e-9, math.inf),
        )
        is None
    )


def test_near_parallel_wheel_xy_circle_and_exact_cone_filter() -> None:
    from unittest.mock import patch

    import livingproof_sim_gazebo._robot_worker as worker_mod

    s = math.sin(math.pi / 4.0)
    c = math.cos(math.pi / 4.0)
    sp_c, sp_s = math.cos(0.37 / 2.0), math.sin(0.37 / 2.0)
    floor = [
        {
            "name": "floor",
            "type": "box",
            "role": "floor",
            "centre": [0.0, 0.0, -0.05],
            "size": [10.0, 10.0, 0.1],
        }
    ]
    wheel_col = [
        {
            "name": "w",
            "link": "l",
            "shape": "cylinder",
            "params": {"radius": 0.1, "length": 0.05},
            "local_pos": [0.0, 0.0, 0.0],
            "local_quat": [c, s, 0.0, 0.0],
        }
    ]

    # 1. Horizontal and spinning wheels at 10 mm depth stay on the float64 fast path.
    for lquat in ([1.0, 0.0, 0.0, 0.0], [sp_c, 0.0, sp_s, 0.0]):
        lstate = {"l": {"pos": [0.0, 0.0, 0.090], "quat": lquat}}
        with patch.object(
            worker_mod,
            "_cylinder_box_contact_depth_from_fractions",
            side_effect=AssertionError("unexpected exact fallback"),
        ):
            got = worker_mod.compute_collider_contacts(wheel_col, lstate, floor)
        assert len(got) == 1
        assert got[0]["geom_a"] == "floor" and got[0]["geom_b"] == "w"
        assert got[0]["depth"] == pytest.approx(0.01, rel=1e-11, abs=1e-12)

    # 2. At 1 mm depth on a 10x10 floor (circle_err > 1e-10 * 0.001), exact SAT runs
    #    with zero Sturm root-isolation calls thanks to the exact quadratic cone filter.
    for lquat in ([1.0, 0.0, 0.0, 0.0], [sp_c, 0.0, sp_s, 0.0]):
        lstate = {"l": {"pos": [0.0, 0.0, 0.099], "quat": lquat}}
        with patch.object(
            worker_mod,
            "_sturm_count_open",
            side_effect=AssertionError("unexpected Sturm call"),
        ):
            got = worker_mod.compute_collider_contacts(wheel_col, lstate, floor)
        assert len(got) == 1
        assert got[0]["depth"] == pytest.approx(0.001, rel=1e-11, abs=1e-12)

    # 3. Near-parallel cross_norm <= 1e-9 wheel cleanly separates, escalates on grazing,
    #    and escalates when circle_err dominates best depth.
    ang = math.pi / 2.0 + 2e-12
    q_near = (math.cos(ang / 2.0), math.sin(ang / 2.0), 0.0, 0.0)
    gn = worker_mod._normalize_quat_float(q_near)
    baxes = tuple(
        worker_mod.quat_rotate(worker_mod.quat_conj(gn), a)
        for a in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )
    sep_bc = worker_mod.quat_rotate(worker_mod.quat_conj(gn), (0.0, 0.0, 0.20))
    assert (
        worker_mod._cylinder_box_contact_depth_scaled(
            0.1, 0.025, sep_bc, (1.0, 1.0, 0.05), baxes, 1e-6, exact_quats=False
        )
        is None
    )
    # Place along cylinder-frame y including half_len * sin(2e-12) so baxes[2] grazes -1e-6.
    graze_bc = (0.0, 0.150001 + 5e-14, 0.0)
    assert (
        worker_mod._cylinder_box_contact_depth_scaled(
            0.1, 0.025, graze_bc, (1.0, 1.0, 0.05), baxes, 1e-6, exact_quats=False
        )
        is worker_mod._CYL_OVERFLOW
    )
    shallow_bc = worker_mod.quat_rotate(worker_mod.quat_conj(gn), (0.0, 0.0, 0.149))
    with patch.object(
        worker_mod, "_min_pen_on_circle", wraps=worker_mod._min_pen_on_circle
    ) as spy_circle:
        assert (
            worker_mod._cylinder_box_contact_depth_scaled(
                0.1, 0.025, shallow_bc, (5.0, 5.0, 0.05), baxes, 1e-6, exact_quats=False
            )
            is worker_mod._CYL_OVERFLOW
        )
    assert spy_circle.call_count >= 1

    # 4. _min_pen_on_circle retains cusp cuts below 1e-12 * vec_scale and narrow-arc
    #    endpoints so tiny-tilt high-aspect boxes stay within circle_err of p(caxis).
    hb2 = 500000.0
    hb_n1 = (8.249888704493291e-07, 9.506988641613799e-07, hb2)
    th_s1 = 2.2009
    tilt1 = 0.99e-12 / max(abs(math.sin(th_s1)), abs(math.cos(th_s1)))
    ha1 = 0.5 * tilt1
    qb1 = (
        math.cos(ha1),
        math.sin(ha1) * math.cos(th_s1),
        math.sin(ha1) * math.sin(th_s1),
        0.0,
    )
    box_n1 = {
        "name": "b",
        "type": "box",
        "centre": [0.0, 0.0, 0.0],
        "size": [2.0 * hb_n1[0], 2.0 * hb_n1[1], 2.0 * hb_n1[2]],
        "quat": list(qb1),
    }
    r1, hl1 = 350.0, 501000.0
    fd1 = worker_mod._cylinder_box_contact_depth(
        (0.0, 0.0, 0.0), r1, hl1, (1.0, 0.0, 0.0, 0.0), box_n1, tol=1e-6
    )
    axes_n1 = tuple(
        worker_mod.quat_rotate(worker_mod._normalize_quat_float(qb1), a)
        for a in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )
    cn1 = math.hypot(axes_n1[2][0], axes_n1[2][1])
    cax1 = (-axes_n1[2][1] / cn1, axes_n1[2][0] / cn1, 0.0)
    p_cax1 = worker_mod._cylinder_box_penetration(
        cax1, (0.0, 0.0, 0.0), axes_n1, hb_n1, r1, hl1
    )
    cerr1 = (
        256.0
        * worker_mod._FLOAT64_EPS
        * max(sum(hb_n1), r1 + hl1, max(*hb_n1, r1, hl1, 1e-6))
    )
    assert fd1 is not None and fd1 - p_cax1 <= cerr1

    hb_n2 = (3.678e-7, 9.162e-8, 500000.0)
    bc_n2 = (-2.803e-7, 4.645e-9, 0.0)
    th_s2, tilt2 = 1.3737, 9.836e-13
    ha2 = 0.5 * tilt2
    qb2 = (
        math.cos(ha2),
        math.sin(ha2) * math.cos(th_s2),
        math.sin(ha2) * math.sin(th_s2),
        0.0,
    )
    axes_n2 = tuple(
        worker_mod.quat_rotate(worker_mod._normalize_quat_float(qb2), a)
        for a in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    )
    cn2 = math.hypot(axes_n2[2][0], axes_n2[2][1])
    cax2 = (-axes_n2[2][1] / cn2, axes_n2[2][0] / cn2, 0.0)
    cand2 = worker_mod._min_pen_on_circle(
        (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), bc_n2, axes_n2, hb_n2, 0.0, 500000.0
    )
    p_cax2 = worker_mod._cylinder_box_penetration(
        cax2, bc_n2, axes_n2, hb_n2, 0.0, 500000.0
    )
    cerr2 = (
        256.0 * worker_mod._FLOAT64_EPS * max(sum(hb_n2), 500000.0, math.hypot(*bc_n2))
    )
    assert cand2 - p_cax2 <= cerr2


def test_stepped_ramp_realized_z_bounds_and_flat_underside_normal():
    from livingproof_sim_gazebo import _robot_worker as worker_mod

    # 1. Realized top step rounding above wall_height - _BOUND_EPS when decl_top passes.
    top_ramp = {
        "name": "sr-top",
        "type": "steps",
        "role": "ramp",
        "centre": [0.0, 0.0, 3.5],
        "size": [1.0, 1.0, 7.0],
        "axis": "x",
        "steps": 25,
        "uphill": "+",
    }
    err_top = realization._world_04_geometry_problem(top_ramp, 7.000000001)
    assert err_top == (
        "geometry 'sr-top' (ramp) top z = 7.000000000000001 must be below "
        "wall_height 7.000000001"
    )
    assert realization._world_04_geometry_problem(top_ramp, 7.000000002) is None

    # 2. Realized step bottom rounding outside +/-_EPS when decl_base passes.
    neg_bottom_ramp = {
        "name": "sr-neg-floor",
        "type": "steps",
        "role": "ramp",
        "centre": [0.0, 0.0, -5e-7],
        "size": [1.0, 1.0, 1e-6],
        "axis": "x",
        "steps": 2,
        "uphill": "+",
    }
    err_neg = realization._world_04_geometry_problem(neg_bottom_ramp, 10.0)
    assert err_neg == (
        "geometry 'sr-neg-floor' (ramp) must stand on the floor "
        "(bottom at z = 0, got -1e-06 (rounded from exact extent))"
    )

    pos_bottom_ramp = {
        "name": "sr-pos-floor",
        "type": "steps",
        "role": "ramp",
        "centre": [0.0, 0.0, 6e-6],
        "size": [1.0, 1.0, 1e-5],
        "axis": "x",
        "steps": 5,
        "uphill": "+",
    }
    err_pos = realization._world_04_geometry_problem(pos_bottom_ramp, 10.0)
    assert err_pos == (
        "geometry 'sr-pos-floor' (ramp) must stand on the floor "
        "(bottom at z = 0, got 1.0000000000000002e-06)"
    )

    # Horizontal under-reach (realized steps shrink strictly inside declared bounds).
    shrink_ramp = {
        "name": "sr-shrink",
        "type": "steps",
        "role": "ramp",
        "centre": [1e8, 0.0, 0.5],
        "size": [0.01, 1.0, 1.0],
        "axis": "x",
        "steps": 4,
        "uphill": "+",
    }
    assert (
        realization._world_04_geometry_problem(shrink_ramp, 2.0)
        == "geometry 'sr-shrink' (ramp) steps deviate from declared bounds in floating point"
    )

    valid_ramp = {**top_ramp, "name": "sr-ok"}
    assert realization._world_04_geometry_problem(valid_ramp, 10.0) is None

    # 3. _surface_normal_at ignores flat walkable slabs strictly above the query point.
    ramp = {
        "name": "ramp-under-slab",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.001],
        "size": [2.0, 1.0, 0.004],
        "axis": "x",
        "pitch_deg": 20.0,
    }
    theta = math.radians(20.0)
    pt = [-0.0013 * math.sin(theta), 0.0, 0.001 + 0.0013 * math.cos(theta)]
    expected_normal = (-math.sin(theta), 0.0, math.cos(theta))
    for role in ("step", "floor", "ramp"):
        if role == "ramp":
            thin_slab_above = {
                "name": "thin-slab-above-ramp",
                "type": "steps",
                "role": "ramp",
                "centre": [0.0, 0.0, pt[2] + 0.0004],
                "size": [2.0, 2.0, 0.0004],
                "axis": "x",
                "uphill": "+",
                "steps": 1,
            }
        else:
            thin_slab_above = {
                "name": f"thin-slab-above-{role}",
                "type": "box",
                "role": role,
                "centre": [0.0, 0.0, pt[2] + 0.0004],
                "size": [2.0, 2.0, 0.0004],
            }
        normal = realization._surface_normal_at(pt, [ramp, thin_slab_above], 0.1)
        assert all(
            math.isclose(a, b, abs_tol=1e-12) for a, b in zip(normal, expected_normal)
        )
        # Exact bottom and top boundaries still return +z.
        slab_bottom = thin_slab_above["centre"][2] - 0.0002
        slab_top = thin_slab_above["centre"][2] + 0.0002
        for boundary_z in (slab_bottom, slab_top, slab_top + 0.0001):
            assert realization._surface_normal_at(
                [0.0, 0.0, boundary_z], [ramp, thin_slab_above], 0.1
            ) == (0.0, 0.0, 1.0)
        # Point inside the flat slab top band still lifts vertically.
        inside_pt = [0.0, 0.0, thin_slab_above["centre"][2]]
        assert realization._surface_normal_at(
            inside_pt, [ramp, thin_slab_above], 0.1
        ) == (0.0, 0.0, 1.0)

    # 4. _robot_worker reuses realization._fraction_to_float.
    assert worker_mod._fraction_to_float is realization._fraction_to_float


def test_start_pose_rejects_invalid_direct_caller_inputs(tmp_path):
    from collections import UserString
    from decimal import Decimal
    from fractions import Fraction

    class _FloatSub(float):
        pass

    class _IntSub(int):
        pass

    xml = """<mujoco model="sp-check">
      <worldbody>
        <body name="base" pos="0 0 0.5">
          <freejoint name="root"/>
          <geom name="g" type="sphere" size="0.1" mass="1"/>
        </body>
      </worldbody>
    </mujoco>"""
    xml_path = tmp_path / "bot.xml"
    xml_bytes = xml.encode("utf-8")
    xml_path.write_bytes(xml_bytes)
    model = {
        "format": "mjcf",
        "path": str(xml_path),
        "sha256": hashlib.sha256(xml_bytes).hexdigest(),
        "base_body": "base",
        "control_dt_s": 0.02,
        "actuators": [],
        "sensors": [],
    }
    for bad_pose in (
        "123",
        UserString("123"),
        b"123",
        bytearray(b"123"),
        memoryview(b"123"),
        range(3),
        {"x": 0.0, "y": 0.0, "z": 0.0},
        {0.0, 1.0, 2.0},
        (1.0, 2.0),
        (1.0, 2.0, 0.0, 0.0, 0.0),
        (True, 0.0, 0.0),
        ("1.0", 0.0, 0.0),
        (Decimal("1.0"), 0.0, 0.0),
        (Fraction(1, 2), 0.0, 0.0),
        (_IntSub(1), 0.0, 0.0),
        (_FloatSub(1.0), 0.0, 0.0),
        (10**5000, 0.0, 0.0),
    ):
        with pytest.raises(ValueError, match="start_pose"):
            translate_robot(model, start_pose=bad_pose)


def test_sensor_exact_fallbacks_and_rangefinder_direction_uncertainty():
    from unittest.mock import patch

    from livingproof_sim_gazebo import _robot_worker as worker_mod

    zero3 = [0.0, 0.0, 0.0]
    ident = [1.0, 0.0, 0.0, 0.0]
    base_state = {
        "pos": zero3,
        "quat": ident,
        "linvel": zero3,
        "angvel": zero3,
        "linacc": zero3,
    }

    # 1. framepos without ref: rotated-offset cancellation, collapsed normal lquat,
    #    subnormal lquat, and simple offset cancellation.
    lq = (0.6, 0.0, 0.8, 0.0)
    lp = (0.0, 0.0, 1e20)
    off_ex = worker_mod._frame_off_exact(lq, lp)
    lpos_cancel = (-float(off_ex[0]), 0.0, -float(off_ex[2]))
    expected_fp = [
        realization._fraction_to_float(v)
        for v in worker_mod._frame_pos_exact(lpos_cancel, off_ex)
    ]
    got = worker_mod.compute_sensor_values(
        [
            {
                "name": "fp_rot",
                "type": "framepos",
                "link": "b",
                "local_pos": list(lp),
                "local_quat": ident,
            },
            {
                "name": "fp_collapse",
                "type": "framepos",
                "link": "b_col",
                "local_pos": [0.0, 0.0, 1e30],
                "local_quat": ident,
            },
            {
                "name": "fp_sub",
                "type": "framepos",
                "link": "b_sub",
                "local_pos": [0.0, 0.0, 1.0],
                "local_quat": ident,
            },
            {
                "name": "fp_simple",
                "type": "framepos",
                "link": "b_simple",
                "local_pos": [0.0, 0.0, 1e20],
                "local_quat": ident,
            },
        ],
        {
            "b": {**base_state, "pos": list(lpos_cancel), "quat": list(lq)},
            "b_col": {**base_state, "quat": [1e200, 1e-125, 0.0, 0.0]},
            "b_sub": {**base_state, "quat": [1e-320, 2e-320, 0.0, 0.0]},
            "b_simple": {
                **base_state,
                "pos": [-1e20, 0.0, 0.0],
                "quat": [0.7, 0.0, 0.7, 0.0],
            },
        },
        (0.0, 0.0, -9.81),
    )
    assert got["fp_rot"] == expected_fp
    assert got["fp_collapse"] == [0.0, -2e-295, 1e30]
    assert got["fp_sub"] == [0.0, -0.8, -0.6]
    assert got["fp_simple"] == [0.0, 0.0, 0.0]

    # 2. framelinvel without ref: rotated-offset and cross-product cancellation.
    lp_lv = (0.0, 0.0, 1e16)
    ang_lv = (0.0, 1.0, 0.0)
    vel_off_ex = worker_mod._cross_exact(
        (Fraction(0), Fraction(1), Fraction(0)),
        worker_mod._frame_off_exact(lq, lp_lv),
    )
    lvel_cancel = (-float(vel_off_ex[0]), 0.0, -float(vel_off_ex[2]))
    expected_lv_rot = [
        realization._fraction_to_float(Fraction(lvel_cancel[i]) + vel_off_ex[i])
        for i in range(3)
    ]
    lp_cross = (0.0, 1e16, 1e16)
    ang_cross = (0.0, 1.0, 1.0 + 2.0**-51)
    expected_lv_cross = [
        realization._fraction_to_float(v)
        for v in worker_mod._cross_exact(
            tuple(Fraction(v) for v in ang_cross),
            tuple(Fraction(v) for v in lp_cross),
        )
    ]
    got_lv = worker_mod.compute_sensor_values(
        [
            {
                "name": "lv_rot",
                "type": "framelinvel",
                "link": "b",
                "local_pos": list(lp_lv),
                "local_quat": ident,
            },
            {
                "name": "lv_cross",
                "type": "framelinvel",
                "link": "b_cross",
                "local_pos": list(lp_cross),
                "local_quat": ident,
            },
            {
                "name": "vel_rot",
                "type": "velocimeter",
                "link": "b",
                "local_pos": list(lp_lv),
                "local_quat": ident,
            },
        ],
        {
            "b": {
                **base_state,
                "quat": list(lq),
                "linvel": list(lvel_cancel),
                "angvel": list(ang_lv),
            },
            "b_cross": {**base_state, "angvel": list(ang_cross)},
        },
        (0.0, 0.0, -9.81),
    )
    assert got_lv["lv_rot"] == expected_lv_rot
    assert got_lv["lv_cross"] == expected_lv_cross
    exp_vel_rot = worker_mod._rotate_by_inv_quat_exact(
        worker_mod._frame_quat_exact(lq, tuple(ident)),
        tuple(Fraction(lvel_cancel[i]) + vel_off_ex[i] for i in range(3)),
    )
    assert got_lv["vel_rot"] == exp_vel_rot

    # 3. framelinvel with ref: lv_diff + cor cancellation with exact poses & identity quats.
    base_z = 1.0 + 1e-10
    ref_wy = 1e20
    base_vx = float(Fraction(base_z) * Fraction(ref_wy))
    cor_ex = worker_mod._cross_exact(
        (Fraction(0), Fraction(0), Fraction(base_z)),
        (Fraction(0), Fraction(ref_wy), Fraction(0)),
    )
    expected_ref_lv = [
        realization._fraction_to_float(Fraction(base_vx if i == 0 else 0) + cor_ex[i])
        for i in range(3)
    ]
    got_ref_lv = worker_mod.compute_sensor_values(
        [
            {
                "name": "lv_ref",
                "type": "framelinvel",
                "link": "b1",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": {"link": "r1", "local_pos": zero3, "local_quat": ident},
            },
            {
                "name": "lv_ref2",
                "type": "framelinvel",
                "link": "b2",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": {"link": "r2", "local_pos": zero3, "local_quat": ident},
            },
        ],
        {
            "b1": {
                **base_state,
                "pos": [0.0, 0.0, base_z],
                "linvel": [base_vx, 0.0, 0.0],
            },
            "r1": {**base_state, "angvel": [0.0, ref_wy, 0.0]},
            "b2": {
                **base_state,
                "pos": [0.0, 0.0, 1.0 + 2.0**-52],
                "linvel": [1e16 + 4.0, 0.0, 0.0],
            },
            "r2": {**base_state, "angvel": [0.0, 1e16 + 2.0, 0.0]},
        },
        (0.0, 0.0, -9.81),
    )
    assert got_ref_lv["lv_ref"] == expected_ref_lv
    exp_ref2 = worker_mod._cross_exact(
        (Fraction(0), Fraction(0), Fraction(1.0 + 2.0**-52)),
        (Fraction(0), Fraction(1e16 + 2.0), Fraction(0)),
    )
    assert got_ref_lv["lv_ref2"] == [
        realization._fraction_to_float(
            Fraction(1e16 + 4.0 if i == 0 else 0) + exp_ref2[i]
        )
        for i in range(3)
    ]

    # 4. rangefinder: O(1) unit-scale quat_mul cancellation, collapsed normal local_quat,
    #    subnormal local_quat, and non-grazing rotated fast path.
    grazing_box = [
        {
            "name": "g",
            "type": "box",
            "centre": [0.0, 0.5 + 1e-15, 10.0],
            "size": [10.0, 1.0, 1.0],
        }
    ]
    got_rf_cancel = worker_mod.compute_sensor_values(
        [
            {
                "name": "rf_o1",
                "type": "rangefinder",
                "link": "b",
                "local_pos": zero3,
                "local_quat": [
                    1.0,
                    -0.925068631523111,
                    0.46906727495406275,
                    0.7831949055705778,
                ],
            }
        ],
        {
            "b": {
                **base_state,
                "quat": [
                    1.0,
                    0.9250686315231109,
                    -0.46906727495406275,
                    -0.7831949055705778,
                ],
            }
        },
        (0.0, 0.0, -9.81),
        grazing_box,
    )
    assert got_rf_cancel["rf_o1"] == [-1.0]

    far_box = [
        {
            "name": "far",
            "type": "box",
            "centre": [0.0, -0.5, 1e25],
            "size": [1.0, 1.0, 1.0],
        }
    ]
    rf_col_spec = {
        "name": "rf_col",
        "type": "rangefinder",
        "link": "b",
        "local_pos": zero3,
        "local_quat": [1e200, 1e-125, 0.0, 0.0],
    }
    got_rf_col = worker_mod.compute_sensor_values(
        [rf_col_spec, {**rf_col_spec, "name": "rf_col_cut", "cutoff": 100.0}],
        {"b": {**base_state, "pos": [0.0, 1e-300, 0.0]}},
        (0.0, 0.0, -9.81),
        far_box,
    )
    assert got_rf_col["rf_col"] == [1e25]
    assert got_rf_col["rf_col_cut"] == [100.0]

    sub_lq = [1e-322, 1.5e-322, 0.0, 0.0]
    wall_box = [
        {
            "name": "w",
            "type": "box",
            "centre": [0.0, -12.0, -5.0],
            "size": [2.0, 2.0, 2.0],
        }
    ]
    exp_rf_sub_f = worker_mod._eval_exact_rangefinder(
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        tuple(sub_lq),
        wall_box,
    )
    assert exp_rf_sub_f is not None
    exp_rf_sub = realization._fraction_to_float(exp_rf_sub_f)
    got_rf_sub = worker_mod.compute_sensor_values(
        [
            {
                "name": "rf_sub",
                "type": "rangefinder",
                "link": "b",
                "local_pos": zero3,
                "local_quat": sub_lq,
            }
        ],
        {"b": base_state},
        (0.0, 0.0, -9.81),
        wall_box,
    )
    assert got_rf_sub["rf_sub"] == [exp_rf_sub]

    front_box = [
        {"name": "f", "type": "box", "centre": [0.0, 0.0, 5.0], "size": [4.0, 4.0, 1.0]}
    ]
    with patch.object(
        worker_mod,
        "_eval_exact_rangefinder",
        side_effect=AssertionError("unexpected exact rangefinder call"),
    ):
        got_rf_fast = worker_mod.compute_sensor_values(
            [
                {
                    "name": "rf_fast",
                    "type": "rangefinder",
                    "link": "b",
                    "local_pos": zero3,
                    "local_quat": [math.cos(0.05), 0.0, math.sin(0.05), 0.0],
                }
            ],
            {"b": base_state},
            (0.0, 0.0, -9.81),
            front_box,
        )
    assert got_rf_fast["rf_fast"][0] == pytest.approx(4.5 / math.cos(0.1), rel=1e-12)

    # 5. Remaining sensor branches: collapsed rlocal_quat on ref sensors and
    #    subnormal local_quat on gyro/accelerometer.
    col_rq = [1e200, 1e-125, 0.0, 0.0]
    sub_gq = [1e-320, 2e-320, 0.0, 0.0]
    got_rem = worker_mod.compute_sensor_values(
        [
            {
                "name": "fp_ref_col",
                "type": "framepos",
                "link": "b",
                "local_pos": [0.0, 0.0, 1e30],
                "local_quat": ident,
                "ref": {"link": "r", "local_pos": zero3, "local_quat": col_rq},
            },
            {
                "name": "lv_ref_col",
                "type": "framelinvel",
                "link": "bv",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": {"link": "r", "local_pos": zero3, "local_quat": col_rq},
            },
            {
                "name": "av_ref_col",
                "type": "frameangvel",
                "link": "bv",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": {"link": "r", "local_pos": zero3, "local_quat": col_rq},
            },
            {
                "name": "gyro_sub",
                "type": "gyro",
                "link": "bg",
                "local_pos": zero3,
                "local_quat": sub_gq,
            },
            {
                "name": "acc_sub",
                "type": "accelerometer",
                "link": "bg",
                "local_pos": zero3,
                "local_quat": sub_gq,
            },
        ],
        {
            "b": base_state,
            "bv": {
                **base_state,
                "linvel": [0.0, 0.0, 1e30],
                "angvel": [0.0, 0.0, 1e30],
            },
            "bg": {**base_state, "angvel": [0.0, 0.0, 1.0], "linacc": [0.0, 0.0, 1.0]},
            "r": base_state,
        },
        (0.0, 0.0, 0.0),
    )
    assert got_rem["fp_ref_col"] == [0.0, 2e-295, 1e30]
    assert got_rem["lv_ref_col"] == [0.0, 2e-295, 1e30]
    assert got_rem["av_ref_col"] == [0.0, 2e-295, 1e30]
    assert got_rem["gyro_sub"] == [0.0, 0.8, -0.6]
    assert got_rem["acc_sub"] == [0.0, 0.8, -0.6]


def test_sensor_rot_cancel_cross_prop_err_and_rangefinder_branches():
    from unittest.mock import patch

    from livingproof_sim_gazebo import _robot_worker as worker_mod

    zero3 = [0.0, 0.0, 0.0]
    ident = [1.0, 0.0, 0.0, 0.0]
    base_state = {
        "pos": zero3,
        "quat": ident,
        "linvel": zero3,
        "angvel": zero3,
        "linacc": zero3,
    }

    # 1. Blocking #1: non-identity raw quaternions whose float product cancels to identity
    #    must still trigger exact rotation via has_rot / has_rrot.
    lq_cancel = [0.6, 0.8, 0.0, 0.0]
    sq_cancel = [0.66, -0.8800000000000001, 0.0, 0.0]
    big_z = [0.0, 0.0, 1e30]
    q_exact = worker_mod._frame_quat_exact(tuple(lq_cancel), tuple(sq_cancel))
    exp_rot_vec = worker_mod._rotate_by_inv_quat_exact(
        q_exact, (Fraction(0), Fraction(0), Fraction(1e30))
    )
    assert exp_rot_vec[1] > 1e12
    got_rot_cancel = worker_mod.compute_sensor_values(
        [
            {
                "name": "gyro_c",
                "type": "gyro",
                "link": "b",
                "local_pos": zero3,
                "local_quat": sq_cancel,
            },
            {
                "name": "acc_c",
                "type": "accelerometer",
                "link": "b",
                "local_pos": zero3,
                "local_quat": sq_cancel,
            },
            {
                "name": "vel_c",
                "type": "velocimeter",
                "link": "b",
                "local_pos": zero3,
                "local_quat": sq_cancel,
            },
            {
                "name": "fp_ref_c",
                "type": "framepos",
                "link": "bv",
                "local_pos": big_z,
                "local_quat": ident,
                "ref": {"link": "r", "local_pos": zero3, "local_quat": sq_cancel},
            },
            {
                "name": "lv_ref_c",
                "type": "framelinvel",
                "link": "b",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": {"link": "r", "local_pos": zero3, "local_quat": sq_cancel},
            },
            {
                "name": "av_ref_c",
                "type": "frameangvel",
                "link": "b",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": {"link": "r", "local_pos": zero3, "local_quat": sq_cancel},
            },
        ],
        {
            "b": {
                **base_state,
                "quat": lq_cancel,
                "linvel": big_z,
                "angvel": big_z,
                "linacc": big_z,
            },
            "bv": base_state,
            "r": {**base_state, "quat": lq_cancel},
        },
        (0.0, 0.0, 0.0),
    )
    for name in ("gyro_c", "acc_c", "vel_c", "fp_ref_c", "lv_ref_c", "av_ref_c"):
        assert got_rot_cancel[name] == exp_rot_vec

    # 2. Blocking #2: propagated error from off and rvec amplified by large angular velocity.
    got_cross_err = worker_mod.compute_sensor_values(
        [
            {
                "name": "lv_ref_drop",
                "type": "framelinvel",
                "link": "b_drop",
                "local_pos": [1.0, 1e-12, 0.0],
                "local_quat": ident,
                "ref": {"link": "r_drop", "local_pos": zero3, "local_quat": ident},
            },
            {
                "name": "lv_off_drop",
                "type": "framelinvel",
                "link": "b_off",
                "local_pos": [0.28, 0.0, -0.9599999999999987],
                "local_quat": ident,
            },
            {
                "name": "vel_off_drop",
                "type": "velocimeter",
                "link": "b_off",
                "local_pos": [0.28, 0.0, -0.9599999999999987],
                "local_quat": ident,
            },
        ],
        {
            "b_drop": {**base_state, "pos": [0.0, 1e5, 0.0]},
            "r_drop": {
                **base_state,
                "pos": [0.0, 1e5, 0.0],
                "angvel": [1e20, 0.0, 0.0],
            },
            "b_off": {
                **base_state,
                "quat": [0.5999999999999996, 0.0, 0.8, 0.0],
                "angvel": [1e30, 0.0, 0.0],
            },
        },
        (0.0, 0.0, -9.81),
    )
    assert got_cross_err["lv_ref_drop"] == [0.0, 0.0, -1e8]
    off_drop_ex = worker_mod._frame_off_exact(
        (0.5999999999999996, 0.0, 0.8, 0.0), (0.28, 0.0, -0.9599999999999987)
    )
    vel_drop_ex = worker_mod._cross_exact(
        (Fraction(1e30), Fraction(0), Fraction(0)), off_drop_ex
    )
    assert got_cross_err["lv_off_drop"] == [
        realization._fraction_to_float(v) for v in vel_drop_ex
    ]
    assert got_cross_err["vel_off_drop"] == worker_mod._rotate_by_inv_quat_exact(
        worker_mod._frame_quat_exact((0.5999999999999996, 0.0, 0.8, 0.0), tuple(ident)),
        vel_drop_ex,
    )

    # 3. Direct _rangefinder_box_uncertain branch coverage via compute_sensor_values:
    #    cutoff monotonicity, best_hi skip, rotated ramp, zero-thickness box, inside vs
    #    boundary origin, and subnormal direction fallback.
    rot_lq = [math.cos(0.05), 0.0, math.sin(0.05), 0.0]
    front_box = {
        "name": "front",
        "type": "box",
        "centre": [0.0, 0.0, 5.0],
        "size": [4.0, 4.0, 1.0],
    }
    base_rf = {
        "name": "rf_cut",
        "type": "rangefinder",
        "link": "b",
        "local_pos": zero3,
        "local_quat": rot_lq,
    }
    with patch.object(
        worker_mod,
        "_eval_exact_rangefinder",
        side_effect=AssertionError("non-grazing cutoff should stay on fast path"),
    ):
        hit_no_cut = worker_mod.compute_sensor_values(
            [base_rf], {"b": base_state}, (0.0, 0.0, -9.81), [front_box]
        )["rf_cut"][0]
        assert worker_mod.compute_sensor_values(
            [{**base_rf, "cutoff": hit_no_cut}],
            {"b": base_state},
            (0.0, 0.0, -9.81),
            [front_box],
        )["rf_cut"] == [hit_no_cut]
        below = math.nextafter(hit_no_cut, 0.0)
        assert worker_mod.compute_sensor_values(
            [{**base_rf, "cutoff": below}],
            {"b": base_state},
            (0.0, 0.0, -9.81),
            [front_box],
        )["rf_cut"] == [below]

    # best_hi skip: a farther grazing box behind a verified closer hit is skipped.
    grazing_far = {
        "name": "grazing_far",
        "type": "box",
        "centre": [0.0, 0.5 + 1e-15, 10.0],
        "size": [10.0, 1.0, 1.0],
    }
    with patch.object(
        worker_mod,
        "_eval_exact_rangefinder",
        side_effect=AssertionError("far grazing box should be skipped by best_hi"),
    ):
        got_skip = worker_mod.compute_sensor_values(
            [
                {
                    "name": "rf_skip",
                    "type": "rangefinder",
                    "link": "b",
                    "local_pos": zero3,
                    "local_quat": [
                        1.0,
                        -0.925068631523111,
                        0.46906727495406275,
                        0.7831949055705778,
                    ],
                }
            ],
            {
                "b": {
                    **base_state,
                    "quat": [
                        1.0,
                        0.9250686315231109,
                        -0.46906727495406275,
                        -0.7831949055705778,
                    ],
                }
            },
            (0.0, 0.0, -9.81),
            [front_box, grazing_far],
        )
    assert got_skip["rf_skip"][0] == pytest.approx(4.5, rel=1e-12)

    # Rotated ramp: non-grazing hit stays on float fast path (pad uses 144*eps margin).
    pitched_ramp = {
        "name": "ramp",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 5.0],
        "size": [4.0, 4.0, 1.0],
        "axis": "x",
        "pitch_deg": 15.0,
    }
    with patch.object(
        worker_mod,
        "_eval_exact_rangefinder",
        side_effect=AssertionError("unexpected exact call on rotated ramp"),
    ):
        got_ramp = worker_mod.compute_sensor_values(
            [
                {
                    "name": "rf_ramp",
                    "type": "rangefinder",
                    "link": "b",
                    "local_pos": zero3,
                    "local_quat": rot_lq,
                }
            ],
            {"b": base_state},
            (0.0, 0.0, -9.81),
            [pitched_ramp],
        )
    ramp_theta = math.radians(15.0)
    expected_ramp_hit = (5.0 * math.cos(ramp_theta) - 0.5) / math.cos(ramp_theta + 0.1)
    assert got_ramp["rf_ramp"][0] == pytest.approx(expected_ramp_hit, rel=1e-12)

    # Zero-thickness plane: hit escalates to exact and returns exact hit distance.
    plane_box = {
        "name": "plane",
        "type": "box",
        "centre": [0.0, 0.0, 5.0],
        "size": [4.0, 4.0, 0.0],
    }
    with patch.object(
        worker_mod,
        "_eval_exact_rangefinder",
        wraps=worker_mod._eval_exact_rangefinder,
    ) as spy_plane:
        got_plane = worker_mod.compute_sensor_values(
            [
                {
                    "name": "rf_plane",
                    "type": "rangefinder",
                    "link": "b",
                    "local_pos": zero3,
                    "local_quat": rot_lq,
                }
            ],
            {"b": base_state},
            (0.0, 0.0, -9.81),
            [plane_box],
        )
    assert spy_plane.call_count == 1
    assert got_plane["rf_plane"][0] == pytest.approx(5.0 / math.cos(0.1), rel=1e-12)

    # Origin strictly inside box stays on fast path (0.0); origin on face escalates.
    inside_box = {
        "name": "in",
        "type": "box",
        "centre": [0.0, 0.0, 0.0],
        "size": [4.0, 4.0, 4.0],
    }
    with patch.object(
        worker_mod,
        "_eval_exact_rangefinder",
        side_effect=AssertionError("unexpected exact call when strictly inside"),
    ):
        got_in = worker_mod.compute_sensor_values(
            [
                {
                    "name": "rf_in",
                    "type": "rangefinder",
                    "link": "b",
                    "local_pos": zero3,
                    "local_quat": rot_lq,
                }
            ],
            {"b": base_state},
            (0.0, 0.0, -9.81),
            [inside_box],
        )
    assert got_in["rf_in"] == [0.0]

    with patch.object(
        worker_mod,
        "_eval_exact_rangefinder",
        wraps=worker_mod._eval_exact_rangefinder,
    ) as spy_bnd:
        got_bnd = worker_mod.compute_sensor_values(
            [
                {
                    "name": "rf_bnd",
                    "type": "rangefinder",
                    "link": "b",
                    "local_pos": [0.0, 0.0, -2.0],
                    "local_quat": rot_lq,
                }
            ],
            {"b": base_state},
            (0.0, 0.0, -9.81),
            [inside_box],
        )
    assert spy_bnd.call_count == 1
    assert got_bnd["rf_bnd"] == [0.0]

    # Subnormal direction triggers _eval_exact_rangefinder fallback.
    real_quat_rotate = worker_mod.quat_rotate

    def _subnormal_dir_rotate(q, v):
        if v == (0.0, 0.0, 1.0):
            return (0.0, 0.0, 1e-320)
        return real_quat_rotate(q, v)

    with (
        patch.object(worker_mod, "quat_rotate", side_effect=_subnormal_dir_rotate),
        patch.object(
            worker_mod,
            "_eval_exact_rangefinder",
            wraps=worker_mod._eval_exact_rangefinder,
        ) as spy_sub_dir,
    ):
        got_sub_dir = worker_mod.compute_sensor_values(
            [
                {
                    "name": "rf_subdir",
                    "type": "rangefinder",
                    "link": "b",
                    "local_pos": zero3,
                    "local_quat": ident,
                }
            ],
            {"b": base_state},
            (0.0, 0.0, -9.81),
            [front_box],
        )
    assert spy_sub_dir.call_count == 1
    assert got_sub_dir["rf_subdir"] == [4.5]


def test_framequat_and_frame_axes_exact_fallbacks():
    from fractions import Fraction

    from livingproof_sim_gazebo import _robot_worker as worker_mod

    zero3 = (0.0, 0.0, 0.0)
    ident = (1.0, 0.0, 0.0, 0.0)

    def _state(quat):
        return {
            "pos": zero3,
            "quat": quat,
            "linvel": zero3,
            "angvel": zero3,
            "linacc": zero3,
        }

    def _ref(local_quat=ident):
        return {"link": "r", "local_pos": zero3, "local_quat": local_quat}

    # Exact helper checks including zero, signed-zero underflow, subnormal, extreme ratio, and near-ties.
    assert worker_mod._normalize_quat_exact(
        (Fraction(0), Fraction(0), Fraction(0), Fraction(0))
    ) == [1.0, 0.0, 0.0, 0.0]
    neg_uf = worker_mod._normalize_quat_exact(
        (Fraction(1), Fraction(-1, 2**1075), Fraction(0), Fraction(0))
    )
    assert neg_uf[0] == 1.0 and neg_uf[1] == 0.0
    assert math.copysign(1.0, neg_uf[1]) == -1.0
    assert worker_mod._normalize_quat_exact(
        (Fraction(1e308), Fraction(1e-322), Fraction(0), Fraction(0))
    ) == [1.0, 0.0, 0.0, 0.0]
    assert worker_mod._normalize_quat_exact(
        (Fraction(1e-322), Fraction(1.5e-322), Fraction(0), Fraction(0))
    ) == [0.5547001962252291, 0.8320502943378437, 0.0, 0.0]
    near_one_up = worker_mod._normalize_quat_exact(
        (Fraction(2**27), Fraction(1), Fraction(0), Fraction(0))
    )
    assert near_one_up[0] == 1.0
    assert near_one_up[1] == 7.450580596923828e-09
    near_one_dn = worker_mod._normalize_quat_exact(
        (Fraction(2**26), Fraction(1), Fraction(0), Fraction(0))
    )
    assert near_one_dn[0] == math.nextafter(1.0, 0.0)
    assert near_one_dn[1] == 1.4901161193847655e-08

    # framequat: O(1) quat_mul cancellation (no ref).
    got = worker_mod.compute_sensor_values(
        [
            {
                "name": "fq",
                "type": "framequat",
                "link": "b",
                "local_pos": zero3,
                "local_quat": (0.66, -0.8800000000000001, 0.0, 0.0),
            },
            {
                "name": "fy",
                "type": "frameyaxis",
                "link": "b",
                "local_pos": zero3,
                "local_quat": (0.66, -0.8800000000000001, 0.0, 0.0),
            },
            {
                "name": "fz",
                "type": "framezaxis",
                "link": "b",
                "local_pos": zero3,
                "local_quat": (0.66, -0.8800000000000001, 0.0, 0.0),
            },
        ],
        {"b": _state((0.6, 0.8, 0.0, 0.0))},
        (0.0, 0.0, -9.81),
    )
    assert got["fq"] == [1.0, 4.037174635000572e-18, 0.0, 0.0]
    assert got["fy"] == [0.0, 1.0, 8.074349270001144e-18]
    assert got["fz"] == [0.0, -8.074349270001144e-18, 1.0]

    # framequat: subnormal local_quat and subnormal lquat.
    got_sub = worker_mod.compute_sensor_values(
        [
            {
                "name": "fq_l",
                "type": "framequat",
                "link": "b1",
                "local_pos": zero3,
                "local_quat": (1e-322, 1.5e-322, 0.0, 0.0),
            },
            {
                "name": "fq_b",
                "type": "framequat",
                "link": "b2",
                "local_pos": zero3,
                "local_quat": ident,
            },
            {
                "name": "fy_sub",
                "type": "frameyaxis",
                "link": "b3",
                "local_pos": zero3,
                "local_quat": ident,
            },
        ],
        {
            "b1": _state(ident),
            "b2": _state((3e-322, 4e-322, 0.0, 0.0)),
            "b3": _state((1e-320, 2e-320, 0.0, 0.0)),
        },
        (0.0, 0.0, -9.81),
    )
    assert got_sub["fq_l"] == [0.5547001962252291, 0.8320502943378437, 0.0, 0.0]
    assert got_sub["fq_b"] == [0.6015767391116985, 0.7988150142302881, 0.0, 0.0]
    assert got_sub["fy_sub"] == [0.0, -0.6, 0.8]

    # framequat and frame*axis with ref: different scale, near-cancel, exact 90°, identical, subnormal ref.
    ref_cases = [
        (
            "scale",
            (0.6, 0.8, 0.0, 0.0),
            (3.0, 4.0, 0.0, 0.0),
            ident,
            [1.0, 4.440892098500626e-17, 0.0, 0.0],
            [0.0, 1.0, 8.881784197001252e-17],
            [0.0, -8.881784197001252e-17, 1.0],
        ),
        (
            "near",
            (0.6, 0.8, 0.0, 0.0),
            (0.6, 0.8 + 1e-16, 0.0, 0.0),
            ident,
            [1.0, -6.661338147750938e-17, 0.0, 0.0],
            [0.0, 1.0, -1.3322676295501876e-16],
            [0.0, 1.3322676295501876e-16, 1.0],
        ),
        (
            "ident",
            (0.6, 0.8, 0.0, 0.0),
            (0.6, 0.8, 0.0, 0.0),
            ident,
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ),
        (
            "subref",
            ident,
            (1e-320, 1.5e-320, 0.0, 0.0),
            ident,
            [0.5547001962252291, -0.8320502943378437, 0.0, 0.0],
            None,
            None,
        ),
    ]
    for label, bq, rq, rlocal, exp_fq, exp_fy, exp_fz in ref_cases:
        sensors = [
            {
                "name": f"fq_{label}",
                "type": "framequat",
                "link": "b",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": _ref(rlocal),
            }
        ]
        if exp_fy is not None:
            sensors.extend(
                [
                    {
                        "name": f"fy_{label}",
                        "type": "frameyaxis",
                        "link": "b",
                        "local_pos": zero3,
                        "local_quat": ident,
                        "ref": _ref(rlocal),
                    },
                    {
                        "name": f"fz_{label}",
                        "type": "framezaxis",
                        "link": "b",
                        "local_pos": zero3,
                        "local_quat": ident,
                        "ref": _ref(rlocal),
                    },
                ]
            )
        got_ref = worker_mod.compute_sensor_values(
            sensors,
            {"b": _state(bq), "r": _state(rq)},
            (0.0, 0.0, -9.81),
        )
        assert got_ref[f"fq_{label}"] == exp_fq, label
        if exp_fy is not None:
            assert got_ref[f"fy_{label}"] == exp_fy, label
            assert got_ref[f"fz_{label}"] == exp_fz, label

    # Exact 90° cancellation across y-axis.
    got_90 = worker_mod.compute_sensor_values(
        [
            {
                "name": "fq90",
                "type": "framequat",
                "link": "b",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": _ref(),
            },
            {
                "name": "fx90",
                "type": "framexaxis",
                "link": "b",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": _ref(),
            },
            {
                "name": "fz90",
                "type": "framezaxis",
                "link": "b",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": _ref(),
            },
        ],
        {
            "b": _state((math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0)),
            "r": _state((1.0, 0.0, 1.0, 0.0)),
        },
        (0.0, 0.0, -9.81),
    )
    assert got_90["fq90"] == [1.0, 0.0, -7.850462293418876e-17, 0.0]
    assert got_90["fx90"] == [1.0, 0.0, 1.5700924586837752e-16]
    assert got_90["fz90"] == [-1.5700924586837752e-16, 0.0, 1.0]

    # Collapsed normal lquat and collapsed ref quats on frameyaxis/framezaxis.
    got_col = worker_mod.compute_sensor_values(
        [
            {
                "name": "fy_c1",
                "type": "frameyaxis",
                "link": "b1",
                "local_pos": zero3,
                "local_quat": ident,
            },
            {
                "name": "fz_c1",
                "type": "framezaxis",
                "link": "b1",
                "local_pos": zero3,
                "local_quat": ident,
            },
            {
                "name": "fy_c2",
                "type": "frameyaxis",
                "link": "b2",
                "local_pos": zero3,
                "local_quat": ident,
            },
            {
                "name": "fy_rc",
                "type": "frameyaxis",
                "link": "id",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": {"link": "b1", "local_pos": zero3, "local_quat": ident},
            },
            {
                "name": "fy_rlc",
                "type": "frameyaxis",
                "link": "id",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": _ref((1e200, 3e-124, 0.0, 0.0)),
            },
        ],
        {
            "id": _state(ident),
            "b1": _state((1e200, 2e-124, 0.0, 0.0)),
            "b2": _state((1e200, 3e-124, 0.0, 0.0)),
            "r": _state(ident),
        },
        (0.0, 0.0, -9.81),
    )
    assert got_col["fy_c1"] == [0.0, 1.0, 5e-324]
    assert got_col["fz_c1"] == [0.0, -5e-324, 1.0]
    assert got_col["fy_c2"] == [0.0, 1.0, 5e-324]
    assert got_col["fy_rc"] == [0.0, 1.0, -5e-324]
    assert got_col["fy_rlc"] == [0.0, 1.0, -5e-324]

    # Non-finite input stays NaN rather than triggering exact fallback.
    got_nan = worker_mod.compute_sensor_values(
        [
            {
                "name": "fq_nan",
                "type": "framequat",
                "link": "b",
                "local_pos": zero3,
                "local_quat": ident,
            }
        ],
        {"b": _state((math.nan, 0.0, 0.0, 0.0))},
        (0.0, 0.0, -9.81),
    )
    assert all(math.isnan(v) for v in got_nan["fq_nan"])


def test_sensor_cumulative_error_rvec_rounding_and_underflow():
    from livingproof_sim_gazebo import _robot_worker as worker_mod

    zero3 = (0.0, 0.0, 0.0)
    ident = (1.0, 0.0, 0.0, 0.0)

    # _add_up and _mul_up boundary checks.
    assert worker_mod._add_up(0.0, 1.0) == 1.0
    assert worker_mod._add_up(1.0, 0.0) == 1.0
    assert worker_mod._add_up(1e308, 1e308) == math.inf
    assert worker_mod._add_up(2.0**-38, 2.0**-91) > 2.0**-38 + 2.0**-91
    assert worker_mod._mul_up(0.0, 5.0) == 0.0
    assert worker_mod._mul_up(2.0**-537, 2.0**-538) == 5e-324
    assert worker_mod._mul_up(1e308, 10.0) == math.inf

    # Unrounded rvec_err sum in framelinvel with ref.
    got_rvec = worker_mod.compute_sensor_values(
        [
            {
                "name": "lv_rvec",
                "type": "framelinvel",
                "link": "b",
                "local_pos": (256.0, 0.0, 0.0),
                "local_quat": ident,
                "ref": {
                    "link": "r",
                    "local_pos": (0.0, 2.0**-91, 0.0),
                    "local_quat": ident,
                },
            }
        ],
        {
            "b": {
                "pos": (-256.0, 2.0**-37, 0.0),
                "quat": (0.6, 0.8, 0.0, 0.0),
                "linvel": zero3,
                "angvel": zero3,
                "linacc": zero3,
            },
            "r": {
                "pos": (0.0, 2.0**-37, 0.0),
                "quat": ident,
                "linvel": zero3,
                "angvel": (0.0, 0.0, 2.74877906944),
                "linacc": zero3,
            },
        },
        (0.0, 0.0, -9.81),
    )
    assert got_rvec["lv_rvec"] == [0.0, 0.0, 0.0]

    # Cumulative error across stages exceeding _POSE_ERR_TOL (1e-11).
    got_cum_pos = worker_mod.compute_sensor_values(
        [
            {
                "name": "fp_cum",
                "type": "framepos",
                "link": "b",
                "local_pos": (-7e-12, 0.0, 0.0),
                "local_quat": ident,
                "ref": {
                    "link": "r",
                    "local_pos": (7e-12, 0.0, 0.0),
                    "local_quat": ident,
                },
            }
        ],
        {
            "b": {
                "pos": (1e5, 0.0, 0.0),
                "quat": ident,
                "linvel": zero3,
                "angvel": zero3,
                "linacc": zero3,
            },
            "r": {
                "pos": (1e5, 0.0, 0.0),
                "quat": ident,
                "linvel": zero3,
                "angvel": zero3,
                "linacc": zero3,
            },
        },
        (0.0, 0.0, -9.81),
    )
    assert got_cum_pos["fp_cum"] == [-1.4e-11, 0.0, 0.0]

    got_cum_lv = worker_mod.compute_sensor_values(
        [
            {
                "name": "lv_cum",
                "type": "framelinvel",
                "link": "b",
                "local_pos": (0.0, -7e-12, 0.0),
                "local_quat": ident,
                "ref": {"link": "r", "local_pos": zero3, "local_quat": ident},
            }
        ],
        {
            "b": {
                "pos": (0.0, 1e5, 0.0),
                "quat": ident,
                "linvel": (1e5, 0.0, 0.0),
                "angvel": (0.0, 0.0, 1.0),
                "linacc": zero3,
            },
            "r": {
                "pos": (0.0, 1e5, 0.0),
                "quat": ident,
                "linvel": (1e5, 0.0, 0.0),
                "angvel": (0.0, 0.0, -1.4),
                "linacc": zero3,
            },
        },
        (0.0, 0.0, -9.81),
    )
    assert got_cum_lv["lv_cum"] == [1.68e-11, 0.0, 0.0]

    # O(1) quat_mul cancellation on PR #313 sensors.
    canc_lq = (0.66, -0.8800000000000001, 0.0, 0.0)
    canc_link = {
        "pos": zero3,
        "quat": (0.6, 0.8, 0.0, 0.0),
        "linvel": (0.0, 0.0, 1.0),
        "angvel": (0.0, 0.0, 1.0),
        "linacc": (0.0, 0.0, 1.0),
    }
    got_canc = worker_mod.compute_sensor_values(
        [
            {
                "name": "g",
                "type": "gyro",
                "link": "b",
                "local_pos": zero3,
                "local_quat": canc_lq,
            },
            {
                "name": "a",
                "type": "accelerometer",
                "link": "b",
                "local_pos": zero3,
                "local_quat": canc_lq,
            },
            {
                "name": "v",
                "type": "velocimeter",
                "link": "b",
                "local_pos": zero3,
                "local_quat": canc_lq,
            },
            {
                "name": "fp",
                "type": "framepos",
                "link": "id",
                "local_pos": (0.0, 0.0, 1.0),
                "local_quat": ident,
                "ref": {"link": "b", "local_pos": zero3, "local_quat": canc_lq},
            },
            {
                "name": "flv",
                "type": "framelinvel",
                "link": "id",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": {"link": "b", "local_pos": zero3, "local_quat": canc_lq},
            },
            {
                "name": "fav",
                "type": "frameangvel",
                "link": "id",
                "local_pos": zero3,
                "local_quat": ident,
                "ref": {"link": "b", "local_pos": zero3, "local_quat": canc_lq},
            },
        ],
        {
            "b": canc_link,
            "id": {
                "pos": zero3,
                "quat": ident,
                "linvel": (0.0, 0.0, 2.0),
                "angvel": (0.0, 0.0, 2.0),
                "linacc": zero3,
            },
        },
        zero3,
    )
    assert got_canc["g"] == [0.0, 8.074349270001144e-18, 1.0]
    assert got_canc["a"] == [0.0, 8.074349270001144e-18, 1.0]
    assert got_canc["v"] == [0.0, 8.074349270001144e-18, 1.0]
    assert got_canc["fp"] == [0.0, 8.074349270001144e-18, 1.0]
    assert got_canc["flv"] == [0.0, 8.074349270001144e-18, 1.0]
    assert got_canc["fav"] == [0.0, 8.074349270001144e-18, 1.0]

    # Premature underflow in cross product and quat_rotate.
    got_uf = worker_mod.compute_sensor_values(
        [
            {
                "name": "lv_uf",
                "type": "framelinvel",
                "link": "cross_b",
                "local_pos": (0.0, -(2.0**-538), 2.0**-538),
                "local_quat": ident,
            },
            {
                "name": "fp_uf",
                "type": "framepos",
                "link": "rot_b",
                "local_pos": (0.0, 0.0, 2.0**-1022),
                "local_quat": ident,
            },
            {
                "name": "g_uf",
                "type": "gyro",
                "link": "rot_b",
                "local_pos": zero3,
                "local_quat": ident,
            },
        ],
        {
            "cross_b": {
                "pos": zero3,
                "quat": ident,
                "linvel": zero3,
                "angvel": (0.0, 2.0**-537, 2.0**-537),
                "linacc": zero3,
            },
            "rot_b": {
                "pos": zero3,
                "quat": (1.0, 2.0**-53, 0.0, 0.0),
                "linvel": zero3,
                "angvel": (0.0, 0.0, 2.0**-1022),
                "linacc": zero3,
            },
        },
        (0.0, 0.0, -9.81),
    )
    assert got_uf["lv_uf"] == [5e-324, 0.0, 0.0]
    assert got_uf["fp_uf"] == [0.0, -5e-324, 2.2250738585072014e-308]
    assert got_uf["g_uf"] == [0.0, 5e-324, 2.2250738585072014e-308]


def test_world_worker_transport_isolation_and_run_guards(
    monkeypatch, tmp_path: Path, capsys
):
    import importlib
    import os
    import subprocess
    import types

    from livingproof_sim_gazebo import realization

    # 1. realization._worker() isolates GZ_IP/GZ_PARTITION and preserves caller overrides.
    real_subprocess_run = subprocess.run
    captured_envs: list[dict[str, str]] = []

    class _FakePopen:
        returncode = 0

        def communicate(self, timeout=None):
            return '{"ok": true}\n', ""

    def _fake_popen(_cmd, **kwargs):
        captured_envs.append(kwargs["env"])
        return _FakePopen()

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "Popen", _fake_popen)
        mp.delenv("GZ_IP", raising=False)
        mp.delenv("GZ_PARTITION", raising=False)
        assert realization._worker("<sdf/>", {"models": [], "markers": []}) == {
            "ok": True
        }
        assert realization._worker("<sdf/>", {"models": [], "markers": []}) == {
            "ok": True
        }
        assert captured_envs[0]["GZ_IP"] == "127.0.0.1"
        assert captured_envs[0]["GZ_PARTITION"].startswith("livingproof_world_")
        assert captured_envs[0]["GZ_PARTITION"] != captured_envs[1]["GZ_PARTITION"]
        assert "GZ_IP" not in os.environ
        assert "GZ_PARTITION" not in os.environ

        mp.setenv("GZ_IP", "10.0.0.9")
        mp.setenv("GZ_PARTITION", "custom_partition")
        realization._worker("<sdf/>", {"models": [], "markers": []})
        assert captured_envs[2]["GZ_IP"] == "10.0.0.9"
        assert captured_envs[2]["GZ_PARTITION"] == "custom_partition"

    # 1b. __main__ sets GZ_IP/GZ_PARTITION before importing gz.transport13.
    fake_gz_dir = tmp_path / "fake_gz"
    (fake_gz_dir / "gz" / "msgs10").mkdir(parents=True)
    (fake_gz_dir / "gz" / "__init__.py").write_text("", encoding="utf-8")
    (fake_gz_dir / "gz" / "msgs10" / "__init__.py").write_text("", encoding="utf-8")
    (fake_gz_dir / "gz" / "math7.py").write_text("", encoding="utf-8")
    (fake_gz_dir / "gz" / "msgs10" / "contacts_pb2.py").write_text(
        "Contacts = object\n", encoding="utf-8"
    )
    (fake_gz_dir / "gz" / "sim8.py").write_text(
        "Joint = Link = Model = TestFixture = World = object\n"
        "world_entity = lambda _ecm: None\n",
        encoding="utf-8",
    )
    (fake_gz_dir / "gz" / "transport13.py").write_text(
        "import json, os\n"
        "print(json.dumps({'GZ_IP': os.environ.get('GZ_IP'), "
        "'GZ_PARTITION': os.environ.get('GZ_PARTITION')}))\n"
        "raise SystemExit(0)\n",
        encoding="utf-8",
    )
    import livingproof_sim_gazebo as pkg

    src_dir = str(Path(pkg.__file__).resolve().parents[1])
    sub_env = os.environ.copy()
    sub_env.pop("GZ_IP", None)
    sub_env.pop("GZ_PARTITION", None)
    sub_env["PYTHONPATH"] = os.pathsep.join(
        [src_dir, str(fake_gz_dir), sub_env.get("PYTHONPATH", "")]
    ).strip(os.pathsep)
    sub = real_subprocess_run(
        [sys.executable, "-m", "livingproof_sim_gazebo._world_worker"],
        check=True,
        capture_output=True,
        text=True,
        env=sub_env,
    )
    seen_env = json.loads(sub.stdout.strip().splitlines()[-1])
    assert seen_env["GZ_IP"] == "127.0.0.1"
    assert seen_env["GZ_PARTITION"].startswith("livingproof_world_")

    # 2. _world_worker guards transport env, empty contact names, swallowed callback errors,
    # and server.run() returning False in both main() and reset_main().
    callbacks: dict[str, object] = {}
    server_cfg: dict[str, object] = {"return_value": True, "swallow": False}

    class _ContactEnd:
        def __init__(self, name):
            self.name = name

    class _ContactItem:
        def __init__(self, c1, c2):
            self.collision1 = _ContactEnd(c1)
            self.collision2 = _ContactEnd(c2)

    class _ContactsMsg:
        contact = (
            _ContactItem("", "probe::ball::collision"),
            _ContactItem("::link::collision", "probe::ball::collision"),
            _ContactItem("obstacle-1::link::collision", "probe::ball::collision"),
        )

    class _Vec:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Pose:
        def pos(self):
            return _Vec(0.0, 0.0, 0.1)

    class _Link:
        def __init__(self, _name):
            pass

        def enable_bounding_box_checks(self, _ecm, _flag):
            pass

        def enable_velocity_checks(self, _ecm, _flag):
            pass

        def world_pose(self, _ecm):
            return _Pose()

        def world_linear_velocity(self, _ecm):
            return _Vec(0.0, 0.0, 0.0)

    class _Joint:
        def __init__(self, _name):
            pass

        def set_velocity(self, _ecm, _value):
            pass

    class _Model:
        def __init__(self, _name):
            pass

        def link_by_name(self, _ecm, name):
            return name

        def joint_by_name(self, _ecm, name):
            return name

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, name):
            return name

    class _Info:
        def __init__(self, iterations):
            self.iterations = iterations

    class _Server:
        def __init__(self):
            self.calls = 0

        def run(self, _blocking, _steps, _paused):
            self.calls += 1
            if "on_contacts" in callbacks:
                callbacks["on_contacts"](_ContactsMsg())
            ret = server_cfg["return_value"]
            if isinstance(ret, list):
                ret = ret[min(self.calls - 1, len(ret) - 1)]
            if server_cfg["swallow"]:
                for i in range(1, _steps + 1):
                    callbacks["pre"](_Info(i), None)
                    callbacks["post"](_Info(i), None)
            elif ret is not False:
                for i in range(1, _steps + 1):
                    callbacks["pre"](_Info(i - 1), None)
                    callbacks["post"](_Info(i), None)
            return ret

    class _Fixture:
        def __init__(self, _sdf):
            self._server = _Server()

        def on_pre_update(self, cb):
            callbacks["pre"] = cb

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return self._server

    class _Node:
        def subscribe(self, _msg_type, _topic, cb):
            callbacks["on_contacts"] = cb
            return True

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = _Joint
    gz_sim.Link = _Link
    gz_sim.Model = _Model
    gz_sim.TestFixture = _Fixture
    gz_sim.World = _World
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _Node
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    sdf_path = tmp_path / "world.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")
    worker_name = "livingproof_sim_gazebo._world_worker"
    prev_worker = sys.modules.pop(worker_name, None)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        worker = importlib.import_module(worker_name)

        monkeypatch.delenv("GZ_IP", raising=False)
        monkeypatch.delenv("GZ_PARTITION", raising=False)
        worker.configure_transport_env()
        assert os.environ["GZ_IP"] == "127.0.0.1"
        assert os.environ["GZ_PARTITION"].startswith("livingproof_world_")

        monkeypatch.setenv("GZ_IP", "10.0.0.5")
        monkeypatch.setenv("GZ_PARTITION", "caller_part")
        worker.configure_transport_env()
        assert os.environ["GZ_IP"] == "10.0.0.5"
        assert os.environ["GZ_PARTITION"] == "caller_part"

        # Empty collision names are dropped while declared model names remain.
        run_scenario = {
            "models": ["obstacle-1"],
            "markers": [],
            "dt": 0.001,
            "run": {"settle": 0.001, "seconds": 0.0, "axis": None},
        }
        monkeypatch.setattr(
            sys, "argv", ["_world_worker", str(sdf_path), json.dumps(run_scenario)]
        )
        worker.main()
        payload = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert payload["contacts"] == ["obstacle-1"]

        # server.run() returning False fails loudly in main().
        server_cfg.update({"return_value": False, "swallow": False})
        with pytest.raises(RuntimeError, match="server.run\\(\\) returned False"):
            worker.main()

        # Callback error raised inside post() surfaces after server.run() returns in both main() and reset_main().
        def _boom_post(*_args, **_kwargs):
            raise RuntimeError("boom in read_back")

        monkeypatch.setattr(worker, "read_back", _boom_post)
        orig_run = _Server.run

        def _run_iter3(self, _blocking, _steps, _paused):
            for it in range(1, 6):
                callbacks["pre"](_Info(it), None)
                callbacks["post"](_Info(it), None)
            return True

        monkeypatch.setattr(_Server, "run", _run_iter3)
        readback_scenario = {"models": [], "markers": []}
        monkeypatch.setattr(
            sys, "argv", ["_world_worker", str(sdf_path), json.dumps(readback_scenario)]
        )
        callbacks.clear()
        with pytest.raises(RuntimeError, match="boom in read_back"):
            worker.main()
        monkeypatch.setattr(_Server, "run", orig_run)

        callbacks.clear()
        server_cfg.update({"return_value": True, "swallow": True})
        with pytest.raises(RuntimeError, match="boom in read_back"):
            worker.reset_main(
                sdf_path,
                {
                    "models": [],
                    "markers": [],
                    "dt": 0.01,
                    "reset": {"seconds": 0.02, "speed": 0.25},
                },
            )

        # pre() error beats server.run() returning False and short-circuits post().
        post_called = False
        orig_read_back_fn = worker.read_back

        def _track_post(*_args, **_kwargs):
            nonlocal post_called
            post_called = True
            return {"boxes": {}, "probe": [0.0, 0.0, 0.1]}

        def _boom_model(_self, _ecm, _name):
            raise RuntimeError("boom in pre")

        monkeypatch.setattr(worker, "read_back", _track_post)
        monkeypatch.setattr(_World, "model_by_name", _boom_model)
        callbacks.clear()
        server_cfg.update({"return_value": False, "swallow": True})
        with pytest.raises(RuntimeError, match="boom in pre"):
            worker.reset_main(
                sdf_path,
                {
                    "models": [],
                    "markers": [],
                    "dt": 0.01,
                    "reset": {"seconds": 0.02, "speed": 0.25},
                },
            )
        assert not post_called
        monkeypatch.setattr(_World, "model_by_name", lambda _self, _ecm, name: name)
        monkeypatch.setattr(worker, "read_back", orig_read_back_fn)

        # reset_main() fails loudly when readback or drive server.run() returns False.
        monkeypatch.setattr(
            worker,
            "read_back",
            lambda *_args, **_kwargs: {"boxes": {}, "probe": [0.0, 0.0, 0.1]},
        )
        callbacks.clear()
        server_cfg.update({"return_value": False, "swallow": False})
        with pytest.raises(RuntimeError, match="world readback"):
            worker.reset_main(
                sdf_path,
                {
                    "models": [],
                    "markers": [],
                    "dt": 0.01,
                    "reset": {"seconds": 0.02, "speed": 0.25},
                },
            )
        callbacks.clear()
        server_cfg.update({"return_value": [True, False], "swallow": True})
        with pytest.raises(RuntimeError, match="reset drive"):
            worker.reset_main(
                sdf_path,
                {
                    "models": [],
                    "markers": [],
                    "dt": 0.01,
                    "reset": {"seconds": 0.02, "speed": 0.25},
                },
            )

        # Exceptions outside the original 7-tuple are captured and re-raised.
        def _boom_read_back(*_args, **_kwargs):
            raise AssertionError("callback assertion boom")

        monkeypatch.setattr(worker, "read_back", _boom_read_back)
        callbacks.clear()
        server_cfg.update({"return_value": True, "swallow": True})
        with pytest.raises(AssertionError, match="callback assertion boom"):
            worker.reset_main(
                sdf_path,
                {
                    "models": [],
                    "markers": [],
                    "dt": 0.01,
                    "reset": {"seconds": 0.02, "speed": 0.25},
                },
            )
    finally:
        if prev_worker is None:
            sys.modules.pop(worker_name, None)
        else:
            sys.modules[worker_name] = prev_worker
        if had_attr:
            pkg._world_worker = prev_attr
        elif hasattr(pkg, "_world_worker"):
            delattr(pkg, "_world_worker")


def test_realization_worker_and_load_scenario_hardening(tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    import sys
    import types

    from livingproof_sim_gazebo import realization

    # Malformed realization JSON names the offending file.
    bad_root = tmp_path / "bad-realizations"
    bad_root.mkdir()
    (bad_root / "broken.gazebo.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(realization.SpecError, match="broken\\.gazebo\\.json"):
        realization.load_realizations(bad_root)

    # _worker passes scenario via @scenario.json, guards empty GZ_IP/GZ_PARTITION,
    # rejects NaN/non-object JSON, falls back to stdout on nonzero exit, and kills
    # the process group on timeout.
    calls = []

    class _FakePopen:
        pid = 999997

        def __init__(
            self,
            cmd,
            stdout_val="",
            stderr_val="",
            rc=0,
            timeout_once=False,
            interrupt_once=False,
        ):
            calls.append((cmd, self._last_kwargs))
            self._stdout = stdout_val
            self._stderr = stderr_val
            self.returncode = rc
            self._timeout_once = timeout_once
            self._interrupt_once = interrupt_once
            self._timed_out = False
            self.killed = False
            # Verify @scenario.json exists and holds valid JSON while worker runs.
            assert cmd[-1].startswith("@")
            self.scenario_data = json.loads(
                Path(cmd[-1][1:]).read_text(encoding="utf-8")
            )

        def communicate(self, timeout=None):
            if self._timeout_once and not self._timed_out:
                self._timed_out = True
                raise subprocess.TimeoutExpired(cmd="gz", timeout=timeout or 1)
            if self._interrupt_once and not self._timed_out:
                self._timed_out = True
                raise KeyboardInterrupt
            return self._stdout, self._stderr

        def kill(self):
            self.killed = True

        def wait(self, timeout=None):
            return self.returncode

    created_procs = []

    def _make_popen(**resp):
        def _factory(cmd, **kwargs):
            _FakePopen._last_kwargs = kwargs
            proc = _FakePopen(cmd, **resp)
            created_procs.append(proc)
            return proc

        return _factory

    monkeypatch.setenv("GZ_IP", "")
    monkeypatch.setenv("GZ_PARTITION", "")
    monkeypatch.setattr(
        realization.subprocess,
        "Popen",
        _make_popen(stdout_val='{"ok": true}\n', stderr_val="", rc=0),
    )
    assert realization._worker("<sdf/>", {"models": ["m"], "markers": []}) == {
        "ok": True
    }
    assert created_procs[-1].scenario_data == {"models": ["m"], "markers": []}
    _cmd, popen_kw = calls[-1]
    assert popen_kw["start_new_session"] is True
    assert popen_kw["text"] is False
    assert popen_kw["env"]["GZ_IP"] == "127.0.0.1"
    assert popen_kw["env"]["GZ_PARTITION"].startswith("livingproof_world_")

    monkeypatch.setattr(
        realization.subprocess,
        "Popen",
        _make_popen(stdout_val="stdout failure detail\n", stderr_val="", rc=3),
    )
    with pytest.raises(RuntimeError, match="category=world_worker_exit, rc=3") as exc_i:
        realization._worker("<sdf/>", {"models": [], "markers": []})
    assert "stdout failure detail" not in str(exc_i.value)

    for bad_stdout in ('{"x": NaN}\n', "[1, 2]\n"):
        monkeypatch.setattr(
            realization.subprocess,
            "Popen",
            _make_popen(stdout_val=bad_stdout, stderr_val="", rc=0),
        )
        with pytest.raises(
            RuntimeError, match="category=world_worker_invalid_json"
        ) as exc_j:
            realization._worker("<sdf/>", {"models": [], "markers": []})
        assert exc_j.value.__cause__ is None

    killed_pg = []
    monkeypatch.setattr(
        realization.subprocess,
        "Popen",
        _make_popen(timeout_once=True, rc=None),
    )
    monkeypatch.setattr(realization.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(
        realization.os, "killpg", lambda pid, sig: killed_pg.append((pid, sig))
    )
    with pytest.raises(RuntimeError, match="category=world_worker_timeout") as exc_t:
        realization._worker("<sdf/>", {"models": [], "markers": []}, timeout=0.1)
    assert exc_t.value.__cause__ is None
    assert killed_pg

    killed_pg.clear()
    monkeypatch.setattr(
        realization.subprocess,
        "Popen",
        _make_popen(interrupt_once=True, rc=None),
    )
    with pytest.raises(KeyboardInterrupt):
        realization._worker("<sdf/>", {"models": [], "markers": []}, timeout=0.1)
    assert killed_pg

    # _world_worker._load_scenario() and _require_entity() validate inputs cleanly.
    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_msgs10 = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim8 = types.ModuleType("gz.sim8")
    for name in ("Joint", "Link", "Model", "TestFixture", "World", "world_entity"):
        setattr(gz_sim8, name, object)
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = object
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math7)
    monkeypatch.setitem(sys.modules, "gz.msgs10", gz_msgs10)
    monkeypatch.setitem(sys.modules, "gz.msgs10.contacts_pb2", gz_contacts)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)
    monkeypatch.setitem(sys.modules, "gz.transport13", gz_transport)

    import importlib

    import livingproof_sim_gazebo as pkg

    prev = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._world_worker")
        scen_file = tmp_path / "scen.json"
        scen_file.write_text(
            json.dumps({"models": ["a"], "markers": []}), encoding="utf-8"
        )
        assert worker._load_scenario(f"@{scen_file}") == {
            "models": ["a"],
            "markers": [],
        }
        for bad in (
            "@",
            "{bad",
            '["models", "markers"]',
            '{"models": "not-a-list", "markers": []}',
            '{"models": [], "markers": [1]}',
            '{"models": [], "markers": [], "run": "bad"}',
            '{"models": [], "markers": [], "reset": 123}',
        ):
            with pytest.raises(SystemExit):
                worker._load_scenario(bad)
        with pytest.raises(RuntimeError, match="missing model 'ghost'"):
            worker._require_entity(0, "model", "ghost")
        monkeypatch.setenv("GZ_IP", "")
        monkeypatch.setenv("GZ_PARTITION", "")
        worker.configure_transport_env()
        assert os.environ["GZ_IP"] == "127.0.0.1"
        assert os.environ["GZ_PARTITION"].startswith("livingproof_world_")
    finally:
        if prev is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev
        if had_attr:
            pkg._world_worker = prev_attr
        elif hasattr(pkg, "_world_worker"):
            delattr(pkg, "_world_worker")


def test_realization_loader_duplicates_xml_version_and_worker_stderr(tmp_path):
    from unittest.mock import patch

    # 1. load_realizations accepts str root and wraps invalid UTF-8 / oversized JSON ints.
    assert realization.load_realizations(str(tmp_path / "missing")) == []
    bad_utf8 = tmp_path / "bad-utf8"
    bad_utf8.mkdir()
    (bad_utf8 / "bad.gazebo.json").write_bytes(b"\xff\xfe")
    with pytest.raises(realization.SpecError, match="bad.gazebo.json.*UTF-8"):
        realization.load_realizations(bad_utf8)

    bad_int = tmp_path / "bad-int"
    bad_int.mkdir()
    (bad_int / "huge.gazebo.json").write_text(
        '{"world_id": ' + ("9" * 5000) + "}", encoding="utf-8"
    )
    with pytest.raises(realization.SpecError, match="huge.gazebo.json.*not valid JSON"):
        realization.load_realizations(bad_int)

    # 2. accept() refuses duplicate (world_id, world_version) files even when
    #    world_format differs or is empty/corrupt.
    def _minimal_04_world(world_id: str, version: str) -> dict:
        return {
            "id": world_id,
            "content_version": version,
            "format": realization.FORMAT_04,
            "units": "m",
            "dimensions": {
                "wall_height": 2.0,
                "clear_width": 2.0,
                "wall_thickness": 0.2,
                "floor_thickness": 0.2,
            },
            "geometry": [
                {
                    "name": "floor",
                    "type": "box",
                    "role": "floor",
                    "centre": [0.0, 0.0, -0.1],
                    "size": [4.0, 4.0, 0.2],
                }
            ],
            "places": [],
        }

    def _write_realization(folder, filename, wid, ver, fmt):
        folder.mkdir(parents=True, exist_ok=True)
        payload = {
            **realization.default_realization(wid, ver, world_format=fmt),
        }
        (folder / filename).write_text(json.dumps(payload), encoding="utf-8")

    doc_04 = _minimal_04_world(world_id="dup-world", version="0.1.0")
    digest = hashlib.sha256(json.dumps(doc_04).encode("utf-8")).hexdigest()
    dup_fmt_root = tmp_path / "dup-fmt"
    _write_realization(dup_fmt_root, "a.gazebo.json", "dup-world", "0.1.0", "")
    _write_realization(
        dup_fmt_root, "b.gazebo.json", "dup-world", "0.1.0", realization.FORMAT_04
    )
    with pytest.raises(realization.SpecMismatch) as raised_req:
        realization.accept(
            doc_04,
            sha256=digest,
            world_id="dup-world",
            content_version="0.1.0",
            root=dup_fmt_root,
        )
    assert raised_req.value.reason == "duplicate_request"

    with pytest.raises(realization.SpecMismatch) as raised_doc:
        realization.accept(
            doc_04,
            sha256=digest,
            world_id="other-world",
            content_version="0.1.0",
            root=dup_fmt_root,
        )
    assert raised_doc.value.reason == "duplicate_document"

    # 3. supported() / to_sdf() rejects invalid XML 1.0 chars in content_version.
    bad_ver_doc = _minimal_04_world(world_id="xml-check", version="0.1.0\x00")
    bad_ver_ext = realization.default_realization(
        "xml-check", "0.1.0\x00", world_format=realization.FORMAT_04
    )
    with pytest.raises(
        realization.Unsupported, match="world content_version .*invalid XML characters"
    ):
        realization.supported(bad_ver_doc, bad_ver_ext)

    # 4. _worker() emits sanitized categories without leaking raw stdout/stderr.
    class _FakeProc:
        def __init__(self, returncode, stdout, stderr):
            self.returncode = returncode
            self._stdout = stdout
            self._stderr = stderr

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def communicate(self, timeout=None):
            return self._stdout, self._stderr

    for returncode, stdout, stderr, expected, secret in (
        (
            1,
            "fallback-exit-detail\n",
            "  \n",
            "category=world_worker_exit, rc=1",
            "fallback-exit-detail",
        ),
        (
            0,
            "   \n",
            "secret-no-output-stderr\t",
            "category=world_worker_no_output, rc=0",
            "secret-no-output-stderr",
        ),
        (
            0,
            "not-json-detail\n",
            "\n  ",
            "category=world_worker_invalid_json",
            "not-json-detail",
        ),
    ):
        fake = _FakeProc(returncode, stdout, stderr)
        with (
            patch.object(realization.subprocess, "Popen", return_value=fake),
            pytest.raises(RuntimeError) as raised_worker,
        ):
            realization._worker("<sdf/>", {"models": [], "markers": []})
        assert expected in str(raised_worker.value)
        assert secret not in str(raised_worker.value)
        assert raised_worker.value.__cause__ is None

    # 5. region-visual--<place> keeps '/' unchanged while marker links replace '/'.
    slash_world, _ = _load_fixture("obstacles.json")
    slash_world = copy.deepcopy(slash_world)
    slash_world["places"].append(
        {
            "name": "zone/bay",
            "type": "region",
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
        }
    )
    slash_ext = realization.default_realization(
        slash_world["id"],
        slash_world["content_version"],
        world_format=realization.FORMAT_04,
    )
    sdf = realization.to_sdf(slash_world, slash_ext)
    assert '<link name="zone--bay--min">' in sdf
    assert '<link name="zone--bay--max">' in sdf
    assert '<link name="region-visual--zone/bay">' in sdf


def test_same_unvalidated_value_and_accept_edge_cases():
    from decimal import Decimal

    class _ListSub(list):
        pass

    class _RaiseEq:
        def __eq__(self, other):
            raise RuntimeError("eq exploded")

    # Deep non-cyclic nesting (lists and tuple dict keys) does not recurse.
    deep_a: object = 0
    deep_b: object = 0
    deep_key_a: object = 0
    deep_key_b: object = 0
    for _ in range(1200):
        deep_a = [deep_a]
        deep_b = [deep_b]
        deep_key_a = (deep_key_a,)
        deep_key_b = (deep_key_b,)
    assert realization._same_unvalidated_value(deep_a, deep_b) is True
    assert realization._same_unvalidated_value({deep_key_a: 1}, {deep_key_b: 1}) is True

    # Cyclic exact containers compare without RecursionError.
    cyc_a: list = []
    cyc_a.append(cyc_a)
    cyc_b: list = []
    cyc_b.append(cyc_b)
    assert realization._same_unvalidated_value(cyc_a, cyc_b) is True
    cyc_dict_a: dict = {}
    cyc_dict_a["self"] = cyc_dict_a
    cyc_dict_b: dict = {}
    cyc_dict_b["self"] = cyc_dict_b
    assert realization._same_unvalidated_value(cyc_dict_a, cyc_dict_b) is True

    # Unsupported types, subclasses, Decimal("sNaN"), and raising __eq__ return False.
    sub_a = _ListSub()
    sub_a.append(sub_a)
    sub_b = _ListSub()
    sub_b.append(sub_b)
    for left, right in (
        (sub_a, sub_b),
        (Decimal("sNaN"), Decimal("sNaN")),
        (_RaiseEq(), _RaiseEq()),
        ({True}, {1}),
        (frozenset({float("nan")}), frozenset({float("nan")})),
        ({True: 1}, {1: 1}),
        ({1: 1}, {1.0: 1}),
        ({0: 1}, {-0.0: 1}),
        ({False: 1}, {0: 1}),
        ({(True,): 1}, {(1,): 1}),
        ({(float("nan"),): 1}, {("nan",): 1}),
        ({float("nan"): 1}, {float("nan"): 2}),
    ):
        assert realization._same_unvalidated_value(left, right) is False

    # NaN dict keys (and tuple keys containing NaN) match reflexively.
    assert (
        realization._same_unvalidated_value({float("nan"): 1}, {float("nan"): 1})
        is True
    )
    assert (
        realization._same_unvalidated_value({(float("nan"),): 1}, {(float("nan"),): 1})
        is True
    )

    # accept() reports invalid_identity for matching deep/cyclic/NaN-key 0.4 identities
    # and stays unregistered without crashing on unsupported direct-caller objects.
    doc_04, digest = _load_fixture("obstacles.json")
    for bad_id in (deep_a, cyc_a, {float("nan"): 1}):
        bad_doc = copy.deepcopy(doc_04)
        bad_doc["id"] = bad_id
        with pytest.raises(realization.SpecMismatch) as raised:
            realization.accept(
                bad_doc,
                sha256=digest,
                world_id=bad_id,
                content_version=bad_doc["content_version"],
            )
        assert raised.value.reason == "invalid_identity"

    for bad_id in (sub_a, Decimal("sNaN"), _RaiseEq()):
        bad_doc = copy.deepcopy(doc_04)
        bad_doc["id"] = bad_id
        with pytest.raises(realization.SpecMismatch) as raised:
            realization.accept(
                bad_doc,
                sha256=digest,
                world_id=bad_id,
                content_version=bad_doc["content_version"],
            )
        assert raised.value.reason == "unregistered"


def test_world_worker_validates_required_run_and_reset_keys(tmp_path, monkeypatch):
    import types

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_msgs10 = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim8 = types.ModuleType("gz.sim8")
    for name in ("Joint", "Link", "Model", "TestFixture", "World", "world_entity"):
        setattr(gz_sim8, name, object)
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = object
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math7)
    monkeypatch.setitem(sys.modules, "gz.msgs10", gz_msgs10)
    monkeypatch.setitem(sys.modules, "gz.msgs10.contacts_pb2", gz_contacts)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)
    monkeypatch.setitem(sys.modules, "gz.transport13", gz_transport)

    import importlib

    import livingproof_sim_gazebo as pkg

    prev = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._world_worker")
        for bad, match in (
            ('{"models": [], "markers": [], "run": {"settle": 0.0}}', r"scenario\.dt"),
            (
                '{"models": [], "markers": [], "dt": 0.001, "run": {}}',
                r"scenario\.run\.settle",
            ),
            (
                '{"models": [], "markers": [], "dt": 0.001, "run": {"seconds": 0.1}}',
                r"scenario\.run\.settle",
            ),
            (
                '{"models": [], "markers": [], "reset": {"seconds": 0.1, "speed": 0.25}}',
                r"scenario\.dt",
            ),
            (
                '{"models": [], "markers": [], "dt": 0.001, "reset": {"speed": 0.25}}',
                r"scenario\.reset\.seconds",
            ),
            (
                '{"models": [], "markers": [], "dt": 0.001, "reset": {"seconds": 0.1}}',
                r"scenario\.reset\.speed",
            ),
        ):
            with pytest.raises(SystemExit, match=match):
                worker._load_scenario(bad)

        # Direct reset_main() calls bypassing _load_scenario also reject missing keys.
        for bad_scenario, match in (
            (
                {
                    "models": [],
                    "markers": [],
                    "reset": {"seconds": 0.1, "speed": 0.25},
                },
                r"scenario\.dt",
            ),
            (
                {"models": [], "markers": [], "dt": 0.001, "reset": {"speed": 0.25}},
                r"scenario\.reset\.seconds",
            ),
            (
                {"models": [], "markers": [], "dt": 0.001, "reset": {"seconds": 0.1}},
                r"scenario\.reset\.speed",
            ),
        ):
            with pytest.raises(SystemExit, match=match):
                worker.reset_main(tmp_path / "w.sdf", bad_scenario)

        # Direct main() call with empty run {} does not enter readback mode.
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_world_worker",
                str(tmp_path / "w.sdf"),
                '{"models": [], "markers": [], "dt": 0.001, "run": {}}',
            ],
        )
        with pytest.raises(SystemExit, match=r"scenario\.run\.settle"):
            worker.main()
    finally:
        if prev is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev
        if had_attr:
            pkg._world_worker = prev_attr
        elif hasattr(pkg, "_world_worker"):
            delattr(pkg, "_world_worker")


def test_realization_and_world_worker_hardening(tmp_path, monkeypatch):
    import importlib
    import subprocess
    import sys
    import types
    from unittest.mock import patch

    import livingproof_sim_gazebo as pkg

    # 1. load_realizations() rejects non-finite float overflow as SpecError.
    bad_dir = tmp_path / "reals"
    bad_dir.mkdir()
    (bad_dir / "bad.gazebo.json").write_text('{"x": 1e309}', encoding="utf-8")
    with pytest.raises(realization.SpecError, match="not valid JSON"):
        realization.load_realizations(bad_dir)

    # 2. realization._worker() rejects 1e309 and excess nesting depth as RuntimeError,
    #    and bounds post-kill wait(timeout=5) without masking TimeoutExpired.
    class _FakeProc:
        def __init__(self, returncode, stdout, stderr, *, timeout_always=False):
            self.pid = 555
            self.returncode = returncode
            self._stdout = stdout
            self._stderr = stderr
            self._timeout_always = timeout_always
            self.timeouts = []
            self.wait_timeouts = []

        def communicate(self, timeout=None):
            self.timeouts.append(timeout)
            if self._timeout_always:
                raise subprocess.TimeoutExpired(cmd="worker", timeout=timeout or 1)
            return self._stdout, self._stderr

        def wait(self, timeout=None):
            self.wait_timeouts.append(timeout)
            if self._timeout_always:
                raise subprocess.TimeoutExpired(cmd="worker", timeout=timeout or 1)
            return self.returncode

    for bad_stdout in ('{"x": 1e309}\n', "[" * 10000 + "]" * 10000 + "\n"):
        fake = _FakeProc(0, bad_stdout, "")
        with (
            patch.object(realization.subprocess, "Popen", return_value=fake),
            pytest.raises(RuntimeError, match="invalid JSON"),
        ):
            realization._worker("<sdf/>", {"models": [], "markers": []})

    hung = _FakeProc(None, "", "", timeout_always=True)
    killed = []
    with (
        patch.object(realization.subprocess, "Popen", return_value=hung),
        patch.object(realization, "_kill_worker_group", side_effect=killed.append),
        pytest.raises(RuntimeError, match="category=world_worker_timeout") as exc_to,
    ):
        realization._worker("<sdf/>", {"models": [], "markers": []}, timeout=3.0)
    assert exc_to.value.__cause__ is None
    assert killed == [hung]
    assert hung.timeouts == [3.0]
    assert hung.wait_timeouts == [5]

    # 3. _world_worker _require_entity, _load_scenario, paused ticks, and stride > 1 live pose.
    callbacks = {}
    world_ent_value = {"id": 1}
    pose_x = {"val": 0.0}
    vel_cmds = []
    pose_reads = {"count": 0}

    class _Vec:
        def __init__(self, x, y=0.0, z=0.0):
            self._x, self._y, self._z = x, y, z

        def x(self):
            return self._x

        def y(self):
            return self._y

        def z(self):
            return self._z

    class _Pose:
        def pos(self):
            pose_reads["count"] += 1
            return _Vec(pose_x["val"])

    class _FakeLink:
        def __init__(self, _ent):
            pass

        def enable_bounding_box_checks(self, _ecm, _flag):
            pass

        def enable_velocity_checks(self, _ecm, _flag):
            pass

        def world_pose(self, _ecm):
            return _Pose()

        def world_linear_velocity(self, _ecm):
            return _Vec(0.0)

    class _FakeJoint:
        def __init__(self, ent):
            self.ent = ent

        def set_velocity(self, _ecm, vals):
            vel_cmds.append((self.ent, vals[0]))

    class _FakeModel:
        def __init__(self, _ent):
            pass

        def link_by_name(self, _ecm, _name):
            return 2

        def joint_by_name(self, _ecm, name):
            return name

    class _FakeWorld:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, _name):
            return 1

    class _Info:
        def __init__(self, iterations, paused=False):
            self.iterations = iterations
            self.paused = paused

    class _FakeServer:
        def run(self, _blocking, total, _paused):
            if total == 5:
                # Emit paused ticks before real ticks in reset_main() phase='before'.
                callbacks["pre"](_Info(0, paused=True), None)
                callbacks["post"](_Info(0, paused=True), None)
                callbacks["pre"](_Info(1), None)
                callbacks["post"](_Info(1), None)
            elif total == 3:
                # stride=2 targeted run: paused tick must be skipped; iter 2 records
                # sample at x=0.0, then pose moves to 0.5 before iter 3 pre().
                callbacks["pre"](_Info(0, paused=True), None)
                callbacks["post"](_Info(0, paused=True), None)
                pose_x["val"] = 0.0
                callbacks["pre"](_Info(1), None)
                callbacks["post"](_Info(1), None)
                callbacks["pre"](_Info(2), None)
                callbacks["post"](_Info(2), None)  # sample recorded at x=0.0
                pose_x["val"] = (
                    0.5  # moved after last sample; iter 3 pre() must read live 0.5
                )
                callbacks["pre"](_Info(3), None)
                callbacks["post"](_Info(3), None)
            return True

    class _FakeFixture:
        def __init__(self, _path):
            pass

        def on_pre_update(self, cb):
            callbacks["pre"] = cb

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _FakeServer()

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_msgs10 = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim8 = types.ModuleType("gz.sim8")
    gz_sim8.Joint = _FakeJoint
    gz_sim8.Link = _FakeLink
    gz_sim8.Model = _FakeModel
    gz_sim8.TestFixture = _FakeFixture
    gz_sim8.World = _FakeWorld
    gz_sim8.world_entity = lambda _ecm: world_ent_value["id"]
    gz_transport13 = types.ModuleType("gz.transport13")
    gz_transport13.Node = type(
        "_Node", (), {"subscribe": lambda self, *_a, **_kw: True}
    )

    for name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math7),
        ("gz.msgs10", gz_msgs10),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim8),
        ("gz.transport13", gz_transport13),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    prev = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._world_worker")
        for bad_ent in (0, -1, False, True, None):
            with pytest.raises(RuntimeError, match="missing model"):
                worker._require_entity(bad_ent, "model", "m")
        for bad_json in ('{"x": 1e309}', "[" * 10000 + "]" * 10000):
            with pytest.raises(SystemExit, match="invalid scenario JSON"):
                worker._load_scenario(bad_json)

        # world_entity == 0 raises RuntimeError mentioning "world".
        world_ent_value["id"] = 0
        with pytest.raises(RuntimeError, match="missing world"):
            worker.reset_main(
                tmp_path / "w.sdf",
                {
                    "models": [],
                    "markers": [],
                    "dt": 0.01,
                    "reset": {"seconds": 0.01, "speed": 0.1},
                },
            )

        # Stride=2 targeted run reads live pose instead of stale samples[-1] (x=0.0).
        world_ent_value["id"] = 1
        monkeypatch.setattr(
            worker,
            "read_back",
            lambda *_a, **_kw: {
                "boxes": {},
                "rot": {},
                "quats": {},
                "probe": [0.0, 0.0, 0.0],
            },
        )
        import io
        import json
        from contextlib import redirect_stdout

        buf = io.StringIO()
        scenario_json = (
            '{"models": [], "markers": [], "dt": 0.01, "stride": 2, '
            '"run": {"settle": 0.0, "seconds": 0.03, "axis": "x", '
            '"speed": 1.0, "target": 0.5}}'
        )
        monkeypatch.setattr(
            sys, "argv", ["_world_worker", str(tmp_path / "w.sdf"), scenario_json]
        )
        with redirect_stdout(buf):
            worker.main()
        result = json.loads(buf.getvalue().strip())
        assert len(result["samples"]) == 1  # paused iter 0 and odd iters 1, 3 skipped
        assert result["samples"][0]["x"] == 0.0
        # iter 1 & 2 drove at 1.0; iter 3 read live 0.5 == target so v == 0.0 (not stale 0.0 -> 1.0).
        assert vel_cmds == [
            ("probe-x", 1.0),
            ("probe-y", 0.0),
            ("probe-x", 1.0),
            ("probe-y", 0.0),
            ("probe-x", 0.0),
            ("probe-y", 0.0),
        ]
        assert pose_reads["count"] >= 3
    finally:
        if prev is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev
        if had_attr:
            pkg._world_worker = prev_attr
        elif hasattr(pkg, "_world_worker"):
            delattr(pkg, "_world_worker")


def test_world_worker_rejects_reset_and_run_and_rounds_settle_steps(monkeypatch):
    import importlib
    import sys
    import types

    import livingproof_sim_gazebo as pkg

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_msgs10 = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim8 = types.ModuleType("gz.sim8")
    for name in ("Joint", "Link", "Model", "TestFixture", "World"):
        setattr(gz_sim8, name, object)
    gz_sim8.world_entity = lambda _ecm: 1
    gz_transport13 = types.ModuleType("gz.transport13")
    gz_transport13.Node = type(
        "_Node", (), {"subscribe": lambda self, *_a, **_kw: True}
    )
    for name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math7),
        ("gz.msgs10", gz_msgs10),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim8),
        ("gz.transport13", gz_transport13),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    prev = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._world_worker")
        with pytest.raises(SystemExit, match="both 'reset' and 'run'"):
            worker._load_scenario(
                '{"models": [], "markers": [], "dt": 0.001, '
                '"reset": {"seconds": 0.1, "speed": 0.25}, '
                '"run": {"settle": 0.0}}'
            )
        parsed = worker._load_scenario(
            '{"models": [], "markers": [], "dt": 0.001, '
            '"reset": {"seconds": 0.1, "speed": 0.25}, "run": null}'
        )
        assert parsed["run"] is None
        parsed_reset_null = worker._load_scenario(
            '{"models": [], "markers": [], "dt": 0.001, '
            '"reset": null, "run": {"settle": 0.0}}'
        )
        assert parsed_reset_null["reset"] is None
        parsed_reset_only_null = worker._load_scenario(
            '{"models": [], "markers": [], "reset": null}'
        )
        assert parsed_reset_only_null["reset"] is None
        called_reset = []
        monkeypatch.setattr(
            worker, "reset_main", lambda *args: called_reset.append(args)
        )
        monkeypatch.setattr(
            worker,
            "TestFixture",
            lambda *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("reached TestFixture")
            ),
        )
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_world_worker",
                "unused.sdf",
                '{"models": [], "markers": [], "reset": null}',
            ],
        )
        with pytest.raises(RuntimeError, match="reached TestFixture"):
            worker.main()
        assert called_reset == []
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_world_worker",
                "unused.sdf",
                '{"models": [], "markers": [], "dt": -1, "reset": null}',
            ],
        )
        with pytest.raises(ValueError, match="must be > 0"):
            worker.main()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_world_worker",
                "unused.sdf",
                '{"models": [], "markers": [], "reset": null, "run": {"settle": 0.0}}',
            ],
        )
        with pytest.raises(SystemExit, match="expected scenario.dt"):
            worker.main()
        assert called_reset == []
        assert worker._step_count(0.29, 0.001, label="settle") == 290
        assert worker._step_count(0.3, 0.001, label="settle") == 300
        assert worker._step_count(0.003, 0.001, label="settle") == 3
    finally:
        if prev is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev
        if had_attr:
            pkg._world_worker = prev_attr
        elif hasattr(pkg, "_world_worker"):
            delattr(pkg, "_world_worker")


def test_world_worker_pre_settle_cutoff_matches_step_count(monkeypatch, tmp_path):
    import importlib
    import sys
    import types

    import livingproof_sim_gazebo as pkg

    captured = {}

    class _FakeServer:
        def set_update_rate(self, _r):
            pass

        def run(self, _blocking, iterations, _paused):
            for i in range(1, iterations + 1):
                captured["pre"](
                    types.SimpleNamespace(iterations=i, paused=False), object()
                )
                captured["post"](
                    types.SimpleNamespace(iterations=i, paused=False), object()
                )
            return True

    class _FakeFixture:
        def __init__(self, _path):
            self._server = _FakeServer()

        def on_pre_update(self, fn):
            captured["pre"] = fn

        def on_post_update(self, fn):
            captured["post"] = fn

        def finalize(self):
            pass

        def server(self):
            return self._server

    velocities = {"x": [], "y": []}

    class _FakeJoint:
        def __init__(self, ent):
            self._ent = ent

        def set_velocity(self, _ecm, vals):
            velocities[self._ent].append(vals[0])

    class _FakeModel:
        def __init__(self, _ent):
            pass

        def link_by_name(self, _ecm, _name):
            return 10

        def joint_by_name(self, _ecm, name):
            return "x" if name == "probe-x" else "y"

    class _FakeVec:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self._x, self._y, self._z = x, y, z

        def x(self):
            return self._x

        def y(self):
            return self._y

        def z(self):
            return self._z

    class _FakePose:
        def pos(self):
            return _FakeVec(0.0, 0.0, 0.1)

    class _FakeLink:
        def __init__(self, _ent):
            pass

        def enable_bounding_box_checks(self, _ecm, _on):
            pass

        def enable_velocity_checks(self, _ecm, _on):
            pass

        def world_pose(self, _ecm):
            return _FakePose()

        def world_linear_velocity(self, _ecm):
            return _FakeVec()

    class _FakeWorld:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, _name):
            return 20

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_msgs10 = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim8 = types.ModuleType("gz.sim8")
    gz_sim8.Joint = _FakeJoint
    gz_sim8.Link = _FakeLink
    gz_sim8.Model = _FakeModel
    gz_sim8.TestFixture = _FakeFixture
    gz_sim8.World = _FakeWorld
    gz_sim8.world_entity = lambda _ecm: 1
    gz_transport13 = types.ModuleType("gz.transport13")
    gz_transport13.Node = type(
        "_Node", (), {"subscribe": lambda self, *_a, **_kw: True}
    )
    for name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math7),
        ("gz.msgs10", gz_msgs10),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim8),
        ("gz.transport13", gz_transport13),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    prev = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._world_worker")
        # settle=0.0019, seconds=0.0, dt=0.001 -> round=2 steps; must never drive on step 2.
        velocities["x"].clear()
        velocities["y"].clear()
        scenario_json = json.dumps(
            {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "run": {
                    "settle": 0.0019,
                    "seconds": 0.0,
                    "axis": "x",
                    "speed": 0.25,
                },
            }
        )
        monkeypatch.setattr(
            sys, "argv", ["_world_worker", str(tmp_path / "w.sdf"), scenario_json]
        )
        worker.main()
        assert velocities["x"] == [0.0, 0.0]

        # settle=0.0016, seconds=0.001, dt=0.001 -> settle 2 steps, drive only step 3.
        velocities["x"].clear()
        velocities["y"].clear()
        scenario_json2 = json.dumps(
            {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "run": {
                    "settle": 0.0016,
                    "seconds": 0.001,
                    "axis": "x",
                    "speed": 0.25,
                },
            }
        )
        monkeypatch.setattr(
            sys, "argv", ["_world_worker", str(tmp_path / "w.sdf"), scenario_json2]
        )
        worker.main()
        assert velocities["x"] == [0.0, 0.0, 0.25]
    finally:
        if prev is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev
        if had_attr:
            pkg._world_worker = prev_attr
        elif hasattr(pkg, "_world_worker"):
            delattr(pkg, "_world_worker")


def test_realization_rejects_geometry_place_collision_and_duplicate_boundary_edges():
    from livingproof_sim_gazebo.realization import (
        Unsupported,
        default_realization,
        supported,
    )

    spec_path = FIXTURES_04 / "released" / "ramp-ada" / "0.1.0" / "world.json"
    base_world = json.loads(spec_path.read_text(encoding="utf-8"))
    ext = default_realization(base_world["id"], base_world["content_version"])

    colliding = json.loads(json.dumps(base_world))
    colliding["places"].append(
        {"name": "floor", "type": "pose", "position": [0.0, 0.0, 0.0], "yaw_deg": 0.0}
    )
    with pytest.raises(Unsupported, match="collides with a geometry name"):
        supported(colliding, ext)

    dup_edge = json.loads(json.dumps(base_world))
    dup_edge["boundaries"] = {
        "vertices": [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]],
        "edges": [
            {"name": "e1", "kind": "wall"},
            {"name": "e1", "kind": "wall"},
            {"name": "e3", "kind": "floor-edge"},
        ],
    }
    with pytest.raises(Unsupported, match="is duplicated"):
        supported(dup_edge, ext)


def test_realization_loader_identity_file_and_worker_cleanup(monkeypatch, tmp_path):
    import signal
    import subprocess
    from unittest.mock import patch

    from livingproof_sim_gazebo import realization

    # 1. load_realizations() rejects reserved internal key "_path".
    spoof_dir = tmp_path / "spoof"
    spoof_dir.mkdir()
    (spoof_dir / "custom-0.1.0.gazebo.json").write_text(
        json.dumps(
            {
                "world_id": "custom",
                "world_version": "0.1.0",
                "world_format": "livingproof-world/0.4",
                "_path": "spoofed",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(realization.SpecError, match="reserved internal key '_path'"):
        realization.load_realizations(spoof_dir)

    # 2. load_realizations() wraps OSError (e.g. directory named *.gazebo.json).
    dir_err_root = tmp_path / "dir_err"
    (dir_err_root / "entry.gazebo.json").mkdir(parents=True)
    with pytest.raises(realization.SpecError, match="could not be read"):
        realization.load_realizations(dir_err_root)

    # 3. accept() reports invalid_identity_file for empty/non-string world_id or world_version.
    for bad_id, bad_ver, req_id, req_ver in (
        ("", "0.1.0", "", "0.1.0"),
        ("w", "", "w", ""),
        (None, "0.1.0", None, "0.1.0"),
        (123, "0.1.0", 123, "0.1.0"),
        (True, "0.1.0", True, "0.1.0"),
        ("", "0.1.0", "hallway-open", "0.1.0"),
    ):
        bad_root = (
            tmp_path / f"bad_id_{type(bad_id).__name__}_{bad_id}_{bad_ver}_{req_id}"
        )
        bad_root.mkdir()
        (bad_root / "bad.gazebo.json").write_text(
            json.dumps(
                {
                    "world_id": bad_id,
                    "world_version": bad_ver,
                    "world_format": "livingproof-world/0.4",
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(realization.SpecMismatch) as exc_info:
            realization.accept(
                {
                    "id": req_id,
                    "content_version": req_ver,
                    "format": "livingproof-world/0.4",
                },
                sha256="0" * 64,
                world_id=req_id,
                content_version=req_ver,
                root=bad_root,
            )
        assert exc_info.value.reason == "invalid_identity_file"
        assert "world_id and world_version to non-empty strings" in str(exc_info.value)

    # Duplicate empty world_id files report duplicate_request rather than invalid_identity_file.
    dup_empty_root = tmp_path / "dup_empty"
    dup_empty_root.mkdir()
    for name in ("a.gazebo.json", "b.gazebo.json"):
        (dup_empty_root / name).write_text(
            json.dumps(
                {
                    "world_id": "",
                    "world_version": "0.1.0",
                    "world_format": "livingproof-world/0.4",
                }
            ),
            encoding="utf-8",
        )
    with pytest.raises(realization.SpecMismatch) as dup_exc:
        realization.accept(
            {"id": "", "content_version": "0.1.0", "format": "livingproof-world/0.4"},
            sha256="0" * 64,
            world_id="",
            content_version="0.1.0",
            root=dup_empty_root,
        )
    assert dup_exc.value.reason == "duplicate_request"

    # 4. _kill_worker_group delegates to signal_process_group(..., SIGKILL, fallback_kill=True).
    seen_calls = []
    fake_proc = object()
    with patch.object(
        realization,
        "signal_process_group",
        side_effect=lambda proc, sig, *, fallback_kill=False: (
            seen_calls.append((proc, sig, fallback_kill)) or True
        ),
    ):
        realization._kill_worker_group(fake_proc)
    assert seen_calls == [(fake_proc, signal.SIGKILL, True)]

    # 5. _worker() suppresses ValueError and UnicodeError during cleanup wait()
    #    and still closes stdout/stderr in finally.
    for cleanup_exc in (
        ValueError("closed pipe"),
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"),
    ):
        calls = {"count": 0}
        wait_calls = []
        closed = []

        class _FakeStream:
            closed = False

            def __init__(self, stream_name, closed_log):
                self._name = stream_name
                self._closed_log = closed_log

            def close(self):
                self._closed_log.append(self._name)
                self.closed = True

        def _make_cleanup_popen(
            counter, exc, closed_log, waits, stream_cls=_FakeStream
        ):
            class _CleanupPopen:
                returncode = None
                pid = 12345

                def __init__(self):
                    self.stdout = stream_cls("stdout", closed_log)
                    self.stderr = stream_cls("stderr", closed_log)

                def communicate(self, timeout=None):
                    counter["count"] += 1
                    raise subprocess.TimeoutExpired(cmd="worker", timeout=timeout)

                def wait(self, timeout=None):
                    waits.append(timeout)
                    raise exc

            return _CleanupPopen()

        with (
            monkeypatch.context() as mp,
            patch.object(realization, "_kill_worker_group") as kill_mock,
        ):
            mp.setattr(
                subprocess,
                "Popen",
                lambda *_a, _c=calls, _e=cleanup_exc, _log=closed, _w=wait_calls, **_kw: (
                    _make_cleanup_popen(_c, _e, _log, _w)
                ),
            )
            with pytest.raises(RuntimeError, match="category=world_worker_timeout"):
                realization._worker("<sdf/>", {"models": [], "markers": []})
        kill_mock.assert_called_once()
        assert calls["count"] == 1
        assert wait_calls == [5]
        assert closed == ["stdout", "stderr"]


def test_world_worker_scenario_validation_reset_finiteness_and_run_bbox(
    monkeypatch, tmp_path, capsys
):
    import importlib
    import sys
    import types
    from unittest.mock import patch

    import livingproof_sim_gazebo as pkg

    callbacks = {}
    bbox_calls = []
    probe_xyz = {"val": (0.0, 0.0, 0.1)}
    drive_xyz = {"val": (0.25, 0.0, 0.1)}
    phase_state = {"in_drive": False}
    iter_box = {"val": 0}

    class _Vec:
        def __init__(self, x, y=0.0, z=0.0):
            self._x, self._y, self._z = x, y, z

        def x(self):
            return self._x

        def y(self):
            return self._y

        def z(self):
            return self._z

    class _Pose:
        def __init__(self, xyz):
            self._xyz = xyz

        def pos(self):
            return _Vec(*self._xyz)

    class _FakeLink:
        def __init__(self, ent):
            self._ent = ent

        def enable_bounding_box_checks(self, _ecm, enabled):
            bbox_calls.append((self._ent, enabled))

        def enable_velocity_checks(self, _ecm, _enabled):
            pass

        def world_pose(self, _ecm):
            return _Pose(
                drive_xyz["val"] if phase_state["in_drive"] else probe_xyz["val"]
            )

        def world_linear_velocity(self, _ecm):
            return _Vec(0.0, 0.0, 0.0)

    class _FakeJoint:
        def __init__(self, _ent):
            pass

        def set_velocity(self, _ecm, _vals):
            pass

    class _FakeModel:
        def __init__(self, _ent):
            pass

        def link_by_name(self, _ecm, name):
            return name

        def joint_by_name(self, _ecm, name):
            return name

    class _FakeWorld:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, name):
            return name

    class _Info:
        def __init__(self, iterations, paused=False):
            self.iterations = iterations
            self.paused = paused

    class _FakeServer:
        def run(self, _blocking, total, _paused):
            if total == 5:
                phase_state["in_drive"] = False
                for i in range(1, 6):
                    iter_box["val"] = i
                    callbacks["pre"](_Info(i), None)
                    callbacks["post"](_Info(i), None)
            else:
                phase_state["in_drive"] = True
                for i in range(1, total + 1):
                    callbacks["pre"](_Info(i), None)
                    callbacks["post"](_Info(i), None)
            return True

    class _FakeFixture:
        def __init__(self, _path):
            pass

        def on_pre_update(self, cb):
            callbacks["pre"] = cb

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _FakeServer()

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_msgs10 = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim8 = types.ModuleType("gz.sim8")
    gz_sim8.Joint = _FakeJoint
    gz_sim8.Link = _FakeLink
    gz_sim8.Model = _FakeModel
    gz_sim8.TestFixture = _FakeFixture
    gz_sim8.World = _FakeWorld
    gz_sim8.world_entity = lambda _ecm: 1
    gz_transport13 = types.ModuleType("gz.transport13")
    gz_transport13.Node = type(
        "_Node", (), {"subscribe": lambda self, *_a, **_kw: True}
    )
    for name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math7),
        ("gz.msgs10", gz_msgs10),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim8),
        ("gz.transport13", gz_transport13),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    prev = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._world_worker")

        # 1. @scenario UTF-8 and OSError handling (including filename).
        bad_utf8 = tmp_path / "bad_utf8.json"
        bad_utf8.write_bytes(b"\xff\xfe")
        with pytest.raises(SystemExit, match=r"bad_utf8\.json is not valid UTF-8"):
            worker._load_scenario(f"@{bad_utf8}")
        with pytest.raises(
            SystemExit, match=r"could not read scenario file missing\.json"
        ):
            worker._load_scenario(f"@{tmp_path / 'missing.json'}")

        # 2. Unknown run/reset keys rejected with allowed keys while run.name remains accepted.
        with pytest.raises(
            SystemExit, match=r"unexpected scenario\.run key.*expected keys from"
        ):
            worker._load_scenario(
                '{"models": [], "markers": [], "dt": 0.001, '
                '"run": {"settle": 0.0, "stride": 2}}'
            )
        with pytest.raises(
            SystemExit, match=r"unexpected scenario\.reset key.*expected keys from"
        ):
            worker._load_scenario(
                '{"models": [], "markers": [], "dt": 0.001, '
                '"reset": {"seconds": 0.1, "speed": 0.2, "extra": 1}}'
            )
        parsed = worker._load_scenario(
            '{"models": [], "markers": [], "dt": 0.001, '
            '"run": {"name": "floor", "settle": 0.1, "axis": null}}'
        )
        assert parsed["run"]["name"] == "floor"

        # 3. Non-str subclass key rejected in run and reset.
        class _StrSub(str):
            pass

        with (
            patch.object(
                worker,
                "strict_json_loads",
                return_value={
                    "models": [],
                    "markers": [],
                    "dt": 0.001,
                    "run": {_StrSub("settle"): 0.0},
                },
            ),
            pytest.raises(SystemExit, match="unexpected scenario.run key"),
        ):
            worker._load_scenario("{}")
        with (
            patch.object(
                worker,
                "strict_json_loads",
                return_value={
                    "models": [],
                    "markers": [],
                    "dt": 0.001,
                    "reset": {_StrSub("seconds"): 0.1, "speed": 0.2},
                },
            ),
            pytest.raises(SystemExit, match="unexpected scenario.reset key"),
        ):
            worker._load_scenario("{}")

        # 4. reset_main() reads before at iteration >= 3 (retaining latest read through iter 5).
        seen_iters = []
        monkeypatch.setattr(
            worker,
            "read_back",
            lambda *_a, **_kw: (
                seen_iters.append(iter_box["val"])
                or {
                    "boxes": {},
                    "rotation_deg": {},
                    "rotation_quat": {},
                    "places": {},
                    "gravity": [0.0, 0.0, -9.81],
                    "probe": [float(iter_box["val"]) * 0.01, 0.0, 0.1],
                }
            ),
        )
        drive_xyz["val"] = (0.30, 0.0, 0.1)
        worker.reset_main(
            tmp_path / "w.sdf",
            {
                "models": ["floor"],
                "markers": [],
                "dt": 0.01,
                "reset": {"seconds": 0.02, "speed": 0.25},
            },
        )
        payload = json.loads(capsys.readouterr().out)
        assert seen_iters == [3, 4, 5]
        assert payload["before"]["probe"] == [0.05, 0.0, 0.1]
        assert payload["moved_x"] == pytest.approx(0.25, abs=1e-12)

        # 5. reset_main() rejects non-finite y and z during drive.
        for bad_drive in ((0.25, float("nan"), 0.1), (0.25, 0.0, float("inf"))):
            drive_xyz["val"] = bad_drive
            with pytest.raises(RuntimeError, match="non-finite probe state"):
                worker.reset_main(
                    tmp_path / "w.sdf",
                    {
                        "models": ["floor"],
                        "markers": [],
                        "dt": 0.01,
                        "reset": {"seconds": 0.02, "speed": 0.25},
                    },
                )

        # 6. main() skips enable_bounding_box_checks() in run mode and keeps it in readback mode.
        bbox_calls.clear()
        drive_xyz["val"] = (0.0, 0.0, 0.1)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_world_worker",
                str(tmp_path / "w.sdf"),
                json.dumps(
                    {
                        "models": ["floor"],
                        "markers": [],
                        "dt": 0.01,
                        "run": {"settle": 0.0, "seconds": 0.02},
                    }
                ),
            ],
        )
        worker.main()
        _ = capsys.readouterr()
        assert bbox_calls == []

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_world_worker",
                str(tmp_path / "w.sdf"),
                json.dumps({"models": ["floor"], "markers": []}),
            ],
        )
        worker.main()
        _ = capsys.readouterr()
        assert bbox_calls == [("link", True)]
    finally:
        if prev is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev
        if had_attr:
            pkg._world_worker = prev_attr
        elif hasattr(pkg, "_world_worker"):
            delattr(pkg, "_world_worker")


def test_world_aabb_rejects_inverted_box_and_load_realizations_rejects_file(
    tmp_path, monkeypatch
):
    import sys
    import types

    if "gz" not in sys.modules:
        monkeypatch.setitem(sys.modules, "gz", types.ModuleType("gz"))
        monkeypatch.setitem(sys.modules, "gz.math7", types.ModuleType("gz.math7"))
        monkeypatch.setitem(sys.modules, "gz.msgs10", types.ModuleType("gz.msgs10"))
        gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
        gz_contacts.Contacts = object
        monkeypatch.setitem(sys.modules, "gz.msgs10.contacts_pb2", gz_contacts)
        gz_transport = types.ModuleType("gz.transport13")
        gz_transport.Node = object
        monkeypatch.setitem(sys.modules, "gz.transport13", gz_transport)
        gz_sim8 = types.ModuleType("gz.sim8")
        gz_sim8.Joint = object
        gz_sim8.Link = object
        gz_sim8.Model = object
        gz_sim8.TestFixture = object
        gz_sim8.World = object
        gz_sim8.world_entity = lambda _ecm: 0
        monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)
    from livingproof_sim_gazebo import _world_worker as ww

    class _Vec:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Quat:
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
            return _Quat()

    class _Box:
        def __init__(self, lo, hi):
            self._lo = _Vec(*lo)
            self._hi = _Vec(*hi)

        def min(self):
            return self._lo

        def max(self):
            return self._hi

    with pytest.raises(ValueError, match="inverted bounding box"):
        ww.world_aabb(_Box((1e308, 1e308, 1e308), (-1e308, -1e308, -1e308)), _Pose())

    not_a_dir = tmp_path / "realizations.json"
    not_a_dir.write_text("{}", encoding="utf-8")
    with pytest.raises(realization.SpecError, match="not a directory"):
        realization.load_realizations(not_a_dir)

    broken_link = tmp_path / "broken_realizations"
    broken_link.symlink_to(tmp_path / "missing_target")
    with pytest.raises(realization.SpecError, match="not a directory"):
        realization.load_realizations(broken_link)

    assert realization.load_realizations(tmp_path / "does_not_exist") == []


def test_world_worker_sanitizes_errors_and_suppresses_cleanup_oserror(monkeypatch):
    import tempfile

    secret = "/tmp/secret-world-path-92a1"

    # Setup OSError maps to world_worker_setup_error without leaking path.
    def _fail_tmpdir(*_a, **_kw):
        raise PermissionError(f"denied {secret}")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _fail_tmpdir)
    with pytest.raises(
        RuntimeError, match="category=world_worker_setup_error"
    ) as exc_setup:
        realization._worker("<sdf/>", {"models": [], "markers": []})
    assert secret not in str(exc_setup.value)
    assert exc_setup.value.__cause__ is None

    # TemporaryDirectory cleanup OSError does not mask launch or I/O error.
    class _FailingCleanupDir:
        def __init__(self, prefix="gazebo-world-"):
            self._real = tempfile.mkdtemp(prefix=prefix)
            self.name = self._real

        def cleanup(self):
            import shutil

            shutil.rmtree(self._real, ignore_errors=True)
            raise OSError(f"cleanup failed {secret}")

    monkeypatch.setattr(tempfile, "TemporaryDirectory", _FailingCleanupDir)
    monkeypatch.setattr(
        realization.subprocess,
        "Popen",
        lambda *_a, **_kw: (_ for _ in ()).throw(FileNotFoundError(secret)),
    )
    with pytest.raises(
        RuntimeError, match="category=world_worker_launch_error"
    ) as exc_launch:
        realization._worker("<sdf/>", {"models": [], "markers": []})
    assert secret not in str(exc_launch.value)
    assert exc_launch.value.__cause__ is None

    class _IoProc:
        pid = 999
        returncode = None
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            raise OSError(f"io boom {secret}")

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(realization.subprocess, "Popen", lambda *_a, **_kw: _IoProc())
    monkeypatch.setattr(realization, "_kill_worker_group", lambda _p: None)
    with pytest.raises(RuntimeError, match="category=world_worker_io_error") as exc_io:
        realization._worker("<sdf/>", {"models": [], "markers": []})
    assert secret not in str(exc_io.value)
    assert exc_io.value.__cause__ is None


def test_nan_key_multiset_worker_value_error_and_load_scenario_oserror(
    tmp_path, monkeypatch
):
    import importlib
    import sys
    import types

    # 1. Duplicate NaN keys compare as a multiset regardless of insertion order,
    #    stay iterative at depth > 1000, memoize DAGs, and handle tuple/cyclic keys.
    k1, k2 = float("nan"), float("nan")
    assert realization._same_unvalidated_value({k1: 1, k2: 2}, {k1: 2, k2: 1}) is True
    assert realization._same_unvalidated_value({k1: 1, k2: 2}, {k1: 2, k2: 3}) is False
    assert (
        realization._same_unvalidated_value(
            {k1: 1, k2: 2, "s": 9}, {k1: 2, k2: 1, "s": 9}
        )
        is True
    )
    assert (
        realization._same_unvalidated_value(
            {k1: 1, k2: 2, "s": 9}, {k1: 2, k2: 1, "s": 8}
        )
        is False
    )
    assert (
        realization._same_unvalidated_value(
            {(k1, 1): [10], (k2, 1): [20]}, {(k1, 1): [20], (k2, 1): [10]}
        )
        is True
    )
    assert (
        realization._same_unvalidated_value(
            {(k1, 1): [10], (k2, 1): [20]}, {(k1, 1): [20], (k2, 1): [30]}
        )
        is False
    )
    dag_a = dag_b = 1
    dag_c = 2
    for _ in range(40):
        dag_a = {k1: dag_a, k2: dag_a}
        dag_b = {k1: dag_b, k2: dag_b}
        dag_c = {k1: dag_c, k2: dag_c}
    assert realization._same_unvalidated_value(dag_a, dag_b) is True
    assert realization._same_unvalidated_value(dag_a, dag_c) is False
    chain_a = chain_b = 1
    for _ in range(1500):
        chain_a = {k1: chain_a, k2: 0}
        chain_b = {k1: 0, k2: chain_b}
    assert realization._same_unvalidated_value(chain_a, chain_b) is True
    cyc_a1: dict = {}
    cyc_a2: dict = {}
    cyc_b1: dict = {}
    cyc_b2: dict = {}
    cyc_a1[k1], cyc_a1[k2] = cyc_a2, 1
    cyc_a2[k1], cyc_a2[k2] = cyc_a1, 2
    cyc_b1[k1], cyc_b1[k2] = 1, cyc_b2
    cyc_b2[k1], cyc_b2[k2] = 2, cyc_b1
    assert realization._same_unvalidated_value(cyc_a1, cyc_b1) is True
    cyc_c: dict = {}
    cyc_d: dict = {}
    cyc_c[k1], cyc_c[k2] = cyc_c, 1
    cyc_d[k1], cyc_d[k2] = cyc_d, 2
    assert realization._same_unvalidated_value(cyc_c, cyc_d) is False

    # 2. _worker() sanitizes UnicodeEncodeError and ValueError during setup.
    with pytest.raises(
        RuntimeError, match="category=world_worker_setup_error"
    ) as exc_surrogate:
        realization._worker("\ud800", {"models": [], "markers": []})
    assert exc_surrogate.value.__cause__ is None
    with pytest.raises(
        RuntimeError, match="category=world_worker_setup_error"
    ) as exc_nan:
        realization._worker(
            "<sdf/>", {"models": [], "markers": [], "bad": float("nan")}
        )
    assert exc_nan.value.__cause__ is None

    # 3. _load_scenario() omits full directory path when OSError has empty strerror.
    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_msgs10 = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim8 = types.ModuleType("gz.sim8")
    for attr in ("Joint", "Link", "Model", "TestFixture", "World", "world_entity"):
        setattr(gz_sim8, attr, object)
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = object
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math7)
    monkeypatch.setitem(sys.modules, "gz.msgs10", gz_msgs10)
    monkeypatch.setitem(sys.modules, "gz.msgs10.contacts_pb2", gz_contacts)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)
    monkeypatch.setitem(sys.modules, "gz.transport13", gz_transport)

    import livingproof_sim_gazebo as pkg

    prev = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._world_worker")
        secret_dir = tmp_path / "private_dir_marker"
        secret_dir.mkdir()
        scenario_file = secret_dir / "scenario.json"
        real_open = worker.os.open

        def _boom_open(path, *args, **kwargs):
            if Path(path) == scenario_file:
                raise OSError(None, "")
            return real_open(path, *args, **kwargs)

        monkeypatch.setattr(worker.os, "open", _boom_open)
        with pytest.raises(SystemExit) as exc_load:
            worker._load_scenario(f"@{scenario_file}")
        msg = str(exc_load.value)
        assert "scenario.json" in msg
        assert "OSError" in msg
        assert "private_dir_marker" not in msg

        with pytest.raises(SystemExit) as exc_nul:
            worker._load_scenario("@/private_dir_marker/bad\x00scenario.json")
        nul_msg = str(exc_nul.value)
        assert "ValueError" in nul_msg
        assert "private_dir_marker" not in nul_msg

        dup_inline = (
            '{"models": ["wall"], "models": [], "markers": [], "dt": 0.001, '
            '"run": {"settle": 5.0, "settle": 0.0}}'
        )
        with pytest.raises(SystemExit, match="duplicate JSON key"):
            worker._load_scenario(dup_inline)

        dup_file = tmp_path / "dup_scenario.json"
        dup_file.write_text(dup_inline, encoding="utf-8")
        with pytest.raises(SystemExit, match="duplicate JSON key"):
            worker._load_scenario(f"@{dup_file}")
    finally:
        if prev is not None:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev
        else:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        if had_attr:
            pkg._world_worker = prev_attr
        elif hasattr(pkg, "_world_worker"):
            delattr(pkg, "_world_worker")


def test_realization_worker_typeerror_devnull_and_load_realizations_errors(
    tmp_path, monkeypatch
):
    """Sanitize TypeError in _worker setup, pass stdin/stderr=DEVNULL, and wrap path errors."""
    import os
    import subprocess

    with pytest.raises(RuntimeError, match="category=world_worker_setup_error"):
        realization._worker("<sdf/>", {"bad": object()})
    with pytest.raises(RuntimeError, match="category=world_worker_setup_error"):
        realization._worker(None, {"models": [], "markers": []})  # type: ignore[arg-type]

    popen_kwargs: list[dict] = []

    class _WorldProc:
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            return ('{"ok": true}\n', "")

    def _spy_popen(*_a, **kw):
        popen_kwargs.append(kw)
        return _WorldProc()

    monkeypatch.setattr(realization.subprocess, "Popen", _spy_popen)
    assert realization._worker("<sdf/>", {"models": [], "markers": []}) == {"ok": True}
    assert popen_kwargs[0]["stdin"] is subprocess.DEVNULL
    assert popen_kwargs[0]["stderr"] is subprocess.DEVNULL

    marker_file = tmp_path / "regular.txt"
    marker_file.write_text("x", encoding="utf-8")
    for bad_root in (
        Path("x" * 500),
        marker_file / "child",
        Path("bad\x00path"),
    ):
        with pytest.raises(realization.SpecError, match="could not be accessed"):
            realization.load_realizations(bad_root)

    # Duplicate JSON keys (top-level and nested) are rejected by strict_json_loads.
    dup_dir = tmp_path / "dup_real"
    dup_dir.mkdir()
    (dup_dir / "dup.gazebo.json").write_text(
        '{"world_format": "livingproof-world/0.3", "world_format": "livingproof-world/0.1"}',
        encoding="utf-8",
    )
    with pytest.raises(realization.SpecError, match="duplicate JSON key"):
        realization.load_realizations(dup_dir)
    (dup_dir / "dup.gazebo.json").write_text(
        '{"surface": {"min_depth": 0.05, "min_depth": 0.0}}',
        encoding="utf-8",
    )
    with pytest.raises(realization.SpecError, match="duplicate JSON key"):
        realization.load_realizations(dup_dir)

    # Non-regular *.gazebo.json (FIFO) fails fast without blocking.
    if hasattr(os, "mkfifo"):
        fifo_dir = tmp_path / "fifo_real"
        fifo_dir.mkdir()
        os.mkfifo(fifo_dir / "pipe.gazebo.json")
        with pytest.raises(realization.SpecError, match="not a regular file"):
            realization.load_realizations(fifo_dir)

    # PermissionError from os.scandir must raise SpecError rather than returning [].
    real_scandir = realization.os.scandir

    def _deny_scandir(path):
        if Path(path) == tmp_path:
            raise PermissionError(13, "Permission denied", str(path))
        return real_scandir(path)

    monkeypatch.setattr(realization.os, "scandir", _deny_scandir)
    with pytest.raises(realization.SpecError, match="could not be listed"):
        realization.load_realizations(tmp_path)

    # PermissionError when resolving a symlink reports access failure rather than not-a-directory.
    link = tmp_path / "denied_link"
    link.symlink_to(tmp_path)
    real_stat = realization.os.stat

    def _deny_stat(path, *a, **kw):
        if Path(path) == link:
            raise PermissionError(13, "Permission denied", str(path))
        return real_stat(path, *a, **kw)

    monkeypatch.setattr(realization.os, "stat", _deny_stat)
    with pytest.raises(realization.SpecError, match="could not be accessed"):
        realization.load_realizations(link)


def test_file_reader_symlink_bounds_sdf_check_pdeathsig_and_world_worker_keys(
    tmp_path, monkeypatch
):
    import json
    import os
    import subprocess
    import sys
    import types

    from livingproof_sim_gazebo import _worker_errors as we
    from livingproof_sim_gazebo import realization

    if "gz" not in sys.modules:
        monkeypatch.setitem(sys.modules, "gz", types.ModuleType("gz"))
        monkeypatch.setitem(sys.modules, "gz.math7", types.ModuleType("gz.math7"))
        monkeypatch.setitem(sys.modules, "gz.msgs10", types.ModuleType("gz.msgs10"))
        gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
        gz_contacts.Contacts = object
        monkeypatch.setitem(sys.modules, "gz.msgs10.contacts_pb2", gz_contacts)
        gz_transport = types.ModuleType("gz.transport13")
        gz_transport.Node = object
        monkeypatch.setitem(sys.modules, "gz.transport13", gz_transport)
        gz_sim8 = types.ModuleType("gz.sim8")
        gz_sim8.Joint = object
        gz_sim8.Link = object
        gz_sim8.Model = object
        gz_sim8.TestFixture = object
        gz_sim8.World = object
        gz_sim8.world_entity = lambda _ecm: 0
        monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)
    from livingproof_sim_gazebo import _world_worker as ww

    # 1. read_regular_file_text rejects symlinks and files exceeding max_bytes.
    outside = tmp_path / "outside.json"
    outside.write_text('{"ok": true}', encoding="utf-8")
    sym = tmp_path / "sym.json"
    sym.symlink_to(outside)
    with pytest.raises(OSError):
        we.read_regular_file_text(sym)
    big = tmp_path / "big.json"
    big.write_text("x" * 64, encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds maximum size"):
        we.read_regular_file_text(big, max_bytes=32)

    # 2. read_tail_text returns "" on FIFOs without blocking and on max_bytes/limit <= 0.
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "log.fifo"
        os.mkfifo(fifo)
        assert we.read_tail_text(fifo) == ""
    assert we.read_tail_text(outside, max_bytes=0) == ""
    assert we.read_tail_text(outside, limit=0) == ""

    # 3. _current_umask restores umask even when a BaseException fires after reading old umask.
    orig_read_text = we.Path.read_text

    def _no_proc(self, *a, **kw):
        if str(self) == "/proc/self/status":
            raise OSError("unavailable")
        return orig_read_text(self, *a, **kw)

    monkeypatch.setattr(we.Path, "read_text", _no_proc)
    expected_umask = we._current_umask()
    calls = []
    real_umask = we.os.umask

    def _spy_umask(val):
        calls.append(val)
        return real_umask(val)

    monkeypatch.setattr(we.os, "umask", _spy_umask)
    assert we._current_umask() == expected_umask
    assert calls == [0o077, expected_umask]
    calls.clear()

    def _boom_then_restore(val):
        calls.append(val)
        res = real_umask(val)
        if len(calls) == 1:
            return res
        raise KeyboardInterrupt("restore interrupted")

    monkeypatch.setattr(we.os, "umask", _boom_then_restore)
    with pytest.raises(KeyboardInterrupt, match="restore interrupted"):
        we._current_umask()
    assert calls == [0o077, expected_umask]
    assert real_umask(expected_umask) == expected_umask

    # 4. load_realizations does not leak raw ValueError text behind path.name.
    rdir = tmp_path / "rdir"
    rdir.mkdir()
    bad_file = rdir / "world-0.1.0.gazebo.json"
    bad_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        realization,
        "read_regular_file_text",
        lambda _p: (_ for _ in ()).throw(ValueError("/private/secret/path")),
    )
    with pytest.raises(realization.SpecError) as exc_info:
        realization.load_realizations(rdir)
    assert "/private/secret/path" not in str(exc_info.value)
    assert "ValueError" in str(exc_info.value)

    # 5. sdf_check requires an exact "Valid" or "Valid." line on rc=0.
    for bad_out in (
        "Not Valid\n",
        "Valid? No\n",
        "Validation failed\n",
        "warn\u2028Valid\u2028tail\n",
        "warn\x85Valid\x85tail\n",
        "warn\u2029Valid\u2029tail\n",
        "\u2028Valid\u2028",
        "foo\n\u2028Valid\u2028\nbar",
        "\rValid\r",
        "foo\rValid\rbar",
        "foo\nValid\r\r\nbar",
    ):
        monkeypatch.setattr(
            realization.subprocess,
            "run",
            lambda *_a, _out=bad_out, **_kw: subprocess.CompletedProcess(
                [], 0, stdout=_out, stderr=""
            ),
        )
        assert realization.sdf_check(tmp_path / "w.sdf")["status"] == "FAIL"
    for good_out in ("Valid.\n", "Valid.\r\n"):
        monkeypatch.setattr(
            realization.subprocess,
            "run",
            lambda *_a, _out=good_out, **_kw: subprocess.CompletedProcess(
                [], 0, stdout=_out, stderr=""
            ),
        )
        assert realization.sdf_check(tmp_path / "w.sdf")["status"] == "PASS"

    # 6. realization._worker wraps _world_worker with linux_pdeathsig_command on Linux.
    seen_cmds = []

    class _FakeWorldProc:
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            return json.dumps({"models": {}}), ""

    def _capture_popen(cmd, **_kw):
        seen_cmds.append(cmd)
        return _FakeWorldProc()

    monkeypatch.setattr(realization.subprocess, "Popen", _capture_popen)
    realization._worker("<sdf/>", {"models": [], "markers": []})
    assert seen_cmds and "livingproof_sim_gazebo._world_worker" in seen_cmds[0]
    if sys.platform == "linux":
        assert seen_cmds[0][:3] == [sys.executable, "-I", "-c"]
        assert "prctl" in seen_cmds[0][3]

    # 7. _world_worker rejects unknown top-level keys, bad run.name, extra argv, and bad stride on reset,
    #    while preserving existing run:null compatibility.
    for bad_scenario in (
        {"models": [], "markers": [], "rnu": {}},
        {"models": [], "markers": [], "dt": 0.001, "run": {"settle": 0.1, "name": 123}},
    ):
        with pytest.raises(SystemExit):
            ww._load_scenario(json.dumps(bad_scenario))
    parsed_null = ww._load_scenario(
        json.dumps(
            {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "run": None,
                "reset": {"seconds": 0.1, "speed": 0.2},
            }
        )
    )
    assert parsed_null["run"] is None

    monkeypatch.setattr(sys, "argv", ["_world_worker", "w.sdf", "{}", "extra"])
    with pytest.raises(SystemExit, match="usage:"):
        ww.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "_world_worker",
            "w.sdf",
            json.dumps(
                {
                    "models": [],
                    "markers": [],
                    "dt": 0.001,
                    "stride": -1,
                    "reset": {"seconds": 0.1, "speed": 0.2},
                }
            ),
        ],
    )
    with pytest.raises(ValueError, match="stride"):
        ww.main()


def test_world_worker_timeout_slicing_and_worker_validation(tmp_path, monkeypatch):
    import math
    import subprocess
    import sys
    import types

    from livingproof_sim_gazebo import _worker_errors as we
    from livingproof_sim_gazebo import realization

    # 1. realization._worker() rejects invalid timeouts before spawning.
    popen_calls = []
    monkeypatch.setattr(
        realization.subprocess,
        "Popen",
        lambda *a, **kw: popen_calls.append((a, kw)),
    )
    for bad_timeout in (math.inf, -math.inf, math.nan, 0, -1, True):
        with pytest.raises(ValueError, match="world worker timeout"):
            realization._worker(
                "<sdf/>", {"models": [], "markers": []}, timeout=bad_timeout
            )
    assert popen_calls == []

    # 2. realization._worker() slices large finite timeouts to <= MAX_WAIT_SLICE.
    seen_timeouts: list[float] = []

    class _SliceProc:
        def __init__(self, args):
            self.args = args
            self.pid = 4242
            self.returncode = 0
            self.stdout = None
            self.stderr = None

        def communicate(self, timeout=None):
            seen_timeouts.append(timeout)
            if len(seen_timeouts) == 1:
                raise subprocess.TimeoutExpired(self.args, timeout)
            return '{"ok": true}\n', ""

    monkeypatch.setattr(
        realization.subprocess,
        "Popen",
        lambda args, **_kw: _SliceProc(args),
    )
    assert realization._worker(
        "<sdf/>", {"models": [], "markers": []}, timeout=1e9
    ) == {"ok": True}
    assert len(seen_timeouts) == 2
    assert seen_timeouts[0] == we.MAX_WAIT_SLICE
    assert min(seen_timeouts) > 0
    assert max(seen_timeouts) <= we.MAX_WAIT_SLICE

    # Final-slice TimeoutExpired propagates as world_worker_timeout.
    class _AlwaysTimeoutProc:
        def __init__(self, args):
            self.args = args
            self.pid = 4243
            self.returncode = -9
            self.stdout = None
            self.stderr = None

        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired(self.args, timeout)

        def wait(self, timeout=None):
            return self.returncode

    monkeypatch.setattr(
        realization.subprocess,
        "Popen",
        lambda args, **_kw: _AlwaysTimeoutProc(args),
    )
    with pytest.raises(RuntimeError, match="category=world_worker_timeout"):
        realization._worker("<sdf/>", {"models": [], "markers": []}, timeout=0.05)

    # 3. _world_worker rejects invalid dt when run is omitted/None and invalid speed/target when axis is None.
    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_msgs10 = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim8 = types.ModuleType("gz.sim8")
    for attr in ("Joint", "Link", "Model", "World"):
        setattr(gz_sim8, attr, type(f"_Fake{attr}", (), {}))
    gz_sim8.world_entity = lambda _ecm: 1

    class _DummyServer:
        def run(self, *_a):
            return True

    class _DummyFixture:
        def __init__(self, _path):
            pass

        def on_pre_update(self, _cb):
            pass

        def on_post_update(self, _cb):
            pass

        def finalize(self):
            pass

        def server(self):
            return _DummyServer()

    gz_sim8.TestFixture = _DummyFixture
    gz_transport13 = types.ModuleType("gz.transport13")
    gz_transport13.Node = type(
        "_Node", (), {"subscribe": lambda self, *_a, **_kw: True}
    )
    for name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math7),
        ("gz.msgs10", gz_msgs10),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim8),
        ("gz.transport13", gz_transport13),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    import importlib

    import livingproof_sim_gazebo as pkg

    saved_mods = {}
    saved_attrs = {}
    for sub in ("_world_worker", "_trial_worker", "_worker"):
        full = f"livingproof_sim_gazebo.{sub}"
        saved_mods[full] = sys.modules.pop(full, None)
        saved_attrs[sub] = (hasattr(pkg, sub), getattr(pkg, sub, None))
    try:
        ww = importlib.import_module("livingproof_sim_gazebo._world_worker")
        for bad_dt_scenario, match in (
            ({"models": [], "markers": [], "dt": "not-a-number"}, "probe dt"),
            ({"models": [], "markers": [], "dt": -1, "run": None}, "probe dt"),
            (
                {
                    "models": [],
                    "markers": [],
                    "dt": 0.001,
                    "run": {"settle": 0.0, "seconds": 0.0, "speed": "bad"},
                },
                "probe run speed",
            ),
            (
                {
                    "models": [],
                    "markers": [],
                    "dt": 0.001,
                    "run": {
                        "settle": 0.0,
                        "seconds": 0.0,
                        "axis": None,
                        "target": "bad",
                    },
                },
                "probe run target",
            ),
        ):
            monkeypatch.setattr(
                sys, "argv", ["_world_worker", "w.sdf", json.dumps(bad_dt_scenario)]
            )
            with pytest.raises(ValueError, match=match):
                ww.main()

        # 4. _trial_worker tightens exact int, argv count, request keys, and sample count.
        tw = importlib.import_module("livingproof_sim_gazebo._trial_worker")

        class _IntSub(int):
            pass

        with pytest.raises(ValueError, match="trial periods"):
            tw._total_steps(_IntSub(2), 3)
        with pytest.raises(ValueError, match="trial period_steps"):
            tw._total_steps(2, _IntSub(3))
        monkeypatch.setattr(
            sys,
            "argv",
            ["_trial_worker", "w.sdf", '{"periods": 1, "period_steps": 1}', "extra"],
        )
        with pytest.raises(SystemExit, match="usage:"):
            tw.main()
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "_trial_worker",
                "w.sdf",
                '{"periods": 1, "period_steps": 1, "extra": 1}',
            ],
        )
        with pytest.raises(
            SystemExit, match="expected object with periods and period_steps"
        ):
            tw.main()
        monkeypatch.setattr(
            sys, "argv", ["_trial_worker", "w.sdf", '{"periods": 2, "period_steps": 1}']
        )
        with pytest.raises(RuntimeError, match="expected 2 samples, got 0"):
            tw.main()

        # 5. _worker tightens argv count and strict ASCII steps (including >4300 digits).
        wk = importlib.import_module("livingproof_sim_gazebo._worker")
        sdf_path = tmp_path / "demo.sdf"
        sdf_path.write_bytes(b"<sdf>original</sdf>")
        monkeypatch.setattr(sys, "argv", ["_worker", str(sdf_path), "1", "extra"])
        with pytest.raises(SystemExit, match="usage:"):
            wk.main()
        for bad_steps in ("+1_0", " 1 ", "1_0", "²", "0", "9" * 5000):
            monkeypatch.setattr(sys, "argv", ["_worker", str(sdf_path), bad_steps])
            with pytest.raises(SystemExit, match="steps must be a positive integer"):
                wk.main()
    finally:
        for full, prev in saved_mods.items():
            if prev is None:
                sys.modules.pop(full, None)
            else:
                sys.modules[full] = prev
        for sub, (had, val) in saved_attrs.items():
            if had:
                setattr(pkg, sub, val)
            elif hasattr(pkg, sub):
                delattr(pkg, sub)


def test_worker_hashes_world_before_run(tmp_path, monkeypatch, capsys):
    import hashlib
    import importlib
    import sys
    import types

    import livingproof_sim_gazebo as pkg

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_sim8 = types.ModuleType("gz.sim8")
    for attr in ("Link", "Model", "TestFixture", "World"):
        setattr(gz_sim8, attr, type(f"_Fake{attr}", (), {}))
    gz_sim8.world_entity = lambda _ecm: 1
    for name, mod in (("gz", gz_mod), ("gz.math7", gz_math7), ("gz.sim8", gz_sim8)):
        monkeypatch.setitem(sys.modules, name, mod)

    prev_wk = sys.modules.pop("livingproof_sim_gazebo._worker", None)
    had_wk = hasattr(pkg, "_worker")
    prev_wk_attr = getattr(pkg, "_worker", None)
    try:
        wk = importlib.import_module("livingproof_sim_gazebo._worker")
        sdf_path = tmp_path / "demo.sdf"
        original_bytes = b"<sdf>original</sdf>"
        sdf_path.write_bytes(original_bytes)

        class _MutatingServer:
            def __init__(self, post_cb):
                self._post_cb = post_cb

            def run(self, *_a):
                sdf_path.write_bytes(b"<sdf>mutated</sdf>")
                self._post_cb(
                    type("_Info", (), {"iterations": 1, "paused": False})(), None
                )
                return True

        class _MutatingFixture:
            def __init__(self, _path):
                self._post_cb = None

            def on_post_update(self, cb):
                self._post_cb = cb

            def finalize(self):
                pass

            def server(self):
                return _MutatingServer(self._post_cb)

        monkeypatch.setattr(wk, "TestFixture", _MutatingFixture)
        monkeypatch.setattr(
            wk,
            "Link",
            lambda _ent: type(
                "_L",
                (),
                {
                    "world_pose": lambda self, _ecm: type(
                        "_Pose",
                        (),
                        {"pos": lambda self: type("_P", (), {"z": lambda self: 0.5})()},
                    )()
                },
            )(),
        )
        monkeypatch.setattr(
            wk,
            "Model",
            lambda _ent: type("_M", (), {"link_by_name": lambda self, _e, _n: 2})(),
        )
        monkeypatch.setattr(
            wk,
            "World",
            lambda _ent: type("_W", (), {"model_by_name": lambda self, _e, _n: 3})(),
        )
        monkeypatch.setattr(sys, "argv", ["_worker", str(sdf_path), "1"])
        wk.main()
        payload = json.loads(capsys.readouterr().out)
        assert payload["world_sha256"] == hashlib.sha256(original_bytes).hexdigest()
    finally:
        if prev_wk is None:
            sys.modules.pop("livingproof_sim_gazebo._worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._worker"] = prev_wk
        if had_wk:
            pkg._worker = prev_wk_attr
        elif hasattr(pkg, "_worker"):
            delattr(pkg, "_worker")


def test_accelerometer_lever_arm_and_exact_fallback():
    import math
    from fractions import Fraction

    from livingproof_sim_gazebo import _robot_worker as rw

    sensors = [
        {
            "name": "acc",
            "type": "accelerometer",
            "link": "b",
            "local_pos": [0.5, 0.0, 0.0],
            "local_quat": [1.0, 0.0, 0.0, 0.0],
        }
    ]
    gravity = (0.0, 0.0, -9.81)
    # Identity orientation: omega=(0,0,10), r=(0.5,0,0) -> omega x (omega x r) = (-50,0,0).
    st_id = {
        "b": {
            "pos": [0.0, 0.0, 0.0],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linvel": [0.0, 0.0, 0.0],
            "angvel": [0.0, 0.0, 10.0],
            "linacc": [0.0, 0.0, 0.0],
        }
    }
    assert rw.compute_sensor_values(sensors, st_id, gravity)["acc"] == pytest.approx(
        [-50.0, 0.0, 9.81]
    )

    # +90 deg about z on link AND +90 deg about z on site: site x aligns with link y,
    # so (-50, 0, 9.81) in link frame reads (0, 50, 9.81) in site frame.
    s = math.sqrt(0.5)
    st_rot = {
        "b": {
            **st_id["b"],
            "quat": [s, 0.0, 0.0, s],
        }
    }
    assert rw.compute_sensor_values(sensors, st_rot, gravity)["acc"] == pytest.approx(
        [-50.0, 0.0, 9.81]
    )
    sensors_local_rot = [
        {**sensors[0], "local_quat": [s, 0.0, 0.0, s]},
    ]
    assert rw.compute_sensor_values(sensors_local_rot, st_rot, gravity)[
        "acc"
    ] == pytest.approx([0.0, 50.0, 9.81])

    # Simultaneous centripetal and tangential acceleration (alpha x r) when angacc is provided.
    st_both = {
        "b": {
            **st_id["b"],
            "angvel": [0.0, 0.0, 10.0],
            "angacc": [0.0, 0.0, 4.0],
        }
    }
    assert rw.compute_sensor_values(sensors, st_both, gravity)["acc"] == pytest.approx(
        [-50.0, 2.0, 9.81]
    )

    # Non-finite angacc propagates NaN cleanly without raising.
    st_nan = {
        "b": {
            **st_id["b"],
            "angvel": [0.0, 0.0, 0.0],
            "angacc": [0.0, 0.0, math.nan],
        }
    }
    nan_out = rw.compute_sensor_values(sensors, st_nan, gravity)["acc"]
    assert math.isnan(nan_out[1])

    # Exact Fraction fallback when huge linacc cancels centripetal acceleration.
    st_cancel = {
        "b": {
            **st_id["b"],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linacc": [1e16, 0.0, -9.81],
            "angvel": [0.0, 0.0, math.sqrt(2.0) * 1e8],
        }
    }
    out = rw.compute_sensor_values(sensors, st_cancel, gravity)["acc"]
    assert all(math.isfinite(v) for v in out)
    assert out[2] == pytest.approx(0.0)
    wz = Fraction(st_cancel["b"]["angvel"][2])
    expected_x = float(Fraction(1e16) - wz * wz * Fraction(0.5))
    assert out[0] == expected_x

    # Exact Fraction fallback when huge linacc cancels tangential acceleration
    # (float64 gives 0.0 whereas exact Fraction gives -0.11102230246251565).
    sensors_tang = [{**sensors[0], "local_pos": [0.3, 0.0, 0.0]}]
    st_tang_cancel = {
        "b": {
            **st_id["b"],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linacc": [0.0, -3e15, -9.81],
            "angvel": [0.0, 0.0, 0.0],
            "angacc": [0.0, 0.0, 1e16],
        }
    }
    out_tang = rw.compute_sensor_values(sensors_tang, st_tang_cancel, gravity)["acc"]
    expected_y = float(Fraction(-3e15) + Fraction(1e16) * Fraction(0.3))
    assert out_tang[1] == expected_y
    assert out_tang[1] != 0.0

    # Exact Fraction fallback when centripetal term overflows float64 while linacc cancels it.
    st_overflow = {
        "b": {
            **st_id["b"],
            "quat": [1.0, 0.0, 0.0, 0.0],
            "linacc": [1e308, 0.0, -9.81],
            "angvel": [0.0, 0.0, 2e154],
        }
    }
    out_ov = rw.compute_sensor_values(sensors, st_overflow, gravity)["acc"]
    expected_ov_x = float(
        Fraction(1e308) - Fraction(2e154) * Fraction(2e154) * Fraction(0.5)
    )
    assert out_ov[0] == expected_ov_x


def test_world_worker_bounded_stdout_and_strict_utf8(monkeypatch):
    import subprocess
    import sys

    # 1. Oversize stdout (> MAX_JSON_FILE_BYTES) is rejected without buffering unbounded bytes.
    orig_popen = subprocess.Popen

    def _big_popen(_cmd, **_kw):
        return orig_popen(
            [
                sys.executable,
                "-c",
                "import sys; sys.stdout.buffer.write(b'x' * (16 * 1024 * 1024 + 1024))",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=False,
            start_new_session=True,
        )

    monkeypatch.setattr(realization.subprocess, "Popen", _big_popen)
    with pytest.raises(RuntimeError, match="category=world_worker_io_error"):
        realization._worker("<sdf/>", {"models": [], "markers": []}, timeout=10.0)

    # 2. Invalid UTF-8 bytes map to world_worker_invalid_json on rc=0 and preserve exit code on rc!=0.
    def _utf8_popen(rc):
        def _spawn(_cmd, **_kw):
            return orig_popen(
                [
                    sys.executable,
                    "-c",
                    f"import sys; sys.stdout.buffer.write(b'\\xffbad'); sys.exit({rc})",
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=False,
                start_new_session=True,
            )

        return _spawn

    monkeypatch.setattr(realization.subprocess, "Popen", _utf8_popen(0))
    with pytest.raises(RuntimeError, match="category=world_worker_invalid_json"):
        realization._worker("<sdf/>", {"models": [], "markers": []}, timeout=5.0)
    monkeypatch.setattr(realization.subprocess, "Popen", _utf8_popen(7))
    with pytest.raises(RuntimeError, match="category=world_worker_exit, rc=7"):
        realization._worker("<sdf/>", {"models": [], "markers": []}, timeout=5.0)


def test_read_bounded_worker_stdout_edge_cases():
    import subprocess
    import tempfile

    from livingproof_sim_gazebo import _worker_errors as we

    class _DummyProc:
        stdout = None

        def __init__(self, result=(b"ok", b""), exc=None, wait_exc=None):
            self.args = ["dummy"]
            self._result = result
            self._exc = exc
            self._wait_exc = wait_exc

        def communicate(self, timeout=None):
            if self._exc is not None:
                raise self._exc(self.args, timeout)
            return self._result

        def wait(self, timeout=None):
            if self._wait_exc is not None:
                raise self._wait_exc(self.args, timeout)
            return 0

    for bad_max in (True, False, 1.5, -1, "10"):
        with pytest.raises(
            ValueError, match="max_bytes must be a non-negative integer"
        ):
            we.read_bounded_worker_stdout(_DummyProc(), 1.0, bad_max)

    for bad_timeout in (True, False, float("nan"), float("inf"), "1"):
        with pytest.raises(ValueError, match="timeout_s must be a finite number"):
            we.read_bounded_worker_stdout(_DummyProc(), bad_timeout, 16)

    # timeout_s <= 0 raises TimeoutExpired uniformly on both fd is None and fd is not None paths.
    for zero_t in (0.0, -1.0):
        with pytest.raises(subprocess.TimeoutExpired) as exc_none:
            we.read_bounded_worker_stdout(_DummyProc(), zero_t, 16)
        assert exc_none.value.timeout == zero_t

    with tempfile.TemporaryFile() as tmp_file:
        tmp_file.write(b"hello\n")
        tmp_file.seek(0)

        class _FileProc:
            def __init__(self):
                self.args = ["file"]
                self.stdout = tmp_file

            def wait(self, timeout=None):
                return 0

        # Regular file fds work on Linux via PollSelector (EpollSelector raises EPERM).
        assert we.read_bounded_worker_stdout(_FileProc(), 5.0, 32) == b"hello\n"
        tmp_file.seek(0)
        with pytest.raises(subprocess.TimeoutExpired) as exc_fd:
            we.read_bounded_worker_stdout(_FileProc(), 0.0, 32)
        assert exc_fd.value.timeout == 0.0

    # fd is None guards stdout=None instead of raising AttributeError.
    with pytest.raises(ValueError, match="stdout was unavailable"):
        we.read_bounded_worker_stdout(_DummyProc(result=(None, b"")), 1.0, 16)

    # Full timeout_s is preserved on TimeoutExpired (not sliced remainder).
    with pytest.raises(subprocess.TimeoutExpired) as exc_short:
        we.read_bounded_worker_stdout(
            _DummyProc(exc=lambda args, t: subprocess.TimeoutExpired(args, t - 0.5)),
            2.0,
            16,
        )
    assert exc_short.value.timeout == 2.0

    with tempfile.TemporaryFile() as tmp_file:
        tmp_file.write(b"ok")
        tmp_file.seek(0)

        class _WaitTimeoutProc:
            def __init__(self):
                self.args = ["wait-to"]
                self.stdout = tmp_file

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired(self.args, 0.001)

        with pytest.raises(subprocess.TimeoutExpired) as exc_wait:
            we.read_bounded_worker_stdout(_WaitTimeoutProc(), 3.0, 16)
        assert exc_wait.value.timeout == 3.0


def test_world_worker_missing_state_sample_count_trial_substeps_and_probe_snap(
    monkeypatch, tmp_path, capsys
):
    import importlib
    import sys
    import types

    import livingproof_sim_gazebo as pkg

    # 1. probe_start projects poses authored within 1 mm below flat or single pitched-ramp faces.
    ext = realization.default_realization(
        "probe-snap-test", "0.1.0", world_format=realization.FORMAT_04
    )
    radius = float(ext["probe"]["radius"])
    step = {
        "name": "step-1",
        "role": "step",
        "type": "box",
        "centre": [0.0, 0.0, 0.15],
        "size": [2.0, 2.0, 0.30],
    }
    world_step = {
        "geometry": [step],
        "places": [{"name": "on-step", "type": "pose", "position": [0.0, 0.0, 0.2991]}],
    }
    start_step = realization.probe_start(world_step, ext, start="on-step")
    assert start_step == pytest.approx([0.0, 0.0, 0.30 + radius], abs=1e-12)
    assert (
        realization.point_box_signed_distance(
            start_step, realization.geometry_primitives([step])[0]
        )
        >= radius - 1e-12
    )

    # Overlapping higher flat top within 1 mm snaps to the highest face; poses above are unchanged.
    step_hi = {
        "name": "step-hi",
        "role": "step",
        "type": "box",
        "centre": [0.0, 0.0, 0.1504],
        "size": [2.0, 2.0, 0.3008],
    }
    world_overlap = {
        "geometry": [step, step_hi],
        "places": [{"name": "p", "type": "pose", "position": [0.0, 0.0, 0.30]}],
    }
    assert realization.probe_start(world_overlap, ext, start="p") == pytest.approx(
        [0.0, 0.0, 0.3008 + radius], abs=1e-12
    )
    world_above = {
        "geometry": [step],
        "places": [{"name": "p", "type": "pose", "position": [0.0, 0.0, 0.3005]}],
    }
    assert realization.probe_start(world_above, ext, start="p") == pytest.approx(
        [0.0, 0.0, 0.3005 + radius], abs=1e-12
    )

    # Pitched ramp pose authored 0.9 mm below top face snaps along the outward normal.
    ramp = {
        "name": "ramp-1",
        "role": "ramp",
        "type": "box",
        "centre": [0.0, 0.0, 0.5],
        "size": [2.0, 1.0, 0.2],
        "axis": "x",
        "pitch_deg": 20.0,
    }
    local_size, _, quat = realization.pitched_ramp_box(ramp)
    normal = realization._quat_rotate(quat, (0.0, 0.0, 1.0))
    hz = 0.5 * float(local_size[2])
    below_ramp = [ramp["centre"][i] + (hz - 0.0009) * normal[i] for i in range(3)]
    world_ramp = {
        "geometry": [ramp],
        "places": [{"name": "on-ramp", "type": "pose", "position": below_ramp}],
    }
    start_ramp = realization.probe_start(world_ramp, ext, start="on-ramp")
    expected_ramp = [ramp["centre"][i] + (hz + radius) * normal[i] for i in range(3)]
    assert start_ramp == pytest.approx(expected_ramp, abs=1e-12)

    # Pose strictly above a pitched ramp is not snapped downward.
    above_ramp = [ramp["centre"][i] + (hz + 0.0005) * normal[i] for i in range(3)]
    world_ramp_above = {
        "geometry": [ramp],
        "places": [{"name": "above", "type": "pose", "position": above_ramp}],
    }
    expected_above = [above_ramp[i] + radius * normal[i] for i in range(3)]
    assert realization.probe_start(
        world_ramp_above, ext, start="above"
    ) == pytest.approx(expected_above, abs=1e-12)

    # flat_inside within 1 mm below a flat top still snaps vertically when a pitched ramp competes.
    ramp_at_flat = {
        **ramp,
        "name": "ramp-at-flat",
        "centre": [0.0, 0.0, 0.2991 - hz / normal[2]],
    }
    world_flat_and_ramp = {
        "geometry": [ramp_at_flat, step],
        "places": [{"name": "p", "type": "pose", "position": [0.0, 0.0, 0.2991]}],
    }
    assert realization.probe_start(
        world_flat_and_ramp, ext, start="p"
    ) == pytest.approx([0.0, 0.0, 0.30 + radius], abs=1e-12)

    # Tied pitched-ramp seam authored below both faces stays unprojected.
    ramp_neg = {**ramp, "name": "ramp-neg", "pitch_deg": -20.0}
    seam_pt = [0.0, 0.0, 0.5 + (hz - 0.0009) / normal[2]]
    snapped_seam, _ = realization._surface_pose_and_normal_at(
        seam_pt, [ramp, ramp_neg], radius
    )
    assert snapped_seam == pytest.approx(seam_pt, abs=1e-12)

    # Unvalidated direct call with |pitch_deg| > 90 flips normal[2] < 0 and leaves lift = 0.0.
    ramp_inv = {**ramp, "name": "ramp-inv", "pitch_deg": 180.0}
    inv_pt = [0.0, 0.0, 0.5 - (hz - 0.0005)]
    snapped_inv, inv_normal = realization._surface_pose_and_normal_at(
        inv_pt, [ramp_inv], radius
    )
    assert inv_normal == pytest.approx((0.0, 0.0, 1.0), abs=1e-12)
    assert snapped_inv == pytest.approx(inv_pt, abs=1e-12)

    # 2. _world_worker.main() checks pose/vel independently and rejects None/short/over runs.
    callbacks = {}
    velocities = {"x": [], "y": []}
    worker_cfg = {"pose": (0.0, 0.0, 0.1), "vel": (0.0, 0.0, 0.0), "emit_steps": None}

    class _Vec:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Pose:
        def __init__(self, xyz):
            self._xyz = xyz

        def pos(self):
            return _Vec(*self._xyz)

    class _Link:
        def __init__(self, _ent):
            pass

        def enable_bounding_box_checks(self, _ecm, _on):
            pass

        def enable_velocity_checks(self, _ecm, _on):
            pass

        def world_pose(self, _ecm):
            p = worker_cfg["pose"]
            return None if p is None else _Pose(p)

        def world_linear_velocity(self, _ecm):
            v = worker_cfg["vel"]
            return None if v is None else _Vec(*v)

    class _Joint:
        def __init__(self, ent):
            self._ent = ent

        def set_velocity(self, _ecm, vals):
            velocities[self._ent].append(vals[0])

    class _Model:
        def __init__(self, _ent):
            pass

        def link_by_name(self, _ecm, _name):
            return "ball"

        def joint_by_name(self, _ecm, name):
            return "x" if name == "probe-x" else "y"

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, _name):
            return "probe"

    class _Server:
        def run(self, _blocking, total, _paused):
            count = (
                total if worker_cfg["emit_steps"] is None else worker_cfg["emit_steps"]
            )
            for i in range(1, count + 1):
                if "pre" in callbacks:
                    callbacks["pre"](
                        types.SimpleNamespace(iterations=i - 1, paused=False), None
                    )
                callbacks["post"](
                    types.SimpleNamespace(iterations=i, paused=False), None
                )
            return True

    class _Fixture:
        def __init__(self, _path):
            pass

        def on_pre_update(self, cb):
            callbacks["pre"] = cb

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _Server()

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = _Joint
    gz_sim.Link = _Link
    gz_sim.Model = _Model
    gz_sim.TestFixture = _Fixture
    gz_sim.World = _World
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = type("_Node", (), {"subscribe": lambda self, *_a, **_kw: True})
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    sdf_path = tmp_path / "w.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")

    prev_ww = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    had_ww = hasattr(pkg, "_world_worker")
    prev_ww_attr = getattr(pkg, "_world_worker", None)
    prev_tw = sys.modules.pop("livingproof_sim_gazebo._trial_worker", None)
    had_tw = hasattr(pkg, "_trial_worker")
    prev_tw_attr = getattr(pkg, "_trial_worker", None)
    try:
        ww = importlib.import_module("livingproof_sim_gazebo._world_worker")
        one_step_scenario = json.dumps(
            {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "run": {"settle": 0.0, "seconds": 0.001, "axis": "x", "speed": 0.25},
            }
        )
        monkeypatch.setattr(
            sys, "argv", ["_world_worker", str(sdf_path), one_step_scenario]
        )
        ww.main()
        out_one = json.loads(capsys.readouterr().out)
        assert out_one["steps"] == 1
        assert len(out_one["samples"]) == 1
        assert velocities["x"] == [0.0]
        assert velocities["y"] == [0.0]

        for pose, vel, match in (
            (None, (0.0, 0.0, 0.0), "probe state unavailable at iteration 1"),
            ((0.0, 0.0, 0.1), None, "probe state unavailable at iteration 1"),
            ((math.nan, 0.0, 0.1), None, "non-finite probe state at iteration 1"),
            (None, (0.0, math.inf, 0.0), "non-finite probe state at iteration 1"),
        ):
            callbacks.clear()
            worker_cfg.update({"pose": pose, "vel": vel, "emit_steps": None})
            with pytest.raises(RuntimeError, match=match):
                ww.main()

        # stride=2 catches missing/non-finite probe state on unsampled iteration 1
        # and accepts non-divisible steps=3 (expecting 3 // 2 == 1 sample).
        stride2_scenario = json.dumps(
            {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "stride": 2,
                "run": {"settle": 0.0, "seconds": 0.003, "axis": "x", "speed": 0.25},
            }
        )
        monkeypatch.setattr(
            sys, "argv", ["_world_worker", str(sdf_path), stride2_scenario]
        )
        callbacks.clear()
        worker_cfg.update(
            {"pose": (0.0, 0.0, 0.1), "vel": (0.0, 0.0, 0.0), "emit_steps": None}
        )
        ww.main()
        out_s2 = json.loads(capsys.readouterr().out)
        assert out_s2["steps"] == 3
        assert len(out_s2["samples"]) == 1
        for pose, vel, match in (
            (None, (0.0, 0.0, 0.0), "probe state unavailable at iteration 1"),
            (
                (math.nan, 0.0, 0.1),
                (0.0, 0.0, 0.0),
                "non-finite probe state at iteration 1",
            ),
        ):
            callbacks.clear()
            worker_cfg.update({"pose": pose, "vel": vel, "emit_steps": None})
            with pytest.raises(RuntimeError, match=match):
                ww.main()

        two_step_scenario = json.dumps(
            {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "run": {"settle": 0.0, "seconds": 0.002, "axis": "x", "speed": 0.25},
            }
        )
        monkeypatch.setattr(
            sys, "argv", ["_world_worker", str(sdf_path), two_step_scenario]
        )
        for bad_emit, match in (
            (1, "expected 2 samples, got 1"),
            (3, "expected 2 samples, got 3"),
        ):
            callbacks.clear()
            worker_cfg.update(
                {
                    "pose": (0.0, 0.0, 0.1),
                    "vel": (0.0, 0.0, 0.0),
                    "emit_steps": bad_emit,
                }
            )
            with pytest.raises(RuntimeError, match=match):
                ww.main()

        # 3. _trial_worker.main() checks pose availability and finiteness on intermediate substeps.
        tw = importlib.import_module("livingproof_sim_gazebo._trial_worker")
        monkeypatch.setattr(
            sys,
            "argv",
            ["_trial_worker", str(sdf_path), '{"periods": 1, "period_steps": 2}'],
        )
        for bad_pose, match in (
            (None, "probe pose unavailable at iteration 1"),
            ((math.nan, 0.0, 0.1), "non-finite probe state at iteration 1"),
        ):
            callbacks.clear()
            worker_cfg.update(
                {"pose": bad_pose, "vel": (0.0, 0.0, 0.0), "emit_steps": None}
            )
            with pytest.raises(RuntimeError, match=match):
                tw.main()
    finally:
        for mod_name, prev_mod, had_attr, prev_attr, attr in (
            (
                "livingproof_sim_gazebo._world_worker",
                prev_ww,
                had_ww,
                prev_ww_attr,
                "_world_worker",
            ),
            (
                "livingproof_sim_gazebo._trial_worker",
                prev_tw,
                had_tw,
                prev_tw_attr,
                "_trial_worker",
            ),
        ):
            if prev_mod is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev_mod
            if had_attr:
                setattr(pkg, attr, prev_attr)
            elif hasattr(pkg, attr):
                delattr(pkg, attr)


def test_world_worker_unsubscribe_and_monotonic_iterations(
    monkeypatch, tmp_path, capsys
):
    import importlib
    import json
    import sys
    import types

    import livingproof_sim_gazebo as pkg

    callbacks = {}
    events = []
    cfg = {
        "subscribe_ok": True,
        "unsub_exc": None,
        "finalize_exc": None,
        "run_ret": True,
        "post_iters": None,
        "pose": (0.0, 0.0, 0.1),
        "period_iters": None,
    }

    class _Vec:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self._x, self._y, self._z = x, y, z

        def x(self):
            return self._x

        def y(self):
            return self._y

        def z(self):
            return self._z

    class _Pose:
        def __init__(self, p):
            self._p = p

        def pos(self):
            return _Vec(*self._p)

    class _Link:
        def __init__(self, _ent):
            pass

        def enable_bounding_box_checks(self, _ecm, _on):
            pass

        def enable_velocity_checks(self, _ecm, _on):
            pass

        def world_pose(self, _ecm):
            return None if cfg["pose"] is None else _Pose(cfg["pose"])

        def world_linear_velocity(self, _ecm):
            return _Vec(0.0, 0.0, 0.0)

    class _Joint:
        def __init__(self, _ent):
            pass

        def set_velocity(self, _ecm, _vals):
            pass

    class _Model:
        def __init__(self, _ent):
            pass

        def link_by_name(self, _ecm, _name):
            return 10

        def joint_by_name(self, _ecm, _name):
            return 11

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, _name):
            return 20

    class _Server:
        def __init__(self):
            self._calls = 0

        def run(self, _blocking, total, _paused):
            if cfg["period_iters"] is not None:
                seq = cfg["period_iters"][self._calls]
                self._calls += 1
            elif cfg["post_iters"] is not None:
                seq = cfg["post_iters"]
            else:
                seq = list(range(1, total + 1))
            for item in seq:
                it, paused = item if isinstance(item, tuple) else (item, False)
                if "pre" in callbacks:
                    callbacks["pre"](
                        types.SimpleNamespace(
                            iterations=(it - 1) if type(it) is int and it > 0 else 0,
                            paused=paused,
                        ),
                        None,
                    )
                callbacks["post"](
                    types.SimpleNamespace(iterations=it, paused=paused), None
                )
            return cfg["run_ret"]

    class _Fixture:
        def __init__(self, _path):
            self._server = _Server()

        def on_pre_update(self, cb):
            callbacks["pre"] = cb

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            events.append("finalize")
            if cfg["finalize_exc"] is not None:
                raise cfg["finalize_exc"]

        def server(self):
            return self._server

    class _Node:
        def subscribe(self, _msg_type, topic, _cb):
            events.append(("sub", topic))
            if cfg.get("subscribe_exc") is not None:
                raise cfg["subscribe_exc"]
            return cfg["subscribe_ok"]

        def unsubscribe(self, topic):
            events.append(("unsub", topic))
            if cfg["unsub_exc"] is not None:
                raise cfg["unsub_exc"]

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = _Joint
    gz_sim.Link = _Link
    gz_sim.Model = _Model
    gz_sim.TestFixture = _Fixture
    gz_sim.World = _World
    gz_sim.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _Node
    for mod_name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    sdf_path = tmp_path / "w.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")

    prev_ww = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    had_ww = hasattr(pkg, "_world_worker")
    prev_ww_attr = getattr(pkg, "_world_worker", None)
    prev_tw = sys.modules.pop("livingproof_sim_gazebo._trial_worker", None)
    had_tw = hasattr(pkg, "_trial_worker")
    prev_tw_attr = getattr(pkg, "_trial_worker", None)
    try:
        ww = importlib.import_module("livingproof_sim_gazebo._world_worker")
        run_1 = json.dumps(
            {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "run": {"settle": 0.0, "seconds": 0.001, "axis": "x", "speed": 0.25},
            }
        )
        run_0 = json.dumps(
            {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "run": {"settle": 0.0, "seconds": 0.0, "axis": "x", "speed": 0.25},
            }
        )
        readback = json.dumps({"models": [], "markers": []})

        # Normal run, steps=0, and unsubscribe exception all unsubscribe cleanly.
        for scen, expected_steps, unsub_exc in (
            (run_1, 1, None),
            (run_0, 0, None),
            (run_1, 1, RuntimeError("unsub boom")),
        ):
            events.clear()
            callbacks.clear()
            cfg.update(
                {
                    "subscribe_ok": True,
                    "unsub_exc": unsub_exc,
                    "finalize_exc": None,
                    "run_ret": True,
                    "post_iters": None,
                    "pose": (0.0, 0.0, 0.1),
                    "period_iters": None,
                }
            )
            monkeypatch.setattr(sys, "argv", ["_world_worker", str(sdf_path), scen])
            ww.main()
            assert json.loads(capsys.readouterr().out)["steps"] == expected_steps
            assert events == [
                ("sub", "/probe/contact"),
                "finalize",
                ("unsub", "/probe/contact"),
            ]

        # finalize() raising, server.run() returning False, and sample mismatch all unsubscribe.
        for updates, exc_type, match in (
            ({"finalize_exc": RuntimeError("fin boom")}, RuntimeError, "fin boom"),
            ({"run_ret": False}, RuntimeError, "server.run\\(\\) returned False"),
            ({"post_iters": [1, 2]}, RuntimeError, "expected 1 samples, got 2"),
        ):
            events.clear()
            callbacks.clear()
            cfg.update(
                {
                    "subscribe_ok": True,
                    "unsub_exc": RuntimeError("masked unsub"),
                    "finalize_exc": None,
                    "run_ret": True,
                    "post_iters": None,
                    "pose": (0.0, 0.0, 0.1),
                    "period_iters": None,
                }
            )
            cfg.update(updates)
            monkeypatch.setattr(sys, "argv", ["_world_worker", str(sdf_path), run_1])
            with pytest.raises(exc_type, match=match):
                ww.main()
            assert events == [
                ("sub", "/probe/contact"),
                "finalize",
                ("unsub", "/probe/contact"),
            ]

        # Failed subscribe() and readback mode (run=None) never call unsubscribe().
        events.clear()
        callbacks.clear()
        cfg.update({"subscribe_ok": False, "finalize_exc": None, "run_ret": True})
        monkeypatch.setattr(sys, "argv", ["_world_worker", str(sdf_path), run_1])
        with pytest.raises(RuntimeError, match="could not subscribe to /probe/contact"):
            ww.main()
        assert events == [("sub", "/probe/contact")]

        events.clear()
        callbacks.clear()
        cfg.update(
            {
                "subscribe_ok": True,
                "unsub_exc": None,
                "finalize_exc": None,
                "run_ret": True,
                "post_iters": None,
            }
        )
        monkeypatch.setattr(
            ww,
            "read_back",
            lambda *_a, **_kw: {
                "boxes": {},
                "rotation_deg": {},
                "rotation_quat": {},
                "places": {},
                "gravity": [0.0, 0.0, -9.8],
            },
        )
        monkeypatch.setattr(sys, "argv", ["_world_worker", str(sdf_path), readback])
        ww.main()
        assert json.loads(capsys.readouterr().out)["gravity"] == [0.0, 0.0, -9.8]
        assert events == ["finalize"]

        for bad_read_seq, match in (
            ([10, 3], "expected iteration 1, got 10"),
            ([True], "expected iteration 1, got True"),
            ([1, 1, 2, 3, 4], "expected iteration 2, got 1"),
            ([(0, True)] * 5, "expected 5 readback steps, got 0"),
            ([1, 2, 3, 4], "expected 5 readback steps, got 4"),
            ([1, 2, 3, 4, 5, 6], "expected 5 readback steps, got 6"),
        ):
            cfg["post_iters"] = bad_read_seq
            monkeypatch.setattr(sys, "argv", ["_world_worker", str(sdf_path), readback])
            with pytest.raises(RuntimeError, match=match):
                ww.main()
        cfg["post_iters"] = None

        # Monotonic 1-based PostUpdate iteration checks in _world_worker (including stride=2).
        run_s2 = json.dumps(
            {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "stride": 2,
                "run": {"settle": 0.0, "seconds": 0.002, "axis": "x", "speed": 0.25},
            }
        )
        for bad_seq, match in (
            ([0, 1], "expected iteration 1, got 0"),
            ([2], "expected iteration 1, got 2"),
            ([True], "expected iteration 1, got True"),
            ([1, 1], "expected iteration 2, got 1"),
            ([1, 3], "expected iteration 2, got 3"),
        ):
            events.clear()
            callbacks.clear()
            cfg.update(
                {
                    "subscribe_ok": True,
                    "unsub_exc": RuntimeError("masked unsub"),
                    "finalize_exc": None,
                    "run_ret": True,
                    "post_iters": bad_seq,
                    "pose": (0.0, 0.0, 0.1),
                    "period_iters": None,
                }
            )
            monkeypatch.setattr(sys, "argv", ["_world_worker", str(sdf_path), run_s2])
            with pytest.raises(RuntimeError, match=match):
                ww.main()
            assert events == [
                ("sub", "/probe/contact"),
                "finalize",
                ("unsub", "/probe/contact"),
            ]

        # subscribe() raising skips unsubscribe(), and missing pose takes precedence in _world_worker.
        events.clear()
        callbacks.clear()
        cfg.update({"subscribe_exc": RuntimeError("sub boom"), "unsub_exc": None})
        monkeypatch.setattr(sys, "argv", ["_world_worker", str(sdf_path), run_s2])
        with pytest.raises(RuntimeError, match="sub boom"):
            ww.main()
        assert events == [("sub", "/probe/contact")]

        events.clear()
        callbacks.clear()
        cfg.update(
            {
                "subscribe_exc": None,
                "subscribe_ok": True,
                "unsub_exc": None,
                "post_iters": [10],
                "pose": None,
            }
        )
        with pytest.raises(
            RuntimeError, match="probe state unavailable at iteration 10"
        ):
            ww.main()
        assert events == [
            ("sub", "/probe/contact"),
            "finalize",
            ("unsub", "/probe/contact"),
        ]

        # Mid-run paused tick does not advance post_steps; short final step count fails loudly.
        run_s2_3 = json.dumps(
            {
                "models": [],
                "markers": [],
                "dt": 0.001,
                "stride": 2,
                "run": {"settle": 0.0, "seconds": 0.003, "axis": "x", "speed": 0.25},
            }
        )
        events.clear()
        callbacks.clear()
        cfg.update(
            {
                "post_iters": [1, (1, True), 2, 3],
                "pose": (0.0, 0.0, 0.1),
            }
        )
        monkeypatch.setattr(sys, "argv", ["_world_worker", str(sdf_path), run_s2_3])
        ww.main()
        assert json.loads(capsys.readouterr().out)["steps"] == 3
        assert events == [
            ("sub", "/probe/contact"),
            "finalize",
            ("unsub", "/probe/contact"),
        ]

        events.clear()
        callbacks.clear()
        cfg.update({"post_iters": [1, 2], "pose": (0.0, 0.0, 0.1)})
        with pytest.raises(RuntimeError, match="expected 3 steps, got 2"):
            ww.main()
        assert events == [
            ("sub", "/probe/contact"),
            "finalize",
            ("unsub", "/probe/contact"),
        ]

        # _trial_worker cumulative monotonic 1-based PostUpdate checks across periods.
        tw = importlib.import_module("livingproof_sim_gazebo._trial_worker")
        monkeypatch.setattr(
            sys,
            "argv",
            ["_trial_worker", str(sdf_path), '{"periods": 2, "period_steps": 2}'],
        )
        callbacks.clear()
        cfg.update(
            {
                "pose": (0.0, 0.0, 0.1),
                "period_iters": [[1, (1, True), 2], [(2, True), 3, 4]],
            }
        )
        tw.main()
        assert json.loads(capsys.readouterr().out) == {
            "samples": [[0.0, 0.0, 0.1], [0.0, 0.0, 0.1]]
        }

        for bad_periods, match in (
            ([[0, 1], [2, 3]], "expected iteration 1, got 0"),
            ([[2, 3], [4, 5]], "expected iteration 1, got 2"),
            ([[True, 2], [3, 4]], "expected iteration 1, got True"),
            ([[1, 1], [2, 3]], "expected iteration 2, got 1"),
            ([[1, 2], [2, 3]], "expected iteration 3, got 2"),
            ([[1, 2], [4, 5]], "expected iteration 3, got 4"),
            ([[1, 2], [3, 4, 5]], "expected 4 steps, got 5"),
        ):
            callbacks.clear()
            cfg.update({"pose": (0.0, 0.0, 0.1), "period_iters": bad_periods})
            with pytest.raises(RuntimeError, match=match):
                tw.main()

        # Missing pose still takes precedence over iteration mismatch.
        callbacks.clear()
        cfg.update({"pose": None, "period_iters": [[10]]})
        with pytest.raises(
            RuntimeError, match="probe pose unavailable at iteration 10"
        ):
            tw.main()
    finally:
        for mod_name, prev_mod, had_attr, prev_attr, attr in (
            (
                "livingproof_sim_gazebo._world_worker",
                prev_ww,
                had_ww,
                prev_ww_attr,
                "_world_worker",
            ),
            (
                "livingproof_sim_gazebo._trial_worker",
                prev_tw,
                had_tw,
                prev_tw_attr,
                "_trial_worker",
            ),
        ):
            if prev_mod is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev_mod
            if had_attr:
                setattr(pkg, attr, prev_attr)
            elif hasattr(pkg, attr):
                delattr(pkg, attr)


def test_reset_main_rejects_partial_drive_and_bad_iterations(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """reset_main() rejects early drive return and non-monotonic phase iterations."""
    import importlib
    import sys
    import types

    import livingproof_sim_gazebo as pkg

    callbacks: dict = {}
    server_plan: dict = {
        "before_iters": [1, 2, 3, 4, 5],
        "drive_iters": [1, 2],
        "drive_poses": None,
        "drive_pose_idx": 0,
    }

    class _Vec:
        def __init__(self, xyz):
            self._xyz = xyz

        def x(self):
            return self._xyz[0]

        def y(self):
            return self._xyz[1]

        def z(self):
            return self._xyz[2]

    class _Pose:
        def __init__(self, xyz):
            self._xyz = xyz

        def pos(self):
            return _Vec(self._xyz)

    class _Link:
        def __init__(self, _ent):
            pass

        def enable_bounding_box_checks(self, _ecm, _flag):
            pass

        def world_pose(self, _ecm):
            poses = server_plan.get("drive_poses")
            if poses is None:
                return _Pose((1.25, 0.0, 0.1))
            idx = server_plan["drive_pose_idx"]
            server_plan["drive_pose_idx"] = idx + 1
            xyz = poses[idx]
            return None if xyz is None else _Pose(xyz)

    class _Joint:
        def __init__(self, _ent):
            pass

        def set_velocity(self, _ecm, _vel):
            pass

    class _Model:
        def __init__(self, _ent):
            pass

        def link_by_name(self, _ecm, name):
            return name

        def joint_by_name(self, _ecm, name):
            return name

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, name):
            return name

    class _Info:
        def __init__(self, iterations, paused=False):
            self.iterations = iterations
            self.paused = paused

    class _Server:
        def run(self, _blocking, steps, _paused):
            key = "before_iters" if steps == 5 else "drive_iters"
            for entry in server_plan[key]:
                it, paused = entry if isinstance(entry, tuple) else (entry, False)
                if "pre" in callbacks:
                    callbacks["pre"](_Info(it, paused=paused), None)
                if "post" in callbacks:
                    callbacks["post"](_Info(it, paused=paused), None)
            return True

    class _Fixture:
        def __init__(self, _sdf):
            pass

        def on_pre_update(self, cb):
            callbacks["pre"] = cb

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _Server()

    class _Node:
        def subscribe(self, _msg_type, _topic, _cb):
            return True

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
    gz_contacts.Contacts = object
    gz_sim8 = types.ModuleType("gz.sim8")
    gz_sim8.Joint = _Joint
    gz_sim8.Link = _Link
    gz_sim8.Model = _Model
    gz_sim8.TestFixture = _Fixture
    gz_sim8.World = _World
    gz_sim8.world_entity = lambda _ecm: 1
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _Node
    for name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.contacts_pb2", gz_contacts),
        ("gz.sim8", gz_sim8),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    prev_mod = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    had_attr = hasattr(pkg, "_world_worker")
    prev_attr = getattr(pkg, "_world_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._world_worker")
        monkeypatch.setattr(
            worker,
            "read_back",
            lambda *_a, **_kw: {"boxes": {}, "probe": [1.0, 0.0, 0.1]},
        )
        sdf_path = tmp_path / "world.sdf"
        sdf_path.write_text("<sdf/>", encoding="utf-8")
        scenario = {
            "models": [],
            "markers": [],
            "dt": 0.01,
            "reset": {"seconds": 0.02, "speed": 0.25},
        }

        # Happy path: cumulative drive iterations (6, 7) work just like restarted (1, 2).
        callbacks.clear()
        server_plan.update(
            {
                "before_iters": [1, 2, 3, 4, 5],
                "drive_iters": [6, 7],
                "drive_poses": None,
                "drive_pose_idx": 0,
            }
        )
        worker.reset_main(sdf_path, scenario)
        assert json.loads(capsys.readouterr().out)["moved_x"] == pytest.approx(0.25)

        # Partial, empty, paused-only, and overrun before/drive phases fail when returning True.
        for bad_before, match in (
            ([1, 2, 3, 4], "expected 5 world readback steps, got 4"),
            ([], "expected 5 world readback steps, got 0"),
            ([(0, True)] * 5, "expected 5 world readback steps, got 0"),
            ([2, 3, 4, 5, 6], "expected iteration 1 in before phase, got 2"),
            ([1, 2, 3, 4, 5, 6], "expected 5 world readback steps, got 6"),
        ):
            callbacks.clear()
            server_plan.update(
                {
                    "before_iters": bad_before,
                    "drive_iters": [1, 2],
                    "drive_poses": None,
                    "drive_pose_idx": 0,
                }
            )
            with pytest.raises(RuntimeError, match=match):
                worker.reset_main(sdf_path, scenario)

        for bad_drive, match in (
            ([1], "expected 2 reset drive steps, got 1"),
            ([], "expected 2 reset drive steps, got 0"),
            ([(0, True), (0, True)], "expected 2 reset drive steps, got 0"),
            ([1, 2, 3], "expected 2 reset drive steps, got 3"),
        ):
            callbacks.clear()
            server_plan.update(
                {
                    "before_iters": [1, 2, 3, 4, 5],
                    "drive_iters": bad_drive,
                    "drive_poses": None,
                    "drive_pose_idx": 0,
                }
            )
            with pytest.raises(RuntimeError, match=match):
                worker.reset_main(sdf_path, scenario)

        # All-None poses fail; transient None preserves the last finite driven_x.
        callbacks.clear()
        server_plan.update(
            {
                "before_iters": [1, 2, 3, 4, 5],
                "drive_iters": [1, 2],
                "drive_poses": [None, None],
                "drive_pose_idx": 0,
            }
        )
        with pytest.raises(
            RuntimeError, match="probe pose unavailable during reset drive"
        ):
            worker.reset_main(sdf_path, scenario)

        callbacks.clear()
        server_plan.update(
            {
                "before_iters": [1, 2, 3, 4, 5],
                "drive_iters": [1, 2],
                "drive_poses": [(1.05, 0.0, 0.1), None],
                "drive_pose_idx": 0,
            }
        )
        worker.reset_main(sdf_path, scenario)
        assert json.loads(capsys.readouterr().out)["moved_x"] == pytest.approx(0.05)

        # Non-monotonic / non-int / invalid cross-phase iterations fail clearly.
        for phase_key, bad_iters, match in (
            (
                "before_iters",
                [0, 1, 2, 3, 4],
                "positive integer iteration in before phase",
            ),
            (
                "before_iters",
                [1, 1, 2, 3, 4],
                "expected iteration 2 in before phase, got 1",
            ),
            (
                "before_iters",
                [1, 3, 4, 5, 6],
                "expected iteration 2 in before phase, got 3",
            ),
            (
                "before_iters",
                [True, 2, 3, 4, 5],
                "positive integer iteration in before phase",
            ),
            (
                "before_iters",
                [1.0, 2, 3, 4, 5],
                "positive integer iteration in before phase",
            ),
            ("drive_iters", [0, 1], "positive integer iteration in drive phase"),
            ("drive_iters", [1, 1], "expected iteration 2 in drive phase, got 1"),
            ("drive_iters", [1, 3], "expected iteration 2 in drive phase, got 3"),
            ("drive_iters", [True, 2], "positive integer iteration in drive phase"),
            ("drive_iters", [3, 4], "expected iteration 1 or 6 in drive phase, got 3"),
            (
                "drive_iters",
                [100, 101],
                "expected iteration 1 or 6 in drive phase, got 100",
            ),
        ):
            callbacks.clear()
            server_plan.update(
                {
                    "before_iters": [1, 2, 3, 4, 5],
                    "drive_iters": [1, 2],
                    "drive_poses": None,
                    "drive_pose_idx": 0,
                }
            )
            server_plan[phase_key] = bad_iters
            with pytest.raises(RuntimeError, match=match):
                worker.reset_main(sdf_path, scenario)
    finally:
        if prev_mod is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev_mod
        if had_attr:
            pkg._world_worker = prev_attr
        elif hasattr(pkg, "_world_worker"):
            delattr(pkg, "_world_worker")


def test_world_worker_ascii_lines_and_observe_payload_validation(monkeypatch) -> None:
    """_worker() rejects Unicode line separators and observe() validates worker dicts."""

    class _FakeProc:
        def __init__(self, stdout: str):
            self.returncode = 0
            self._stdout = stdout

        def communicate(self, timeout=None):
            return self._stdout, ""

    valid = json.dumps({"before": {}, "moved_x": 0.0})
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
            realization.subprocess,
            "Popen",
            lambda *_a, _s=sep, **_kw: _FakeProc(f"garbage{_s}{valid}\n"),
        )
        with pytest.raises(RuntimeError, match="category=world_worker_invalid_json"):
            realization._worker("<sdf/>", {"models": [], "markers": []})
    for trailing in ("\x0b", "\x0c"):
        monkeypatch.setattr(
            realization.subprocess,
            "Popen",
            lambda *_a, _s=trailing, **_kw: _FakeProc(f"{valid}\n{_s}"),
        )
        with pytest.raises(RuntimeError, match="category=world_worker_invalid_json"):
            realization._worker("<sdf/>", {"models": [], "markers": []})

    # Normal CRLF/LF output with trailing blank lines still parses.
    monkeypatch.setattr(
        realization.subprocess,
        "Popen",
        lambda *_a, **_kw: _FakeProc(f"note\r\n{valid}\r\n  \t \r\n"),
    )
    assert realization._worker("<sdf/>", {"models": [], "markers": []}) == {
        "before": {},
        "moved_x": 0.0,
    }

    document, digest = _load_released_04("ramp-ada/0.1.0/world.json")
    ext = realization.accept(
        document,
        sha256=digest,
        world_id=document["id"],
        content_version=document["content_version"],
    )
    for bad_pair, expected_calls in (
        (({}, {"before": {}, "moved_x": 0.0}), 1),
        (({"before": [], "moved_x": 0.0}, {"before": {}, "moved_x": 0.0}), 1),
        (({"before": {}}, {"before": {}, "moved_x": 0.0}), 1),
        (({"before": {}, "moved_x": True}, {"before": {}, "moved_x": 0.0}), 1),
        (({"before": {}, "moved_x": math.nan}, {"before": {}, "moved_x": 0.0}), 1),
        (({"before": {}, "moved_x": math.inf}, {"before": {}, "moved_x": 0.0}), 1),
        (({"before": {}, "moved_x": "0.1"}, {"before": {}, "moved_x": 0.0}), 1),
        (("not-a-dict", {"before": {}, "moved_x": 0.0}), 1),
        (({"before": {}, "moved_x": 0.1}, {}), 2),
        (({"before": {}, "moved_x": 0.1}, {"before": "bad"}), 2),
        (({"before": {}, "moved_x": 0.1}, None), 2),
    ):
        replies = list(bad_pair)
        calls = 0

        def _fake_worker(*_a, _r=replies, **_kw):
            nonlocal calls
            calls += 1
            return _r.pop(0)

        monkeypatch.setattr(realization, "_worker", _fake_worker)
        with pytest.raises(
            RuntimeError,
            match="invalid observe payload.*category=world_worker_invalid_json",
        ):
            realization.observe("<sdf/>", document, ext)
        assert calls == expected_calls

    ok_replies = [
        {"before": {"boxes": {"floor": {}}}, "moved_x": 0.25},
        {"before": {"boxes": {"floor": {}}}, "moved_x": 0.0},
    ]
    monkeypatch.setattr(realization, "_worker", lambda *_a, **_kw: ok_replies.pop(0))
    observed = realization.observe("<sdf/>", document, ext)
    assert observed == {
        "before": {"boxes": {"floor": {}}},
        "after": {"boxes": {"floor": {}}},
        "moved_x": 0.25,
    }


def _assert_observe_matches_spec(
    document: dict, ext: dict, start: list[float], observed: dict
) -> None:
    assert set(observed) == {"before", "after", "moved_x"}
    assert math.isfinite(observed["moved_x"])
    assert observed["moved_x"] > 0.0
    tol = document["tolerances"]["distance_m"]
    angle = document["tolerances"]["angle_deg"]
    before, after = observed["before"], observed["after"]
    assert before["gravity"] == pytest.approx(ext["physics"]["gravity"])
    assert after["gravity"] == pytest.approx(ext["physics"]["gravity"])
    expected_names = {item["name"] for item in document["geometry"]}
    assert set(before["boxes"]) == expected_names
    assert set(after["boxes"]) == expected_names
    for item in document["geometry"]:
        name = item["name"]
        if realization.is_pitched_ramp(item):
            _, _, expected_quat = realization.pitched_ramp_box(item)
            assert before["rotation_deg"][name] == pytest.approx(
                abs(item["pitch_deg"]), abs=angle
            )
            _assert_quat_matches(before["rotation_quat"][name], expected_quat)
            corners = _ref_pitched_ramp_corners(item)
            expected_min = [min(c[i] for c in corners) for i in range(3)]
            expected_max = [max(c[i] for c in corners) for i in range(3)]
        else:
            assert before["rotation_deg"][name] == pytest.approx(0.0, abs=angle)
            _assert_quat_matches(before["rotation_quat"][name], (1.0, 0.0, 0.0, 0.0))
            expected_min = [item["centre"][i] - 0.5 * item["size"][i] for i in range(3)]
            expected_max = [item["centre"][i] + 0.5 * item["size"][i] for i in range(3)]
        assert before["boxes"][name]["min"] == pytest.approx(expected_min, abs=tol)
        assert before["boxes"][name]["max"] == pytest.approx(expected_max, abs=tol)
        assert after["boxes"][name]["min"] == pytest.approx(
            before["boxes"][name]["min"], abs=tol
        )
        assert after["boxes"][name]["max"] == pytest.approx(
            before["boxes"][name]["max"], abs=tol
        )
        assert after["rotation_deg"][name] == pytest.approx(
            before["rotation_deg"][name], abs=angle
        )
        _assert_quat_matches(
            after["rotation_quat"][name], tuple(before["rotation_quat"][name])
        )
    assert set(before["places"]) == set(after["places"])
    for marker, xyz, yaw in realization.place_points(document):
        assert before["places"][marker]["xyz"] == pytest.approx(xyz, abs=tol)
        assert after["places"][marker]["xyz"] == pytest.approx(xyz, abs=tol)
        if yaw is not None:
            assert (
                abs(math.remainder(before["places"][marker]["yaw_deg"] - yaw, 360.0))
                <= angle
            )
            assert (
                abs(math.remainder(after["places"][marker]["yaw_deg"] - yaw, 360.0))
                <= angle
            )
            assert (
                abs(
                    math.remainder(
                        after["places"][marker]["yaw_deg"]
                        - before["places"][marker]["yaw_deg"],
                        360.0,
                    )
                )
                <= angle
            )
    assert after["probe"] == pytest.approx(start, abs=tol)


@pytest.mark.parametrize(
    ("rel_path", "start_name"),
    (
        ("hallway-open/0.8.0/world.json", None),
        ("floor-uneven/0.1.0/world.json", None),
        ("ramp-industrial/0.1.0/world.json", None),
        ("ramp-industrial/0.1.0/world.json", "spawn-top"),
        ("ramp-ada/0.1.0/world.json", None),
        ("ramp-ada/0.1.0/world.json", "spawn-top"),
        ("stairs-straight/0.1.0/world.json", None),
        ("stairs-straight/0.1.0/world.json", "spawn-top"),
    ),
)
def test_released_04_ramp_and_stairs_observe_in_gazebo(
    rel_path: str, start_name: str | None
) -> None:
    """Exercise realization.observe() and reset_main() across released hallway, uneven-floor, ramp, and stairs worlds."""
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    document, digest = _load_released_04(rel_path)
    ext = realization.accept(
        document,
        sha256=digest,
        world_id=document["id"],
        content_version=document["content_version"],
    )
    start = realization.probe_start(document, ext, start=start_name)
    sdf = realization.to_sdf(document, ext, probe=start, sha256=digest)
    observed = realization.observe(sdf, document, ext)
    _assert_observe_matches_spec(document, ext, start, observed)


def test_stepped_ramp_observe_in_gazebo() -> None:
    """Exercise realization.observe() on a stepped-ramp 0.4 fixture."""
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    document, digest = _load_fixture("stepped-ramp.json")
    ext = realization.accept(
        document,
        sha256=digest,
        world_id=document["id"],
        content_version=document["content_version"],
    )
    start = realization.probe_start(document, ext)
    sdf = realization.to_sdf(document, ext, probe=start, sha256=digest)
    observed = realization.observe(sdf, document, ext)
    _assert_observe_matches_spec(document, ext, start, observed)


def test_generic_04_world_id_with_dot_and_plus_in_gazebo(tmp_path: Path) -> None:
    """Verify generic 0.4 IDs with '.' and '+' pass SDF/stepping and synthetic gz.transport13 checks."""
    import os
    import shutil
    import subprocess
    import sys
    import uuid

    from livingproof_sim_gazebo.simulator import GazeboSimulator

    if shutil.which("gz") is None:
        pytest.skip("Gazebo CLI is not installed in this environment")
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    pytest.importorskip(
        "gz.transport13", reason="Gazebo transport bindings are not installed"
    )
    pytest.importorskip("gz.msgs10.pose_pb2")

    base, digest = _load_fixture("coaming-and-thresholds.json")
    future = copy.deepcopy(base)
    future["id"] = "phase-c.future+world"
    future["content_version"] = "0.1.0-alpha.1+build.42"
    sdf = realization.translate(
        future,
        sha256=digest,
        world_id=future["id"],
        content_version=future["content_version"],
    )
    sdf_path = tmp_path / "world.sdf"
    sdf_path.write_text(sdf, encoding="utf-8")
    checked = realization.sdf_check(sdf_path)
    assert checked["status"] == "PASS", checked

    service = f"/world/{future['id']}/set_pose"
    env = {
        **os.environ,
        "GZ_IP": "127.0.0.1",
        "GZ_PARTITION": f"livingproof_test_{uuid.uuid4().hex}",
    }
    probe_script = (
        "import sys, threading, time\n"
        "from gz.transport13 import Node\n"
        "from gz.msgs10.pose_pb2 import Pose\n"
        "topic = sys.argv[1]\n"
        "node = Node()\n"
        "done = threading.Event()\n"
        "seen = []\n"
        "def cb(msg):\n"
        "    seen.append(msg.name)\n"
        "    done.set()\n"
        "assert node.subscribe(Pose, topic, cb), topic\n"
        "pub = node.advertise(topic, Pose)\n"
        "assert pub, topic\n"
        "req = Pose()\n"
        "req.name = 'livingproof_screencast_camera'\n"
        "deadline = time.monotonic() + 5.0\n"
        "while not done.is_set() and time.monotonic() < deadline:\n"
        "    assert pub.publish(req), topic\n"
        "    done.wait(0.05)\n"
        "assert done.is_set() and seen and all(n == 'livingproof_screencast_camera' for n in seen), (topic, seen)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_script, service],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, (service, proc.stdout, proc.stderr)

    sim = GazeboSimulator()
    try:
        sim.setup(
            {
                "trial": "probe",
                "world": {"spec": future, "sha256": digest},
                "robot": None,
            }
        )
        samples = sim.run({"name": "probe", "steps": 2})
    finally:
        sim.stop()
    assert len(samples) == 3
    assert all(
        math.isfinite(v) for obs in samples for v in obs.values["base_pose"]["position"]
    )


@pytest.mark.parametrize("should_fail", (False, True))
def test_world_worker_masks_stop_signals_during_cleanup(
    should_fail: bool, tmp_path: Path, monkeypatch
) -> None:
    """realization._worker() masks stop signals around stream close and temp-dir cleanup."""
    from contextlib import contextmanager

    events: list[tuple[str, int]] = []
    depth = 0

    @contextmanager
    def _fake_mask():
        nonlocal depth
        depth += 1
        try:
            yield ()
        finally:
            depth -= 1

    class _FakeStream:
        closed = False

        def __init__(self, label: str) -> None:
            self._label = label

        def close(self) -> None:
            events.append((f"{self._label}.close", depth))
            self.closed = True

    class _FakeProc:
        def __init__(self) -> None:
            self.stdout = _FakeStream("stdout")
            self.stderr = _FakeStream("stderr")
            self.returncode = 0

        def wait(self, timeout=None) -> int:
            return 0

    class _FakeTempDir:
        def __init__(self, **_kwargs) -> None:
            self.name = str(tmp_path)

        def cleanup(self) -> None:
            events.append(("tmp_dir.cleanup", depth))

    def _fake_read(*_args, **_kwargs):
        if should_fail:
            raise OSError("boom")
        return b'{"before": {}}\n'

    monkeypatch.setattr(realization, "mask_stop_signals", _fake_mask)
    monkeypatch.setattr(realization, "_kill_worker_group", lambda _proc: None)
    monkeypatch.setattr(realization.subprocess, "Popen", lambda *_a, **_kw: _FakeProc())
    monkeypatch.setattr(realization, "read_bounded_worker_stdout", _fake_read)
    monkeypatch.setattr(realization.tempfile, "TemporaryDirectory", _FakeTempDir)

    if should_fail:
        with pytest.raises(RuntimeError, match="category=world_worker_io_error"):
            realization._worker("<sdf/>", {"dt": 0.001})
    else:
        assert realization._worker("<sdf/>", {"dt": 0.001}) == {"before": {}}

    assert events == [
        ("stdout.close", 1),
        ("stderr.close", 1),
        ("tmp_dir.cleanup", 1),
    ]


def test_exit_after_stdout_flush_and_demo_worker_bool_iteration(
    tmp_path: Path, monkeypatch
) -> None:
    """exit_after_stdout_flush isolates stderr errors only; _worker rejects bool iterations."""
    import importlib
    import os
    import sys
    import types

    from livingproof_sim_gazebo import _worker_errors

    events: list[str] = []

    class _Stream:
        def __init__(self, name: str, exc: Exception | None = None) -> None:
            self._name = name
            self._exc = exc

        def flush(self) -> None:
            events.append(f"flush:{self._name}")
            if self._exc is not None:
                raise self._exc

    def _fake_exit(code: int) -> None:
        events.append(f"exit:{code}")
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", _fake_exit)

    # Clean flush + stderr OSError suppression.
    monkeypatch.setattr(sys, "stdout", _Stream("out"))
    monkeypatch.setattr(sys, "stderr", _Stream("err", OSError("broken pipe")))
    with pytest.raises(SystemExit) as exc_info:
        _worker_errors.exit_after_stdout_flush()
    assert exc_info.value.code == 0
    assert events == ["flush:out", "flush:err", "exit:0"]

    # stdout flush OSError propagates and never calls os._exit(0).
    events.clear()
    monkeypatch.setattr(sys, "stdout", _Stream("out", OSError("disk full")))
    monkeypatch.setattr(sys, "stderr", _Stream("err"))
    with pytest.raises(OSError, match="disk full"):
        _worker_errors.exit_after_stdout_flush()
    assert events == ["flush:out"]

    # _worker.py rejects bool info.iterations (True == 1 in Python).
    callbacks: dict = {}

    class _Pos:
        def z(self) -> float:
            return 0.5

    class _Pose:
        def pos(self) -> _Pos:
            return _Pos()

    class _Link:
        def __init__(self, _ent) -> None:
            pass

        def world_pose(self, _ecm) -> _Pose:
            return _Pose()

    class _Model:
        def __init__(self, _ent) -> None:
            pass

        def link_by_name(self, _ecm, name):
            return name

    class _World:
        def __init__(self, _ent) -> None:
            pass

        def model_by_name(self, _ecm, name):
            return name

    class _Server:
        def run(self, _blocking, _steps, _paused) -> bool:
            callbacks["post"](
                types.SimpleNamespace(iterations=True, paused=False), None
            )
            return True

    class _Fixture:
        def __init__(self, _sdf) -> None:
            pass

        def on_post_update(self, cb) -> None:
            callbacks["post"] = cb

        def finalize(self) -> None:
            pass

        def server(self) -> _Server:
            return _Server()

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_sim8 = types.ModuleType("gz.sim8")
    gz_sim8.Link = _Link
    gz_sim8.Model = _Model
    gz_sim8.TestFixture = _Fixture
    gz_sim8.World = _World
    gz_sim8.world_entity = lambda _ecm: 1
    for name, mod in (
        ("gz", gz_mod),
        ("gz.math7", gz_math),
        ("gz.sim8", gz_sim8),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    import livingproof_sim_gazebo as pkg

    prev_mod = sys.modules.pop("livingproof_sim_gazebo._worker", None)
    had_attr = hasattr(pkg, "_worker")
    prev_attr = getattr(pkg, "_worker", None)
    try:
        demo_worker = importlib.import_module("livingproof_sim_gazebo._worker")
        sdf_path = tmp_path / "falling.sdf"
        sdf_path.write_bytes(b"<sdf/>")
        monkeypatch.setattr(sys, "argv", ["_worker", str(sdf_path), "1"])
        with pytest.raises(RuntimeError, match="expected iteration 1, got True"):
            demo_worker.main()
    finally:
        if prev_mod is None:
            sys.modules.pop("livingproof_sim_gazebo._worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._worker"] = prev_mod
        if had_attr:
            pkg._worker = prev_attr
        elif hasattr(pkg, "_worker"):
            delattr(pkg, "_worker")


def test_worker_exit_ast_safe_repr_pre_guard_and_sdf_check(tmp_path, monkeypatch):
    import ast
    import importlib
    import json
    import subprocess
    import sys
    import types
    from pathlib import Path

    from livingproof_sim_gazebo import _worker_errors as we
    from livingproof_sim_gazebo import realization

    # 1. All four workers invoke exit_after_stdout_flush in their final __main__ block;
    #    only _robot_worker.py passes suppress_stdout_error=True.
    src_dir = Path(realization.__file__).parent
    expectations = {
        "_worker.py": False,
        "_trial_worker.py": False,
        "_world_worker.py": False,
        "_robot_worker.py": True,
    }
    for filename, expect_suppress in expectations.items():
        tree = ast.parse((src_dir / filename).read_text(encoding="utf-8"))
        main_blocks = [
            node
            for node in tree.body
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
            and len(node.test.comparators) == 1
            and isinstance(node.test.comparators[0], ast.Constant)
            and node.test.comparators[0].value == "__main__"
        ]
        assert main_blocks, f"missing __main__ block in {filename}"
        calls = [
            stmt.value
            for stmt in main_blocks[-1].body
            if isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "exit_after_stdout_flush"
        ]
        assert len(calls) == 1, f"expected exit_after_stdout_flush in {filename}"
        kw = {k.arg: k.value for k in calls[0].keywords}
        if expect_suppress:
            assert "suppress_stdout_error" in kw
            assert (
                isinstance(kw["suppress_stdout_error"], ast.Constant)
                and kw["suppress_stdout_error"].value is True
            )
        else:
            assert "suppress_stdout_error" not in kw

    # 2. exit_after_stdout_flush suppresses BrokenPipeError only when requested.
    exits = []

    class _BrokenStdout:
        def flush(self):
            raise BrokenPipeError("pipe closed")

    class _OkStderr:
        def flush(self):
            pass

    monkeypatch.setattr(we.sys, "stdout", _BrokenStdout())
    monkeypatch.setattr(we.sys, "stderr", _OkStderr())
    monkeypatch.setattr(we.os, "_exit", lambda code: exits.append(code))
    with pytest.raises(BrokenPipeError):
        we.exit_after_stdout_flush()
    assert exits == []
    we.exit_after_stdout_flush(suppress_stdout_error=True)
    assert exits == [0]

    # 3. read_regular_file_bytes and read_tail_text reject bool / non-int bounds.
    import enum

    class _BoundEnum(enum.IntEnum):
        FIVE = 5

    regular = tmp_path / "data.txt"
    regular.write_bytes(b"hello")
    for bad in (None, True, False, 1.5, "5", _BoundEnum.FIVE):
        with pytest.raises(ValueError, match="non-negative integer"):
            we.read_regular_file_bytes(regular, max_bytes=bad)
        with pytest.raises(ValueError, match="must be integers"):
            we.read_tail_text(regular, max_bytes=bad, limit=5)
        with pytest.raises(ValueError, match="must be integers"):
            we.read_tail_text(regular, max_bytes=5, limit=bad)

    # 4. sdf_check separates stdout/stderr lines and rejects Invalid/Error lines.
    sdf_file = tmp_path / "w.sdf"
    sdf_file.write_text("<sdf/>", encoding="utf-8")
    for stdout, stderr in (
        ("Invalid.\nValid.\n", ""),
        ("Error: foo\nValid\n", ""),
        ("Error foo\nValid.\n", ""),
        ("Error\nValid.\n", ""),
        ("Error\tfoo\nValid.\n", ""),
        ("Error [Element.cc:1] bad\nValid.\n", ""),
        ("Valid.", "Error: bar"),
        ("Valid.", "Invalid."),
        ("Val", "id.\n"),
    ):
        monkeypatch.setattr(
            realization.subprocess,
            "run",
            lambda *_a, _o=stdout, _e=stderr, **_kw: subprocess.CompletedProcess(
                [], 0, stdout=_o, stderr=_e
            ),
        )
        assert realization.sdf_check(sdf_file)["status"] == "FAIL"
    monkeypatch.setattr(
        realization.subprocess,
        "run",
        lambda *_a, **_kw: subprocess.CompletedProcess(
            [], 0, stdout="Valid.\n", stderr="Warning [Model.cc:1] minor\n"
        ),
    )
    assert realization.sdf_check(sdf_file)["status"] == "PASS"

    # 5. _worker, _trial_worker, and _world_worker format huge/str/bool iterations
    #    with _safe_repr, and _world_worker pre() rejects bad iterations before set_velocity.
    import livingproof_sim_gazebo as pkg

    def _run_with_stub_gz(mod_name, gz_sim8, fn):
        gz_mod = types.ModuleType("gz")
        gz_math = types.ModuleType("gz.math7")
        gz_transport = types.ModuleType("gz.transport13")
        gz_msgs = types.ModuleType("gz.msgs10")
        gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
        gz_contacts.Contacts = object
        gz_transport.Node = lambda: types.SimpleNamespace(
            subscribe=lambda *a, **kw: True, unsubscribe=lambda *a, **kw: None
        )
        gz_msgs.contacts_pb2 = gz_contacts
        saved_mods = {
            k: sys.modules.get(k)
            for k in (
                "gz",
                "gz.math7",
                "gz.sim8",
                "gz.transport13",
                "gz.msgs10",
                "gz.msgs10.contacts_pb2",
                mod_name,
            )
        }
        attr = mod_name.rsplit(".", 1)[1]
        had_attr = hasattr(pkg, attr)
        prev_attr = getattr(pkg, attr, None)
        try:
            sys.modules["gz"] = gz_mod
            sys.modules["gz.math7"] = gz_math
            sys.modules["gz.sim8"] = gz_sim8
            sys.modules["gz.transport13"] = gz_transport
            sys.modules["gz.msgs10"] = gz_msgs
            sys.modules["gz.msgs10.contacts_pb2"] = gz_contacts
            sys.modules.pop(mod_name, None)
            mod = importlib.import_module(mod_name)
            return fn(mod)
        finally:
            for k, v in saved_mods.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v
            if had_attr:
                setattr(pkg, attr, prev_attr)
            elif hasattr(pkg, attr):
                delattr(pkg, attr)

    class _Vec:
        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.5

    class _Pose:
        def pos(self):
            return _Vec()

    for bad_iter, needle in (
        (10**5000, "<int with "),
        ("1", "'1'"),
        (True, "True"),
    ):
        vels = []

        class _Joint:
            def __init__(self, _e):
                pass

            def set_velocity(self, _ecm, v, _vels=vels):
                _vels.append(v)

        class _Link:
            def __init__(self, _e):
                pass

            def world_pose(self, _ecm):
                return _Pose()

            def world_linear_velocity(self, _ecm):
                return _Vec()

            def enable_velocity_checks(self, _ecm, _flag):
                pass

        class _Model:
            def __init__(self, _e):
                pass

            def link_by_name(self, _ecm, _n):
                return 2

            def joint_by_name(self, _ecm, _n):
                return 3

        class _World:
            def __init__(self, _e):
                pass

            def model_by_name(self, _ecm, _n):
                return 4

        def _make_fixture(with_pre=False, _bad=bad_iter):
            class _Server:
                def run(self_s, *_a):
                    info = types.SimpleNamespace(paused=False, iterations=_bad)
                    if with_pre and self_s._pre is not None:
                        self_s._pre(info, object())
                    if self_s._post is not None:
                        self_s._post(info, object())
                    return True

            class _Fixture:
                def __init__(self_f, _p):
                    self_f._pre = None
                    self_f._post = None

                def on_pre_update(self_f, cb):
                    self_f._pre = cb

                def on_post_update(self_f, cb):
                    self_f._post = cb

                def finalize(self_f):
                    pass

                def server(self_f):
                    srv = _Server()
                    srv._pre = self_f._pre
                    srv._post = self_f._post
                    return srv

            return _Fixture

        for mod_name, argv_fn, is_world in (
            (
                "livingproof_sim_gazebo._worker",
                lambda p: ["_worker", str(p), "1"],
                False,
            ),
            (
                "livingproof_sim_gazebo._trial_worker",
                lambda p: [
                    "_trial_worker",
                    str(p),
                    json.dumps({"periods": 1, "period_steps": 1}),
                ],
                False,
            ),
            (
                "livingproof_sim_gazebo._world_worker",
                lambda p: [
                    "_world_worker",
                    str(p),
                    json.dumps(
                        {
                            "dt": 0.001,
                            "stride": 1,
                            "models": [],
                            "markers": [],
                            "run": {
                                "settle": 0.0,
                                "seconds": 0.001,
                                "axis": "x",
                                "speed": 0.25,
                            },
                        }
                    ),
                ],
                True,
            ),
        ):
            gz_sim8 = types.ModuleType("gz.sim8")
            gz_sim8.Joint = _Joint
            gz_sim8.Link = _Link
            gz_sim8.Model = _Model
            gz_sim8.TestFixture = _make_fixture(with_pre=is_world)
            gz_sim8.World = _World
            gz_sim8.world_entity = lambda _ecm: 1
            monkeypatch.setattr(sys, "argv", argv_fn(sdf_file))
            with pytest.raises(RuntimeError) as exc_info:
                _run_with_stub_gz(mod_name, gz_sim8, lambda m: m.main())
            assert needle in str(exc_info.value)
            if is_world and type(bad_iter) is not int:
                assert "expected integer iteration" in str(exc_info.value)
                assert vels == []


def test_exact_int_wall_height_and_negative_zero_surface_fields() -> None:
    """Keep exact int wall_height precision above 2**53 and normalize -0.0 ZERO_ONLY SDF fields."""
    wh = 2**53 + 1
    doc = {
        "id": "exact-height-check",
        "content_version": "0.1.0",
        "format": "livingproof-world/0.4",
        "units": "m",
        "dimensions": {"wall_height": wh},
        "geometry": [
            {
                "name": "floor",
                "type": "box",
                "role": "floor",
                "centre": [0.0, 0.0, -0.05],
                "size": [4.0, 4.0, 0.1],
            },
            {
                "name": "step-ok",
                "type": "box",
                "role": "step",
                "centre": [0.0, 0.0, 2**52],
                "size": [1.0, 1.0, 2**53],
            },
        ],
        "places": [
            {
                "name": "start-reg",
                "type": "segment",
                "points": [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
                "reference": [0.0, 0.0, 0.0],
            },
            {
                "name": "start",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "route",
                "type": "polyline",
                "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            },
            {
                "name": "end",
                "type": "segment",
                "points": [[1.0, -1.0, 0.0], [1.0, 1.0, 0.0]],
                "reference": [1.0, 0.0, 0.0],
            },
        ],
        "traversals": [
            {
                "name": "forward",
                "from": "start-reg",
                "start": "start",
                "route": "route",
                "finish": "end",
            }
        ],
    }
    ext = realization.accept(
        doc,
        sha256="0" * 64,
        world_id="exact-height-check",
        content_version="0.1.0",
    )
    realization.supported(doc, ext)

    bad_doc = copy.deepcopy(doc)
    bad_doc["dimensions"]["wall_height"] = 2**53
    with pytest.raises(
        realization.Unsupported,
        match=rf"must be below wall_height {2**53}$",
    ):
        realization.supported(bad_doc, ext)

    bad_places = [
        {"name": "high-reg", "type": "region", "x": [0, 1], "y": [0, 1], "z": wh},
        {
            "name": "high-pose",
            "type": "pose",
            "position": [0.0, 0.0, wh],
            "yaw_deg": 0.0,
        },
        {
            "name": "high-seg-pt",
            "type": "segment",
            "points": [[0.0, 0.0, wh], [0.0, 1.0, 0.0]],
            "reference": [0.0, 0.0, 0.0],
        },
        {
            "name": "high-seg-ref",
            "type": "segment",
            "points": [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            "reference": [0.0, 0.0, wh],
        },
        {
            "name": "high-poly",
            "type": "polyline",
            "points": [[0.0, 0.0, 0.0], [1.0, 0.0, wh]],
        },
    ]
    for bad_place in bad_places:
        bad_place_doc = copy.deepcopy(doc)
        bad_place_doc["places"].append(bad_place)
        with pytest.raises(
            realization.Unsupported,
            match=rf"z {wh} must be below wall_height {wh}$",
        ):
            realization.supported(bad_place_doc, ext)

    ext_neg_zero = copy.deepcopy(ext)
    ext_neg_zero["surface"]["min_depth"] = -0.0
    ext_neg_zero["surface"]["soft_cfm"] = -0.0
    sdf = realization.to_sdf(doc, ext_neg_zero, sha256="0" * 64)
    assert "<min_depth>0.0</min_depth>" in sdf
    assert "<soft_cfm>0.0</soft_cfm>" in sdf
    assert "<min_depth>-0.0</min_depth>" not in sdf
    assert "<soft_cfm>-0.0</soft_cfm>" not in sdf

    ext_int_zero = copy.deepcopy(ext)
    ext_int_zero["surface"]["min_depth"] = 0
    ext_int_zero["surface"]["soft_cfm"] = 0
    sdf_int = realization.to_sdf(doc, ext_int_zero, sha256="0" * 64)
    assert "<min_depth>0</min_depth>" in sdf_int
    assert "<soft_cfm>0</soft_cfm>" in sdf_int


def test_exact_int_geometry_bounds_above_2_53() -> None:
    """_world_04_geometry_problem keeps exact int centre/size precision above 2**53."""
    raised = {
        "name": "s",
        "type": "box",
        "role": "step",
        "centre": [0, 0, 2**53 + 1],
        "size": [1, 1, 2**54],
    }
    msg = realization._world_04_geometry_problem(raised, 2**54 + 1)
    assert msg is not None
    assert "must stand on the floor" in msg

    stepped = {
        "name": "sr",
        "type": "steps",
        "role": "ramp",
        "centre": [0, 0, 2**53 + 1],
        "size": [4, 1, 2**54],
        "axis": "x",
        "steps": 2,
        "uphill": "+",
    }
    msg_stepped = realization._world_04_geometry_problem(stepped, 2**54 + 1)
    assert msg_stepped is not None
    assert "must stand on the floor" in msg_stepped

    pitched = {
        "name": "rp",
        "type": "box",
        "role": "ramp",
        "centre": [0, 0, 2**52],
        "size": [2, 1, 2**53 + 1],
        "axis": "x",
        "pitch_deg": 1e-8,
    }
    msg_pitched = realization._world_04_geometry_problem(pitched, 2**53 + 1)
    assert msg_pitched is not None
    assert "extends below floor" in msg_pitched

    pitched_y = {
        "name": "rpy",
        "type": "box",
        "role": "ramp",
        "centre": [0, 0, 2**52],
        "size": [2, 1, 2**53 + 1],
        "axis": "y",
        "pitch_deg": 1e-8,
    }
    msg_pitched_y = realization._world_04_geometry_problem(pitched_y, 2**53 + 1)
    assert msg_pitched_y is not None
    assert "extends below floor" in msg_pitched_y

    assert (
        realization._pitched_ramp_corners_exact(
            [10**400, 1.0, 1.0], (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        )
        is None
    )


def test_sdf_check_bare_cr_and_safe_vec_exact_numbers(tmp_path, monkeypatch):
    """Guard bare CR error detection in sdf_check() and exact numbers in _safe_vec()."""
    import subprocess
    from decimal import Decimal

    sdf_file = tmp_path / "w.sdf"
    sdf_file.write_text("<sdf/>", encoding="utf-8")
    for stdout, stderr in (
        ("Valid.\n\rError: bad\n", ""),
        ("Valid.\nWarning [Model.cc:1] minor\rError: bad\n", ""),
        ("Valid.\n\rInvalid.\n", ""),
        ("Valid.\n", "\rError [Element.cc:1] bad\n"),
        ("foo\rValid.\rbar\n", ""),
    ):
        monkeypatch.setattr(
            realization.subprocess,
            "run",
            lambda *_a, _o=stdout, _e=stderr, **_kw: subprocess.CompletedProcess(
                [], 0, stdout=_o, stderr=_e
            ),
        )
        assert realization.sdf_check(sdf_file)["status"] == "FAIL"
    for stdout, stderr in (
        ("Valid.\n", ""),
        ("Valid.\r\n", ""),
        ("Valid.\n", "Warning [Model.cc:1] minor\n"),
    ):
        monkeypatch.setattr(
            realization.subprocess,
            "run",
            lambda *_a, _o=stdout, _e=stderr, **_kw: subprocess.CompletedProcess(
                [], 0, stdout=_o, stderr=_e
            ),
        )
        assert realization.sdf_check(sdf_file)["status"] == "PASS"

    class _MyFloat(float):
        pass

    class _MyInt(int):
        pass

    # _safe_float and default _safe_vec preserve numeric-string conversion
    # (pinned by ray_box_distance tests at line 4787).
    assert realization._safe_float("1.0") == 1.0
    assert realization._safe_vec(["1.0", 0.0, 0.0], 3) == (1.0, 0.0, 0.0)

    for bad_scalar in (
        "1.05",
        Decimal("1.05"),
        Fraction(1, 2),
        _MyFloat(0.1),
        _MyInt(1),
    ):
        assert realization._safe_vec([bad_scalar, 0.0, 0.0], 3, exact=True) is None
        assert (
            realization.boxes_reached(
                [{"x": bad_scalar, "y": 0.5, "z": 0.5}],
                {"b": {"min": [0.0, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}},
                0.1,
                0.0,
            )
            == []
        )
        assert (
            realization.boxes_reached(
                [{"x": 1.05, "y": 0.5, "z": 0.5}],
                {"b": {"min": [bad_scalar, 0.0, 0.0], "max": [1.0, 1.0, 1.0]}},
                0.1,
                0.0,
            )
            == []
        )

    from collections.abc import Sequence

    class _ShortSeq(Sequence):
        def __len__(self):
            return 3

        def __getitem__(self, idx):
            if idx == 0:
                return 1.0
            raise IndexError(idx)

    assert realization._safe_vec(_ShortSeq(), 3) is None

    class _MutSeq(Sequence):
        def __init__(self):
            self.calls = 0

        def __len__(self):
            return 3

        def __getitem__(self, idx):
            self.calls += 1
            if idx >= 3:
                raise IndexError(idx)
            return 1.0 if self.calls <= 3 else "2.5"

    mut = _MutSeq()
    assert realization._safe_vec(mut, 3) == (1.0, 1.0, 1.0)
    # 3 values plus the idx=3 IndexError sentinel terminating Sequence.__iter__.
    assert mut.calls == 4


def test_sdf_check_prefixes_probe_single_pass_and_boxes_reached_exact_ints(
    tmp_path, monkeypatch
):
    """Guard extended sdf_check errors, single-pass to_sdf probe, and >2**53 ints."""
    import subprocess
    from collections.abc import Sequence

    sdf_file = tmp_path / "w.sdf"
    sdf_file.write_text("<sdf/>", encoding="utf-8")
    for stdout, stderr in (
        ("Valid.\nInvalid: bad\n", ""),
        ("Valid.\nInvalid SDF\n", ""),
        ("Valid.\nInvalid [foo]: bar\n", ""),
        ("Valid.\nInvalid[foo]: bar\n", ""),
        ("Valid.\nInvalid(1): bar\n", ""),
        ("Valid.\nInvalid\tbar\n", ""),
        ("Valid.\nError[Parser]: bad\n", ""),
        ("Valid.\nError(1): bad\n", ""),
        ("Valid.\nError.\n", ""),
        ("Valid.\nError. bad\n", ""),
        ("Valid.\nInvalid. bad\n", ""),
        ("Valid.\n", "\x0cError: bad\n"),
        ("Valid.\n", "\x0bInvalid: bad\n"),
    ):
        monkeypatch.setattr(
            realization.subprocess,
            "run",
            lambda *_a, _o=stdout, _e=stderr, **_kw: subprocess.CompletedProcess(
                [], 0, stdout=_o, stderr=_e
            ),
        )
        assert realization.sdf_check(sdf_file)["status"] == "FAIL"

    for stdout, stderr in (
        ("Valid.\n", ""),
        ("Valid.\n", "Warning [Model.cc:1] minor\n"),
        ("Valid.\n", "Invalidity note ignored\n"),
    ):
        monkeypatch.setattr(
            realization.subprocess,
            "run",
            lambda *_a, _o=stdout, _e=stderr, **_kw: subprocess.CompletedProcess(
                [], 0, stdout=_o, stderr=_e
            ),
        )
        assert realization.sdf_check(sdf_file)["status"] == "PASS"

    class _MutProbe(Sequence):
        def __init__(self):
            self.pass_num = 0

        def __len__(self):
            return 3

        def __getitem__(self, idx):
            if idx >= 3:
                raise IndexError(idx)
            if idx == 0:
                self.pass_num += 1
            return 0.0 if self.pass_num == 1 else "1.5"

    world = json.loads(
        (FIXTURES_04 / "coaming-and-thresholds.json").read_text(encoding="utf-8")
    )
    ext = realization.default_realization(world["id"], world["content_version"])
    mut_probe = _MutProbe()
    sdf = realization.to_sdf(world, ext, probe=mut_probe, sha256="0" * 64)
    assert '<model name="probe"><pose>0.0 0.0 0.0 0 0 0</pose>' in sdf
    assert mut_probe.pass_num == 1
    with pytest.raises(
        ValueError, match="probe must be a sequence of 3 finite numbers"
    ):
        realization.to_sdf(world, ext, probe=["1.5", 0.0, 0.0], sha256="0" * 64)

    big = 1 << 53
    assert realization.boxes_reached(
        [{"x": big + 1, "y": 0, "z": 0}],
        {"i": {"min": [big + 2, -1, -1], "max": [big + 4, 1, 1]}},
        1.0,
        0.0,
    ) == ["i"]
    assert (
        realization.boxes_reached(
            [{"x": big + 1, "y": 0, "z": 0}],
            {"i": {"min": [big + 3, -1, -1], "max": [big + 4, 1, 1]}},
            1.0,
            0.0,
        )
        == []
    )
    assert (
        realization.boxes_reached(
            [{"x": big + 1, "y": 0, "z": 0}],
            {"inv": {"min": [big + 2, -1, -1], "max": [big + 1, 1, 1]}},
            10.0,
            0.0,
        )
        == []
    )
    assert realization.boxes_reached(
        [{"x": 0, "y": 0, "z": 0}],
        {"r": {"min": [big + 1, -1, -1], "max": [big + 2, 1, 1]}},
        big + 1,
        0,
    ) == ["r"]
    assert (
        realization.boxes_reached(
            [{"x": 0, "y": 0, "z": 0}],
            {"r": {"min": [big + 1, -1, -1], "max": [big + 2, 1, 1]}},
            big,
            0,
        )
        == []
    )

    class _LyingSeq(Sequence):
        def __init__(self):
            self.calls = 0

        def __len__(self):
            return 3

        def __getitem__(self, idx):
            self.calls += 1
            if idx >= 1000:
                raise IndexError(idx)
            return 1.0

    lying1 = _LyingSeq()
    assert realization._safe_vec(lying1, 3) is None
    assert lying1.calls == 4
    lying2 = _LyingSeq()
    assert realization._safe_raw_and_float_vec(lying2, 3) is None
    assert lying2.calls == 4


def test_boxes_reached_single_pass_samples_generator():
    boxes = {
        "a": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]},
        "b": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]},
    }
    gen_full = (s for s in [{"x": 0.0, "y": 0.0, "z": 0.0}])
    assert realization.boxes_reached(gen_full, boxes, 0.1, 0.01) == ["a", "b"]

    gen_partial = (
        s for s in [{"x": 0.0, "y": 0.0, "z": 0.0}, {"x": 10.0, "y": 0.0, "z": 0.0}]
    )
    assert realization.boxes_reached(gen_partial, boxes, 0.1, 0.01) == ["a", "b"]


def _load_roles_04() -> tuple[dict, dict]:
    doc, sha = _load_fixture("coaming-and-thresholds.json")
    ext = realization.accept(
        doc,
        sha256=sha,
        world_id=doc["id"],
        content_version=doc["content_version"],
    )
    return doc, ext


def test_lying_len_list_subclasses_rejected_in_supported():
    class _LyingList(list):
        def __init__(self, items, fake_len):
            super().__init__(items)
            self._fake_len = fake_len

        def __len__(self):
            return self._fake_len

    class _HonestList(list):
        pass

    base_doc, base_ext = _load_roles_04()
    honest_doc = copy.deepcopy(base_doc)
    honest_ext = copy.deepcopy(base_ext)
    honest_ext["physics"]["gravity"] = _HonestList([0.0, 0.0, -9.81])
    honest_doc["geometry"] = _HonestList(honest_doc["geometry"])
    assert "<gravity>0.0 0.0 -9.81</gravity>" in realization.to_sdf(
        honest_doc, honest_ext, sha256="0" * 64
    )

    for mutate_ext, mutate_doc in (
        (
            lambda e: e["physics"].__setitem__(
                "gravity", _LyingList([0.0, 0.0, -9.81, 42.0], 3)
            ),
            lambda _d: None,
        ),
        (
            lambda e: e["physics"].__setitem__("gravity", _LyingList([0.0, 0.0], 3)),
            lambda _d: None,
        ),
        (
            lambda _e: None,
            lambda d: d["geometry"][0].__setitem__(
                "centre", _LyingList([0.0, 0.0, -0.05, 99.0], 3)
            ),
        ),
        (
            lambda _e: None,
            lambda d: d["geometry"][0].__setitem__("centre", _LyingList([0.0, 0.0], 3)),
        ),
        (lambda _e: None, lambda d: d.__setitem__("geometry", _LyingList([], 1))),
        (lambda _e: None, lambda d: d.__setitem__("places", _LyingList([], 1))),
        (lambda _e: None, lambda d: d.__setitem__("traversals", _LyingList([], 1))),
    ):
        doc = copy.deepcopy(base_doc)
        ext = copy.deepcopy(base_ext)
        mutate_ext(ext)
        mutate_doc(doc)
        with pytest.raises(realization.Unsupported):
            realization.supported(doc, ext)

    # Region interval lying list raises Unsupported rather than IndexError.
    doc_reg = copy.deepcopy(base_doc)
    for place in doc_reg["places"]:
        if place.get("type") == "region":
            place["x"] = _LyingList([0.0], 2)
            break
    else:
        doc_reg["places"].append(
            {
                "name": "lying-reg",
                "type": "region",
                "x": _LyingList([0.0], 2),
                "y": [0.0, 1.0],
            }
        )
    with pytest.raises(realization.Unsupported):
        realization.supported(doc_reg, copy.deepcopy(base_ext))

    # Boundaries edges lying list raises Unsupported.
    doc_bnd = copy.deepcopy(base_doc)
    assert "boundaries" in doc_bnd
    doc_bnd["boundaries"]["edges"] = _LyingList(
        [], len(doc_bnd["boundaries"]["vertices"])
    )
    with pytest.raises(realization.Unsupported):
        realization.supported(doc_bnd, copy.deepcopy(base_ext))

    # _places_problem reuses its snapshot for duplicate link checks.
    class _FlipList2(list):
        def __init__(self, first, second):
            super().__init__(first)
            self._calls = 0
            self._first = first
            self._second = second

        def __iter__(self):
            self._calls += 1
            return iter(self._first if self._calls == 1 else self._second)

    p1 = {"name": "a/b", "type": "pose", "position": [0.0, 0.0, 0.0], "yaw_deg": 0.0}
    p2 = {"name": "a--b", "type": "pose", "position": [1.0, 0.0, 0.0], "yaw_deg": 0.0}
    problem = realization._places_problem(_FlipList2([p1, p2], []))
    assert problem is not None and "duplicated" in problem

    # Variable-length _list_snapshot bounds infinite __iter__ subclasses via islice.
    class _InfList(list):
        def __iter__(self):
            while True:
                yield 1

    assert realization._list_snapshot(_InfList([1]), min_len=1) is None


def test_to_sdf_normalizes_negative_zero_fields():
    import re

    doc, ext = _load_roles_04()
    ext = copy.deepcopy(ext)
    ext["physics"]["gravity"] = [-0.0, -0.0, -9.81]
    for key in ("mu", "mu2", "kp", "kd", "max_vel", "min_depth", "soft_cfm"):
        ext["surface"][key] = -0.0
    ext["probe"]["mu"] = -0.0
    ext["probe"]["effort_limit"] = -0.0
    ext["probe"]["max_speed"] = -0.0
    doc = copy.deepcopy(doc)
    doc["geometry"][0]["centre"] = [-0.0, -0.0, -0.05]
    for place in doc["places"]:
        if place.get("type") == "pose":
            place["yaw_deg"] = -0.0
    sdf = realization.to_sdf(doc, ext, sha256="0" * 64, probe=[-0.0, -0.0, -0.0])
    assert "<gravity>0.0 0.0 -9.81</gravity>" in sdf
    assert "<mu>0.0</mu><mu2>0.0</mu2>" in sdf
    assert "<kp>0.0</kp><kd>0.0</kd><max_vel>0.0</max_vel>" in sdf
    assert "<min_depth>0.0</min_depth><soft_cfm>0.0</soft_cfm>" in sdf
    assert "<effort>0.0</effort><velocity>0.0</velocity>" in sdf
    assert '<model name="probe"><pose>0.0 0.0 0.0 0 0 0</pose>' in sdf
    assert "<pose>0.0 0.0 -0.05 0 0 0.0</pose>" in sdf
    assert re.search(r"-0\.0(?![0-9])", sdf) is None
    assert (
        realization._pose_rpy([-0.0, -0.0, -0.0], (-0.0, -0.0, -0.0))
        == "0.0 0.0 0.0 0.0 0.0 0.0"
    )


def test_to_sdf_reuses_validated_snapshots_against_flipping_subclasses():
    class _FlipIterList(list):
        def __init__(self, first, second):
            super().__init__(first)
            self._calls = 0
            self._first = first
            self._second = second

        def __iter__(self):
            self._calls += 1
            return iter(self._first if self._calls == 1 else self._second)

    class _FlipGetItemList(list):
        def __init__(self, first, second, *, flip_after=2):
            super().__init__(first)
            self._reads = 0
            self._first = first
            self._second = second
            self._flip_after = flip_after

        def __getitem__(self, index):
            self._reads += 1
            src = self._first if self._reads <= self._flip_after else self._second
            return src[index]

    class _FlipDict(dict):
        def __init__(self, data, flips):
            super().__init__(data)
            self._flips = flips
            self._counts: dict[str, int] = {}

        def _read(self, key):
            count = self._counts.get(key, 0)
            self._counts[key] = count + 1
            if key in self._flips and count >= 1:
                return self._flips[key]
            return super().__getitem__(key)

        def __getitem__(self, key):
            return self._read(key)

        def get(self, key, default=None):
            if key not in self:
                return default
            return self._read(key)

    class _FlipKeyDict(dict):
        def __init__(self, data, key, values):
            super().__init__(data)
            self._key = key
            self._values = list(values)
            self._calls = 0

        def _next(self):
            idx = min(self._calls, len(self._values) - 1)
            self._calls += 1
            return self._values[idx]

        def __getitem__(self, key):
            if key == self._key:
                return self._next()
            return super().__getitem__(key)

        def get(self, key, default=None):
            if key == self._key:
                return self._next()
            return super().get(key, default)

    class _MutatingExtDict(dict):
        def __init__(self, data, callback):
            super().__init__(data)
            self._callback = callback
            self._fired = False

        def get(self, key, default=None):
            if key == "surface" and not self._fired:
                self._fired = True
                self._callback()
            return super().get(key, default)

    class _VanishingKeyDict(dict):
        def __init__(self, data, missing_key):
            super().__init__(data)
            self._missing_key = missing_key

        def __contains__(self, key):
            return key == self._missing_key or super().__contains__(key)

        def __getitem__(self, key):
            if key == self._missing_key:
                raise KeyError(key)
            return super().__getitem__(key)

    base_doc, base_ext = _load_roles_04()

    # 1. Flipping geometry[0]["size"] does not leak nan/inf/-10 into SDF.
    doc_size = copy.deepcopy(base_doc)
    orig_size = list(doc_size["geometry"][0]["size"])
    doc_size["geometry"][0]["size"] = _FlipIterList(
        orig_size, [-10.0, float("nan"), float("inf")]
    )
    sdf_size = realization.to_sdf(doc_size, copy.deepcopy(base_ext), sha256="0" * 64)
    assert "nan" not in sdf_size and "inf" not in sdf_size and "-10.0" not in sdf_size
    assert f"<size>{' '.join(str(v) for v in orig_size)}</size>" in sdf_size

    # 2. Flipping extension["physics"]["gravity"] does not leak nan/inf into SDF.
    ext_grav = copy.deepcopy(base_ext)
    ext_grav["physics"]["gravity"] = _FlipIterList(
        [0.0, 0.0, -9.81], [float("nan"), float("inf"), -0.0]
    )
    sdf_grav = realization.to_sdf(copy.deepcopy(base_doc), ext_grav, sha256="0" * 64)
    assert "<gravity>0.0 0.0 -9.81</gravity>" in sdf_grav

    # 3. Flipping world["geometry"] cannot swap in an unsupported mesh entry.
    doc_geoms = copy.deepcopy(base_doc)
    orig_geoms = list(doc_geoms["geometry"])
    doc_geoms["geometry"] = _FlipIterList(
        orig_geoms,
        [
            {
                "name": "bad-mesh",
                "type": "mesh",
                "role": "floor",
                "centre": [0.0, 0.0, -0.05],
                "size": [10.0, 2.0, 0.1],
            }
        ],
    )
    sdf_geoms = realization.to_sdf(doc_geoms, copy.deepcopy(base_ext), sha256="0" * 64)
    assert 'name="bad-mesh"' not in sdf_geoms

    # 4. Flipping world["places"] cannot leak nan/inf into emitted place links.
    doc_places = copy.deepcopy(base_doc)
    orig_places = list(doc_places["places"])
    doc_places["places"] = _FlipIterList(
        orig_places,
        [
            {
                "name": "bad",
                "type": "pose",
                "position": [float("nan"), float("inf"), -99.0],
                "yaw_deg": float("nan"),
            }
        ],
    )
    sdf_places = realization.to_sdf(
        doc_places, copy.deepcopy(base_ext), sha256="0" * 64
    )
    assert 'name="bad"' not in sdf_places
    assert "nan" not in sdf_places and "inf" not in sdf_places

    # 5. Flipping pose["position"] cannot leak nan/inf/-99 into emitted pose links.
    doc_pos = copy.deepcopy(base_doc)
    pose_place = next(p for p in doc_pos["places"] if p["type"] == "pose")
    orig_pos = list(pose_place["position"])
    pose_place["position"] = _FlipIterList(
        orig_pos, [float("nan"), float("inf"), -99.0]
    )
    sdf_pos = realization.to_sdf(doc_pos, copy.deepcopy(base_ext), sha256="0" * 64)
    assert "nan" not in sdf_pos and "inf" not in sdf_pos and "-99.0" not in sdf_pos

    # 6. Flipping region["x"] and ["y"] cannot emit negative region visual widths.
    doc_reg = copy.deepcopy(base_doc)
    reg = next((p for p in doc_reg["places"] if p["type"] == "region"), None)
    if reg is None:
        reg = {"name": "flip-reg", "type": "region", "x": [0.0, 1.0], "y": [0.0, 1.0]}
        doc_reg["places"].append(reg)
    orig_x = list(reg["x"])
    orig_y = list(reg["y"])
    expected_w = orig_x[1] - orig_x[0]
    expected_h = orig_y[1] - orig_y[0]
    reg["x"] = _FlipGetItemList(orig_x, [10.0, -5.0], flip_after=0)
    reg["y"] = _FlipGetItemList(orig_y, [10.0, -5.0], flip_after=0)
    sdf_reg = realization.to_sdf(doc_reg, copy.deepcopy(base_ext), sha256="0" * 64)
    assert f"<size>{expected_w} {expected_h} 0.001</size>" in sdf_reg
    assert "-15.0" not in sdf_reg
    assert f"region-visual--{reg['name']}" in sdf_reg

    # 7. Flipping surface dict subclass (both get and __getitem__) cannot leak -5.0.
    ext_surf = copy.deepcopy(base_ext)
    orig_mu = ext_surf["surface"]["mu"]
    ext_surf["surface"] = _FlipDict(ext_surf["surface"], {"mu": -5.0})
    sdf_surf = realization.to_sdf(copy.deepcopy(base_doc), ext_surf, sha256="0" * 64)
    assert f"<mu>{orig_mu}</mu>" in sdf_surf
    assert "<mu>-5.0</mu>" not in sdf_surf

    # 8. Flipping geometry["name"] cannot emit reserved, invalid-XML, or duplicate names.
    for bad_name in (
        "probe",
        "bad\x00name",
        base_doc["geometry"][1]["name"],
        base_doc["places"][0]["name"],
    ):
        doc_name = copy.deepcopy(base_doc)
        orig_name = doc_name["geometry"][0]["name"]
        doc_name["geometry"][0] = _FlipKeyDict(
            doc_name["geometry"][0], "name", [orig_name, orig_name, bad_name]
        )
        sdf_name = realization.to_sdf(
            doc_name, copy.deepcopy(base_ext), sha256="0" * 64
        )
        assert f'<model name="{orig_name}">' in sdf_name
        assert sdf_name.count('<model name="probe">') == 0
        assert "\x00" not in sdf_name
        assert sdf_name.count(f'<model name="{base_doc["geometry"][1]["name"]}">') == 1
        assert f'<model name="{base_doc["places"][0]["name"]}">' not in sdf_name

    # 9. Cross-field in-place mutation of plain lists cannot alter emitted SDF.
    doc_mut = copy.deepcopy(base_doc)
    mut_size = doc_mut["geometry"][0]["size"]
    orig_mut_size = list(mut_size)
    mut_reg = next((p for p in doc_mut["places"] if p["type"] == "region"), None)
    if mut_reg is None:
        mut_reg = {
            "name": "mut-reg",
            "type": "region",
            "x": [0.0, 1.0],
            "y": [0.0, 1.0],
        }
        doc_mut["places"].append(mut_reg)
    mut_x = mut_reg["x"]
    orig_mut_w = mut_x[1] - mut_x[0]
    orig_mut_h = mut_reg["y"][1] - mut_reg["y"][0]

    def _mutate():
        mut_size[:] = [-10.0, float("nan"), float("inf")]
        mut_x[:] = [10.0, -5.0]

    ext_mut = _MutatingExtDict(copy.deepcopy(base_ext), _mutate)
    sdf_mut = realization.to_sdf(doc_mut, ext_mut, sha256="0" * 64)
    assert f"<size>{' '.join(str(v) for v in orig_mut_size)}</size>" in sdf_mut
    assert f"<size>{orig_mut_w} {orig_mut_h} 0.001</size>" in sdf_mut
    assert "nan" not in sdf_mut and "inf" not in sdf_mut and "-15.0" not in sdf_mut

    # 10. Dict subclass claiming key membership then raising KeyError raises Unsupported.
    ext_vanish = copy.deepcopy(base_ext)
    vanish_surf = dict(ext_vanish["surface"])
    vanish_surf.pop("mu")
    ext_vanish["surface"] = _VanishingKeyDict(vanish_surf, "mu")
    with pytest.raises(realization.Unsupported, match="extension field surface.mu"):
        realization.to_sdf(copy.deepcopy(base_doc), ext_vanish, sha256="0" * 64)


def test_to_sdf_legacy_01_reuses_validated_geometry_snapshot():
    class _FlipIterList(list):
        def __init__(self, first, second):
            super().__init__(first)
            self._calls = 0
            self._first = first
            self._second = second

        def __iter__(self):
            self._calls += 1
            return iter(self._first if self._calls == 1 else self._second)

    class _FlipKeyDict(dict):
        def __init__(self, data, key, values):
            super().__init__(data)
            self._key = key
            self._values = list(values)
            self._calls = 0

        def _next(self):
            idx = min(self._calls, len(self._values) - 1)
            self._calls += 1
            return self._values[idx]

        def __getitem__(self, key):
            if key == self._key:
                return self._next()
            return super().__getitem__(key)

        def get(self, key, default=None):
            if key == self._key:
                return self._next()
            return super().get(key, default)

    doc = json.loads(
        (
            Path(__file__).parent
            / "fixtures"
            / "worlds"
            / "hallway-open"
            / "0.1.0"
            / "world.json"
        ).read_text(encoding="utf-8")
    )
    ext = realization.accept(
        doc,
        sha256="0" * 64,
        world_id=doc["id"],
        content_version=doc["content_version"],
    )
    orig_size = list(doc["geometry"][0]["size"])
    doc["geometry"][0]["size"] = _FlipIterList(
        orig_size, [-10.0, float("nan"), float("inf")]
    )
    sdf = realization.to_sdf(doc, ext)
    assert "nan" not in sdf and "inf" not in sdf and "-10.0" not in sdf
    assert f"<size>{' '.join(str(v) for v in orig_size)}</size>" in sdf

    doc_name = json.loads(
        (
            Path(__file__).parent
            / "fixtures"
            / "worlds"
            / "hallway-open"
            / "0.1.0"
            / "world.json"
        ).read_text(encoding="utf-8")
    )
    orig_name = doc_name["geometry"][0]["name"]
    for bad_name in ("probe", "bad\x00name", "", 123):
        bad_doc = copy.deepcopy(doc_name)
        bad_doc["geometry"][0] = _FlipKeyDict(
            bad_doc["geometry"][0], "name", [orig_name, bad_name]
        )
        sdf_name = realization.to_sdf(bad_doc, ext)
        assert f'<model name="{orig_name}">' in sdf_name
        assert '<model name="probe">' not in sdf_name
        assert "\x00" not in sdf_name


def test_list_snapshot_rejects_inconsistent_len_across_calls():
    class _FlipLenList(list):
        def __init__(self, items, lengths):
            super().__init__(items)
            self._lengths = list(lengths)
            self._calls = 0

        def __len__(self):
            idx = min(self._calls, len(self._lengths) - 1)
            self._calls += 1
            return self._lengths[idx]

    assert realization._list_snapshot(_FlipLenList([1, 2], [0, 2]), exact_len=2) is None
    assert realization._list_snapshot(_FlipLenList([1, 2], [2, 5]), exact_len=2) is None
    assert realization._list_snapshot(_FlipLenList([1, 2], [2, 0]), min_len=1) is None
    assert realization._list_snapshot(_FlipLenList([1], [10**100]), min_len=1) is None


def test_boxes_reached_snapshots_collection_subclass_and_rejects_string_samples():
    from collections import UserString

    class _OneShotSamples(list):
        def __init__(self, first, second):
            super().__init__(first)
            self._calls = 0
            self._first = first
            self._second = second

        def __iter__(self):
            self._calls += 1
            return iter(self._first if self._calls == 1 else self._second)

    boxes = {
        "b1": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]},
        "b2": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]},
    }
    samples = _OneShotSamples(
        [{"x": 0.0, "y": 0.0, "z": 0.0}],
        [{"x": 100.0, "y": 100.0, "z": 100.0}],
    )
    assert realization.boxes_reached(samples, boxes, 0.1, 0.0) == ["b1", "b2"]

    class _FlipSkip(list):
        def __init__(self, first, second):
            super().__init__(first)
            self._calls = 0
            self._first = first
            self._second = second

        def __iter__(self):
            self._calls += 1
            return iter(self._first if self._calls == 1 else self._second)

        def __contains__(self, item):
            self._calls += 1
            return item in (self._first if self._calls == 1 else self._second)

    # First check skips "b1"; if skip were checked live via __contains__, "b2" would also skip.
    assert realization.boxes_reached(
        [{"x": 0.0, "y": 0.0, "z": 0.0}],
        boxes,
        0.1,
        0.0,
        skip=_FlipSkip(["b1"], ["b1", "b2"]),
    ) == ["b2"]

    for bad_samples in (
        "abc",
        UserString("abc"),
        b"abc",
        bytearray(b"abc"),
        memoryview(b"abc"),
        range(3),
    ):
        with pytest.raises(TypeError, match="samples must be a collection"):
            realization.boxes_reached(bad_samples, boxes, 0.1, 0.0)


def test_pitched_ramp_rounded_corner_snap_and_wall_alpha():
    """Rounded poses near pitched-ramp top corners snap cleanly, and walls are translucent."""
    ext = {"probe": {"radius": 0.1}}
    radius = 0.1

    def _low_high_top_corners(ramp: dict) -> tuple[list[float], list[float]]:
        length, _width, thickness = ramp["size"]
        cx, cy, cz = ramp["centre"]
        theta = math.radians(ramp["pitch_deg"])
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        pts = []
        for u in (-0.5 * length, 0.5 * length):
            along = u * cos_t - 0.5 * thickness * sin_t
            z = cz + u * sin_t + 0.5 * thickness * cos_t
            if ramp["axis"] == "x":
                pts.append([cx + along, cy, z])
            else:
                pts.append([cx, cy + along, z])
        return min(pts, key=lambda p: p[2]), max(pts, key=lambda p: p[2])

    fixtures = Path(__file__).parent / "fixtures" / "worlds-0.4"
    for rel_path in (
        "released/ramp-ada/0.1.0/world.json",
        "released/ramp-industrial/0.1.0/world.json",
        "pitched-ramp.json",
        "ramp-decline.json",
    ):
        doc = json.loads((fixtures / rel_path).read_text(encoding="utf-8"))
        ramp = next(g for g in doc["geometry"] if realization.is_pitched_ramp(g))
        prim = realization.geometry_primitives([ramp])[0]
        low_corner, high_corner = _low_high_top_corners(ramp)
        for corner, dz in ((low_corner, -0.0005), (high_corner, 0.0005)):
            pt = [corner[0], corner[1], corner[2] + dz]
            world = {
                "geometry": [ramp],
                "places": [{"name": "p", "type": "pose", "position": pt}],
            }
            start = realization.probe_start(world, ext, start="p")
            sd = realization.point_box_signed_distance(tuple(start), prim)
            if dz < 0.0:
                assert sd == pytest.approx(radius, abs=1e-9), (rel_path, dz, start)
            else:
                assert radius - 1e-9 <= sd <= radius + dz + 1e-9, (rel_path, dz, start)
            assert realization._surface_normal_at(pt, [ramp], radius) != (0.0, 0.0, 1.0)

    # Negative-pitch axis="y" ramp exercises the fourth orientation of vertical_snap_dz.
    neg_y = {
        "name": "neg-y-ramp",
        "role": "ramp",
        "type": "box",
        "centre": [0.0, 0.0, 0.5],
        "size": [1.6, 1.0, 0.08],
        "axis": "y",
        "pitch_deg": -7.125016348901798,
    }
    neg_y_prim = realization.geometry_primitives([neg_y])[0]
    neg_y_low, neg_y_high = _low_high_top_corners(neg_y)
    neg_y_low_pt = [neg_y_low[0], neg_y_low[1], neg_y_low[2] - 0.0005]
    neg_y_high_pt = [neg_y_high[0], neg_y_high[1], neg_y_high[2] + 0.0005]
    neg_y_low_start = realization.probe_start(
        {
            "geometry": [neg_y],
            "places": [{"name": "p", "type": "pose", "position": neg_y_low_pt}],
        },
        ext,
        start="p",
    )
    assert realization.point_box_signed_distance(
        tuple(neg_y_low_start), neg_y_prim
    ) == pytest.approx(radius, abs=1e-9)
    neg_y_high_start = realization.probe_start(
        {
            "geometry": [neg_y],
            "places": [{"name": "p", "type": "pose", "position": neg_y_high_pt}],
        },
        ext,
        start="p",
    )
    neg_y_high_sd = realization.point_box_signed_distance(
        tuple(neg_y_high_start), neg_y_prim
    )
    assert radius - 1e-9 <= neg_y_high_sd <= radius + 0.0005 + 1e-9
    assert realization._surface_normal_at(neg_y_high_pt, [neg_y], radius) != (
        0.0,
        0.0,
        1.0,
    )

    # Steep 45-degree ramp: even a 10 um downward rounding at the low corner must snap.
    steep = {
        "name": "steep-45",
        "role": "ramp",
        "type": "box",
        "centre": [0.0, 0.0, 1.0],
        "size": [2.0, 1.0, 0.05],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    steep_prim = realization.geometry_primitives([steep])[0]
    low_45, high_45 = _low_high_top_corners(steep)
    low_pt = [low_45[0], low_45[1], low_45[2] - 1e-5]
    high_pt = [high_45[0], high_45[1], high_45[2] + 5e-4]
    low_start = realization.probe_start(
        {
            "geometry": [steep],
            "places": [{"name": "p", "type": "pose", "position": low_pt}],
        },
        ext,
        start="p",
    )
    assert realization.point_box_signed_distance(
        tuple(low_start), steep_prim
    ) == pytest.approx(radius, abs=1e-9)
    high_start = realization.probe_start(
        {
            "geometry": [steep],
            "places": [{"name": "p", "type": "pose", "position": high_pt}],
        },
        ext,
        start="p",
    )
    high_sd = realization.point_box_signed_distance(tuple(high_start), steep_prim)
    assert radius - 1e-9 <= high_sd <= radius + 5e-4 + 1e-9

    # Genuine overhangs (both outside and inside the 1 mm band) stay +z.
    for overhang in (
        [low_45[0] - 0.002, low_45[1], low_45[2]],
        [low_45[0] - 0.0005, low_45[1], low_45[2] - 0.0005],
        [low_45[0] - 0.0002, low_45[1], low_45[2]],
    ):
        assert realization._surface_normal_at(overhang, [steep], radius) == (
            0.0,
            0.0,
            1.0,
        )

    # Wall visual colour is translucent (alpha=0.45) for MuJoCo screencast parity,
    # and hallway-open 0.1.0 / 0.2.0 remain byte-identical.
    assert realization.ROLE_COLOURS["wall"].endswith(" 0.45")
    legacy_root = Path(__file__).parent / "fixtures" / "worlds" / "hallway-open"
    sdfs = []
    for ver in ("0.1.0", "0.2.0"):
        raw = (legacy_root / ver / "world.json").read_bytes()
        sdf = realization.translate(
            json.loads(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
            world_id="hallway-open",
            content_version=ver,
        )
        assert "<diffuse>0.45 0.50 0.58 0.45</diffuse>" in sdf
        assert "<ambient>0.45 0.50 0.58 0.45</ambient>" in sdf
        sdfs.append(sdf)
    assert sdfs[0] == sdfs[1]


def test_huge_len_subclasses_do_not_raise_overflow_error():
    class _HugeLenList(list):
        def __len__(self):
            return 10**400

    class _HugeLenSet(set):
        def __len__(self):
            return 10**400

    bad_vec = _HugeLenList([0.0, 0.0, 0.0])
    bad_samples = _HugeLenList([{"x": 0.0, "y": 0.0, "z": 0.0}])
    bad_skip = _HugeLenSet(["floor"])
    box = {"centre": [0.0, 0.0, 0.0], "size": [1.0, 1.0, 1.0]}

    assert realization._safe_vec(bad_vec, 3) is None
    assert realization._safe_raw_and_float_vec(bad_vec, 3) is None
    assert math.isnan(realization.point_box_signed_distance(bad_vec, box))
    assert math.isnan(realization.segment_box_distance(bad_vec, [0.0, 0.0, 0.0], box))
    assert realization.ray_box_distance(bad_vec, [1.0, 0.0, 0.0], box) is None

    assert (
        realization.boxes_reached(
            [{"x": 0.0, "y": 0.0, "z": 0.0}],
            {"b": {"min": bad_vec, "max": [1.0, 1.0, 1.0]}},
            0.1,
            0.0,
        )
        == []
    )
    assert realization.boxes_reached(
        bad_samples,
        {"b": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}},
        0.1,
        0.0,
    ) == ["b"]
    assert (
        realization.boxes_reached(
            [{"x": 0.0, "y": 0.0, "z": 0.0}],
            {"floor": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}},
            0.1,
            0.0,
            skip=bad_skip,
        )
        == []
    )

    world_path = (
        Path(__file__).parent
        / "fixtures"
        / "worlds-0.4"
        / "released"
        / "ramp-ada"
        / "0.1.0"
        / "world.json"
    )
    raw = world_path.read_bytes()
    doc = json.loads(raw)
    ext = realization.accept(
        doc,
        sha256=hashlib.sha256(raw).hexdigest(),
        world_id=doc["id"],
        content_version=doc["content_version"],
    )
    with pytest.raises(ValueError, match="probe must be a sequence"):
        realization.to_sdf(doc, ext, probe=bad_vec)


def test_pitched_ramp_exact_1mm_corner_boundary_and_interval_collapse():
    ext = {"probe": {"radius": 0.1}}
    radius = 0.1

    def _low_high_top_corners(ramp: dict) -> tuple[list[float], list[float]]:
        length, _width, thickness = ramp["size"]
        cx, cy, cz = ramp["centre"]
        theta = math.radians(ramp["pitch_deg"])
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        pts = []
        for u in (-0.5 * length, 0.5 * length):
            along = u * cos_t - 0.5 * thickness * sin_t
            z = cz + u * sin_t + 0.5 * thickness * cos_t
            if ramp["axis"] == "x":
                pts.append([cx + along, cy, z])
            else:
                pts.append([cx, cy + along, z])
        return min(pts, key=lambda p: p[2]), max(pts, key=lambda p: p[2])

    fixtures = Path(__file__).parent / "fixtures" / "worlds-0.4"
    for rel_path in (
        "released/ramp-ada/0.1.0/world.json",
        "released/ramp-industrial/0.1.0/world.json",
        "pitched-ramp.json",
        "ramp-decline.json",
    ):
        doc = json.loads((fixtures / rel_path).read_text(encoding="utf-8"))
        ramp = next(g for g in doc["geometry"] if realization.is_pitched_ramp(g))
        prim = realization.geometry_primitives([ramp])[0]
        low_corner, high_corner = _low_high_top_corners(ramp)
        for corner, dz in ((low_corner, -1e-3), (high_corner, 1e-3)):
            pt = [corner[0], corner[1], corner[2] + dz]
            world = {
                "geometry": [ramp],
                "places": [{"name": "p", "type": "pose", "position": pt}],
            }
            start = realization.probe_start(world, ext, start="p")
            sd = realization.point_box_signed_distance(tuple(start), prim)
            if dz < 0.0:
                assert sd == pytest.approx(radius, abs=1e-9), (rel_path, dz, start)
            else:
                assert radius - 1e-9 <= sd <= radius + dz + 1e-9, (rel_path, dz, start)
            assert realization._surface_normal_at(pt, [ramp], radius) != (0.0, 0.0, 1.0)
        for corner, dz in ((low_corner, -1.001e-3), (high_corner, 1.001e-3)):
            pt = [corner[0], corner[1], corner[2] + dz]
            assert realization._surface_normal_at(pt, [ramp], radius) == (
                0.0,
                0.0,
                1.0,
            )

    vals, problem = realization._snapshot_interval([2**53, 2**53 + 1], "region 'r' x")
    assert vals is None
    assert problem == "region 'r' x collapses in floating point"
    vals_eq, problem_eq = realization._snapshot_interval([1.0, 1.0], "region 'r' x")
    assert vals_eq is None
    assert problem_eq == "region 'r' x must be strictly increasing"


def test_exposed_high_end_cap_exact_int_corners_and_span_overflow():
    import math

    ext = realization.DEFAULT_REALIZATION_SETTINGS
    radius = float(ext["probe"]["radius"])
    fixtures = Path(__file__).parent / "fixtures" / "worlds-0.4"
    for rel_path in (
        "released/ramp-ada/0.1.0/world.json",
        "released/ramp-industrial/0.1.0/world.json",
        "pitched-ramp.json",
        "ramp-decline.json",
    ):
        doc = json.loads((fixtures / rel_path).read_text(encoding="utf-8"))
        ramp = next(g for g in doc["geometry"] if realization.is_pitched_ramp(g))
        prim = realization.geometry_primitives([ramp])[0]
        axis_idx = realization._axis_index(ramp)
        length, _, thickness = (float(v) for v in ramp["size"])
        theta = math.radians(float(ramp["pitch_deg"]))
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        sign = 1.0 if sin_t >= 0.0 else -1.0
        high_top_along = sign * 0.5 * length * cos_t - 0.5 * thickness * sin_t
        high_z = (
            float(ramp["centre"][2])
            + 0.5 * length * abs(sin_t)
            + 0.5 * thickness * cos_t
        )
        mid_along = high_top_along + sign * 0.5 * thickness * abs(sin_t)
        pt = [float(ramp["centre"][0]), float(ramp["centre"][1]), high_z - 0.0005]
        pt[axis_idx] = float(ramp["centre"][axis_idx]) + mid_along
        world = {
            "geometry": [ramp],
            "places": [{"name": "p", "type": "pose", "position": pt}],
        }
        start = realization.probe_start(world, ext, start="p")
        assert start[2] == pytest.approx(high_z + radius, abs=1e-9), rel_path
        assert (
            realization.point_box_signed_distance(tuple(start), prim) >= radius - 1e-9
        ), rel_path
        assert realization._surface_normal_at(pt, [ramp], radius) == (0.0, 0.0, 1.0)

        above_pt = [pt[0], pt[1], high_z + 0.0005]
        above_start = realization.probe_start(
            {
                "geometry": [ramp],
                "places": [{"name": "p", "type": "pose", "position": above_pt}],
            },
            ext,
            start="p",
        )
        assert above_start[2] == pytest.approx(high_z + 0.0005 + radius, abs=1e-9)

        beyond_pt = list(pt)
        beyond_pt[axis_idx] = float(ramp["centre"][axis_idx]) + (
            high_top_along + sign * (thickness * abs(sin_t) + 1e-4)
        )
        beyond_start = realization.probe_start(
            {
                "geometry": [ramp],
                "places": [{"name": "p", "type": "pose", "position": beyond_pt}],
            },
            ext,
            start="p",
        )
        assert beyond_start[2] == pytest.approx(beyond_pt[2] + radius, abs=1e-9)

        # Boundary cases: exact high_z (dz_high == 0.0) and outer cap edge (gap == thickness * abs(sin_t)).
        edge_pt = [pt[0], pt[1], high_z]
        edge_pt[axis_idx] = float(ramp["centre"][axis_idx]) + (
            high_top_along + sign * thickness * abs(sin_t)
        )
        edge_start = realization.probe_start(
            {
                "geometry": [ramp],
                "places": [{"name": "p", "type": "pose", "position": edge_pt}],
            },
            ext,
            start="p",
        )
        assert edge_start[2] == pytest.approx(high_z + radius, abs=1e-9), rel_path
        assert (
            realization.point_box_signed_distance(tuple(edge_start), prim)
            >= radius - 1e-9
        ), rel_path

    # Dead zone where in_local_face is True (perpendicular projection hits hx) yet dist > 1e-3.
    steep_45 = {
        "name": "s45",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.5],
        "size": [1.0, 1.0, 0.1],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    for ramp_obj, gap, dz_high in (
        (
            next(
                g
                for g in json.loads(
                    (fixtures / "released/ramp-industrial/0.1.0/world.json").read_text(
                        encoding="utf-8"
                    )
                )["geometry"]
                if realization.is_pitched_ramp(g)
            ),
            8.0e-5,
            0.000999,
        ),
        (
            next(
                g
                for g in json.loads(
                    (fixtures / "ramp-decline.json").read_text(encoding="utf-8")
                )["geometry"]
                if realization.is_pitched_ramp(g)
            ),
            8.0e-5,
            0.000999,
        ),
        (steep_45, 5.0e-4, 0.001),
    ):
        prim = realization.geometry_primitives([ramp_obj])[0]
        axis_idx = realization._axis_index(ramp_obj)
        length, _, thickness = (float(v) for v in ramp_obj["size"])
        theta = math.radians(float(ramp_obj["pitch_deg"]))
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        sign = 1.0 if sin_t >= 0.0 else -1.0
        high_top_along = sign * 0.5 * length * cos_t - 0.5 * thickness * sin_t
        high_z = (
            float(ramp_obj["centre"][2])
            + 0.5 * length * abs(sin_t)
            + 0.5 * thickness * cos_t
        )
        dz_pt = [
            float(ramp_obj["centre"][0]),
            float(ramp_obj["centre"][1]),
            high_z - dz_high,
        ]
        dz_pt[axis_idx] = float(ramp_obj["centre"][axis_idx]) + (
            high_top_along + sign * gap
        )
        dz_start = realization.probe_start(
            {
                "geometry": [ramp_obj],
                "places": [{"name": "p", "type": "pose", "position": dz_pt}],
            },
            ext,
            start="p",
        )
        assert dz_start[2] == pytest.approx(high_z + radius, abs=1e-9), (
            ramp_obj["name"],
            gap,
            dz_high,
        )
        assert (
            realization.point_box_signed_distance(tuple(dz_start), prim)
            >= radius - 1e-9
        ), (ramp_obj["name"], gap, dz_high)

    # Non-exact numeric types in the exact-rational fallback must not raise AssertionError.
    from decimal import Decimal
    from fractions import Fraction

    class _SubInt(int):
        pass

    class _SubFloat(float):
        pass

    for geom_override in (
        {"centre": [_SubInt(2**53 + 1), 0, 2], "size": [2, 1, 1]},
        {"centre": [_SubFloat(1e7), 0, 2], "size": [2, 1, 1]},
        {"centre": [1e7, 0, 2], "size": [Decimal("1e7"), 1, 1]},
        {"centre": [1e7, 0, 2], "size": [Fraction(10**7, 1), 1, 1]},
        {"centre": [1e7, 0, 2], "size": [True, 1, 1]},
    ):
        g = {
            "name": "nonexact",
            "type": "box",
            "role": "ramp",
            "axis": "x",
            "pitch_deg": 10.0,
            **geom_override,
        }
        assert len(realization.pitched_ramp_corners(g)) == 8

    big_ramp = {
        "name": "pi",
        "type": "box",
        "role": "ramp",
        "centre": [2**53 + 1, 0, 2],
        "size": [2, 1, 1],
        "axis": "x",
        "pitch_deg": 10.0,
    }
    _, _, quat = realization.pitched_ramp_box(big_ramp)
    exact = realization._pitched_ramp_corners_exact([2, 1, 1], quat, (2**53 + 1, 0, 2))
    assert exact is not None
    expected = [
        (
            realization._fraction_to_float(c[0]),
            realization._fraction_to_float(c[1]),
            realization._fraction_to_float(c[2]),
        )
        for c in exact
    ]
    assert realization.pitched_ramp_corners(big_ramp) == expected

    big_size_ramp = {
        "name": "ps",
        "type": "box",
        "role": "ramp",
        "centre": [0, 0, 2],
        "size": [2**53 + 1, 1, 1],
        "axis": "y",
        "pitch_deg": 10.0,
    }
    _, _, quat_s = realization.pitched_ramp_box(big_size_ramp)
    exact_s = realization._pitched_ramp_corners_exact(
        [1, 2**53 + 1, 1], quat_s, (0, 0, 2)
    )
    assert exact_s is not None
    assert realization.pitched_ramp_corners(big_size_ramp) == [
        (
            realization._fraction_to_float(c[0]),
            realization._fraction_to_float(c[1]),
            realization._fraction_to_float(c[2]),
        )
        for c in exact_s
    ]

    for axis in ("x", "y"):
        overflow_ramp = {
            "name": f"px30-{axis}",
            "type": "box",
            "role": "ramp",
            "centre": [0.0, 0.0, 0.85e308],
            "size": [1.6e308, 1.0, 1.0e308],
            "axis": axis,
            "pitch_deg": 30.0,
        }
        clean, problem = realization._validate_world_04_geometry(
            overflow_ramp, 1.79e308
        )
        assert clean is None
        assert problem == (
            f"geometry 'px30-{axis}' (ramp) bounds on {axis} overflow finite floats"
        )


def test_exposed_high_end_cap_above_does_not_suppress_second_ramp():
    radius = 0.1
    r1 = {
        "name": "r1",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.45],
        "size": [1.0, 1.0, 0.1],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    c1 = math.cos(math.radians(45.0))
    s1 = math.sin(math.radians(45.0))
    high_top_along = 0.5 * c1 - 0.05 * s1
    high_z = 0.45 + 0.5 * s1 + 0.05 * c1
    ext = {"probe": {"radius": radius}}

    for dz_above in (0.0002, 5e-7):
        pt = [high_top_along + 0.04, 0.0, high_z + dz_above]
        t2 = 0.002
        shift = 0.03
        embed = 0.0005 if dz_above > 1e-6 else 0.0
        r2 = {
            "name": "r2",
            "type": "box",
            "role": "ramp",
            "centre": [
                pt[0] + (t2 / 2 - embed) * c1 + shift * c1,
                0.0,
                pt[2] - (t2 / 2 - embed) * c1 + shift * s1,
            ],
            "size": [0.1, 0.5, t2],
            "axis": "x",
            "pitch_deg": 45.0,
        }
        prim2 = realization.geometry_primitives([r2])[0]
        for order in ([r1, r2], [r2, r1]):
            start = realization.probe_start(
                {
                    "geometry": order,
                    "places": [{"name": "p", "type": "pose", "position": pt}],
                },
                ext,
                start="p",
            )
            sd = realization.point_box_signed_distance(tuple(start), prim2)
            assert sd == pytest.approx(radius, abs=1e-6)
        # Single-ramp case still stays unprojected with +z normal.
        single = realization.probe_start(
            {
                "geometry": [r1],
                "places": [{"name": "p", "type": "pose", "position": pt}],
            },
            ext,
            start="p",
        )
        assert single == pytest.approx([pt[0], pt[1], pt[2] + radius], abs=1e-9)


def test_exposed_high_end_cap_outer_boundary_rounding_and_tiny_pitch_tolerance():
    radius = 0.1
    ext = {"probe": {"radius": radius}}
    fixtures_root = Path(__file__).parent / "fixtures" / "worlds-0.4" / "released"
    for rel_path in (
        fixtures_root / "ramp-ada" / "0.1.0" / "world.json",
        fixtures_root / "ramp-industrial" / "0.1.0" / "world.json",
    ):
        world = json.loads(rel_path.read_text(encoding="utf-8"))
        ramp = next(g for g in world["geometry"] if realization.is_pitched_ramp(g))
        axis_idx = realization._axis_index(ramp)
        length, _width, thickness = (float(v) for v in ramp["size"])
        theta = math.radians(float(ramp["pitch_deg"]))
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        sign = 1.0 if sin_t >= 0.0 else -1.0
        high_top_along = sign * 0.5 * length * cos_t - 0.5 * thickness * sin_t
        high_z = (
            float(ramp["centre"][2])
            + 0.5 * length * abs(sin_t)
            + 0.5 * thickness * cos_t
        )
        pt = [float(ramp["centre"][0]), float(ramp["centre"][1]), high_z - 0.0005]
        pt[axis_idx] = float(ramp["centre"][axis_idx]) + (
            high_top_along + sign * (thickness * abs(sin_t) + 1e-6)
        )
        start = realization.probe_start(
            {
                "geometry": [ramp],
                "places": [{"name": "p", "type": "pose", "position": pt}],
            },
            ext,
            start="p",
        )
        assert start[2] == pytest.approx(high_z + radius, abs=1e-9), rel_path

    tiny_ramp = {
        "name": "tiny",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.5],
        "size": [1.0, 1.0, 0.1],
        "axis": "x",
        "pitch_deg": 1e-4,
    }
    theta = math.radians(1e-4)
    hx, hz = 0.5, 0.05
    local_size, _, quat = realization.pitched_ramp_box(tiny_ramp)
    assert local_size[0] == 1.0
    rel_edge = (-hx - 1e-6 - 1e-9, 0.0, hz - (1e-3 + 5e-13))
    world_off = realization._quat_rotate(quat, rel_edge)
    pt = [
        tiny_ramp["centre"][0] + world_off[0],
        tiny_ramp["centre"][1] + world_off[1],
        tiny_ramp["centre"][2] + world_off[2],
    ]
    snapped, normal = realization._surface_pose_and_normal_at(pt, [tiny_ramp], radius)
    assert snapped[2] > pt[2] + 1e-3
    assert normal[0] < 0.0
    assert normal[2] == pytest.approx(math.cos(theta), abs=1e-9)


def test_robot_worker_main_validates_argv_meta_regular_file_and_geometry(
    tmp_path, monkeypatch
):
    from livingproof_sim_gazebo import _robot_worker as rw

    monkeypatch.setattr(sys, "argv", ["_robot_worker"])
    with pytest.raises(SystemExit, match="usage: _robot_worker"):
        rw.main()

    sdf = tmp_path / "world.sdf"
    sdf.write_text("<sdf/>", encoding="utf-8")
    real_meta = tmp_path / "real.json"
    real_meta.write_text("{}", encoding="utf-8")
    link_meta = tmp_path / "link.json"
    link_meta.symlink_to(real_meta)
    monkeypatch.setattr(sys, "argv", ["_robot_worker", str(sdf), str(link_meta)])
    with pytest.raises((OSError, ValueError), match="symbolic links|symlink|regular"):
        rw.main()

    for bad_meta, match in (
        ({"geometry": "bad"}, "geometry must be a list of objects"),
        ({"geometry": [123]}, "geometry must be a list of objects"),
        (
            {"geometry": [{"name": "r", "type": "steps", "steps": 1}]},
            "steps must be an integer",
        ),
        (
            {"geometry": [{"name": "r", "type": "steps", "steps": 1025}]},
            "steps must be an integer",
        ),
    ):
        meta_path = tmp_path / "meta.json"
        meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["_robot_worker", str(sdf), str(meta_path)])
        with pytest.raises(ValueError, match=match):
            rw.main()


def test_surface_pose_thin_ramp_endcap_guard_and_zero_gap():
    ramp = {
        "name": "thin",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 1.0],
        "size": [2.0, 1.0, 0.001],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    theta = math.radians(45.0)
    high_top_x = math.cos(theta) - 0.0005 * math.sin(theta)
    high_z = 1.0 + math.sin(theta) + 0.0005 * math.cos(theta)

    # Strictly below the bottom face in open air: must not snap upward.
    below_pt = [high_top_x + 0.0007, 0.0, high_z - 0.0009]
    below_snapped, below_normal = realization._surface_pose_and_normal_at(
        below_pt, [ramp], 0.1
    )
    assert below_snapped == below_pt
    assert below_normal == (0.0, 0.0, 1.0)

    # At gap == 0.0 and inside the ramp (rel[2] >= -hz): snaps up to high_z,
    # matching an interior point just past gap == 0.0.
    zero_gap_pt = [high_top_x, 0.0, high_z - 0.0009]
    near_gap_pt = [high_top_x + 1e-9, 0.0, high_z - 0.0009]
    zero_snapped, zero_normal = realization._surface_pose_and_normal_at(
        zero_gap_pt, [ramp], 0.1
    )
    near_snapped, near_normal = realization._surface_pose_and_normal_at(
        near_gap_pt, [ramp], 0.1
    )
    assert zero_snapped == pytest.approx([high_top_x, 0.0, high_z], abs=1e-12)
    assert near_snapped == pytest.approx([high_top_x + 1e-9, 0.0, high_z], abs=1e-12)
    assert zero_normal == (0.0, 0.0, 1.0)
    assert near_normal == (0.0, 0.0, 1.0)

    # Non-zero centre, y-axis, and negative pitch: float rounding can yield
    # slightly negative gap (~-6.7e-16 m) at the high top corner.
    for axis, pitch_deg, centre in (
        ("x", 45.0, [10.0, 20.0, 5.0]),
        ("y", -45.0, [3.0, 10.0, 5.0]),
    ):
        r = {
            "name": "thin-offset",
            "type": "box",
            "role": "ramp",
            "centre": centre,
            "size": [2.0, 1.0, 0.001],
            "axis": axis,
            "pitch_deg": pitch_deg,
        }
        t = math.radians(pitch_deg)
        sign = 1.0 if math.sin(t) >= 0.0 else -1.0
        idx = 0 if axis == "x" else 1
        high_along = sign * math.cos(t) - 0.0005 * math.sin(t)
        hz_world = centre[2] + abs(math.sin(t)) + 0.0005 * math.cos(t)
        pt = list(centre)
        pt[idx] += high_along
        pt[2] = hz_world - 0.0009
        snapped, normal = realization._surface_pose_and_normal_at(pt, [r], 0.1)
        expected = list(pt)
        expected[2] = hz_world
        assert snapped == pytest.approx(expected, abs=1e-12)
        assert normal == (0.0, 0.0, 1.0)


def test_high_end_cap_scaled_gap_tol_at_large_offset():
    import math

    for axis, pitch_deg, centre in (
        ("x", 45.0, [50000.0, 0.0, 5000.0]),
        ("x", 45.0, [1000000.0, 0.0, 5000.0]),
        ("y", -45.0, [0.0, -50000.0, 5000.0]),
    ):
        r = {
            "name": "thin-far",
            "type": "box",
            "role": "ramp",
            "centre": centre,
            "size": [2.0, 1.0, 0.001],
            "axis": axis,
            "pitch_deg": pitch_deg,
        }
        t = math.radians(pitch_deg)
        sign = 1.0 if math.sin(t) >= 0.0 else -1.0
        idx = 0 if axis == "x" else 1
        high_along = sign * math.cos(t) - 0.0005 * math.sin(t)
        hz_world = centre[2] + abs(math.sin(t)) + 0.0005 * math.cos(t)
        pt = list(centre)
        pt[idx] += high_along
        pt[2] = hz_world - 0.0009
        snapped, normal = realization._surface_pose_and_normal_at(pt, [r], 0.1)
        expected = list(pt)
        expected[2] = hz_world
        assert snapped == pytest.approx(expected, abs=1e-9), (axis, pitch_deg, centre)
        assert normal == (0.0, 0.0, 1.0)

    # Near the origin, gap = -1e-9 remains outside gap_tol (= 1e-12) and unprojected.
    near_origin = {
        "name": "thin-origin",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 1.0],
        "size": [2.0, 1.0, 0.001],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    t = math.radians(45.0)
    high_x = math.cos(t) - 0.0005 * math.sin(t)
    hz_origin = 1.0 + math.sin(t) + 0.0005 * math.cos(t)
    pt_neg = [high_x - 1e-9, 0.0, hz_origin - 0.0009]
    snapped_neg, normal_neg = realization._surface_pose_and_normal_at(
        pt_neg, [near_origin], 0.1
    )
    assert snapped_neg == pytest.approx(pt_neg, abs=1e-12)
    assert normal_neg == (0.0, 0.0, 1.0)

    # At large offsets, a gap strictly outside -gap_tol remains unprojected.
    for cx in (50000.0, 1000000.0):
        far_ramp = {
            **near_origin,
            "name": "thin-far-neg",
            "centre": [cx, 0.0, 5000.0],
        }
        high_top_x = cx + high_x
        hz_far = 5000.0 + math.sin(t) + 0.0005 * math.cos(t)
        gap_tol = max(
            1e-12,
            8.0 * sys.float_info.epsilon * max(1.0, abs(cx), abs(high_top_x)),
        )
        pt_far_neg = [high_top_x - 10.0 * gap_tol, 0.0, hz_far - 0.0009]
        snapped_far_neg, normal_far_neg = realization._surface_pose_and_normal_at(
            pt_far_neg, [far_ramp], 0.1
        )
        assert snapped_far_neg == pytest.approx(pt_far_neg, abs=1e-12), cx
        assert normal_far_neg == (0.0, 0.0, 1.0)


def test_validation_single_read_and_lying_dict_subclasses():
    base_world = {
        "id": "valid-world",
        "content_version": "0.1.0",
        "format": "livingproof-world/0.4",
        "units": "m",
        "dimensions": {"wall_height": 2.0, "clear_width": 2.0},
        "geometry": [
            {
                "name": "floor",
                "type": "box",
                "role": "floor",
                "centre": [0.0, 0.0, -0.05],
                "size": [4.0, 4.0, 0.1],
            }
        ],
        "places": [
            {
                "name": "s1",
                "type": "segment",
                "points": [[-1.0, -0.5, 0.0], [-1.0, 0.5, 0.0]],
                "reference": [-1.0, 0.0, 0.0],
            },
            {
                "name": "s2",
                "type": "segment",
                "points": [[1.0, -0.5, 0.0], [1.0, 0.5, 0.0]],
                "reference": [1.0, 0.0, 0.0],
            },
            {"name": "p1", "type": "pose", "position": [0.0, 0.0, 0.0], "yaw_deg": 0.0},
            {
                "name": "r1",
                "type": "polyline",
                "points": [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            },
        ],
        "boundaries": {
            "vertices": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            "edges": [
                {"name": "e0", "kind": "wall"},
                {"name": "e1", "kind": "wall"},
                {"name": "e2", "kind": "floor-edge"},
            ],
        },
        "traversals": [
            {"name": "t1", "from": "s1", "start": "p1", "route": "r1", "finish": "s2"}
        ],
    }
    ext = {
        **copy.deepcopy(realization.DEFAULT_REALIZATION_SETTINGS),
        "world_id": "valid-world",
        "world_version": "0.1.0",
        "world_format": "livingproof-world/0.4",
    }

    class _FlipDict(dict):
        def __init__(self, data, flips):
            super().__init__(data)
            self._flips = {k: list(v) for k, v in flips.items()}

        def __getitem__(self, key):
            if self._flips.get(key):
                return self._flips[key].pop(0)
            return super().__getitem__(key)

    class _LyingDict(dict):
        def __init__(self, data, drop_key):
            super().__init__(data)
            self._drop_key = drop_key

        def __contains__(self, key):
            return key == self._drop_key or super().__contains__(key)

        def __getitem__(self, key):
            if key == self._drop_key:
                raise KeyError(key)
            return super().__getitem__(key)

    # Multi-read TOCTOU bypasses in _boundaries_problem.
    bad_kind = copy.deepcopy(base_world)
    bad_kind["boundaries"]["edges"][0] = _FlipDict(
        {"name": "e0", "kind": "wall"}, {"kind": ["invalid-kind", "wall"]}
    )
    with pytest.raises(realization.Unsupported, match="kind must be one of"):
        realization.supported(bad_kind, ext)

    dup_name = copy.deepcopy(base_world)
    dup_name["boundaries"]["edges"][1] = _FlipDict(
        {"name": "e1", "kind": "wall"}, {"name": ["e0", "e0", "other", "e0"]}
    )
    with pytest.raises(realization.Unsupported, match="duplicated"):
        realization.supported(dup_name, ext)

    # Multi-read TOCTOU bypass in _traversals_problem ('from' vs 'finish').
    same_endpoints = copy.deepcopy(base_world)
    same_endpoints["traversals"][0] = _FlipDict(
        same_endpoints["traversals"][0], {"from": ["s2", "s1"]}
    )
    with pytest.raises(realization.Unsupported, match="must be distinct"):
        realization.supported(same_endpoints, ext)

    # Lying dict subclasses raising KeyError on __getitem__ never leak KeyError.
    lying_boundaries = _LyingDict(base_world, "boundaries")
    lying_boundaries.pop("boundaries", None)
    realization.supported(lying_boundaries, ext)

    lying_dim = copy.deepcopy(base_world)
    lying_dim["dimensions"] = _LyingDict({"wall_height": 2.0}, "clear_width")
    realization.supported(lying_dim, ext)

    lying_ext_note = _LyingDict(ext, "note")
    realization.supported(base_world, lying_ext_note)

    lying_ext_path = _LyingDict(ext, "_path")
    realization.supported(base_world, lying_ext_path)

    lying_edge = copy.deepcopy(base_world)
    lying_edge["boundaries"]["edges"][0] = _LyingDict(
        {"name": "e0", "kind": "wall"}, "name"
    )
    with pytest.raises(realization.Unsupported, match="exactly name and kind"):
        realization.supported(lying_edge, ext)

    lying_trav = copy.deepcopy(base_world)
    lying_trav["traversals"][0] = _LyingDict(lying_trav["traversals"][0], "name")
    with pytest.raises(realization.Unsupported, match="must have exactly"):
        realization.supported(lying_trav, ext)

    # Lying dict subclasses missing id or content_version cannot bypass presence checks.
    lying_id = _LyingDict(base_world, "id")
    lying_id.pop("id", None)
    with pytest.raises(
        realization.Unsupported, match="id and content_version must be non-empty"
    ):
        realization.supported(lying_id, {**ext, "world_id": "?"})

    lying_ver = _LyingDict(base_world, "content_version")
    lying_ver.pop("content_version", None)
    with pytest.raises(
        realization.Unsupported, match="id and content_version must be non-empty"
    ):
        realization.supported(lying_ver, {**ext, "world_version": "?"})

    class _HideContainsDict(dict):
        def __init__(self, data, hidden_key):
            super().__init__(data)
            self._hidden_key = hidden_key

        def __contains__(self, key):
            return False if key == self._hidden_key else super().__contains__(key)

    world_01_trav = _HideContainsDict(
        {
            "id": "w01",
            "content_version": "0.1.0",
            "format": "livingproof-world/0.1",
            "units": "m",
            "geometry": [
                {
                    "name": "floor",
                    "type": "box",
                    "role": "floor",
                    "centre": [0.0, 0.0, -0.05],
                    "size": [4.0, 4.0, 0.1],
                }
            ],
            "places": [],
            "traversals": [],
        },
        "traversals",
    )
    ext_01 = {
        **copy.deepcopy(realization.DEFAULT_REALIZATION_SETTINGS),
        "world_id": "w01",
        "world_version": "0.1.0",
        "world_format": "livingproof-world/0.1",
    }
    with pytest.raises(realization.Unsupported, match="traversals in world format"):
        realization.supported(world_01_trav, ext_01)


def test_units_single_read_iter_bypass_and_symmetric_end_cap_upper_bound():
    base_world = {
        "id": "valid-world",
        "content_version": "0.1.0",
        "format": "livingproof-world/0.4",
        "units": "m",
        "dimensions": {"wall_height": 2.0, "clear_width": 2.0},
        "geometry": [
            {
                "name": "floor",
                "type": "box",
                "role": "floor",
                "centre": [0.0, 0.0, -0.05],
                "size": [4.0, 4.0, 0.1],
            }
        ],
        "places": [
            {
                "name": "s1",
                "type": "segment",
                "points": [[-1.0, -0.5, 0.0], [-1.0, 0.5, 0.0]],
                "reference": [-1.0, 0.0, 0.0],
            },
            {
                "name": "s2",
                "type": "segment",
                "points": [[1.0, -0.5, 0.0], [1.0, 0.5, 0.0]],
                "reference": [1.0, 0.0, 0.0],
            },
            {"name": "p1", "type": "pose", "position": [0.0, 0.0, 0.0], "yaw_deg": 0.0},
            {
                "name": "r1",
                "type": "polyline",
                "points": [[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            },
        ],
        "boundaries": {
            "vertices": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            "edges": [
                {"name": "e0", "kind": "wall"},
                {"name": "e1", "kind": "wall"},
                {"name": "e2", "kind": "floor-edge"},
            ],
        },
        "traversals": [
            {"name": "t1", "from": "s1", "start": "p1", "route": "r1", "finish": "s2"}
        ],
    }
    ext = {
        **copy.deepcopy(realization.DEFAULT_REALIZATION_SETTINGS),
        "world_id": "valid-world",
        "world_version": "0.1.0",
        "world_format": "livingproof-world/0.4",
    }

    # 1. Raw dict storage is authoritative: lying .get() cannot spoof or hide units.
    class _FlipGetDict(dict):
        def __init__(self, data, flips):
            super().__init__(data)
            self._flips = {k: list(v) for k, v in flips.items()}

        def get(self, key, default=None):
            if self._flips.get(key):
                return self._flips[key].pop(0)
            return super().get(key, default)

    bad_units = _FlipGetDict(base_world, {"units": ["ft", "m"]})
    realization.supported(bad_units, ext)
    lie_units = _FlipGetDict({**base_world, "units": "ft"}, {"units": ["m", "m"]})
    with pytest.raises(realization.Unsupported, match="units 'ft'"):
        realization.supported(lie_units, ext)

    # 2. Duplicate/hidden __iter__/__len__ keys cannot bypass _boundaries_problem or _traversals_problem.
    class _DupIterDict(dict):
        def __init__(self, data, fake_keys):
            super().__init__(data)
            self._fake_keys = list(fake_keys)

        def __len__(self):
            return len(self._fake_keys)

        def __iter__(self):
            return iter(self._fake_keys)

    class _HideIterDict(dict):
        def __init__(self, data, hidden):
            super().__init__(data)
            self._hidden = hidden

        def __len__(self):
            return len(dict.keys(self)) - 1

        def __iter__(self):
            return (k for k in dict.__iter__(self) if k != self._hidden)

    dup_edge = copy.deepcopy(base_world)
    dup_edge["boundaries"]["edges"][0] = _DupIterDict(
        {"name": "e0", "kind": "wall", "evil": 123}, ["name", "name"]
    )
    with pytest.raises(realization.Unsupported, match="exactly name and kind"):
        realization.supported(dup_edge, ext)

    hide_edge = copy.deepcopy(base_world)
    hide_edge["boundaries"]["edges"][0] = _HideIterDict(
        {"name": "e0", "kind": "wall", "evil": 123}, "evil"
    )
    with pytest.raises(realization.Unsupported, match="exactly name and kind"):
        realization.supported(hide_edge, ext)

    dup_trav = copy.deepcopy(base_world)
    dup_trav["traversals"][0] = _DupIterDict(
        {**dup_trav["traversals"][0], "evil": 123}, ["name"] * 5
    )
    with pytest.raises(realization.Unsupported, match="must have exactly"):
        realization.supported(dup_trav, ext)

    hide_trav = copy.deepcopy(base_world)
    hide_trav["traversals"][0] = _HideIterDict(
        {**hide_trav["traversals"][0], "evil": 123}, "evil"
    )
    with pytest.raises(realization.Unsupported, match="must have exactly"):
        realization.supported(hide_trav, ext)

    # 3. Exposed high end-cap upper bound scales symmetrically with gap_tol at large offsets.
    t = math.radians(45.0)
    cx = 1e12
    far_ramp = {
        "name": "thin-far-outer",
        "type": "box",
        "role": "ramp",
        "centre": [cx, 0.0, 5.0],
        "size": [2.0, 1.0, 0.001],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    high_bottom_x = cx + math.cos(t) + 0.0005 * math.sin(t)
    hz = 5.0 + math.sin(t) + 0.0005 * math.cos(t)
    pt_outer = [high_bottom_x, 0.0, hz - 0.0005]
    snapped_outer, normal_outer = realization._surface_pose_and_normal_at(
        pt_outer, [far_ramp], 0.1
    )
    assert snapped_outer == pytest.approx([high_bottom_x, 0.0, hz], abs=1e-12)
    assert normal_outer == (0.0, 0.0, 1.0)


def test_first_unknown_key_checks_raw_dict_keys_and_direct_split_reads():
    class _HideIterDict(dict):
        def __init__(self, data, hidden):
            super().__init__(data)
            self._hidden = set(hidden)

        def __iter__(self):
            return (k for k in super().__iter__() if k not in self._hidden)

        def __len__(self):
            return sum(1 for _ in self)

    class _StrSub(str):
        pass

    assert (
        realization._first_unknown_key(
            _HideIterDict({"ok": 1, "secret": 2}, ["secret"]), {"ok"}
        )
        == "secret"
    )
    sub_key = _StrSub("ok")
    assert isinstance(
        realization._first_unknown_key(_HideIterDict({sub_key: 1}, [sub_key]), {"ok"}),
        _StrSub,
    )

    fixture_path = (
        Path(__file__).parent
        / "fixtures/worlds-0.4/released/hallway-open/0.3.0/world.json"
    )
    base_world = json.loads(fixture_path.read_text(encoding="utf-8"))
    ext = {
        "world_id": "hallway-open",
        "world_version": "0.3.0",
        "world_format": "livingproof-world/0.4",
        "physics": {"timestep_s": 0.002},
    }

    hidden_world = _HideIterDict({**base_world, "extra": 1}, ["extra"])
    with pytest.raises(realization.Unsupported, match="extra"):
        realization.supported(hidden_world, ext)

    hidden_dims = _HideIterDict({"wall_height": 2.0, "length": 4.0}, ["length"])
    with pytest.raises(realization.Unsupported, match="length"):
        realization.supported({**base_world, "dimensions": hidden_dims}, ext)

    hidden_sub_dim = _HideIterDict(
        {"wall_height": 2.0, _StrSub("clear_width"): 2.0}, [_StrSub("clear_width")]
    )
    with pytest.raises(realization.Unsupported, match="clear_width"):
        realization.supported({**base_world, "dimensions": hidden_sub_dim}, ext)

    hidden_geom = _HideIterDict({**base_world["geometry"][0], "bogus": 1}, ["bogus"])
    with pytest.raises(realization.Unsupported, match="bogus"):
        realization.supported({**base_world, "geometry": [hidden_geom]}, ext)

    hidden_place = _HideIterDict({**base_world["places"][0], "bogus": 1}, ["bogus"])
    with pytest.raises(realization.Unsupported, match="bogus"):
        realization.supported({**base_world, "places": [hidden_place]}, ext)

    hidden_ext = _HideIterDict({**ext, "extra_sec": {}}, ["extra_sec"])
    with pytest.raises(realization.Unsupported, match="extra_sec"):
        realization.supported(base_world, hidden_ext)

    hidden_phys = _HideIterDict({"timestep_s": 0.002, "extra": 1}, ["extra"])
    with pytest.raises(realization.Unsupported, match="extra"):
        realization.supported(base_world, {**ext, "physics": hidden_phys})

    class _MutHideDict(dict):
        def __iter__(self):
            self.pop("secret", None)
            return super().__iter__()

    assert (
        realization._first_unknown_key(_MutHideDict({"ok": 1, "secret": 2}), {"ok"})
        == "secret"
    )

    # _traversals_problem() direct calls read raw dict storage for place name and type.
    class _LyingPlace(dict):
        def get(self, key, default=None):
            if key == "name":
                return "s1"
            if key == "type":
                return "segment"
            return super().get(key, default)

    direct_world = {
        "places": [
            _LyingPlace({"name": "real", "type": "pose"}),
            _LyingPlace({"name": "s1", "type": "pose"}),
            {"name": "s2", "type": "pose"},
        ],
        "traversals": [
            {
                "name": "t1",
                "from": "s1",
                "start": "s1",
                "route": [],
                "finish": "s2",
            }
        ],
    }
    problem = realization._traversals_problem(direct_world)
    assert problem == "traversals[0].from place 's1' must have type 'segment'"
    # Overridden .get("name") cannot alias a missing place name either.
    direct_world_missing = {
        "places": [
            _LyingPlace({"name": "other", "type": "segment"}),
            {"name": "s2", "type": "pose"},
        ],
        "traversals": direct_world["traversals"],
    }
    assert (
        realization._traversals_problem(direct_world_missing)
        == "traversals[0].from names unknown place 's1'"
    )

    # _surface_pose_and_normal_at() reads point and centre once before _local_z_is_positive().
    class _FlipSeq:
        def __init__(self, first, second):
            self._first = first
            self._second = second
            self._calls = 0

        def __getitem__(self, idx):
            self._calls += 1
            return (self._first if self._calls <= 3 else self._second)[idx]

    ramp = {
        "name": "r",
        "type": "box",
        "role": "ramp",
        "centre": [0.0, 0.0, 0.0],
        "size": [2.0, 1.0, 0.001],
        "axis": "x",
        "pitch_deg": 45.0,
    }
    pt = [0.0, 0.0, 1e-13]
    expected_pos, expected_norm = realization._surface_pose_and_normal_at(
        pt, [ramp], 0.1
    )
    flip_pos, flip_norm = realization._surface_pose_and_normal_at(
        _FlipSeq(pt, [0.0, 0.0, -1.0]), [ramp], 0.1
    )
    assert flip_pos == expected_pos
    assert flip_norm == expected_norm

    ramp_flip_centre = {**ramp, "centre": _FlipSeq([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])}
    flip_c_pos, flip_c_norm = realization._surface_pose_and_normal_at(
        pt, [ramp_flip_centre], 0.1
    )
    assert flip_c_pos == expected_pos
    assert flip_c_norm == expected_norm


def test_dict_subclass_raw_reads():
    class _HideGetItem(dict):
        def __init__(self, data, hidden):
            super().__init__(data)
            self._hidden = set(hidden)

        def __getitem__(self, key):
            if key in self._hidden:
                raise KeyError(key)
            return super().__getitem__(key)

    class _LieGet(dict):
        def __init__(self, data, fake):
            super().__init__(data)
            self._fake = dict(fake)

        def get(self, key, default=None):
            return self._fake[key] if key in self._fake else super().get(key, default)

    w04 = {
        "id": "test-world",
        "content_version": "0.1.0",
        "format": "livingproof-world/0.4",
        "units": "m",
        "dimensions": {"wall_height": 2.0},
        "geometry": [
            {
                "name": "floor",
                "type": "box",
                "role": "floor",
                "centre": [0.0, 0.0, -0.05],
                "size": [4.0, 4.0, 0.1],
            }
        ],
        "places": [
            {
                "name": "s1",
                "type": "pose",
                "position": [0.0, 0.0, 0.0],
                "yaw_deg": 0.0,
            },
            {
                "name": "g1",
                "type": "region",
                "x": [0.5, 1.0],
                "y": [-0.5, 0.5],
            },
            {
                "name": "seg1",
                "type": "segment",
                "points": [[0.0, -0.5, 0.0], [0.0, 0.5, 0.0]],
                "reference": [1.0, 0.0, 0.0],
            },
            {
                "name": "seg2",
                "type": "segment",
                "points": [[1.0, -0.5, 0.0], [1.0, 0.5, 0.0]],
                "reference": [0.0, 0.0, 0.0],
            },
            {
                "name": "poly1",
                "type": "polyline",
                "points": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            },
        ],
        "traversals": [
            {
                "name": "t1",
                "from": "seg1",
                "start": "s1",
                "route": "poly1",
                "finish": "seg2",
            }
        ],
    }
    ext = {
        **copy.deepcopy(realization.DEFAULT_REALIZATION_SETTINGS),
        "world_id": "test-world",
        "world_version": "0.1.0",
        "world_format": "livingproof-world/0.4",
    }

    # HideGetItem cannot hide invalid optional fields from validation.
    with pytest.raises(realization.Unsupported, match="boundaries"):
        realization.supported(
            _HideGetItem({**w04, "boundaries": "INVALID"}, {"boundaries"}), ext
        )
    w04_bad_dim = copy.deepcopy(w04)
    w04_bad_dim["dimensions"] = _HideGetItem(
        {"wall_height": 2.0, "clear_width": -1.0}, {"clear_width"}
    )
    with pytest.raises(realization.Unsupported, match="dimensions.clear_width"):
        realization.supported(w04_bad_dim, ext)
    w04_bad_z = copy.deepcopy(w04)
    w04_bad_z["places"][1] = _HideGetItem({**w04["places"][1], "z": -999.0}, {"z"})
    with pytest.raises(realization.Unsupported, match="z"):
        realization.supported(w04_bad_z, ext)
    w01 = {
        "id": "test-world",
        "content_version": "0.1.0",
        "format": "livingproof-world/0.1",
        "units": "m",
        "geometry": w04["geometry"],
        "places": [w04["places"][0]],
        "traversals": "BAD",
    }
    ext01 = {**ext, "world_format": "livingproof-world/0.1"}
    with pytest.raises(realization.Unsupported, match="traversals"):
        realization.supported(_HideGetItem(w01, {"traversals"}), ext01)
    with pytest.raises(realization.Unsupported, match="extension note"):
        realization.supported(w04, _HideGetItem({**ext, "note": 12345}, {"note"}))
    with pytest.raises(realization.Unsupported, match="extension _path"):
        realization.supported(w04, _HideGetItem({**ext, "_path": 99999}, {"_path"}))

    # LieGet cannot spoof units, format, or extension identity across supported/accept/translate.
    with pytest.raises(realization.Unsupported, match="units 'ft'"):
        realization.supported(_LieGet({**w04, "units": "ft"}, {"units": "m"}), ext)
    with pytest.raises(realization.Unsupported, match="extension written for another"):
        realization.supported(
            w04,
            _LieGet(
                {**ext, "world_id": "other", "world_version": "9.9.9"},
                {"world_id": "test-world", "world_version": "0.1.0"},
            ),
        )
    spoof_fmt = _LieGet(
        {**w04, "format": "livingproof-world/0.1"},
        {"format": "livingproof-world/0.4"},
    )
    with pytest.raises(realization.SpecMismatch):
        realization.accept(
            spoof_fmt,
            sha256="0" * 64,
            world_id="test-world",
            content_version="0.1.0",
        )
    with pytest.raises(realization.SpecMismatch):
        realization.translate(
            spoof_fmt,
            sha256="0" * 64,
            world_id="test-world",
            content_version="0.1.0",
        )

    # SpoofGetItem (returning valid values from __getitem__) cannot mask invalid raw storage.
    class _SpoofGetItem(dict):
        def __init__(self, data, spoof):
            super().__init__(data)
            self._spoof = dict(spoof)

        def __getitem__(self, key):
            return self._spoof[key] if key in self._spoof else super().__getitem__(key)

    valid_bounds = {
        "vertices": [[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]],
        "edges": [
            {"name": "e0", "kind": "wall"},
            {"name": "e1", "kind": "wall"},
            {"name": "e2", "kind": "wall"},
        ],
    }
    with pytest.raises(realization.Unsupported, match="boundaries"):
        realization.supported(
            _SpoofGetItem(
                {**w04, "boundaries": "INVALID"}, {"boundaries": valid_bounds}
            ),
            ext,
        )
    w04_sp_dim = copy.deepcopy(w04)
    w04_sp_dim["dimensions"] = _SpoofGetItem(
        {"wall_height": 2.0, "clear_width": -1.0}, {"clear_width": 1.0}
    )
    with pytest.raises(realization.Unsupported, match="dimensions.clear_width"):
        realization.supported(w04_sp_dim, ext)
    w04_sp_z = copy.deepcopy(w04)
    w04_sp_z["places"][1] = _SpoofGetItem({**w04["places"][1], "z": -999.0}, {"z": 0.0})
    with pytest.raises(realization.Unsupported, match="z"):
        realization.supported(w04_sp_z, ext)
    with pytest.raises(realization.Unsupported, match="extension note"):
        realization.supported(
            w04, _SpoofGetItem({**ext, "note": 12345}, {"note": "ok"})
        )
    ext_sp_surf = copy.deepcopy(ext)
    ext_sp_surf["surface"] = _SpoofGetItem(
        {**ext["surface"], "min_depth": 0.5}, {"min_depth": 0.0}
    )
    with pytest.raises(realization.Unsupported, match="min_depth"):
        realization.supported(w04, ext_sp_surf)
    with pytest.raises(
        realization.Unsupported, match="id and content_version must be non-empty"
    ):
        realization.supported(
            _SpoofGetItem({**w04, "id": ""}, {"id": "test-world"}),
            {**ext, "world_id": ""},
        )
    w04_sp_edge = copy.deepcopy(w04)
    w04_sp_edge["boundaries"] = copy.deepcopy(valid_bounds)
    w04_sp_edge["boundaries"]["edges"][0] = _SpoofGetItem(
        {"name": "", "kind": "invalid"}, {"name": "e0", "kind": "wall"}
    )
    with pytest.raises(realization.Unsupported, match="boundaries edges\\[0\\]"):
        realization.supported(w04_sp_edge, ext)
    w04_sp_trav = copy.deepcopy(w04)
    w04_sp_trav["traversals"][0] = _SpoofGetItem(
        {
            "name": "",
            "from": "seg1",
            "start": "s1",
            "route": "poly1",
            "finish": "seg1",
        },
        {"name": "t1", "finish": "seg2"},
    )
    with pytest.raises(realization.Unsupported, match="traversals\\[0\\]"):
        realization.supported(w04_sp_trav, ext)


def test_safe_repr_catches_recursion_error_on_deep_containers():
    deep_dict: dict = {}
    cur_d = deep_dict
    for _ in range(10000):
        nxt: dict = {}
        cur_d["a"] = nxt
        cur_d = nxt

    assert realization._safe_repr(deep_dict) == "<dict>"
    with pytest.raises(realization.SpecMismatch) as exc_info:
        realization.accept(
            {
                "id": deep_dict,
                "content_version": "0.1.0",
                "format": "livingproof-world/0.4",
            },
            sha256="0" * 64,
            world_id=deep_dict,
            content_version="0.1.0",
        )
    assert exc_info.value.reason == "invalid_identity"
    with pytest.raises(realization.Unsupported):
        realization.supported(
            {
                "id": deep_dict,
                "content_version": "0.1.0",
                "format": "livingproof-world/9.9",
            },
            {},
        )

    assert realization._safe_repr([deep_dict]) == "[<dict>]"
    assert realization._safe_repr((deep_dict,)) == "(<dict>,)"

    deep_tuple: object = 1
    for _ in range(10000):
        deep_tuple = (deep_tuple,)
    assert realization._first_unknown_key({deep_tuple: 1}, {"a"}) is deep_tuple


def test_distance_helpers_reject_numeric_subclasses_and_preserve_large_ints():
    from decimal import Decimal

    class _LyingFloat(float):
        def __float__(self):
            return 100.0

    class _LyingInt(int):
        def __float__(self):
            return 100.0

    class _LyingDec(Decimal):
        def __float__(self):
            return 100.0

    box = {"centre": [0, 0, 0], "size": [2, 2, 2]}
    for bad in (_LyingFloat(2.0), _LyingInt(2), _LyingDec("2.0")):
        assert math.isnan(realization.point_box_signed_distance([bad, 0, 0], box))
        assert math.isnan(realization.point_box_distance([bad, 0, 0], box))
        assert math.isnan(realization.segment_box_distance([bad, 0, 0], [3, 0, 0], box))
        assert realization.ray_box_distance([bad, 0, 0], [-1, 0, 0], box) is None

    big = 2**53
    point_box = {"centre": [big, 0, 0], "size": [0, 0, 0]}
    assert realization.point_box_signed_distance([big + 1, 0, 0], point_box) == 1.0
    assert realization.point_box_distance([big + 1, 0, 0], point_box) == 1.0
    assert (
        realization.segment_box_distance([big + 1, 0, 0], [big + 1, 1, 0], point_box)
        == 1.0
    )
    assert (
        realization.ray_box_distance(
            [big + 1, 0, 0], [1, 0, 0], {"centre": [big, 0, 0], "size": [1, 1, 1]}
        )
        is None
    )
    assert (
        realization.ray_box_distance(
            [big + 1, 0, 0], [-1, 0, 0], {"centre": [big, 0, 0], "size": [1, 1, 1]}
        )
        == 0.5
    )


def test_audit_fixes_capsule_exact_sdf_check_and_neg_zero(tmp_path, monkeypatch):
    import subprocess
    import sys
    import types

    from livingproof_sim_gazebo import _robot_worker as rw

    # 1. _capsule_box_contact_depth_exact matches exact disjoint distance and rejects false positives.
    assert (
        rw._capsule_box_contact_depth_exact(
            (1.15, 1.15, 1.15),
            (1.15, 1.15, 1.15),
            1.0,
            (0.0, 0.0, 0.0),
            (1.0, 1.0, 1.0),
            (1.0, 0.0, 0.0, 0.0),
            1e-6,
        )
        is None
    )
    p0 = (-1.421957596382263, 0.40353629413128617, 2.2744319432255558)
    p1 = (-3.2097227255551064, -0.2841115462556221, 2.5966408357350503)
    bc = (-0.9037484071657182, 1.3642746340434257, 1.9136916091491116)
    bs = (1.6393221612125275, 0.5107242554461123, 0.335566225641504)
    qb = (
        0.3166838818166839,
        0.6428106367064796,
        -0.697023229455275,
        0.025776383265807588,
    )
    got_exact = rw._capsule_box_contact_depth_exact(
        p0, p1, 0.46030359105418345, bc, bs, qb, 1e-6
    )
    assert got_exact == pytest.approx(0.1425881278473608, rel=1e-12)

    # 2. sdf_check detects [Err]/[ERR]/[Error], Errors:, uppercase ERROR:/INVALID:,
    #    NUL separators, ErrorCode/ErrorCode1, Error-1, Error(1), and punctuation separators,
    #    while leaving benign prose/identifiers passing.
    sdf_file = tmp_path / "w.sdf"
    sdf_file.write_text("<sdf version='1.9'/>", encoding="utf-8")
    for stderr in (
        "[Err] [parser.cc:12] bad\n",
        "[Err]\n",
        "[Err]. bad\n",
        "[ERR] bad\n",
        "[Error] bad\n",
        "Err: bad\n",
        "Errors: 1\n",
        "ERROR: bad\n",
        "INVALID: bad\n",
        "Error\x00bad\n",
        "Invalid\x00bad\n",
        "ErrorCode 1: failed\n",
        "ErrorCode1: failed\n",
        "Error-1: failed\n",
        "Error, bad\n",
        "Error=1\n",
        "Error/warn: bad\n",
        "Invalid, bad\n",
    ):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_a, _err=stderr, **_kw: subprocess.CompletedProcess(
                ["gz", "sdf", "-k"], 0, "Valid.\n", _err
            ),
        )
        assert realization.sdf_check(sdf_file)["status"] == "FAIL", repr(stderr)
    for benign in (
        "Invalidity note ignored\n",
        "error-free\n",
        "Error-free run\n",
        "invalid_count=0\n",
        "error_count: 0\n",
        "error(s): none\n",
        "error.xml\n",
        "invalid-world.sdf: Valid\n",
        "invalid_world.sdf\n",
    ):
        monkeypatch.setattr(
            subprocess,
            "run",
            lambda *_a, _err=benign, **_kw: subprocess.CompletedProcess(
                ["gz", "sdf", "-k"], 0, "Valid.\n", _err
            ),
        )
        assert realization.sdf_check(sdf_file)["status"] == "PASS", repr(benign)

    # 3. _world_worker.main emits +0.0 (never -0.0) when speed == 0.0 (target < pos or target=None).

    class _Vec3:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Quat:
        def w(self):
            return 1.0

        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.0

    class _Pose:
        def __init__(self, x, y=0.0, z=0.0):
            self._p = _Vec3(x, y, z)

        def pos(self):
            return self._p

        def rot(self):
            return _Quat()

    class _Box:
        def min(self):
            return _Vec3(-1.0, -1.0, -0.5)

        def max(self):
            return _Vec3(1.0, 1.0, 0.0)

    class _World:
        def __init__(self, _e):
            pass

        def model_by_name(self, _ecm, name):
            return {"probe": 1, "floor": 2, "places": 3}.get(name, 0)

        def gravity(self, _ecm):
            return _Vec3(0.0, 0.0, -9.81)

    class _Model:
        def __init__(self, ent):
            self._ent = ent

        def link_by_name(self, _ecm, name):
            if self._ent == 1 and name == "ball":
                return 10
            return 20

        def joint_by_name(self, _ecm, name):
            return 3 if name == "probe-x" else 4

    pose_state = {"x": 2.0}
    recorded_vel: list[float] = []

    class _Link:
        def __init__(self, ent):
            self._ent = ent

        def enable_bounding_box_checks(self, _ecm, _flag):
            pass

        def enable_velocity_checks(self, _ecm, _flag):
            pass

        def axis_aligned_box(self, _ecm):
            return _Box()

        def world_pose(self, _ecm):
            if self._ent == 10:
                return _Pose(pose_state["x"])
            return _Pose(0.0)

        def world_linear_velocity(self, _ecm):
            return _Vec3(0.0, 0.0, 0.0)

    class _FakeNode:
        def subscribe(self, _cls, _topic, _cb):
            return True

        def unsubscribe(self, _topic):
            pass

    class _Joint:
        def __init__(self, _e):
            pass

        def set_velocity(self, _ecm, vals):
            recorded_vel.extend(vals)

    class _Server:
        def __init__(self, pre_cb, post_cb):
            self._pre = pre_cb
            self._post = post_cb
            self._iter = 0

        def run(self, _pause, steps, _blocking):
            for _ in range(steps):
                self._iter += 1
                info = types.SimpleNamespace(iterations=self._iter)
                for fn in self._pre:
                    fn(info, None)
                for fn in self._post:
                    fn(info, None)
            return True

    class _TestFixture:
        def __init__(self, _path):
            self._pre = []
            self._post = []

        def on_pre_update(self, fn):
            self._pre.append(fn)

        def on_post_update(self, fn):
            self._post.append(fn)

        def finalize(self):
            pass

        def server(self):
            return _Server(self._pre, self._post)

    prev_worker = sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
    if "gz.sim8" not in sys.modules:
        gz_mod = types.ModuleType("gz")
        gz_math = types.ModuleType("gz.math7")
        gz_msgs = types.ModuleType("gz.msgs10")
        gz_contacts = types.ModuleType("gz.msgs10.contacts_pb2")
        gz_contacts.Contacts = object
        gz_sim = types.ModuleType("gz.sim8")
        gz_sim.world_entity = lambda _ecm: 1
        gz_sim.World = _World
        gz_sim.Model = _Model
        gz_sim.Link = _Link
        gz_sim.Joint = _Joint
        gz_sim.TestFixture = _TestFixture
        gz_transport = types.ModuleType("gz.transport13")
        gz_transport.Node = _FakeNode
        for name, mod in (
            ("gz", gz_mod),
            ("gz.math7", gz_math),
            ("gz.msgs10", gz_msgs),
            ("gz.msgs10.contacts_pb2", gz_contacts),
            ("gz.sim8", gz_sim),
            ("gz.transport13", gz_transport),
        ):
            monkeypatch.setitem(sys.modules, name, mod)
    try:
        from livingproof_sim_gazebo import _world_worker as ww

        monkeypatch.setattr(ww, "world_entity", lambda _ecm: 1)
        monkeypatch.setattr(ww, "World", _World)
        monkeypatch.setattr(ww, "Model", _Model)
        monkeypatch.setattr(ww, "Link", _Link)
        monkeypatch.setattr(ww, "Joint", _Joint)
        monkeypatch.setattr(ww, "TestFixture", _TestFixture)
        monkeypatch.setattr(ww, "Node", _FakeNode)

        for scenario_json in (
            '{"models":["floor"],"markers":[],"dt":0.001,"stride":1,"run":{"name":"r","settle":0.001,"seconds":0.001,"axis":"x","speed":0.0,"target":1.0}}',
            '{"models":["floor"],"markers":[],"dt":0.001,"stride":1,"run":{"name":"r","settle":0.001,"seconds":0.001,"axis":"x","speed":-0.0}}',
        ):
            pose_state["x"] = 2.0
            recorded_vel.clear()
            monkeypatch.setattr(
                sys,
                "argv",
                ["_world_worker", str(sdf_file), scenario_json],
            )
            ww.main()
            assert recorded_vel
            for v in recorded_vel:
                assert not (v == 0.0 and math.copysign(1.0, v) < 0.0)
    finally:
        if prev_worker is None:
            sys.modules.pop("livingproof_sim_gazebo._world_worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._world_worker"] = prev_worker
