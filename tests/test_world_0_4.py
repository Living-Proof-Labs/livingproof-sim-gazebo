# SPDX-License-Identifier: Apache-2.0
"""livingproof-world/0.4: raised roles, pitched/stepped ramps, elevated regions, and contacts."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import xml.etree.ElementTree as ET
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


def test_0_4_mismatch_against_0_3_realization():
    document, digest = _load_fixture("coaming-and-thresholds.json")
    with pytest.raises(realization.SpecMismatch):
        realization.translate(
            document,
            sha256=digest,
            world_id=document["id"],
            content_version=document["content_version"],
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
            "z -0.1",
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
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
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


def test_0_4_probe_contacts_and_steps_in_gazebo(tmp_path: Path):
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    from livingproof_sim_gazebo.simulator import GazeboSimulator

    ramp_doc, _ = _load_fixture("pitched-ramp.json")
    ramp = next(g for g in ramp_doc["geometry"] if g["name"] == "ramp-1")
    theta = math.radians(ramp["pitch_deg"])
    ramp_top_y = ramp["centre"][1] - 0.5 * ramp["size"][2] * math.sin(theta)
    ramp_top_z = ramp["centre"][2] + 0.5 * ramp["size"][2] * math.cos(theta)
    cases = [
        ("coaming-and-thresholds.json", [-2.0, 0.0, 0.3], "coaming-1"),
        ("pitched-ramp.json", [0.0, ramp_top_y, ramp_top_z], "ramp-1"),
        ("stepped-ramp.json", [0.0, 1.85, 0.255], "ramp-steps-1"),
    ]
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
        ext = json.loads(
            (
                tmp_path / f"{document['id']}-{document['content_version']}.gazebo.json"
            ).read_text(encoding="utf-8")
        )
        sim = GazeboSimulator()
        orig_realizations = realization.REALIZATIONS
        realization.REALIZATIONS = tmp_path
        try:
            sim.setup(
                {
                    "trial": "probe",
                    "world": {"spec": document, "sha256": digest},
                    "robot": None,
                }
            )
            observations = sim.run({"name": "probe", "steps": 5})
            sim.stop()
        finally:
            realization.REALIZATIONS = orig_realizations
        assert len(observations) == 6
        assert observations[-1].values["base_pose"]["position"][2] >= (
            start_xyz[2] + 0.08
        )
        contact_names = {
            c["geom_a"] if c["geom_b"] == "probe" else c["geom_b"]
            for obs in observations
            for c in obs.values["contacts"]
        }
        assert expected_geom in contact_names, (fixture_name, contact_names)
        assert not any(n.startswith(f"{expected_geom}-step-") for n in contact_names)
        assert ext["world_format"] == "livingproof-world/0.4"
