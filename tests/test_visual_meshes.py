# SPDX-License-Identifier: Apache-2.0
"""Regression tests for MJCF visual mesh preservation in the SDF translation (#406)."""

import hashlib
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from livingproof_sim_gazebo.mjcf_to_sdf import translate_robot

STL = """solid part
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 0.1 0 0
      vertex 0 0.1 0
    endloop
  endfacet
endsolid part
"""

# Shaped like the Playground Unitree G1: visual meshes (some duplicated, some
# recoloured black) form the body, a visual-class cylinder sits on a shoulder,
# and only the legs, feet and hands have collision primitives.
G1_LIKE = """<mujoco model="g1_like">
  <compiler angle="radian"/>
  <default>
    <default class="g1">
      <geom condim="1" contype="0" conaffinity="0"/>
      <default class="visual">
        <geom group="2" type="mesh" density="0" material="silver"/>
      </default>
      <default class="collision">
        <geom group="3" rgba=".2 .6 .2 .3"/>
        <default class="foot">
          <geom size="0.085 0.03 0.005"/>
        </default>
      </default>
    </default>
  </default>
  <asset>
    <material name="silver" rgba="0.7 0.7 0.7 1"/>
    <material name="black" rgba="0.2 0.2 0.2 1"/>
    <mesh name="pelvis" file="assets/pelvis.STL"/>
    <mesh name="torso_link" file="assets/torso_link.STL" scale="2 1 0.5"/>
    <mesh name="head_link" file="assets/head_link.STL"/>
    <mesh name="left_rubber_hand" file="assets/left_rubber_hand.STL"/>
  </asset>
  <worldbody>
    <body name="pelvis" pos="0 0 0.8" childclass="g1">
      <freejoint/>
      <inertial pos="0 0 0" mass="3.0" diaginertia="0.05 0.05 0.05"/>
      <geom class="visual" material="black" mesh="pelvis"/>
      <body name="torso_link" pos="0 0 0.05">
        <inertial pos="0 0 0.1" mass="6.0" diaginertia="0.1 0.1 0.1"/>
        <joint name="waist" axis="0 0 1"/>
        <geom class="visual" mesh="torso_link"/>
        <geom class="visual" mesh="torso_link"/>
        <geom pos="0.004 0 -0.044" quat="0.707107 0 0.707107 0" class="visual"
          material="black" mesh="head_link"/>
      </body>
      <body name="left_shoulder" pos="0 0.1 0.2">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
        <joint name="shoulder" axis="0 1 0"/>
        <geom size="0.03 0.025" pos="0 0.04 -0.01" quat="0.707107 0 0.707107 0"
          type="cylinder" class="visual"/>
      </body>
      <body name="left_hip" pos="0 0.06 -0.1">
        <inertial pos="0 0 -0.1" mass="1.0" diaginertia="0.01 0.01 0.01"/>
        <joint name="hip" axis="0 1 0"/>
        <geom name="left_thigh" class="collision" type="capsule" size="0.06"
          fromto="0.02 0 0 0.02 0 -0.2"/>
        <geom name="left_foot" class="foot" pos="0.04 0 -0.029" size="0.09 0.03 0.008"
          type="box"/>
        <geom pos="0.0415 0.003 0" class="visual" mesh="left_rubber_hand"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

# Shaped like the Playground Go1/T1 assets: unnamed <mesh> elements referenced by
# file stem, declared with a compiler meshdir.
STEM_NAMED = """<mujoco model="stem_named">
  <compiler angle="radian" meshdir="meshes" autolimits="true"/>
  <default>
    <default class="go1">
      <geom condim="1" contype="0" conaffinity="0"/>
      <default class="visual">
        <geom type="mesh" contype="0" conaffinity="0" group="2" material="dark"/>
      </default>
      <default class="collision">
        <geom group="3" type="capsule"/>
      </default>
    </default>
  </default>
  <asset>
    <material name="dark" rgba="0.2 0.2 0.2 1"/>
    <mesh class="go1" file="trunk.stl"/>
    <mesh class="go1" file="hip.stl"/>
  </asset>
  <worldbody>
    <body name="trunk" pos="0 0 0.3" childclass="go1">
      <freejoint/>
      <inertial pos="0 0 0" mass="5.0" diaginertia="0.07 0.06 0.02"/>
      <geom class="visual" mesh="trunk"/>
      <geom class="collision" type="box" size="0.18 0.05 0.06"/>
      <body name="hip" pos="0.18 0.05 0">
        <inertial pos="0 0 0" mass="0.5" diaginertia="0.001 0.001 0.001"/>
        <joint name="hip_joint" axis="1 0 0"/>
        <geom class="visual" mesh="hip" quat="0 0 0 -1"/>
        <geom class="collision" size="0.046 0.02" pos="0 0.045 0" type="cylinder"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

PRIMITIVES_ONLY = """<mujoco model="primitives">
  <worldbody>
    <body name="base" pos="0 0 0.5">
      <freejoint/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>
      <geom name="body" type="box" size="0.1 0.1 0.1" rgba="0.1 0.2 0.9 1"/>
      <geom name="leg" type="capsule" size="0.02" fromto="0 0 0 0 0 -0.3"/>
    </body>
  </worldbody>
</mujoco>
"""


def _write(tmp_path: Path, xml: str, meshes: dict[str, str]) -> Path:
    model = tmp_path / "robot.xml"
    model.write_text(xml, encoding="utf-8")
    for rel in meshes.values():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(STL, encoding="utf-8")
    return model


def _translate(model: Path, base_body: str):
    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    return translate_robot(
        {
            "format": "mjcf",
            "path": str(model),
            "sha256": digest,
            "base_body": base_body,
            "keyframe": None,
            "actuators": [],
            "sensors": [],
            "control_dt_s": 0.02,
        }
    )


def _links(sdf: str) -> dict[str, ET.Element]:
    return {link.get("name"): link for link in ET.fromstring(sdf).iter("link")}


def _mesh_visuals(link: ET.Element) -> list[ET.Element]:
    return [v for v in link.findall("visual") if v.find("geometry/mesh") is not None]


G1_MESHES = {
    "pelvis": "assets/pelvis.STL",
    "torso": "assets/torso_link.STL",
    "head": "assets/head_link.STL",
    "hand": "assets/left_rubber_hand.STL",
}


def test_g1_like_visual_meshes_are_emitted_with_pose_scale_and_colour(tmp_path):
    model = _write(tmp_path, G1_LIKE, G1_MESHES)
    tr = _translate(model, "pelvis")
    links = _links(tr.sdf)

    pelvis = _mesh_visuals(links["pelvis"])
    assert len(pelvis) == 1
    mesh = pelvis[0].find("geometry/mesh")
    assert mesh.findtext("uri") == (tmp_path / "assets/pelvis.STL").resolve().as_uri()
    assert mesh.findtext("scale") == "1.0 1.0 1.0"
    assert pelvis[0].findtext("material/diffuse") == "0.2 0.2 0.2 1.0"

    torso = _mesh_visuals(links["torso_link"])
    assert len(torso) == 3
    assert torso[0].findtext("geometry/mesh/scale") == "2.0 1.0 0.5"
    assert torso[0].findtext("material/diffuse") == "0.7 0.7 0.7 1.0"
    head = [
        v for v in torso if v.findtext("geometry/mesh/uri").endswith("head_link.STL")
    ]
    assert len(head) == 1
    pose = [float(x) for x in head[0].findtext("pose").split()]
    assert pose[:3] == pytest.approx([0.004, 0.0, -0.044])
    assert pose[3:] == pytest.approx([0.0, 1.5707963267948966, 0.0])
    assert head[0].findtext("material/diffuse") == "0.2 0.2 0.2 1.0"

    hand = _mesh_visuals(links["left_hip"])
    assert len(hand) == 1
    assert [float(x) for x in hand[0].findtext("pose").split()][:3] == pytest.approx(
        [0.0415, 0.003, 0.0]
    )

    # The visual-class shoulder cylinder is a visual, not a collision.
    shoulder = links["left_shoulder"]
    shoulder_visuals = shoulder.findall("visual")
    assert len(shoulder_visuals) == 1
    assert shoulder_visuals[0].find("geometry/cylinder") is not None
    assert shoulder_visuals[0].findtext("material/diffuse") == "0.7 0.7 0.7 1.0"
    # Existing collision handling of 0/0 visual primitives is left untouched.
    assert [c.get("name") for c in shoulder.findall("collision")] == [
        "left_shoulder_geom_0"
    ]

    total_mesh_visuals = sum(
        len(_mesh_visuals(link)) for link in _links(tr.sdf).values()
    )
    assert total_mesh_visuals == 5


def test_visual_meshes_are_not_collisions_and_colliders_are_unchanged(tmp_path):
    model = _write(tmp_path, G1_LIKE, G1_MESHES)
    tr = _translate(model, "pelvis")
    root = ET.fromstring(tr.sdf)
    collisions = list(root.iter("collision"))
    assert [c.get("name") for c in collisions] == [
        "left_shoulder_geom_0",
        "left_thigh",
        "left_foot",
    ]
    assert all(c.find("geometry/mesh") is None for c in collisions)
    assert [c["name"] for c in tr.colliders] == [
        "left_shoulder_geom_0",
        "left_thigh",
        "left_foot",
    ]
    assert {c["shape"] for c in tr.colliders} == {"capsule", "box", "cylinder"}

    # Removing every visual geom leaves collisions, colliders and inertials identical.
    stripped_dir = tmp_path / "stripped"
    stripped_dir.mkdir()
    root_mjcf = ET.fromstring(G1_LIKE)
    for body in root_mjcf.iter("body"):
        for geom in list(body.findall("geom")):
            if geom.get("class") == "visual" and geom.get("mesh"):
                body.remove(geom)
    stripped = stripped_dir / "robot.xml"
    stripped.write_bytes(ET.tostring(root_mjcf))
    stripped_tr = _translate(stripped, "pelvis")
    assert list(stripped_tr.colliders) == list(tr.colliders)
    stripped_root = ET.fromstring(stripped_tr.sdf)
    assert [ET.tostring(c) for c in stripped_root.iter("collision")] == [
        ET.tostring(c) for c in collisions
    ]
    assert [ET.tostring(i) for i in stripped_root.iter("inertial")] == [
        ET.tostring(i) for i in root.iter("inertial")
    ]


def test_unnamed_meshes_resolve_by_file_stem_through_meshdir(tmp_path):
    model = _write(
        tmp_path, STEM_NAMED, {"trunk": "meshes/trunk.stl", "hip": "meshes/hip.stl"}
    )
    tr = _translate(model, "trunk")
    links = _links(tr.sdf)
    trunk = _mesh_visuals(links["trunk"])
    hip = _mesh_visuals(links["hip"])
    assert [v.findtext("geometry/mesh/uri") for v in trunk] == [
        (tmp_path / "meshes/trunk.stl").resolve().as_uri()
    ]
    assert [v.findtext("geometry/mesh/uri") for v in hip] == [
        (tmp_path / "meshes/hip.stl").resolve().as_uri()
    ]
    assert trunk[0].findtext("material/diffuse") == "0.2 0.2 0.2 1.0"
    hip_pose = [float(x) for x in hip[0].findtext("pose").split()]
    assert hip_pose[3:5] == pytest.approx([0.0, 0.0])
    assert abs(hip_pose[5]) == pytest.approx(3.141592653589793)
    # Collision primitives are not drawn over the meshes.
    assert links["trunk"].findall("visual") == trunk
    assert [c.get("name") for c in ET.fromstring(tr.sdf).iter("collision")] == [
        c["name"] for c in tr.colliders
    ]
    assert len(tr.colliders) == 2


def test_missing_visual_mesh_warns_and_keeps_coloured_primitive_fallback(tmp_path):
    model = _write(
        tmp_path,
        G1_LIKE,
        {"pelvis": "assets/pelvis.STL", "torso": "assets/torso_link.STL"},
    )
    with pytest.warns(RuntimeWarning, match="head_link.STL"):
        tr = _translate(model, "pelvis")
    root = ET.fromstring(tr.sdf)
    assert not [v for v in root.iter("visual") if v.find("geometry/mesh") is not None]
    collisions = [c.get("name") for c in root.iter("collision")]
    visuals = [v for v in root.iter("visual")]
    assert sorted(v.get("name") for v in visuals) == sorted(collisions)
    assert [c["name"] for c in tr.colliders] == [
        "left_shoulder_geom_0",
        "left_thigh",
        "left_foot",
    ]
    foot = next(v for v in visuals if v.get("name") == "left_foot")
    assert foot.findtext("material/diffuse") == "0.2 0.6 0.2 0.3"
    assert foot.findtext("material/transparency") == repr(1.0 - 0.3)


def test_robot_without_visual_meshes_keeps_coloured_primitive_visuals(tmp_path):
    model = _write(tmp_path, PRIMITIVES_ONLY, {})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tr = _translate(model, "base")
    links = _links(tr.sdf)
    visuals = links["base"].findall("visual")
    collisions = links["base"].findall("collision")
    assert [v.get("name") for v in visuals] == [c.get("name") for c in collisions]
    assert [v.get("name") for v in visuals] == ["body", "leg"]
    assert visuals[0].findtext("material/diffuse") == "0.1 0.2 0.9 1.0"
    # MuJoCo's default geom colour when neither rgba nor material is given.
    assert visuals[1].findtext("material/diffuse") == "0.5 0.5 0.5 1.0"
    for vis, col in zip(visuals, collisions, strict=True):
        assert vis.findtext("pose") == col.findtext("pose")
        assert ET.tostring(vis.find("geometry")) == ET.tostring(col.find("geometry"))
