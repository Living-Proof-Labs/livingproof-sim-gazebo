# SPDX-License-Identifier: Apache-2.0
"""Build a caller-supplied world spec into Gazebo SDF.

The world document, its SHA-256, the world id and the content version all come
from the caller. This package does not open, vendor or download a world spec.
Gazebo-only settings live in an allowlisted realization that names the spec it
builds. A spec whose id, version or format does not match is refused before
Gazebo starts.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

REALIZATIONS = Path(__file__).parent / "realizations"
SUPPORTED_FORMAT = "livingproof-world/0.1"
SUPPORTED_FORMATS = (SUPPORTED_FORMAT, "livingproof-world/0.3")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
GEOMETRY_KEYS = {"name", "type", "role", "centre", "size"}
PLACE_KEYS = {
    "segment": {"name", "type", "points", "reference"},
    "region": {"name", "type", "x", "y"},
    "polyline": {"name", "type", "points"},
    "pose": {"name", "type", "position", "yaw_deg"},
}
TRAVERSAL_KEYS = {"name", "from", "start", "route", "finish"}
TRAVERSAL_PLACE_FIELDS = ("from", "start", "route", "finish")
WORLD_KEYS = {
    "format",
    "id",
    "content_version",
    "title",
    "description",
    "specification",
    "units",
    "frame",
    "dimensions",
    "geometry",
    "places",
    "tolerances",
    "provenance",
    "license",
    # livingproof-worlds 0.5 contract: the region a runner ends a trial at. The simulator
    # never ends a trial, so it is checked for shape and builds nothing; the walls and floor
    # edges it names are the geometry built from "geometry".
    "boundaries",
    # livingproof-world/0.3 adds named traversals referencing declared places. The
    # simulator checks shape and place references and builds nothing extra.
    "traversals",
}
BOUNDARY_KINDS = ("wall", "floor-edge")
# Allowlist for *.gazebo.json. ZERO_ONLY keys would move the collision boundary.
EXTENSION_KEYS = {
    "": {
        "world_id",
        "world_version",
        "world_format",
        "note",
        "physics",
        "surface",
        "probe",
    },
    "physics": {"engine", "max_step_size", "gravity"},
    "surface": {"mu", "mu2", "kp", "kd", "max_vel", "min_depth", "soft_cfm"},
    "probe": {"radius", "density", "mu", "drive", "effort_limit", "max_speed"},
}
ZERO_ONLY = {("surface", "min_depth"), ("surface", "soft_cfm")}
ENGINES = {"dartsim"}
REQUIRED = {
    "physics": ("engine", "max_step_size", "gravity"),
    "surface": ("mu", "mu2", "kp", "kd", "max_vel", "min_depth", "soft_cfm"),
    "probe": ("radius", "density", "mu", "drive", "effort_limit", "max_speed"),
}


class SpecError(Exception):
    """The caller did not pass a parsed world spec this translator can accept."""


class SpecMismatch(Exception):
    """The world spec does not match the realization. Gazebo has not been started."""

    def __init__(self, expected: dict, received: dict):
        self.expected = expected
        self.received = received
        super().__init__(
            "world spec does not match this Gazebo realization, so Gazebo was not "
            f"started: expected id {expected['id']!r}, version {expected['version']!r}, "
            f"format {expected['format']!r}; received id {received['id']!r}, "
            f"version {received['version']!r}, format {received['format']!r}. "
            "Pass the parsed world document, the SHA-256 of those bytes, and the same "
            f"world id and content version. Example: translate(document, sha256=digest, "
            f"world_id={expected['id']!r}, content_version={expected['version']!r})."
        )


class Unsupported(Exception):
    """A declared feature or extension setting has no faithful Gazebo mapping."""

    def __init__(self, world: str, version_: str, feature: str):
        self.world, self.version, self.feature = world, version_, feature
        super().__init__(f"UNSUPPORTED: {world} {version_}: {feature}")


def _identity(world_id, version, world_format) -> dict:
    return {"id": world_id, "version": version, "format": world_format}


def _require_sha256(digest: str) -> None:
    if not isinstance(digest, str) or SHA256.fullmatch(digest) is None:
        raise SpecError(
            "sha256 must be the 64-character lowercase hexadecimal digest of the "
            f"world spec bytes. Received {digest!r}. "
            "Example: translate(document, sha256=hashlib.sha256(raw).hexdigest(), "
            "world_id='hallway-open', content_version='0.1.0')."
        )


def _require_document(document) -> dict:
    if not isinstance(document, dict):
        raise SpecError(
            "document must be the parsed world spec object, not a path and not "
            f"{type(document).__name__}. Pass the object together with its SHA-256, "
            "world id and content version."
        )
    return {
        "id": document.get("id"),
        "version": document.get("content_version"),
        "format": document.get("format"),
    }


def load_realizations(root: Path = REALIZATIONS) -> list[dict]:
    """Return the Gazebo realization files shipped with this package."""
    if not root.is_dir():
        return []
    loaded = []
    for path in sorted(root.glob("*.gazebo.json")):
        data = json.loads(path.read_text())
        data["_path"] = path.name
        loaded.append(data)
    return loaded


def _declared_expected(
    declared: list[dict],
    world_id: str,
    content_version: str,
    received: dict | None = None,
) -> dict:
    """Identity the refusal should name as expected.

    The realization declared for the requested id and version, else the one declared for
    the document that arrived, else the only one declared.
    """
    chosen = [
        item
        for item in declared
        if item.get("world_id") == world_id
        and item.get("world_version") == content_version
    ]
    if not chosen and received is not None:
        chosen = [
            item
            for item in declared
            if item.get("world_id") == received["id"]
            and item.get("world_version") == received["version"]
        ]
    if len(chosen) == 1:
        item = chosen[0]
    elif len(declared) == 1:
        item = declared[0]
    else:
        return _identity(world_id, content_version, None)
    return _identity(
        item.get("world_id"), item.get("world_version"), item.get("world_format")
    )


def accept(
    document: dict,
    *,
    sha256: str,
    world_id: str,
    content_version: str,
    root: Path = REALIZATIONS,
) -> dict:
    """Return the realization that builds this spec, or refuse before Gazebo starts.

    ``document`` is the parsed world spec. ``sha256`` is the digest of the bytes
    the caller parsed. Nothing in this package opens a world file.
    """
    _require_sha256(sha256)
    received = _require_document(document)
    declared = load_realizations(root)
    matches = [
        item
        for item in declared
        if item.get("world_id") == world_id
        and item.get("world_version") == content_version
        and item.get("world_id") == received["id"]
        and item.get("world_version") == received["version"]
        and item.get("world_format") == received["format"]
        and all(item.get(key) for key in ("world_id", "world_version", "world_format"))
    ]
    if len(matches) == 1:
        return matches[0]
    expected = _declared_expected(declared, world_id, content_version, received)
    # When the request names a spec the document itself does not, report the
    # request. Otherwise report the document, which is the spec that arrived.
    if (world_id, content_version) != (received["id"], received["version"]) and not any(
        item.get("world_id") == world_id
        and item.get("world_version") == content_version
        for item in declared
    ):
        received = _identity(world_id, content_version, received["format"])
    raise SpecMismatch(expected, received)


def translate(
    document: dict,
    *,
    sha256: str,
    world_id: str,
    content_version: str,
    root: Path = REALIZATIONS,
) -> str:
    """Translate the caller's world spec to SDF. Gazebo is not started."""
    return to_sdf(
        document,
        accept(
            document,
            sha256=sha256,
            world_id=world_id,
            content_version=content_version,
            root=root,
        ),
    )


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def supported(world: dict, extension: dict) -> None:
    """Raise Unsupported for the first declared feature that cannot be mapped."""
    fid, ver = world.get("id", "?"), world.get("content_version", "?")
    world_format = world.get("format")
    if world_format not in SUPPORTED_FORMATS:
        raise Unsupported(fid, ver, f"world format {world_format!r}")
    for key in sorted(set(world) - WORLD_KEYS):
        raise Unsupported(fid, ver, f"top-level field {key!r}")
    if "boundaries" in world:
        problem = _boundaries_problem(world["boundaries"])
        if problem:
            raise Unsupported(fid, ver, problem)
    if world_format == "livingproof-world/0.3":
        problem = _traversals_problem(world)
        if problem:
            raise Unsupported(fid, ver, problem)
    elif "traversals" in world:
        raise Unsupported(fid, ver, f"traversals in world format {world_format!r}")
    if world.get("units") != "m":
        raise Unsupported(fid, ver, f"units {world.get('units')!r}")
    for geometry in world["geometry"]:
        if geometry.get("type") != "box":
            raise Unsupported(
                fid,
                ver,
                f"geometry {geometry.get('name')!r} type {geometry.get('type')!r}",
            )
        if geometry.get("role") not in ("floor", "wall"):
            raise Unsupported(
                fid,
                ver,
                f"geometry {geometry.get('name')!r} role {geometry.get('role')!r}",
            )
        for key in sorted(set(geometry) - GEOMETRY_KEYS):
            raise Unsupported(
                fid, ver, f"geometry {geometry.get('name')!r} field {key!r}"
            )
    for place in world["places"]:
        allowed = PLACE_KEYS.get(place.get("type"))
        if allowed is None:
            raise Unsupported(
                fid, ver, f"place {place.get('name')!r} type {place.get('type')!r}"
            )
        for key in sorted(set(place) - allowed):
            raise Unsupported(fid, ver, f"place {place.get('name')!r} field {key!r}")
    for key in sorted(set(extension) - EXTENSION_KEYS[""] - {"_path"}):
        raise Unsupported(fid, ver, f"extension field {key!r}")
    if (
        extension.get("world_id"),
        extension.get("world_version"),
        extension.get("world_format"),
    ) != (fid, ver, world.get("format")):
        raise Unsupported(
            fid, ver, "extension written for another world, version, or format"
        )
    for section in ("physics", "surface", "probe"):
        values = extension.get(section)
        if not isinstance(values, dict):
            raise Unsupported(fid, ver, f"extension section {section!r} missing")
        for key in sorted(set(values) - EXTENSION_KEYS[section]):
            raise Unsupported(fid, ver, f"extension field {section}.{key!r}")
        for key in REQUIRED[section]:
            if key not in values:
                raise Unsupported(fid, ver, f"extension field {section}.{key} missing")
        for key in sorted(values):
            if (section, key) in ZERO_ONLY and values[key] != 0:
                raise Unsupported(
                    fid,
                    ver,
                    f"extension {section}.{key} = {values[key]!r} would move the "
                    "collision boundary (must be 0)",
                )
    step = extension["physics"].get("max_step_size")
    if not _number(step) or step <= 0:
        raise Unsupported(fid, ver, f"extension physics.max_step_size {step!r}")
    gravity = extension["physics"].get("gravity")
    if not (
        isinstance(gravity, list)
        and len(gravity) == 3
        and all(_number(v) for v in gravity)
    ):
        raise Unsupported(fid, ver, f"extension physics.gravity {gravity!r}")
    if extension["physics"].get("engine") not in ENGINES:
        raise Unsupported(
            fid, ver, f"physics engine {extension['physics'].get('engine')!r}"
        )
    for key in ("radius", "density", "mu", "effort_limit", "max_speed"):
        value = extension["probe"].get(key)
        if not _number(value) or value < 0:
            raise Unsupported(fid, ver, f"extension probe.{key} {value!r}")


def _boundaries_problem(value) -> str | None:
    """Why ``boundaries`` is malformed, or None: 3+ floor-plane vertices, one named edge each."""
    if not isinstance(value, dict):
        return "boundaries must be an object"
    for key in sorted(set(value) - {"vertices", "edges"}):
        return f"boundaries has an unknown field {key!r}"
    vertices, edges = value.get("vertices"), value.get("edges")
    if not isinstance(vertices, list) or not isinstance(edges, list):
        return "boundaries vertices and edges must be lists"
    if len(vertices) < 3:
        return "boundaries vertices must have at least 3 points"
    for index, vertex in enumerate(vertices):
        if not (
            isinstance(vertex, list)
            and len(vertex) == 2
            and all(_number(n) for n in vertex)
        ):
            return f"boundaries vertices[{index}] must be a list of 2 numbers"
    if len(edges) != len(vertices):
        return "boundaries must have one edge per vertex"
    for index, edge in enumerate(edges):
        if not isinstance(edge, dict) or set(edge) != {"name", "kind"}:
            return f"boundaries edges[{index}] must have exactly name and kind"
        if not isinstance(edge["name"], str) or not edge["name"]:
            return f"boundaries edges[{index}] name must be a non-empty string"
        if edge["kind"] not in BOUNDARY_KINDS:
            return f"boundaries edges[{index}] kind must be one of {BOUNDARY_KINDS}"
    return None


def _traversals_problem(world: dict) -> str | None:
    """Why ``traversals`` is malformed or references unknown places, or None."""
    traversals = world.get("traversals")
    if not isinstance(traversals, list) or not traversals:
        return "traversals must be a non-empty list"
    places = {
        place.get("name")
        for place in world.get("places", [])
        if isinstance(place, dict) and isinstance(place.get("name"), str)
    }
    seen_names: set[str] = set()
    for index, item in enumerate(traversals):
        if not isinstance(item, dict):
            return f"traversals[{index}] must be an object"
        if set(item) != TRAVERSAL_KEYS:
            return (
                f"traversals[{index}] must have exactly "
                f"{', '.join(sorted(TRAVERSAL_KEYS))}"
            )
        name = item["name"]
        if not isinstance(name, str) or not name:
            return f"traversals[{index}].name must be a non-empty string"
        if name in seen_names:
            return f"traversals[{index}].name {name!r} is duplicated"
        seen_names.add(name)
        for field in TRAVERSAL_PLACE_FIELDS:
            target = item[field]
            if not isinstance(target, str) or not target:
                return f"traversals[{index}].{field} must be a non-empty string"
            if target not in places:
                return f"traversals[{index}].{field} names unknown place {target!r}"
    return None


def _v(values) -> str:
    return " ".join(repr(float(v)) for v in values)


def _pose(xyz, yaw_deg=0.0) -> str:
    return f"{_v(xyz)} 0 0 {math.radians(yaw_deg)!r}"


def place_points(world: dict) -> list[tuple[str, list[float], float | None]]:
    """(marker name, xyz, yaw or None) for every named place."""
    out = []
    for place in world["places"]:
        name, kind = place["name"], place["type"]
        if kind == "segment":
            out.append((name, place["reference"], None))
            out += [
                (f"{name}/{i}", point, None) for i, point in enumerate(place["points"])
            ]
        elif kind == "polyline":
            out += [
                (f"{name}/{i}", point, None) for i, point in enumerate(place["points"])
            ]
        elif kind == "pose":
            out.append((name, place["position"], float(place["yaw_deg"])))
        elif kind == "region":
            out.append((f"{name}/min", [place["x"][0], place["y"][0], 0.0], None))
            out.append((f"{name}/max", [place["x"][1], place["y"][1], 0.0], None))
    return out


def link_name(marker: str) -> str:
    return marker.replace("/", "--")


def to_sdf(
    world: dict,
    extension: dict,
    probe: list[float] | None = None,
    cameras: str = "",
    robot_sdf: str = "",
) -> str:
    """Translate a world spec to SDF 1.9. Geometry is copied verbatim."""
    supported(world, extension)
    physics, surface_values = extension["physics"], extension["surface"]
    surface = (
        f"<surface><friction><ode><mu>{surface_values['mu']}</mu>"
        f"<mu2>{surface_values['mu2']}</mu2></ode></friction>"
        f"<contact><ode><kp>{surface_values['kp']}</kp><kd>{surface_values['kd']}</kd>"
        f"<max_vel>{surface_values['max_vel']}</max_vel>"
        f"<min_depth>{surface_values['min_depth']}</min_depth>"
        f"<soft_cfm>{surface_values['soft_cfm']}</soft_cfm></ode>"
        "</contact></surface>"
    )
    colours = {"floor": "0.80 0.82 0.85 1", "wall": "0.45 0.50 0.58 1"}
    out = [
        '<?xml version="1.0" ?>',
        '<sdf version="1.9">',
        f"  <world name={quoteattr(world['id'])}>",
        f"    <gravity>{_v(physics['gravity'])}</gravity>",
        (
            '    <physics name="fixed" type="ignored">'
            f"<max_step_size>{physics['max_step_size']}</max_step_size>"
            "<real_time_factor>0</real_time_factor></physics>"
        ),
        (
            '    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics">'
            f"<engine><filename>gz-physics-{physics['engine']}-plugin</filename></engine>"
            "</plugin>"
        ),
        '    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>',
        (
            '    <plugin filename="gz-sim-scene-broadcaster-system" '
            'name="gz::sim::systems::SceneBroadcaster"/>'
        ),
        (
            "    <scene><ambient>0.6 0.6 0.6 1</ambient><background>0.12 0.14 0.18 1"
            "</background><shadows>false</shadows></scene>"
        ),
        (
            '    <light name="sun" type="directional"><pose>0 0 8 0 0 0</pose>'
            "<direction>-0.3 0.2 -1</direction><diffuse>0.9 0.9 0.9 1</diffuse></light>"
        ),
    ]
    for geometry in world["geometry"]:
        box = f"<geometry><box><size>{_v(geometry['size'])}</size></box></geometry>"
        out.append(
            f"    <model name={quoteattr(geometry['name'])}><static>true</static>"
            f'<pose>{_pose(geometry["centre"])}</pose><link name="link">'
            f'<collision name="collision">{box}{surface}</collision>'
            f'<visual name="visual">{box}<material><diffuse>'
            f"{colours[geometry['role']]}</diffuse>"
            f"<ambient>{colours[geometry['role']]}</ambient></material></visual>"
            "</link></model>"
        )
    out.append('    <model name="places"><static>true</static>')
    for marker, xyz, yaw in place_points(world):
        size = "0.24 0.06 0.01" if yaw is not None else "0.04 0.04 0.01"
        rgba = "0.1 0.3 0.9 1" if yaw is not None else "1 0.5 0 1"
        out.append(
            f"      <link name={quoteattr(link_name(marker))}>"
            f"<pose>{_pose(xyz, yaw or 0.0)}</pose>"
            f'<visual name="v"><geometry><box><size>{size}</size></box></geometry>'
            f"<material><diffuse>{rgba}</diffuse><ambient>{rgba}</ambient></material>"
            "</visual></link>"
        )
    region = next(
        (place for place in world["places"] if place["type"] == "region"), None
    )
    if region:
        centre = [
            (region["x"][0] + region["x"][1]) / 2,
            (region["y"][0] + region["y"][1]) / 2,
            0.0006,
        ]
        size = [region["x"][1] - region["x"][0], region["y"][1] - region["y"][0], 0.001]
        out.append(
            f'      <link name="region-visual--{escape(region["name"])}">'
            f"<pose>{_pose(centre)}</pose>"
            f'<visual name="v"><geometry><box><size>{_v(size)}</size></box></geometry>'
            "<material><diffuse>0.1 0.6 0.5 1</diffuse><ambient>0.1 0.6 0.5 1</ambient>"
            "</material></visual></link>"
        )
    out.append("    </model>")
    if probe is not None:
        probe_values = extension["probe"]
        radius = probe_values["radius"]
        mass = probe_values["density"] * 4 / 3 * math.pi * radius**3
        inertia = 0.4 * mass * radius * radius
        small = (
            "<inertial><mass>0.01</mass><inertia><ixx>1e-5</ixx><iyy>1e-5</iyy>"
            "<izz>1e-5</izz></inertia></inertial>"
        )
        limit = (
            f"<limit><lower>-1e6</lower><upper>1e6</upper>"
            f"<effort>{probe_values['effort_limit']}</effort>"
            f"<velocity>{probe_values['max_speed']}</velocity></limit>"
        )
        out += [
            f'    <model name="probe"><pose>{_v(probe)} 0 0 0</pose>',
            f'      <link name="slide-x">{small}</link><link name="slide-y">{small}</link>',
            (
                f'      <link name="ball"><inertial><mass>{mass!r}</mass><inertia>'
                f"<ixx>{inertia!r}</ixx><iyy>{inertia!r}</iyy><izz>{inertia!r}</izz>"
                "</inertia></inertial>"
                f'<collision name="collision"><geometry><sphere><radius>{radius}</radius>'
                "</sphere></geometry>"
                f"<surface><friction><ode><mu>{probe_values['mu']}</mu>"
                f"<mu2>{probe_values['mu']}</mu2></ode></friction>"
                f"<contact><ode><kp>{surface_values['kp']}</kp><kd>{surface_values['kd']}</kd>"
                f"<max_vel>{surface_values['max_vel']}</max_vel>"
                "<min_depth>0</min_depth></ode></contact></surface></collision>"
                f'<visual name="visual"><geometry><sphere><radius>{radius}</radius></sphere>'
                "</geometry><material><diffuse>0.95 0.45 0.1 1</diffuse></material></visual>"
                '<sensor name="contact" type="contact"><always_on>true</always_on>'
                "<update_rate>0</update_rate><contact><collision>collision</collision>"
                "<topic>/probe/contact</topic></contact></sensor></link>"
            ),
            (
                f'      <joint name="probe-x" type="prismatic"><parent>world</parent>'
                f"<child>slide-x</child><axis><xyz>1 0 0</xyz>{limit}</axis></joint>"
            ),
            (
                f'      <joint name="probe-y" type="prismatic"><parent>slide-x</parent>'
                f"<child>slide-y</child><axis><xyz>0 1 0</xyz>{limit}</axis></joint>"
            ),
            (
                '      <joint name="probe-z" type="prismatic"><parent>slide-y</parent>'
                "<child>ball</child><axis><xyz>0 0 1</xyz>"
                "<limit><lower>-1e6</lower><upper>1e6</upper></limit></axis></joint>"
            ),
            "    </model>",
        ]
    if robot_sdf:
        out.append(robot_sdf)
    if cameras:
        out.insert(
            4,
            '    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">'
            "<render_engine>ogre2</render_engine></plugin>",
        )
        out.append(cameras)
    out += ["  </world>", "</sdf>"]
    return "\n".join(out) + "\n"


def sdf_check(path: Path) -> dict:
    """Native SDFormat validation with `gz sdf -k`."""
    done = subprocess.run(
        ["gz", "sdf", "-k", str(path)],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    text = (done.stdout + done.stderr).strip()
    return {
        "status": "PASS" if done.returncode == 0 and "Valid" in text else "FAIL",
        "method": "gz sdf -k",
        "output": text[-500:],
    }


def _worker(sdf: str, scenario: dict, timeout: float = 300) -> dict:
    with tempfile.TemporaryDirectory(prefix="gazebo-world-") as tmp:
        path = Path(tmp) / "world.sdf"
        path.write_text(sdf)
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "livingproof_sim_gazebo._world_worker",
                str(path),
                json.dumps(scenario),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    if done.returncode != 0:
        raise RuntimeError(
            f"Gazebo worker failed ({done.returncode}): {done.stderr[-2000:]}"
        )
    return json.loads(done.stdout.strip().splitlines()[-1])


def boxes_reached(
    samples: list[dict], boxes: dict, radius: float, tol: float, skip=("floor",)
) -> list[str]:
    """Names of boxes whose surface the sphere came within ``tol`` of.

    Uses the sampled probe centre and the loaded world's axis-aligned boxes.
    """
    hit = set()
    for name, box in boxes.items():
        if name in skip:
            continue
        lo, hi = box["min"], box["max"]
        for sample in samples:
            centre = (sample["x"], sample["y"], sample["z"])
            distance = math.sqrt(
                sum(
                    max(lo[i] - centre[i], 0.0, centre[i] - hi[i]) ** 2
                    for i in range(3)
                )
            )
            if distance - radius <= tol:
                hit.add(name)
                break
    return sorted(hit)


def probe_start(world: dict, extension: dict) -> list[float]:
    """Sphere centre at the spec's spawn-centre, lifted by the realization radius.

    The place is on the floor. The sphere centre sits one radius above that point
    so the probe starts in contact with the floor rather than inside it.
    """
    poses = [place for place in world["places"] if place["type"] == "pose"]
    centre = next(
        (place["position"] for place in poses if place["name"] == "spawn-centre"),
        poses[0]["position"] if poses else [0.0, 0.0, 0.0],
    )
    return [
        float(centre[0]),
        float(centre[1]),
        float(centre[2]) + extension["probe"]["radius"],
    ]


def observe(sdf: str, world: dict, extension: dict) -> dict:
    """Run the probe in Gazebo and return geometry, places, gravity and a reload.

    The return value is the raw readback. It is not a run-result document.
    """
    models = [geometry["name"] for geometry in world["geometry"]]
    markers = [marker for marker, _, _ in place_points(world)]
    step = extension["physics"]["max_step_size"]
    scenario = {
        "reset": {"speed": extension["probe"]["max_speed"], "seconds": 1.0},
        "markers": markers,
        "models": models,
        "dt": step,
    }
    driven = _worker(sdf, scenario)
    reloaded = _worker(sdf, {**scenario, "reset": {"speed": 0.0, "seconds": 0.0}})
    return {
        "before": driven["before"],
        "after": reloaded["before"],
        "moved_x": driven["moved_x"],
    }
