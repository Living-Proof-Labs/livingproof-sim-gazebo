# World realization

This package builds a world the caller already has. Translation takes four
arguments: the parsed world document, the SHA-256 of those bytes, the world id,
and the content version. It does not open a world file from this package, and it
does not download one.

Gazebo-only settings live under `src/livingproof_sim_gazebo/realizations/`. Each
`*.gazebo.json` file names the spec it builds with `world_id`, `world_version`,
and `world_format`. Those three values are required and must be non-empty.
Geometry and named places come from the caller's document. The realization
cannot replace them.

```python
from livingproof_sim_gazebo.realization import translate

sdf = translate(
    document,
    sha256=digest,
    world_id="hallway-open",
    content_version="0.1.0",
)
```

`document` is the parsed spec. `digest` is
`hashlib.sha256(raw_bytes).hexdigest()`. `world_id` and `content_version` must
be the document's `id` and `content_version`.

## Supported worlds

| World | Realization |
|---|---|
| hallway-open 0.1.0 (`livingproof-world/0.1`) | `realizations/hallway-open-0.1.0.gazebo.json` |
| hallway-open 0.2.0 (`livingproof-world/0.1`) | `realizations/hallway-open-0.2.0.gazebo.json` |
| hallway-corner 0.3.0 (`livingproof-world/0.3`) | `realizations/hallway-corner-0.3.0.gazebo.json` |

hallway-open 0.2.0 adds `boundaries`, the region a runner ends a trial at. The
simulator never ends a trial, so `boundaries` is checked for shape (at least 3
floor-plane vertices, one edge per vertex, each with a non-empty `name` and a
`kind` of `wall` or `floor-edge`) and builds nothing. A malformed `boundaries` is
`UNSUPPORTED`. Geometry and places are unchanged, so both versions build the
same SDF.

hallway-corner 0.3.0 uses `livingproof-world/0.3`, which adds `traversals`
naming existing places (`from`, `start`, `route`, `finish`). `traversals` is
checked for shape and place references and builds nothing extra. Missing or
malformed `traversals`, or `traversals` declared on a `livingproof-world/0.1`
spec, raise `UNSUPPORTED`.

## Refusal before Gazebo starts

If the document's id, content version, or format does not match the realization,
translation raises `SpecMismatch` and does not start Gazebo. The message names
the expected id, version, and format and the received id, version, and format:

```text
world spec does not match this Gazebo realization, so Gazebo was not started:
expected id 'hallway-open', version '0.1.0', format 'livingproof-world/0.1';
received id 'hallway-closed', version '0.1.0', format 'livingproof-world/0.1'.
```

Pass a document whose `id`, `content_version`, and `format` equal that
realization, with the same world id and content version:

```python
translate(document, sha256=digest, world_id="hallway-open", content_version="0.1.0")
```

A digest that is not 64 lowercase hexadecimal characters raises `SpecError`
with the same shape of example. Gazebo is not started in that case either.

## Translation to SDF

`translate` returns SDF 1.9 for a spec this realization can map.

- Each geometry box becomes a static model with the same name. The model pose
  is the box centre. The collision and visual box size is the declared size,
  copied verbatim.
- Places become marker links in a static, collision-free `places` model. A
  pose or a segment reference keeps the place name. Each segment or polyline
  point `i` becomes `<place>--<i>`. A region becomes `<place>--min` and
  `<place>--max`.
- The world SDF has no robot and no probe. A probe is added only when a check
  asks for one.
- `gz sdf -k` must accept the SDF. The test suite runs that check.

## Gazebo-only settings

Each `realizations/*.gazebo.json` file allows only these keys:

| Section | Keys |
|---|---|
| (top level) | `world_id`, `world_version`, `world_format`, `note`, `physics`, `surface`, `probe` |
| `physics` | `engine` (`dartsim` only), `max_step_size`, `gravity` |
| `surface` | `mu`, `mu2`, `kp`, `kd`, `max_vel`, `min_depth`, `soft_cfm` |
| `probe` | `radius`, `density`, `mu`, `drive`, `effort_limit`, `max_speed` |

Any other key, including `geometry`, `places`, a contact margin, a surface
layer, or an offset, is unsupported. `surface.min_depth` and `surface.soft_cfm`
let bodies sink into each other, so they must be `0`. Any other value is
unsupported.

## Unsupported features

A feature or setting that cannot be mapped raises
`UNSUPPORTED: <world> <version>: <feature>`. For example:
`UNSUPPORTED: hallway-open 0.1.0: geometry 'wall-left' type 'mesh'`.
Nothing is substituted.

## Checks

Pytest loads a fixture spec from `tests/fixtures/worlds/`, translates it, runs
the probe in Gazebo, and asserts geometry, places, gravity, and reset against
that spec and its realization. The fixture directory's `PROVENANCE.json` names
the livingproof-worlds tag and commit the spec was copied from. The package
does not import that fixture.

The probe is a sliding sphere: three prismatic joints and no rotation. Its
radius, density, friction, and speed limit come from the realization. It starts
at the spec place `spawn-centre`, one radius above the floor. Joint velocity
commands drive it. It is not teleported.

Gazebo Sim 8 with dartsim cannot reset in-process. The reset check is a reload:
one server reads the world and moves the probe, and a fresh server loads the
same SDF. Geometry, places, and the probe start must match again within the
spec's distance tolerance. Gravity read from the running world must match the
realization.

These checks do not write a run-result document, a grade, or a pass/fail record.
