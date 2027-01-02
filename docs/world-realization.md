# World realization

This package builds a world the caller already has. Translation takes four
arguments: the parsed world document, the SHA-256 of those bytes, the world id,
and the content version. It does not open a world file from this package, and it
does not download one.

Legacy and explicit override settings live under
`src/livingproof_sim_gazebo/realizations/` (`livingproof-world/0.4` defaults
live in `DEFAULT_REALIZATION_SETTINGS` in `realization.py`). Each
`*.gazebo.json` file names the spec it builds with `world_id`, `world_version`,
and `world_format`. Those three values are required and must be non-empty
strings.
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
| hallway-open 0.9.0 (`livingproof-world/0.1`) | `realizations/hallway-open-0.9.0.gazebo.json` |
| hallway-corner 0.3.0 (`livingproof-world/0.3`) | `realizations/hallway-corner-0.3.0.gazebo.json` |
| hallway-corner 0.4.0 (`livingproof-world/0.3`) | `realizations/hallway-corner-0.4.0.gazebo.json` |
| Any `livingproof-world/0.4` spec (including `livingproof-worlds` `v2.5.0`: `hallway-open` `0.3.0`–`0.8.0`, `stairs-straight` `0.1.0`, `ramp-ada` `0.1.0`, `ramp-industrial` `0.1.0`, `floor-uneven` `0.1.0`; and `v2.7.0`: `hallway-open` `0.10.0`–`0.15.0`, `stairs-straight` `0.2.0`, `ramp-ada` `0.2.0`, `ramp-industrial` `0.2.0`, `floor-uneven` `0.2.0`) | `default_realization()` (`DEFAULT_REALIZATION_SETTINGS`) unless overridden by an explicit `*.gazebo.json` |

hallway-open 0.2.0 adds `boundaries`, the region a runner ends a trial at. The
simulator never ends a trial, so `boundaries` is checked for shape (at least 3
floor-plane vertices, one edge per vertex, each with a unique non-empty `name`
and a `kind` of `wall`, `floor-edge` or `finish-line`) and builds nothing. A malformed
`boundaries` is `UNSUPPORTED`. Geometry and places are unchanged, so both
versions build the same SDF.

hallway-open 0.9.0 keeps `livingproof-world/0.1`, extends the floor 1.0 m beyond
`exit` (to `x = +4.0 m`), and declares `exit` as `finish-line`, leaving walls,
places, and physics unchanged.

hallway-corner 0.3.0 uses `livingproof-world/0.3`, which adds `traversals`
naming existing places (`from` and `finish`: `segment`, `start`: `pose`,
`route`: `polyline`), with non-empty unique traversal names and
`from != finish`. `traversals` is checked for shape and place references and
builds nothing extra. Missing or malformed `traversals`, or `traversals`
declared on a `livingproof-world/0.1` spec, raise `UNSUPPORTED`.

### `livingproof-world/0.4` geometry roles and elevated places

`accept()` automatically dispatches `livingproof-world/0.4` specs to
`default_realization()` (using the same canonical `physics`, `surface`, and
`probe` settings as the shipped `*.gazebo.json` files) when no explicit
`*.gazebo.json` realization exists for the requested or document
`(world_id, content_version)`, the caller passes matching ASCII `world_id` and
`content_version` tokens (1–128 characters, starting with an ASCII letter or
digit followed by ASCII letters, digits, `.`, `_`, `+`, or `-`; the
128-character limit is a defensive simulator bound tighter than
`world-0.4.schema.json`, which sets no `maxLength`, while the character set is
broader than the schema's `id` and `content_version` patterns), and the lookup
uses the package's built-in `REALIZATIONS` directory. Upcoming
`livingproof-world/0.4` worlds therefore work without per-version boilerplate.
Explicit `*.gazebo.json` files still take precedence and cannot be bypassed by
`0.4` format drift; custom `root` directories retain strict file-only matching.

For `livingproof-world/0.4` specs, `dimensions` keys are restricted to
`clear_width`, `wall_height`, `wall_thickness`, and `floor_thickness`
(rejecting unknown keys, `str`-subclass keys, and legacy `0.1` keys `length`
and `exterior_width`). `wall_height` is required and must be finite and
strictly positive; when present, optional `clear_width`, `wall_thickness`, and
`floor_thickness` must also be finite and strictly positive (omitting optional
keys, `boundaries`, and metadata-only fields `title`, `description`,
`specification`, `frame`, `tolerances`, `provenance`, and `license` remains
supported for minimal fixtures; when present, those metadata-only fields are not
validated by the translator, matching `livingproof-sim-mujoco`, because schema
validation — including `world-0.4.schema.json`'s `^[a-z][a-z0-9-]*$` name
pattern and `livingproof-worlds`'s layout, overlap, floor-coverage,
surface-support, and boundary-polygon checks — belongs to the caller and
verifier).

Supported `0.4` additions (kept strictly rejected on `0.1` and `0.3` specs):

- Raised axis-aligned box roles standing on `z = 0` (within `1e-6` m floor
  tolerance) below `wall_height` (with `1e-9` m margin):
  `threshold`, `coaming`, `obstacle`, and `step`.
- Pitched ramps (`role: "ramp"`, `type: "box"`): `size` is
  `[length, width, thickness]` along the ramp's own frame (`length` along
  `axis`), pitched by `pitch_deg` (`1e-9 < |pitch_deg| <= 45`) so positive
  `pitch_deg` raises the `+axis` end. Corner heights must satisfy
  `min z >= -1e-6` m and `max z < wall_height - 1e-9` m. Translated as an
  oriented static box (`roll = +pitch_deg` for `axis: "y"` with swapped
  `x`/`y` local box size; `pitch = -pitch_deg` for `axis: "x"`).
- Stepped ramps (`role: "ramp"`, `type: "steps"`): expanded into `steps`
  axis-aligned box collisions and visuals with equal horizontal run and
  cross-width and cumulatively increasing heights (`rise`, `2 * rise`, ...,
  `steps * rise`) resting on the ramp base, inside a single static model
  named after the ramp (`collision` names `step-1` .. `step-N`). `steps` is
  capped at `MAX_RAMP_STEPS` (`1024`), a defensive simulator bound tighter than
  `world-0.4.schema.json`, which sets no `maximum`. Expanded step names
  (`<name>-step-1` .. `<name>-step-N`) may not collide with any other declared
  geometry name in either declaration order (matching `livingproof-sim-mujoco`,
  and also catching a stepped ramp whose raw name matches an earlier stepped
  ramp's expanded step name).
- Elevated `region` places with optional `z` (`0 <= z < wall_height - 1e-9`,
  default `0.0`); `pose`, `segment`, and `polyline` points/references also
  require `0 <= z < wall_height - 1e-9`.
- Contacts for every geometry item (including `threshold`, `coaming`,
  `obstacle`, `step`, pitched `ramp`, and stepped `ramp`) are reported in
  `values["contacts"]` under the geometry's declared `name`, keeping hazard
  and ramp contacts distinguishable from `wall` and `floor` contacts within
  the `livingproof-sim` `values.schema.json` contract. Contacts are computed
  analytically from world poses and the spec using a `1e-6` m tolerance with
  `depth` clamped to `>= 0.0` (whereas `livingproof-sim-mujoco` reports solver
  contacts with signed `-contact.dist` with world `contact.margin` pinned to
  `0`; because `livingproof-evaluator-scenario` skips only `depth < 0`, a
  near-miss within `1e-6` m reported at `depth: 0.0` is recorded as a contact
  hit (`FAIL` under `fail_when: "not-empty"`, while `greater-than-limit` still
  returns `PASS` for limits `>= 0.0`)). In probe mode, Gazebo emits only
  `base_pose` and `contacts` (omitting `sensors` and `joints`, whereas
  `livingproof-sim-mujoco` also emits empty `"sensors": {}` and
  `"joints": {}`), and places the
  probe tangent to the supporting surface at `start` (offset by `+radius`
  along the surface normal, falling back to `spawn-centre`, else the first
  `pose` place, else `[0, 0, 0]` when a spec without `traversals` has no
  `pose` place), whereas `livingproof-sim-mujoco` drops the probe from
  `0.75` m above the `start` pose (or from `[0, 0, 0.75]` when `start` is
  omitted, without a `spawn-centre` fallback). When the probe or a
  robot collider touches multiple steps of the same stepped ramp
  simultaneously, Gazebo reports a single entry under the ramp's declared
  `name` keeping the deepest penetration (whereas `livingproof-sim-mujoco`
  emits one entry per solver contact point, all under the ramp's declared
  `name`).
- Additional validator and default differences from `livingproof-sim-mujoco`:
  - `livingproof-world/0.2` is rejected as an unsupported format by
    `supported()` / `to_sdf()` (or by `translate()` when paired with a custom
    `*.gazebo.json` realization). Because no `*.gazebo.json` realization ships
    for `hallway-corner` `0.1.0` (`livingproof-world/0.2`) or `hallway-corner`
    `0.2.0` (`livingproof-world/0.3`), `accept()`, `translate()`, and
    `GazeboSimulator.setup()` refuse both earlier as `unregistered`.
  - Custom `*.gazebo.json` files may vary `physics.max_step_size`,
    `physics.gravity`, `probe.radius`, `probe.density`, `probe.mu`,
    `probe.effort_limit`, and `probe.max_speed` within the bounds listed under
    [Gazebo-only settings](#gazebo-only-settings), whereas
    `livingproof-sim-mujoco` pins `option.gravity`, `option.timestep`,
    `probe.radius`, `probe.density`, `probe.friction[0]`, and
    `probe.max_speed`. In `DEFAULT_REALIZATION_SETTINGS`, shared physical
    parameters match MuJoCo's canonical defaults aside from Gazebo-native
    `max_step_size: 0.001` s vs MuJoCo's `0.002` s, while engine-specific keys
    and `ROLE_COLOURS` differ (every role except `floor` differs in RGB, while
    `wall` alpha is `0.45` in both to keep the robot visible in screencasts).
  - On the built-in `livingproof-world/0.4` `default_realization()` fallback
    path, Gazebo enforces `IDENTITY_TOKEN`; Gazebo also rejects duplicate
    realization files, `traversals` on `0.1` (whereas `livingproof-sim-mujoco`
    accepts `traversals` on `0.1` and `0.2`), unknown `0.4` `dimensions` keys
    and invalid optional `clear_width`, `wall_thickness`, or `floor_thickness`
    (whereas `livingproof-sim-mujoco` validates only `dimensions.wall_height`
    on `0.4`), and omitted `region` `z` (`0.0`) at or above
    `wall_height - 1e-9` (whereas `livingproof-sim-mujoco` checks `z` only when
    present on the place).
  - Gazebo enforces `MAX_RAMP_STEPS` (`1024`), `RESERVED_MODEL_NAMES`,
    stepped-ramp float-integrity checks, box/corner overflow guards, `place`
    names that collide with geometry names on `0.1`, `0.3`, and `0.4`, XML 1.0
    invalid characters in world `id`, `content_version`, geometry `name`, and
    place `name`, empty or duplicate `boundaries` edge names, and non-exact
    primitive subclasses (such as `str` or `int` subclasses). On `0.1` and
    `0.3` (where `livingproof-sim-mujoco` omits or defers these checks), Gazebo
    also rejects empty `geometry` (`[]`), non-finite or non-increasing `region`
    intervals (`x`, `y`), and missing `region.x`/`y` or `segment.reference`
    (raising `Unsupported` rather than `KeyError`), and on `0.3` rejects
    malformed `traversals` (empty or duplicate names, `from == finish`, and
    place types).
  - Gazebo emits the `<!-- livingproof:world ... -->` provenance comment only
    for `livingproof-world/0.4` (and omits `"sha256"` on direct `to_sdf()` calls
    with `sha256=None`), whereas `livingproof-sim-mujoco` requires `sha256` and
    writes `<custom><text name="livingproof:world" .../></custom>` across all supported
    formats (`0.1`–`0.4`).
  - `region` visual slabs are opaque (`alpha=1`) in Gazebo versus translucent
    (`alpha=0.25`) in `livingproof-sim-mujoco`.
  - Place `z` bounds require `0 <= z < wall_height - 1e-9` (matching
    `livingproof-sim-mujoco`), stricter than `livingproof-worlds`, which allows
    `z >= -1e-9` on non-`region` places and imposes no `wall_height` upper cap
    on places.
  - Gazebo evaluates `wall_height - 1e-9` using exact `Fraction` arithmetic
    for integer boundaries and an error-bounded float64 fast path with exact
    `Fraction` fallback for floats rather than unguarded IEEE-754 float64
    subtraction; raises `SpecError` rather than `ValueError` for invalid
    `sha256` types or malformed hex strings; and raises `SpecMismatch` rather
    than `Mismatch` when caller-supplied and spec identities disagree.

## Refusal before Gazebo starts

If the document's id, content version, or format does not match the realization,
translation raises `SpecMismatch` and does not start Gazebo. The message names
the expected id, version, and format and the received id, version, and format:

```text
world spec does not match this Gazebo realization, so Gazebo was not started: expected id 'hallway-open', version '0.1.0', format 'livingproof-world/0.1'; received id 'hallway-closed', version '0.1.0', format 'livingproof-world/0.1'. Pass the parsed world document, the SHA-256 of those bytes, and the same world id and content version. Example: translate(document, sha256=digest, world_id='hallway-open', content_version='0.1.0').
```

Pass a document whose `id`, `content_version`, and `format` equal that
realization, with the same world id and content version:

```python
translate(document, sha256=digest, world_id="hallway-open", content_version="0.1.0")
```

A digest that is not 64 lowercase hexadecimal characters raises `SpecError`
with the same shape of example. `SpecMismatch` distinguishes the refusal cause
when no single valid realization matches:

- When no realization is registered for the requested or received world id and
  version, it reports `(no registered realization)` and directs the caller to
  either use a `livingproof-world/0.4` spec with matching valid identity tokens
  in the built-in realizations directory or add a matching `*.gazebo.json` file
  (naming the custom directory when one was passed).
- When multiple `*.gazebo.json` files match the same world id and version, it
  reports `(duplicate realization files)` and instructs keeping only one.
- When the selected (matched or sole) `*.gazebo.json` file has a missing,
  empty, or non-string `world_id` or `world_version`, it reports the invalid
  identity and instructs setting both to non-empty strings.
- When the selected (matched or sole) `*.gazebo.json` file has a missing,
  empty, or non-string `world_format`, it reports the invalid `world_format`
  and instructs setting it to a non-empty string.
- When a `livingproof-world/0.4` spec has matching requested and received world
  id and version, matches no explicit realization in the built-in directory, and
  has invalid identity tokens, it reports the allowed ASCII token format.

Gazebo is not started in any of these cases.

## Translation to SDF

`translate` returns SDF 1.9 for a spec this realization can map.

- For `livingproof-world/0.4` specs, a `<!-- livingproof:world {...} -->` XML
  comment inside `<world>` records `world_id`, `world_version`, `world_format`,
  and (when supplied via `translate` or `sha256=`) `sha256` as JSON with any
  `--`, `<`, `>`, and `DEL` (`\u007f`) escaped. Legacy `0.1`/`0.3` SDF output
  omits the comment so existing realizations stay byte-identical.
- Each box geometry (`floor`, `wall`, `threshold`, `coaming`, `obstacle`,
  `step`) becomes a static model with the same name. The model pose is the box
  centre. The collision and visual box size is the declared size, copied
  verbatim. Box bounds (`centre +/- size / 2`) and spans must remain finite.
- Geometry names (for boxes and ramps) may not collide with Gazebo's reserved
  model names (`places`, `probe`, `robot`, `livingproof_screencast_camera`, and
  `world`).
  For cross-simulator parity with `livingproof-sim-mujoco`, stepped-ramp
  expanded names (`<name>-step-<k>`) also may not collide with any other
  geometry name in either declaration order (even though Gazebo emits a single
  `<model>` with `<collision name="step-<k>">` entries).
- Pitched ramps become rotated static box models matching the `0.4` corner
  convention (all corner coordinates must remain finite); stepped ramps become
  static models with one box collision and visual per step inside link `link`
  (all step centres, sizes, offsets, and computed horizontal and vertical step
  bounds must remain finite, all step sizes must remain positive, consecutive
  step centres along the ramp axis and vertically must remain distinct with
  strictly increasing step tops, adjacent step bounds—each step's lower bound
  versus the previous step's upper bound for `uphill: "+"`, and each step's
  upper bound versus the previous step's lower bound for `uphill: "-"`—and the
  overall horizontal span must match the declared ramp bounds within `1e-6`
  times the per-step horizontal run, each step base and the highest realized
  step top must match the declared vertical bounds within `1e-6` times the
  per-step vertical rise, the declared base as well as the lowest and highest
  realized step bases must lie within `1e-6` m of `z = 0`, and the greater of
  the declared top and the highest realized step top must be below
  `wall_height - 1e-9` m).
- Places become marker links in a static, collision-free `places` model. A
  pose or a segment reference keeps the place name (with `/` replaced by `--`).
  Each segment or polyline point `i` becomes `<place>--<i>`. A region becomes
  `<place>--min` and `<place>--max` at the region's `z` (default `0.0`), with a
  visual slab `region-visual--<place>` at `z + 0.0006` (0.001 m thick,
  compared with MuJoCo's 0.002 m visual slab centred at `z`, and keeping any `/`
  in `<place>` unchanged, unlike marker links). Generated link names inside
  `places` must be unique.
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

`DEFAULT_REALIZATION_SETTINGS` (used by `default_realization()` for
`livingproof-world/0.4` specs without an explicit file, and mirrored by the
shipped `*.gazebo.json` files) sets:

| Section | Defaults |
|---|---|
| `physics` | `engine = "dartsim"`, `max_step_size = 0.001`, `gravity = [0.0, 0.0, -9.81]` |
| `surface` | `mu = 1.0`, `mu2 = 1.0`, `kp = 1000000000000.0` (`1e12`), `kd = 1.0`, `max_vel = 0.01`, `min_depth = 0.0`, `soft_cfm = 0.0` |
| `probe` | `radius = 0.1`, `density = 1000.0`, `mu = 0.1`, `drive = "joint velocity command on x and y prismatic joints"`, `effort_limit = 50.0`, `max_speed = 0.25` |

Any other key, including `geometry`, `places`, a contact margin, a surface
layer, or an offset, is unsupported (`load_realizations()` rejects files that
define `_path` directly and attaches a string `_path` internally that
`supported()` accepts). `note` (when present) must be a string and
`probe.drive` must be a non-empty string. `physics.max_step_size` must be finite
and strictly positive, `physics.gravity` must be a JSON array (`list`) of 3 finite numbers, `surface.mu`,
`mu2`, `kp`, `kd`, and `max_vel` must be finite and non-negative, `probe.radius`
and `probe.density` must be finite and strictly positive (yielding finite
positive mass and inertia), and `probe.mu`, `effort_limit`, and `max_speed` must
be finite and non-negative. `surface.min_depth` and `surface.soft_cfm`
let bodies sink into each other, so they must be `0`. Any other value is
unsupported.

## Unsupported features

A feature or setting that cannot be mapped raises
`UNSUPPORTED: <world> <version>: <feature>`. For example:
`UNSUPPORTED: hallway-open 0.1.0: geometry 'wall-left' type 'mesh'`.
Nothing is substituted.

## Checks

Pytest loads fixture specs from `tests/fixtures/worlds/`, translates them,
runs the probe in Gazebo, and asserts geometry, places, gravity, and reload
reset against each spec and its realization. Pytest also loads `0.4` fixture
specs from `tests/fixtures/worlds-0.4/` to check `PROVENANCE.json` digests,
`gz sdf -k`, geometry, rotation, and place readback, contact channels, and probe
setup and stepping in Gazebo, and loads released `0.4` snapshots from
`tests/fixtures/worlds-0.4/released/` to check `PROVENANCE.json` digests,
`accept`/`translate`, `gz sdf -k`, probe setup and `steps=0` start pose,
`steps=5` stepping with step-0 support contacts and height preservation, and
`observe()` readback across released hallway, uneven-floor, ramp, and stairs
worlds (including elevated `spawn-top` starts and a stepped-ramp fixture) in
Gazebo, plus a generic future `livingproof-world/0.4` identity containing `.`
and `+` through `gz sdf -k`, stepping, and a synthetic `gz.transport13`
`/world/<world_name>/set_pose` topic advertise/subscribe check on an isolated
`GZ_IP`/`GZ_PARTITION`. Each `PROVENANCE.json` (at a fixture
directory root or inside a world-version subdirectory) names the
`livingproof-worlds` tag and commit the specs were copied from. The package does
not import those fixtures.

The probe is a sliding sphere: three prismatic joints and no rotation. Its
radius, density, friction, and speed limit come from the realization. It starts
at the requested `start` pose place (or `spawn-centre`, falling back to the
first `pose` place, or `[0.0, 0.0, 0.0]` when a spec without `traversals` such
as `livingproof-world/0.1` has no `pose` place, when
`start` is omitted), offset by one radius along the
supporting surface normal (straight up on flat floors, steps, stepped ramps,
points inside a walkable flat box within the `1e-3` m top band, pitched-ramp
overhangs outside `abs(rel[0]) <= hx + 1e-6` or `abs(rel[1]) <= hy + 1e-6`
(in the ramp's local box frame, where `local_size` swaps `length` and `width`
for `axis: "y"`, except when vertical projection onto the top plane within the
`1e-3 + 1e-12` m tolerance band lands inside that face (with matching
`1e-3 + 1e-12` m distance tolerance) so rounded poses near a pitched ramp's low
or high top corner stay matched — snapping downward-rounded low corners
vertically while leaving upward-rounded high corners unprojected; note that when
a pose past the high top corner still falls inside the local face within the
perpendicular `1e-3` m band, that sloped-face snap takes precedence over the
end-cap branch — or when the pose lies over a pitched ramp's exposed high end
cap (at or past the high top corner, from `-max(1e-12, 8 * sys.float_info.epsilon * max(1, |centre[axis]|, |base[axis]|, |high_top_along|))` m for float rounding up to
`thickness * sin(|pitch_deg|) + 1e-6 + gap_tol` m (where `gap_tol` is that
same rounded-coordinate tolerance), on or above the ramp's bottom
face `rel.z >= -hz - 1e-6`, within `width / 2 + 1e-6` m
across, and within `1e-3 + 1e-12` m of the high top edge height — snapping
downward-rounded poses straight up to that edge height with `+z` normal, while
poses at the edge height enter `flat_dist = 0.0` and poses strictly above the
edge leave `flat_dist` untouched so they stay unprojected with `+z` unless
another pitched ramp matches), and
flat-to-ramp junctions where the point touches a flat top within `1e-6` m or
is at least as close within `1e-6` m as to the nearest pitched ramp,
ignoring non-walkable `wall`, `threshold`, `coaming`, and `obstacle` tops
as well as walkable flat boxes whose bottom lies above the point;
perpendicular to the nearest pitched ramp top face (requiring positive local
height above the ramp midplane, `rel.z > 0`, evaluated with exact rationals
near `rel.z == 0` so thin-ramp undersides do not match — note that for pitched
ramps with `thickness <= 2e-3 * cos(theta)` m (with `theta = radians(pitch_deg)`),
valid `livingproof-world/0.4` poses authored within `1e-3` m vertically below
the top face can sit at `rel.z <= 0` and be rejected, leaving the probe
unprojected; released ramps use `thickness >= 0.02` m) when the pose is closer
to a pitched ramp by more than `1e-6` m and neither inside nor within `1e-6` m
of a walkable flat top, placing the probe tangent to that ramp face — note that
because walkable flat distance is vertical while pitched-ramp distance is
perpendicular (`dz * cos(theta)`), a pose
above a flat-to-ramp seam at height `dz > 1e-6 / (1 - cos(theta))` (or in
`1e-3 < dz <= 1e-3 / cos(theta)`, where the flat top exits the `1e-3` m band)
can choose the ramp normal, and whenever `dz < radius * (1 - cos(theta))`,
lifting along that ramp normal can still penetrate an adjacent walkable flat
surface (`floor`, `step`, or stepped ramp); and at a
ramp-to-ramp seam, choosing from `+z` and pitched ramps tying within `1e-6` m
of the nearest face by greatest minimum signed clearance across all world
geometry; poses authored strictly below a supporting walkable flat top (using
the highest overlapping flat top in the `1e-3` m band) or a single winning
pitched-ramp top face within `1e-3` m are projected onto that plane before
adding the radius offset so the probe starts tangent rather than penetrating,
while tied pitched-ramp seams — including identical coplanar pitched ramps —
are left unprojected to avoid pushing into an opposing slope). Joint velocity
commands drive it. It is not teleported.

Gazebo Sim 8 with dartsim cannot reset in-process. The reset check is a reload:
one server reads the world and moves the probe, and a fresh server loads the
same SDF. Geometry, places, and the probe start must match again within the
spec's distance tolerance. Gravity read from the running world must match the
realization.

These checks do not write a run-result document, a grade, or a pass/fail record.
