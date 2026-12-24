# Use as a simulator

`livingproof-sim-gazebo` implements the [livingproof-sim](https://docs.livingprooflabs.com/livingproof-sim/) `Simulator` and `ControlledSimulator` contracts. It registers as `gazebo` under the `livingproof.sims` entry-point group, so a runner loads it by name:

```python
from livingproof_sim import load_sim

sim = load_sim("gazebo")
sim.setup({"trial": "probe", "world": {"spec": document, "sha256": digest}, "robot": None})
observations = sim.run({"name": "probe", "steps": 50})
sim.stop()
```

## Setup

`setup(config)` checks the config with livingproof-sim's `validate_setup` first, so an unknown key raises `ContractValidationError` naming that key.

- `world` must carry the parsed world document as `spec` and the SHA-256 of the bytes the caller parsed as `sha256`. A world named only by `id` and `version` is refused: this package never opens, downloads or substitutes a world. The spec goes through the declared [world realization](world-realization.md), which refuses a spec it does not build before Gazebo starts.
- `robot` and `robot_model`: when `robot_model` is supplied (or provided by `robot.model().to_config()` on `run_with_robot`), its `format` must be `"mjcf"`, its file SHA-256 must match, and its base body (including any `childclass` inherited from ancestor bodies), actuators, sensors, and optional keyframe are validated and translated to SDF 1.9 before Gazebo starts. Supported primitive robot geoms (`sphere`, `box`, `cylinder`, `capsule`, regardless of `group`) collide with world geometry (floor, walls, thresholds, coamings, obstacles, steps, and ramps) without turning on robot self-collision (`<self_collide>false</self_collide>`) when `contype` and `conaffinity` are both `0`, share bit `0` or bit `1` (`(contype | conaffinity) & 3 != 0`), or are referenced by an external `<contact><pair>` (which overrides bitmask filtering in MuJoCo), matching `livingproof-sim-mujoco`'s world masks (`contype=3, conaffinity=3` with `0/0` robot geoms given `conaffinity=2`). Disjoint non-zero masks without an external `<contact><pair>` (for example `contype="4" conaffinity="0"`) stay non-collidable with the world. Collidable primitive geoms must have finite positive dimensions (including non-zero `fromto` length and both radius and half-length for non-`fromto` `cylinder` and `capsule` geoms), and body `pos`, collidable geom `pos` and `friction`, and inertial `mass`/`pos`/`inertia` values must be finite (with non-negative `mass` and `friction`); invalid values fail translation instead of emitting invalid SDF. Remaining differences from `livingproof-sim-mujoco`: `mesh` and unsupported shapes (`ellipsoid`, `plane`, and `fromto` on types other than `capsule` or `cylinder`) are skipped rather than colliding with the world or being coerced to `capsule`; MJCF `condim` is ignored and primitive robot geoms without external `<contact><pair>` or geom `friction` default to `mu=1.0, mu2=1.0` (`kp=1e6`, `kd=100.0`, `max_vel=0.01`, `min_depth=0.0005`); an external `<contact><pair>` promotes a disjoint-mask supported primitive geom to collide (with that pair's friction) against all world geometry items rather than only the named partner geom; unnamed geoms receive fallback names `<link>_geom_<idx>` (incrementing `<idx>` if needed to avoid colliding with existing geom names) instead of `""`; when one collider touches multiple steps of the same stepped ramp simultaneously, Gazebo emits a single contact entry under the ramp's declared name keeping the deepest penetration rather than one entry per touching step; reported contact `depth` is clamped to `>= 0.0` (with `1e-6` tolerance) rather than signed `-contact.dist`; `rangefinder` sensors raycast against world `geometry` boxes only (not robot geoms); and `accelerometer` readings omit rotational offset terms (`alpha x r + omega x (omega x r)`) for sites offset from their link origin. External `<contact><pair>` entries continue to supply friction overrides (for example G1 foot-floor `mu=0.6`), and robot-robot self-collision pairs do not override world-contact attributes. When no `robot_model` is supplied, `run` steps the realization's probe sphere.
- `start`: optional name of a `pose` place in the world spec. Moves the robot base's `x`, `y` and yaw to that place and adds the place's `z` height (when non-zero, for elevated landings) to the keyframe base height (or the MJCF base body `pos` z when no keyframe is set). An unknown or non-pose place, or a robot whose `base_body` has no free joint (`<freejoint>` or `<joint type="free">`), raises `ContractValidationError` with `key="start"`. In probe mode (no `robot_model`), `run()` also honors `start`, placing the probe at that pose offset by one radius along the supporting surface normal (see [World realization](world-realization.md#checks)); when `start` is omitted, the probe starts at `spawn-centre`, or the first `pose` place.
- `media_dir`: optional path of an existing directory. When set, each closed-loop robot trial records a headless screencast there, `<trial name>.webm`: a browser-playable WebM (VP9, 640x480, 25 fps, stamped with simulation time) from a camera that follows the robot base from behind, rendered by OGRE2 in software (no GPU needed). The last observation lists it under `media`. When the runner ends a trial early (`EndTrial`, for example `verdict-settled`), the video recorded up to that point is closed and kept. Encoding needs PyAV from the `livingproof-sim-gazebo[media]` extra, which the livingproof image ships; without it, setup with `media_dir` raises `RuntimeError`. Probe runs without a robot write no video.

A refused config leaves the earlier setup in place. Gazebo is not started by `setup`.

## Run and closed-loop robot trials

- `run(trial)` checks the trial with `validate_trial`, then steps the translated world in a fresh Gazebo server process for `trial["steps"]` control periods (default 3). With no robot model, each observation reports `base_pose` and `contacts` for the probe sphere.
- `run_with_robot(trial, robot)` steps the translated robot in a fresh Gazebo server process, calling `robot.control(sensors, command)` once per control period in-process. Targets are validated with `validate_targets`, applied at every Gazebo physics step using the model's actuator gains and force/control limits, and each observation reports `base_pose`, `joints`, `sensors`, and `contacts`. When `robot.control` raises `EndTrial`, the loop stops cleanly and returns the observations recorded so far. With `media_dir`, the screencast up to that point is finished and referenced on the last returned observation.

Step 0 is the start pose, before Gazebo advances simulation time. A non-finite state raises `RuntimeError`.

The simulator never grades, never names a scenario, and never ends a trial on a scenario condition; the verifier owns the run result and evaluators own grading.

## Stop

`stop()` releases the translated world and robot state. A second call does nothing. `run` or `run_with_robot` after `stop` raises `RuntimeError` until `setup` is called again.
