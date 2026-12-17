# Use as a simulator

`livingproof-sim-gazebo` implements the [livingproof-sim](https://docs.livingprooflabs.com/livingproof-sim/) simulator contract. It registers as `gazebo` under the `livingproof.sims` entry-point group, so a runner loads it by name:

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
- `robot` must be `null`. Spawning a robot model is not supported yet, so a `robot`, `robot_model` or `start` raises `UnsupportedSetup` with `key` set to that key, rather than running something else.
- `media_dir` is accepted. This simulator writes no media.

A refused config leaves the earlier setup in place. Gazebo is not started by `setup`.

## Run

`run(trial)` checks the trial with `validate_trial`, then steps the translated world in a fresh Gazebo server process for `trial["steps"]` control periods of 0.02 s (default 3). The world includes the realization's probe sphere, and each observation reports:

- `base_pose`: the probe centre in the world spec's frame, and its quaternion (scalar first). The probe hangs on prismatic joints, so the quaternion stays `[1, 0, 0, 0]`.
- `contacts`: the world boxes the probe touches, with penetration depth. They are computed from the probe centre Gazebo reports and the world spec's boxes.

Step 0 is the start pose, before Gazebo steps. With `steps` 0 no Gazebo server starts. A non-finite probe state raises `RuntimeError`. The same spec and trial give the same observations.

The simulator never grades, never names a scenario, and never ends a trial on a scenario condition; the verifier owns the run result and evaluators own grading.

## Stop

`stop()` releases the translated world. A second call does nothing. `run` after `stop` raises `RuntimeError` until `setup` is called again.
