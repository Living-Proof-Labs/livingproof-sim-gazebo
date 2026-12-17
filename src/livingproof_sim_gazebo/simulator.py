# SPDX-License-Identifier: Apache-2.0
"""Gazebo implementation of the livingproof-sim simulator contract.

The caller passes the world spec. This module builds it through the declared
realization and steps it in a fresh Gazebo server process. It does not fetch a
world, substitute a spec it cannot build, or know any robot maker.
"""

from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from livingproof_sim import validate_setup, validate_trial, validate_values
from livingproof_sim.contract import (
    DEFAULT_CONTROL_DT_S,
    DEFAULT_LOOP_STEPS,
    SimulationObservation,
)

from livingproof_sim_gazebo import realization

PROBE = "probe"
"""Name reported for the realization's probe sphere, the body a run without a robot observes."""

WORKER_TIMEOUT_S = 600.0
"""Wall-clock limit for one Gazebo server process."""


class UnsupportedSetup(ValueError):
    """The setup config asks for something this simulator does not build yet.

    ``key`` names the setup config key that was refused.
    """

    def __init__(self, key: str, message: str) -> None:
        self.key = key
        super().__init__(f"UNSUPPORTED: gazebo: {key}: {message}")


class GazeboSimulator:
    """Physics simulator registered as ``gazebo`` under ``livingproof.sims``.

    ``setup`` translates the caller's world spec to SDF with the realization's
    probe sphere. ``run`` steps that world in a fresh Gazebo server for
    ``trial['steps']`` control periods and returns the probe's ground-truth
    position and its contacts with world geometry. It never grades, never names a
    scenario, and never ends a trial on a scenario condition. Spawning a robot
    model is not supported yet, so ``robot``, ``robot_model`` and ``start`` are
    refused with :class:`UnsupportedSetup`.
    """

    def __init__(self) -> None:
        self._ready = False
        self._sdf: str | None = None
        self._geometry: list[dict[str, Any]] = []
        self._radius = 0.0
        self._start: list[float] = [0.0, 0.0, 0.0]
        self._timestep = 0.0
        self._period_steps = 1

    def setup(self, config: dict[str, Any]) -> None:
        """Translate ``config['world']`` to SDF. Gazebo is not started here.

        The config is first checked with livingproof-sim's ``validate_setup``, so an
        unknown key raises ``ContractValidationError``. A refused config leaves the
        earlier setup in place.
        """
        if not isinstance(config, Mapping):
            raise TypeError("setup config must be a mapping.")
        validate_setup(config)
        for key in ("robot", "robot_model", "start"):
            if config.get(key) is not None:
                raise UnsupportedSetup(
                    key, "spawning a robot model is not supported yet; pass robot null."
                )
        spec, world_id, world_version, digest = _world_request(config.get("world"))
        extension = realization.accept(
            spec, sha256=digest, world_id=world_id, content_version=world_version
        )
        start = realization.probe_start(spec, extension)
        sdf = realization.to_sdf(spec, extension, probe=start)
        timestep = float(extension["physics"]["max_step_size"])
        period_steps = _period_steps(DEFAULT_CONTROL_DT_S, timestep)
        self._sdf = sdf
        self._geometry = copy.deepcopy(spec["geometry"])
        self._radius = float(extension["probe"]["radius"])
        self._start = start
        self._timestep = timestep
        self._period_steps = period_steps
        self._ready = True

    def run(self, trial: dict[str, Any]) -> list[SimulationObservation]:
        """Step the world for ``trial['steps']`` control periods. No robot is called."""
        if not self._ready:
            raise RuntimeError("Simulator.setup() must be called before run().")
        if not isinstance(trial, Mapping):
            raise TypeError("trial must be a mapping.")
        validate_trial(trial)
        steps = trial.get("steps", DEFAULT_LOOP_STEPS)
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 0:
            raise ValueError("trial 'steps' must be a non-negative integer.")
        samples = _worker(self._sdf, steps, self._period_steps) if steps else []
        observations = []
        for step, position in enumerate([self._start, *samples]):
            if not all(math.isfinite(value) for value in position):
                raise RuntimeError(f"non-finite probe state at control period {step}.")
            values: dict[str, Any] = {
                "base_pose": {
                    "position": [float(value) for value in position],
                    # The probe hangs on three prismatic joints, so it never rotates.
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": _contacts(position, self._radius, self._geometry),
            }
            validate_values(values)
            time_s = round(step * self._period_steps * self._timestep, 9)
            observations.append(
                SimulationObservation(step=step, time_s=time_s, values=values)
            )
        return observations

    def stop(self) -> None:
        """Release the translated world. A second call does nothing."""
        self._ready = False
        self._sdf = None
        self._geometry = []


def _world_request(world: Any) -> tuple[dict[str, Any], str, str, str]:
    """The contract's ``world`` value, as the realization consumes it.

    An id and version alone are refused: this simulator never opens or fetches a world.
    """
    if not isinstance(world, Mapping) or "spec" not in world or "sha256" not in world:
        raise ValueError(
            "setup config 'world' must include the parsed world spec as 'spec' and the "
            "sha256 of the file the caller parsed as 'sha256'. This simulator does not "
            "fetch or substitute a world."
        )
    spec = world["spec"]
    if not isinstance(spec, Mapping):
        raise TypeError("world 'spec' must be the parsed world document.")
    spec = copy.deepcopy(dict(spec))
    world_id = world.get("id", spec.get("id"))
    world_version = world.get("version", spec.get("content_version"))
    return spec, world_id, world_version, world["sha256"]


def _period_steps(control_dt_s: float, timestep: float) -> int:
    count = round(control_dt_s / timestep)
    if count < 1 or abs(count * timestep - control_dt_s) > 1e-9:
        raise ValueError(
            f"control period {control_dt_s} s is not a positive multiple of the "
            f"realized timestep {timestep} s."
        )
    return count


def _contacts(
    centre: list[float], radius: float, geometry: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Probe contacts with world boxes, from the sampled centre and the spec's boxes.

    Depth is the sphere's penetration into the box (0 when only touching). The pair is sorted.
    """
    found = []
    for box in geometry:
        lo = [box["centre"][i] - box["size"][i] / 2 for i in range(3)]
        hi = [box["centre"][i] + box["size"][i] / 2 for i in range(3)]
        distance = math.sqrt(
            sum(max(lo[i] - centre[i], 0.0, centre[i] - hi[i]) ** 2 for i in range(3))
        )
        depth = radius - distance
        if depth >= -1e-6:
            geom_a, geom_b = sorted((PROBE, box["name"]))
            found.append({"geom_a": geom_a, "geom_b": geom_b, "depth": max(0.0, depth)})
    found.sort(key=lambda item: (item["geom_a"], item["geom_b"]))
    return found


def _worker(sdf: str, periods: int, period_steps: int) -> list[list[float]]:
    """Run Gazebo in a separate process and return the probe centre after each period."""
    with tempfile.TemporaryDirectory(prefix="gazebo-trial-") as tmp:
        path = Path(tmp) / "world.sdf"
        path.write_text(sdf, encoding="utf-8")
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "livingproof_sim_gazebo._trial_worker",
                str(path),
                json.dumps({"periods": periods, "period_steps": period_steps}),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=WORKER_TIMEOUT_S,
        )
    if done.returncode != 0:
        raise RuntimeError(
            f"Gazebo trial worker failed ({done.returncode}): {done.stderr[-2000:]}"
        )
    samples = json.loads(done.stdout.strip().splitlines()[-1])["samples"]
    if len(samples) != periods:
        raise RuntimeError(
            f"expected {periods} probe samples from Gazebo, got {len(samples)}"
        )
    return samples
