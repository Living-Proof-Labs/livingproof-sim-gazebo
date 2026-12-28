# SPDX-License-Identifier: Apache-2.0
"""Step one translated world in a fresh Gazebo server and print the probe samples (internal)."""

import json
import math
import os
import sys
import uuid
from pathlib import Path


def configure_transport_env() -> None:
    """Keep Gazebo Transport discovery on loopback in this trial's own partition.

    Call before gz.transport or gz.sim is imported, because discovery reads
    GZ_IP and GZ_PARTITION when it starts. Explicit caller values are kept.
    """

    if not os.environ.get("GZ_IP"):
        os.environ["GZ_IP"] = "127.0.0.1"
    if not os.environ.get("GZ_PARTITION"):
        os.environ["GZ_PARTITION"] = f"livingproof_trial_{uuid.uuid4().hex}"


if __name__ == "__main__":
    configure_transport_env()

import gz.math7  # noqa: F401 -- registers Pose3d/Vector3d with pybind
from gz.sim8 import Link, Model, TestFixture, World, world_entity

from livingproof_sim_gazebo._worker_errors import (
    exit_after_stdout_flush,
    is_valid_entity,
    strict_json_loads,
)
from livingproof_sim_gazebo.realization import MAX_UINT64, _safe_repr


def _require_entity(entity, kind: str, name: str):
    if not is_valid_entity(entity):
        raise RuntimeError(f"Gazebo {kind} {name!r} was not found")
    return entity


def _total_steps(periods, period_steps) -> int:
    if type(periods) is not int or periods < 0:
        raise ValueError(
            f"trial periods {_safe_repr(periods)} must be a non-negative integer."
        )
    if type(period_steps) is not int or period_steps < 1 or period_steps > MAX_UINT64:
        raise ValueError(
            f"trial period_steps {_safe_repr(period_steps)} must be an integer in "
            f"[1, {MAX_UINT64}]."
        )
    total = periods * period_steps
    if total > MAX_UINT64:
        raise ValueError(f"trial total steps exceeds uint64 limit ({MAX_UINT64}).")
    return total


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: _trial_worker <world.sdf> <request-json>")
    path = Path(sys.argv[1])
    try:
        request = strict_json_loads(sys.argv[2])
    except ValueError as exc:
        raise SystemExit(f"invalid trial request JSON: {exc}") from exc
    if (
        not isinstance(request, dict)
        or not all(type(k) is str for k in request)
        or set(request) != {"periods", "period_steps"}
    ):
        raise SystemExit(
            "invalid trial request JSON: expected object with periods and period_steps"
        )
    periods, period_steps = request["periods"], request["period_steps"]
    total_steps = _total_steps(periods, period_steps)
    fixture = TestFixture(str(path))
    samples = []
    state = {"error": None, "post_steps": 0}

    def post(info, ecm):
        if state["error"] is not None or getattr(info, "paused", False):
            return
        try:
            world = World(_require_entity(world_entity(ecm), "world", "world"))
            model = Model(
                _require_entity(world.model_by_name(ecm, "probe"), "model", "probe")
            )
            pose = Link(
                _require_entity(model.link_by_name(ecm, "ball"), "link", "ball")
            ).world_pose(ecm)
            if pose is None:
                raise RuntimeError(
                    f"probe pose unavailable at iteration {_safe_repr(info.iterations)}"
                )
            position = [pose.pos().x(), pose.pos().y(), pose.pos().z()]
            if not all(math.isfinite(value) for value in position):
                raise RuntimeError(
                    f"non-finite probe state at iteration {_safe_repr(info.iterations)}"
                )
            expected_iteration = state["post_steps"] + 1
            if (
                type(info.iterations) is not int
                or info.iterations != expected_iteration
            ):
                raise RuntimeError(
                    f"expected iteration {expected_iteration}, got {_safe_repr(info.iterations)}"
                )
            state["post_steps"] = expected_iteration
            if info.iterations % period_steps:
                return
            samples.append(position)
        except Exception as exc:  # noqa: BLE001 -- stored and re-raised after server.run()
            if state["error"] is None:
                state["error"] = exc

    fixture.on_post_update(post)
    fixture.finalize()
    if total_steps:  # run(..., 0, ...) would run forever
        for _ in range(periods):
            ran = fixture.server().run(True, period_steps, False)
            if state["error"] is not None:
                raise state["error"]
            if ran is False:
                raise RuntimeError(
                    "Gazebo server.run() returned False before completing trial steps"
                )
    if len(samples) != periods:
        raise RuntimeError(f"expected {periods} samples, got {len(samples)}")
    if state["post_steps"] != total_steps:
        raise RuntimeError(f"expected {total_steps} steps, got {state['post_steps']}")
    print(json.dumps({"samples": samples}, allow_nan=False))


if __name__ == "__main__":
    main()
    exit_after_stdout_flush()
