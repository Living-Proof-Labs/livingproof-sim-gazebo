# SPDX-License-Identifier: Apache-2.0
"""Run Gazebo in a separate process, so the caller can enforce a deadline."""

import hashlib
import json
import math
import os
import sys
import uuid
from pathlib import Path


def configure_transport_env() -> None:
    """Keep Gazebo Transport discovery on loopback in this run's own partition.

    Call before gz.transport or gz.sim is imported, because discovery reads
    GZ_IP and GZ_PARTITION when it starts. Explicit non-empty caller values are kept.
    """

    if not os.environ.get("GZ_IP"):
        os.environ["GZ_IP"] = "127.0.0.1"
    if not os.environ.get("GZ_PARTITION"):
        os.environ["GZ_PARTITION"] = f"livingproof_demo_{uuid.uuid4().hex}"


if __name__ == "__main__":
    configure_transport_env()

import gz.math7  # noqa: F401 -- registers Pose3d with pybind
from gz.sim8 import Link, Model, TestFixture, World, world_entity

from livingproof_sim_gazebo._worker_errors import (
    MAX_JSON_FILE_BYTES,
    exit_after_stdout_flush,
    is_valid_entity,
    read_regular_file_bytes,
)
from livingproof_sim_gazebo.realization import MAX_UINT64, _safe_repr


def _require_entity(entity, kind: str, name: str):
    if not is_valid_entity(entity):
        raise RuntimeError(f"Gazebo {kind} {name!r} was not found")
    return entity


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: _worker <world.sdf> <positive-steps>")
    path = Path(sys.argv[1])
    raw_steps = sys.argv[2]
    if not raw_steps.isascii() or not raw_steps.isdigit():
        raise SystemExit("steps must be a positive integer")
    try:
        steps = int(raw_steps)
    except ValueError:
        raise SystemExit("steps must be a positive integer") from None
    if steps < 1 or steps > MAX_UINT64:
        raise SystemExit(f"steps must be a positive integer from 1 to {MAX_UINT64}")
    world_sha256 = hashlib.sha256(
        read_regular_file_bytes(
            path, max_bytes=MAX_JSON_FILE_BYTES, follow_symlinks=True
        )
    ).hexdigest()
    fixture = TestFixture(str(path))
    samples = []
    state = {"error": None}

    def post(info, ecm):
        if state["error"] is not None or getattr(info, "paused", False):
            return
        try:
            world = World(_require_entity(world_entity(ecm), "world", "world"))
            model = Model(
                _require_entity(world.model_by_name(ecm, "ball"), "model", "ball")
            )
            pose = Link(
                _require_entity(model.link_by_name(ecm, "body"), "link", "body")
            ).world_pose(ecm)
            if pose is None:
                raise RuntimeError(
                    f"ball pose unavailable at iteration {_safe_repr(info.iterations)}"
                )
            z = pose.pos().z()
            if not math.isfinite(z):
                raise RuntimeError(
                    f"non-finite ball z position at iteration {_safe_repr(info.iterations)}"
                )
            expected_iteration = len(samples) + 1
            if (
                type(info.iterations) is not int
                or info.iterations != expected_iteration
            ):
                raise RuntimeError(
                    f"expected iteration {expected_iteration}, got {_safe_repr(info.iterations)}"
                )
            samples.append({"step": info.iterations, "z_m": z})
        except Exception as exc:  # noqa: BLE001 -- stored and re-raised after server.run()
            if state["error"] is None:
                state["error"] = exc

    fixture.on_post_update(post)
    fixture.finalize()
    ran = fixture.server().run(True, steps, False)
    if state["error"] is not None:
        raise state["error"]
    if ran is False:
        raise RuntimeError(
            "Gazebo server.run() returned False before completing demo steps"
        )
    if len(samples) != steps:
        raise RuntimeError(f"expected {steps} samples, got {len(samples)}")
    print(
        json.dumps(
            {
                "world_sha256": world_sha256,
                "steps": steps,
                "timestep_seconds": 0.001,
                "simulation_time_seconds": steps * 0.001,
                "trajectory": samples,
            },
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
    exit_after_stdout_flush()
