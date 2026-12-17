# SPDX-License-Identifier: Apache-2.0
"""Step one translated world in a fresh Gazebo server and print the probe samples (internal)."""

import json
import math
import sys
from pathlib import Path

import gz.math7  # noqa: F401 -- registers Pose3d/Vector3d with pybind
from gz.sim8 import Link, Model, TestFixture, World, world_entity


def main():
    path, request = Path(sys.argv[1]), json.loads(sys.argv[2])
    periods, period_steps = int(request["periods"]), int(request["period_steps"])
    fixture = TestFixture(str(path))
    samples = []

    def post(info, ecm):
        if info.iterations % period_steps:
            return
        world = World(world_entity(ecm))
        pose = Link(
            Model(world.model_by_name(ecm, "probe")).link_by_name(ecm, "ball")
        ).world_pose(ecm)
        if pose is None:
            raise RuntimeError(f"probe pose unavailable at iteration {info.iterations}")
        position = [pose.pos().x(), pose.pos().y(), pose.pos().z()]
        if not all(math.isfinite(value) for value in position):
            raise RuntimeError(f"non-finite probe state at iteration {info.iterations}")
        samples.append(position)

    fixture.on_post_update(post)
    fixture.finalize()
    fixture.server().run(True, periods * period_steps, False)
    print(json.dumps({"samples": samples}))


if __name__ == "__main__":
    main()
