# SPDX-License-Identifier: Apache-2.0
"""Prove the Gazebo evaluator package an environment imports is the installed release archive.

Run with ``python -I`` from the environment under test. The module must sit inside that
environment, so a copy bundled in the shared image, the source tree or a link out of the
environment cannot satisfy the check.
"""

import sys
from pathlib import Path


def require_inside(module_file, prefix):
    """Return the module path, or refuse one that is not inside the environment prefix."""
    module = Path(module_file).resolve()
    environment = Path(prefix).resolve()
    if not module.is_relative_to(environment):
        raise SystemExit(f"{module} is not inside the environment {environment}")
    return module


if __name__ == "__main__":
    import livingproof_sim_gazebo

    module = require_inside(livingproof_sim_gazebo.__file__, sys.prefix)
    print(f"installed livingproof_sim_gazebo from {module}", flush=True)
