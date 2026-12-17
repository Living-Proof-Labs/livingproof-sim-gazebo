# SPDX-License-Identifier: Apache-2.0
"""Report whether the shared Living Proof image can host the pinned Gazebo engine.

The engine needs the Ubuntu release named by the lock's base image and its Gazebo Python
bindings. Run in the shared image on each supported architecture, this prints the evidence, so
the decision to keep the engine tests in the Ubuntu/Gazebo image is visible rather than assumed.
"""

import importlib.util
import platform
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BINDINGS = ("gz.math7", "gz.sim8")


def parse_os_release(text):
    return {
        key: value.strip().strip('"')
        for key, _, value in (line.partition("=") for line in text.splitlines() if "=" in line)
    }


def required_release(lock_text):
    """The Ubuntu release the lock was generated on, from its base-image line."""
    match = re.search(r"^# Base image: ubuntu:(\d+\.\d+)(?:@|\s|$)", lock_text, re.MULTILINE)
    if not match:
        raise ValueError("lock has no Ubuntu base image line")
    return match.group(1)


def engine_blockers(os_release, required, find_spec=importlib.util.find_spec):
    """Reasons this environment cannot run the pinned engine; empty when it can."""
    blockers = []
    if os_release.get("ID") != "ubuntu" or os_release.get("VERSION_ID") != required:
        found = f"{os_release.get('ID', '?')} {os_release.get('VERSION_ID', '?')}"
        blockers.append(f"the pinned engine needs ubuntu {required}; this is {found}")
    for module in BINDINGS:
        try:
            present = find_spec(module) is not None
        except ImportError:
            present = False
        if not present:
            blockers.append(f"Gazebo Python bindings {module} are not installed")
    return blockers


def main():
    os_release = parse_os_release(Path("/etc/os-release").read_text())
    required = required_release((ROOT / "tools/ubuntu-packages.lock").read_text())
    blockers = engine_blockers(os_release, required)
    lines = [
        f"shared image: {os_release.get('PRETTY_NAME', '?')}, {platform.machine()}, "
        f"python {platform.python_version()}",
        f"pinned engine: ubuntu {required} with the locked apt snapshot and Gazebo bindings",
    ]
    lines += [f"cannot host the engine: {blocker}" for blocker in blockers]
    lines.append(
        "engine tests: run here" if not blockers else "engine tests: stay in the Ubuntu/Gazebo image"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
