"""Keep the public Common runtime and isolated-build requirements aligned."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_common_is_one_pinned_pypi_package_for_runtime_and_build():
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
    locked = tomllib.loads((ROOT / "uv.lock").read_text())
    (runtime,) = [
        spec
        for spec in manifest["project"]["dependencies"]
        if spec.startswith("livingproof-common")
    ]
    (build,) = [
        spec
        for spec in manifest["build-system"]["requires"]
        if spec.startswith("livingproof-common")
    ]
    match = re.fullmatch(r"livingproof-common==([0-9]+\.[0-9]+\.[0-9]+)", runtime)
    assert match is not None and build == runtime
    (common,) = [p for p in locked["package"] if p["name"] == "livingproof-common"]
    assert common["version"] == match[1]
    assert common["source"] == {"registry": "https://pypi.org/simple"}
    assert all(
        item["url"].startswith("https://files.pythonhosted.org/")
        and re.fullmatch(r"sha256:[0-9a-f]{64}", item["hash"])
        for item in (common["sdist"], *common["wheels"])
    )
    assert common["wheels"]


def test_common_can_be_installed_beside_sim_mujoco():
    """Every published sim-mujoco pins Common 1.0.56 or newer (#111).

    sim-gazebo 1.0.25 to 1.0.32 pinned 1.0.51, so the two simulators could not share
    one environment and livingproof#176 could not add sim-gazebo to the image. Only a
    floor is checked, so a Renovate bump of Common still merges on green CI (#92).
    """
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text())
    (runtime,) = [
        spec
        for spec in manifest["project"]["dependencies"]
        if spec.startswith("livingproof-common")
    ]
    version = tuple(int(part) for part in runtime.split("==", 1)[1].split("."))
    assert version >= (1, 0, 56)
