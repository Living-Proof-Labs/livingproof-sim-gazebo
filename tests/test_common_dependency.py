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
