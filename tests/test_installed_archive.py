# SPDX-License-Identifier: Apache-2.0
"""The release-archive check refuses a Gazebo evaluator that is not the installed archive (#97).

The archive checks run in the shared development image, which may bundle its own copy of Living
Proof packages. A check that only compared versions could pass on such a copy or on the source
tree, so the check also requires the imported module to live inside the environment that the
archive was installed into.
"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "livingproof_sim_gazebo"


@pytest.fixture(scope="module")
def archive():
    spec = importlib.util.spec_from_file_location(
        "installed_archive", ROOT / "tools/installed_archive.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_module_inside_the_fresh_environment_is_the_installed_archive(
    archive, tmp_path
):
    module = tmp_path / f"env/lib/python3.12/site-packages/{PACKAGE}/__init__.py"
    module.parent.mkdir(parents=True)
    module.touch()
    assert (
        archive.require_inside(str(module), str(tmp_path / "env")) == module.resolve()
    )


def test_the_source_checkout_cannot_stand_in_for_the_installed_archive(
    archive, tmp_path
):
    source = ROOT / f"src/{PACKAGE}/__init__.py"
    with pytest.raises(SystemExit, match="is not inside the environment"):
        archive.require_inside(str(source), str(tmp_path / "fresh"))


def test_a_copy_bundled_in_the_image_cannot_stand_in_for_the_archive(archive, tmp_path):
    bundled = tmp_path / f"opt/venv/lib/python3.12/site-packages/{PACKAGE}"
    bundled.mkdir(parents=True)
    (bundled / "__init__.py").touch()
    with pytest.raises(SystemExit, match="is not inside the environment"):
        archive.require_inside(str(bundled / "__init__.py"), str(tmp_path / "fresh"))


def test_a_link_out_of_the_environment_does_not_count_as_inside(archive, tmp_path):
    outside = tmp_path / f"bundled/{PACKAGE}"
    outside.mkdir(parents=True)
    (outside / "__init__.py").touch()
    site = tmp_path / "env/lib/python3.12/site-packages"
    site.mkdir(parents=True)
    (site / PACKAGE).symlink_to(outside)
    with pytest.raises(SystemExit, match="is not inside the environment"):
        archive.require_inside(
            str(site / PACKAGE / "__init__.py"), str(tmp_path / "env")
        )
