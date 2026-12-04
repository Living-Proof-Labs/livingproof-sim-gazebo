# SPDX-License-Identifier: Apache-2.0
"""Which environments can host the pinned Gazebo engine, and which cannot (#97)."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def compat():
    spec = importlib.util.spec_from_file_location(
        "image_compat", ROOT / "tools/image-compat.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


DEBIAN = 'PRETTY_NAME="Debian GNU/Linux 12 (bookworm)"\nID=debian\nVERSION_ID="12"\n'
UBUNTU = 'PRETTY_NAME="Ubuntu 24.04.3 LTS"\nID=ubuntu\nVERSION_ID="24.04"\n'


def present(name):
    return object()


def absent(name):
    return None


def test_the_required_release_is_read_from_the_lock_the_engine_image_is_built_from(
    compat,
):
    assert compat.required_release((ROOT / "tools/ubuntu-packages.lock").read_text())
    assert compat.required_release("# Base image: ubuntu:24.04@sha256:abc\n") == "24.04"
    with pytest.raises(ValueError):
        compat.required_release("# no base image here\n")


def test_a_debian_image_cannot_host_the_ubuntu_engine_even_with_bindings(compat):
    blockers = compat.engine_blockers(compat.parse_os_release(DEBIAN), "24.04", present)
    assert blockers and "needs ubuntu 24.04; this is debian 12" in blockers[0]


def test_an_ubuntu_image_without_the_bindings_cannot_run_the_engine(compat):
    blockers = compat.engine_blockers(compat.parse_os_release(UBUNTU), "24.04", absent)
    assert len(blockers) == 2 and all("bindings" in blocker for blocker in blockers)


def test_the_pinned_ubuntu_with_its_bindings_can_run_the_engine(compat):
    assert (
        compat.engine_blockers(compat.parse_os_release(UBUNTU), "24.04", present) == []
    )


def test_another_ubuntu_release_is_not_the_pinned_one(compat):
    other = UBUNTU.replace("24.04", "22.04")
    assert compat.engine_blockers(compat.parse_os_release(other), "24.04", present)
