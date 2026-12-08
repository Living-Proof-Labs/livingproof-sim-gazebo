# SPDX-License-Identifier: Apache-2.0
"""Exercise the daily monitor offline with controlled package indexes.

Issue #103 checks a live OSRF package by name. A different or missing hash for
the recorded version is not a failure when the signed index still lists it.
"""

import re

import pytest

import test_ubuntu_packages_lock as monitor


@pytest.mark.parametrize("trailing_blank", [False, True])
@pytest.mark.parametrize("name", ["gz-example", "gz-example:amd64"])
@pytest.mark.parametrize("digest", ["a" * 64, "b" * 64, None])
def test_daily_monitor_accepts_an_osrf_name_when_its_hash_differs(
    tmp_path, monkeypatch, name, digest, trailing_blank
):
    lock = tmp_path / "packages.lock"
    lock.write_text(f"{name}=1.0 sha256:{'a' * 64}\n")
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("")
    monkeypatch.setattr(monitor, "LOCK", lock)
    monkeypatch.setattr(monitor, "DOCKERFILE", dockerfile)
    # Version 2.0 carries the recorded digest. That must not be required, and
    # a mismatched or missing hash on version 1.0 must not fail the check.
    index = (
        "Package: gz-example\nVersion: 2.0\nArchitecture: amd64\nSHA256: "
        + "a" * 64
        + "\n\n"
    )
    index += "Package: gz-example\nVersion: 1.0\nArchitecture: amd64\n"
    if digest is not None:
        index += f"SHA256: {digest}\n"
    if trailing_blank:
        index += "\n"
    monkeypatch.setattr(
        monitor, "_fetch_packages", lambda url: index if url == monitor.OSRF else ""
    )
    monitor.test_every_lock_and_dockerfile_pin_is_in_the_live_noble_or_osrf_index()


@pytest.mark.parametrize("name", ["gz-example", "gz-example:amd64"])
def test_daily_monitor_rejects_a_missing_osrf_package_name(tmp_path, monkeypatch, name):
    lock = tmp_path / "packages.lock"
    lock.write_text(f"{name}=1.0 sha256:{'a' * 64}\n")
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text("")
    monkeypatch.setattr(monitor, "LOCK", lock)
    monkeypatch.setattr(monitor, "DOCKERFILE", dockerfile)
    index = "Package: other\nVersion: 1.0\nArchitecture: amd64\n"
    monkeypatch.setattr(
        monitor, "_fetch_packages", lambda url: index if url == monitor.OSRF else ""
    )
    with pytest.raises(AssertionError, match=re.escape(f"OSRF package {name}")):
        monitor.test_every_lock_and_dockerfile_pin_is_in_the_live_noble_or_osrf_index()
