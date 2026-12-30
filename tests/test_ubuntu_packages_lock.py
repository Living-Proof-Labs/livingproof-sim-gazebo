# SPDX-License-Identifier: Apache-2.0
"""Check Ubuntu pin drift and the presence of rolling OSRF packages.

The dated Ubuntu snapshot stays exact; the live archive check warns when Ubuntu
supersedes those pins. OSRF removes superseded versions, so #103 requires only
that the live signed repository still lists the intended package names.
Offline tests check the recorded lock and its historical OSRF metadata.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "tools/ubuntu-packages.lock"
LOCK_ARM64 = ROOT / "tools/ubuntu-packages-arm64.lock"
MESA = (
    "libegl-mesa0",
    "libgbm1",
    "libgl1-mesa-dri",
    "libglx-mesa0",
    "mesa-libgallium",
    "mesa-va-drivers",
    "mesa-vdpau-drivers",
    "mesa-vulkan-drivers",
)
TRANSPORT = re.compile(r"gz-transport13(?:-|:|$)")
SUITES = ("noble", "noble-updates", "noble-security")
COMPONENTS = ("main", "universe", "restricted", "multiverse")
ARCHIVE = "https://archive.ubuntu.com/ubuntu/dists"
ARCHIVE_ARM64 = "https://ports.ubuntu.com/ubuntu-ports/dists"
OSRF = (
    "https://packages.osrfoundation.org/gazebo/ubuntu-stable/dists/noble/"
    "main/binary-amd64/Packages.gz"
)
OSRF_ARM64 = (
    "https://packages.osrfoundation.org/gazebo/ubuntu-stable/dists/noble/"
    "main/binary-arm64/Packages.gz"
)
TARGETS = (
    (
        "amd64",
        LOCK,
        ARCHIVE,
        OSRF,
        ROOT / "tests/fixtures/osrf-locked-packages.json",
    ),
    (
        "arm64",
        LOCK_ARM64,
        ARCHIVE_ARM64,
        OSRF_ARM64,
        ROOT / "tests/fixtures/osrf-locked-packages-arm64.json",
    ),
)
network = pytest.mark.skipif(
    not os.environ.get("LIVINGPROOF_NETWORK"), reason="set LIVINGPROOF_NETWORK=1"
)


def _pins(path: Path) -> list[tuple[str, str]]:
    pins = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, rest = line.split("=", 1)
        version = rest.split()[0]
        pins.append((name, version))
    return pins


def _osrf_sha256s(path: Path) -> dict[str, str]:
    """Return name -> sha256 for lock pins that record a digest."""
    found = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, rest = line.split("=", 1)
        parts = rest.split()
        digest = next(
            (p.split(":", 1)[1] for p in parts[1:] if p.startswith("sha256:")), None
        )
        if digest is not None:
            found[name] = digest
    return found


def _base(name: str) -> str:
    return name.split(":", 1)[0]


@pytest.mark.parametrize("arch,lock", [(t[0], t[1]) for t in TARGETS])
def test_the_lock_is_well_formed_and_the_mesa_set_shares_one_version(arch, lock):
    pins = _pins(lock)
    names = [name for name, _ in pins]
    assert pins and all(version for _, version in pins), arch
    assert len(names) == len(set(names)), arch
    mesa = {name: version for name, version in pins if _base(name) in MESA}
    if mesa:
        assert {_base(name) for name in mesa} == set(MESA), arch
        assert len(set(mesa.values())) == 1, arch


@pytest.mark.parametrize("arch,lock", [(t[0], t[1]) for t in TARGETS])
def test_the_osrf_transport13_set_shares_one_version_and_records_digests(arch, lock):
    """The nine Transport 13 packages are one release, each with a digest.

    OSRF removed 13.6.0-1~noble from the live index (#46); a half-updated set
    would fail to install with unmet versioned dependencies.
    """
    pins = [(name, version) for name, version in _pins(lock) if TRANSPORT.search(name)]
    assert len(pins) == 9, (arch, pins)
    assert len({version for _, version in pins}) == 1, arch
    digests = _osrf_sha256s(lock)
    for name, _ in pins:
        assert re.fullmatch(r"[0-9a-f]{64}", digests.get(name, "")), (arch, name)


def _fetch_packages(url: str) -> str:
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read()
    if url.endswith(".gz"):
        payload = gzip.decompress(payload)
    return payload.decode("utf-8", "replace")


def _index_versions(text: str) -> dict[str, set[str]]:
    versions: dict[str, set[str]] = defaultdict(set)
    name = version = arch = None
    for line in (text + "\n\n").splitlines():
        if line.startswith("Package:"):
            name = line.split(":", 1)[1].strip()
        elif line.startswith("Version:"):
            version = line.split(":", 1)[1].strip()
        elif line.startswith("Architecture:"):
            arch = line.split(":", 1)[1].strip()
        elif line == "":
            if name and version:
                versions[name].add(version)
                if arch:
                    versions[f"{name}:{arch}"].add(version)
            name = version = arch = None
    return versions


def _check_lock_pins_against_live_index(
    arch: str, lock: Path, archive: str, osrf_url: str
) -> None:
    versions: dict[str, set[str]] = defaultdict(set)
    for suite in SUITES:
        for component in COMPONENTS:
            url = f"{archive}/{suite}/{component}/binary-{arch}/Packages.gz"
            for key, found in _index_versions(_fetch_packages(url)).items():
                versions[key].update(found)
    osrf = _index_versions(_fetch_packages(osrf_url))
    osrf_names = _osrf_sha256s(lock)
    missing = []
    for name, version in _pins(lock):
        base = _base(name)
        if name in osrf_names:
            if not (osrf.get(f"{base}:{arch}") or osrf.get(f"{base}:all")):
                missing.append(f"OSRF package {name}")
        else:
            have = versions.get(f"{base}:{arch}", set()) | versions.get(
                f"{base}:all", set()
            )
            if version not in have:
                missing.append(f"{name}={version}")
    assert missing == [], (
        f"[{arch}] {len(missing)} requirement(s) missing from the live indexes: "
        + ", ".join(missing)
    )


@network
def test_every_lock_pin_is_in_the_live_noble_or_osrf_index():
    _check_lock_pins_against_live_index("amd64", LOCK, ARCHIVE, OSRF)


@network
def test_every_arm64_lock_pin_is_in_the_live_noble_or_osrf_index():
    _check_lock_pins_against_live_index("arm64", LOCK_ARM64, ARCHIVE_ARM64, OSRF_ARM64)


def _stanzas(text: str) -> list[dict[str, str]]:
    """Read Debian control fields, including continuation lines."""
    records = []
    fields: dict[str, str] = {}
    key = ""
    for line in (text + "\n\n").splitlines():
        if not line:
            if fields:
                records.append(fields)
            fields = {}
            key = ""
        elif line[0].isspace() and key:
            fields[key] += " " + line.strip()
        else:
            key, value = line.split(":", 1)
            fields[key] = value.strip()
    return records


def _check_exact_dependencies(text: str, lock: Path, arch: str = "amd64") -> None:
    """Require each exact dependency, including an absent lock entry.

    This is deliberately not an apt solver. Fail explicitly on exact-version
    alternative groups rather than silently ignoring unsupported constraints.
    """
    pins = dict(_pins(lock))
    locked = {_base(name): version for name, version in pins.items()}
    records = _stanzas(text)
    osrf_names = {r["Package"] for r in records}
    selected = [
        r
        for r in records
        if r.get("Architecture") in {arch, "all"}
        and locked.get(r["Package"]) == r["Version"]
    ]
    available = {r["Package"] for r in selected}
    errors = [
        f"{name}={version}: missing OSRF package/version metadata"
        for name, version in locked.items()
        if name in osrf_names and name not in available
    ]
    for record in selected:
        for field in ("Depends", "Pre-Depends"):
            for dep in record.get(field, "").split(","):
                if not re.search(r"\(\s*=", dep):
                    continue
                match = re.fullmatch(r"\s*([^\s(|]+)\s*\(=\s*([^)]+)\)\s*", dep)
                if not match:
                    errors.append(
                        f"{record['Package']}: unsupported exact dependency {dep}"
                    )
                    continue
                name, version = match.groups()
                found = pins.get(name) if ":" in name else locked.get(name)
                if found != version.strip():
                    errors.append(
                        f"{record['Package']}: requires {dep.strip()}, "
                        f"locked {found or '<missing>'}"
                    )
    assert not errors, f"[{arch}] OSRF exact dependencies: " + "; ".join(errors)


def _check_digest_coverage(osrf: str, ubuntu: dict[str, set[str]], lock: Path) -> None:
    # A removed version still needs its digest. Presence and hash checks report
    # the unavailable version separately; a missing digest must not hide it.
    versions = _index_versions(osrf)
    digests = _osrf_sha256s(lock)
    missing = [
        f"{name}={version}"
        for name, version in _pins(lock)
        if name in versions
        and version not in ubuntu.get(name, set())
        and not re.fullmatch(r"[0-9a-f]{64}", digests.get(name, ""))
    ]
    assert not missing, "OSRF-only pins without a recorded sha256: " + ", ".join(
        missing
    )


def _recorded_osrf_index(
    fixture: Path = ROOT / "tests/fixtures/osrf-locked-packages.json",
    lock: Path = LOCK,
) -> str:
    records = json.loads(fixture.read_text())
    names = {record["Package"] for record in records}
    missing = {_base(name) for name in _osrf_sha256s(lock)} - names
    assert not missing, f"Refresh recorded OSRF metadata for: {sorted(missing)}"
    return "\n\n".join(
        "\n".join(f"{key}: {value}" for key, value in record.items())
        for record in records
    )


def test_locked_osrf_exact_dependencies_match_recorded_index():
    _check_exact_dependencies(
        _recorded_osrf_index(TARGETS[0][4], LOCK), LOCK, arch="amd64"
    )


def test_recorded_osrf_only_pins_have_digests():
    # Conservatively require hashes for every recorded OSRF package name.
    _check_digest_coverage(_recorded_osrf_index(TARGETS[0][4], LOCK), {}, LOCK)


def test_locked_arm64_osrf_exact_dependencies_match_recorded_index():
    _check_exact_dependencies(
        _recorded_osrf_index(TARGETS[1][4], LOCK_ARM64), LOCK_ARM64, arch="arm64"
    )


def test_recorded_arm64_osrf_only_pins_have_digests():
    _check_digest_coverage(
        _recorded_osrf_index(TARGETS[1][4], LOCK_ARM64), {}, LOCK_ARM64
    )


@pytest.mark.parametrize("arch,lock", [(t[0], t[1]) for t in TARGETS])
def test_security_update_families_are_coherent_and_not_downgraded(arch, lock):
    # The verified 17.9.26 Gazebo tooling image already contains these
    # versions. Installing the previous snapshot's exact older pins failed.
    # Match the signed image build while allowing newer coherent versions.
    import shutil
    import subprocess

    if shutil.which("dpkg") is None:
        pytest.skip("dpkg is required to compare Debian package versions")
    families = {
        "1.20.1-6ubuntu2.13": (
            "krb5-multidev",
            "libgssrpc4t64",
            "libkadm5clnt-mit12",
            "libkadm5srv-mit12",
            "libkdb5-10t64",
            "libkrb5-dev",
        ),
        "1.17.6-1ubuntu4.12": ("libheif-dev", "libheif-plugin-aomdec", "libheif1"),
        "8.5.0-2ubuntu10.18": (
            "curl",
            "libcurl3t64-gnutls",
            "libcurl4t64",
            "libcurl4-openssl-dev",
        ),
        "0.99.beta20-4ubuntu0.3": ("libcaca0",),
    }
    pins = dict(_pins(lock))
    for minimum, packages in families.items():
        versions = {pins[name] for name in packages}
        assert len(versions) == 1, (arch, packages, versions)
        version = next(iter(versions))
        result = subprocess.run(
            ["dpkg", "--compare-versions", version, "ge", minimum], check=False
        )
        assert result.returncode == 0, (arch, packages, version, minimum)
