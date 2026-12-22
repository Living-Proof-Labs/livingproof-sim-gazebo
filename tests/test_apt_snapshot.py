# SPDX-License-Identifier: Apache-2.0
"""The Gazebo environment installs Ubuntu packages from one dated snapshot.

Offline tests check the installer script, lock, pin file, ID guards, and
compose.yaml.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
from test_ubuntu_packages_lock import _osrf_sha256s, _pins

ROOT = Path(__file__).resolve().parents[1]
INSTALLER = ROOT / "tools/install-gazebo-apt.sh"
LOCK = ROOT / "tools/ubuntu-packages.lock"
PIN = ROOT / "tools/ubuntu-snapshot.pin"
CHECK_ID = ROOT / "tools/check-snapshot-id.sh"
REGENERATE = ROOT / "tools/regenerate-ubuntu-lock.sh"
COMPOSE = ROOT / "compose.yaml"
SNAPSHOT_RE = re.compile(r"^20\d{6}T\d{6}Z$")
DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}$")
EXTRAS = (
    "less",
    "libcbor0.10",
    "libfido2-1",
    "libxmuu1",
    "openssh-client",
    "patch",
    "xauth",
)
SUITES = ("noble", "noble-updates", "noble-backports", "noble-security")
network = pytest.mark.skipif(
    not os.environ.get("LIVINGPROOF_NETWORK"), reason="set LIVINGPROOF_NETWORK=1"
)


def _pin_file() -> dict[str, str]:
    values: dict[str, str] = {}
    text = PIN.read_text() if PIN.is_file() else ""
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        values[name] = value
    return values


def _lock_header() -> dict[str, str]:
    values: dict[str, str] = {}
    for line in LOCK.read_text().splitlines():
        if not line.startswith("#"):
            break
        if "Ubuntu snapshot:" in line:
            values["UBUNTU_SNAPSHOT"] = line.split(":", 1)[1].strip()
        elif "Base image:" in line:
            values["BASE_IMAGE"] = line.split(":", 1)[1].strip()
    return values


def test_the_pin_file_names_a_past_snapshot_and_pinned_development_image():
    values = _pin_file()
    assert set(values) >= {"UBUNTU_SNAPSHOT", "DEVELOPMENT_IMAGE", "UBUNTU_RELEASE"}
    assert SNAPSHOT_RE.fullmatch(values["UBUNTU_SNAPSHOT"])
    when = datetime.strptime(values["UBUNTU_SNAPSHOT"], "%Y%m%dT%H%M%SZ").replace(
        tzinfo=UTC
    )
    assert when < datetime.now(UTC), values["UBUNTU_SNAPSHOT"]
    assert DIGEST_RE.search(values["DEVELOPMENT_IMAGE"]), values["DEVELOPMENT_IMAGE"]
    assert "ghcr.io/living-proof-labs/livingproof:" in values["DEVELOPMENT_IMAGE"]
    assert values["UBUNTU_RELEASE"] == "24.04"


def test_compose_and_lock_agree_with_the_pin_file():
    values = _pin_file()
    compose = COMPOSE.read_text()
    assert values["DEVELOPMENT_IMAGE"] in compose
    header = _lock_header()
    assert header["UBUNTU_SNAPSHOT"] == values["UBUNTU_SNAPSHOT"]
    assert values["DEVELOPMENT_IMAGE"] in header["BASE_IMAGE"]
    assert not (ROOT / "Dockerfile").exists()


def test_tooling_and_verify_jobs_share_the_pinned_gazebo_image():
    import yaml

    values = _pin_file()
    compose = yaml.safe_load(COMPOSE.read_text())
    verify = yaml.safe_load((ROOT / ".github/workflows/verify.yml").read_text())
    tooling_image = compose["services"]["tooling"]["image"]
    packaging_image = compose["services"]["packaging"]["image"]
    assert re.fullmatch(
        r"ghcr\.io/living-proof-labs/livingproof-gazebo:\d+\.\d+\.\d+@sha256:[0-9a-f]{64}",
        tooling_image,
    ), tooling_image
    assert verify["jobs"]["verify"]["container"]["image"] == tooling_image
    assert verify["jobs"]["verify-arm64"]["container"]["image"] == tooling_image
    assert packaging_image == values["DEVELOPMENT_IMAGE"]
    assert verify["jobs"]["packaging"]["container"]["image"] == packaging_image


def test_renovate_excludes_only_the_coordinated_packaging_image():
    ref = _pin_file()["DEVELOPMENT_IMAGE"]
    named_tag, digest = ref.split("@", maxsplit=1)
    package, tag = named_tag.rsplit(":", maxsplit=1)
    config = json.loads((ROOT / "renovate.json").read_text())
    rules = [
        rule
        for rule in config["packageRules"]
        if rule.get("description", "").startswith("Gazebo packaging provenance:")
    ]
    assert len(rules) == 1
    scope = {key: value for key, value in rules[0].items() if key != "description"}
    assert scope == {
        "matchManagers": ["docker-compose", "github-actions"],
        "matchFileNames": ["compose.yaml", ".github/workflows/verify.yml"],
        "matchDatasources": ["docker"],
        "matchPackageNames": [package],
        "matchCurrentValue": tag,
        "matchJsonata": [f"currentDigest = '{digest}'"],
        "enabled": False,
    }


def test_installer_installs_ubuntu_packages_from_the_snapshot():
    text = INSTALLER.read_text()
    assert "https://snapshot.ubuntu.com/ubuntu/${snap}/" in text
    assert "http://snapshot.ubuntu.com" not in text
    for suite in SUITES:
        assert re.search(rf"\b{suite}\b", text), suite
    assert "Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg" in text
    lowered = text.lower()
    assert "trusted: yes" not in lowered
    assert "[trusted=yes]" not in lowered
    assert "acquire::https::verify-peer=false" not in lowered
    assert "acquire::check-valid-until=false" not in lowered
    assert "check-valid-until=no" not in lowered


def test_lock_install_uses_no_install_recommends_and_omits_unused_extras():
    text = INSTALLER.read_text()
    assert re.search(
        r"xargs -a \"\$tmp_lock\" sh \"\$ROOT/tools/apt-install\.sh\" --no-install-recommends",
        text,
    ), "locked install must pass --no-install-recommends"
    lock_names = {_base_name(name) for name, _ in _pins(LOCK)}
    unexpected = [name for name in EXTRAS if name in lock_names]
    assert unexpected == [], (
        "these Recommends extras are unused by the image and must not be "
        f"locked unless a need is recorded: {unexpected}"
    )


def _base_name(name: str) -> str:
    return name.split(":", 1)[0]


def test_osrf_pins_record_sha256_and_are_not_on_the_ubuntu_snapshot():
    pins = _pins(LOCK)
    digests = _osrf_sha256s(LOCK)
    assert len(digests) >= 120, "expected the OSRF pin set to record sha256"
    for name, digest in digests.items():
        assert re.fullmatch(r"[0-9a-f]{64}", digest), (name, digest)
    assert set(digests) <= {name for name, _ in pins}


_OSRF_SHA_LINE = re.compile(r" sha256:[0-9a-f]{64}$")
_EXACT_PIN = re.compile(r"^\S+=\S+$")
_OSRF_ISSUE = "https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/issues/103"


def _installer_lock_sed(text: str) -> list[str]:
    match = re.search(
        r"^\s*sed\s+-E\s+(.*?)\s+\"\$LOCK\"\s*>",
        text,
        re.MULTILINE,
    )
    assert match, "install-gazebo-apt.sh must sed the lock before apt-install"
    expressions = re.findall(r"-e\s+'([^']*)'", match.group(1))
    assert expressions, match.group(1)
    return expressions


def _apply_lock_sed(lock_text: str, expressions: list[str]) -> list[str]:
    command = ["sed", "-E"]
    for expression in expressions:
        command.extend(["-e", expression])
    result = subprocess.run(
        command,
        input=lock_text,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.splitlines()


def test_installer_keeps_exact_versions_for_non_osrf_packages():
    """Apply the installer sed and require exact versions except OSRF lines."""
    expressions = _installer_lock_sed(INSTALLER.read_text())
    installed = _apply_lock_sed(LOCK.read_text(), expressions)
    expected = []
    osrf_names = []
    ubuntu_pins = []
    for line in LOCK.read_text().splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        if _OSRF_SHA_LINE.search(entry):
            name = entry.split("=", 1)[0]
            osrf_names.append(name)
            expected.append(name)
        else:
            assert _EXACT_PIN.fullmatch(entry), entry
            ubuntu_pins.append(entry)
            expected.append(entry)
    assert osrf_names, "the lock has no sha256 lines for the OSRF exception"
    assert ubuntu_pins, "the lock has no exact Ubuntu pins to protect"
    assert installed == expected
    assert "gz-harmonic" in osrf_names


def test_lock_header_records_the_osrf_name_exception():
    header = []
    for line in LOCK.read_text().splitlines():
        if not line.startswith("#"):
            break
        header.append(line)
    matches = [line for line in header if _OSRF_ISSUE in line]
    assert len(matches) == 1
    explanation = matches[0]
    assert "resolve by package name" in explanation
    assert "Ubuntu snapshot pins stay exact" in explanation
    assert "sha256" in explanation
    assert explanation in REGENERATE.read_text()


def test_drift_check_still_uses_the_live_archive_and_osrf():
    source = (ROOT / "tests/test_ubuntu_packages_lock.py").read_text()
    assert "https://archive.ubuntu.com/ubuntu/dists" in source
    assert "packages.osrfoundation.org/gazebo/ubuntu-stable" in source
    assert "snapshot.ubuntu.com" not in source
    workflow = (ROOT / ".github/workflows/check-apt-pins.yml").read_text()
    assert "tests/test_ubuntu_packages_lock.py" in workflow


def test_check_snapshot_id_rejects_a_future_id_and_an_id_before_the_image():
    assert CHECK_ID.is_file(), "tools/check-snapshot-id.sh is missing"
    result = subprocess.run(
        ["bash", str(CHECK_ID), "20990101T000000Z", "2026-11-10T08:36:35Z"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "not in the past" in result.stderr
    result = subprocess.run(
        ["bash", str(CHECK_ID), "20261101T000000Z", "2026-11-10T08:36:35Z"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "older than the base image" in result.stderr
    result = subprocess.run(
        ["bash", str(CHECK_ID), "20261118T000000Z", "2026-11-10T08:36:35Z"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr


def test_check_snapshot_id_rejects_malformed_and_boundary_ids():
    created = "2026-11-10T08:36:35Z"
    cases = (
        ("20261118000000Z", created, 2, "bad snapshot id"),
        ("20261118T000000z", created, 2, "bad snapshot id"),
        ("2026-11-18T000000Z", created, 2, "bad snapshot id"),
        ("20261118T000000Z", "20261110T083635Z", 2, "bad image created date"),
        ("20261110T083635Z", created, 0, ""),
        ("20261110T083634Z", created, 1, "older than the base image"),
        ("20261131T000000Z", created, 1, "invalid date"),
        ("20261118T250000Z", created, 1, "invalid date"),
    )
    for snapshot, image_created, expected, needle in cases:
        result = subprocess.run(
            ["bash", str(CHECK_ID), snapshot, image_created],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == expected, (snapshot, result.stderr)
        if needle:
            assert needle in result.stderr, (snapshot, result.stderr)


def test_regenerate_script_fails_closed_and_uses_no_install_recommends():
    assert REGENERATE.is_file(), "tools/regenerate-ubuntu-lock.sh is missing"
    text = REGENERATE.read_text()
    assert text.startswith("#!/usr/bin/env bash")
    parsed = subprocess.run(
        ["bash", "-n", str(REGENERATE)], check=False, capture_output=True, text=True
    )
    assert parsed.returncode == 0, parsed.stderr
    assert "--no-install-recommends" in text
    result = subprocess.run(
        ["bash", str(REGENERATE), "20990101T000000Z"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "not in the past" in result.stderr


def test_regenerate_script_treats_download_as_a_flag_not_a_workdir(tmp_path):
    result = subprocess.run(
        ["bash", str(REGENERATE), "20990101T000000Z", "--download"],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
        cwd=tmp_path,
    )
    assert result.returncode != 0
    assert "not in the past" in result.stderr
    assert not (tmp_path / "--download").exists()


def test_arm64_lock_agrees_with_pin_and_keeps_exact_ubuntu_pins():
    values = _pin_file()
    arm64_lock = ROOT / "tools/ubuntu-packages-arm64.lock"
    assert arm64_lock.is_file()
    header_lines = []
    for line in arm64_lock.read_text().splitlines():
        if not line.startswith("#"):
            break
        header_lines.append(line)
    header_text = "\n".join(header_lines)
    assert f"# Ubuntu snapshot: {values['UBUNTU_SNAPSHOT']}" in header_text
    assert "# Architecture: arm64" in header_text
    assert values["DEVELOPMENT_IMAGE"] in header_text
    osrf_headers = [line for line in header_lines if _OSRF_ISSUE in line]
    assert len(osrf_headers) == 1
    assert osrf_headers[0] in REGENERATE.read_text()
    pins = _pins(arm64_lock)
    digests = _osrf_sha256s(arm64_lock)
    assert len(digests) >= 120
    assert set(digests) <= {name for name, _ in pins}
    lock_names = {_base_name(name) for name, _ in pins}
    assert [name for name in EXTRAS if name in lock_names] == []
    expressions = _installer_lock_sed(INSTALLER.read_text())
    installed = _apply_lock_sed(arm64_lock.read_text(), expressions)
    expected = []
    for line in arm64_lock.read_text().splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        if _OSRF_SHA_LINE.search(entry):
            expected.append(entry.split("=", 1)[0])
        else:
            assert _EXACT_PIN.fullmatch(entry), entry
            expected.append(entry)
    assert installed == expected
    assert "gz-harmonic" in installed


def test_installer_selects_lock_and_osrf_arch_and_rejects_unknown_arch():
    text = INSTALLER.read_text()
    assert 'amd64) LOCK="$ROOT/tools/ubuntu-packages.lock" ;;' in text
    assert 'arm64) LOCK="$ROOT/tools/ubuntu-packages-arm64.lock" ;;' in text
    assert "deb [arch=${arch} signed-by=" in text
    assert 'printf \'%s:%s\\n\' "$snap" "$arch" > "$MARKER"' in text
    parsed = subprocess.run(
        ["bash", "-n", str(INSTALLER)], check=False, capture_output=True, text=True
    )
    assert parsed.returncode == 0, parsed.stderr
    result = subprocess.run(
        ["bash", str(INSTALLER)],
        env={**os.environ, "LPL_APT_ARCH": "s390x"},
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert "amd64 and arm64 only" in result.stderr


def test_regenerate_script_validates_arch_flag():
    for args, expected, needle in (
        (["--arch", "s390x"], 2, "unsupported --arch"),
        (["--arch=s390x"], 2, "unsupported --arch"),
        (["--arch="], 2, "unsupported --arch"),
        (["--arch"], 2, "missing value for --arch"),
        (["--arch", "arm64"], 1, "not in the past"),
    ):
        result = subprocess.run(
            ["bash", str(REGENERATE), "20990101T000000Z", *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == expected, (args, result.stderr)
        assert needle in result.stderr, (args, result.stderr)


def _write_exec(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(0o755)


def _setup_mock_regen_repo(tmp_path: Path, dev_image: str) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    tools = repo / "tools"
    tools.mkdir(parents=True)
    for name in ("regenerate-ubuntu-lock.sh", "check-snapshot-id.sh"):
        target = tools / name
        target.write_text((ROOT / "tools" / name).read_text(encoding="utf-8"))
        target.chmod(0o755)
    (tools / "ubuntu-snapshot.pin").write_text(
        f"UBUNTU_SNAPSHOT=20261216T000000Z\nDEVELOPMENT_IMAGE={dev_image}\nUBUNTU_RELEASE=24.04\n",
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_exec(
        bin_dir / "apt-get",
        "#!/usr/bin/env bash\necho MOCK_APT_UPDATE_REACHED\nexit 99\n",
    )
    return tools / "regenerate-ubuntu-lock.sh", bin_dir


def _install_mock_docker(
    bin_dir: Path,
    state_file: Path,
    manifest_json: str | None,
    *,
    cached_platform: str | None = None,
    manifest_rc: int = 0,
) -> None:
    script = f"""#!/usr/bin/env python3
import json, pathlib, sys

state_path = pathlib.Path({str(state_file)!r})
state = json.loads(state_path.read_text()) if state_path.exists() else {{"calls": [], "digests": {{}}}}
args = sys.argv[1:]
state["calls"].append(args)

def save():
    state_path.write_text(json.dumps(state))

if args[:2] == ["image", "inspect"]:
    cached = {cached_platform!r}
    save()
    if cached:
        print(cached)
        sys.exit(0)
    sys.stderr.write("No such image\\n")
    sys.exit(1)

if args[:2] == ["manifest", "inspect"]:
    save()
    rc = {manifest_rc}
    if rc != 0:
        sys.stderr.write("manifest unavailable\\n")
        sys.exit(rc)
    print({manifest_json!r})
    sys.exit(0)

if args[:1] == ["create"]:
    plat = args[args.index("--platform") + 1]
    ref = args[-1]
    digest = ref.split("@", 1)[1] if "@" in ref else ref
    prev = state["digests"].get(digest)
    if prev and prev != plat:
        save()
        sys.stderr.write(f"cannot overwrite digest {{digest}}\\n")
        sys.exit(1)
    state["digests"][digest] = plat
    save()
    arch = plat.split("/", 1)[1]
    print(f"cid-{{arch}}")
    sys.exit(0)

if args[:1] == ["cp"]:
    src, dst = args[1], args[2]
    arch = "arm64" if src.startswith("cid-arm64:") else "amd64"
    save()
    if dst.endswith("status.tmp"):
        pathlib.Path(dst).write_text(
            f"Package: dpkg\\nStatus: install ok installed\\nArchitecture: {{arch}}\\n\\n"
        )
    else:
        pathlib.Path(dst).write_bytes(b"keyring")
    sys.exit(0)

if args[:1] == ["rm"]:
    save()
    sys.exit(0)

save()
sys.stderr.write(f"unexpected docker call: {{args}}\\n")
sys.exit(2)
"""
    _write_exec(bin_dir / "docker", script)


def test_regenerate_resolves_per_platform_digests_without_index_collision(tmp_path):
    idx = "sha256:" + "0" * 64
    amd64_d = "sha256:" + "a" * 64
    arm64_d = "sha256:" + "b" * 64
    attest_d = "sha256:" + "c" * 64
    artifact_d = "sha256:" + "d" * 64
    dev_image = f"localhost:5000/living-proof-labs/livingproof:17.1.1-dev@{idx}"
    manifest = json.dumps(
        {
            "schemaVersion": 2,
            "manifests": [
                {
                    "digest": attest_d,
                    "platform": {"os": "linux", "architecture": "arm64"},
                    "annotations": {
                        "vnd.docker.reference.type": "attestation-manifest"
                    },
                },
                {
                    "digest": artifact_d,
                    "artifactType": "application/vnd.example.sbom+json",
                    "platform": {"os": "linux", "architecture": "arm64"},
                },
                {
                    "digest": amd64_d,
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "platform": {"os": "linux", "architecture": "amd64"},
                },
                {
                    "digest": arm64_d,
                    "mediaType": "application/vnd.oci.image.manifest.v1+json",
                    "platform": {
                        "os": "linux",
                        "architecture": "arm64",
                        "variant": "v8",
                    },
                },
            ],
        }
    )
    regen, bin_dir = _setup_mock_regen_repo(tmp_path, dev_image)
    state_file = tmp_path / "docker-state.json"
    _install_mock_docker(bin_dir, state_file, manifest)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    for arch in ("amd64", "arm64"):
        res = subprocess.run(
            [
                "bash",
                str(regen),
                "20261220T000000Z",
                str(tmp_path / arch),
                "--arch",
                arch,
            ],
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert res.returncode == 1, (arch, res.returncode, res.stdout, res.stderr)
        assert "MOCK_APT_UPDATE_REACHED" in res.stdout, (arch, res.stdout, res.stderr)

    state = json.loads(state_file.read_text(encoding="utf-8"))
    manifest_calls = [c for c in state["calls"] if c[:2] == ["manifest", "inspect"]]
    assert manifest_calls == [
        ["manifest", "inspect", f"localhost:5000/living-proof-labs/livingproof@{idx}"],
        ["manifest", "inspect", f"localhost:5000/living-proof-labs/livingproof@{idx}"],
    ]
    create_calls = [c for c in state["calls"] if c[:1] == ["create"]]
    assert create_calls == [
        [
            "create",
            "--platform",
            "linux/amd64",
            f"localhost:5000/living-proof-labs/livingproof@{amd64_d}",
        ],
        [
            "create",
            "--platform",
            "linux/arm64",
            f"localhost:5000/living-proof-labs/livingproof@{arm64_d}",
        ],
    ]


def test_regenerate_reuses_cached_matching_arch_and_fails_closed_if_missing(tmp_path):
    idx = "sha256:" + "0" * 64
    amd64_d = "sha256:" + "a" * 64
    dev_image = f"ghcr.io/living-proof-labs/livingproof:17.1.1-dev@{idx}"
    regen, bin_dir = _setup_mock_regen_repo(tmp_path, dev_image)
    state_file = tmp_path / "docker-state.json"
    _install_mock_docker(
        bin_dir,
        state_file,
        json.dumps(
            {
                "schemaVersion": 2,
                "manifests": [
                    {
                        "digest": amd64_d,
                        "platform": {"os": "linux", "architecture": "amd64"},
                    }
                ],
            }
        ),
        cached_platform="linux/amd64",
    )
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}

    ok = subprocess.run(
        [
            "bash",
            str(regen),
            "20261220T000000Z",
            str(tmp_path / "amd64"),
            "--arch",
            "amd64",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert ok.returncode == 1, (ok.returncode, ok.stdout, ok.stderr)
    assert "MOCK_APT_UPDATE_REACHED" in ok.stdout, (ok.stdout, ok.stderr)
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert [c for c in state["calls"] if c[:2] == ["manifest", "inspect"]] == []

    missing = subprocess.run(
        [
            "bash",
            str(regen),
            "20261220T000000Z",
            str(tmp_path / "arm64"),
            "--arch",
            "arm64",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert missing.returncode != 0
    assert "no linux/arm64 image manifest found" in missing.stderr


def test_regenerate_warns_and_falls_back_when_manifest_inspect_fails(tmp_path):
    idx = "sha256:" + "0" * 64
    dev_image = f"ghcr.io/living-proof-labs/livingproof:17.1.1-dev@{idx}"
    regen, bin_dir = _setup_mock_regen_repo(tmp_path, dev_image)
    state_file = tmp_path / "docker-state.json"
    _install_mock_docker(bin_dir, state_file, None, manifest_rc=1)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}

    res = subprocess.run(
        [
            "bash",
            str(regen),
            "20261220T000000Z",
            str(tmp_path / "amd64"),
            "--arch",
            "amd64",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode == 1, (res.returncode, res.stdout, res.stderr)
    assert "MOCK_APT_UPDATE_REACHED" in res.stdout, (res.stdout, res.stderr)
    assert "warning: docker manifest inspect failed" in res.stderr
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert [c for c in state["calls"] if c[:1] == ["create"]] == [
        ["create", "--platform", "linux/amd64", dev_image]
    ]


@pytest.mark.parametrize(
    "case,arch,manifest_json,needle",
    [
        ("invalid-json", "amd64", "{not json", "could not parse manifest JSON"),
        ("non-dict-json", "amd64", "[]", "expected manifest object JSON"),
        ("null-manifests", "amd64", '{"manifests": null}', "expected manifests list"),
        (
            "empty-manifests",
            "arm64",
            '{"manifests": []}',
            "no linux/arm64 image manifest found",
        ),
        (
            "amd64-unexpected-variant",
            "amd64",
            json.dumps(
                {
                    "manifests": [
                        {
                            "digest": "sha256:" + "a" * 64,
                            "platform": {
                                "os": "linux",
                                "architecture": "amd64",
                                "variant": "v3",
                            },
                        }
                    ]
                }
            ),
            "no linux/amd64 image manifest found",
        ),
        (
            "duplicate-distinct-digests",
            "arm64",
            json.dumps(
                {
                    "manifests": [
                        {
                            "digest": "sha256:" + "a" * 64,
                            "platform": {
                                "os": "linux",
                                "architecture": "arm64",
                                "variant": "v8",
                            },
                        },
                        {
                            "digest": "sha256:" + "b" * 64,
                            "platform": {
                                "os": "linux",
                                "architecture": "arm64",
                                "variant": "v8",
                            },
                        },
                    ]
                }
            ),
            "multiple linux/arm64 image manifests found",
        ),
    ],
)
def test_regenerate_fails_closed_on_invalid_or_ambiguous_manifests(
    tmp_path, case, arch, manifest_json, needle
):
    idx = "sha256:" + "0" * 64
    dev_image = f"ghcr.io/living-proof-labs/livingproof@{idx}"
    regen, bin_dir = _setup_mock_regen_repo(tmp_path, dev_image)
    state_file = tmp_path / "docker-state.json"
    _install_mock_docker(bin_dir, state_file, manifest_json)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}

    res = subprocess.run(
        ["bash", str(regen), "20261220T000000Z", str(tmp_path / case), "--arch", arch],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert res.returncode != 0, (case, res.stdout, res.stderr)
    assert needle in res.stderr, (case, res.stderr)


def test_regenerate_accepts_single_arch_manifest_and_prefers_empty_variant(tmp_path):
    idx = "sha256:" + "0" * 64
    dev_image = f"localhost:5000/living-proof-labs/livingproof@{idx}"
    regen, bin_dir = _setup_mock_regen_repo(tmp_path, dev_image)
    state_file = tmp_path / "docker-state.json"
    _install_mock_docker(
        bin_dir,
        state_file,
        json.dumps(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.oci.image.manifest.v1+json",
            }
        ),
    )
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    single = subprocess.run(
        [
            "bash",
            str(regen),
            "20261220T000000Z",
            str(tmp_path / "single"),
            "--arch",
            "amd64",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert single.returncode == 1, (single.returncode, single.stdout, single.stderr)
    assert "MOCK_APT_UPDATE_REACHED" in single.stdout
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert [c for c in state["calls"] if c[:1] == ["create"]] == [
        ["create", "--platform", "linux/amd64", dev_image]
    ]

    plain_d = "sha256:" + "f" * 64
    v8_d = "sha256:" + "e" * 64
    state_file.unlink()
    _install_mock_docker(
        bin_dir,
        state_file,
        json.dumps(
            {
                "manifests": [
                    {
                        "digest": v8_d,
                        "platform": {
                            "os": "linux",
                            "architecture": "arm64",
                            "variant": "v8",
                        },
                    },
                    {
                        "digest": plain_d,
                        "platform": {"os": "linux", "architecture": "arm64"},
                    },
                ]
            }
        ),
    )
    pref = subprocess.run(
        [
            "bash",
            str(regen),
            "20261220T000000Z",
            str(tmp_path / "pref"),
            "--arch",
            "arm64",
        ],
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert pref.returncode == 1, (pref.returncode, pref.stdout, pref.stderr)
    assert "MOCK_APT_UPDATE_REACHED" in pref.stdout
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert [c for c in state["calls"] if c[:1] == ["create"]] == [
        [
            "create",
            "--platform",
            "linux/arm64",
            f"localhost:5000/living-proof-labs/livingproof@{plain_d}",
        ]
    ]
