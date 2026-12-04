# SPDX-License-Identifier: Apache-2.0
"""The live-archive ca-certificates bootstrap must survive an archive.ubuntu.com
outage (issue #83). These tests drive tools/apt-install.sh against a stub
apt-get that fails update when a configured source is down, and they check
that only the ca-bootstrap stage uses the script for that unpinned install.
"""

import os
import re
import stat
import subprocess
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/apt-install.sh"
DOCKERFILE = ROOT / "Dockerfile"

UBUNTU_AMD64_SOURCES = """Types: deb
URIs: http://archive.ubuntu.com/ubuntu/
Suites: noble noble-updates noble-backports
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg

Types: deb
URIs: http://security.ubuntu.com/ubuntu/
Suites: noble-security
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
"""
UBUNTU_RELEASE = 'PRETTY_NAME="Ubuntu 24.04.3 LTS"\nID=ubuntu\nVERSION_CODENAME=noble\n'

STUB = """#!/bin/sh
uris=$(grep -h '^URIs:' "$LPL_APT_SOURCES_DIR"/* | tr '\\n' ' ')
printf '%s | %s\\n' "$*" "$uris" >> "$STUB_LOG"
case " $* " in
  *" update "*)
    for host in $STUB_DOWN; do
      case "$uris" in *"$host"*) echo "E: Failed to fetch from $host" >&2; exit 100;; esac
    done;;
esac
exit 0
"""

HANGING_STUB = STUB.replace(
    'case "$uris" in *"$host"*) echo "E: Failed to fetch from $host" >&2; exit 100;; esac',
    'case "$uris" in *"$host"*) exec sleep 600;; esac',
)


def run(
    tmp_path,
    *,
    os_release,
    sources,
    arch,
    down,
    args=("ca-certificates",),
    stub_text=STUB,
    extra=None,
):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "apt-get"
    stub.write_text(stub_text)
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    sources_dir = tmp_path / "sources.list.d"
    sources_dir.mkdir()
    (sources_dir / "ubuntu.sources").write_text(sources)
    release = tmp_path / "os-release"
    release.write_text(os_release)
    log = tmp_path / "apt.log"
    log.touch()
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "LPL_APT_SOURCES_DIR": str(sources_dir),
        "LPL_OS_RELEASE": str(release),
        "LPL_APT_ARCH": arch,
        "STUB_LOG": str(log),
        "STUB_DOWN": " ".join(down),
        **(extra or {}),
    }
    result = subprocess.run(
        ["sh", str(SCRIPT), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    calls = [line.split(" | ") for line in log.read_text().splitlines()]
    after = (sources_dir / "ubuntu.sources").read_text()
    return result, calls, after


def updates(calls):
    return [uris for call, uris in calls if " update" in f" {call}"]


def installs(calls):
    return [(call, uris) for call, uris in calls if " install " in f" {call} "]


def test_amd64_falls_back_to_another_mirror_when_archive_is_down(tmp_path):
    result, calls, after = run(
        tmp_path,
        os_release=UBUNTU_RELEASE,
        sources=UBUNTU_AMD64_SOURCES,
        arch="amd64",
        down=["archive.ubuntu.com", "security.ubuntu.com"],
        args=("--no-install-recommends", "ca-certificates"),
    )
    assert result.returncode == 0, result.stderr
    tried = updates(calls)
    assert "archive.ubuntu.com" in tried[0]
    assert len(tried) >= 2
    fallback = tried[-1]
    assert "archive.ubuntu.com" not in fallback.replace("azure.archive.ubuntu.com", "")
    assert "security.ubuntu.com" not in fallback
    [(install, uris)] = installs(calls)
    assert uris == fallback
    assert install.endswith("install -y --no-install-recommends ca-certificates")
    assert "ca-certificates=" not in install
    assert after == UBUNTU_AMD64_SOURCES
    assert re.search(r"using .*(azure|mirror)", result.stderr), result.stderr


def test_amd64_fallback_serves_every_pocket_with_the_archive_keyring(tmp_path):
    seen = tmp_path / "seen"
    seen.mkdir()
    copying_stub = STUB.replace(
        'case " $* " in',
        'cat "$LPL_APT_SOURCES_DIR"/* > "$SEEN/$(wc -l < "$STUB_LOG")"\ncase " $* " in',
    )
    result, _, _ = run(
        tmp_path,
        os_release=UBUNTU_RELEASE,
        sources=UBUNTU_AMD64_SOURCES,
        arch="amd64",
        down=["archive.ubuntu.com", "security.ubuntu.com"],
        stub_text=copying_stub,
        extra={"SEEN": str(seen)},
    )
    assert result.returncode == 0, result.stderr
    final = max(seen.iterdir(), key=lambda p: int(p.name)).read_text()
    assert re.search(
        r"^Suites: noble noble-updates noble-backports noble-security$", final, re.M
    )
    assert "Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg" in final
    assert "Trusted" not in final and "allow-insecure" not in final.lower()


def test_every_update_retries_times_out_and_fails_on_any_index_error(tmp_path):
    result, calls, _ = run(
        tmp_path,
        os_release=UBUNTU_RELEASE,
        sources=UBUNTU_AMD64_SOURCES,
        arch="amd64",
        down=["archive.ubuntu.com"],
    )
    assert result.returncode == 0, result.stderr
    for call, _ in calls:
        assert re.search(r"-o Acquire::Retries=[1-9]", call), call
        assert re.search(r"-o Acquire::http::Timeout=[1-9][0-9]*", call), call
    for call, _ in calls:
        if " update" in f" {call}":
            assert "--error-on=any" in call, call


def test_a_silently_dropped_archive_cannot_stall_the_fallback(tmp_path):
    started = time.monotonic()
    result, calls, after = run(
        tmp_path,
        os_release=UBUNTU_RELEASE,
        sources=UBUNTU_AMD64_SOURCES,
        arch="amd64",
        down=["archive.ubuntu.com", "security.ubuntu.com"],
        stub_text=HANGING_STUB,
        extra={"LPL_APT_UPDATE_TIMEOUT": "2"},
    )
    assert result.returncode == 0, result.stderr
    assert time.monotonic() - started < 30
    tried = updates(calls)
    assert len(tried) >= 2
    last = tried[-1]
    assert "archive.ubuntu.com" not in last.replace("azure.archive.ubuntu.com", "")
    assert "security.ubuntu.com" not in last
    assert after == UBUNTU_AMD64_SOURCES


def test_every_update_attempt_has_a_default_time_bound_and_is_killed():
    text = SCRIPT.read_text()
    assert 'timeout -k 10 "${LPL_APT_UPDATE_TIMEOUT:-120}" apt-get' in text
    assert not re.search(r"timeout[^\n]*apt-get \$apt_options install", text)


def test_https_updates_use_the_optional_build_ca(tmp_path):
    result, calls, _ = run(
        tmp_path,
        os_release=UBUNTU_RELEASE,
        sources=UBUNTU_AMD64_SOURCES,
        arch="amd64",
        down=[],
        extra={"SSL_CERT_FILE": "/run/secrets/ca"},
    )
    assert result.returncode == 0, result.stderr
    for call, _ in calls:
        assert "Acquire::https::CaInfo=/run/secrets/ca" in call, call


def test_ca_bootstrap_installs_unpinned_ca_certificates_through_the_script():
    text = DOCKERFILE.read_text()
    bootstrap, development = text.split("FROM ubuntu-base AS development\n", 1)
    assert "COPY tools/apt-install.sh" in bootstrap
    assert re.search(
        r"apt-install\.sh(?:[^\n]*\s)ca-certificates(?:\s|;|\\|$)", bootstrap
    ), "bootstrap must install unpinned ca-certificates through apt-install.sh"
    assert not re.search(r"ca-certificates=", bootstrap)
    assert not re.search(r"apt-get\s+[^\n]*(update|install)", bootstrap)
    assert "apt-install.sh" not in development
    # The snapshot install and later git layer stay outside this issue.
    assert "snapshot.ubuntu.com" not in bootstrap
    assert "xargs -a /tmp/ubuntu-packages.lock apt-get" in development


def test_verify_jobs_that_build_the_image_have_a_job_timeout():
    # Recent verify jobs have taken 32-48 minutes; leave room for a hung
    # archive plus fallback. Install stays unbounded.
    workflows = {
        "verify.yml": "verify",
        "release.yml": "assemble",
    }
    for name, job_name in workflows.items():
        job = yaml.safe_load((ROOT / ".github/workflows" / name).read_text())["jobs"][
            job_name
        ]
        timeout = job.get("timeout-minutes")
        assert isinstance(timeout, int), f"{name} {job_name} needs timeout-minutes"
        assert timeout >= 60, (name, job_name, timeout)
