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


def kinds(calls):
    """update / download (install --download-only) / offline (install
    --no-download) / install (anything else) / clean, in call order."""
    out = []
    for call, _ in calls:
        padded = f" {call} "
        if " update " in padded:
            out.append("update")
        elif " clean " in padded:
            out.append("clean")
        elif " --download-only " in padded:
            out.append("download")
        elif " --no-download " in padded:
            out.append("offline")
        else:
            out.append("install")
    return out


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
        r"^Suites: noble noble-updates noble-backports noble-security$",
        final,
        re.MULTILINE,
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
    # Every command goes through bounded(), which applies timeout -k 10 and also
    # caps the limit at what is left of the overall deadline (#107).
    assert 'timeout -k 10 "$limit" "$@"' in text
    assert 'bounded "${LPL_APT_UPDATE_TIMEOUT:-120}" apt-get' in text
    assert 'bounded "${LPL_APT_INSTALL_TIMEOUT:-900}" apt-get' in text
    assert "timeout -k 10 " not in text.replace('timeout -k 10 "$limit"', "")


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
    bootstrap, _development = text.split("FROM ubuntu-base AS development\n", 1)
    assert "COPY tools/apt-install.sh" in bootstrap
    assert re.search(
        r"apt-install\.sh(?:[^\n]*\s)ca-certificates(?:\s|;|\\|$)", bootstrap
    ), "bootstrap must install unpinned ca-certificates through apt-install.sh"
    assert not re.search(r"ca-certificates=", bootstrap)
    assert not re.search(r"apt-get\s+[^\n]*(update|install)", bootstrap)
    # The snapshot stages use the same script (#99); see the snapshot tests below.
    assert "snapshot.ubuntu.com" not in bootstrap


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


# --- the dated snapshot must survive a snapshot.ubuntu.com outage (issue #99) ---

SNAPSHOT_SOURCES = """Types: deb
URIs: https://snapshot.ubuntu.com/ubuntu/20261127T000000Z/
Suites: noble noble-updates noble-backports noble-security
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
"""

# Like real apt: a failed index is only an exit-100 failure under --error-on=any.
# Plain `apt-get update` prints the Err lines and exits 0, which is how run
# 47339360602 got as far as an install with no package lists.
SNAPSHOT_STUB = """#!/bin/sh
uris=$(grep -h '^URIs:' "$LPL_APT_SOURCES_DIR"/* | tr '\\n' ' ')
printf '%s | %s\\n' "$*" "$uris" >> "$STUB_LOG"
verb=install
case " $* " in *" update "*) verb=update;; esac
n=$(grep -c " $verb " "$STUB_LOG" || true)
case "$verb" in
  update) fail_first=${STUB_UPDATE_FAILS:-0};;
  install) fail_first=${STUB_INSTALL_FAILS:-0};;
esac
if [ "$n" -le "$fail_first" ]; then
  echo "Err:7 https://snapshot.ubuntu.com/ubuntu/20261127T000000Z noble/main amd64 Packages" >&2
  echo "  503  Service Unavailable [IP: 91.189.91.81 443]" >&2
  case " $* " in
    *" --error-on=any "*) exit 100;;
  esac
  [ "$verb" = update ] && exit 0
  exit 100
fi
exit 0
"""

SLEEP_STUB = """#!/bin/sh
echo "$1" >> "$SLEEP_LOG"
exit 0
"""


def run_snapshot(tmp_path, *, extra=None, stub_text=SNAPSHOT_STUB, args=None):
    """Run apt-install.sh on an amd64 Ubuntu image whose sources are the snapshot."""
    sleeps = tmp_path / "sleeps.log"
    sleeps.touch()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sleep = bin_dir / "sleep"
    sleep.write_text(SLEEP_STUB)
    sleep.chmod(sleep.stat().st_mode | stat.S_IEXEC)
    result, calls, after = run(
        tmp_path / "work",
        os_release=UBUNTU_RELEASE,
        sources=SNAPSHOT_SOURCES,
        arch="amd64",
        down=[],
        args=args or ("--no-install-recommends", "git=1:2.43.0-1ubuntu7.4"),
        stub_text=stub_text,
        extra={
            "PATH": f"{bin_dir}{os.pathsep}{tmp_path / 'work' / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "SLEEP_LOG": str(sleeps),
            **(extra or {}),
        },
    )
    return result, calls, after, sleeps.read_text().split()


def snapshot_run(tmp_path, **kwargs):
    (tmp_path / "work").mkdir()
    return run_snapshot(tmp_path, **kwargs)


def test_a_transient_snapshot_503_recovers_and_installs_after_a_good_update(tmp_path):
    result, calls, after, sleeps = snapshot_run(
        tmp_path, extra={"STUB_UPDATE_FAILS": "2"}
    )
    assert result.returncode == 0, result.stderr
    assert kinds(calls) == ["update"] * 3 + ["download", "offline", "clean"]
    download, offline = [call for call, _ in installs(calls)]
    assert download.endswith(
        "install -y --download-only --no-install-recommends git=1:2.43.0-1ubuntu7.4"
    )
    assert offline.endswith(
        "install -y --no-download --no-install-recommends git=1:2.43.0-1ubuntu7.4"
    )
    assert sleeps == ["15", "30"]
    assert after == SNAPSHOT_SOURCES


def test_a_persistent_snapshot_outage_fails_clearly_after_bounded_retries(tmp_path):
    result, calls, after, sleeps = snapshot_run(
        tmp_path, extra={"STUB_UPDATE_FAILS": "999"}
    )
    assert result.returncode != 0
    assert len(updates(calls)) == 5
    assert installs(calls) == []
    assert sleeps == ["15", "30", "60", "120"]
    assert "failed on all 5 attempts" in result.stderr
    assert "not switching mirrors" in result.stderr
    assert after == SNAPSHOT_SOURCES


def test_a_snapshot_outage_never_switches_to_another_mirror(tmp_path):
    result, calls, after, _ = snapshot_run(tmp_path, extra={"STUB_UPDATE_FAILS": "999"})
    assert result.returncode != 0
    assert calls
    for _, uris in calls:
        assert "snapshot.ubuntu.com/ubuntu/20261127T000000Z/" in uris
        assert "archive.ubuntu.com" not in uris
        assert "kernel.org" not in uris
    assert after == SNAPSHOT_SOURCES


def test_a_snapshot_install_that_fails_once_is_retried_from_a_fresh_update(tmp_path):
    result, calls, _, sleeps = snapshot_run(tmp_path, extra={"STUB_INSTALL_FAILS": "1"})
    assert result.returncode == 0, result.stderr
    assert len(updates(calls)) == 2
    # The first download fails; the second attempt downloads and installs.
    assert kinds(calls) == [
        "update",
        "download",
        "update",
        "download",
        "offline",
        "clean",
    ]
    assert sleeps == ["15"]


def test_the_snapshot_retry_count_and_backoff_are_configurable_and_bounded(tmp_path):
    result, calls, _, sleeps = snapshot_run(
        tmp_path,
        extra={
            "STUB_UPDATE_FAILS": "999",
            "LPL_APT_ATTEMPTS": "3",
            "LPL_APT_BACKOFF": "100",
        },
    )
    assert result.returncode != 0
    assert len(updates(calls)) == 3
    assert sleeps == ["100", "120"]


def test_a_silently_dropped_snapshot_cannot_stall_the_build(tmp_path):
    hanging = SNAPSHOT_STUB.replace(
        'if [ "$n" -le "$fail_first" ]; then',
        'if [ "$verb" = update ]; then exec /bin/sleep 600; fi\nif [ "$n" -le "$fail_first" ]; then',
    )
    started = time.monotonic()
    result, calls, _, _ = snapshot_run(
        tmp_path,
        stub_text=hanging,
        extra={"LPL_APT_UPDATE_TIMEOUT": "1", "LPL_APT_ATTEMPTS": "2"},
    )
    assert result.returncode != 0
    assert time.monotonic() - started < 30
    assert len(updates(calls)) == 2
    assert installs(calls) == []


def test_snapshot_attempts_keep_the_retry_timeout_and_build_ca_options(tmp_path):
    result, calls, _, _ = snapshot_run(
        tmp_path,
        extra={"STUB_UPDATE_FAILS": "1", "LPL_APT_CA_INFO": "/tmp/bootstrap-ca.pem"},
    )
    assert result.returncode == 0, result.stderr
    assert kinds(calls) == ["update", "update", "download", "offline", "clean"]
    for call, uris in calls:
        assert "snapshot.ubuntu.com" in uris, uris
        assert re.search(r"-o Acquire::Retries=[1-9]", call), call
        assert re.search(r"-o Acquire::https::Timeout=[1-9][0-9]*", call), call
        assert "Acquire::https::CaInfo=/tmp/bootstrap-ca.pem" in call, call
        if " update" in f" {call}":
            assert "--error-on=any" in call, call


# The warnings from apt-get update on a partial snapshot outage (PR 102
# attempt 2 of run 47347151374, and PR 105 run 47357485864). A plain update
# prints these and exits 0; --error-on=any is what turns that into a failed
# attempt so install never sees empty package lists.
INDEX_WARN_STUB = """#!/bin/sh
uris=$(grep -h '^URIs:' "$LPL_APT_SOURCES_DIR"/* | tr '\\n' ' ')
printf '%s | %s\\n' "$*" "$uris" >> "$STUB_LOG"
verb=install
case " $* " in *" update "*) verb=update;; esac
n=$(grep -c " $verb " "$STUB_LOG" || true)
case "$verb" in
  update) fail_first=${STUB_UPDATE_FAILS:-0};;
  install) fail_first=${STUB_INSTALL_FAILS:-0};;
esac
if [ "$n" -le "$fail_first" ]; then
  echo "W: Failed to fetch https://snapshot.ubuntu.com/ubuntu/20261127T000000Z/dists/noble/InRelease  502  Bad Gateway [IP: 185.125.189.37 443]" >&2
  echo "W: Failed to fetch https://snapshot.ubuntu.com/ubuntu/20261127T000000Z/dists/noble-updates/InRelease  502  Bad Gateway [IP: 185.125.189.36 443]" >&2
  echo "W: Failed to fetch https://snapshot.ubuntu.com/ubuntu/20261127T000000Z/dists/noble-security/InRelease  503  Service Unavailable [IP: 185.125.189.36 443]" >&2
  echo "W: Some index files failed to download. They have been ignored, or old ones used instead." >&2
  case " $* " in
    *" --error-on=any "*) exit 100;;
  esac
  [ "$verb" = update ] && exit 0
  exit 100
fi
exit 0
"""


def test_a_plain_update_that_exits_0_on_failed_indexes_never_reaches_install(tmp_path):
    """apt-get update can print W: Failed to fetch and 'Some index files failed
    to download' and still exit 0. The wrapper must pass --error-on=any so that
    is a failed attempt, retry on the same snapshot, and never install.
    """
    result, calls, after, sleeps = snapshot_run(
        tmp_path,
        stub_text=INDEX_WARN_STUB,
        extra={"STUB_UPDATE_FAILS": "2"},
    )
    assert result.returncode == 0, result.stderr
    assert kinds(calls) == ["update"] * 3 + ["download", "offline", "clean"]
    for call, uris in calls:
        if " update" in f" {call}":
            assert "--error-on=any" in call, call
        assert "snapshot.ubuntu.com/ubuntu/20261127T000000Z/" in uris
        assert "archive.ubuntu.com" not in uris.replace("azure.archive.ubuntu.com", "")
    assert after == SNAPSHOT_SOURCES
    assert sleeps == ["15", "30"]
    # A stub that logs the warnings still reached install only after two
    # failed updates, never after an exit-0 update without --error-on=any.
    assert result.stderr.count("Some index files failed to download") == 2


INRELEASE_502_STUB = """#!/bin/sh
uris=$(grep -h '^URIs:' "$LPL_APT_SOURCES_DIR"/* | tr '\\n' ' ')
printf '%s | %s\\n' "$*" "$uris" >> "$STUB_LOG"
verb=install
case " $* " in *" update "*) verb=update;; esac
n=$(grep -c " $verb " "$STUB_LOG" || true)
case "$verb" in
  update) fail_first=${STUB_UPDATE_FAILS:-0};;
  install) fail_first=${STUB_INSTALL_FAILS:-0};;
esac
if [ "$n" -le "$fail_first" ]; then
  echo "Err:3 https://snapshot.ubuntu.com/ubuntu/20261127T000000Z noble InRelease" >&2
  echo "  502  Bad Gateway [IP: 185.125.189.37 443]" >&2
  echo "W: Failed to fetch https://snapshot.ubuntu.com/ubuntu/20261127T000000Z/dists/noble/InRelease  502  Bad Gateway [IP: 185.125.189.37 443]" >&2
  echo "W: Some index files failed to download. They have been ignored, or old ones used instead." >&2
  case " $* " in
    *" --error-on=any "*) exit 100;;
  esac
  [ "$verb" = update ] && exit 0
  exit 100
fi
exit 0
"""

HANGING_INSTALL_STUB = """#!/bin/sh
uris=$(grep -h '^URIs:' "$LPL_APT_SOURCES_DIR"/* | tr '\\n' ' ')
printf '%s | %s\\n' "$*" "$uris" >> "$STUB_LOG"
case " $* " in
  *" update "*) exit 0;;
  *" install "*) exec /bin/sleep 600;;
esac
exit 0
"""


def test_an_inrelease_502_fails_clearly_after_bounded_retries_and_never_installs(
    tmp_path,
):
    """A 502 on the snapshot InRelease must fail the attempt, retry on the same
    snapshot, and never run install against an empty index.
    """
    result, calls, after, _sleeps = snapshot_run(
        tmp_path,
        stub_text=INRELEASE_502_STUB,
        extra={
            "STUB_UPDATE_FAILS": "999",
            "LPL_APT_ATTEMPTS": "3",
            "LPL_APT_BACKOFF": "1",
        },
    )
    assert result.returncode != 0
    assert len(updates(calls)) == 3
    assert installs(calls) == []
    assert "failed on all 3 attempts" in result.stderr
    assert "not switching mirrors" in result.stderr
    assert after == SNAPSHOT_SOURCES
    for call, uris in calls:
        if " update" in f" {call}":
            assert "--error-on=any" in call, call
        assert "snapshot.ubuntu.com/ubuntu/20261127T000000Z/" in uris


def test_a_hung_snapshot_install_is_cut_off_within_the_install_timeout(tmp_path):
    started = time.monotonic()
    try:
        result, calls, after, _ = snapshot_run(
            tmp_path,
            stub_text=HANGING_INSTALL_STUB,
            extra={
                "LPL_APT_INSTALL_TIMEOUT": "2",
                "LPL_APT_ATTEMPTS": "2",
                "LPL_APT_BACKOFF": "0",
            },
        )
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            "wrapper did not cut off the hanging install within 30s"
        ) from exc
    assert result.returncode != 0
    assert time.monotonic() - started < 20
    assert installs(calls)
    assert after == SNAPSHOT_SOURCES


# --- a partial download must carry over, and the install must be offline ---
#
# A stub apt-get with a package cache. `install --download-only` fetches each
# package in STUB_PKGS into $LPL_APT_ARCHIVES; STUB_BREAK_AT makes the first
# STUB_BREAK_ATTEMPTS downloads die part-way through that package, leaving it in
# partial/ the way a dropped connection does. A package already in the cache is
# not fetched again, and a partial one is resumed. A plain `install` has no
# network (the snapshot is down by then): it only works from the cache, and
# `--no-download` is what makes apt fail instead of fetching. STUB_DOCKER_CLEAN
# emulates the base image's docker-clean hooks, which empty the cache after
# every update unless the config passed with -c switches them off.
CACHE_STUB = """#!/bin/sh
uris=$(grep -h '^URIs:' "$LPL_APT_SOURCES_DIR"/* | tr '\\n' ' ')
printf '%s | %s\\n' "$*" "$uris" >> "$STUB_LOG"
arch=$LPL_APT_ARCHIVES
mkdir -p "$arch/partial"
keep=
prev=
for a in "$@"; do
  [ "$prev" = -c ] && keep=$a
  prev=$a
done
keeps_cache=
[ -n "$keep" ] && grep -q '^#clear APT::Update::Post-Invoke' "$keep" && keeps_cache=1
verb=install
case " $* " in
  *" update "*) verb=update;;
  *" clean "*) verb=clean;;
esac
case "$verb" in
  update)
    if [ -n "${STUB_DOCKER_CLEAN:-}" ] && [ -z "$keeps_cache" ]; then
      rm -f "$arch"/*.deb "$arch"/partial/*
    fi
    exit 0;;
  clean)
    rm -f "$arch"/*.deb "$arch"/partial/*
    echo clean >> "$STUB_EVENTS"
    exit 0;;
esac
case " $* " in
  *" --download-only "*)
    n=$(cat "$STUB_STATE" 2>/dev/null || echo 0)
    n=$((n + 1))
    echo "$n" > "$STUB_STATE"
    echo "download $n starts with cache=[$(cd "$arch" && ls *.deb 2>/dev/null | tr '\\n' ' ')] partial=[$(ls "$arch/partial" | tr '\\n' ' ')]" >> "$STUB_EVENTS"
    for p in $STUB_PKGS; do
      [ -f "$arch/$p.deb" ] && continue
      if [ "$n" -le "${STUB_BREAK_ATTEMPTS:-0}" ] && [ "$p" = "${STUB_BREAK_AT:-}" ]; then
        echo "fetch $p (cut off)" >> "$STUB_EVENTS"
        echo half > "$arch/partial/$p.deb"
        echo "E: Failed to fetch https://snapshot.ubuntu.com/pool/$p.deb  502  Bad Gateway" >&2
        exit 100
      fi
      if [ -f "$arch/partial/$p.deb" ]; then
        echo "fetch $p (resumed)" >> "$STUB_EVENTS"
      else
        echo "fetch $p" >> "$STUB_EVENTS"
      fi
      rm -f "$arch/partial/$p.deb"
      echo deb > "$arch/$p.deb"
    done
    exit 0;;
esac
for p in $STUB_PKGS; do
  if [ ! -f "$arch/$p.deb" ]; then
    case " $* " in
      *" --no-download "*)
        echo "E: Can't download $p: --no-download is set" >&2
        exit 100;;
    esac
    echo "fetch-during-install $p" >> "$STUB_EVENTS"
    echo "Err:1 https://snapshot.ubuntu.com/pool/$p.deb Temporary failure resolving 'snapshot.ubuntu.com'" >&2
    exit 100
  fi
done
echo "install from cache" >> "$STUB_EVENTS"
exit 0
"""


def cache_run(tmp_path, *, extra=None):
    archives = tmp_path / "archives"
    events = tmp_path / "events.log"
    events.touch()
    result, calls, _after, sleeps = snapshot_run(
        tmp_path,
        stub_text=CACHE_STUB,
        extra={
            "LPL_APT_ARCHIVES": str(archives),
            "LPL_APT_BACKOFF": "1",
            "STUB_EVENTS": str(events),
            "STUB_STATE": str(tmp_path / "state"),
            "STUB_PKGS": "alpha beta gamma",
            "STUB_DOCKER_CLEAN": "1",
            **(extra or {}),
        },
    )
    return result, calls, events.read_text().splitlines(), archives, sleeps


def test_a_partial_download_is_kept_and_reused_by_the_next_attempt(tmp_path):
    result, calls, events, archives, _ = cache_run(
        tmp_path, extra={"STUB_BREAK_AT": "beta", "STUB_BREAK_ATTEMPTS": "1"}
    )
    assert result.returncode == 0, result.stderr
    # Attempt 1 got alpha and was cut off inside beta. Attempt 2 starts with
    # alpha in the cache and half of beta in partial/ (the update between the
    # attempts, and docker-clean, must not have emptied them), fetches only
    # what is missing, and then installs from the cache.
    assert events == [
        "download 1 starts with cache=[] partial=[]",
        "fetch alpha",
        "fetch beta (cut off)",
        "download 2 starts with cache=[alpha.deb ] partial=[beta.deb ]",
        "fetch beta (resumed)",
        "fetch gamma",
        "install from cache",
        "clean",
    ]
    assert kinds(calls) == [
        "update",
        "download",
        "update",
        "download",
        "offline",
        "clean",
    ]
    # Cleaned only after the install: the image keeps no archives.
    assert not list(archives.glob("*.deb")) and not list(archives.glob("partial/*"))


def test_the_install_step_runs_offline_and_fails_rather_than_fetching(tmp_path):
    result, calls, events, _, _ = cache_run(tmp_path)
    assert result.returncode == 0, result.stderr
    assert "fetch-during-install" not in " ".join(events)
    [install] = [c for c, _ in calls if " --no-download " in f" {c} "]
    assert " --download-only " not in f" {install} "
    # apt has to fail, not fetch, when a package is missing at install time.
    assert events[-2:] == ["install from cache", "clean"]


def test_a_failed_install_step_never_fetches_and_keeps_the_cache(tmp_path):
    # Every download is cut off, so nothing ever reaches the install step.
    result, calls, events, archives, sleeps = cache_run(
        tmp_path,
        extra={
            "STUB_BREAK_AT": "gamma",
            "STUB_BREAK_ATTEMPTS": "999",
            "LPL_APT_ATTEMPTS": "3",
        },
    )
    assert result.returncode != 0
    assert "failed on all 3 attempts" in result.stderr
    assert kinds(calls) == ["update", "download"] * 3
    assert "fetch-during-install" not in " ".join(events)
    assert "clean" not in events
    # alpha and beta from attempt 1 are still there for the next run.
    assert sorted(p.name for p in archives.glob("*.deb")) == ["alpha.deb", "beta.deb"]
    assert [p.name for p in archives.glob("partial/*")] == ["gamma.deb"]
    assert sleeps == ["1", "2"]


def test_the_live_archive_bootstrap_still_makes_one_attempt_per_source(tmp_path):
    result, calls, after = run(
        tmp_path,
        os_release=UBUNTU_RELEASE,
        sources=UBUNTU_AMD64_SOURCES,
        arch="amd64",
        down=["archive.ubuntu.com", "security.ubuntu.com"],
        extra={"LPL_APT_BACKOFF": "100"},
    )
    assert result.returncode == 0, result.stderr
    # The image's sources, then each fallback mirror, once each and with no
    # backoff sleep (a 100 s sleep would hit the 60 s subprocess timeout).
    assert len(updates(calls)) == 3
    assert after == UBUNTU_AMD64_SOURCES


# --- the script's own deadline must end before the workflow's step cap (issue #107) ---
#
# The 25-minute `task setup` step cap killed a recovering install with no message
# because apt-install.sh's per-command limits add up to far more than the cap.
# The script now owns a wall-clock deadline (LPL_APT_DEADLINE) and fails with its
# exit-100 message when it is spent. These tests use scaled-down deadlines and
# real clocks and sleeps; on the old script they run into the 60 s subprocess
# timeout instead.

ALWAYS_FAILING_UPDATE = {"STUB_UPDATE_FAILS": "999"}


def hung_snapshot_stub():
    return SNAPSHOT_STUB.replace(
        'if [ "$n" -le "$fail_first" ]; then',
        'if [ "$verb" = update ]; then exec /bin/sleep 600; fi\nif [ "$n" -le "$fail_first" ]; then',
    )


def test_a_snapshot_that_never_recovers_gives_up_at_the_deadline_not_the_attempt_count(
    tmp_path,
):
    started = time.monotonic()
    result, calls, after = run(
        tmp_path,
        os_release=UBUNTU_RELEASE,
        sources=SNAPSHOT_SOURCES,
        arch="amd64",
        down=[],
        args=("git",),
        stub_text=SNAPSHOT_STUB,
        extra={
            **ALWAYS_FAILING_UPDATE,
            "LPL_APT_DEADLINE": "5",
            "LPL_APT_ATTEMPTS": "1000",
            "LPL_APT_BACKOFF": "1",
        },
    )
    elapsed = time.monotonic() - started
    assert result.returncode == 100, result.stderr
    assert "gave up after the 5s deadline" in result.stderr
    assert "not switching mirrors" in result.stderr
    # Backoff 1 s, 2 s, then 4 s would pass the deadline: stop instead of sleeping.
    # The run must finish inside the deadline. Sleeping that 4 s backoff
    # (the pre-sleep check removed) takes about 7 s and fails this bound.
    assert len(updates(calls)) == 3
    assert installs(calls) == []
    assert elapsed < 5
    assert after == SNAPSHOT_SOURCES


def test_a_hung_snapshot_is_cut_off_at_the_deadline_even_with_longer_command_limits(
    tmp_path,
):
    started = time.monotonic()
    result, calls, after = run(
        tmp_path,
        os_release=UBUNTU_RELEASE,
        sources=SNAPSHOT_SOURCES,
        arch="amd64",
        down=[],
        args=("git",),
        stub_text=hung_snapshot_stub(),
        extra={
            "LPL_APT_DEADLINE": "3",
            "LPL_APT_UPDATE_TIMEOUT": "600",
            "LPL_APT_INSTALL_TIMEOUT": "600",
            "LPL_APT_BACKOFF": "0",
        },
    )
    elapsed = time.monotonic() - started
    assert result.returncode == 100, result.stderr
    assert "gave up after the 3s deadline" in result.stderr
    assert len(updates(calls)) == 1
    assert elapsed < 3 + 10
    assert after == SNAPSHOT_SOURCES


def test_the_live_archive_bootstrap_stops_at_the_deadline_instead_of_trying_more_mirrors(
    tmp_path,
):
    started = time.monotonic()
    result, calls, after = run(
        tmp_path,
        os_release=UBUNTU_RELEASE,
        sources=UBUNTU_AMD64_SOURCES,
        arch="amd64",
        down=["archive.ubuntu.com", "security.ubuntu.com"],
        stub_text=HANGING_STUB,
        extra={
            "LPL_APT_DEADLINE": "3",
            "LPL_APT_UPDATE_TIMEOUT": "600",
            "LPL_APT_BACKOFF": "0",
        },
    )
    assert result.returncode == 100, result.stderr
    assert "gave up after the 3s deadline" in result.stderr
    assert "not switching mirrors" not in result.stderr
    assert len(updates(calls)) == 1
    assert time.monotonic() - started < 3 + 10
    assert after == UBUNTU_AMD64_SOURCES


def test_a_slow_install_that_finishes_inside_the_deadline_still_succeeds(tmp_path):
    # The deadline only ends runs that are out of time: one failed update, a
    # backoff, then a good attempt well inside it is unchanged.
    result, calls, _after = run(
        tmp_path,
        os_release=UBUNTU_RELEASE,
        sources=SNAPSHOT_SOURCES,
        arch="amd64",
        down=[],
        args=("git",),
        stub_text=SNAPSHOT_STUB,
        extra={
            "STUB_UPDATE_FAILS": "1",
            "LPL_APT_DEADLINE": "30",
            "LPL_APT_BACKOFF": "1",
        },
    )
    assert result.returncode == 0, result.stderr
    assert kinds(calls) == [
        "update",
        "update",
        "download",
        "offline",
        "clean",
    ]


def default_deadline_seconds(tmp_path):
    """The deadline a run gets with no LPL_APT_DEADLINE, read from the script's
    behaviour: a stand-in `timeout` records the limit of the first bounded
    command (the update limit is set far above any deadline, so the limit is what
    is left of the deadline) and fails it at once."""
    fake_bin = tmp_path / "fake-bin"
    fake_bin.mkdir()
    log = tmp_path / "timeout.log"
    fake = fake_bin / "timeout"
    fake.write_text(f'#!/bin/sh\necho "$3" >> {log}\nexit 124\n')
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    work = tmp_path / "work"
    work.mkdir()
    result, _, _ = run(
        work,
        os_release=UBUNTU_RELEASE,
        sources=SNAPSHOT_SOURCES,
        arch="amd64",
        down=[],
        args=("git",),
        stub_text=SNAPSHOT_STUB,
        extra={
            "PATH": f"{fake_bin}{os.pathsep}{work / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "LPL_APT_UPDATE_TIMEOUT": "1000000",
            "LPL_APT_ATTEMPTS": "1",
        },
    )
    assert result.returncode == 100, result.stderr
    first_limit = int(log.read_text().split()[0])
    # `date +%s` ticks may have used up a second before the first command.
    return first_limit + 1


def apt_install_calls_in_the_dockerfile(default_deadline):
    """The deadline of every RUN in the Dockerfile that calls apt-install.sh."""
    instructions, current = [], ""
    for line in DOCKERFILE.read_text().splitlines():
        current += line.rstrip("\\") + " "
        if not line.rstrip().endswith("\\"):
            instructions.append(current)
            current = ""
    deadlines = []
    for instruction in instructions:
        if (
            not instruction.startswith("RUN ")
            or "sh /tmp/apt-install.sh" not in instruction
        ):
            continue
        found = re.findall(r"LPL_APT_DEADLINE=(\d+)", instruction)
        deadlines.append(int(found[-1]) if found else default_deadline)
    return deadlines


def task_setup_step_caps_in_seconds():
    caps = []
    for workflow in (ROOT / ".github/workflows").glob("*.yml"):
        for job in (yaml.safe_load(workflow.read_text()).get("jobs") or {}).values():
            for step in job.get("steps", []):
                if step.get("run") == "task setup":
                    minutes = step.get("timeout-minutes")
                    assert isinstance(minutes, int), (
                        f"{workflow.name}: task setup needs timeout-minutes"
                    )
                    caps.append(minutes * 60)
    return caps


def test_the_apt_deadlines_of_one_task_setup_fit_inside_every_task_setup_step_cap(
    tmp_path,
):
    # `task setup` builds the image, which runs apt-install.sh once per call below
    # (live-archive ca-certificates, the locked packages, git). They run one after
    # another inside one capped step, so their deadlines must add up to less than
    # the cap, with room for the SIGKILL grace of `timeout -k 10` on each call and
    # for everything else setup does (image pulls, the Task download, the compose
    # start). Without this the cap kills a recovering install silently (#107).
    rest_of_setup = 180
    kill_grace = 10
    deadlines = apt_install_calls_in_the_dockerfile(default_deadline_seconds(tmp_path))
    assert len(deadlines) == 3, deadlines
    caps = task_setup_step_caps_in_seconds()
    assert len(caps) >= 3, caps
    needed = sum(deadlines) + kill_grace * len(deadlines) + rest_of_setup
    assert needed <= min(caps), (deadlines, needed, caps)
