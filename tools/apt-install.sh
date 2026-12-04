#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Install apt packages without depending on one Ubuntu mirror (issue #83).
#
#   sh apt-install.sh [apt-get install options] PACKAGE_OR_DEB...
#
# Every attempt retries, times out and runs `apt-get update --error-on=any`, so
# a dead mirror fails the attempt instead of leaving apt with no package lists.
#
# Ubuntu amd64 first uses the image's own sources (archive.ubuntu.com and
# security.ubuntu.com). If that fails it points every pocket at one official
# fallback mirror at a time. Fallbacks serve the same signed indexes: apt still
# checks them against the image's ubuntu-archive-keyring, and no version pin
# changes. The image's sources file is restored afterwards. Ubuntu arm64
# (ports.ubuntu.com) and Debian keep their own sources and only gain the
# retries and timeouts.
#
# A dated snapshot (snapshot.ubuntu.com in the sources, issue #99) is never
# swapped for another mirror: the snapshot, its lock and the signed-by keyring
# decide what is installed, so a different mirror would change the image. A
# snapshot outage is waited out instead. Each attempt is the same bounded
# update, download, install, repeated up to LPL_APT_ATTEMPTS times (default 5)
# with exponential backoff (LPL_APT_BACKOFF seconds, default 15, doubling,
# capped at 120). If the snapshot stays down the script fails with a clear
# message.
#
# A snapshot attempt downloads before it installs. `apt-get install
# --download-only` fills apt's archive cache (LPL_APT_ARCHIVES, default
# /var/cache/apt/archives, including partial/), and the cache is kept between
# attempts, so a partial download carries over instead of starting again from
# zero on a flapping snapshot. Only when every package is downloaded does the
# attempt install, offline: `--no-download` makes apt fail rather than fetch.
# The base image's docker-clean hooks would empty the cache after every update
# and dpkg run, so a small apt config (-c) switches them off for this script
# only. The cache is emptied after a successful install, so the image size does
# not change; a failed run keeps it.
#
# LPL_APT_SOURCES_DIR, LPL_OS_RELEASE and LPL_APT_ARCH exist for
# tests/test_apt_resilience.py, which also sets LPL_APT_BACKOFF=0. LPL_APT_UPDATE_TIMEOUT (seconds, default
# 120) bounds each update attempt. When SSL_CERT_FILE or LPL_APT_CA_INFO is
# set, both update and install pass Acquire::https::CaInfo so an optional
# build CA still works after the bootstrap sources are rewritten to HTTPS.
set -eu

if [ "$#" -eq 0 ]; then
  echo "usage: apt-install.sh [apt-get install options] PACKAGE..." >&2
  exit 2
fi

sources_dir=${LPL_APT_SOURCES_DIR:-/etc/apt/sources.list.d}
os_release=${LPL_OS_RELEASE:-/etc/os-release}
arch=${LPL_APT_ARCH:-$(dpkg --print-architecture)}
os_id=$(sed -n 's/^ID=//p' "$os_release" | tr -d '"')
codename=$(sed -n 's/^VERSION_CODENAME=//p' "$os_release" | tr -d '"')

# Fallback mirrors for Ubuntu amd64, tried in order after the image's sources.
# azure.archive.ubuntu.com is the mirror GitHub-hosted runner images use.
fallbacks=""
snapshot=""
if grep -qs 'snapshot\.ubuntu\.com' "$sources_dir"/*; then
  snapshot=1
elif [ "$os_id" = ubuntu ] && [ "$arch" = amd64 ]; then
  fallbacks="http://azure.archive.ubuntu.com/ubuntu/ http://mirrors.edge.kernel.org/ubuntu/"
fi
# Only a snapshot has no mirror to fall back to, so only it waits and retries.
attempts=${LPL_APT_ATTEMPTS:-1}
[ -z "$snapshot" ] || attempts=${LPL_APT_ATTEMPTS:-5}

apt_options="-o Acquire::Retries=3 -o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20"
ca_info=${LPL_APT_CA_INFO:-${SSL_CERT_FILE:-}}
if [ -n "$ca_info" ]; then
  apt_options="$apt_options -o Acquire::https::CaInfo=$ca_info"
fi

# A silently dropped connection can keep one `apt-get update` waiting for hours,
# because apt's per-connection timeout applies to every address, retry and index
# file. Bound each update attempt so a hung source fails and the fallback moves
# on; -k 10 sends SIGKILL if apt-get ignores the SIGTERM. Install is also
# bounded (LPL_APT_INSTALL_TIMEOUT, default 900s): a hung .deb fetch from a
# flapping snapshot must not stall the image build until the job timeout.
attempt() {
  # shellcheck disable=SC2086 # apt_options is deliberately split into words.
  timeout -k 10 "${LPL_APT_UPDATE_TIMEOUT:-120}" apt-get $apt_options update --error-on=any &&
    DEBIAN_FRONTEND=noninteractive timeout -k 10 "${LPL_APT_INSTALL_TIMEOUT:-900}" apt-get $apt_options install -y "$@"
}

# Snapshot attempt: update, download everything into the kept cache, then
# install from the cache with no network.
snapshot_attempt() {
  # shellcheck disable=SC2086 # snapshot_options is deliberately split into words.
  timeout -k 10 "${LPL_APT_UPDATE_TIMEOUT:-120}" apt-get $snapshot_options update --error-on=any &&
    DEBIAN_FRONTEND=noninteractive timeout -k 10 "${LPL_APT_INSTALL_TIMEOUT:-900}" apt-get $snapshot_options install -y --download-only "$@" &&
    DEBIAN_FRONTEND=noninteractive timeout -k 10 "${LPL_APT_INSTALL_TIMEOUT:-900}" apt-get $snapshot_options install -y --no-download "$@"
}

if [ -n "$snapshot" ]; then
  archives=${LPL_APT_ARCHIVES:-/var/cache/apt/archives}
  keep_conf=$(mktemp)
  trap 'rm -f "$keep_conf"' EXIT
  # Keep every downloaded .deb (and partial/) until the install has succeeded:
  # the base image's docker-clean runs `rm -f archives/*.deb archives/partial/*.deb`
  # after every update and dpkg run.
  cat > "$keep_conf" <<'CONF'
#clear APT::Update::Post-Invoke;
#clear DPkg::Post-Invoke;
APT::Keep-Downloaded-Packages "true";
CONF
  snapshot_options="$apt_options -o Dir::Cache::Archives=$archives -c $keep_conf"
  n=1
  delay=${LPL_APT_BACKOFF:-15}
  while :; do
    if snapshot_attempt "$@"; then
      # Success: empty the cache now (what docker-clean did after every install).
      # shellcheck disable=SC2086
      apt-get $apt_options -o Dir::Cache::Archives="$archives" clean ||
        echo "apt-install: could not empty $archives" >&2
      echo "apt-install: installed from the snapshot (attempt $n of $attempts)" >&2
      exit 0
    fi
    if [ "$n" -ge "$attempts" ]; then
      echo "apt-install: the snapshot update and install failed on all $attempts attempts (see the apt errors above); not switching mirrors, since a different mirror would change what is installed" >&2
      exit 100
    fi
    echo "apt-install: snapshot attempt $n of $attempts failed; retrying in ${delay}s" >&2
    sleep "$delay"
    n=$((n + 1))
    delay=$((delay * 2))
    [ "$delay" -le 120 ] || delay=120
  done
fi

if attempt "$@"; then
  echo "apt-install: using the image's own apt sources" >&2
  exit 0
fi

ubuntu_sources="$sources_dir/ubuntu.sources"
if [ -n "$fallbacks" ]; then
  saved=$(mktemp)
  cp "$ubuntu_sources" "$saved"
  trap 'cp "$saved" "$ubuntu_sources"; rm -f "$saved"' EXIT
  for mirror in $fallbacks; do
    echo "apt-install: the image's apt sources failed; trying mirror $mirror" >&2
    cat > "$ubuntu_sources" <<SOURCES
Types: deb
URIs: $mirror
Suites: $codename $codename-updates $codename-backports $codename-security
Components: main universe restricted multiverse
Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg
SOURCES
    if attempt "$@"; then
      echo "apt-install: using mirror $mirror" >&2
      exit 0
    fi
  done
fi

echo "apt-install: every apt source failed (the image's own${fallbacks:+, $fallbacks})" >&2
exit 100
