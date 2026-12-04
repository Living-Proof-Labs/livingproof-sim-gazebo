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
# LPL_APT_SOURCES_DIR, LPL_OS_RELEASE and LPL_APT_ARCH exist for
# tests/test_apt_resilience.py. LPL_APT_UPDATE_TIMEOUT (seconds, default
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
if [ "$os_id" = ubuntu ] && [ "$arch" = amd64 ]; then
  fallbacks="http://azure.archive.ubuntu.com/ubuntu/ http://mirrors.edge.kernel.org/ubuntu/"
fi

apt_options="-o Acquire::Retries=3 -o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20"
ca_info=${LPL_APT_CA_INFO:-${SSL_CERT_FILE:-}}
if [ -n "$ca_info" ]; then
  apt_options="$apt_options -o Acquire::https::CaInfo=$ca_info"
fi

# A silently dropped connection can keep one `apt-get update` waiting for hours,
# because apt's per-connection timeout applies to every address, retry and index
# file. Bound each update attempt so a hung source fails and the fallback moves
# on; -k 10 sends SIGKILL if apt-get ignores the SIGTERM. Install stays
# unbounded: the job timeout-minutes covers it.
attempt() {
  # shellcheck disable=SC2086 # apt_options is deliberately split into words.
  timeout -k 10 "${LPL_APT_UPDATE_TIMEOUT:-120}" apt-get $apt_options update --error-on=any &&
    DEBIAN_FRONTEND=noninteractive apt-get $apt_options install -y "$@"
}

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
