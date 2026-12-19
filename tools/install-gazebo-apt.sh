#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Install the locked Gazebo Harmonic apt package set on top of the shared
# Living Proof -development image (Ubuntu 24.04 noble). Must run as root.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PIN="$ROOT/tools/ubuntu-snapshot.pin"
arch=${LPL_APT_ARCH:-$(dpkg --print-architecture)}
case "$arch" in
  amd64) LOCK="$ROOT/tools/ubuntu-packages.lock" ;;
  arm64) LOCK="$ROOT/tools/ubuntu-packages-arm64.lock" ;;
  *)
    echo "install-gazebo-apt.sh supports amd64 and arm64 only (got $arch)" >&2
    exit 1
    ;;
esac
MARKER="/var/lib/livingproof-gazebo-apt.snapshot"

if [[ $(id -u) -ne 0 ]]; then
  echo "install-gazebo-apt.sh must run as root" >&2
  exit 1
fi

snap=$(sed -n 's/^UBUNTU_SNAPSHOT=//p' "$PIN")
if [[ -z $snap ]]; then
  echo "missing UBUNTU_SNAPSHOT in $PIN" >&2
  exit 1
fi

if [[ -f $MARKER ]] && [[ $(<"$MARKER") == "${snap}:${arch}" ]] && /usr/bin/python3 -c 'import gz.math7, gz.sim8' >/dev/null 2>&1; then
  echo "Gazebo apt packages already installed for snapshot $snap ($arch)"
  exit 0
fi

install -m 644 "$ROOT/tools/gazebo.gpg" /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg

printf '%s\n' \
  'Types: deb' \
  "URIs: https://snapshot.ubuntu.com/ubuntu/${snap}/" \
  'Suites: noble noble-updates noble-backports noble-security' \
  'Components: main universe restricted multiverse' \
  'Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg' \
  > /etc/apt/sources.list.d/ubuntu.sources

echo "deb [arch=${arch} signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] https://packages.osrfoundation.org/gazebo/ubuntu-stable noble main" \
  > /etc/apt/sources.list.d/gazebo-stable.list

tmp_lock=$(mktemp)
trap 'rm -f "$tmp_lock"' EXIT
# Exception for Gazebo's live OSRF repository (issue #103): OSRF removes old
# package versions, so exact pins make setup fail after an upstream refresh.
# Keep Ubuntu snapshot entries exact; resolve OSRF entries by package name and
# retain the archive signature check.
sed -E -e '/^#/d' -e '/ sha256:[0-9a-f]{64}$/ s/=[^[:space:]]+ sha256:[0-9a-f]{64}$//' "$LOCK" > "$tmp_lock"

export LPL_APT_DEADLINE=${LPL_APT_DEADLINE:-1500}
export LPL_APT_INSTALL_TIMEOUT=${LPL_APT_INSTALL_TIMEOUT:-1500}
xargs -a "$tmp_lock" sh "$ROOT/tools/apt-install.sh" --no-install-recommends
rm -rf /var/lib/apt/lists/*
printf '%s:%s\n' "$snap" "$arch" > "$MARKER"
