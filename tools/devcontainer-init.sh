#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Host-side initializeCommand for .devcontainer/devcontainer.json.
#
# Starts the tooling service from the pre-baked livingproof-gazebo image, ensures the locked
# Gazebo apt packages match tools/ubuntu-snapshot.pin as root (no download when the image marker
# already matches), and gives the image's vscode user the checkout owner's uid and gid. The Dev
# Containers CLI reuses the container started here, so its own updateRemoteUserUID step never
# runs; without this step vscode cannot write to the bind-mounted checkout when the host uid is
# not 1000 (for example uid 1001 on GitHub-hosted runners).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

docker compose up -d tooling
docker compose exec -T -u 0 tooling bash tools/install-gazebo-apt.sh

# Match the Dev Containers CLI: remap the remote user only on Linux hosts and never to root.
if [[ $(uname -s) != Linux ]]; then
  exit 0
fi
host_uid=$(id -u)
host_gid=$(id -g)
if [[ $host_uid -eq 0 ]]; then
  exit 0
fi
docker compose exec -T -u 0 -e HOST_UID="$host_uid" -e HOST_GID="$host_gid" tooling bash -euc '
  group=$(id -gn vscode)
  if [[ $(id -g vscode) != "$HOST_GID" ]]; then
    groupmod --non-unique --gid "$HOST_GID" "$group"
  fi
  if [[ $(id -u vscode) != "$HOST_UID" ]]; then
    usermod --non-unique --uid "$HOST_UID" --gid "$HOST_GID" vscode
  fi
  chown -R "$HOST_UID:$HOST_GID" "$(getent passwd vscode | cut -d: -f6)"
'
