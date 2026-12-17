#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
if [[ ${LIVINGPROOF_TOOLING:-} == 1 ]]; then
  exec task -t Taskfile.runtime.yml "$@"
fi
if ! command -v docker >/dev/null; then
  echo 'Host tasks require Docker. Use a prepared development container for task setup.' >&2
  exit 1
fi
uid=${LOCAL_UID:-$(id -u)}
gid=${LOCAL_GID:-$(id -g)}
docker compose up -d tooling
if [[ $1 == setup ]]; then
  docker compose exec -T -u 0 tooling bash tools/install-gazebo-apt.sh
fi
exec docker compose exec -T -u "${uid}:${gid}" -e HOME=/tmp tooling bash -lc \
  'git config --global --add safe.directory /workspace/gazebo >/dev/null 2>&1 || true; exec task -t Taskfile.runtime.yml "$@"' \
  -- "$@"
