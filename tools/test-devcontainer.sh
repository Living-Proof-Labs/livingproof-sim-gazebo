#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
mkdir -p artifacts
# Keep generated Dockerfiles inside the build context so Bake's filesystem
# boundary works without granting access to host temporary directories.
export TMPDIR="$PWD/artifacts/devcontainer-tmp"
mkdir -p "$TMPDIR"
devcontainer up --workspace-folder "$PWD" --log-level debug 2>&1 | tee artifacts/devcontainer-setup.log
# The initializeCommand starts the compose container before "up" runs, so it lacks the
# devcontainer.local_folder and devcontainer.config_file labels that "exec --workspace-folder"
# searches for ("Dev container not found"). Address the container by the id "up" reports.
container_id=$(grep -E '^\{"outcome"' artifacts/devcontainer-setup.log | tail -n 1 | jq -er 'select(.outcome == "success") | .containerId')
# A successful `up` alone is insufficient: missing home/user entries can cause
# lifecycle marker writes to fail and silently skip postCreateCommand.
devcontainer exec --container-id "$container_id" --workspace-folder "$PWD" sh -ec '
  test "$(id -u)" -ne 0
  getent passwd "$(id -u)"
  test -w "$HOME"
  test -f "$HOME/.devcontainer/.postCreateCommandMarker"
  test -f /opt/gazebo-venv/pyvenv.cfg
  if command -v docker >/dev/null 2>&1; then
    echo "Expected the development image to work without a Docker executable" >&2
    exit 1
  fi
  task
  task setup
  task test
  task docs
  uv run --no-sync pytest tests/test_cli.py --junitxml=artifacts/devcontainer.xml
'
