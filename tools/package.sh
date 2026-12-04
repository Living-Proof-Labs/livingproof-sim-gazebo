#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the Python wheel and source distribution (native Gazebo remains external). On the host
# the build runs in the released shared Living Proof image (compose service "packaging"); inside
# the prepared Gazebo container, which has no Docker, it runs in place as before.
set -euo pipefail
if [[ ${LIVINGPROOF_TOOLING:-} == 1 ]]; then
  exec task -t Taskfile.runtime.yml package
fi
command -v docker >/dev/null || { echo 'Host tasks require Docker.' >&2; exit 1; }
exec bash "$(dirname "${BASH_SOURCE[0]}")/run-packaging.sh" bash -c 'rm -rf dist && uv build'
