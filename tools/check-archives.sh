#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: tools/check-archives.sh DISTRIBUTION_DIR
# Install the original wheel and source archive separately, each in a fresh environment from the
# public index, then check dependencies, that the imported package is the installed archive, and
# the installed command. Runs in the released shared Living Proof image (tools/run-packaging.sh).
set -euo pipefail
shopt -s nullglob
dist=$(realpath "$1")
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
archives=("$dist"/livingproof_sim_gazebo-*-py3-none-any.whl "$dist"/livingproof_sim_gazebo-*.tar.gz)
[[ ${#archives[@]} == 2 ]]
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
for archive in "${archives[@]}"; do
  environment=$(mktemp -d -p "$scratch")
  uv --no-config venv --python 3.12 --no-python-downloads "$environment"
  uv --no-config --no-cache pip install --python "$environment/bin/python" \
    --index-url https://pypi.org/simple "$archive"
  uv --no-config pip check --python "$environment/bin/python"
  (cd "$scratch"
   "$environment/bin/python" -I "$repo/tools/installed_archive.py"
   "$environment/bin/livingproof-sim-gazebo" --help > /dev/null)
done
