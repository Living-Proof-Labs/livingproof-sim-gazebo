#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# Bound one apt/network command so a hung snapshot.ubuntu.com fetch cannot
# stall the image build (issue #104).
#
#   sh apt-timeout.sh COMMAND [ARGS...]
#
# LPL_APT_CMD_TIMEOUT (seconds, default 120) is the wall-clock bound.
# timeout -k 10 sends SIGKILL if the command ignores SIGTERM.
set -eu

if [ "$#" -eq 0 ]; then
  echo "usage: apt-timeout.sh COMMAND [ARGS...]" >&2
  exit 2
fi

timeout -k 10 "${LPL_APT_CMD_TIMEOUT:-120}" "$@"
