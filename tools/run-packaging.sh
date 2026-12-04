#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Usage: tools/run-packaging.sh COMMAND [ARGUMENT...]
# Run a command in the released shared Living Proof image (compose service "packaging"), as the
# checkout owner, with the checkout mounted at /workspace/gazebo.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# The compose file declares the "ca" build secret for the Gazebo image; the file must exist even
# though this service does not use it.
mkdir -p .build-secrets
[[ -e .build-secrets/ca.pem ]] || cp "${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}" .build-secrets/ca.pem
chmod 644 .build-secrets/ca.pem
export LOCAL_UID=${LOCAL_UID:-$(id -u)} LOCAL_GID=${LOCAL_GID:-$(id -g)}
exec docker compose run --rm --no-TTY packaging "$@"
