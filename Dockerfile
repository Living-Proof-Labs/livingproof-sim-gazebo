# SPDX-License-Identifier: Apache-2.0
FROM ghcr.io/astral-sh/uv:0.12.23@sha256:61d393e44e249f2e4b526b6c7ddcecce245946826e608e11c93ad4f5bba55b21 AS uv-tools
FROM ubuntu:24.04@sha256:9c7f200c07e3d4a03e7249d2c16bf66a51120fb876aa2242cf31451412543289 AS ubuntu-base

# Get public trust roots without changing packages in the pinned development base.
FROM ubuntu-base AS ca-bootstrap
COPY tools/apt-install.sh /tmp/apt-install.sh
# The live-archive bootstrap is the only unpinned apt step; apt-install.sh
# retries, times out, and falls back off archive.ubuntu.com when that mirror
# is down (issue #83). The dated-snapshot installs in the development stage use
# the same script, which retries an outage with backoff and never switches mirrors (issue #99).
RUN --mount=type=secret,id=ca,required=false,mode=0444 set -eu; \
    if [ -f /run/secrets/ca ]; then sed -i 's|http://|https://|g' /etc/apt/sources.list.d/ubuntu.sources; export SSL_CERT_FILE=/run/secrets/ca; fi; \
    sh /tmp/apt-install.sh --no-install-recommends ca-certificates; \
    test -s /etc/ssl/certs/ca-certificates.crt; \
    echo "unpinned live-archive ca-certificates (bootstrap only): $(dpkg-query -W -f='${Version}' ca-certificates)"; \
    rm -rf /var/lib/apt/lists/* /tmp/apt-install.sh

FROM ubuntu-base AS development
# UBUNTU_SNAPSHOT must match tools/ubuntu-snapshot.pin and the lock header.
# Snapshot HTTPS uses a temporary bootstrap trust bundle; the installed
# development CA package, like the other Ubuntu packages, comes from the snapshot.
ARG UBUNTU_SNAPSHOT=20261127T000000Z
ARG UBUNTU_IMAGE_CREATED=2026-11-10T18:35:18Z
COPY --from=uv-tools /uv /uvx /usr/local/bin/
COPY tools/gazebo.gpg /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg
COPY tools/ubuntu-packages.lock /tmp/ubuntu-packages.lock
COPY tools/check-snapshot-id.sh /tmp/check-snapshot-id.sh
COPY tools/apt-install.sh /tmp/apt-install.sh
RUN --mount=type=secret,id=ca,required=false,mode=0444 \
    --mount=type=bind,from=ca-bootstrap,source=/etc/ssl/certs/ca-certificates.crt,target=/tmp/bootstrap-ca.pem \
    set -eu; \
    chmod 644 /usr/share/keyrings/pkgs-osrf-archive-keyring.gpg; \
    chmod 755 /tmp/check-snapshot-id.sh; \
    /tmp/check-snapshot-id.sh "$UBUNTU_SNAPSHOT" "$UBUNTU_IMAGE_CREATED"; \
    if [ -f /run/secrets/ca ]; then export SSL_CERT_FILE=/run/secrets/ca; fi; \
    printf '%s\n' \
      'Types: deb' \
      "URIs: https://snapshot.ubuntu.com/ubuntu/${UBUNTU_SNAPSHOT}/" \
      'Suites: noble noble-updates noble-backports noble-security' \
      'Components: main universe restricted multiverse' \
      'Signed-By: /usr/share/keyrings/ubuntu-archive-keyring.gpg' \
      > /etc/apt/sources.list.d/ubuntu.sources; \
    echo 'deb [arch=amd64 signed-by=/usr/share/keyrings/pkgs-osrf-archive-keyring.gpg] https://packages.osrfoundation.org/gazebo/ubuntu-stable noble main' > /etc/apt/sources.list.d/gazebo-stable.list; \
    # Exception for Gazebo's live OSRF repository (issue #103): OSRF removes old\
    # package versions, so exact pins make setup fail after an upstream refresh.\
    # Keep Ubuntu snapshot entries exact; resolve OSRF entries by package name and\
    # retain the archive signature check. The resulting image is pinned by digest.\
    sed -E -e '/^#/d' -e '/ sha256:[0-9a-f]{64}$/ s/=[^[:space:]]+ sha256:[0-9a-f]{64}$//' /tmp/ubuntu-packages.lock; \
    sed -E -i -e '/^#/d' -e '/ sha256:[0-9a-f]{64}$/ s/=[^[:space:]]+ sha256:[0-9a-f]{64}$//' /tmp/ubuntu-packages.lock; \
    export LPL_APT_CA_INFO="${SSL_CERT_FILE:-/tmp/bootstrap-ca.pem}"; \
    export LPL_APT_DEADLINE=900; \
    xargs -a /tmp/ubuntu-packages.lock sh /tmp/apt-install.sh --no-install-recommends; \
    rm -rf /var/lib/apt/lists/*
ARG TASK_VERSION=3.54.0
RUN --mount=type=secret,id=ca,required=false,mode=0444 set -eu; \
    if [ -f /run/secrets/ca ]; then export CURL_CA_BUNDLE=/run/secrets/ca; fi; \
    arch="$(dpkg --print-architecture)"; mkdir /tmp/task; cd /tmp/task; \
    curl --connect-timeout 15 --max-time 120 -fsSLO "https://github.com/go-task/task/releases/download/v${TASK_VERSION}/task_linux_${arch}.tar.gz"; \
    curl --connect-timeout 15 --max-time 120 -fsSLO "https://github.com/go-task/task/releases/download/v${TASK_VERSION}/task_checksums.txt"; \
    sha256sum --ignore-missing -c task_checksums.txt; tar -xzf "task_linux_${arch}.tar.gz" task; install task /usr/local/bin/task; rm -rf /tmp/task
ENV LIVINGPROOF_TOOLING=1 UV_PROJECT_ENVIRONMENT=/opt/gazebo-venv UV_CACHE_DIR=/opt/gazebo-cache UV_SYSTEM_CERTS=true UV_PYTHON_DOWNLOADS=never
RUN mkdir /opt/gazebo-venv /opt/gazebo-cache && chmod 1777 /opt/gazebo-venv /opt/gazebo-cache && groupmod --new-name vscode ubuntu && usermod --login vscode --home /home/vscode --move-home ubuntu
WORKDIR /workspace/gazebo
CMD ["sleep", "infinity"]
# Git is required for build provenance and development tasks.
RUN --mount=type=secret,id=ca,required=false,mode=0444 set -eu; \
    if [ -f /run/secrets/ca ]; then export SSL_CERT_FILE=/run/secrets/ca; fi; \
    export LPL_APT_CA_INFO="${SSL_CERT_FILE:-/etc/ssl/certs/ca-certificates.crt}"; \
    sh /tmp/apt-install.sh --no-install-recommends git=1:2.43.0-1ubuntu7.4 git-man=1:2.43.0-1ubuntu7.4 liberror-perl=0.17029-2; \
    rm -rf /var/lib/apt/lists/* /tmp/apt-install.sh
