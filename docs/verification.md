# Distribution and verification

The Python wheel and source distribution contain the command, world and Python code; neither bundles the native Gazebo libraries. Ubuntu 24.04 (`amd64` and `arm64`) requires Gazebo Harmonic including Gazebo Sim 8, the Gazebo Python bindings, and OGRE2 and EGL libraries for camera evidence. The development image pins an Ubuntu digest, a dated snapshot.ubuntu.com ID for the Ubuntu archive and security pockets, Task and uv. Ubuntu packages are installed from that snapshot with `--no-install-recommends`. The base has no CA bundle and Ubuntu's snapshot is HTTPS-only. A disposable stage installs unpinned live-archive ca-certificates only to obtain public trust roots. The development stage starts again from the same pinned Ubuntu base and mounts only that temporary CA bundle for snapshot HTTPS. Live-archive packages never enter the development image; its CA and OpenSSL packages come from the locked snapshot. The ISRG root is not vendored. Ubuntu snapshot pins stay exact. OSRF packages stay on the live signed OSRF index and resolve by package name, because that repository removes old versions (https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/issues/103). A sha256 field on a lock line marks that exception. The daily apt check requires each of those package names to be present and still requires every other pin's exact version. The image records the versions it actually installed in `/usr/local/share/os-packages.tsv`. This is build-environment pinning, not a robot capability result.

`task setup`, `task check`, `task test`, and `task verify` run directly inside the prepared development container. On a Docker host they route through Compose. The test task publishes individual JUnit cases under `artifacts`. A finite headless capture writes a PNG and trajectory separately from any interactive viewer; no browser preview is included.

The test is a physical engine check, not a robot capability PASS. Native engine support is tested on Ubuntu 24.04 `amd64` and `arm64`. Rendering depends on the OGRE2 and EGL software stack; a successful physics-only run does not prove rendering support.


[Gazebo verification runs](https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/actions/workflows/verify.yml)
provide the actual pass/fail status and 14-day evidence artifacts for each revision.
This manual does not embed or claim fresh native test outcomes. No measured line
coverage report is generated. See [Version and source](version.md) to identify the
documentation revision separately from package releases and test results.

## Development versions

`hatch-vcs` uses setuptools-scm to derive the package version from Git history.
Before the first version tag, an initial no-tag build is `0.0.1.devN`, where `N`
is the commit distance. After tags exist, untagged commits derive their development
version from the nearest version tag; they do not remain `0.0.1.devN`. A clean
version-tag checkout builds that release version. The configured `0.0.0` fallback
is for unavailable version metadata, not the normal untagged Git build.
