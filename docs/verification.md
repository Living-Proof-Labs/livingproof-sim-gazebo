# Distribution and verification

The Python wheel and source distribution contain the command, world and Python code; neither bundles the native Gazebo libraries. Ubuntu 24.04 (`amd64` and `arm64`) requires Gazebo Harmonic including Gazebo Sim 8, the Gazebo Python bindings, and OGRE2 and EGL libraries for camera evidence. Local `tooling` (`compose.yaml`) and CI `verify`/`verify-arm64` jobs use the pre-baked multi-arch `ghcr.io/living-proof-labs/livingproof-gazebo` image pinned by index digest, built on top of the shared Living Proof Labs `-development` image (which is also pinned by matching literal digest in the `packaging` service and job, verified against `DEVELOPMENT_IMAGE` in `tools/ubuntu-snapshot.pin`). `tools/ubuntu-snapshot.pin` pins a dated `snapshot.ubuntu.com` ID for the Ubuntu `noble`, `noble-updates`, `noble-backports`, and `noble-security` pockets, and `tools/install-gazebo-apt.sh` installs the locked package list with `--no-install-recommends` (without `--allow-downgrades`) and records `<snapshot>:<arch>` in `/var/lib/livingproof-gazebo-apt.snapshot`. When that marker matches `tools/ubuntu-snapshot.pin` and the architecture and `gz.math7`/`gz.sim8` import cleanly, setup skips downloading from `snapshot.ubuntu.com`; otherwise it falls back to installing Ubuntu packages from the locked snapshot and OSRF packages from the live signed OSRF index. Ubuntu snapshot pins stay exact. OSRF packages stay on the live signed OSRF index and resolve by package name, because that repository removes old versions (https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/issues/103). A sha256 field on a lock line marks that exception. The daily apt check covers the `noble`, `noble-updates`, and `noble-security` pockets; it requires each of those package names to be present and still requires every other pin's exact version. This is build-environment pinning, not a robot capability result.

`task setup`, `task check`, `task test`, and `task verify` run directly inside the prepared development container. On a Docker host they route through Compose. The test task publishes individual JUnit cases under `artifacts`. A finite headless capture writes a PNG and trajectory separately from any interactive viewer; no browser preview is included.

The test is a physical engine check, not a robot capability PASS. Native engine support is tested on Ubuntu 24.04 `amd64` and `arm64`. Rendering depends on the OGRE2 and EGL software stack; a successful physics-only run does not prove rendering support.


[Gazebo verification runs](https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/actions/workflows/verify.yml)
provide the actual pass/fail status and 14-day evidence artifacts for each revision.
This manual does not embed or claim fresh native test outcomes. No measured line
coverage report is generated. See [PyPI publication](pypi-publication.md) for
automated registry publication and [Version and source](version.md) to identify the
documentation revision separately from package releases and test results.

## Development versions

`hatch-vcs` uses setuptools-scm to derive the package version from Git history.
Before the first version tag, an initial no-tag build is `0.0.1.devN`, where `N`
is the commit distance. After tags exist, untagged commits derive their development
version from the nearest version tag; they do not remain `0.0.1.devN`. A clean
version-tag checkout builds that release version. The configured `0.0.0` fallback
is for unavailable version metadata, not the normal untagged Git build.

## Versioned reports

Default-branch `scenarios.yml` dispatches that succeed (`conclusion == 'success'`)
and whose `head_sha` matches the latest published release commit publish the
assembled Gazebo scenario viewer at
[Reports by version](https://docs.livingprooflabs.com/livingproof-sim-gazebo/reports/),
with stable per-version links (while retained) at
`/livingproof-sim-gazebo/reports/<version>/index.html#run=<uuid>` alongside the
rolling `/livingproof-sim-gazebo/scenarios/` overlay. Dispatch an unfiltered
run on the release commit to publish the complete scenario set; filtered
dispatches overwrite that version directory. Earlier versions are carried
forward from the live site using the default retention limit of 10 unprotected
versions and the 950 MB site size guard. Ordinary release deployments, pull
request previews, and dispatches on non-release commits preserve the published
versioned reports directory without mislabeling older runs as tested against
newer releases.

The published
[v2.10.1 report](https://docs.livingprooflabs.com/livingproof-sim-gazebo/reports/2.10.1/index.html)
replaced the earlier v2.10.0 report because the two uncompressed reports together
exceeded the 950 MB site limit. The
[list of published versions](https://docs.livingprooflabs.com/livingproof-sim-gazebo/reports/)
shows which reports are currently available.

New versions compress trial data. After the rolling `/scenarios/` overlay and pull
request previews are added, the publisher checks the combined site against the
same 950 MB limit. If the combined site is too large, it compresses overlays before pruning older
unprotected versions. Retained versioned reports remain byte-for-byte unchanged.
Compression does not change the decoded report content. The publish log names
every pruned version with the reason and the sizes.

The [report pruning demonstration](report-pruning-demo/index.html) shows the logs
for retention-count, site-size, and overlay pruning using small fictional reports.
