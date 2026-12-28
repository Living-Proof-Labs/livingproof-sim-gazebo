# livingproof-sim-gazebo

A bounded, native Gazebo Harmonic physics and camera evidence slice for Living Proof Labs. **[Start here: Gazebo manual](https://docs.livingprooflabs.com/livingproof-sim-gazebo/)**. Manual, non-blocking [Gazebo scenario verification reports](https://docs.livingprooflabs.com/livingproof-sim-gazebo/scenarios/) are overlaid beside the manual from `main` dispatches. The companion [MuJoCo manual](https://docs.livingprooflabs.com/livingproof-sim-mujoco/) covers its separate engine implementation.

## Supported platform and native prerequisites

- **Supported platform:** Ubuntu 24.04 (`amd64` and `arm64`).
- **Native prerequisites:** Python 3.12 (`>=3.12,<3.13`), **Gazebo Harmonic / Gazebo Sim 8** (`gz-harmonic`, `gz-sim8-cli`, and the Gazebo Python bindings from the OSRF `gazebo-stable` `noble main` apt repository), and **OGRE2 and EGL** software rendering libraries (`libegl1`, `libegl-mesa0`) for camera evidence. Physics-only runs do not require a graphics context. Ubuntu snapshot pins stay exact in [`tools/ubuntu-packages.lock`](tools/ubuntu-packages.lock) (`amd64`), [`tools/ubuntu-packages-arm64.lock`](tools/ubuntu-packages-arm64.lock) (`arm64`), and [`tools/ubuntu-snapshot.pin`](tools/ubuntu-snapshot.pin). OSRF packages resolve by name ([#103](https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/issues/103)).
- **Package scope:** The Python wheel and source distribution contain only the Python CLI, Gazebo realization, and package code (declaring `livingproof-common` and `livingproof-sim` as runtime dependencies, not bundled inside the wheel). **The wheel does not bundle native Gazebo libraries or a world spec**, and **engine evidence does not establish robot capability or safety certification** (it is not a robot capability PASS). It implements the `livingproof-sim` simulator contract as `gazebo` (see [docs/simulator.md](docs/simulator.md)), including closed-loop MuJoCo XML (MJCF) robot trials. No browser preview or robot stack is included.

## Installing a released wheel

Released wheels, source distributions, and `SHA256SUMS` are published on [GitHub Releases](https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/releases). On an Ubuntu 24.04 `amd64` or `arm64` host with the native Gazebo prerequisites installed, verify the checksums and install the wheel into a virtual environment that exposes the system Gazebo Python bindings:

```sh
sha256sum --ignore-missing -c SHA256SUMS
python3 -m venv --system-site-packages .venv
.venv/bin/pip install livingproof_sim_gazebo-<version>-py3-none-any.whl
.venv/bin/livingproof-sim-gazebo --steps 1000 --timeout 180 --output trajectory.json --render-output frame.png
```

## How a release is published

A push to `main` runs verification first. After the entire verification workflow succeeds, a separate release workflow accepts only a same-repository push to `main` whose verified `head_sha` equals the release event’s `github.sha`. The shared release workflow checks out that event revision and asserts `HEAD == GITHUB_SHA` before releasing. If main has moved before the release event, the older verification is rejected; newer main must pass its own verification. A move after the event cannot change the checked-out revision. A draft is created only if that push has releasable commits. It creates a draft release and tag. The `assemble` job checks out that tag, checks that the tag names the **same commit** verification just passed, then re-runs `task verify`, `task package`, and `task smoke` at the tag.

The wheel and sdist cannot be taken from the earlier `verify` job: this package uses `hatch-vcs`, so the version (and the filenames) come from the git tag, which does not exist until the draft is created. Rebuilding at that tag, after proving it names the verified commit, is how the published assets stay tied to the verified run. `SHA256SUMS` is generated from those rebuilt assets, attached to the draft with the wheel and sdist, and only then is the draft published. Tags are not retargeted, and a published release is not altered.

If `assemble` fails before publication, the draft remains **unpublished**. Re-run the failed `assemble` job in that same workflow run. The strict publisher reuses matching assets and uploads only missing files. It stops on different bytes or unexpected assets. If publication succeeded before a download check failed, the retry verifies the exact immutable release and its public downloads without replacing assets. Do not retarget the tag or create a second release. A full re-run of the workflow will not recreate the draft, because the tag already exists; finish the existing draft instead.

## Development and verification

On a Docker host, run `task setup` then `task verify`. Inside the development container the same commands work without Docker. `task test` writes JUnit results and explicit finite trajectory and PNG evidence to `artifacts/`. See [distribution and verification](docs/verification.md).

The [published manual](https://docs.livingprooflabs.com/livingproof-sim-gazebo/) is served through GitHub Pages. Manual, non-blocking robot scenario runs (`.github/workflows/scenarios.yml`) are published at [Gazebo scenario verification reports](https://docs.livingprooflabs.com/livingproof-sim-gazebo/scenarios/) from `main` dispatches and under `pr/<number>/scenarios/` alongside `pr/<number>/` previews for open pull requests. See [publication details](docs/contribute.md#publication).

### Updating the Ubuntu snapshot and development image

The `tooling` service in [`compose.yaml`](compose.yaml) and the `verify` and
`verify-arm64` jobs in [`.github/workflows/verify.yml`](.github/workflows/verify.yml)
use the pre-baked multi-arch `ghcr.io/living-proof-labs/livingproof-gazebo` image
pinned by index digest. When that image's
`/var/lib/livingproof-gazebo-apt.snapshot` marker matches `tools/ubuntu-snapshot.pin`
and the architecture and `gz.math7`/`gz.sim8` import cleanly,
`tools/install-gazebo-apt.sh` exits immediately without downloading from
`snapshot.ubuntu.com`. On any marker mismatch or missing binding,
`tools/install-gazebo-apt.sh` falls back to installing the locked packages from the
snapshot (`tools/apt-install.sh` does not pass `--allow-downgrades`, so keep
`tools/ubuntu-snapshot.pin` and the locks aligned when bumping `livingproof-gazebo`
across snapshot or base-epoch changes). Refresh `docker/gazebo/` in
`Living-Proof-Labs/livingproof` after a snapshot bump to restore the zero-download
fast path. The `packaging` service and job stay on `DEVELOPMENT_IMAGE` from
[`tools/ubuntu-snapshot.pin`](tools/ubuntu-snapshot.pin).

When updating the shared `-development` image used by `packaging` in
[`compose.yaml`](compose.yaml), update `DEVELOPMENT_IMAGE` in
[the snapshot pin](tools/ubuntu-snapshot.pin) to match, and run `bash tools/regenerate-ubuntu-lock.sh <snapshot-id> --arch amd64 --write --refresh`
and `bash tools/regenerate-ubuntu-lock.sh <snapshot-id> --arch arm64 --write --refresh`
to regenerate [`tools/ubuntu-packages.lock`](tools/ubuntu-packages.lock) and
[`tools/ubuntu-packages-arm64.lock`](tools/ubuntu-packages-arm64.lock) against
a signed Ubuntu snapshot. Commit `compose.yaml`, the pin, and both lock files
together, then run `task setup` and `task verify` on a Docker host. Other
dependency updates use the regular Renovate policy.

### Released manual delivery

Verification builds an explicitly development manual, retaining the ordinary native
checks, package and smoke tests. After package assembly publishes the release, the
read-only manual build checks out its exact tag and requires a published immutable
stable release, matching tag/version and verified source, and a clean working tree.
The visible version page and `build.json` identify that release; acceptance checks
all generated bytes against the hashes recorded after the manual checks.

The root manual published to Pages comes only from that accepted release site;
`deploy-docs` then overlays active open pull request previews and the latest unexpired
default-branch `scenarios.yml` artifact via `publish-pr-previews` under the
`repository-manual-pages` job concurrency group. Same-commit, same-branch scenario
dispatches accumulate up to 20 runs inside `pr-preview-reports`; a dispatch on a newer
`main` commit replaces prior-commit dispatches at `scenarios/`. When no matching unexpired
artifact exists (for a pull request preview or on `main` after the 14-day artifact expires),
`publish-pr-previews` writes a short unavailable message with a relative back link at
`pr/<number>/scenarios/` or `scenarios/` instead of returning HTTP 404. A separate deployment job holds Pages
permissions and checks current main before deployment. Release concurrency
(`gazebo-release`) spans assembly, manual build and deployment. Evidence artifacts
include the release tag and source SHA in their names; preview artifacts remain
development evidence.

If manual delivery fails, re-run the failed `build-manual` or `deploy-docs` job in
the same release run while its source remains current main. This reuses the
existing immutable release and does not create or move tags or republish packages.
If the Pages transfer artifact has expired, re-run `build-manual` and deployment.
A whole-workflow rerun that returns no release does not publish a manual. Existing
mutable releases are rejected; no historical release is relabeled or backfilled.

Each Pages upload has a run- and attempt-specific name. Deployment uses the native
same-run artifact service to download by the actual upload ID and by the build's
exact attempt name, with one retry for each route. Both downloaded tar SHA-256
values must match the archived accepted manual. Only then does the authenticated
main freshness check run, immediately before Pages deployment under both the
workflow-level `gazebo-release` and job-level `repository-manual-pages` concurrency
locks. Deploy-only retries retain the build's artifact identity.
No additional token permissions are required.
