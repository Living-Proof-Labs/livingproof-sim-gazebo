# Contribute

Use a focused [pull request](https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/pulls)
and report non-sensitive problems through [issues](https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/issues).
The repository adopts [collaboration-guidelines v6.0.0](https://github.com/Living-Proof-Labs/collaboration-guidelines/tree/v6.0.0), with the local additions in
[AGENTS.md](https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/blob/main/AGENTS.md).
Original code and documentation are [Apache-2.0](https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/blob/main/LICENSE).
The downloaded shared brand retains its upstream license and attribution.
No dedicated security reporting route is established here; do not post secrets in public issues.

This documentation change selectively adopts the
[documentation recipe at v7.9.1](https://github.com/Living-Proof-Labs/collaboration-guidelines/blob/v7.9.1/docs/documentation-recipe.md)
(resolved commit `26c453379c664eb382775e5b5c070cb76b424590`) and its shared brand.
It does not upgrade the v6.0.0 engineering baseline or runtime dependencies.
Current documentation-home, sibling-manual and source-directory links are the recipe's
bounded navigation exception to dependency pinning.

## Build

Run `task setup` on a Docker host or in the prepared development container.
Save [`brand.css` from the pinned Docs Theme release](https://github.com/Living-Proof-Labs/living-proof-labs.github.io/blob/v2.11.0/brand/docs/brand.css)
as `artifacts/docs-brand.css`, then run `task docs`. CI stages the same stylesheet automatically.

The `tooling` development environment uses the digest-pinned multi-arch `ghcr.io/living-proof-labs/livingproof-gazebo` image so `tools/install-gazebo-apt.sh` skips `snapshot.ubuntu.com` downloads when the image marker matches `tools/ubuntu-snapshot.pin` and the architecture and `gz.math7`/`gz.sim8` import cleanly, and falls back to installing the locked Ubuntu packages from that dated snapshot on any marker mismatch or missing binding (without `--allow-downgrades`). Refresh `docker/gazebo/` in `Living-Proof-Labs/livingproof` after a snapshot bump to restore the zero-download fast path. That pin, `compose.yaml` (`packaging`), and the lock headers must agree on `DEVELOPMENT_IMAGE`. A scheduled workflow may propose a bump as a draft pull request; it is the second writer for snapshot IDs and never writes to `main`. `task docs:reference` refreshes the actual command and Task references;
`task check` checks their freshness. The manual build stages existing Markdown,
requires a nonempty staged stylesheet, records the checked-out Git revision, builds with
Zensical, and checks rendered local links, fragments and brand inclusion.
Review output in `artifacts/manual/`; serve that directory with a static HTTP server.

## Publication

The released manual is built from the exact immutable release tag in `release.yml`
(`build-manual`) and deployed from a separate `deploy-docs` job using the `github-pages`
environment with Pages and identity-token write permissions. Immediately before
deployment, the job reads the current `main` ref through the GitHub API and refuses a
stale workflow revision. API failures also stop deployment. The `deploy-docs` job in
`release.yml` and the `publish-previews` job in `manual-previews.yml` share the
`repository-manual-pages` concurrency group (`cancel-in-progress: false`) to serialize
Pages deployments, while `release.yml` also holds the workflow-level `gazebo-release`
group. Unlike `release.yml`, `manual-previews.yml` has no `main` freshness check; it
always resolves and builds the latest published release tag alongside current open pull
request and overlay artifacts.

Verification (`verify.yml`) builds a development manual and, on `pull_request` events,
packages and uploads `pr-preview-site` (`pr-preview.tar`). Manual, non-blocking robot
scenario runs (`scenarios.yml`, `workflow_dispatch` only) execute packaged Unitree G1,
Unitree Go1, and Booster T1 scenarios with `sim: gazebo` and upload `pr-preview-reports`.
`manual-previews.yml` listens to completed `verify.yml` `pull_request` runs and
completed (`success` or `failure`, or `cancelled` when that run has an unexpired `pr-preview-reports` artifact; never `timed_out`) `scenarios.yml`
`workflow_dispatch` runs from the same repository, checks out and builds the latest
published release manual as the root site, and overlays open pull request previews at
`pr/<number>/`, matching pull request scenario reports at `pr/<number>/scenarios/`
(only when that pull request also has an active `pr/<number>/` preview for the same
head commit), and default-branch scenario reports at `scenarios/` via
`publish-pr-previews` (pinned to `living-proof-labs.github.io` `v2.11.0`, with
`overlay-allow-partial: 'true'` so partial overlays publish only after lane accounting
and recorded manifests are independently verified). `scenarios.yml` assembles recorded
results through `report-action` `v1.11.1` (`results-dir` + `rebuild-index: 'true'`).
`release.yml` uses the same overlay configuration so subsequent release deploys re-apply
the latest unexpired default-branch `scenarios.yml` artifact (and open pull request
previews and scenario overlays). Within a single commit SHA and branch, `scenarios.yml`
carries forward up to 19 earlier unexpired dispatches (20 runs total); a dispatch on a
newer `main` commit starts a fresh overlay and replaces prior-commit dispatches at
`scenarios/`. When no matching unexpired `pr-preview-reports` artifact exists (including
after the 14-day artifact expires without a new dispatch), `publish-pr-previews` writes
a short unavailable message with a relative back link at `scenarios/` or
`pr/<number>/scenarios/` instead of returning HTTP 404.
The Start here page links to `scenarios/` relatively so both `main` and `pr/<number>/`
stay within their own root, and the scenario index links back to the manual
(`← Back to manual`) or pull request preview (`← Back to PR manual preview`).

Prerequisites: enable GitHub Pages with GitHub Actions as its source, allow the
pinned Pages actions, and restrict the `github-pages` deployment environment to
`main`. These settings require separately authorized setup and are managed separately
from documentation updates.
The organization domain must route the repository Pages path. The workflow's
reported `page_url` is authoritative; the configured URL alone proves nothing.
After merge and deployment, verify source identity, README navigation, deep links,
search, sibling links, and desktop/mobile/keyboard use before marking the manual live.
Review and scenario overlay artifacts last 14 days; the Pages transfer artifact lasts one day.

## Adoption limits

Existing authored pages, headings, command and Task generators are preserved.
There is no separately supported public library API documented here.
World realization, including how a caller passes a world spec, is described in
the world realization guide. This repository does not grade a run or write a
result document.
Scenario report integration is manual and non-blocking; it is separate from required pull
request verification gates. Measured line coverage is not available.
Independent review and live deployment verification remain required adoption evidence.
