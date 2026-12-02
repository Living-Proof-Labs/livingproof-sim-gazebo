# Gazebo PyPI preparation

This is a disabled receiving workflow, not a PyPI publisher. It does not run a
manual release step, request an identity token, upload a workflow artifact, or
contact PyPI. The existing GitHub release and native Gazebo verification stay
unchanged.

## Automatic handoff

A separate activation should add a dedicated job to the GitHub release pipeline
after successful assembly and anonymous checksum verification. The sender must
require the existing successful protected-`main` verification, and confirm the
exact tag is published, stable, and immutable. It dispatches
`publish-pypi.yml` on `main` with that tag, source SHA, and its GitHub release
run ID. GitHub's short-lived workflow token can dispatch this event with
`actions: write` in that job only; it cannot trigger a new workflow by posting a
normal release event. For the production path, remove the draft's static
disable clause in the activation change. No personal token, manual dispatch,
or permanent enable flag is needed.

The receiver requires the repository, protected `main`, the GitHub Actions
bot, an exact tag/SHA match, a successful main verification run, and the trusted
release workflow run with its successful assembly job. It checks the original
release bytes against both GitHub's asset digests and the release's
`SHA256SUMS`, validates both distribution records, and stages only the
original wheel and source archive in runner-local storage. It does not execute
code from the release checkout or rebuild the files for upload.

Enable only after Gazebo has a PyPI Trusted Publisher registration and the
shared uploader is available and verified at a stable release, tracked in
[Collaboration Guidelines #27](https://github.com/Living-Proof-Labs/collaboration-guidelines/issues/27).
At activation, isolate upload permissions in the `pypi` environment job and
pass only the verified Python distributions to it. Reprove the automated
handoff before enabling live uploads.

## Package readiness

GitHub release v1.0.22 uses a direct GitHub reference to Common 1.0.0 in the
wheel and source build requirements. The preflight deliberately rejects it.
A subsequent change must update the local pinned Common policy, move build and
runtime dependencies to a compatible PyPI release, regenerate the `uv` lock,
and verify isolated wheel/source installation with the existing native
Gazebo bindings. It must go through the existing release pipeline and use
a new immutable version, not replace v1.0.22. Gazebo does not ship an
independent Debian asset; its system Gazebo dependency and apt lock stay on
their existing path.
