<!-- SPDX-License-Identifier: Apache-2.0 -->

# Gazebo publication to PyPI

The immutable GitHub release remains the only source of upload bytes. Native
Gazebo bindings and the apt lock stay on their existing Ubuntu/OSRF path.

A protected-main Verify completion starts the normal Gazebo release, whose
run title seals the original Verify run ID, attempt, and source SHA. The
separate relay starts only when that exact first-party release run completes.
It seals the release ID, attempt, and source in its own title, then checks the
original Verify attempt and the successful, completed Python asset assembly.
The immutable release's publication time must fall within that assembly.
A later manual or Pages failure does not invalidate verified package assembly;
a failed assembly or cancelled release run does not authorize upload. There
is no polling window and no dependency from the normal GitHub release to PyPI.
An ineligible direct Common dependency remains a clean no-op.

The shared dispatch action uses the same repository's short-lived job token to
start `publish-pypi.yml` on protected main without human dispatch. The receiver
accepts only that bot, independently reauthenticates the sealed Verify attempt
and sealed Release attempt, checks the GitHub hashes, manifest
and recorded build provenance, and verifies standalone installations from
the public registry. Native proof comes from the existing Gazebo release run.
Any source installation builds only for validation. The upload job takes only
the same-run wheel and source artifact ID and verified checksums. The pinned
shared guard checks those bytes, then the pinned PyPA upload action runs as a
direct workflow step using OpenID Connect in the repository's main-only `pypi`
environment. It does not rebuild or upload anything else.

## Activation prerequisites

Keep the pull request draft until the Common pin is migrated and a clean
native wheel/source release can be produced, and the Gazebo Trusted Publisher
registration is verified on PyPI. The pending registration is not visible to
a public registry client; it is a review prerequisite, not a runtime flag.
Do not replace or backfill releases through v1.0.24. Their wheel and
source use the ineligible Common 1.0.0 GitHub URL. After activation the next ordinary
verified, eligible release enters the automatic path. Shared publishing is
tracked in [Collaboration Guidelines #27](https://github.com/Living-Proof-Labs/collaboration-guidelines/issues/27).

## Retry

Use the original receiver run linked by the dispatcher and its **Re-run failed
jobs** action within GitHub's 30-day window. Never dispatch a replacement or
rebuild release assets. A receiver retry retains the sealed Release and Verify attempts;
later attempts cannot invalidate or replace it. If preparation needs a retry,
it downloads the same immutable GitHub release bytes again. If publication
may have partially succeeded, compare the PyPI file hashes first. If both
match, stop; if one is missing, a digest differs, or the original artifact
is unavailable, investigate rather than retrying blindly. If the workflow
itself was faulty, rerunning it uses the original workflow revision; review a
separate recovery using the original immutable files instead.
