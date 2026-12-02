<!-- SPDX-License-Identifier: Apache-2.0 -->

# Gazebo publication to PyPI

The immutable GitHub release remains the only source of upload bytes. Native
Gazebo bindings and the apt lock stay on their existing Ubuntu/OSRF path.

A completed protected-main Verify run starts a separate read-only relay, which
seals the Verify run ID, attempt, and source SHA in its run title. If either
Gazebo Common dependency still points at a direct URL or lacks the registry
floor, the relay does nothing. Otherwise it waits up to about 15 minutes for the
separate GitHub release workflow at that source. The original native pipeline
does not wait on or depend on PyPI. The release must be immutable, and its
publication time must match a unique successful assembly in a completed
GitHub release attempt at the verified commit.

The shared dispatch action uses the same repository's short-lived job token to
start `publish-pypi.yml` on protected main without human dispatch. The receiver
accepts only that bot, independently reauthenticates the sealed Verify attempt
and original successful release assembly, checks the GitHub hashes, manifest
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
Do not replace or backfill the ineligible v1.0.22 release. Its wheel and
source both use the Common 1.0.0 GitHub URL. After activation the next ordinary
verified, eligible release enters the automatic path. Shared publishing is
tracked in [Collaboration Guidelines #27](https://github.com/Living-Proof-Labs/collaboration-guidelines/issues/27).

## Retry

Use the original receiver run linked by the dispatcher and its **Re-run failed
jobs** action within GitHub's 30-day window. Never dispatch a replacement or
rebuild release assets. A receiver retry retains the original Verify attempt;
later attempts cannot invalidate or replace it. If preparation needs a retry,
it downloads the same immutable GitHub release bytes again. If publication
may have partially succeeded, compare the PyPI file hashes first. If both
match, stop; if one is missing, a digest differs, or the original artifact
is unavailable, investigate rather than retrying blindly. If the workflow
itself was faulty, rerunning it uses the original workflow revision; review a
separate recovery using the original immutable files instead.
