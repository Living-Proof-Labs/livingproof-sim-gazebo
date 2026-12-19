<!-- SPDX-License-Identifier: Apache-2.0 -->

# Recorded OSRF lock metadata

`osrf-locked-packages.json` contains the package, version, architecture,
dependencies and digest fields from the OSRF Noble amd64 index fetched on
2026-11-19:

https://packages.osrfoundation.org/gazebo/ubuntu-stable/dists/noble/main/binary-amd64/Packages.gz

The compressed source SHA256 was
`001aaad5adf89261230dbd54202fa85ec3a501bd387369e6d61fa3d92bd80daa`.
The selection contains all 124 OSRF package names recorded in main's lock at
`64435ebe0e6667c99223730c6f2a2f78ec66c52d`. Of those, 123 match the locked version.
The index no longer contains `libgz-cmake3-dev=3.6.0-1~noble`; its actual current
3.7.0 stanza is retained. The offline check intentionally reports that missing
version instead of inventing old metadata or silently omitting the package.
The old package's pool URL also returned HTTP 404. The separate reviewed pin
repair in PR #58, merged at `9968ca9`, updated the lock to the captured 3.7.0
version and digest. With that repair integrated, all 124 recorded package
versions match the lock; the historical fixture has not been regenerated.

The fixture is independent of the lock under test: do not regenerate it from
lock versions or hashes. To refresh after a reviewed pin change, fetch the URL,
record its compressed SHA256 and date, parse the Debian control stanzas, select
all locked OSRF package names and their exact versions, and retain only
`Package`, `Version`, `Architecture`, `Depends`, `Pre-Depends`, and `SHA256`.
Sort by `Package` and serialize as indented JSON. Explicitly investigate any
missing version. The fixture guard also fails if a digest-bearing lock package
has no recorded metadata. New OSRF packages without digests are discovered by
the live monitor; refresh the fixture when adding them.

Offline digest coverage conservatively requires a hash for every recorded OSRF
package name, including a stale version. The live monitor exempts a version
available in Ubuntu and discovers newly added OSRF packages without relying on
recorded hashes. The offline fixture is not a claim about current availability.

Mutation tests use a scratch lock consistent with this recorded index so an
existing unrelated pin defect cannot mask the mutation. Separate tests run the
same guards against the actual committed lock. Exact `Depends` and `Pre-Depends`
are checked, including missing dependencies and continuation lines. This is not
an apt solver: unsupported exact-version alternatives fail explicitly; none
occur in this captured set. Non-exact constraints remain apt's responsibility.

Refreshed on 2026-11-29 after the OSRF index dropped `libgz-gui8=8.4.0-1~noble`
and `libgz-gui8-dev=8.4.0-1~noble`, which broke the image build from 2026-11-26.
Compressed source SHA256 `cf4bdba0a35abbae6d9d52b628c0fd9a7fbd2614eb0ec9a4ca448782d187ab48`.
Only those two records changed (now `8.5.0-1~noble`); the lock was regenerated with
`tools/regenerate-ubuntu-lock.sh --refresh --write` at snapshot `20261127T000000Z`.

Refreshed on 2026-12-04 after the OSRF index dropped 55 locked versions
(`8.15.0-1~noble`, `13.7.0-1~noble` and `8.3.0-1~noble`) and published
`8.16.0-1~noble`, `13.7.1-1~noble` and `8.4.0-1~noble`, which broke the image
build and the live pin check (issue #94). Compressed source SHA256
`4d65d47cfdf9fc10e4ffee008a3f0689590b4b053a3ae42d1fda3b6cf1601e4f`.
The 55 records for those packages changed, and the two new exact dependencies
`libgz-sensors8-cpu-lidar` and `libgz-sensors8-cpu-lidar-dev` (8.4.0-1~noble) were
added (126 records). The lock was regenerated with
`tools/regenerate-ubuntu-lock.sh 20261127T000000Z --refresh --write` at the same
snapshot, so no Ubuntu pin moved.

Refreshed on 2026-12-04 after the OSRF index dropped `libogre-next-2.3-dev` and
`libogre-next-2.3.0` at `2.3.1-9osrf~noble` (the amd64 noble .debs also 404 from
the pool) and published `2.3.1-11osrf~noble`, which broke `task setup` on every
branch that builds the image (issue #101). Compressed source SHA256
`7d426da7c0cda237ac895772344df31d0a7902b45c5a843c4735150ce47f210d`.
Only those two records changed. The lock lines (527–528) and their recorded
SHA256 values were updated by hand to the live index; this is not a
`regenerate-ubuntu-lock.sh` run and no Ubuntu pin moved.

## `osrf-locked-packages-arm64.json`

Captured on 2026-12-19 from the OSRF Noble `arm64` index to verify
`tools/ubuntu-packages-arm64.lock` offline:

https://packages.osrfoundation.org/gazebo/ubuntu-stable/dists/noble/main/binary-arm64/Packages.gz

Compressed source SHA256:
`307007cfac7661c7bfd649305147baa5c3d15cd30c2b46ba334225c3cb72e301`.
Contains all 126 OSRF package records matching `tools/ubuntu-packages-arm64.lock`
at Ubuntu snapshot `20261216T000000Z` (generated with
`tools/regenerate-ubuntu-lock.sh 20261216T000000Z --arch arm64 --write --refresh`).
