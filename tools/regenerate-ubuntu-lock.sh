#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Resolve tools/ubuntu-packages.lock (amd64) or tools/ubuntu-packages-arm64.lock
# (arm64) against one dated snapshot.ubuntu.com snapshot on top of the pinned
# -development image, and optionally write the lock (with OSRF sha256 values)
# and the snapshot ID back to the repo.
#
#   tools/regenerate-ubuntu-lock.sh SNAPSHOT_ID [WORKDIR] [--arch amd64|arm64] [--download] [--write] [--refresh]
#
# Needs: bash, curl, python3, apt-get with an https method, and docker (unless
# running directly inside the pinned -development image).
#
# SNAPSHOT_ID must be in the past. A future ID is served as the moving latest
# archive. OSRF is added as Trusted: yes ONLY so the host apt 3.0.4/sqv
# simulation can resolve OSRF pins; install-gazebo-apt.sh verifies
# packages.osrfoundation.org with gazebo.gpg. The locked install is simulated
# with --no-install-recommends.
set -euo pipefail
SNAP=${1:?usage: regenerate-ubuntu-lock.sh SNAPSHOT_ID [WORKDIR] [--arch amd64|arm64] [--download] [--write] [--refresh]}
shift
WORK=
ARCH=amd64
DOWNLOAD=
WRITE=
REFRESH=
while [[ $# -gt 0 ]]; do
  arg=$1
  shift
  case $arg in
    --download) DOWNLOAD=1 ;;
    --write) WRITE=1 ;;
    --refresh) REFRESH=1 ;;
    --arch)
      [[ $# -gt 0 ]] || { echo "missing value for --arch (expected amd64 or arm64)" >&2; exit 2; }
      ARCH=$1
      shift
      ;;
    --arch=*) ARCH=${arg#--arch=} ;;
    --*) echo "unknown flag: $arg" >&2; exit 2 ;;
    *) WORK=$arg ;;
  esac
done

case $ARCH in
  amd64) LOCK_REL=tools/ubuntu-packages.lock ;;
  arm64) LOCK_REL=tools/ubuntu-packages-arm64.lock ;;
  *) echo "unsupported --arch: $ARCH (expected amd64 or arm64)" >&2; exit 2 ;;
esac

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PIN=$ROOT/tools/ubuntu-snapshot.pin
LOCK_FILE=$ROOT/$LOCK_REL
[[ $SNAP =~ ^20[0-9]{6}T[0-9]{6}Z$ ]] || { echo "bad snapshot id: $SNAP" >&2; exit 2; }
bash "$ROOT/tools/check-snapshot-id.sh" "$SNAP" "2026-01-01T00:00:00Z"

dev_image=$(sed -n 's/^DEVELOPMENT_IMAGE=//p' "$PIN")
ubuntu_release=$(sed -n 's/^UBUNTU_RELEASE=//p' "$PIN")
[[ -n $dev_image ]] || { echo "missing DEVELOPMENT_IMAGE in $PIN" >&2; exit 2; }
[[ -n $ubuntu_release ]] || { echo "missing UBUNTU_RELEASE in $PIN" >&2; exit 2; }

if [[ -z $WORK ]]; then
  if [[ $ARCH == amd64 ]]; then
    WORK=/tmp/apt-snapshot-regen
  else
    WORK=/tmp/apt-snapshot-regen-$ARCH
  fi
fi
WORK=$(realpath -m "$WORK")
mkdir -p "$WORK/img" "$WORK/apt/state/lists/partial" "$WORK/apt/cache/archives/partial"
mkdir -p "$WORK/apt/sources.list.d" "$WORK/apt/conf.d" "$WORK/apt/prefs.d"

if [[ -s $WORK/img/rootfs/var/lib/dpkg/status && -e $WORK/img/rootfs/usr/share/keyrings/ubuntu-archive-keyring.gpg ]]; then
  cp "$WORK/img/rootfs/var/lib/dpkg/status" "$WORK/img/status.tmp"
  cp "$WORK/img/rootfs/usr/share/keyrings/ubuntu-archive-keyring.gpg" "$WORK/img/ubuntu-archive-keyring.gpg.tmp"
elif [[ ! -s $WORK/img/status || ! -s $WORK/img/ubuntu-archive-keyring.gpg ]]; then
  if command -v docker >/dev/null 2>&1; then
    create_image=$(python3 - "$dev_image" "$ARCH" <<'PY'
import json, re, subprocess, sys

dev_image, arch = sys.argv[1], sys.argv[2]
want_platform = f"linux/{arch}"
IMAGE_MEDIA_TYPES = {
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
}

try:
    inspected = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Os}}/{{.Architecture}}", dev_image],
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
        timeout=60,
        check=False,
    )
except subprocess.TimeoutExpired:
    print(f"error: docker image inspect timed out for {dev_image}", file=sys.stderr)
    raise SystemExit(1)

if inspected.returncode == 0 and inspected.stdout.strip() == want_platform:
    print(dev_image)
    raise SystemExit(0)

# Classic Docker graphdrivers cannot store two platform manifests under the same
# multi-arch index digest ("cannot overwrite digest ..."). Resolve the target
# platform's manifest digest so sequential --arch amd64 and --arch arm64 runs
# never collide on the index digest or delete the caller's cached image.
repo_and_tag, at, index_digest = dev_image.partition("@")
slash = repo_and_tag.rfind("/")
colon = repo_and_tag.rfind(":")
repo_part = repo_and_tag[:colon] if colon > slash else repo_and_tag
manifest_ref = f"{repo_part}@{index_digest}" if at else dev_image

try:
    manifest = subprocess.run(
        ["docker", "manifest", "inspect", manifest_ref],
        capture_output=True,
        stdin=subprocess.DEVNULL,
        text=True,
        timeout=60,
        check=False,
    )
except subprocess.TimeoutExpired:
    print(f"error: docker manifest inspect timed out for {manifest_ref}", file=sys.stderr)
    raise SystemExit(1)

if manifest.returncode != 0:
    print(
        f"warning: docker manifest inspect failed for {manifest_ref}; "
        f"falling back to {dev_image}: {manifest.stderr.strip()}",
        file=sys.stderr,
    )
    print(dev_image)
    raise SystemExit(0)

try:
    doc = json.loads(manifest.stdout)
except json.JSONDecodeError as exc:
    print(f"error: could not parse manifest JSON for {manifest_ref}: {exc}", file=sys.stderr)
    raise SystemExit(1)

if not isinstance(doc, dict):
    print(f"error: expected manifest object JSON for {manifest_ref}", file=sys.stderr)
    raise SystemExit(1)

if "manifests" not in doc:
    print(dev_image)
    raise SystemExit(0)

manifests = doc["manifests"]
if not isinstance(manifests, list):
    print(f"error: expected manifests list in {manifest_ref}", file=sys.stderr)
    raise SystemExit(1)

matches = []
for entry in manifests:
    if not isinstance(entry, dict):
        continue
    if entry.get("artifactType"):
        continue
    media_type = entry.get("mediaType")
    if media_type is not None and media_type not in IMAGE_MEDIA_TYPES:
        continue
    plat = entry.get("platform")
    if not isinstance(plat, dict):
        continue
    if plat.get("os") != "linux" or plat.get("architecture") != arch:
        continue
    annotations = entry.get("annotations")
    if isinstance(annotations, dict) and (
        annotations.get("vnd.docker.reference.type") == "attestation-manifest"
    ):
        continue
    digest = entry.get("digest")
    if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        continue
    variant = plat.get("variant") or ""
    if not isinstance(variant, str):
        continue
    if variant == "":
        rank = 0
    elif arch == "arm64" and variant == "v8":
        rank = 1
    else:
        continue
    matches.append((rank, variant, digest))

if not matches:
    print(f"error: no {want_platform} image manifest found in {manifest_ref}", file=sys.stderr)
    raise SystemExit(1)

best_rank = min(item[0] for item in matches)
best_digests = sorted({item[2] for item in matches if item[0] == best_rank})
if len(best_digests) != 1:
    print(
        f"error: multiple {want_platform} image manifests found in {manifest_ref}: "
        + ", ".join(best_digests),
        file=sys.stderr,
    )
    raise SystemExit(1)

print(f"{repo_part}@{best_digests[0]}")
PY
    )
    cid=$(docker create --platform "linux/$ARCH" "$create_image")
    cleanup_cid() { docker rm -f "$cid" >/dev/null 2>&1 || true; }
    trap cleanup_cid EXIT INT TERM
    docker cp "$cid:/var/lib/dpkg/status" "$WORK/img/status.tmp"
    docker cp "$cid:/usr/share/keyrings/ubuntu-archive-keyring.gpg" "$WORK/img/ubuntu-archive-keyring.gpg.tmp"
    cleanup_cid
    trap - EXIT INT TERM
  elif [[ -r /var/lib/dpkg/status && -r /usr/share/keyrings/ubuntu-archive-keyring.gpg ]]; then
    cp /var/lib/dpkg/status "$WORK/img/status.tmp"
    cp /usr/share/keyrings/ubuntu-archive-keyring.gpg "$WORK/img/ubuntu-archive-keyring.gpg.tmp"
  else
    echo "need docker or a local Ubuntu rootfs to read base dpkg status" >&2
    exit 1
  fi
fi

status_check="$WORK/img/status"
[[ -f $WORK/img/status.tmp ]] && status_check="$WORK/img/status.tmp"
if ! python3 - "$status_check" "$ARCH" <<'PY'
import sys
path, want = sys.argv[1], sys.argv[2]
for block in open(path, encoding="utf-8").read().split("\n\n"):
    fields = dict(
        line.split(": ", 1) for line in block.splitlines() if ": " in line and line[0] != " "
    )
    if fields.get("Package") == "dpkg" and "install ok installed" in fields.get("Status", ""):
        raise SystemExit(0 if fields.get("Architecture") == want else 1)
raise SystemExit(1)
PY
then
  rm -f "$WORK/img/status.tmp" "$WORK/img/ubuntu-archive-keyring.gpg.tmp"
  echo "base dpkg status does not match --arch $ARCH" >&2
  exit 1
fi
if [[ -f $WORK/img/status.tmp ]]; then
  mv "$WORK/img/status.tmp" "$WORK/img/status"
  mv "$WORK/img/ubuntu-archive-keyring.gpg.tmp" "$WORK/img/ubuntu-archive-keyring.gpg"
fi

KEYRING=$WORK/img/ubuntu-archive-keyring.gpg
cp "$WORK/img/status" "$WORK/apt/status"
snap=https://snapshot.ubuntu.com/ubuntu/$SNAP/
cat > "$WORK/apt/sources.list.d/ubuntu.sources" <<SRC
Types: deb
URIs: $snap
Suites: noble noble-updates noble-backports noble-security
Components: main universe restricted multiverse
Architectures: $ARCH
Signed-By: $KEYRING
SRC
# Host apt 3.0.4 with sqv rejects the OSRF key; Trusted: yes is only for this
# simulation. install-gazebo-apt.sh verifies packages.osrfoundation.org with gazebo.gpg.
cat > "$WORK/apt/sources.list.d/gazebo.sources" <<SRC
Types: deb
URIs: https://packages.osrfoundation.org/gazebo/ubuntu-stable
Suites: noble
Components: main
Architectures: $ARCH
Trusted: yes
SRC
cat > "$WORK/apt.conf" <<CONF
Dir::Etc::main "/dev/null";
Dir::Etc::parts "$WORK/apt/conf.d";
Dir::Etc::sourcelist "/dev/null";
Dir::Etc::sourceparts "$WORK/apt/sources.list.d";
Dir::Etc::preferences "/dev/null";
Dir::Etc::preferencesparts "$WORK/apt/prefs.d";
Dir::State "$WORK/apt/state";
Dir::State::status "$WORK/apt/status";
Dir::Cache "$WORK/apt/cache";
APT::Architecture "$ARCH";
APT::Architectures "$ARCH";
APT::Sandbox::User "";
Debug::NoLocking "true";
Acquire::Languages "none";
CONF
export APT_CONFIG=$WORK/apt.conf

echo "base image: $dev_image (linux/$ARCH)"
echo "lock file:  $LOCK_REL"
echo "snapshot:   $snap"
update_out=$(apt-get update 2>&1) || {
  printf '%s\n' "$update_out"
  echo "apt-get update failed (signature or fetch)" >&2
  exit 1
}
printf '%s\n' "$update_out"
if printf '%s\n' "$update_out" | grep -E '^(Err|E:)'; then
  echo "apt-get update failed (signature or fetch)" >&2
  exit 1
fi

if [[ -n ${REFRESH:-} ]]; then
  pins=(
    gz-harmonic
    gz-sim8-cli
    python3-gz-math7
    python3-gz-sim8
    libegl1
    libegl-mesa0
  )
  echo "pins:       ${#pins[@]} top-level Gazebo/EGL packages (--refresh)"
else
  mapfile -t pins < <(python3 - "$LOCK_FILE" <<'PY'
import re, sys
from pathlib import Path
lock = Path(sys.argv[1])
seen = {}
for line in lock.read_text().splitlines():
    line = line.strip()
    if line and not line.startswith("#"):
        name, rest = line.split("=", 1)
        version, *metadata = rest.split()
        is_osrf = any(re.fullmatch(r"sha256:[0-9a-f]{64}", field) for field in metadata)
        seen[name] = name if is_osrf else f"{name}={version}"
print("\n".join(seen.values()))
PY
  )
  echo "pins:       ${#pins[@]} (existing lock)"
fi

set +e
apt-get -s install -y --no-install-recommends "${pins[@]}" > "$WORK/simulate.out" 2> "$WORK/simulate.err"
status=$?
set -e
if [[ $status -ne 0 ]]; then
  echo "RESULT: lock does NOT resolve at $SNAP"
  cut -c1-200 "$WORK/simulate.err" | head -30
  exit 1
fi

python3 - "$WORK/simulate.out" "$WORK/apt/status" "$WORK/resolved.txt" "${REFRESH:-0}" "${pins[@]}" <<'PY'
import re, sys

chosen = {}
for line in open(sys.argv[1]):
    m = re.match(r"Inst (\S+) (?:\[\S+\] )?\((\S+) ", line)
    if m:
        chosen[m.group(1)] = m.group(2)

already = 0
installed = {}
for block in open(sys.argv[2]).read().split("\n\n"):
    fields = dict(
        line.split(": ", 1) for line in block.splitlines() if ": " in line and line[0] != " "
    )
    if "install ok installed" in fields.get("Status", ""):
        installed[fields["Package"]] = fields["Version"]
        if fields["Package"] not in chosen:
            already += 1

refresh = sys.argv[4] == "1"
requested = sys.argv[5:]

if refresh:
    resolved = [f"{name}={ver}" for name, ver in sorted(chosen.items())]
    print(
        f"RESULT: resolved {len(chosen)} packages to install/upgrade "
        f"({already} base-image packages kept)"
    )
else:
    all_pkgs = {**installed, **chosen}
    bad = []
    resolved = []
    for pin in requested:
        name, _, version = pin.partition("=")
        short = name.split(":")[0]
        have = all_pkgs.get(name) or all_pkgs.get(short)
        if have is None or (version and have != version):
            bad.append(pin)
            continue
        if name in chosen or short in chosen:
            resolved.append(f"{name}={have}")
    print(
        f"RESULT: lock resolves; {len(chosen)} packages would be installed/upgraded "
        f"({already} base-image packages kept), {len(bad)} pin mismatches, "
        f"{len(resolved)} lock pins"
    )
    for pin in bad[:20]:
        print("  mismatch:", pin)
    if bad:
        sys.exit(1)

with open(sys.argv[3], "w") as fh:
    fh.write("\n".join(resolved) + "\n")
PY
grep -E '^[0-9]+ upgraded' "$WORK/simulate.out" || true

# Collect OSRF sha256 values from the live index (not the Ubuntu snapshot).
python3 - "$WORK" "$LOCK_FILE" "$WORK/resolved.txt" "$WORK/osrf-sha256.txt" "$ARCH" <<'PY'
import gzip, sys
from pathlib import Path

work, old_lock, resolved, dest, target_arch = sys.argv[1:]
candidates = sorted(
    Path(work).joinpath("apt/state/lists").glob(f"*osrfoundation*binary-{target_arch}*Packages*")
)
if not candidates:
    import urllib.request
    url = (
        "https://packages.osrfoundation.org/gazebo/ubuntu-stable/"
        f"dists/noble/main/binary-{target_arch}/Packages.gz"
    )
    payload = gzip.decompress(urllib.request.urlopen(url, timeout=60).read()).decode()
else:
    data = candidates[0].read_bytes()
    payload = gzip.decompress(data).decode() if data[:2] == b"\x1f\x8b" else data.decode()

index = {}
name = version = arch = sha = None
def commit():
    if name and version and sha:
        index[(name, version)] = sha
        if arch:
            index[(f"{name}:{arch}", version)] = sha
for line in payload.splitlines():
    if line.startswith("Package:"):
        commit()
        name, version, arch, sha = line.split(":", 1)[1].strip(), None, None, None
    elif line.startswith("Version:"):
        version = line.split(":", 1)[1].strip()
    elif line.startswith("Architecture:"):
        arch = line.split(":", 1)[1].strip()
    elif line.startswith("SHA256:"):
        sha = line.split(":", 1)[1].strip()
    elif line == "":
        commit()
        name = version = arch = sha = None
commit()

pins = {}
for path in (old_lock, resolved):
    if not Path(path).exists():
        continue
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pkg, rest = line.split("=", 1)
        pins[pkg] = rest.split()[0]

found = {}
missing = []
for pkg, ver in pins.items():
    sha = index.get((pkg, ver)) or index.get((pkg.split(":")[0], ver))
    key_hit = (pkg, ver) in index or (pkg.split(":")[0], ver) in index
    if key_hit:
        if not sha:
            missing.append(f"{pkg}={ver}")
        else:
            found[pkg] = sha
if missing:
    print("missing OSRF sha256 for:", ", ".join(missing[:20]), file=sys.stderr)
    raise SystemExit(1)
print(f"OSRF pins with sha256: {len(found)}")
Path(dest).write_text("".join(f"{n} {s}\n" for n, s in sorted(found.items())))
PY

if [[ -n ${DOWNLOAD:-} ]]; then
  apt-get -d -y --no-install-recommends install "${pins[@]}" 2>&1 | grep -E '^(E:|Err|Fetched)' || true
  echo "downloaded $(find "$WORK/apt/cache/archives" -name '*.deb' | wc -l) .deb files; apt checked each against the signed index"
fi

if [[ -n ${WRITE:-} ]]; then
  python3 - "$ROOT" "$SNAP" "$ubuntu_release" "$dev_image" "$WORK/resolved.txt" "$WORK/osrf-sha256.txt" "$LOCK_REL" "$ARCH" <<'PY'
import pathlib, re, sys
root = pathlib.Path(sys.argv[1])
snap, ubuntu_release, dev_image, resolved, osrf_path, lock_rel, target_arch = sys.argv[2:]
osrf = {}
for line in pathlib.Path(osrf_path).read_text().splitlines():
    name, sha = line.split()
    osrf[name] = sha

lines = {}
for line in pathlib.Path(resolved).read_text().splitlines():
    name, version = line.split("=", 1)
    lines[name] = version

arch_line = f"# Architecture: {target_arch}\n" if target_arch != "amd64" else ""
header = (
    "# SPDX-License-Identifier: Apache-2.0\n"
    f"# Ubuntu snapshot: {snap}\n"
    f"{arch_line}"
    f"# Base image: ubuntu:{ubuntu_release} ({dev_image})\n"
    "# OSRF exception: Gazebo packages from the live OSRF repository resolve by package name because that repository removes old versions. Ubuntu snapshot pins stay exact. A sha256 field marks an OSRF line. https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/issues/103\n"
)
body = []
for name in sorted(lines, key=str.lower):
    version = lines[name]
    sha = osrf.get(name) or osrf.get(name.split(":")[0])
    if sha:
        body.append(f"{name}={version} sha256:{sha}\n")
    else:
        body.append(f"{name}={version}\n")
(root / lock_rel).write_text(header + "".join(body))
print(f"wrote {len(body)} pins to {lock_rel} ({sum(1 for n in lines if osrf.get(n) or osrf.get(n.split(':')[0]))} with OSRF sha256)")

pin = (root / "tools/ubuntu-snapshot.pin").read_text()
pin = re.sub(r"^UBUNTU_SNAPSHOT=.*$", f"UBUNTU_SNAPSHOT={snap}", pin, flags=re.M)
(root / "tools/ubuntu-snapshot.pin").write_text(pin)
PY
fi
