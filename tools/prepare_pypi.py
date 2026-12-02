# SPDX-License-Identifier: Apache-2.0
"""Validate the original wheel/source bytes without building or publishing them."""

import argparse
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tarfile
import tomllib
from zipfile import ZipFile

from manual_release import validate

PROJECT = "livingproof-sim-gazebo"
DIST = PROJECT.replace("-", "_")
PROVENANCE = "_build_provenance.json"


def require_registry(requirements):
    for requirement in requirements:
        # In core metadata a direct reference follows the package name and @.
        # Restrict this check to the requirement, before any environment marker.
        if "@" in requirement.partition(";")[0] or "://" in requirement:
            raise ValueError(
                "PyPI preparation refuses direct build or runtime dependencies"
            )


def check_metadata(body, version):
    metadata = BytesParser().parsebytes(body)
    if metadata.get_all("Name") != [PROJECT] or metadata.get_all("Version") != [
        version
    ]:
        raise ValueError("Distribution identity does not match the release")
    require_registry(metadata.get_all("Requires-Dist", []))


def tar_read(archive, name):
    (member,) = (entry for entry in archive.getmembers() if entry.name == name)
    if not member.isfile():
        raise ValueError(f"Expected regular source archive member: {name}")
    with archive.extractfile(member) as stream:
        return stream.read()


def digest(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Expected regular release asset: {path.name}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(release, tag, sha, source, input_dir, output):
    version = tag.removeprefix("v")
    validate(release, tag, version, sha, source=source)
    stem = f"{DIST}-{version}"
    wheel = input_dir / f"{stem}-py3-none-any.whl"
    sdist = input_dir / f"{stem}.tar.gz"
    manifest = input_dir / "SHA256SUMS"
    artifacts = (wheel, sdist, manifest)
    for path in artifacts:
        (asset,) = (entry for entry in release["assets"] if entry["name"] == path.name)
        if asset["digest"] != f"sha256:{digest(path)}":
            raise ValueError(f"GitHub release digest mismatch: {path.name}")
    expected_manifest = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (\S+)", line)
        if not match or match[2] in expected_manifest:
            raise ValueError("Invalid or duplicate checksum manifest entry")
        expected_manifest[match[2]] = match[1]
    if expected_manifest != {path.name: digest(path) for path in (wheel, sdist)}:
        raise ValueError("SHA256SUMS does not match the Python release assets")

    with ZipFile(wheel) as archive:
        metadata = f"{stem}.dist-info/METADATA"
        (member,) = (
            entry
            for entry in archive.infolist()
            if entry.filename.endswith("/METADATA")
        )
        if member.filename != metadata:
            raise ValueError("Unexpected wheel metadata path")
        check_metadata(archive.read(member), version)
        provenance = json.loads(archive.read(f"{DIST}/{PROVENANCE}"))

    with tarfile.open(sdist) as archive:
        check_metadata(tar_read(archive, f"{stem}/PKG-INFO"), version)
        build = tomllib.loads(tar_read(archive, f"{stem}/pyproject.toml").decode())
        require_registry(build["build-system"]["requires"])
        require_registry(build["project"].get("dependencies", []))
        source_provenance = json.loads(
            tar_read(archive, f"{stem}/src/{DIST}/{PROVENANCE}")
        )
    identity = provenance["identity"]
    if (
        provenance != source_provenance
        or provenance["distribution"] != PROJECT
        or provenance["package_version"] != version
        or identity["state"] != "clean"
        or identity["commit"] != sha
    ):
        raise ValueError(
            "Release package provenance must match in both archives and name the verified source"
        )

    output.mkdir()
    for path in (wheel, sdist):
        shutil.copyfile(path, output / path.name)
    return [f"{digest(path)}  {path.name}" for path in (wheel, sdist)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--sha", required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    checksums = prepare(
        json.loads(args.release.read_text()),
        args.tag,
        args.sha,
        args.source,
        args.input,
        args.output,
    )
    if github_output := os.environ.get("GITHUB_OUTPUT"):
        with Path(github_output).open("a", encoding="utf-8") as outputs:
            print(
                "checksums<<GAZEBO_CHECKSUMS",
                *checksums,
                "GAZEBO_CHECKSUMS",
                sep="\n",
                file=outputs,
            )


if __name__ == "__main__":
    main()
