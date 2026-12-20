# SPDX-License-Identifier: Apache-2.0
"""Exercise the inert receiver and exact distribution staging without dispatching it."""

import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "livingproof-sim-gazebo"
MODULE = "livingproof_sim_gazebo"
STEM = f"{MODULE}-1.2.3"
DIRECT = "livingproof-common @ https://example.invalid/common.whl"
REGISTRY = "livingproof-common>=1.0.51"


@pytest.fixture
def release(tmp_path):
    source = tmp_path / "source"
    source.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=source, text=True).strip()

    git("init", "-q")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("commit", "--allow-empty", "-qm", "verified")
    sha = git("rev-parse", "HEAD")
    git("tag", "v1.2.3")
    files = tmp_path / "input"
    files.mkdir()
    wheel = files / f"{STEM}-py3-none-any.whl"
    sdist = files / f"{STEM}.tar.gz"
    sums = files / "SHA256SUMS"
    launch = [
        sys.executable,
        str(ROOT / "tools/prepare_pypi.py"),
        "--source",
        str(source),
        "--sha",
        sha,
        "--tag",
        "v1.2.3",
        "--release",
        str(tmp_path / "release.json"),
        "--input",
        str(files),
        "--output",
        str(tmp_path / "output"),
    ]

    def prepare(**changes):
        provenance = {
            "identity": {"commit": sha, "state": "clean"},
            "distribution": PACKAGE,
            "package_version": "1.2.3",
        }
        metadata = f"Name: {PACKAGE}\nVersion: 1.2.3\nRequires-Dist: "
        with ZipFile(wheel, "w") as archive:
            archive.writestr(
                f"{STEM}.dist-info/METADATA",
                f"{metadata}{changes.get('wheel_dependency', REGISTRY)}\n",
            )
            archive.writestr(f"{MODULE}/_build_provenance.json", json.dumps(provenance))
        with tarfile.open(sdist, "w:gz") as archive:
            dumped = dict(provenance)
            dumped["identity"] = {
                **provenance["identity"],
                **changes.get("source_identity", {}),
            }
            build = changes.get("build_dependency", REGISTRY)
            for path, body in {
                "PKG-INFO": f"{metadata}{changes.get('source_dependency', REGISTRY)}\n",
                "pyproject.toml": f'[build-system]\nrequires = ["{build}"]\n[project]\nname = "{PACKAGE}"\n',
                f"src/{MODULE}/_build_provenance.json": json.dumps(dumped),
            }.items():
                data = body.encode()
                member = tarfile.TarInfo(f"{STEM}/{path}")
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))

        def sha256(path):
            return hashlib.sha256(path.read_bytes()).hexdigest()

        sums.write_text(
            "".join(f"{sha256(path)}  {path.name}\n" for path in [wheel, sdist])
        )
        if changes.get("bad_manifest"):
            sums.write_text(sums.read_text().replace(sha256(wheel), "0" * 64))
        record = {
            "id": 123,
            "tag_name": "v1.2.3",
            "draft": False,
            "prerelease": False,
            "immutable": True,
            "published_at": "2026-01-01T00:00:00Z",
            "assets": [
                {"name": path.name, "digest": f"sha256:{sha256(path)}"}
                for path in [wheel, sdist, sums]
            ],
            **changes.get("release_fields", {}),
        }
        (tmp_path / "release.json").write_text(json.dumps(record))
        if changes.get("tamper"):
            wheel.write_bytes(b"not the asset verified by GitHub")
        return subprocess.run(launch, capture_output=True, text=True, check=False)

    return files, tmp_path / "output", prepare


def test_edges_stage_only_original_python_assets(release, monkeypatch):
    assets, output, run = release
    runner_output = output.parent / "outputs"
    monkeypatch.setenv("GITHUB_OUTPUT", str(runner_output))
    result = run()
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in output.iterdir()) == [
        f"{STEM}-py3-none-any.whl",
        f"{STEM}.tar.gz",
    ]
    for path in output.iterdir():
        assert path.read_bytes() == (assets / path.name).read_bytes()
        assert (
            f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}"
            in runner_output.read_text()
        )


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"tamper": True}, "GitHub release digest mismatch"),
        ({"bad_manifest": True}, "SHA256SUMS does not match"),
        ({"wheel_dependency": DIRECT}, "refuses direct build or runtime dependencies"),
        ({"source_dependency": DIRECT}, "refuses direct build or runtime dependencies"),
        ({"build_dependency": DIRECT}, "refuses direct build or runtime dependencies"),
        ({"source_identity": {"state": "dirty"}}, "provenance must match"),
        (
            {"release_fields": {"immutable": False}},
            "published immutable stable release",
        ),
    ],
)
def test_preparation_fails_closed(release, changes, error):
    _, output, run = release
    result = run(**changes)
    assert result.returncode != 0
    assert error in result.stderr
    assert not output.exists()


def test_automatic_handoff_is_protected_and_has_isolated_credentials():
    workflow = yaml.safe_load((ROOT / ".github/workflows/publish-pypi.yml").read_text())
    sender = yaml.safe_load((ROOT / ".github/workflows/dispatch-pypi.yml").read_text())
    release = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    assert set(workflow[True]) == {"workflow_dispatch"}
    assert set(workflow[True]["workflow_dispatch"]["inputs"]) == {
        "release_tag",
        "source_sha",
        "release_run_id",
    }
    assert sender[True] == {
        "workflow_run": {
            "workflows": ["Gazebo release"],
            "types": ["completed"],
            "branches": ["main"],
        }
    }
    for label, expected in ((sender, "Release"), (release, "Verify")):
        assert f"({expected} " in label["run-name"]
        assert "workflow_run.run_attempt" in label["run-name"]
        assert "workflow_run.head_sha" in label["run-name"]
    condition = sender["jobs"]["identify"]["if"]
    assert (
        "github.event.workflow_run.path == '.github/workflows/release.yml'" in condition
    )
    assert "github.event.workflow_run.event == 'workflow_run'" in condition
    assert "github.event.workflow_run.conclusion == 'failure'" in condition
    assert "github.event.workflow_run.conclusion == 'success'" in condition
    assert (
        "github.event.workflow_run.head_repository.id == github.event.repository.id"
        in condition
    )
    assert sender["jobs"]["identify"]["permissions"] == {
        "actions": "read",
        "contents": "read",
    }
    dispatch = sender["jobs"]["dispatch"]
    assert dispatch["permissions"] == {"actions": "write", "contents": "read"}
    (dispatch_step,) = dispatch["steps"]
    assert set(dispatch_step) == {"uses", "with"}
    dispatch_pin = re.fullmatch(
        r"Living-Proof-Labs/pypi-action/\.github/actions/dispatch-pypi@([0-9a-f]{40})",
        dispatch_step["uses"],
    )
    assert dispatch_pin
    assert dispatch_step["with"] == {
        "source-event": "split-release",
        "tag": "${{ needs.identify.outputs.tag }}",
        "source-sha": "${{ github.event.workflow_run.head_sha }}",
    }
    assert workflow["permissions"] == {}
    prepare, publish = (workflow["jobs"][j] for j in ("prepare", "publish"))
    for job in (prepare, publish):
        for predicate in (
            "github.repository == 'Living-Proof-Labs/livingproof-sim-gazebo'",
            "github.ref == 'refs/heads/main'",
            "github.ref_protected",
            "github.actor == 'github-actions[bot]'",
        ):
            assert predicate in job["if"]
    assert prepare["permissions"] == {"contents": "read", "actions": "read"}
    assert "environment" not in prepare
    assert prepare["steps"][1]["run"] == "python3 tools/pypi_handoff.py receive"
    assert prepare["steps"][-1]["with"]["retention-days"] == 30
    assert any(
        "twine==7.0.0 --with packaging==26.2" in step.get("run", "")
        for step in prepare["steps"]
    )
    assert publish["needs"] == "prepare"
    assert publish["environment"] == "pypi"
    assert publish["permissions"] == {"id-token": "write"}
    assert (
        publish["steps"][0]["with"]["artifact-ids"]
        == "${{ needs.prepare.outputs.artifact-id }}"
    )
    assert publish["steps"][0]["with"]["path"] == "pypi-dist/"
    verify_pin = re.fullmatch(
        r"Living-Proof-Labs/pypi-action/\.github/actions/verify-pypi@([0-9a-f]{40})",
        publish["steps"][1]["uses"],
    )
    assert verify_pin
    assert verify_pin.group(1) == dispatch_pin.group(1)
    assert (
        publish["steps"][1]["with"]["checksums"]
        == "${{ needs.prepare.outputs.checksums }}"
    )
    assert publish["steps"][2] == {
        "uses": (
            "pypa/gh-action-pypi-publish@7245906fb61fa33a13554f9d5fb856fe61758086"
        ),
        "with": {"packages-dir": "pypi-dist/"},
    }
    assert len(publish["steps"]) == 3
