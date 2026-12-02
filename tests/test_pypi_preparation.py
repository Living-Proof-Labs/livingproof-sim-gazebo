# SPDX-License-Identifier: Apache-2.0
"""Exercise the inert receiver and exact distribution staging without dispatching it."""

import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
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


def test_edges_stage_only_original_python_assets(release):
    assets, output, run = release
    result = run()
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in output.iterdir()) == [
        f"{STEM}-py3-none-any.whl",
        f"{STEM}.tar.gz",
    ]
    for path in output.iterdir():
        assert path.read_bytes() == (assets / path.name).read_bytes()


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


def test_receiver_is_inert_and_can_only_accept_verified_protected_main():
    workflow = yaml.safe_load((ROOT / ".github/workflows/publish-pypi.yml").read_text())
    assert set(workflow[True]) == {"workflow_dispatch"}
    assert set(workflow[True]["workflow_dispatch"]["inputs"]) == {
        "release_tag",
        "source_sha",
        "release_run_id",
    }
    assert workflow["permissions"] == {}
    assert set(workflow["jobs"]) == {"prepare"}
    prepare = workflow["jobs"]["prepare"]
    assert prepare["if"].startswith("${{ false &&")
    for predicate in (
        "github.repository == 'Living-Proof-Labs/livingproof-sim-gazebo'",
        "github.ref == 'refs/heads/main'",
        "github.ref_protected",
        "github.actor == 'github-actions[bot]'",
    ):
        assert predicate in prepare["if"]
    assert prepare["permissions"] == {"contents": "read", "actions": "read"}
    assert "environment" not in prepare
    steps = prepare["steps"]
    assert steps[0]["with"] == {"persist-credentials": False, "fetch-depth": 0}
    verify = steps[1]["run"]
    for check in (
        'test "$source_sha" = "$EXPECTED_SHA"',
        'git merge-base --is-ancestor "$source_sha" "$GITHUB_SHA"',
        "--workflow verify.yml --event push",
        '--branch main --commit "$source_sha"',
        "actions/workflows/release.yml",
        'release["head_repository"]["full_name"] != repository',
        'release["workflow_id"] != load("workflow")',
        'job["name"] == "assemble"',
        'run["conclusion"] == "success"',
    ):
        assert check in verify
    assert "tools/prepare_pypi.py" in steps[2]["run"]
    assert not any("upload" in step.get("uses", "") for step in steps)


@pytest.mark.parametrize(
    "bad_field",
    [None, "input_sha", "verify", "release_sha", "workflow", "assemble"],
)
def test_exact_run_guard_executes_before_staging(tmp_path, monkeypatch, bad_field):
    from os import environ

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    git("init", "-q", "-b", "main")
    git("config", "user.name", "Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("commit", "--allow-empty", "-qm", "verified")
    sha = git("rev-parse", "HEAD")
    git("tag", "v1.2.3")
    repo = "Living-Proof-Labs/livingproof-sim-gazebo"
    api = tmp_path / "api"
    api.mkdir()
    routes = {
        "verify": [
            {
                "headSha": sha,
                "conclusion": "failure" if bad_field == "verify" else "success",
            }
        ],
        "release": {
            "head_sha": "a" * 40 if bad_field == "release_sha" else sha,
            "head_branch": "main",
            "head_repository": {"full_name": repo},
            "event": "workflow_run",
            "workflow_id": 44 if bad_field == "workflow" else 42,
        },
        "jobs": {
            "jobs": [
                {
                    "name": "assemble",
                    "conclusion": "skipped" if bad_field == "assemble" else "success",
                }
            ]
        },
    }
    for key, value in routes.items():
        (api / key).write_text(json.dumps(value))
    gh = api / "gh"
    gh.write_text(
        "#!/bin/bash\n"
        'case "$1 $2" in\n'
        "  'run list') cat \"$API/verify\" ;;\n"
        '  "api repos/$GITHUB_REPOSITORY/actions/workflows/release.yml") echo 42 ;;\n'
        '  "api repos/$GITHUB_REPOSITORY/actions/runs/123") cat "$API/release" ;;\n'
        '  "api repos/$GITHUB_REPOSITORY/actions/runs/123/jobs") cat "$API/jobs" ;;\n'
        "  *) exit 2 ;;\n"
        "esac\n"
    )
    gh.chmod(0o700)
    for key, value in {
        "API": str(api),
        "PATH": f"{api}:{environ['PATH']}",
        "GITHUB_REPOSITORY": repo,
        "GITHUB_SHA": sha,
        "GITHUB_ENV": str(tmp_path / "gha-env"),
        "RELEASE_TAG": "v1.2.3",
        "EXPECTED_SHA": "a" * 40 if bad_field == "input_sha" else sha,
        "RELEASE_RUN_ID": "123",
    }.items():
        monkeypatch.setenv(key, value)
    workflow = yaml.safe_load((ROOT / ".github/workflows/publish-pypi.yml").read_text())
    guard = workflow["jobs"]["prepare"]["steps"][1]["run"]
    result = subprocess.run(
        ["bash", "--noprofile", "--norc", "-e", "-o", "pipefail", "-c", guard],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    evidence = tmp_path / "gha-env"
    if bad_field:
        assert result.returncode != 0
        assert not evidence.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert evidence.read_text() == f"SOURCE_SHA={sha}\n"
