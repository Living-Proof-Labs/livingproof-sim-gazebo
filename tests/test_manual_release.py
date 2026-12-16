# SPDX-License-Identifier: Apache-2.0
"""Release manual acceptance executes against disposable real Git repositories."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "manual_release", ROOT / "tools/manual_release.py"
)
manual = importlib.util.module_from_spec(spec)
spec.loader.exec_module(manual)


@pytest.fixture
def released(tmp_path, monkeypatch):
    monkeypatch.setattr(manual, "ROOT", tmp_path)

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(tmp_path), *args], text=True
        ).strip()

    git("init", "-q")
    git("config", "user.name", "Local test")
    git("config", "user.email", "test@example.invalid")
    (tmp_path / ".gitignore").write_text("artifacts/\n")
    git("add", ".")
    git("commit", "-qm", "test: source")
    sha = git("rev-parse", "HEAD")
    git("tag", "-a", "v1.2.3", "-m", "release")
    release = {
        "id": 123,
        "tag_name": "v1.2.3",
        "draft": False,
        "prerelease": False,
        "immutable": True,
        "published_at": "2026-11-22T00:00:00Z",
    }
    return tmp_path, git, release, sha


def test_release_and_delivery_retry_do_not_change_tags(released):
    _, git, release, sha = released
    before = git("show-ref", "--tags")
    for _ in range(2):
        identity = manual.validate(release, "v1.2.3", "1.2.3", sha)
        assert identity["channel"] == "stable"
    assert git("show-ref", "--tags") == before


@pytest.mark.parametrize(
    "field,value",
    [
        ("draft", True),
        ("prerelease", True),
        ("immutable", False),
        ("immutable", None),
        ("published_at", ""),
        ("id", None),
        ("tag_name", "v1.2.4"),
    ],
)
def test_unpublished_mutable_or_mismatched_release_fails(released, field, value):
    _, _, release, sha = released
    release[field] = value
    with pytest.raises(ValueError):
        manual.validate(release, "v1.2.3", "1.2.3", sha)


def test_missing_release_version_tag_and_wrong_source_fail(released):
    root, git, release, sha = released
    for payload, tag, version, source in [
        ({}, "v1.2.3", "1.2.3", sha),
        (release, "v1.2.3", "1.2.4", sha),
        (release, "v1.2.3", "1.2.3", "a" * 40),
        ({**release, "tag_name": "v1.2.4"}, "v1.2.4", "1.2.4", sha),
    ]:
        with pytest.raises((ValueError, subprocess.CalledProcessError)):
            manual.validate(payload, tag, version, source)
    (root / "untracked").write_text("dirty")
    with pytest.raises(ValueError, match="clean"):
        manual.validate(release, "v1.2.3", "1.2.3", sha)
    git("add", ".")
    git("commit", "-qm", "test: newer source")
    with pytest.raises(ValueError, match="must match"):
        manual.validate(release, "v1.2.3", "1.2.3", git("rev-parse", "HEAD"))


def test_acceptance_rejects_preview_wrong_identity_and_changed_bytes(released):
    root, _, release, sha = released
    site = root / "artifacts/manual"
    (site / "version").mkdir(parents=True)
    (site / "index.html").write_text("manual")
    (site / "version.html").write_text("v1.2.3")
    identity = {
        **manual.validate(release, "v1.2.3", "1.2.3", sha),
        "commit": sha,
        "dirty": False,
    }

    def record(value):
        (site / "build.json").write_text(json.dumps(value))
        (root / "artifacts/manual-sha256.json").write_text(
            json.dumps(manual.hashes(site))
        )

    record(identity)
    manual.accept(release, "v1.2.3", "1.2.3", sha)
    manual.accept(release, "v1.2.3", "1.2.3", sha)
    for mutation in [
        {"channel": "development"},
        {"version": "1.2.4"},
        {"commit": "b" * 40},
        {"dirty": True},
    ]:
        record({**identity, **mutation})
        with pytest.raises(ValueError):
            manual.accept(release, "v1.2.3", "1.2.3", sha)
    record(identity)
    (site / "index.html").write_text("changed after checks")
    with pytest.raises(ValueError, match="bytes changed"):
        manual.accept(release, "v1.2.3", "1.2.3", sha)


def test_workflow_keeps_preview_native_tests_and_package_publication_separate():
    release = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    verify = yaml.safe_load((ROOT / ".github/workflows/verify.yml").read_text())
    build = release["jobs"]["build-manual"]
    assert build["needs"] == ["release", "assemble"]
    assert (
        build["if"]
        == "needs.release.outputs.draft-created == 'true' && needs.assemble.result == 'success'"
    )
    assert build["permissions"] == {"contents": "read"}
    commands = "\n".join(s.get("run", "") for s in build["steps"])
    assert (
        commands.index("manual_release.py validate")
        < commands.index("task docs -- --release")
        < commands.index("manual_release.py accept")
    )
    assert "/releases/tags/$RELEASE_TAG" in commands
    deploy = release["jobs"]["deploy-docs"]
    assert deploy["needs"] == ["release", "build-manual"]
    assert not any("checkout@" in s.get("uses", "") for s in deploy["steps"])
    upload = next(s for s in build["steps"] if s.get("id") == "pages")
    assert upload["with"]["name"] == "${{ steps.pages-name.outputs.name }}"
    assert deploy["steps"][-1]["uses"].startswith("actions/deploy-pages@")
    assert build["outputs"]["artifact-id"] == "${{ steps.pages.outputs.artifact-id }}"
    preview = verify["jobs"]["verify"]
    for task in ["setup", "verify", "docs", "package", "smoke"]:
        assert any(s.get("run") == f"task {task}" for s in preview["steps"])
    assert "pages: write" not in (ROOT / ".github/workflows/verify.yml").read_text()
    assert all(
        "task docs" not in s.get("run", "")
        for s in release["jobs"]["assemble"]["steps"]
    )

    upload_preview = next(
        s for s in preview["steps"] if s.get("name") == "Upload PR preview artifact"
    )
    assert upload_preview["if"] == "github.event_name == 'pull_request'"
    assert upload_preview["with"]["name"] == "pr-preview-site"
    assert upload_preview["with"]["path"] == "${{ runner.temp }}/pr-preview.tar"
    pack_preview = next(
        s for s in preview["steps"] if s.get("name") == "Package PR preview artifact"
    )
    assert "tar -C artifacts/manual -cf" in pack_preview["run"]
    assert "pr-preview.tar" in pack_preview["run"]

    assert upload["with"]["retention-days"] == 90
    deploy_assemble = next(
        s for s in deploy["steps"] if s.get("name") == "Assemble open PR previews"
    )
    assert (
        deploy_assemble["uses"]
        == "Living-Proof-Labs/living-proof-labs.github.io/.github/actions/publish-pr-previews@e242d29088af7929955361d6ac57ba33aa2de589"
    )
    assert deploy_assemble["with"]["preview-workflow"] == "verify.yml"


def test_manual_previews_rebuilds_verified_release_tag_with_v2_4_1():
    text = (ROOT / ".github/workflows/manual-previews.yml").read_text()
    assert "# v2.4.1" in text
    previews = yaml.safe_load(text)
    assert set(previews[True]["workflow_run"]["workflows"]) == {
        "Gazebo verification",
        "Repository manual",
    }
    job = previews["jobs"]["publish-previews"]
    steps = job["steps"]
    resolve = next(s for s in steps if s.get("id") == "release")
    assert (
        resolve["uses"]
        == "Living-Proof-Labs/living-proof-labs.github.io/.github/actions/resolve-latest-release@e242d29088af7929955361d6ac57ba33aa2de589"
    )
    checkout = next(s for s in steps if "checkout@" in s.get("uses", ""))
    assert checkout["with"]["ref"] == "refs/tags/${{ steps.release.outputs.tag }}"
    assert checkout["if"] == "steps.release.outputs.has-release == 'true'"
    commands = "\n".join(s.get("run", "") for s in steps)
    assert 'test "$(git rev-parse HEAD)" = "$RELEASE_COMMIT"' in commands
    assert 'git rev-parse "refs/tags/${RELEASE_TAG}^{commit}"' in commands
    assert "manual_release.py validate" in commands
    assert "tools/build_manual.py --release artifacts/manual-release.json" in commands
    assert "manual_release.py accept" in commands

    assemble = next(s for s in steps if s.get("id") == "assemble")
    assert (
        assemble["uses"]
        == "Living-Proof-Labs/living-proof-labs.github.io/.github/actions/publish-pr-previews@e242d29088af7929955361d6ac57ba33aa2de589"
    )
    assert assemble["with"] == {
        "main-dir": "artifacts/manual",
        "preview-workflow": "verify.yml",
        "output-dir": "${{ runner.temp }}/combined-site",
    }
    deploy = next(s for s in steps if s.get("id") == "deployment")
    assert deploy["if"] == "steps.assemble.outputs.published == 'true'"


def test_build_manual_emits_release_and_development_editions(released, tmp_path):
    root, _git, release, _sha = released
    for name in ("docs", "tools"):
        (root / name).mkdir(exist_ok=True)
    for rel in ("tools/manual_release.py", "tools/build_manual.py"):
        (root / rel).write_text((ROOT / rel).read_text())
    (root / "docs/index.md").write_text("# Docs\n")
    (root / "docs/verification.md").write_text("# Scope\n")
    (root / "docs/contribute.md").write_text("# Contribute\n")
    (root / "artifacts").mkdir(exist_ok=True)
    (root / "artifacts/docs-brand.css").write_text("body{}\n")
    (root / "artifacts/release.json").write_text(json.dumps(release))
    fake_bin = tmp_path / "artifacts/bin"
    fake_bin.mkdir(parents=True)
    zensical = fake_bin / "zensical"
    zensical.write_text(
        "#!/usr/bin/env python3\n"
        "from pathlib import Path\n"
        "import shutil\n"
        "src = Path('artifacts/docs-source')\n"
        "dst = Path('artifacts/manual')\n"
        "shutil.rmtree(dst, ignore_errors=True)\n"
        "(dst / 'assets').mkdir(parents=True)\n"
        "(dst / 'assets/brand.css').write_text('body{}\\n')\n"
        "(dst / 'index.html').write_text('<link href=\"assets/brand.css\">')\n"
        "(dst / 'version.html').write_text('<link href=\"assets/brand.css\">')\n"
        "(dst / 'build.json').write_text((src / 'build.json').read_text())\n"
    )
    zensical.chmod(0o755)
    subprocess.run(["git", "-C", str(root), "add", "docs", "tools"], check=True)
    subprocess.run(
        ["git", "-C", str(root), "commit", "-qm", "test: add docs and tools"],
        check=True,
    )
    release_sha = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    subprocess.run(
        ["git", "-C", str(root), "tag", "-f", "-a", "v1.2.3", "-m", "release"],
        check=True,
    )
    env = {
        **__import__("os").environ,
        "PATH": f"{fake_bin}:{__import__('os').environ['PATH']}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    subprocess.run(
        ["python3", "tools/build_manual.py"],
        cwd=root,
        env=env,
        check=True,
    )
    dev_build = json.loads((root / "artifacts/manual/build.json").read_text())
    assert dev_build["edition"] == "development"
    assert dev_build["channel"] == "development"
    subprocess.run(
        [
            "python3",
            "tools/build_manual.py",
            "--release",
            "artifacts/release.json",
        ],
        cwd=root,
        env=env,
        check=True,
    )
    rel_build = json.loads((root / "artifacts/manual/build.json").read_text())
    assert rel_build["edition"] == "release"
    assert rel_build["source_commit"] == release_sha
    assert rel_build["channel"] == "stable"
    assert rel_build["tag"] == "v1.2.3"
