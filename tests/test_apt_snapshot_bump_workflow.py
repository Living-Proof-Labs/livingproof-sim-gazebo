# SPDX-License-Identifier: Apache-2.0
"""Apt snapshot bumps are proposed by a scheduled second-writer workflow.

Renovate has no datasource for snapshot.ubuntu.com IDs (the service has no
machine-readable catalog), so a repo-local workflow opens a draft PR. Offline:
the workflow is schedule or workflow_dispatch only, never writes to main, uses
the apt-snapshot/ branch prefix, states that it is the second writer, and
SHA-pins the same checkout action as verify.yml. Weakening any of those fails
this suite.
"""

from __future__ import annotations

import re
from datetime import UTC
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "bump-apt-snapshot.yml"
VERIFY = ROOT / ".github" / "workflows" / "verify.yml"
RENOVATE = ROOT / "renovate.json"

FORBIDDEN_TRIGGERS = (
    "pull_request:",
    "pull_request_target:",
    "workflow_run:",
    "push:",
)
MAIN_WRITES = (
    "git push origin main",
    "git push -u origin main",
    "git push --force",
    "git push -f",
    "git merge --ff-only origin/main",
    "refs/heads/main:",
)


def _code(text: str) -> str:
    return "\n".join(line.split(" #", 1)[0].rstrip() for line in text.splitlines())


def _uses(text: str) -> list[str]:
    return re.findall(r"^\s+-?\s*uses:\s*(\S+)", _code(text), re.MULTILINE)


def _verify_checkout_pin() -> str:
    matches = [
        ref
        for ref in _uses(VERIFY.read_text(encoding="utf-8"))
        if ref.startswith("actions/checkout@")
    ]
    assert matches, "expected actions/checkout in verify.yml"
    sha = matches[0].split("@", 1)[1]
    assert re.fullmatch(r"[0-9a-f]{40}", sha), sha
    return sha


def assert_bump_workflow_is_safe(text: str) -> None:
    code = _code(text) + "\n"
    on = re.search(r"^on:\n((?:[ \t]+.+\n)+)", code, re.MULTILINE)
    assert on is not None, "expected an on: block"
    block = on.group(1)
    cron = r"^  schedule:\n    - cron:\s+'\S+ \S+ \S+ \S+ \S+'\s*$"
    assert re.search(cron, block, re.MULTILINE)
    assert re.search(r"^  workflow_dispatch:\s*$", block, re.MULTILINE)
    for trigger in FORBIDDEN_TRIGGERS:
        assert trigger not in block, trigger

    perms = re.search(r"^permissions:\n((?:[ \t]+.+\n?)+)", code, re.MULTILINE)
    assert perms is not None, "expected top-level permissions"
    allowed = {"contents: write", "pull-requests: write"}
    declared = {line.strip() for line in perms.group(1).splitlines() if line.strip()}
    assert declared <= allowed
    assert "contents: write" in declared
    assert "pull-requests: write" in declared
    assert "write-all" not in code
    assert "id-token: write" not in code

    assert "runs-on: ubuntu-24.04" in code
    assert re.search(
        r"^concurrency:\n"
        r"  group: bump-apt-snapshot-\$\{\{ github\.ref \}\}\n"
        r"  cancel-in-progress: false\s*$",
        code,
        re.MULTILINE,
    )
    assert "github.ref == 'refs/heads/main'" in code or (
        'github.ref == "refs/heads/main"' in code
    )

    uses = _uses(text)
    for ref in uses:
        assert re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", ref), ref
    checkout = _verify_checkout_pin()
    assert f"actions/checkout@{checkout}" in uses

    assert "tools/regenerate-ubuntu-lock.sh" in code
    assert "apt-snapshot/" in code
    assert "--draft" in code or "draft: true" in code
    assert re.search(r"second writer", code, re.IGNORECASE)
    assert "24 hours" in code or "24h" in code or "timedelta(hours=24)" in text

    lowered = code.lower()
    for token in MAIN_WRITES:
        assert token not in lowered and token not in code, token
    # Pushes must target the apt-snapshot/ prefix, never HEAD:main.
    for match in re.findall(r"git push\b[^\n]+", code):
        assert "apt-snapshot/" in match
        assert re.search(r"\bmain\b", match) is None, match
    for match in re.findall(r"gh pr\b[^\n]+", code):
        assert True
        # Creating a PR against main as base is allowed; pushing to main is not.


def test_snapshot_bump_workflow_is_a_scheduled_second_writer():
    assert WORKFLOW.is_file(), "missing .github/workflows/bump-apt-snapshot.yml"
    assert_bump_workflow_is_safe(WORKFLOW.read_text(encoding="utf-8"))


def test_renovate_does_not_claim_a_snapshot_datasource():
    """snapshot.ubuntu.com has no machine-readable ID catalog.

    A custom regex manager without a real datasource would not bump cleanly,
    so bumps are left to the scheduled workflow.
    """
    text = RENOVATE.read_text(encoding="utf-8")
    assert "snapshot.ubuntu.com" not in text
    assert "UBUNTU_SNAPSHOT" not in text
    assert "customDatasources" not in text


@pytest.mark.parametrize(
    "description,mutate",
    [
        (
            "run on pull requests",
            lambda t: t.replace(
                "  workflow_dispatch:\n",
                "  workflow_dispatch:\n  pull_request:\n",
            ),
        ),
        (
            "grant write-all",
            lambda t: (
                t.replace(
                    "  contents: write\n",
                    "  contents: write\n  packages: write-all\n",
                )
                if "contents: write" in t
                else t + "\npermissions:\n  contents: write-all\n"
            ),
        ),
        (
            "push the bump to main",
            lambda t: t + "\n        run: git push origin main\n",
        ),
        (
            "open a ready PR rather than a draft",
            lambda t: t.replace("--draft", "").replace("draft: true", "draft: false"),
        ),
        (
            "drop the second-writer disclosure",
            lambda t: re.sub(r"second writer", "updater", t, flags=re.IGNORECASE),
        ),
        (
            "push to a branch without the apt-snapshot prefix",
            lambda t: t.replace("apt-snapshot/", "deps/"),
        ),
        (
            "unpin checkout from a full commit",
            lambda t: t.replace(
                "actions/checkout@11d5960a326750d5838078e36cf38b85af677262",
                "actions/checkout@v4",
            ),
        ),
        (
            "stop regenerating the lock",
            lambda t: t.replace(
                "tools/regenerate-ubuntu-lock.sh",
                "tools/run-task.sh",
            ),
        ),
        (
            "run on a feature branch",
            lambda t: t.replace("refs/heads/main", "refs/heads/develop"),
        ),
    ],
)
def test_weakening_the_snapshot_bump_workflow_fails(description, mutate):
    text = WORKFLOW.read_text(encoding="utf-8")
    weakened = mutate(text)
    assert weakened != text, description
    with pytest.raises(AssertionError):
        assert_bump_workflow_is_safe(weakened)


def _extract_step_script(text: str, step_name: str) -> str:
    import textwrap

    lines = text.splitlines()
    marker = f"      - name: {step_name}"
    start = lines.index(marker)
    run_idx = None
    for idx in range(start + 1, len(lines)):
        if lines[idx].startswith("      - name:"):
            break
        if lines[idx] == "        run: |":
            run_idx = idx
            break
    assert run_idx is not None, f"expected 'run: |' for step {step_name!r}"
    body = []
    for line in lines[run_idx + 1 :]:
        if line and not line.startswith("          "):
            break
        body.append(line)
    return textwrap.dedent("\n".join(body)) + "\n"


def _write_executable(path: Path, content: str) -> None:
    import os
    import stat

    path.write_text(content, encoding="utf-8")
    path.chmod(os.stat(path).st_mode | stat.S_IXUSR)


@pytest.mark.parametrize(
    "step_name",
    [
        "Regenerate the lock at the latest 24 hours-old midnight snapshot",
        "Open draft pull request or report pushed branch",
    ],
)
def test_bump_workflow_step_scripts_parse_with_bash(step_name):
    import subprocess

    script = _extract_step_script(WORKFLOW.read_text(encoding="utf-8"), step_name)
    result = subprocess.run(
        ["bash", "-n"], input=script, text=True, capture_output=True, check=False
    )
    assert result.returncode == 0, result.stderr


def _run_pr_step(tmp_path: Path, gh_script: str, branch_status: str = "pushed"):
    import os
    import subprocess

    script = _extract_step_script(
        WORKFLOW.read_text(encoding="utf-8"),
        "Open draft pull request or report pushed branch",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _write_executable(bin_dir / "gh", gh_script)
    summary = tmp_path / "summary.md"
    args_log = tmp_path / "gh-args.log"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "GH_ARGS_LOG": str(args_log),
        "GH_TOKEN": "stub-token",
        "GH_HOST": "github.com",
        "GITHUB_SERVER_URL": "https://github.com",
        "GITHUB_REPOSITORY": "Living-Proof-Labs/livingproof-sim-gazebo",
        "GITHUB_RUN_ID": "123456789",
        "GITHUB_STEP_SUMMARY": str(summary),
        "SNAPSHOT_ID": "20270101T000000Z",
        "BRANCH": "apt-snapshot/20270101T000000Z",
        "COMMIT_SHA": "0123456789abcdef0123456789abcdef01234567",
        "BRANCH_STATUS": branch_status,
    }
    result = subprocess.run(
        ["bash", "-c", script], env=env, text=True, capture_output=True, check=False
    )
    summary_text = summary.read_text(encoding="utf-8") if summary.exists() else ""
    calls = (
        args_log.read_text(encoding="utf-8").splitlines() if args_log.exists() else []
    )
    return result, summary_text, calls


def test_pr_step_reports_existing_pr_without_creating(tmp_path):
    result, summary, calls = _run_pr_step(
        tmp_path,
        """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$GH_ARGS_LOG"
if [[ $1 == pr && $2 == view ]]; then
  echo "https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/pull/999"
  exit 0
fi
exit 99
""",
    )
    assert result.returncode == 0, result.stderr
    assert len(calls) == 1 and calls[0].startswith("pr view ")
    assert "already exists" in summary
    assert "/pull/999" in summary


def test_pr_step_opens_draft_pr_when_permitted(tmp_path):
    result, summary, calls = _run_pr_step(
        tmp_path,
        """#!/usr/bin/env bash
printf '%s\\n' "$*" >> "$GH_ARGS_LOG"
if [[ $1 == pr && $2 == view ]]; then
  exit 1
fi
if [[ $1 == pr && $2 == create ]]; then
  echo "https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/pull/1000"
  exit 0
fi
exit 99
""",
    )
    assert result.returncode == 0, result.stderr
    create_calls = [c for c in calls if c.startswith("pr create ")]
    assert len(create_calls) == 1
    assert "--draft" in create_calls[0]
    assert "--base main" in create_calls[0]
    assert "--head apt-snapshot/20270101T000000Z" in create_calls[0]
    assert "draft pull request opened" in summary
    assert "/pull/1000" in summary


@pytest.mark.parametrize(
    "branch_status,expected_heading",
    [
        ("pushed", "### Apt snapshot bump pushed (draft pull request pending)"),
        (
            "existing",
            "### Apt snapshot bump branch already exists (draft pull request pending)",
        ),
    ],
)
def test_pr_step_reports_policy_block_without_failing(
    tmp_path, branch_status, expected_heading
):
    result, summary, _ = _run_pr_step(
        tmp_path,
        """#!/usr/bin/env bash
if [[ $1 == pr && $2 == view ]]; then
  exit 1
fi
echo "pull request create failed: GraphQL: GitHub Actions is not permitted to create or approve pull requests (createPullRequest)" >&2
exit 1
""",
        branch_status=branch_status,
    )
    assert result.returncode == 0, result.stderr
    assert "::warning title=Draft pull request not created::" in result.stdout
    assert expected_heading in summary
    assert "20270101T000000Z" in summary
    assert "apt-snapshot/20270101T000000Z" in summary
    assert "0123456789abcdef0123456789abcdef01234567" in summary
    assert "/pull/new/apt-snapshot/20270101T000000Z" in summary
    assert "No repository permissions were changed." in summary
    assert (
        "gh pr create --repo Living-Proof-Labs/livingproof-sim-gazebo --draft"
        in summary
    )


def test_pr_step_fails_on_unexpected_gh_error(tmp_path):
    result, summary, _ = _run_pr_step(
        tmp_path,
        """#!/usr/bin/env bash
if [[ $1 == pr && $2 == view ]]; then
  exit 1
fi
echo "HTTP 502: Bad Gateway" >&2
exit 7
""",
    )
    assert result.returncode == 7
    assert "HTTP 502: Bad Gateway" in result.stderr
    assert "### Apt snapshot bump failed to open draft pull request" in summary
    assert "HTTP 502: Bad Gateway" in summary


def _run_regenerate_step(tmp_path: Path, mutate_lock: bool, precreate_branch: bool):
    import os
    import subprocess

    remote = tmp_path / "remote.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True)
    subprocess.run(["git", "clone", str(remote), str(work)], check=True)
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "checkout", "-b", "main"], cwd=work, check=True)
    tools = work / "tools"
    tools.mkdir()
    for name in (
        "ubuntu-packages.lock",
        "ubuntu-packages-arm64.lock",
        "ubuntu-snapshot.pin",
    ):
        (tools / name).write_text("initial\n", encoding="utf-8")
    change_cmd = (
        'printf "%s\\n" "$1" > tools/ubuntu-snapshot.pin' if mutate_lock else "true"
    )
    _write_executable(
        tools / "regenerate-ubuntu-lock.sh",
        f"#!/usr/bin/env bash\n{change_cmd}\n",
    )
    subprocess.run(["git", "add", "."], cwd=work, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=work, env=git_env, check=True)
    subprocess.run(["git", "push", "-u", "origin", "main"], cwd=work, check=True)

    from datetime import datetime, timedelta

    snap_id = (
        (datetime.now(UTC) - timedelta(hours=24))
        .replace(hour=0, minute=0, second=0, microsecond=0)
        .strftime("%Y%m%dT%H%M%SZ")
    )
    branch = f"apt-snapshot/{snap_id}"
    pre_sha = None
    if precreate_branch:
        subprocess.run(["git", "checkout", "-b", branch], cwd=work, check=True)
        (tools / "ubuntu-snapshot.pin").write_text("prior-remote\n", encoding="utf-8")
        subprocess.run(
            ["git", "commit", "-am", "prior"], cwd=work, env=git_env, check=True
        )
        pre_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=work, text=True
        ).strip()
        subprocess.run(["git", "push", "origin", branch], cwd=work, check=True)
        subprocess.run(["git", "checkout", "main"], cwd=work, check=True)

    output_file = tmp_path / "github_output.txt"
    summary_file = tmp_path / "github_summary.md"
    script = _extract_step_script(
        WORKFLOW.read_text(encoding="utf-8"),
        "Regenerate the lock at the latest 24 hours-old midnight snapshot",
    )
    result = subprocess.run(
        ["bash", "-c", script],
        cwd=work,
        env={
            **git_env,
            "GITHUB_REF": "refs/heads/main",
            "GITHUB_OUTPUT": str(output_file),
            "GITHUB_STEP_SUMMARY": str(summary_file),
        },
        text=True,
        capture_output=True,
        check=False,
    )
    outputs = dict(
        line.split("=", 1)
        for line in output_file.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    summary = summary_file.read_text(encoding="utf-8") if summary_file.exists() else ""
    remote_sha_proc = subprocess.run(
        ["git", "ls-remote", "--heads", str(remote), f"refs/heads/{branch}"],
        text=True,
        capture_output=True,
        check=False,
    )
    remote_sha = (
        remote_sha_proc.stdout.split()[0] if remote_sha_proc.stdout.strip() else None
    )
    return result, outputs, summary, snap_id, branch, pre_sha, remote_sha


def test_regenerate_step_reports_no_changes(tmp_path):
    result, outputs, summary, snap_id, _, _, remote_sha = _run_regenerate_step(
        tmp_path, mutate_lock=False, precreate_branch=False
    )
    assert result.returncode == 0, result.stderr
    assert outputs == {"changed": "false"}
    assert f"No lock or snapshot changes for `{snap_id}`." in summary
    assert remote_sha is None


def test_regenerate_step_pushes_new_snapshot_branch(tmp_path):
    result, outputs, _, snap_id, branch, _, remote_sha = _run_regenerate_step(
        tmp_path, mutate_lock=True, precreate_branch=False
    )
    assert result.returncode == 0, result.stderr
    assert outputs["changed"] == "true"
    assert outputs["snapshot_id"] == snap_id
    assert outputs["branch"] == branch
    assert outputs["branch_status"] == "pushed"
    assert remote_sha == outputs["commit_sha"]


def test_regenerate_step_keeps_existing_remote_branch_untouched(tmp_path):
    result, outputs, _, snap_id, branch, pre_sha, remote_sha = _run_regenerate_step(
        tmp_path, mutate_lock=True, precreate_branch=True
    )
    assert result.returncode == 0, result.stderr
    assert outputs["changed"] == "true"
    assert outputs["snapshot_id"] == snap_id
    assert outputs["branch"] == branch
    assert outputs["branch_status"] == "existing"
    assert outputs["commit_sha"] == pre_sha
    assert remote_sha == pre_sha
