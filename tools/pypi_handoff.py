# SPDX-License-Identifier: Apache-2.0
"""Authenticate the exact producer and immutable Gazebo release for a PyPI handoff."""

import argparse
import json
import os
import re
import subprocess
import time
import tomllib

from prepare_pypi import require_registry

REPO = "Living-Proof-Labs/livingproof-sim-gazebo"
VERIFY = ".github/workflows/verify.yml"
RELEASE = ".github/workflows/release.yml"
RELAY = ".github/workflows/dispatch-pypi.yml"
ID = r"[1-9][0-9]{0,19}"
SHA = r"[0-9a-f]{40}"
TAG = r"v(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)"
STAMP = r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z"
COMMON = re.compile(r"livingproof-common\s*(?:>=|==)\s*(\d+)\.(\d+)\.(\d+)")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def api(path):
    return json.loads(
        subprocess.check_output(
            ["gh", "api", f"repos/{REPO}/{path}"], text=True, timeout=30
        )
    )


def git(*args):
    return subprocess.check_output(["git", *args], text=True, timeout=60).strip()


def rows(data, key):
    result = data[key]
    check(data["total_count"] == len(result), "Incomplete GitHub workflow response")
    return result


def trusted(run, run_id, env, path, event, source=None):
    repo = run.get("head_repository") or {}
    check(
        str(run.get("id")) == run_id
        and run.get("path") == path
        and run.get("event") == event
        and run.get("head_branch") == "main"
        and repo.get("full_name") == REPO
        and str(repo.get("id")) == env["GITHUB_REPOSITORY_ID"]
        and (source is None or run.get("head_sha") == source),
        "Expected the exact original Gazebo main workflow",
    )


def require_verify(env, run_id, attempt, source, request):
    check(
        re.fullmatch(ID, run_id)
        and re.fullmatch(ID, attempt)
        and re.fullmatch(SHA, source),
        "Expected an exact Verify run, attempt and source",
    )
    path = f"actions/runs/{run_id}/attempts/{attempt}"
    run = request(path)
    trusted(run, run_id, env, VERIFY, "push", source)
    check(
        str(run.get("run_attempt")) == attempt
        and run.get("status") == "completed"
        and run.get("conclusion") == "success",
        "The original Gazebo Verify attempt must have completed successfully",
    )
    gate = [
        job
        for job in rows(request(f"{path}/jobs?per_page=100"), "jobs")
        if job.get("name") == "Gazebo verification gate"
    ]
    check(
        len(gate) == 1
        and gate[0].get("status") == "completed"
        and gate[0].get("conclusion") == "success",
        "Expected successful native Gazebo verification",
    )


def eligible(source, command):
    command("merge-base", "--is-ancestor", source, "HEAD")
    project = tomllib.loads(command("show", f"{source}:pyproject.toml"))
    for requirements in (
        project["build-system"]["requires"],
        project["project"]["dependencies"],
    ):
        try:
            require_registry(requirements)
        except ValueError:
            return False
        versions = [
            match.groups() for req in requirements if (match := COMMON.fullmatch(req))
        ]
        if len(versions) != 1 or tuple(map(int, versions[0])) < (1, 0, 51):
            return False
    return True


def release_attempts(env, source, request):
    found = rows(
        request(
            f"actions/workflows/release.yml/runs?head_sha={source}"
            "&event=workflow_run&branch=main&per_page=100"
        ),
        "workflow_runs",
    )
    evidence, waiting, failed = [], not found, False
    for run in found:
        run_id, last_attempt = str(run.get("id")), run.get("run_attempt")
        check(
            re.fullmatch(ID, run_id)
            and type(last_attempt) is int
            and 1 <= last_attempt <= 20,
            "Unexpected Gazebo release run identity",
        )
        trusted(run, run_id, env, RELEASE, "workflow_run", source)
        for number in range(1, last_attempt + 1):
            path = f"actions/runs/{run_id}/attempts/{number}"
            attempt = request(path)
            trusted(attempt, run_id, env, RELEASE, "workflow_run", source)
            check(attempt.get("run_attempt") == number, "Wrong Gazebo release attempt")
            if attempt.get("status") != "completed":
                waiting = True
                continue
            if attempt.get("conclusion") != "success":
                failed = True
                continue
            jobs = rows(request(f"{path}/jobs?per_page=100"), "jobs")
            assemble = [job for job in jobs if job.get("name") == "assemble"]
            check(
                len(assemble) == 1 and assemble[0].get("status") == "completed",
                "Expected one completed Gazebo release assembly job",
            )
            if assemble[0].get("conclusion") == "skipped":
                continue
            start, end = (
                assemble[0].get(k, "") for k in ("started_at", "completed_at")
            )
            check(
                assemble[0].get("conclusion") == "success"
                and re.fullmatch(STAMP, start)
                and re.fullmatch(STAMP, end)
                and start <= end,
                "Missing successful immutable Gazebo release assembly evidence",
            )
            evidence.append((start, end))
    return evidence, waiting, failed


def authenticate_release(env, tag, source, evidence, request, command):
    check(
        re.fullmatch(TAG, tag) and len(tag) <= 64 and tag != "v0.0.0",
        "Expected stable tag",
    )
    check(
        command("rev-parse", "--verify", f"refs/tags/{tag}^{{commit}}") == source,
        "The Gazebo tag does not point to the verified commit",
    )
    release = request(f"releases/tags/{tag}")
    published = release.get("published_at") or ""
    check(
        release.get("tag_name") == tag
        and release.get("immutable") is True
        and release.get("draft") is False
        and release.get("prerelease") is False
        and re.fullmatch(STAMP, published)
        and sum(start <= published <= end for start, end in evidence) == 1,
        "Immutable Gazebo publication does not match a unique successful release attempt",
    )


def discover(env, run_id, attempt, source, request=api, command=git, pause=time.sleep):
    require_verify(env, run_id, attempt, source, request)
    if not eligible(source, command):
        return ""
    # Gazebo releases in a sibling workflow. Wait only in this separate read-only
    # relay; the native Verify and GitHub release runs are not blocked by PyPI.
    for index in range(30):
        evidence, waiting, failed = release_attempts(env, source, request)
        if evidence:
            command("fetch", "--tags", "origin")
            tags = [
                tag
                for tag in command("tag", "--points-at", source).splitlines()
                if re.fullmatch(TAG, tag) and len(tag) <= 64 and tag != "v0.0.0"
            ]
            check(
                len(tags) == 1,
                "Expected one stable Gazebo release tag at the exact source",
            )
            authenticate_release(env, tags[0], source, evidence, request, command)
            return tags[0]
        if not waiting:
            check(not failed, "Gazebo GitHub release workflow failed")
            return ""
        if index < 29:
            pause(30)
    raise ValueError("Timed out waiting for the exact Gazebo GitHub release workflow")


def receive(env, relay_id, tag, source, request=api, command=git):
    check(
        re.fullmatch(ID, relay_id) and re.fullmatch(SHA, source),
        "Invalid Gazebo handoff",
    )
    relay = request(f"actions/runs/{relay_id}")
    trusted(relay, relay_id, env, RELAY, "workflow_run")
    match = re.fullmatch(
        rf"Gazebo PyPI handoff @ {source} \(Verify ({ID}) attempt ({ID})\)",
        relay.get("display_title", ""),
    )
    check(
        match,
        "Gazebo relay title must seal the original Verify run, attempt and source",
    )
    require_verify(env, match[1], match[2], source, request)
    check(
        eligible(source, command),
        "This Gazebo release still uses an ineligible Common source",
    )
    evidence, _, _ = release_attempts(env, source, request)
    authenticate_release(env, tag, source, evidence, request, command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("discover", "receive"))
    args = parser.parse_args()
    env = os.environ
    check(env["GITHUB_REPOSITORY"] == REPO, "Expected the canonical Gazebo repository")
    try:
        if args.operation == "discover":
            tag = discover(
                env, env["VERIFY_ID"], env["VERIFY_ATTEMPT"], env["SOURCE_SHA"]
            )
            if tag:
                with open(env["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
                    output.write(f"tag={tag}\n")
            else:
                print("No eligible registry-backed GitHub release was produced.")
        else:
            receive(env, env["RELAY_ID"], env["RELEASE_TAG"], env["SOURCE_SHA"])
    except (KeyError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error)) from error
