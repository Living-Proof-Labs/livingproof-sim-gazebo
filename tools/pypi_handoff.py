# SPDX-License-Identifier: Apache-2.0
"""Authenticate the exact producer and immutable Gazebo release for a PyPI handoff."""

import argparse
import json
import os
import re
import subprocess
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


def release_evidence(env, run_id, attempt, source, request):
    check(
        re.fullmatch(ID, run_id)
        and re.fullmatch(ID, attempt)
        and re.fullmatch(SHA, source),
        "Expected an exact Release run, attempt and source",
    )
    path = f"actions/runs/{run_id}/attempts/{attempt}"
    run = request(path)
    trusted(run, run_id, env, RELEASE, "workflow_run", source)
    check(
        str(run.get("run_attempt")) == attempt
        and run.get("status") == "completed"
        and run.get("conclusion") in {"success", "failure"},
        "Expected the exact terminal Gazebo Release attempt",
    )
    verify = re.fullmatch(
        rf"Gazebo release @ {source} \(Verify ({ID}) attempt ({ID})\)",
        run.get("display_title", ""),
    )
    check(verify, "Gazebo Release title must seal its Verify run, attempt and source")
    require_verify(env, verify[1], verify[2], source, request)
    jobs = rows(request(f"{path}/jobs?per_page=100"), "jobs")
    assemble = [job for job in jobs if job.get("name") == "assemble"]
    check(
        len(assemble) == 1 and assemble[0].get("status") == "completed",
        "Expected one completed Gazebo release assembly job",
    )
    if assemble[0].get("conclusion") == "skipped":
        return None
    start, end = (assemble[0].get(k, "") for k in ("started_at", "completed_at"))
    check(
        assemble[0].get("conclusion") == "success"
        and re.fullmatch(STAMP, start)
        and re.fullmatch(STAMP, end)
        and start <= end,
        "Missing successful immutable Gazebo release assembly evidence",
    )
    return start, end


def authenticate_release(tag, source, evidence, request, command):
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
        and evidence is not None
        and evidence[0] <= published <= evidence[1],
        "Immutable Gazebo publication does not match the sealed successful Release attempt",
    )


def discover(env, run_id, attempt, source, request=api, command=git):
    check(re.fullmatch(SHA, source), "Expected an exact Release source")
    if not eligible(source, command):
        return ""
    evidence = release_evidence(env, run_id, attempt, source, request)
    if evidence is None:
        return ""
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
    authenticate_release(tags[0], source, evidence, request, command)
    return tags[0]


def receive(env, relay_id, tag, source, request=api, command=git):
    check(
        re.fullmatch(ID, relay_id) and re.fullmatch(SHA, source),
        "Invalid Gazebo handoff",
    )
    relay = request(f"actions/runs/{relay_id}")
    trusted(relay, relay_id, env, RELAY, "workflow_run")
    match = re.fullmatch(
        rf"Gazebo PyPI handoff @ {source} \(Release ({ID}) attempt ({ID})\)",
        relay.get("display_title", ""),
    )
    check(
        match,
        "Gazebo relay title must seal the original Release run, attempt and source",
    )
    check(
        eligible(source, command),
        "This Gazebo release still uses an ineligible Common source",
    )
    evidence = release_evidence(env, match[1], match[2], source, request)
    authenticate_release(tag, source, evidence, request, command)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("discover", "receive"))
    args = parser.parse_args()
    env = os.environ
    check(env["GITHUB_REPOSITORY"] == REPO, "Expected the canonical Gazebo repository")
    try:
        if args.operation == "discover":
            tag = discover(
                env, env["RELEASE_ID"], env["RELEASE_ATTEMPT"], env["SOURCE_SHA"]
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
