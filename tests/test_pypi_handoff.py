# SPDX-License-Identifier: Apache-2.0
"""Mock the Gazebo Verify → GitHub release → PyPI handoff without a live dispatch."""

from importlib import import_module
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHA = "a" * 40
TAG = "v1.2.3"
REPO = "Living-Proof-Labs/livingproof-sim-gazebo"
ENV = {"GITHUB_REPOSITORY_ID": "1436676759"}
VERIFY = "actions/runs/123/attempts/1"
RELEASE = "actions/runs/456/attempts/1"
RELAY = "actions/runs/789"
JOBS = "/jobs?per_page=100"


class Proof:
    def __init__(self, handoff):
        self.handoff = handoff
        self.calls = []

        def run(run_id, path, event):
            return {
                "id": run_id,
                "path": path,
                "event": event,
                "head_sha": SHA,
                "head_branch": "main",
                "head_repository": {"id": 1436676759, "full_name": REPO},
                "status": "completed",
                "conclusion": "success",
                "run_attempt": 1,
            }

        verify = run(123, handoff.VERIFY, "push")
        release = run(456, handoff.RELEASE, "workflow_run")
        relay = run(789, handoff.RELAY, "workflow_run")
        release["display_title"] = f"Gazebo release @ {SHA} (Verify 123 attempt 1)"
        relay["display_title"] = f"Gazebo PyPI handoff @ {SHA} (Release 456 attempt 1)"
        verified_job = {
            "name": "Gazebo verification gate",
            "status": "completed",
            "conclusion": "success",
        }
        publish_job = {
            "name": "assemble",
            "status": "completed",
            "conclusion": "success",
            "started_at": "2026-12-02T00:01:00Z",
            "completed_at": "2026-12-02T00:02:00Z",
        }
        self.routes = {
            VERIFY: verify,
            f"{VERIFY}{JOBS}": {"total_count": 1, "jobs": [verified_job]},
            RELEASE: release,
            f"{RELEASE}{JOBS}": {"total_count": 1, "jobs": [publish_job]},
            RELAY: relay,
            f"releases/tags/{TAG}": {
                "tag_name": TAG,
                "immutable": True,
                "draft": False,
                "prerelease": False,
                "published_at": "2026-12-02T00:01:30Z",
            },
        }
        self.requirement = "livingproof-common>=1.0.51"

    def api(self, path):
        self.calls.append(path)
        return self.routes[path]

    def git(self, *args):
        if args == ("merge-base", "--is-ancestor", SHA, "HEAD"):
            return ""
        if args == ("show", f"{SHA}:pyproject.toml"):
            return (
                f'[build-system]\nrequires = ["{self.requirement}"]\n'
                f'[project]\ndependencies = ["{self.requirement}"]\n'
            )
        if args == ("fetch", "--tags", "origin"):
            return ""
        if args == ("tag", "--points-at", SHA):
            return TAG
        assert args == ("rev-parse", "--verify", f"refs/tags/{TAG}^{{commit}}")
        return SHA

    def discover(self):
        return self.handoff.discover(ENV, "456", "1", SHA, self.api, self.git)

    def receive(self):
        self.handoff.receive(ENV, "789", TAG, SHA, self.api, self.git)


@pytest.fixture
def proof(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    return Proof(import_module("pypi_handoff"))


def test_valid_terminal_source_and_release(proof):
    assert proof.discover() == TAG
    proof.receive()
    assert f"{VERIFY}{JOBS}" in proof.calls
    assert f"{RELEASE}{JOBS}" in proof.calls
    assert all("filter=latest" not in path for path in proof.calls)


@pytest.mark.parametrize(
    "requirement",
    [
        "livingproof-common @ https://example.invalid/common.whl",
        "livingproof-common==1.0.0",
    ],
)
def test_sender_does_not_dispatch_ineligible_common(proof, requirement):
    proof.requirement = requirement
    assert proof.discover() == ""
    assert not proof.calls
    with pytest.raises(ValueError, match="ineligible Common"):
        proof.receive()


@pytest.mark.parametrize(
    "route,fields,error",
    [
        (VERIFY, {"run_attempt": 2}, "original Gazebo Verify attempt"),
        (VERIFY, {"conclusion": "failure"}, "original Gazebo Verify attempt"),
        (VERIFY, {"head_sha": "b" * 40}, "exact original Gazebo"),
        (
            RELAY,
            {"display_title": f"Gazebo PyPI handoff @ {SHA} (Release 456)"},
            "relay title",
        ),
        (RELEASE, {"status": "in_progress"}, "exact terminal Gazebo Release"),
        (RELEASE, {"conclusion": "cancelled"}, "exact terminal Gazebo Release"),
        (RELEASE, {"run_attempt": 2}, "exact terminal Gazebo Release"),
        (
            RELEASE,
            {"display_title": "unsealed historical release"},
            "Release title must seal",
        ),
        (RELEASE, {"path": ".github/workflows/other.yml"}, "exact original Gazebo"),
        (RELEASE, {"head_sha": "b" * 40}, "exact original Gazebo"),
        (
            f"releases/tags/{TAG}",
            {"published_at": "2026-12-02T00:02:30Z"},
            "sealed successful Release",
        ),
        (f"releases/tags/{TAG}", {"immutable": False}, "sealed successful Release"),
    ],
)
def test_receiver_refuses_wrong_or_unfinished_proof(proof, route, fields, error):
    proof.routes[route].update(fields)
    with pytest.raises(ValueError, match=error):
        proof.receive()


def test_optional_manual_failure_does_not_block_assembled_immutable_release(proof):
    proof.routes[RELEASE]["conclusion"] = "failure"
    assert proof.discover() == TAG
    proof.receive()


def test_failed_assembly_does_not_allow_otherwise_terminal_release(proof):
    proof.routes[RELEASE]["conclusion"] = "failure"
    proof.routes[f"{RELEASE}{JOBS}"]["jobs"][0]["conclusion"] = "failure"
    with pytest.raises(
        ValueError, match="successful immutable Gazebo release assembly"
    ):
        proof.discover()
    with pytest.raises(
        ValueError, match="successful immutable Gazebo release assembly"
    ):
        proof.receive()


def test_no_release_is_a_clean_noop(proof):
    proof.routes[f"{RELEASE}{JOBS}"]["jobs"][0]["conclusion"] = "skipped"
    assert proof.discover() == ""
    with pytest.raises(ValueError, match="sealed successful Release"):
        proof.receive()


def test_retry_uses_original_verify_and_immutable_release_despite_later_failure(proof):
    later = {**proof.routes[RELEASE], "run_attempt": 2, "conclusion": "failure"}
    proof.routes["actions/runs/456"] = later
    proof.routes["actions/runs/456/attempts/2"] = later
    proof.routes["actions/runs/123"] = {**proof.routes[VERIFY], "conclusion": "failure"}
    proof.receive()
    assert "actions/runs/123" not in proof.calls


def test_later_verify_success_cannot_rescue_the_sealed_failure(proof):
    proof.routes["actions/runs/123"] = {**proof.routes[VERIFY], "run_attempt": 2}
    proof.routes[VERIFY]["conclusion"] = "failure"
    with pytest.raises(ValueError, match="original Gazebo Verify attempt"):
        proof.receive()
    assert "actions/runs/123" not in proof.calls


def test_later_release_success_cannot_rescue_the_sealed_attempt(proof):
    proof.routes["actions/runs/456"] = {**proof.routes[RELEASE], "run_attempt": 2}
    proof.routes[RELEASE]["conclusion"] = "failure"
    proof.routes[f"{RELEASE}{JOBS}"]["jobs"][0]["conclusion"] = "failure"
    with pytest.raises(
        ValueError, match="successful immutable Gazebo release assembly"
    ):
        proof.receive()
    assert "actions/runs/456" not in proof.calls
