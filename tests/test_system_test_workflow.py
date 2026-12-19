# SPDX-License-Identifier: Apache-2.0
"""Guards for the Gazebo system-test report workflow and configuration."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "system-test.yml"
CONFIG_PATH = ROOT / "system-test" / "config.json"
IMAGE_REF_RE = re.compile(
    r"^ghcr\.io/living-proof-labs/livingproof-gazebo:\d+\.\d+\.\d+@sha256:[0-9a-f]{64}$"
)
USES_RE = re.compile(
    r"uses:\s+(?P<action>[^\s@]+)@(?P<sha>[0-9a-f]{40})\s+#\s+(?P<tag>v\d+\.\d+\.\d+)"
)


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def test_system_test_config_requests_hallway_open_0_2_0():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert config["format"] == "livingproof-verifier-config/2.0.0"
    assert config["trial"]["world"] == {"id": "hallway-open", "version": "0.2.0"}
    assert config["evaluators"]


def test_workflow_allows_choosing_digest_pinned_gazebo_image():
    workflow = _workflow()
    events = workflow["on"] if "on" in workflow else workflow[True]
    dispatch_input = events["workflow_dispatch"]["inputs"]["image-ref"]
    assert dispatch_input["required"] is False
    assert dispatch_input["type"] == "string"
    default_image = workflow["env"]["DEFAULT_IMAGE_REF"]
    assert IMAGE_REF_RE.fullmatch(default_image), default_image


def test_workflow_pins_every_action_and_keeps_least_privilege():
    text = WORKFLOW_PATH.read_text(encoding="utf-8")
    all_uses = re.findall(r"^\s*(?:-\s+)?uses:\s+(\S+)", text, re.MULTILINE)
    pinned = list(USES_RE.finditer(text))
    assert all_uses and len(pinned) == len(all_uses)
    workflow = _workflow()
    assert workflow["permissions"] == {"contents": "read", "actions": "read"}
    job = workflow["jobs"]["system-test"]
    assert job["permissions"] == {"contents": "read", "actions": "read"}


def test_workflow_overlays_without_pythonpath_and_runs_gazebo_without_robot():
    steps = _workflow()["jobs"]["system-test"]["steps"]
    by_name = {step.get("name"): step for step in steps}

    overlay = by_name["Overlay the Gazebo simulator wheel onto the image"]
    assert overlay["with"]["step"] == "prepare-image"
    assert "env" not in overlay["with"]
    assert "include-system-site-packages = true" in overlay["with"]["post-install"]
    assert "google.protobuf" in overlay["with"]["post-install"]

    verify = by_name["Run verify-action with the gazebo simulator"]
    assert verify["continue-on-error"] is True
    assert verify["with"]["sim"] == "gazebo"
    assert verify["with"]["robot"] == ""
    assert verify["with"]["config"] == "system-test/config.json"
    assert verify["with"]["media"] == "false"

    save = by_name["Save the verification results"]
    assert save["if"] == "always() && steps.verify.outputs.run_id != ''"

    report = by_name["Assemble and upload the single Gazebo system-test report"]
    assert report["if"] == "always() && steps.results.outputs.artifact-id != ''"
    assert "report-action@" in report["uses"]
    assert report["with"]["artifact-name"].startswith("gazebo-system-test-report-")
