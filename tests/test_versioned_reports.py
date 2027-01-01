# SPDX-License-Identifier: Apache-2.0
"""Verify versioned report wiring in Gazebo scenario, release, and PR preview workflows."""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def test_versioned_reports_publish_and_preserve_previous() -> None:
    report_prefix = "Living-Proof-Labs/report-action@"
    previous_site = "https://docs.livingprooflabs.com/livingproof-sim-gazebo/"

    scenarios_steps = _load("scenarios.yml")["jobs"]["report"]["steps"]
    upload = next(
        s
        for s in scenarios_steps
        if s.get("name") == "Upload scenario viewer for versioned release reports"
    )
    assert upload["if"] == "steps.merge.outputs.count != '0'"
    assert upload["with"]["name"] == "gazebo-scenario-viewer"
    assert upload["with"]["path"] == "${{ runner.temp }}/scenario-report"
    assert upload["with"]["include-hidden-files"] is True

    previews_steps = _load("manual-previews.yml")["jobs"]["publish-previews"]["steps"]
    download = next(s for s in previews_steps if s.get("id") == "download-report")
    assert (
        "github.event.workflow_run.head_sha == steps.release.outputs.commit"
        in download["if"]
    )
    assert download["with"]["name"] == "gazebo-scenario-viewer"
    assert download["with"]["run-id"] == "${{ github.event.workflow_run.id }}"

    publish = next(
        s
        for s in previews_steps
        if s.get("name") == "Publish versioned release reports"
    )
    preserve_preview = next(
        s
        for s in previews_steps
        if s.get("name") == "Preserve published versioned reports"
    )
    assert publish["uses"].startswith(report_prefix)
    pin = publish["uses"].split("#", 1)[0].strip()
    assert publish["with"]["viewer-dir"] == "${{ runner.temp }}/gazebo-release-viewer"
    assert publish["with"]["report-version"] == "${{ steps.release.outputs.version }}"
    assert "steps.download-report.outcome == 'success'" in publish["if"]
    assert "steps.download-report.outcome != 'success'" in preserve_preview["if"]
    assert preserve_preview["with"]["preserve-previous"] == "true"
    image_pattern = (
        r"\Aghcr\.io/living-proof-labs/livingproof:"
        r"[0-9]+\.[0-9]+\.[0-9]+@sha256:[0-9a-f]{64}\Z"
    )
    for step in (publish, preserve_preview):
        assert step["uses"].split("#", 1)[0].strip() == pin
        assert step["with"]["previous-site"] == previous_site
        assert (
            step["with"]["output"] == "${{ github.workspace }}/artifacts/manual/reports"
        )
        assert step["with"]["upload-artifact"] == "false"
        assert re.fullmatch(image_pattern, step["with"]["image"]) is not None
        assert "reporter-version" not in step["with"]
        assert "results-version" not in step["with"]
    assemble_preview = next(s for s in previews_steps if s.get("id") == "assemble")
    assert assemble_preview["with"]["overlay-subdir"] == "scenarios"
    assert (
        previews_steps.index(download)
        < previews_steps.index(publish)
        < previews_steps.index(assemble_preview)
    )
    assert previews_steps.index(preserve_preview) < previews_steps.index(
        assemble_preview
    )

    release_steps = _load("release.yml")["jobs"]["deploy-docs"]["steps"]
    preserve_release = next(
        s
        for s in release_steps
        if s.get("name") == "Preserve published versioned reports"
    )
    assert preserve_release["uses"].split("#", 1)[0].strip() == pin
    assert preserve_release["with"]["preserve-previous"] == "true"
    assert preserve_release["with"]["previous-site"] == previous_site
    assert (
        preserve_release["with"]["output"]
        == "${{ runner.temp }}/release-manual/reports"
    )
    assert preserve_release["with"]["upload-artifact"] == "false"
    assert re.fullmatch(image_pattern, preserve_release["with"]["image"]) is not None
    assert "reporter-version" not in preserve_release["with"]
    assert "results-version" not in preserve_release["with"]
    assemble_release = next(
        s for s in release_steps if s.get("name") == "Assemble open PR previews"
    )
    assert assemble_release["with"]["overlay-subdir"] == "scenarios"
    assert release_steps.index(preserve_release) < release_steps.index(assemble_release)


def test_renovate_tracks_versioned_report_images() -> None:
    """Renovate must extract report-action image pins and exclude -development tags."""
    renovate = json.loads((ROOT / "renovate.json").read_text(encoding="utf-8"))
    targets = {
        ".github/workflows/release.yml": 1,
        ".github/workflows/manual-previews.yml": 2,
    }
    for rel_path, expected_count in targets.items():
        text = (ROOT / rel_path).read_text(encoding="utf-8")
        assert "\n          reporter-version:" not in text
        assert "\n          results-version:" not in text
        workflow = yaml.safe_load(text)
        expected_refs = [
            step["with"]["image"]
            for job in workflow["jobs"].values()
            for step in job.get("steps", [])
            if str(step.get("uses", "")).startswith("Living-Proof-Labs/report-action@")
        ]
        assert len(expected_refs) == expected_count
        matched = []
        for manager in renovate.get("customManagers", []):
            file_patterns = [
                re.compile(p.strip("/")) for p in manager.get("managerFilePatterns", [])
            ]
            if not any(p.fullmatch(rel_path) for p in file_patterns):
                continue
            for pattern in manager.get("matchStrings", []):
                py_pattern = pattern.replace("(?<", "(?P<")
                for m in re.finditer(py_pattern, text):
                    matched.append((manager, m.groupdict()))
        assert len(matched) == expected_count
        for (manager, groups), ref in zip(matched, expected_refs, strict=True):
            assert manager["depNameTemplate"] == "ghcr.io/living-proof-labs/livingproof"
            assert manager["datasourceTemplate"] == "docker"
            assert manager["versioningTemplate"] == "docker"
            expected_version, expected_digest = ref.split(":", 1)[1].split("@", 1)
            assert groups["currentValue"] == expected_version
            assert groups["currentDigest"] == expected_digest
            dev_text = text.replace(
                f"{expected_version}@", f"{expected_version}-development@"
            )
            py_pattern = manager["matchStrings"][0].replace("(?<", "(?P<")
            assert not re.search(py_pattern, dev_text)

    allowed_rules = [
        rule
        for rule in renovate.get("packageRules", [])
        if rule.get("matchManagers") == ["custom.regex"]
        and rule.get("matchDatasources") == ["docker"]
        and rule.get("matchPackageNames") == ["ghcr.io/living-proof-labs/livingproof"]
    ]
    assert len(allowed_rules) == 1
    allowed = re.compile(allowed_rules[0]["allowedVersions"].strip("/"))
    assert allowed.fullmatch("17.9.38")
    assert not allowed.fullmatch("17.9.38-development")
