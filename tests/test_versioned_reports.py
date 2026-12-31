# SPDX-License-Identifier: Apache-2.0
"""Verify versioned report wiring in Gazebo scenario, release, and PR preview workflows."""

from __future__ import annotations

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
    for step in (publish, preserve_preview):
        assert step["uses"].split("#", 1)[0].strip() == pin
        assert step["with"]["previous-site"] == previous_site
        assert (
            step["with"]["output"] == "${{ github.workspace }}/artifacts/manual/reports"
        )
        assert step["with"]["upload-artifact"] == "false"
        assert step["with"]["reporter-version"] == "5.25.1"
        assert step["with"]["results-version"] == "4.11.3"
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
    assert preserve_release["with"]["reporter-version"] == "5.25.1"
    assert preserve_release["with"]["results-version"] == "4.11.3"
    assemble_release = next(
        s for s in release_steps if s.get("name") == "Assemble open PR previews"
    )
    assert assemble_release["with"]["overlay-subdir"] == "scenarios"
    assert release_steps.index(preserve_release) < release_steps.index(assemble_release)
