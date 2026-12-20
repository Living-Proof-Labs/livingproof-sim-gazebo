# SPDX-License-Identifier: Apache-2.0
"""Tests for Gazebo scenario_preview helpers and preview/scenario workflows."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import stat
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "scenario_preview", ROOT / "tools" / "scenario_preview.py"
)
sp = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(sp)

USES_LINE_RE = re.compile(
    r"^\s*(?:-\s+)?uses:\s+(?P<action>[^\s@]+)@(?P<sha>[0-9a-f]{40})\s+#\s+(?P<tag>v\d+\.\d+\.\d+)\s*$"
)
PAGES_PIN = "50c38a6ed991a96ba1c218b19500ea55f9b50e31"
SHA = "a" * 40


def _load_yaml(rel: str) -> dict:
    return yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))


def _events(workflow: dict) -> dict:
    return workflow["on"] if "on" in workflow else workflow[True]


def test_select_lanes_filters_robot_and_scenario():
    fake_configs = {
        "g1": {
            "walk-hallway": {
                "format": "livingproof-verifier-config/2.0.0",
                "trial": {
                    "scenario": "walk-hallway@0.2.0",
                    "world": {"id": "hallway-open", "version": "0.2.0"},
                },
            },
            "walk-corner-left": {
                "format": "livingproof-verifier-config/2.0.0",
                "trial": {
                    "scenario": "walk-corner-left@0.3.0",
                    "world": {"id": "hallway-corner", "version": "0.3.0"},
                },
            },
        },
        "go1": {
            "walk-hallway": {
                "format": "livingproof-verifier-config/2.0.0",
                "trial": {
                    "name": "go1-mujoco-walk-hallway",
                    "scenario": "walk-hallway@0.2.0",
                    "world": {"id": "hallway-open", "version": "0.2.0"},
                },
            },
        },
        "t1": {
            "walk-hallway": {
                "format": "livingproof-verifier-config/2.0.0",
                "trial": {
                    "name": "t1-mujoco-walk-hallway",
                    "scenario": "walk-hallway@0.2.0",
                    "world": {"id": "hallway-open", "version": "0.2.0"},
                },
            },
        },
    }
    loader = lambda robot: fake_configs[robot]
    assert len(sp.select_lanes("", "", loader=loader)) == 4
    assert sp.select_lanes("g1", "walk-corner-left", loader=loader) == [
        {
            "robot": "g1",
            "scenario": "walk-corner-left",
            "world": "hallway-corner@0.3.0",
        }
    ]
    assert len(sp.select_lanes("", "walk-hallway", loader=loader)) == 3
    with pytest.raises(sp.ScenarioPreviewError, match="Unknown robot"):
        sp.select_lanes("bogus", "", loader=loader)
    with pytest.raises(sp.ScenarioPreviewError, match="No lanes matched"):
        sp.select_lanes("go1", "missing", loader=loader)


def test_prepare_gazebo_config_relabels_mujoco_trial_names():
    go1 = {
        "format": "livingproof-verifier-config/2.0.0",
        "trial": {"name": "go1-mujoco-walk-hallway", "scenario": "walk-hallway@0.2.0"},
    }
    prepared = sp.prepare_gazebo_config("go1", "walk-hallway", go1)
    assert prepared["trial"]["name"] == "go1-gazebo-walk-hallway"
    assert go1["trial"]["name"] == "go1-mujoco-walk-hallway"

    g1 = {
        "format": "livingproof-verifier-config/2.0.0",
        "trial": {"scenario": "walk-hallway@0.2.0"},
    }
    assert (
        sp.prepare_gazebo_config("g1", "walk-hallway", g1)["trial"]["name"]
        == "g1-gazebo-walk-hallway"
    )


def test_record_lane_handles_recorded_refused_and_bad_provenance(tmp_path):
    good_run = tmp_path / "good-run.json"
    good_run.write_text(
        json.dumps(
            {
                "verdict": "PASS",
                "provenance": {
                    "simulator": {"name": "gazebo"},
                    "robot": {"name": "g1"},
                },
            }
        ),
        encoding="utf-8",
    )
    recorded = sp.record_lane(
        robot="g1",
        scenario="walk-hallway",
        world="hallway-open@0.2.0",
        verify_outcome="success",
        run_id="run-1",
        run_json=str(good_run),
        verdict="PASS",
        job_url="https://example.invalid/run/1",
        output_dir=tmp_path / "lanes",
    )
    assert recorded["status"] == "recorded"
    assert recorded["simulator"] == "gazebo"

    refused = sp.record_lane(
        robot="go1",
        scenario="walk-corner-left",
        world="hallway-corner@0.3.0",
        verify_outcome="failure",
        run_id="",
        run_json="",
        verdict="",
        job_url="https://example.invalid/run/1",
        output_dir=tmp_path / "lanes",
    )
    assert refused["status"] == "refused"
    assert refused["verdict"] == "REFUSED"

    wrong_sim = tmp_path / "wrong-sim.json"
    wrong_sim.write_text(
        json.dumps(
            {
                "verdict": "PASS",
                "provenance": {
                    "simulator": {"name": "mujoco"},
                    "robot": {"name": "t1"},
                },
            }
        ),
        encoding="utf-8",
    )
    errored = sp.record_lane(
        robot="t1",
        scenario="walk-hallway",
        world="hallway-open@0.2.0",
        verify_outcome="success",
        run_id="run-2",
        run_json=str(wrong_sim),
        verdict="PASS",
        job_url="https://example.invalid/run/1",
        output_dir=tmp_path / "lanes",
    )
    assert errored["status"] == "error"
    assert "gazebo" in errored["reason"]


def test_merge_results_allows_zero_and_merges_multiple(tmp_path):
    merged = tmp_path / "merged"
    assert sp.merge_results(tmp_path / "missing", merged) == []

    raw = tmp_path / "raw"
    run_a = raw / "art-a" / "runs" / "r1"
    run_a.mkdir(parents=True)
    (run_a / "run.json").write_text("{}", encoding="utf-8")
    run_b = raw / "art-b" / "runs" / "r2"
    run_b.mkdir(parents=True)
    (run_b / "run.json").write_text("{}", encoding="utf-8")
    assert sp.merge_results(raw, merged) == ["r1", "r2"]
    assert (merged / "runs" / "r1" / "run.json").is_file()
    assert (merged / "runs" / "r2" / "run.json").is_file()


def test_extract_prior_dispatches_rejects_symlinks_and_traversal(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        info = zipfile.ZipInfo("100-1/link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")
    with pytest.raises(sp.ScenarioPreviewError, match="Unsafe entry"):
        sp.extract_prior_dispatches(buf.getvalue(), tmp_path / "s", exclude_dir="200-1")

    buf2 = io.BytesIO()
    with zipfile.ZipFile(buf2, "w") as zf:
        zf.writestr("../escape.txt", "bad")
    with pytest.raises(sp.ScenarioPreviewError, match="Unsafe path"):
        sp.extract_prior_dispatches(
            buf2.getvalue(), tmp_path / "t", exclude_dir="200-1"
        )


def test_assemble_preview_parity_and_refusals_only(tmp_path):
    lanes_dir = tmp_path / "lanes"
    sp.record_lane(
        robot="g1",
        scenario="walk-corner-left",
        world="hallway-corner@0.3.0",
        verify_outcome="failure",
        run_id="",
        run_json="",
        verdict="",
        job_url="https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/actions/runs/55",
        output_dir=lanes_dir,
    )

    main_summary = tmp_path / "main-summary.md"
    sp.assemble_preview(
        repo="Living-Proof-Labs/livingproof-sim-gazebo",
        workflow="scenarios.yml",
        artifact_name="pr-preview-reports",
        head_sha=SHA,
        run_id="55",
        run_attempt="1",
        report_dir=tmp_path / "no-report",
        lanes_dir=lanes_dir,
        output_dir=tmp_path / "out-main",
        pr_number="199",
        run_url="https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/actions/runs/55",
        verify_result="success",
        is_default_branch=True,
        summary_file=main_summary,
    )
    main_html = (tmp_path / "out-main" / "index.html").read_text(encoding="utf-8")
    assert "&larr; Back to manual</a>" in main_html
    assert "Back to PR manual preview" not in main_html
    assert "REFUSED" in main_html
    assert (tmp_path / "out-main" / "55-1" / "index.html").is_file()
    assert (
        "https://docs.livingprooflabs.com/livingproof-sim-gazebo/scenarios/"
        in main_summary.read_text(encoding="utf-8")
    )

    pr_summary = tmp_path / "pr-summary.md"
    sp.assemble_preview(
        repo="Living-Proof-Labs/livingproof-sim-gazebo",
        workflow="scenarios.yml",
        artifact_name="pr-preview-reports",
        head_sha=SHA,
        run_id="56",
        run_attempt="1",
        report_dir=tmp_path / "no-report",
        lanes_dir=lanes_dir,
        output_dir=tmp_path / "out-pr",
        pr_number="199",
        run_url="https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/actions/runs/56",
        verify_result="success",
        is_default_branch=False,
        summary_file=pr_summary,
    )
    pr_html = (tmp_path / "out-pr" / "index.html").read_text(encoding="utf-8")
    assert "&larr; Back to PR manual preview</a>" in pr_html
    assert (
        "https://docs.livingprooflabs.com/livingproof-sim-gazebo/pr/199/scenarios/"
        in pr_summary.read_text(encoding="utf-8")
    )


def test_scenarios_workflow_is_manual_pinned_and_uses_gazebo():
    text = (ROOT / ".github" / "workflows" / "scenarios.yml").read_text(
        encoding="utf-8"
    )
    for line in text.splitlines():
        if re.match(r"^\s*(?:-\s+)?uses:\s+", line):
            assert USES_LINE_RE.fullmatch(line), f"Unpinned uses line: {line}"
    wf = _load_yaml(".github/workflows/scenarios.yml")
    assert set(_events(wf)) == {"workflow_dispatch"}
    assert set(_events(wf)["workflow_dispatch"]["inputs"]) == {
        "robot",
        "scenario",
        "image-ref",
    }
    assert wf["permissions"] == {"contents": "read"}
    verify = wf["jobs"]["verify"]
    assert verify["strategy"]["fail-fast"] is False
    step = next(s for s in verify["steps"] if s.get("id") == "verify")
    assert step["with"]["sim"] == "gazebo"
    assert step["with"]["robot"] == "${{ matrix.robot }}"
    assert "scenarios/scenario-evaluator.json" in step["with"]["evaluators"]
    assert "system-test/evaluator.json" in step["with"]["evaluators"]
    report = wf["jobs"]["report"]
    upload = next(
        s
        for s in report["steps"]
        if s.get("name") == "Upload PR preview overlay artifact"
    )
    assert upload["with"]["name"] == "pr-preview-reports"
    assert upload["with"]["include-hidden-files"] is True


def test_manual_previews_verify_and_release_adopt_v2_8_0_overlays():
    mp_text = (ROOT / ".github" / "workflows" / "manual-previews.yml").read_text(
        encoding="utf-8"
    )
    for line in mp_text.splitlines():
        if re.match(r"^\s*(?:-\s+)?uses:\s+", line):
            assert USES_LINE_RE.fullmatch(line), f"Unpinned uses line: {line}"
    mp = _load_yaml(".github/workflows/manual-previews.yml")
    assert _events(mp)["workflow_run"]["workflows"] == [
        "Gazebo verification",
        "Gazebo scenario verification",
    ]
    mp_assemble = next(
        s for s in mp["jobs"]["publish-previews"]["steps"] if s.get("id") == "assemble"
    )
    assert mp_assemble["uses"].endswith(f"@{PAGES_PIN}")
    assert mp_assemble["with"]["main-dir"] == "artifacts/manual"
    assert mp_assemble["with"]["preview-workflow"] == "verify.yml"
    assert mp_assemble["with"]["overlay-workflow"] == "scenarios.yml"
    assert mp_assemble["with"]["overlay-artifact"] == "pr-preview-reports"
    assert mp_assemble["with"]["overlay-subdir"] == "scenarios"
    assert mp_assemble["with"]["overlay-default-branch"] == "true"
    mp_deploy = next(
        s
        for s in mp["jobs"]["publish-previews"]["steps"]
        if s.get("id") == "deployment"
    )
    assert mp_deploy["if"] == "steps.assemble.outputs.published == 'true'"

    verify = _load_yaml(".github/workflows/verify.yml")
    upload = next(
        s
        for s in verify["jobs"]["verify"]["steps"]
        if s.get("name") == "Upload PR preview artifact"
    )
    assert upload["with"]["name"] == "pr-preview-site"
    assert upload["with"]["path"] == "${{ runner.temp }}/pr-preview.tar"

    release = _load_yaml(".github/workflows/release.yml")
    rel_assemble = next(
        s
        for s in release["jobs"]["deploy-docs"]["steps"]
        if s.get("name") == "Assemble open PR previews"
    )
    assert rel_assemble["uses"].endswith(f"@{PAGES_PIN}")
    assert rel_assemble["with"]["preview-workflow"] == "verify.yml"
    assert rel_assemble["with"]["overlay-workflow"] == "scenarios.yml"
    assert rel_assemble["with"]["overlay-artifact"] == "pr-preview-reports"
    assert rel_assemble["with"]["overlay-subdir"] == "scenarios"
    assert rel_assemble["with"]["overlay-default-branch"] == "true"
