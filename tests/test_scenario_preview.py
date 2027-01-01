# SPDX-License-Identifier: Apache-2.0
"""Tests for Gazebo scenario_preview helpers and preview/scenario workflows."""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import stat
import subprocess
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
PAGES_OVERLAY_ACTION = (
    "Living-Proof-Labs/living-proof-labs.github.io/.github/actions/publish-pr-previews"
)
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


def test_record_lane_handles_recorded_unrecorded_and_bad_provenance(tmp_path):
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

    missing_run = sp.record_lane(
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
    assert missing_run["status"] == "error"
    assert missing_run["verdict"] == "ERROR"
    assert missing_run["simulator"] == ""

    unsupported_run = tmp_path / "unsupported-run.json"
    unsupported_run.write_text(
        json.dumps(
            {
                "verdict": "UNSUPPORTED",
                "provenance": {
                    "simulator": {"name": "gazebo"},
                    "robot": {"name": "go1"},
                },
            }
        ),
        encoding="utf-8",
    )
    unsupported = sp.record_lane(
        robot="go1",
        scenario="walk-corner-right",
        world="hallway-corner@0.3.0",
        verify_outcome="success",
        run_id="run-u",
        run_json=str(unsupported_run),
        verdict="UNSUPPORTED",
        job_url="https://example.invalid/run/1",
        output_dir=tmp_path / "lanes",
    )
    assert unsupported["status"] == "recorded"
    assert unsupported["verdict"] == "UNSUPPORTED"

    stop_dir = tmp_path / "stop-case"
    stop_dir.mkdir()
    (stop_dir / "stop.json").write_text(
        json.dumps({"outcome": "ERROR"}), encoding="utf-8"
    )
    trial_err_json = stop_dir / "run.json"
    trial_err_json.write_text(
        json.dumps(
            {
                "verdict": "INCONCLUSIVE",
                "provenance": {
                    "simulator": {"name": "gazebo"},
                    "robot": {"name": "g1"},
                },
                "artifacts": [{"role": "stop-record", "path": "stop.json"}],
            }
        ),
        encoding="utf-8",
    )
    trial_err = sp.record_lane(
        robot="g1",
        scenario="walk-hallway",
        world="hallway-open@0.2.0",
        verify_outcome="failure",
        run_id="run-err",
        run_json=str(trial_err_json),
        verdict="INCONCLUSIVE",
        job_url="https://example.invalid/run/1",
        output_dir=tmp_path / "lanes",
    )
    assert trial_err["status"] == "error"
    assert trial_err["verdict"] == "INCONCLUSIVE"
    assert "ERROR" in trial_err["reason"]

    corrupt_json = tmp_path / "corrupt-run.json"
    corrupt_json.write_text("{not-json", encoding="utf-8")
    corrupt = sp.record_lane(
        robot="g1",
        scenario="walk-hallway-turn-return",
        world="hallway-open@0.2.0",
        verify_outcome="failure",
        run_id="run-bad",
        run_json=str(corrupt_json),
        verdict="",
        job_url="https://example.invalid/run/1",
        output_dir=tmp_path / "lanes",
    )
    assert corrupt["status"] == "error"
    assert "Could not parse" in corrupt["reason"]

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

    bad_status_dir = tmp_path / "bad-status"
    bad_status_dir.mkdir()
    (bad_status_dir / "legacy.json").write_text(
        json.dumps({"robot": "g1", "scenario": "walk-hallway", "status": "refused"}),
        encoding="utf-8",
    )
    with pytest.raises(sp.ScenarioPreviewError, match="invalid status 'refused'"):
        sp.load_lanes(bad_status_dir)


def test_summarize_report_index_rejects_missing_manifest(tmp_path):
    (tmp_path / "index.json").write_text(
        json.dumps({"runs": [{"id": "r1", "manifest": "runs/r1/run.json"}]}),
        encoding="utf-8",
    )
    with pytest.raises(sp.ScenarioPreviewError, match="expected 'gazebo'"):
        sp.summarize_report_index(tmp_path)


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


def test_assemble_preview_parity_staging_and_errors(tmp_path):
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

    bad_prior = io.BytesIO()
    with zipfile.ZipFile(bad_prior, "w") as zf:
        zf.writestr("40-1/index.html", "partial")
        info = zipfile.ZipInfo("40-1/evil-link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(info, "/etc/passwd")

    def fake_get_json(url: str):
        if "workflows/" in url:
            return {
                "workflow_runs": [
                    {
                        "id": 40,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {
                            "full_name": "Living-Proof-Labs/livingproof-sim-gazebo"
                        },
                    }
                ]
            }
        return {
            "artifacts": [
                {
                    "id": 9,
                    "name": "pr-preview-reports",
                    "expired": False,
                    "archive_download_url": "https://example.invalid/prior.zip",
                }
            ]
        }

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
        get_json=fake_get_json,
        get_bytes=lambda _url: bad_prior.getvalue(),
    )
    assert not (tmp_path / "out-main" / "40-1").exists()
    main_html = (tmp_path / "out-main" / "index.html").read_text(encoding="utf-8")
    assert "&larr; Back to manual</a>" in main_html
    assert "Back to PR manual preview" not in main_html
    assert "ERROR" in main_html
    assert "[—]" in main_html
    assert "[gazebo]" not in main_html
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
    assert "explicitly refused" not in pr_html
    assert "Setup, provenance, or unrecorded-lane errors" in pr_html
    unrecorded_html = (tmp_path / "out-pr" / "56-1" / "index.html").read_text(
        encoding="utf-8"
    )
    assert "Failed or unrecorded lanes" in unrecorded_html
    assert "<style>" in unrecorded_html
    assert 'class="dispatch"' in unrecorded_html
    pr_summary_text = pr_summary.read_text(encoding="utf-8")
    assert (
        "https://docs.livingprooflabs.com/livingproof-sim-gazebo/pr/199/scenarios/"
        in pr_summary_text
    )
    assert "explicitly refused" not in pr_summary_text
    assert "Setup, provenance, or unrecorded-lane errors" in pr_summary_text

    # Dispatching on a feature branch before opening a PR on that SHA still mounts
    # under pr/<number>/scenarios/ once published, so the back link targets the PR preview.
    branch_html = sp.render_preview_index(
        "Living-Proof-Labs/livingproof-sim-gazebo",
        SHA,
        [],
        is_default_branch=False,
    )
    assert "&larr; Back to PR manual preview</a>" in branch_html


def test_find_prior_overlay_url_filters_branch_and_earlier_run_id():
    repo = "Living-Proof-Labs/livingproof-sim-gazebo"

    def fake_get_json(url: str):
        if "workflows/" in url:
            return {
                "workflow_runs": [
                    {
                        "id": 60,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "main",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                    {
                        "id": 55,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "main",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                    {
                        "id": 50,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "feat/other",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                    {
                        "id": 40,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "main",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                    {
                        "id": True,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "main",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                    {
                        "id": 45,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "main",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": "not-a-dict",
                    },
                    {
                        "id": 0,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "main",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                    {
                        "id": -5,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "main",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                    "not-a-run-object",
                    {
                        "id": 39,
                        "run_attempt": {"bad": 1},
                        "head_sha": SHA,
                        "head_branch": "main",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                    {
                        "id": 40,
                        "run_attempt": "abc",
                        "head_sha": SHA,
                        "head_branch": "main",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                ]
            }
        assert "/actions/runs/40/artifacts" in url
        return {
            "artifacts": [
                "not-an-artifact-object",
                {
                    "id": {"bad": 1},
                    "name": "pr-preview-reports",
                    "expired": False,
                    "archive_download_url": "https://example.invalid/bad-id.zip",
                },
                {
                    "id": "abc",
                    "name": "pr-preview-reports",
                    "expired": False,
                    "archive_download_url": "https://example.invalid/str-id.zip",
                },
                {
                    "id": 11,
                    "name": "pr-preview-reports",
                    "expired": False,
                    "archive_download_url": "http://example.invalid/insecure.zip",
                },
                {
                    "id": 10,
                    "name": "pr-preview-reports",
                    "expired": False,
                    "archive_download_url": "https://example.invalid/run-40.zip",
                },
            ]
        }

    assert (
        sp.find_prior_overlay_url(
            repo,
            "scenarios.yml",
            "pr-preview-reports",
            SHA,
            55,
            fake_get_json,
            head_branch="main",
        )
        == "https://example.invalid/run-40.zip"
    )
    # Whitespace-only branch filter falls back to matching any branch for earlier runs.
    seen_urls: list[str] = []

    def tracking_get_json(url: str):
        seen_urls.append(url)
        if "workflows/" in url:
            return {
                "workflow_runs": [
                    {
                        "id": 50,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "feat/other",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                    {
                        "id": 40,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "main",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    },
                ]
            }
        return {"artifacts": []}

    assert (
        sp.find_prior_overlay_url(
            repo,
            "scenarios.yml",
            "pr-preview-reports",
            SHA,
            55,
            tracking_get_json,
            head_branch="   ",
        )
        is None
    )
    assert any("/actions/runs/50/artifacts" in u for u in seen_urls)


def test_assemble_preview_forwards_head_branch(tmp_path):
    repo = "Living-Proof-Labs/livingproof-sim-gazebo"
    lanes_dir = tmp_path / "lanes"
    sp.record_lane(
        robot="g1",
        scenario="walk-hallway",
        world="hallway-open@0.2.0",
        verify_outcome="failure",
        run_id="",
        run_json="",
        verdict="",
        job_url=f"https://github.com/{repo}/actions/runs/55",
        output_dir=lanes_dir,
    )
    queried: list[str] = []

    def fake_get_json(url: str):
        queried.append(url)
        if "workflows/" in url:
            return {
                "workflow_runs": [
                    {
                        "id": 50,
                        "run_attempt": 1,
                        "head_sha": SHA,
                        "head_branch": "feat/other",
                        "conclusion": "success",
                        "event": "workflow_dispatch",
                        "head_repository": {"full_name": repo},
                    }
                ]
            }
        return {"artifacts": []}

    sp.assemble_preview(
        repo=repo,
        workflow="scenarios.yml",
        artifact_name="pr-preview-reports",
        head_sha=SHA,
        head_branch="main",
        run_id="55",
        run_attempt="1",
        report_dir=tmp_path / "no-report",
        lanes_dir=lanes_dir,
        output_dir=tmp_path / "out",
        is_default_branch=True,
        get_json=fake_get_json,
        get_bytes=lambda _url: b"",
    )
    assert not any("/actions/runs/50/artifacts" in u for u in queried)


def test_non_mapping_provenance_fails_closed(tmp_path):
    for name, payload in (
        ("prov-list.json", {"verdict": "PASS", "provenance": ["gazebo"]}),
        (
            "sim-str.json",
            {"verdict": "PASS", "provenance": {"simulator": "gazebo", "robot": "g1"}},
        ),
        (
            "name-int.json",
            {
                "verdict": "PASS",
                "provenance": {"simulator": {"name": 123}, "robot": {"name": "g1"}},
            },
        ),
    ):
        run_path = tmp_path / name
        run_path.write_text(json.dumps(payload), encoding="utf-8")
        record = sp.record_lane(
            robot="g1",
            scenario="walk-hallway",
            world="hallway-open@0.2.0",
            verify_outcome="success",
            run_id="r1",
            run_json=str(run_path),
            verdict="PASS",
            job_url="https://example.invalid/run/1",
            output_dir=tmp_path / "lanes",
        )
        assert record["status"] == "error"
        assert record["simulator"] == ""
        assert "gazebo" in record["reason"]
        if name != "name-int.json":
            assert record["recorded_robot"] == ""

    report_dir = tmp_path / "report"
    (report_dir / "runs" / "r1").mkdir(parents=True)
    (report_dir / "runs" / "r1" / "run.json").write_text(
        json.dumps({"id": "r1", "provenance": {"simulator": "gazebo"}}),
        encoding="utf-8",
    )
    (report_dir / "index.json").write_text(
        json.dumps({"runs": [{"id": "r1", "manifest": "runs/r1/run.json"}]}),
        encoding="utf-8",
    )
    with pytest.raises(sp.ScenarioPreviewError, match="expected 'gazebo'"):
        sp.summarize_report_index(report_dir)


def test_render_validates_https_run_urls():
    bad_urls = [
        "http://example.invalid/run/1",
        "https://",
        "https://example.invalid:notaport/run/1",
        "https://example.invalid/a\\b",
        "https://example.invalid/\x80bad",
        "https://user:pass@example.invalid/run/1",
        "https://example.invalid/run/1\n- injected: true",
        "https://example.invalid/run/1](https://evil.invalid)",
        "javascript:alert(1)",
    ]
    for bad in bad_urls:
        assert not sp._is_safe_https_url(bad), bad
        index_html = sp.render_preview_index(
            "Living-Proof-Labs/livingproof-sim-gazebo",
            SHA,
            [
                {
                    "dir": "55-1",
                    "run_id": "55",
                    "run_attempt": "1",
                    "run_url": bad,
                    "lanes": [],
                    "results": [],
                }
            ],
            is_default_branch=True,
        )
        assert "workflow run</a>" not in index_html
        summary = sp.render_summary(
            head_sha=SHA,
            run_id="55",
            run_attempt="1",
            filter_label="all",
            results=[],
            lanes=[],
            verify_result="success",
            base_preview_url=sp.BASE_PREVIEW_URL,
            pr_number="",
            run_url=bad,
            is_default_branch=True,
        )
        assert "- Workflow run: (unavailable)" in summary
        run_line = next(
            line for line in summary.splitlines() if line.startswith("- Workflow run:")
        )
        assert run_line == "- Workflow run: (unavailable)"

    good = "https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/actions/runs/55?a=1&b=2"
    assert sp._is_safe_https_url(good)
    good_html = sp.render_preview_index(
        "Living-Proof-Labs/livingproof-sim-gazebo",
        SHA,
        [{"dir": "55-1", "run_id": "55", "run_attempt": "1", "run_url": good}],
        is_default_branch=True,
    )
    assert (
        'href="https://github.com/Living-Proof-Labs/livingproof-sim-gazebo/actions/runs/55?a=1&amp;b=2">workflow run</a>'
        in good_html
    )


@pytest.mark.parametrize(
    ("event", "timeout", "lane", "expected"),
    [
        ("workflow_dispatch", "", "", [45, 45, 30, 30]),
        ("workflow_dispatch", "1", "g1/walk-ramp-ada-incline", [1, 45, 30, 30]),
        ("workflow_dispatch", "2", "go1/walk-hallway", [45, 45, 2, 30]),
        ("push", "1", "g1/walk-ramp-ada-incline", [45, 45, 30, 30]),
        ("pull_request", "1", "g1/walk-ramp-ada-incline", [45, 45, 30, 30]),
        ("schedule", "1", "g1/walk-ramp-ada-incline", [45, 45, 30, 30]),
    ],
)
def test_manual_lane_timeout_changes_only_selected_lane(
    tmp_path: Path, event: str, timeout: str, lane: str, expected: list[int]
) -> None:
    wf = _load_yaml(".github/workflows/scenarios.yml")
    inputs = _events(wf)["workflow_dispatch"]["inputs"]
    assert inputs["lane-timeout-minutes"]["default"] == ""
    assert inputs["lane-timeout-lane"]["default"] == ""
    lanes = [
        {"robot": "g1", "scenario": "walk-ramp-ada-incline", "world": "ramp"},
        {"robot": "g1", "scenario": "hold-ramp-industrial-slope", "world": "ramp"},
        {"robot": "go1", "scenario": "walk-hallway", "world": "hallway"},
        {"robot": "t1", "scenario": "walk-ramp-ada-incline", "world": "ramp"},
    ]

    def evaluate(expression: str, values: dict) -> object:
        for name in sorted(values, key=len, reverse=True):
            expression = expression.replace(name, repr(values[name]))
        expression = (
            expression.strip()[3:-2]
            .replace("&&", " and ")
            .replace("||", " or ")
            .replace("fromJSON", "from_json")
        )
        return eval(
            expression,
            {
                "__builtins__": {},
                "from_json": json.loads,
                "startsWith": lambda value, prefix: value.startswith(prefix),
            },
        )

    plan = wf["jobs"]["plan"]
    steps = [s for s in plan["steps"] if s.get("id") == "lane-timeout"]
    matrix_output = ""
    if steps:
        step = steps[0]
        if evaluate(
            step["if"],
            {
                "github.event_name": event,
                "inputs['lane-timeout-minutes']": timeout,
                "inputs['lane-timeout-lane']": lane,
            },
        ):
            output = tmp_path / "output"
            env = {
                **os.environ,
                "LANES": json.dumps(lanes),
                "LANE_TIMEOUT_MINUTES": timeout,
                "LANE_TIMEOUT_LANE": lane,
                "GITHUB_EVENT_NAME": event,
                "GITHUB_OUTPUT": str(output),
            }
            subprocess.run(
                ["bash", "-c", step["run"]],
                cwd=ROOT,
                env=env,
                check=True,
                capture_output=True,
                text=True,
            )
            matrix_output = dict(
                line.split("=", 1) for line in output.read_text().splitlines()
            )["matrix"]

    verify = wf["jobs"]["verify"]
    matrix = evaluate(
        verify["strategy"]["matrix"]["include"],
        {
            "needs.plan.outputs.matrix": matrix_output,
            "needs.plan.outputs.lanes": json.dumps(lanes),
        },
    )
    assert isinstance(matrix, list)
    actual = [
        evaluate(
            verify["timeout-minutes"],
            {
                "github.event_name": event,
                "matrix.timeout_minutes": entry.get("timeout_minutes"),
                "matrix.robot": entry["robot"],
                "matrix.scenario": entry["scenario"],
            },
        )
        for entry in matrix
    ]
    assert actual == expected
    assert [
        {key: value for key, value in entry.items() if key != "timeout_minutes"}
        for entry in matrix
    ] == lanes
    assert plan["outputs"]["lanes"] == "${{ steps.select.outputs.lanes }}"
    assert (
        sp.apply_lane_timeout(lanes, event_name=event, timeout=timeout, lane=lane)
        == matrix
    )


@pytest.mark.parametrize(
    ("timeout", "lane"),
    [
        ("1", ""),
        ("", "g1/walk-ramp-ada-incline"),
        ("0", "g1/walk-ramp-ada-incline"),
        ("-1", "g1/walk-ramp-ada-incline"),
        ("1.5", "g1/walk-ramp-ada-incline"),
        ("46", "g1/walk-ramp-ada-incline"),
        ("31", "go1/walk-hallway"),
        ("1", "t1/walk-hallway"),
    ],
)
def test_manual_lane_timeout_rejects_invalid_overrides(timeout: str, lane: str) -> None:
    lanes = [
        {"robot": "g1", "scenario": "walk-ramp-ada-incline", "world": "ramp"},
        {"robot": "go1", "scenario": "walk-hallway", "world": "hallway"},
    ]
    with pytest.raises(sp.ScenarioPreviewError):
        sp.apply_lane_timeout(
            lanes, event_name="workflow_dispatch", timeout=timeout, lane=lane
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
    assert wf["concurrency"]["cancel-in-progress"] is False
    assert set(_events(wf)["workflow_dispatch"]["inputs"]) == {
        "robot",
        "scenario",
        "image-ref",
        "lane-timeout-minutes",
        "lane-timeout-lane",
    }
    assert wf["permissions"] == {"contents": "read"}
    for job_name in ("plan", "verify"):
        checkout = next(
            s
            for s in wf["jobs"][job_name]["steps"]
            if str(s.get("uses", "")).startswith("actions/checkout@")
        )
        assert checkout["with"]["persist-credentials"] is False
        assert checkout["with"]["fetch-depth"] == 0
        assert checkout["with"]["fetch-tags"] is True
    plan_source = next(
        s for s in wf["jobs"]["plan"]["steps"] if s.get("id") == "source"
    )
    assert plan_source["env"]["SOURCE_REF"] == "${{ github.ref }}"
    assert (
        plan_source["env"]["DEFAULT_BRANCH"]
        == "${{ github.event.repository.default_branch }}"
    )
    assert "--match 'v[0-9]*.[0-9]*.[0-9]*'" in plan_source["run"]
    verify = wf["jobs"]["verify"]
    wheel_step = next(
        s
        for s in verify["steps"]
        if s.get("name") == "Build and checksum the Gazebo simulator wheel"
    )
    assert "--match 'v[0-9]*.[0-9]*.[0-9]*'" in wheel_step["run"]
    assert verify["strategy"]["fail-fast"] is False
    overlay_step = next(s for s in verify["steps"] if s.get("id") == "image")
    assert overlay_step["with"]["env"].strip() == (
        "LIVINGPROOF_IMAGE_REF=${{ steps.base-image.outputs.image }}"
    )
    assert (
        r"LC_ALL=C grep -Eq '^ghcr\.io/[a-z0-9._/-]+:[0-9]+\.[0-9]+\.[0-9]+@sha256:[0-9a-f]{64}$'"
        in overlay_step["with"]["post-install"]
    )
    step = next(s for s in verify["steps"] if s.get("id") == "verify")
    assert step["continue-on-error"] is True
    assert step["with"]["sim"] == "gazebo"
    assert step["with"]["robot"] == "${{ matrix.robot }}"
    assert "scenarios/scenario-evaluator.json" in step["with"]["evaluators"]
    assert "system-test/evaluator.json" in step["with"]["evaluators"]
    record_step = next(
        s for s in verify["steps"] if s.get("name") == "Record lane outcome"
    )
    assert record_step["if"] == "${{ !cancelled() }}"
    assert (
        record_step["env"]["EXPECTED_IMAGE_REF"]
        == "${{ steps.base-image.outputs.image || needs.plan.outputs.image_ref }}"
    )
    assert '--expected-image-ref="$EXPECTED_IMAGE_REF"' in record_step["run"]
    assert "RUN_URL" in record_step["env"]
    assert "JOB_URL" not in record_step["env"]
    report = wf["jobs"]["report"]
    report_assemble = next(
        s
        for s in report["steps"]
        if s.get("name") == "Assemble static report from recorded results"
    )
    assert report_assemble["if"] == "steps.merge.outputs.count != '0'"
    assert (
        report_assemble["uses"]
        == "Living-Proof-Labs/report-action@db4e37476ccc4b8ddfa0f73531909c0ff878831f"
    )
    assert report_assemble["with"] == {
        "results-dir": "${{ runner.temp }}/gazebo-results-merged",
        "rebuild-index": "true",
        "output": "${{ runner.temp }}/scenario-report",
        "image": "${{ steps.report-image.outputs.image }}",
    }
    assert "results index rebuild" not in text
    assert "report assemble" not in text
    accounting = next(
        s
        for s in report["steps"]
        if s.get("name") == "Require complete lane accounting"
    )
    assert (
        accounting["env"]["DOWNLOAD_RESULTS_OUTCOME"]
        == "${{ steps.download-results.outcome }}"
    )
    assemble = next(s for s in report["steps"] if s.get("id") == "assemble")
    assert assemble["env"]["HEAD_BRANCH"] == "${{ github.ref_name }}"
    assert '--head-branch "$HEAD_BRANCH"' in assemble["run"]
    upload = next(
        s
        for s in report["steps"]
        if s.get("name") == "Upload PR preview overlay artifact"
    )
    assert upload["with"]["name"] == "pr-preview-reports"
    assert upload["with"]["include-hidden-files"] is True


def _eval_manual_previews_if(
    expr: str,
    *,
    repo: str,
    head_repo: str,
    path: str,
    event: str,
    conclusion: str,
    check_result: str = "skipped",
    publish: str = "",
) -> bool:
    py_expr = (
        expr.replace("!cancelled()", "True")
        .replace("needs.check-cancelled-overlay.result", repr(check_result))
        .replace("needs.check-cancelled-overlay.outputs.publish", repr(publish))
        .replace("&&", " and ")
        .replace("||", " or ")
        .replace("github.event.workflow_run.head_repository.full_name", repr(head_repo))
        .replace("github.event.workflow_run.path", repr(path))
        .replace("github.event.workflow_run.event", repr(event))
        .replace("github.event.workflow_run.conclusion", repr(conclusion))
        .replace("github.repository", repr(repo))
    )
    return bool(eval(py_expr, {"__builtins__": {}}, {}))


def test_manual_previews_verify_and_release_use_the_same_pinned_overlay_action():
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
    job_if = mp["jobs"]["publish-previews"]["if"]
    repo = "Living-Proof-Labs/livingproof-sim-gazebo"
    assert _eval_manual_previews_if(
        job_if,
        repo=repo,
        head_repo=repo,
        path=".github/workflows/scenarios.yml",
        event="workflow_dispatch",
        conclusion="success",
    )
    assert _eval_manual_previews_if(
        job_if,
        repo=repo,
        head_repo=repo,
        path=".github/workflows/scenarios.yml",
        event="workflow_dispatch",
        conclusion="failure",
    )
    for bad in (
        {
            "head_repo": "fork/repo",
            "path": ".github/workflows/scenarios.yml",
            "event": "workflow_dispatch",
            "conclusion": "success",
        },
        {
            "head_repo": repo,
            "path": ".github/workflows/scenarios.yml",
            "event": "workflow_dispatch",
            "conclusion": "cancelled",
        },
        {
            "head_repo": repo,
            "path": ".github/workflows/scenarios.yml",
            "event": "workflow_dispatch",
            "conclusion": "timed_out",
        },
        {
            "head_repo": repo,
            "path": ".github/workflows/scenarios.yml",
            "event": "push",
            "conclusion": "failure",
        },
        {
            "head_repo": repo,
            "path": ".github/workflows/verify.yml",
            "event": "push",
            "conclusion": "success",
        },
    ):
        assert not _eval_manual_previews_if(job_if, repo=repo, **bad), bad
    mp_steps = mp["jobs"]["publish-previews"]["steps"]
    setup_idx = next(
        i
        for i, s in enumerate(mp_steps)
        if str(s.get("uses", "")).startswith("actions/setup-python@")
    )
    validate_idx = next(
        i
        for i, s in enumerate(mp_steps)
        if s.get("name") == "Read and validate exact published release"
    )
    assert setup_idx < validate_idx
    mp_assemble = next(s for s in mp_steps if s.get("id") == "assemble")
    overlay_ref = mp_assemble["uses"]
    assert re.fullmatch(
        rf"{re.escape(PAGES_OVERLAY_ACTION)}@[0-9a-f]{{40}}", overlay_ref
    )
    assert mp_assemble["with"]["main-dir"] == "artifacts/manual"
    assert mp_assemble["with"]["preview-workflow"] == "verify.yml"
    assert mp_assemble["with"]["overlay-workflow"] == "scenarios.yml"
    assert mp_assemble["with"]["overlay-artifact"] == "pr-preview-reports"
    assert mp_assemble["with"]["overlay-subdir"] == "scenarios"
    assert mp_assemble["with"]["overlay-default-branch"] == "true"
    assert mp_assemble["with"]["overlay-allow-partial"] == "true"
    missing_message = mp_assemble["with"]["overlay-missing-message"]
    assert isinstance(missing_message, str) and missing_message
    assert missing_message == missing_message.strip()
    assert not missing_message.startswith("-")
    assert len(missing_message) <= 500
    assert not any(
        ord(ch) < 32
        or ord(ch) == 127
        or 0x80 <= ord(ch) <= 0x9F
        or ord(ch) in (0x2028, 0x2029)
        or 0x202A <= ord(ch) <= 0x202E
        or 0x2066 <= ord(ch) <= 0x2069
        for ch in missing_message
    )
    assert "scenarios.yml" in missing_message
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
    assert rel_assemble["uses"] == overlay_ref
    assert rel_assemble["with"]["preview-workflow"] == "verify.yml"
    assert rel_assemble["with"]["overlay-workflow"] == "scenarios.yml"
    assert rel_assemble["with"]["overlay-artifact"] == "pr-preview-reports"
    assert rel_assemble["with"]["overlay-subdir"] == "scenarios"
    assert rel_assemble["with"]["overlay-default-branch"] == "true"
    assert rel_assemble["with"]["overlay-allow-partial"] == "true"
    assert rel_assemble["with"]["overlay-missing-message"] == missing_message


@pytest.mark.parametrize(
    ("conclusion", "artifacts", "expected"),
    [
        ("success", [], True),
        ("failure", [], True),
        (
            "cancelled",
            [
                {
                    "name": "pr-preview-reports",
                    "expired": False,
                    "workflow_run": {"id": 55},
                }
            ],
            True,
        ),
        ("cancelled", [], False),
        (
            "cancelled",
            [
                {
                    "name": "pr-preview-reports",
                    "expired": True,
                    "workflow_run": {"id": 55},
                }
            ],
            False,
        ),
        (
            "cancelled",
            [
                {
                    "name": "gazebo-scenario-viewer",
                    "expired": False,
                    "workflow_run": {"id": 55},
                }
            ],
            False,
        ),
        (
            "cancelled",
            [
                {
                    "name": "pr-preview-reports",
                    "expired": False,
                    "workflow_run": {"id": 54},
                }
            ],
            False,
        ),
        (
            "timed_out",
            [
                {
                    "name": "pr-preview-reports",
                    "expired": False,
                    "workflow_run": {"id": 55},
                }
            ],
            False,
        ),
        ("skipped", [], False),
    ],
)
def test_preview_decision_for_cancelled_runs_requires_partial_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    conclusion: str,
    artifacts: list[dict],
    expected: bool,
) -> None:
    repo = "Living-Proof-Labs/livingproof-sim-gazebo"
    calls: list[str] = []

    def get_json(url: str) -> dict:
        calls.append(url)
        assert f"/repos/{repo}/actions/runs/55/artifacts?name=pr-preview-reports" in url
        return {"artifacts": artifacts}

    monkeypatch.setattr(sp, "make_client", lambda token: (get_json, lambda url: b""))
    jobs = _load_yaml(".github/workflows/manual-previews.yml")["jobs"]
    values = {
        "head_repo": repo,
        "path": ".github/workflows/scenarios.yml",
        "event": "workflow_dispatch",
        "conclusion": conclusion,
    }
    check_result = "skipped"
    publish = ""
    gate = jobs.get("check-cancelled-overlay")
    if gate is not None:
        assert jobs["publish-previews"]["needs"] == "check-cancelled-overlay"
        if _eval_manual_previews_if(gate["if"], repo=repo, **values):
            output = tmp_path / "output"
            assert (
                sp.main(
                    [
                        "preview-decision",
                        "--repo",
                        repo,
                        "--run-id",
                        "55",
                        "--conclusion",
                        conclusion,
                        "--github-output",
                        str(output),
                    ]
                )
                == 0
            )
            check_result = "success"
            publish = dict(
                line.split("=", 1) for line in output.read_text().splitlines()
            )["publish"]
    assert bool(calls) == (conclusion == "cancelled")
    assert (
        sp.should_publish_scenario_preview(repo, "55", conclusion, get_json) is expected
    )
    assert (
        _eval_manual_previews_if(
            jobs["publish-previews"]["if"],
            repo=repo,
            check_result=check_result,
            publish=publish,
            **values,
        )
        is expected
    )
    if conclusion == "cancelled":
        fork = {**values, "head_repo": "fork/repo"}
        if gate is not None:
            assert not _eval_manual_previews_if(gate["if"], repo=repo, **fork)
        assert not _eval_manual_previews_if(
            jobs["publish-previews"]["if"],
            repo=repo,
            check_result="success",
            publish="true",
            **fork,
        )


def test_preview_decision_does_not_publish_when_artifact_lookup_fails() -> None:
    def get_json(url: str) -> dict:
        raise sp.ScenarioPreviewError("artifact lookup failed")

    with pytest.raises(sp.ScenarioPreviewError, match="artifact lookup failed"):
        sp.should_publish_scenario_preview(
            "Living-Proof-Labs/livingproof-sim-gazebo", "55", "cancelled", get_json
        )


def test_scenarios_default_image_supports_robot_scenarios_entry_points():
    wf = _load_yaml(".github/workflows/scenarios.yml")
    ref = wf["env"]["DEFAULT_IMAGE_REF"]
    match = re.fullmatch(
        r"ghcr\.io/living-proof-labs/livingproof-gazebo:(\d+)\.(\d+)\.(\d+)@sha256:[0-9a-f]{64}",
        ref,
    )
    assert match, ref
    version = tuple(int(part) for part in match.groups())
    # 17.8.5 is the first livingproof-gazebo image bundling livingproof.robot_scenarios
    # for g1 (5.2.1), go1 (4.3.0), and t1 (4.2.0).
    assert version >= (17, 8, 5), version


def test_scenarios_report_uses_reporter_bundled_in_default_image():
    wf = _load_yaml(".github/workflows/scenarios.yml")
    assert wf["env"]["DEFAULT_IMAGE_REF"] == (
        "ghcr.io/living-proof-labs/livingproof-gazebo:17.9.33"
        "@sha256:d0b5adedf1471726f55a6bc3cf0f0b70a5c4955a21a3bd074d962783ebd6bbe0"
    )
    steps = wf["jobs"]["report"]["steps"]
    image = next(s for s in steps if s.get("id") == "report-image")
    assert image["with"]["image-ref"] == "${{ needs.plan.outputs.image_ref }}"
    assemble = next(
        s
        for s in steps
        if s.get("name") == "Assemble static report from recorded results"
    )
    assert assemble["with"]["image"] == "${{ steps.report-image.outputs.image }}"
    # 17.9.33 carries livingproof-reporter 5.17.0; do not install another reporter.
    assert "reporter-version" not in assemble["with"]
    renovate = json.loads((ROOT / "renovate.json").read_text(encoding="utf-8"))
    assert not any(
        manager.get("depNameTemplate") == "livingproof-reporter"
        for manager in renovate.get("customManagers", [])
    )


def test_reconcile_exact_plan_with_one_missing(tmp_path):
    planned = [
        {"robot": "g1", "scenario": f"walk-{i}", "world": "world@1.0.0"}
        for i in range(60)
    ]
    runs = tmp_path / "runs"
    rows = []
    for i, lane in enumerate(planned):
        run_id = f"run-{i}"
        path = runs / run_id
        path.mkdir(parents=True)
        (path / "run.json").write_text("{}", encoding="utf-8")
        rows.append(
            {
                **lane,
                "status": "recorded",
                "simulator": "gazebo",
                "recorded_robot": "g1",
                "run_id": run_id,
                "verdict": "PASS",
                "reason": "",
                "job_url": "",
            }
        )
    expected = sorted(rows, key=lambda row: (row["robot"], row["scenario"]))
    assert sp.reconcile_lanes(planned, rows, runs) == expected
    (runs / "run-59" / "run.json").unlink()
    partial = sp.reconcile_lanes(planned, rows[:-1], runs)
    assert len(partial) == 60
    missing = [row for row in partial if row["status"] == "missing"]
    assert len(missing) == 1
    assert missing[0]["scenario"] == "walk-59"
    assert missing[0]["run_id"] == missing[0]["verdict"] == ""
    assert "unverified" in missing[0]["reason"]
    assert all(row in partial for row in rows[:-1])
    rendered = sp.render_preview_index("owner/repo", SHA, [{"lanes": partial}])
    assert "NOT RECORDED" in rendered and "walk-59" in rendered

    reconciled = tmp_path / "reconciled"
    reconciled.mkdir()
    report = tmp_path / "report"
    report.mkdir()
    (report / "index.html").write_text("<html>existing report</html>")
    entries = []
    for lane in partial:
        (reconciled / f"{lane['scenario']}.json").write_text(json.dumps(lane))
        if lane["run_id"]:
            rid = lane["run_id"]
            manifest = f"runs/{rid}/run.json"
            (report / manifest).parent.mkdir(parents=True)
            (report / manifest).write_text(
                json.dumps(
                    {
                        "id": rid,
                        "verdict": lane["verdict"],
                        "provenance": {
                            "simulator": {"name": "gazebo"},
                            "robot": {"name": lane["robot"]},
                        },
                    }
                )
            )
            entries.append({"id": rid, "manifest": manifest})
    (report / "index.json").write_text(json.dumps({"runs": entries}))
    output = tmp_path / "overlay"
    sp.assemble_preview(
        repo="owner/repo",
        workflow="scenarios.yml",
        artifact_name="pr-preview-reports",
        head_sha=SHA,
        run_id="123",
        run_attempt="1",
        report_dir=report,
        lanes_dir=reconciled,
        output_dir=output,
        verify_result="cancelled",
    )
    assert json.loads((output / "123-1" / "lanes.json").read_text()) == partial
    assert len(json.loads((output / "123-1" / "index.json").read_text())["runs"]) == 59
    assert "existing report" in (output / "123-1" / "index.html").read_text()

    with pytest.raises(sp.ScenarioPreviewError, match="Duplicate lane record"):
        sp.reconcile_lanes(planned, rows[:-1] + [rows[0]], runs)
    with pytest.raises(sp.ScenarioPreviewError, match="Unexpected lane or world"):
        sp.reconcile_lanes(planned, [{**rows[0], "world": "wrong"}], runs)
    with pytest.raises(sp.ScenarioPreviewError, match="Merged result mismatch"):
        sp.reconcile_lanes(planned, rows, runs)
    with pytest.raises(sp.ScenarioPreviewError, match="download failed"):
        sp.reconcile_lanes(planned, rows[:-1], runs, download_failed=True)


def test_reconcile_all_missing_no_fabricated_grade(tmp_path):
    plan = [{"robot": "go1", "scenario": "walk-hallway", "world": "world@1"}]
    rows = sp.reconcile_lanes(plan, [], tmp_path / "runs")
    assert rows[0]["status"] == "missing"
    assert rows[0]["verdict"] == rows[0]["run_id"] == ""
    with pytest.raises(sp.ScenarioPreviewError, match="Duplicate planned lane"):
        sp.reconcile_lanes(plan * 2, [], tmp_path / "runs")
    with pytest.raises(sp.ScenarioPreviewError, match="synthetic lane receipt"):
        sp.reconcile_lanes(plan, rows, tmp_path / "runs")


def test_record_lane_checks_expected_image_ref_and_digest(tmp_path):
    digest = "sha256:" + "a" * 64
    other_digest = "sha256:" + "b" * 64
    expected_ref = f"ghcr.io/living-proof-labs/livingproof-gazebo:17.9.24@{digest}"
    other_ref = f"ghcr.io/living-proof-labs/livingproof-gazebo:17.9.24@{other_digest}"

    def _write_run(
        name: str, image: object, *, include_image: bool = True, verdict: str = "PASS"
    ) -> Path:
        provenance: dict[str, object] = {
            "simulator": {"name": "gazebo"},
            "robot": {"name": "g1"},
        }
        if include_image:
            provenance["image"] = image
        doc: dict[str, object] = {"provenance": provenance}
        if verdict:
            doc["verdict"] = verdict
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        return path

    def _call(
        tag: str,
        run_path: Path,
        *,
        expected: str | None = expected_ref,
        verify_outcome: str = "success",
        verdict: str = "PASS",
    ) -> dict[str, object]:
        return sp.record_lane(
            robot="g1",
            scenario="walk-hallway",
            world="hallway-open@0.2.0",
            verify_outcome=verify_outcome,
            run_id=f"run-{tag}",
            run_json=str(run_path),
            verdict=verdict,
            job_url="https://example.invalid/run/1",
            output_dir=tmp_path / f"lanes-{tag}",
            expected_image_ref=expected,
        )

    good = _write_run(
        "good", {"version": "17.9.24", "ref": expected_ref, "digest": digest}
    )
    ok = _call("ok", good, expected=f"  {expected_ref}  ")
    assert ok["status"] == "recorded"
    assert ok["reason"] == ""

    no_digest = _write_run("no-digest", {"version": "17.9.24"})
    missing = _call("missing", no_digest)
    assert missing["status"] == "error"
    assert "provenance.image" in str(missing["reason"])
    assert expected_ref in str(missing["reason"])
    assert digest in str(missing["reason"])

    for label, img, include in (
        ("absent", None, False),
        ("none", None, True),
        ("string", "17.9.24", True),
        ("list", [expected_ref], True),
        ("non-string-fields", {"version": 17, "ref": 123, "digest": None}, True),
        (
            "missing-version",
            {"ref": expected_ref, "digest": digest},
            True,
        ),
        (
            "wrong-version",
            {"version": "17.9.23", "ref": expected_ref, "digest": digest},
            True,
        ),
        (
            "uppercase-digest",
            {
                "version": "17.9.24",
                "ref": expected_ref,
                "digest": "sha256:" + "A" * 64,
            },
            True,
        ),
    ):
        rec = _call(label, _write_run(label, img, include_image=include))
        assert rec["status"] == "error", label
        assert "provenance.image" in str(rec["reason"]), label

    wrong_digest = _write_run(
        "wrong-digest",
        {"version": "17.9.24", "ref": expected_ref, "digest": other_digest},
    )
    bad_digest = _call("bad-digest", wrong_digest)
    assert bad_digest["status"] == "error"
    assert other_digest in str(bad_digest["reason"])

    wrong_ref = _write_run(
        "wrong-ref", {"version": "17.9.24", "ref": other_ref, "digest": other_digest}
    )
    bad_ref = _call("bad-ref", wrong_ref)
    assert bad_ref["status"] == "error"
    assert other_ref in str(bad_ref["reason"])

    no_verdict_fail = _write_run("no-verdict-fail", {"version": "17.9.24"}, verdict="")
    combined = _call(
        "combined",
        no_verdict_fail,
        verify_outcome="failure",
        verdict="",
    )
    assert combined["status"] == "error"
    assert combined["verdict"] == "ERROR"
    assert "provenance.image" in str(combined["reason"])
    assert "Trial execution also failed" in str(combined["reason"])
    assert "verify_outcome=failure" in str(combined["reason"])

    assert _call("omitted", no_digest, expected=None)["status"] == "recorded"

    for invalid_ref in (
        "",
        "   ",
        "ghcr.io/living-proof-labs/livingproof-gazebo:17.9.24",
        f"ghcr.io/living-proof-labs/livingproof-gazebo:17.9.24@sha256:{'A' * 64}",
        f"ghcr.io/living-proof-labs/livingproof-gazebo:17.9.24@sha256:{'a' * 63}",
    ):
        with pytest.raises(sp.ScenarioPreviewError, match="digest-pinned"):
            _call("invalid", good, expected=invalid_ref)

    cli_base = [
        "record-lane",
        "--robot",
        "g1",
        "--scenario",
        "walk-hallway",
        "--world",
        "hallway-open@0.2.0",
        "--verify-outcome",
        "success",
        "--run-id",
        "run-cli",
        "--verdict",
        "PASS",
        "--job-url",
        "https://example.invalid/run/1",
    ]
    assert (
        sp.main(
            [
                *cli_base,
                "--run-json",
                str(good),
                f"--expected-image-ref={expected_ref}",
                "--output-dir",
                str(tmp_path / "cli-ok"),
            ]
        )
        == 0
    )
    assert (
        sp.main(
            [
                *cli_base,
                "--run-json",
                str(no_digest),
                f"--expected-image-ref={expected_ref}",
                "--output-dir",
                str(tmp_path / "cli-bad"),
            ]
        )
        == 1
    )
    for blank in ("", "   "):
        assert (
            sp.main(
                [
                    *cli_base,
                    "--run-json",
                    str(good),
                    f"--expected-image-ref={blank}",
                    "--output-dir",
                    str(tmp_path / "cli-blank"),
                ]
            )
            == 1
        )
