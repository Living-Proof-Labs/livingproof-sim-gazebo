# SPDX-License-Identifier: Apache-2.0
"""Guards and executable step checks for the Gazebo system-test report workflow."""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "system-test.yml"
CONFIG_PATH = ROOT / "system-test" / "config.json"
EVALUATOR_PATH = ROOT / "system-test" / "evaluator.json"
IMAGE_REF_RE = re.compile(
    r"^ghcr\.io/living-proof-labs/livingproof-gazebo:\d+\.\d+\.\d+@sha256:[0-9a-f]{64}$"
)
USES_LINE_RE = re.compile(
    r"^\s*(?:-\s+)?uses:\s+(?P<action>[^\s@]+)@(?P<sha>[0-9a-f]{40})\s+#\s+(?P<tag>v\d+\.\d+\.\d+)\s*$"
)


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _steps_by_name() -> dict[str, dict]:
    return {
        step.get("name"): step for step in _workflow()["jobs"]["system-test"]["steps"]
    }


def test_system_test_config_requests_closed_loop_hallway_open_0_2_0():
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    assert config["format"] == "livingproof-verifier-config/2.0.0"
    assert config["trial"]["world"] == {"id": "hallway-open", "version": "0.2.0"}
    assert config["trial"]["duration_s"] > 0
    assert "velocity_command" in config["trial"]["command"]
    assert config["evaluators"]
    evaluator = json.loads(EVALUATOR_PATH.read_text(encoding="utf-8"))
    assert evaluator["id"] == "livingproof-run-integrity"


def test_workflow_allows_choosing_digest_pinned_gazebo_image():
    workflow = _workflow()
    events = workflow["on"] if "on" in workflow else workflow[True]
    dispatch_input = events["workflow_dispatch"]["inputs"]["image-ref"]
    assert dispatch_input["required"] is False
    assert dispatch_input["type"] == "string"
    default_image = workflow["env"]["DEFAULT_IMAGE_REF"]
    assert IMAGE_REF_RE.fullmatch(default_image), default_image
    choose = _steps_by_name()["Select the requested Gazebo image"]
    assert choose["env"]["REQUESTED_IMAGE"] == "${{ github.event.inputs.image-ref }}"
    assert "github.event.inputs.image-ref" not in choose["run"]


def test_workflow_pins_every_action_and_keeps_least_privilege():
    raw_lines = [
        line
        for line in WORKFLOW_PATH.read_text(encoding="utf-8").splitlines()
        if re.match(r"^\s*(?:-\s+)?uses:\s+", line)
    ]
    assert raw_lines
    for line in raw_lines:
        assert USES_LINE_RE.fullmatch(line), f"Unpinned or malformed uses line: {line}"
    workflow = _workflow()
    assert workflow["permissions"] == {"contents": "read", "actions": "read"}
    job = workflow["jobs"]["system-test"]
    assert job["permissions"] == {"contents": "read", "actions": "read"}
    checkout = job["steps"][0]
    assert checkout["with"]["persist-credentials"] is False
    assert checkout["with"]["fetch-depth"] == 0


def test_workflow_overlays_without_pythonpath_and_runs_gazebo_with_go1_robot():
    steps = _workflow()["jobs"]["system-test"]["steps"]
    names = [step.get("name") for step in steps]
    by_name = {step.get("name"): step for step in steps}

    assert names.index("Pull the selected livingproof-gazebo image") < names.index(
        "Overlay the Gazebo simulator wheel onto the image"
    )
    assert names.index(
        "Overlay the Gazebo simulator wheel onto the image"
    ) < names.index("Put the image command first on PATH")

    overlay = by_name["Overlay the Gazebo simulator wheel onto the image"]
    assert overlay["with"]["step"] == "prepare-image"
    assert "env" not in overlay["with"]
    assert "include-system-site-packages = true" in overlay["with"]["post-install"]
    assert "ControlledSimulator" in overlay["with"]["post-install"]

    verify = by_name["Run verify-action with the gazebo simulator and go1 robot"]
    assert verify["with"]["sim"] == "gazebo"
    assert verify["with"]["robot"] == "go1"
    assert verify["with"]["config"] == "system-test/config.json"
    assert verify["with"]["evaluators"] == "system-test/evaluator.json"
    assert verify["with"]["output"] == "${{ runner.temp }}/livingproof-results"

    save = by_name["Save the verification results"]
    assert save["if"] == "${{ !cancelled() && steps.verify.outputs.run_id != '' }}"
    assert save["with"]["source"] == verify["with"]["output"]
    assert save["with"]["run-id"] == "${{ steps.verify.outputs.run_id }}"

    report = by_name["Assemble and upload the single Gazebo system-test report"]
    assert (
        report["if"] == "${{ !cancelled() && steps.results.outputs.artifact-id != '' }}"
    )
    assert "report-action@" in report["uses"]
    assert (
        report["with"]["target"]
        == "${{ github.repository }}#${{ steps.results.outputs.artifact-id }}"
    )
    assert report["with"]["output"] == "${{ runner.temp }}/livingproof-report"
    assert report["with"]["artifact-name"].startswith("gazebo-system-test-report-")


@pytest.mark.parametrize(
    ("requested", "expected_rc", "expected_default"),
    [
        ("", 0, True),
        ("   \t  ", 0, True),
        (
            "  ghcr.io/living-proof-labs/livingproof-gazebo:17.7.0@sha256:"
            + "ab" * 32
            + "  ",
            0,
            False,
        ),
        ("ghcr.io/living-proof-labs/livingproof-gazebo:latest", 1, False),
        ("ghcr.io/living-proof-labs/livingproof-gazebo:17.7.0", 1, False),
        (
            "ghcr.io/living-proof-labs/livingproof-gazebo:17.7.0@sha256:"
            + "ab" * 32
            + "\nevil=1",
            1,
            False,
        ),
    ],
)
def test_choose_image_script_validates_inputs(
    tmp_path, requested, expected_rc, expected_default
):
    workflow = _workflow()
    default_image = workflow["env"]["DEFAULT_IMAGE_REF"]
    script = _steps_by_name()["Select the requested Gazebo image"]["run"]
    output_file = tmp_path / "github-output"
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "DEFAULT_IMAGE_REF": default_image,
            "REQUESTED_IMAGE": requested,
            "GITHUB_OUTPUT": str(output_file),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == expected_rc, result.stderr
    if expected_rc == 0:
        expected = default_image if expected_default else requested.strip()
        assert output_file.read_text(encoding="utf-8") == f"image-ref={expected}\n"


def _write_report_fixture(
    tmp_path: Path,
    *,
    run_id: str = "run-123",
    sim_name: str = "gazebo",
    robot_name: str = "go1",
    runs_value: object = None,
    manifest_outcome: str | None = "PASS",
    stop_outcome: str | None = None,
    include_mcap: bool = True,
) -> tuple[Path, Path]:
    report_dir = tmp_path / "report"
    run_dir = report_dir / "runs" / run_id
    run_dir.mkdir(parents=True)
    (report_dir / ".nojekyll").write_text("", encoding="utf-8")
    (report_dir / "index.html").write_text(
        '<div id="runs-list"></div><div id="run-detail"></div>',
        encoding="utf-8",
    )
    if runs_value is None:
        runs_value = [{"id": run_id, "verdict": "PASS"}]
    (report_dir / "index.json").write_text(
        json.dumps({"runs": runs_value}), encoding="utf-8"
    )
    artifacts = []
    if include_mcap:
        mcap = (
            run_dir
            / "trials"
            / "gazebo-go1-hallway-open"
            / "observation"
            / "sim-observations.mcap"
        )
        mcap.parent.mkdir(parents=True)
        mcap.write_bytes(b"mcap")
        artifacts.append(
            {
                "role": "observation",
                "path": "trials/gazebo-go1-hallway-open/observation/sim-observations.mcap",
            }
        )
    if manifest_outcome is not None:
        manifest = run_dir / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "trial": {
                        "name": "gazebo-go1-hallway-open",
                        "outcome": manifest_outcome,
                    }
                }
            ),
            encoding="utf-8",
        )
        artifacts.append({"role": "evidence-manifest", "path": "manifest.json"})
    if stop_outcome is not None:
        stop = run_dir / "stop.json"
        stop.write_text(json.dumps({"outcome": stop_outcome}), encoding="utf-8")
        artifacts.append({"role": "stop-record", "path": "stop.json"})
    run_json = run_dir / "run.json"
    run_json.write_text(
        json.dumps(
            {
                "id": run_id,
                "verdict": "INCONCLUSIVE" if stop_outcome == "ERROR" else "PASS",
                "trial": {"name": "gazebo-go1-hallway-open"},
                "provenance": {
                    "simulator": {
                        "name": sim_name,
                        "distribution": "livingproof-sim-gazebo",
                        "version": "2.2.0",
                        "entry_point": "livingproof_sim_gazebo.simulator:GazeboSimulator",
                    },
                    "robot": {
                        "name": robot_name,
                    },
                },
                "artifacts": artifacts,
            }
        ),
        encoding="utf-8",
    )
    return report_dir, run_json


def _run_verify_step(
    tmp_path: Path, report_dir: Path, run_json: Path, run_id: str = "run-123"
):
    script = _steps_by_name()["Verify report output and record summary"]["run"]
    summary = tmp_path / "summary.md"
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "IMAGE_REF": _workflow()["env"]["DEFAULT_IMAGE_REF"],
            "WHEEL_NAME": "livingproof_sim_gazebo-2.2.0-py3-none-any.whl",
            "WHEEL_SHA256": "a" * 64,
            "VERIFIER_VERSION": "20.14.0",
            "VERIFY_OUTCOME": "success",
            "RUN_ID": run_id,
            "RUN_JSON": str(run_json),
            "VERDICT": "PASS",
            "REPORT_DIR": str(report_dir),
            "REPORT_ARTIFACT": "gazebo-system-test-report-1-1",
            "RESULTS_ARTIFACT_ID": "99",
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, summary.read_text(encoding="utf-8") if summary.exists() else ""


def test_verify_report_step_reads_manifest_and_requires_mcap(tmp_path):
    report_dir, run_json = _write_report_fixture(
        tmp_path / "pass", manifest_outcome="PASS"
    )
    result, summary = _run_verify_step(tmp_path / "pass", report_dir, run_json)
    assert result.returncode == 0, result.stderr
    assert "- Robot: `go1`" in summary
    assert "- Trial outcome: `PASS`" in summary
    assert "- Observation MCAP present: `True`" in summary

    report_dir_nomcap, run_json_nomcap = _write_report_fixture(
        tmp_path / "nomcap", include_mcap=False
    )
    result_nomcap, _ = _run_verify_step(
        tmp_path / "nomcap", report_dir_nomcap, run_json_nomcap
    )
    assert result_nomcap.returncode != 0
    assert "MCAP" in result_nomcap.stderr


def test_verify_report_step_rejects_wrong_simulator_robot_or_index(tmp_path):
    report_dir, run_json = _write_report_fixture(tmp_path / "sim", sim_name="mock")
    result, _ = _run_verify_step(tmp_path / "sim", report_dir, run_json)
    assert result.returncode != 0
    assert "gazebo" in result.stderr

    report_dir_rob, run_json_rob = _write_report_fixture(
        tmp_path / "rob", robot_name="mock"
    )
    result_rob, _ = _run_verify_step(tmp_path / "rob", report_dir_rob, run_json_rob)
    assert result_rob.returncode != 0
    assert "go1" in result_rob.stderr

    report_dir_bad, run_json_bad = _write_report_fixture(
        tmp_path / "idx", runs_value="bad"
    )
    result_bad, _ = _run_verify_step(tmp_path / "idx", report_dir_bad, run_json_bad)
    assert result_bad.returncode != 0
    assert "index.json" in result_bad.stderr
