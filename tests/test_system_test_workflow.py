# SPDX-License-Identifier: Apache-2.0
"""Guards and executable step checks for the Gazebo system-test report workflow."""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_PATH = ROOT / ".github" / "workflows" / "system-test.yml"
CONFIG_PATH = ROOT / "system-test" / "config.json"
EVALUATOR_PATH = ROOT / "system-test" / "evaluator.json"
VERIFY_SCRIPT = ROOT / "tools" / "verify_system_test_report.py"
IMAGE_REF_RE = re.compile(
    r"^ghcr\.io/living-proof-labs/livingproof-gazebo:\d+\.\d+\.\d+@sha256:[0-9a-f]{64}$"
)
USES_LINE_RE = re.compile(
    r"^\s*(?:-\s+)?uses:\s+(?P<action>[^\s@]+)@(?P<sha>[0-9a-f]{40})\s+#\s+(?P<tag>v\d+\.\d+\.\d+)\s*$"
)
MCAP_MAGIC = b"\x89MCAP0\r\n"


def _workflow() -> dict:
    return yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))


def _steps_by_name() -> dict[str, dict]:
    return {
        step.get("name"): step for step in _workflow()["jobs"]["system-test"]["steps"]
    }


def _mcap_record(opcode: int, body: bytes) -> bytes:
    return struct.pack("<BQ", opcode, len(body)) + body


def _mcap_string(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<I", len(raw)) + raw


def _build_mcap_bytes(
    timestamps_ns: list[int],
    *,
    corrupt_crc: bool = False,
    truncate: bool = False,
    positions: list[list[float]] | None = None,
    contacts_per_step: list[list[dict[str, object]]] | None = None,
    include_physical_values: bool = True,
) -> bytes:
    """Build a minimal spec-compliant MCAP v0 file with an uncompressed chunk."""
    header = _mcap_record(0x01, _mcap_string("") + _mcap_string("test"))
    msg_records = bytearray()
    n = max(len(timestamps_ns) - 1, 1)
    for seq, ts in enumerate(timestamps_ns):
        record: dict[str, object] = {"step": seq, "time_s": ts / 1e9}
        if include_physical_values:
            pos = (
                positions[seq] if positions is not None else [2.0 * seq / n, 0.0, 0.30]
            )
            contacts = (
                contacts_per_step[seq]
                if contacts_per_step is not None
                else [{"geom_a": "floor", "geom_b": "foot", "depth": 0.001}]
            )
            record["values"] = {
                "base_pose": {"position": pos, "quaternion": [1.0, 0.0, 0.0, 0.0]},
                "contacts": contacts,
            }
        payload = json.dumps(record).encode("utf-8")
        body = struct.pack("<HIQQ", 1, seq, ts, ts) + payload
        msg_records.extend(_mcap_record(0x05, body))
    chunk_records = bytes(msg_records)
    crc = zlib.crc32(chunk_records) & 0xFFFFFFFF
    if corrupt_crc:
        crc ^= 0xDEADBEEF
    start_ts = min(timestamps_ns) if timestamps_ns else 0
    end_ts = max(timestamps_ns) if timestamps_ns else 0
    chunk_body = (
        struct.pack("<QQQI", start_ts, end_ts, len(chunk_records), crc)
        + _mcap_string("")
        + struct.pack("<Q", len(chunk_records))
        + chunk_records
    )
    chunk = _mcap_record(0x06, chunk_body)
    footer = _mcap_record(0x02, struct.pack("<QQI", 0, 0, 0))
    raw = MCAP_MAGIC + header + chunk + footer + MCAP_MAGIC
    if truncate:
        return raw[:-12]
    return raw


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


def test_workflow_runs_go1_g1_t1_matrix_without_continue_on_error():
    job = _workflow()["jobs"]["system-test"]
    assert job["strategy"]["fail-fast"] is False
    assert job["strategy"]["matrix"]["robot"] == ["go1", "g1", "t1"]

    steps = job["steps"]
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

    verify = by_name["Run verify-action with the gazebo simulator and robot"]
    assert "continue-on-error" not in verify
    assert verify["with"]["sim"] == "gazebo"
    assert verify["with"]["robot"] == "${{ matrix.robot }}"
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
    assert "${{ matrix.robot }}" in report["with"]["artifact-name"]

    final = by_name["Verify report output and record summary"]
    assert final["if"] == "${{ !cancelled() }}"
    assert final["env"]["EXPECTED_ROBOT"] == "${{ matrix.robot }}"
    assert "tools/verify_system_test_report.py" in final["run"]


@pytest.mark.parametrize(
    ("requested", "expected_rc", "expected_default"),
    [
        ("", 0, True),
        ("   \t  ", 0, True),
        (
            "  ghcr.io/living-proof-labs/livingproof-gazebo:17.8.3@sha256:"
            + "ab" * 32
            + "  ",
            0,
            False,
        ),
        ("ghcr.io/living-proof-labs/livingproof-gazebo:latest", 1, False),
        ("ghcr.io/living-proof-labs/livingproof-gazebo:17.8.3", 1, False),
        (
            "ghcr.io/living-proof-labs/livingproof-gazebo:17.8.3@sha256:"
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
    output_file = tmp_path / "github_output"
    output_file.touch()
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            "PATH": os.environ["PATH"],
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
        assert (
            output_file.read_text(encoding="utf-8").strip() == f"image-ref={expected}"
        )


def _write_report_fixture(
    tmp_path: Path,
    *,
    run_id: str = "019d0000-0000-7000-8000-000000000001",
    sim_name: str = "gazebo",
    robot_name: str = "go1",
    runs_value: object = None,
    manifest_outcome: str | None = "PASS",
    stop_outcome: str | None = None,
    verdict: str = "PASS",
    include_mcap: bool = True,
    mcap_bytes: bytes | None = None,
) -> tuple[Path, Path]:
    report_dir = tmp_path / "report"
    run_dir = report_dir / "runs" / run_id
    run_dir.mkdir(parents=True)
    (report_dir / ".nojekyll").write_text("", encoding="utf-8")
    (report_dir / "index.html").write_text(
        '<div id="runs-list"></div><div id="run-detail"></div>', encoding="utf-8"
    )
    (report_dir / "index.json").write_text(
        json.dumps({"runs": [{"id": run_id}] if runs_value is None else runs_value}),
        encoding="utf-8",
    )

    artifacts: list[dict[str, str]] = []
    if include_mcap:
        obs_path = (
            run_dir
            / "trials"
            / "gazebo-hallway-open"
            / "observation"
            / "sim-observations.mcap"
        )
        obs_path.parent.mkdir(parents=True)
        obs_path.write_bytes(
            _build_mcap_bytes([0, 20_000_000, 40_000_000])
            if mcap_bytes is None
            else mcap_bytes
        )
        artifacts.append(
            {
                "role": "observation",
                "path": "trials/gazebo-hallway-open/observation/sim-observations.mcap",
            }
        )

    if manifest_outcome is not None:
        manifest_path = run_dir / "evidence-manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "trial": {
                        "name": "gazebo-hallway-open",
                        "outcome": manifest_outcome,
                    }
                }
            ),
            encoding="utf-8",
        )
        artifacts.append(
            {"role": "evidence-manifest", "path": "evidence-manifest.json"}
        )

    if stop_outcome is not None:
        stop_path = run_dir / "stop.json"
        stop_path.write_text(
            json.dumps(
                {
                    "outcome": stop_outcome,
                    "trial": {"name": "gazebo-hallway-open"},
                }
            ),
            encoding="utf-8",
        )
        artifacts.append({"role": "stop-record", "path": "stop.json"})

    run_doc = {
        "id": run_id,
        "verdict": verdict,
        "provenance": {
            "simulator": {
                "name": sim_name,
                "distribution": "livingproof-sim-gazebo",
                "version": "2.4.0",
                "entry_point": "livingproof_sim_gazebo.simulator:GazeboSimulator",
            },
            "robot": {"name": robot_name},
        },
        "artifacts": artifacts,
    }
    run_json = tmp_path / "run.json"
    run_json.write_text(json.dumps(run_doc), encoding="utf-8")
    (run_dir / "run.json").write_text(json.dumps(run_doc), encoding="utf-8")
    return report_dir, run_json


def _run_verify_step(
    tmp_path: Path,
    report_dir: Path,
    run_json: Path,
    *,
    run_id: str = "019d0000-0000-7000-8000-000000000001",
    expected_robot: str = "go1",
    verify_outcome: str = "success",
    verdict: str = "PASS",
) -> tuple[subprocess.CompletedProcess[str], str]:
    summary = tmp_path / "summary.md"
    result = subprocess.run(
        [sys.executable, str(VERIFY_SCRIPT)],
        env={
            "PATH": os.environ["PATH"],
            "EXPECTED_ROBOT": expected_robot,
            "IMAGE_REF": _workflow()["env"]["DEFAULT_IMAGE_REF"],
            "WHEEL_NAME": "livingproof_sim_gazebo-2.4.0-py3-none-any.whl",
            "WHEEL_SHA256": "0" * 64,
            "VERIFIER_VERSION": "20.14.2",
            "VERIFY_OUTCOME": verify_outcome,
            "RUN_ID": run_id,
            "RUN_JSON": str(run_json),
            "VERDICT": verdict,
            "REPORT_DIR": str(report_dir),
            "REPORT_ARTIFACT": f"gazebo-system-test-report-{expected_robot}-1-1",
            "RESULTS_ARTIFACT_ID": "99",
            "GITHUB_STEP_SUMMARY": str(summary),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    return result, summary.read_text(encoding="utf-8") if summary.exists() else ""


@pytest.mark.parametrize("robot", ["go1", "g1", "t1"])
def test_verify_report_passes_for_each_robot_with_valid_mcap(tmp_path, robot):
    report_dir, run_json = _write_report_fixture(
        tmp_path / robot, robot_name=robot, manifest_outcome="PASS", verdict="PASS"
    )
    result, summary = _run_verify_step(
        tmp_path / robot, report_dir, run_json, expected_robot=robot
    )
    assert result.returncode == 0, result.stderr
    assert f"- Robot: `{robot}`" in summary
    assert "- Trial outcome: `PASS`" in summary
    assert "- Verdict: `PASS`" in summary
    assert (
        "- Observation MCAPs verified: `True` (sim-observations.mcap (3 msgs))"
        in summary
    )


def test_verify_report_fails_on_failed_verify_step_or_trial_while_keeping_diagnostics(
    tmp_path,
):
    # 1. Verify step failed even if files look okay
    d1, r1 = _write_report_fixture(tmp_path / "verify_fail")
    res1, sum1 = _run_verify_step(
        tmp_path / "verify_fail", d1, r1, verify_outcome="failure"
    )
    assert res1.returncode != 0
    assert "verify-action step outcome" in res1.stderr
    assert "- Verify step outcome: `failure`" in sum1
    assert "#### Failures" in sum1

    # 2. Failed trial manifest + FAIL verdict
    d2, r2 = _write_report_fixture(
        tmp_path / "trial_fail", manifest_outcome="FAIL", verdict="FAIL"
    )
    res2, sum2 = _run_verify_step(tmp_path / "trial_fail", d2, r2, verdict="FAIL")
    assert res2.returncode != 0
    assert "trial outcome" in res2.stderr
    assert "verdict" in res2.stderr
    assert "- Trial outcome: `FAIL`" in sum2
    assert "- Verdict: `FAIL`" in sum2

    # 3. ERROR stop record + INCONCLUSIVE verdict (must NOT exit 0)
    d3, r3 = _write_report_fixture(
        tmp_path / "stop_err",
        manifest_outcome=None,
        stop_outcome="ERROR",
        verdict="INCONCLUSIVE",
    )
    res3, sum3 = _run_verify_step(tmp_path / "stop_err", d3, r3, verdict="INCONCLUSIVE")
    assert res3.returncode != 0
    assert "ERROR" in res3.stderr
    assert "INCONCLUSIVE" in res3.stderr
    assert "- Trial outcome: `ERROR`" in sum3

    # 4. Neither manifest nor stop record present (must NOT exit 0)
    d4, r4 = _write_report_fixture(
        tmp_path / "no_outcome", manifest_outcome=None, stop_outcome=None
    )
    res4, sum4 = _run_verify_step(tmp_path / "no_outcome", d4, r4)
    assert res4.returncode != 0
    assert "neither an evidence-manifest nor a stop-record" in res4.stderr
    assert "- Trial outcome: `missing`" in sum4


@pytest.mark.parametrize(
    ("label", "include_mcap", "mcap_bytes", "expected_error"),
    [
        ("missing", False, None, "missing observation MCAP"),
        ("empty", True, b"", "too small"),
        ("garbage", True, b"not-an-mcap-file-at-all", "invalid MCAP magic"),
        (
            "truncated",
            True,
            _build_mcap_bytes([0, 20_000_000], truncate=True),
            "invalid MCAP magic",
        ),
        (
            "bad-crc",
            True,
            _build_mcap_bytes([0, 20_000_000], corrupt_crc=True),
            "CRC32 mismatch",
        ),
        (
            "single-message",
            True,
            _build_mcap_bytes([0]),
            "fewer than 2 messages",
        ),
        (
            "non-increasing-time",
            True,
            _build_mcap_bytes([10_000_000, 10_000_000]),
            "do not increase",
        ),
        (
            "decreasing-time",
            True,
            _build_mcap_bytes([20_000_000, 10_000_000]),
            "decreased",
        ),
    ],
)
def test_verify_report_rejects_unreadable_or_invalid_mcap_while_keeping_diagnostics(
    tmp_path, label, include_mcap, mcap_bytes, expected_error
):
    case_dir = tmp_path / label
    report_dir, run_json = _write_report_fixture(
        case_dir, include_mcap=include_mcap, mcap_bytes=mcap_bytes
    )
    result, summary = _run_verify_step(case_dir, report_dir, run_json)
    assert result.returncode != 0
    assert expected_error in result.stderr
    assert "- Observation MCAPs verified: `False`" in summary
    assert "#### Failures" in summary


def test_verify_report_step_rejects_wrong_simulator_robot_or_index(tmp_path):
    report_dir, run_json = _write_report_fixture(tmp_path / "sim", sim_name="mock")
    result, _ = _run_verify_step(tmp_path / "sim", report_dir, run_json)
    assert result.returncode != 0
    assert "gazebo" in result.stderr

    report_dir_rob, run_json_rob = _write_report_fixture(
        tmp_path / "rob", robot_name="go1"
    )
    result_rob, _ = _run_verify_step(
        tmp_path / "rob", report_dir_rob, run_json_rob, expected_robot="g1"
    )
    assert result_rob.returncode != 0
    assert "g1" in result_rob.stderr

    report_dir_bad, run_json_bad = _write_report_fixture(
        tmp_path / "idx", runs_value="bad"
    )
    result_bad, _ = _run_verify_step(tmp_path / "idx", report_dir_bad, run_json_bad)
    assert result_bad.returncode != 0
    assert "index.json" in result_bad.stderr


@pytest.mark.parametrize(
    ("label", "mcap_bytes", "expected_error"),
    [
        (
            "free-fall-through-floor",
            _build_mcap_bytes(
                [0, 20_000_000, 40_000_000],
                positions=[[0.0, 0.0, 0.755], [0.03, 0.0, -5.0], [0.07, 0.01, -121.9]],
                contacts_per_step=[[], [], []],
            ),
            "min base z",
        ),
        (
            "zero-contacts",
            _build_mcap_bytes(
                [0, 20_000_000, 40_000_000],
                positions=[[0.0, 0.0, 0.75], [1.0, 0.0, 0.75], [2.0, 0.0, 0.75]],
                contacts_per_step=[[], [], []],
            ),
            "0 contact steps",
        ),
        (
            "no-horizontal-motion",
            _build_mcap_bytes(
                [0, 20_000_000, 40_000_000],
                positions=[[0.0, 0.0, 0.75], [0.02, 0.0, 0.75], [0.07, 0.01, 0.75]],
            ),
            "horizontal displacement",
        ),
        (
            "missing-base-pose",
            _build_mcap_bytes(
                [0, 20_000_000, 40_000_000],
                include_physical_values=False,
            ),
            "no simulator base_pose samples",
        ),
    ],
)
def test_verify_report_rejects_physically_invalid_trial_even_on_pass_verdict(
    tmp_path, label, mcap_bytes, expected_error
):
    case_dir = tmp_path / label
    report_dir, run_json = _write_report_fixture(
        case_dir,
        robot_name="g1",
        manifest_outcome="PASS",
        verdict="PASS",
        mcap_bytes=mcap_bytes,
    )
    result, summary = _run_verify_step(
        case_dir, report_dir, run_json, expected_robot="g1"
    )
    assert result.returncode != 0
    assert expected_error in result.stderr
    assert "#### Failures" in summary
