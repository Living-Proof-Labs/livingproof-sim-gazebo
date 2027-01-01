# SPDX-License-Identifier: Apache-2.0
"""Helpers for the manual Gazebo scenario verification workflow and previews.

Pure standard library so the workflow can run it directly on the GitHub Actions
host or inside the pinned livingproof-gazebo image without adding dependencies.
"""

from __future__ import annotations

import argparse
import html
import importlib.metadata
import io
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

API = "https://api.github.com"
SCENARIO_CONFIGS_GROUP = "livingproof.robot_scenarios"
ROBOTS = ("g1", "go1", "t1")
BASE_PREVIEW_URL = "https://docs.livingprooflabs.com/livingproof-sim-gazebo"
SAFE_NAME_RE = re.compile(r"^[a-z][a-z0-9-]*$")
BAD_TEXT_RE = re.compile(r"[\s\x00-\x1f\x7f]")
VERSION_RE = re.compile(r"^[^\s@\x00-\x1f\x7f]+$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")
POS_INT_RE = re.compile(r"^[1-9][0-9]*$")
DISPATCH_DIR_RE = re.compile(r"^[1-9][0-9]*-[1-9][0-9]*$")
IMAGE_REF_RE = re.compile(
    r"^ghcr\.io/[a-z0-9._/-]+:[0-9]+\.[0-9]+\.[0-9]+@sha256:[0-9a-f]{64}\Z"
)
MAX_PRIOR_DISPATCHES = 19
MAX_PRIOR_FILES = 5000
MAX_PRIOR_BYTES = 250 * 1024 * 1024
MAX_RUNS_JSON_BYTES = 5 * 1024 * 1024
PAGE_SIZE = 100
MAX_PAGES = 10
LANE_STATUSES = ("recorded", "error", "missing")


class ScenarioPreviewError(RuntimeError):
    """Raised when scenario selection, config export, or preview assembly fails."""


class _NoAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            new_req.remove_header("Authorization")
        return new_req


_OPENER = urllib.request.build_opener(_NoAuthRedirectHandler)


def _github_request(url: str, token: str) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "livingproof-sim-gazebo-scenarios",
        },
    )
    with _OPENER.open(req, timeout=30) as resp:
        return resp.read()


def make_client(token: str) -> tuple[Callable[[str], Any], Callable[[str], bytes]]:
    def get_json(url: str) -> Any:
        return json.loads(_github_request(url, token).decode("utf-8"))

    def get_bytes(url: str) -> bytes:
        return _github_request(url, token)

    return get_json, get_bytes


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ScenarioPreviewError(f"Duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _reject_constant(token: str) -> Any:
    raise ScenarioPreviewError(f"Non-finite JSON constant {token!r} is not allowed.")


def _check_finite_numbers(value: Any, path: str) -> Any:
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        try:
            as_float = float(value)
        except OverflowError as exc:
            raise ScenarioPreviewError(
                f"Integer out of IEEE 754 range at {path}."
            ) from exc
        if not math.isfinite(as_float):
            raise ScenarioPreviewError(f"Non-finite number at {path}.")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ScenarioPreviewError(f"Non-finite number at {path}.")
        return value
    if isinstance(value, list):
        return [
            _check_finite_numbers(item, f"{path}[{i}]") for i, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        checked: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ScenarioPreviewError(f"Non-string JSON key {k!r} at {path}.")
            checked[k] = _check_finite_numbers(v, f"{path}.{k}")
        return checked
    raise ScenarioPreviewError(f"Unsupported JSON value at {path}.")


def validate_envelope(scenario_id: str, config: Any) -> dict[str, Any]:
    """Validate the minimal robot scenario config envelope."""
    if not SAFE_NAME_RE.fullmatch(scenario_id):
        raise ScenarioPreviewError(f"Invalid scenario identifier {scenario_id!r}.")
    if not isinstance(config, dict):
        raise ScenarioPreviewError(
            f"Scenario config {scenario_id!r} must be a JSON object."
        )
    _check_finite_numbers(config, scenario_id)
    fmt = config.get("format")
    if not isinstance(fmt, str) or not fmt or BAD_TEXT_RE.search(fmt):
        raise ScenarioPreviewError(
            f"Scenario config {scenario_id!r} must include a valid string 'format'."
        )
    trial = config.get("trial")
    if not isinstance(trial, dict):
        raise ScenarioPreviewError(
            f"Scenario config {scenario_id!r} must include object 'trial'."
        )
    if "scenario" in trial:
        declared = trial["scenario"]
        if not isinstance(declared, str) or not declared:
            raise ScenarioPreviewError(
                f"Scenario config {scenario_id!r} has invalid 'trial.scenario'."
            )
        if "@" in declared:
            base, version = declared.split("@", 1)
            if base != scenario_id or not VERSION_RE.fullmatch(version):
                raise ScenarioPreviewError(
                    f"Scenario config {scenario_id!r} declares mismatched scenario {declared!r}."
                )
        elif declared != scenario_id:
            raise ScenarioPreviewError(
                f"Scenario config {scenario_id!r} declares mismatched scenario {declared!r}."
            )
    return config


def _world_label(config: Mapping[str, Any]) -> str:
    trial = config.get("trial")
    if not isinstance(trial, Mapping):
        return ""
    world = trial.get("world")
    if isinstance(world, Mapping):
        world_id = str(world.get("id") or "")
        version = str(world.get("version") or "")
        if world_id and version:
            return f"{world_id}@{version}"
        return world_id
    return str(world or "")


def load_packaged_configs(robot: str) -> dict[str, dict[str, Any]]:
    """Read and validate scenario configs from the installed robot entry point."""
    if robot not in ROBOTS:
        listed = ", ".join(ROBOTS)
        raise ScenarioPreviewError(
            f"Unknown robot {robot!r}. Supported robots: {listed}."
        )
    matches = list(
        importlib.metadata.entry_points(group=SCENARIO_CONFIGS_GROUP, name=robot)
    )
    if len(matches) != 1:
        raise ScenarioPreviewError(
            f"Expected exactly one {SCENARIO_CONFIGS_GROUP!r} entry point for {robot!r}, "
            f"found {len(matches)}."
        )
    provider = matches[0].load()
    root = provider()
    if not root.is_dir():
        raise ScenarioPreviewError(
            f"Scenario config directory for {robot!r} does not exist."
        )
    root_path = Path(str(root)) if isinstance(root, Path) else None
    configs: dict[str, dict[str, Any]] = {}
    for child in sorted(root.iterdir(), key=lambda item: item.name):
        name = child.name
        if (
            not name
            or name in {".", ".."}
            or "/" in name
            or "\\" in name
            or "\x00" in name
        ):
            raise ScenarioPreviewError(
                f"Unsafe entry name {name!r} in scenario directory."
            )
        if not name.endswith(".json"):
            continue
        stem = name[:-5]
        if not SAFE_NAME_RE.fullmatch(stem):
            raise ScenarioPreviewError(f"Invalid packaged scenario filename {name!r}.")
        if root_path is not None:
            candidate = root_path / name
            if candidate.is_symlink() or not candidate.is_file():
                raise ScenarioPreviewError(
                    f"Refusing non-regular scenario file {name!r}."
                )
            resolved = candidate.resolve()
            if resolved.parent != root_path.resolve():
                raise ScenarioPreviewError(
                    f"Scenario file {name!r} escapes config directory."
                )
            raw = candidate.read_text(encoding="utf-8")
        else:
            if not child.is_file():
                raise ScenarioPreviewError(
                    f"Refusing non-file scenario resource {name!r}."
                )
            raw = child.read_text(encoding="utf-8")
        parsed = json.loads(
            raw,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
        configs[stem] = validate_envelope(stem, parsed)
    if not configs:
        raise ScenarioPreviewError(f"No packaged scenario configs found for {robot!r}.")
    return configs


def select_robots(requested: str) -> list[str]:
    """Return all supported robots for blank input or validate one requested ID."""
    selected = requested.strip()
    if not selected:
        return list(ROBOTS)
    if selected not in ROBOTS:
        listed = ", ".join(ROBOTS)
        raise ScenarioPreviewError(
            f"Unknown robot {selected!r}. Supported robots: {listed}."
        )
    return [selected]


def select_lanes(
    robot_filter: str,
    scenario_filter: str,
    *,
    loader: Callable[[str], Mapping[str, dict[str, Any]]] = load_packaged_configs,
) -> list[dict[str, str]]:
    """Build sorted robot x scenario matrix entries from packaged configs."""
    robots = select_robots(robot_filter)
    requested_scenario = scenario_filter.strip()
    lanes: list[dict[str, str]] = []
    available_scenarios: set[str] = set()
    for robot in robots:
        configs = loader(robot)
        available_scenarios.update(configs)
        for scenario_id in sorted(configs):
            if requested_scenario and scenario_id != requested_scenario:
                continue
            lanes.append(
                {
                    "robot": robot,
                    "scenario": scenario_id,
                    "world": _world_label(configs[scenario_id]),
                }
            )
    if not lanes:
        listed = ", ".join(sorted(available_scenarios))
        raise ScenarioPreviewError(
            f"No lanes matched robot={robot_filter!r} scenario={scenario_filter!r}. "
            f"Available scenarios: {listed}."
        )
    return lanes


def apply_lane_timeout(
    lanes: list[dict[str, Any]],
    *,
    event_name: str,
    timeout: str = "",
    lane: str = "",
) -> list[dict[str, Any]]:
    """Lower one selected lane's job timeout for a manual dispatch only."""
    result = [dict(entry) for entry in lanes]
    if event_name != "workflow_dispatch":
        return result
    timeout = timeout.strip()
    lane = lane.strip()
    if not timeout and not lane:
        return result
    if not timeout or not lane:
        raise ScenarioPreviewError(
            "Set both lane-timeout-minutes and lane-timeout-lane, or leave both blank."
        )
    if not POS_INT_RE.fullmatch(timeout):
        raise ScenarioPreviewError(
            "lane-timeout-minutes must be a positive whole number of minutes."
        )
    minutes = int(timeout)
    for entry in result:
        if f"{entry['robot']}/{entry['scenario']}" != lane:
            continue
        default = (
            45
            if entry["robot"] == "g1"
            and entry["scenario"].startswith(("walk-ramp-", "hold-ramp-"))
            else 30
        )
        if minutes > default:
            raise ScenarioPreviewError(
                f"lane-timeout-minutes cannot exceed the default {default} minutes for {lane}."
            )
        entry["timeout_minutes"] = minutes
        return result
    raise ScenarioPreviewError(
        f"lane-timeout-lane {lane!r} is not one of the selected lanes. Use robot/scenario."
    )


def prepare_gazebo_config(
    robot: str, scenario_id: str, config: Mapping[str, Any]
) -> dict[str, Any]:
    """Copy a packaged scenario config and label trial.name for Gazebo."""
    prepared = json.loads(json.dumps(config))
    trial = prepared["trial"]
    existing_name = trial.get("name")
    mujoco_prefix = f"{robot}-mujoco-"
    if isinstance(existing_name, str) and existing_name.startswith(mujoco_prefix):
        trial["name"] = f"{robot}-gazebo-{existing_name[len(mujoco_prefix) :]}"
    elif not existing_name:
        trial["name"] = f"{robot}-gazebo-{scenario_id}"
    return prepared


def _write_github_output(path: Path | None, values: Mapping[str, str]) -> None:
    lines = "".join(f"{key}={value}\n" for key, value in values.items())
    if path is not None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(lines)
    else:
        sys.stdout.write(lines)


def _paginate(
    get_json: Callable[[str], Any], url: str, key: str | None = None
) -> list[Any]:
    sep = "&" if "?" in url else "?"
    items: list[Any] = []
    for page in range(1, MAX_PAGES + 1):
        payload = get_json(f"{url}{sep}per_page={PAGE_SIZE}&page={page}")
        batch = payload if key is None else payload.get(key, [])
        items.extend(batch)
        if len(batch) < PAGE_SIZE:
            return items
    raise ScenarioPreviewError(f"Too many pages returned from {url}.")


def should_publish_scenario_preview(
    repo: str,
    run_id: str,
    conclusion: str,
    get_json: Callable[[str], Any],
) -> bool:
    """Publish successful or failed scenario runs, and cancelled runs with an overlay."""
    if conclusion in {"success", "failure"}:
        return True
    if conclusion != "cancelled":
        return False
    if not POS_INT_RE.fullmatch(run_id):
        raise ScenarioPreviewError(f"Invalid workflow run ID {run_id!r}.")
    artifacts = _paginate(
        get_json,
        f"{API}/repos/{repo}/actions/runs/{run_id}/artifacts?name=pr-preview-reports",
        "artifacts",
    )
    for artifact in artifacts:
        if not isinstance(artifact, Mapping):
            continue
        if (
            artifact.get("name") != "pr-preview-reports"
            or artifact.get("expired") is not False
        ):
            continue
        workflow_run = artifact.get("workflow_run")
        if isinstance(workflow_run, Mapping) and str(workflow_run.get("id")) != run_id:
            continue
        return True
    return False


def find_open_pr_number(
    repo: str, head_sha: str, get_json: Callable[[str], Any]
) -> int | None:
    """Return the lowest open same-repository PR number whose head equals head_sha."""
    if not SHA_RE.fullmatch(head_sha):
        raise ScenarioPreviewError(f"Invalid commit SHA {head_sha!r}.")
    pulls = _paginate(get_json, f"{API}/repos/{repo}/pulls?state=open")
    matching = sorted(
        pr["number"]
        for pr in pulls
        if isinstance(pr.get("number"), int)
        and (pr.get("head") or {}).get("sha") == head_sha
        and ((pr.get("head") or {}).get("repo") or {}).get("full_name") == repo
    )
    return matching[0] if matching else None


def _assert_no_symlinks(root: Path) -> None:
    if root.is_symlink() or not root.is_dir():
        raise ScenarioPreviewError(f"Expected a real directory: {root}")
    for entry in root.rglob("*"):
        if entry.is_symlink():
            raise ScenarioPreviewError(f"Refusing symlink inside {entry}")


def merge_results(raw_dir: Path, merged_dir: Path) -> list[str]:
    """Merge per-lane ``runs/<id>/`` trees into one store; allows zero runs."""
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    target_runs = merged_dir / "runs"
    target_runs.mkdir(parents=True, exist_ok=True)
    if not raw_dir.exists():
        return []
    _assert_no_symlinks(raw_dir)
    found: dict[str, Path] = {}
    for run_json in sorted(raw_dir.glob("*/runs/*/run.json")):
        run_folder = run_json.parent
        _assert_no_symlinks(run_folder)
        run_id = run_folder.name
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
            raise ScenarioPreviewError(f"Unsafe run directory name {run_id!r}.")
        if run_id in found:
            raise ScenarioPreviewError(
                f"Duplicate run id {run_id!r} across downloaded artifacts."
            )
        found[run_id] = run_folder
    for run_id, source in sorted(found.items()):
        shutil.copytree(source, target_runs / run_id, symlinks=False)
    return sorted(found)


def _trial_outcome_from_run(run_path: Path, run_doc: Mapping[str, Any]) -> str:
    """Read trial outcome from evidence-manifest or stop-record inside run_path.parent."""
    artifacts = run_doc.get("artifacts")
    if not isinstance(artifacts, list):
        return ""
    run_root = run_path.parent.resolve()
    for role, key_path in (
        ("evidence-manifest", ("trial", "outcome")),
        ("stop-record", ("outcome",)),
    ):
        for item in artifacts:
            if not isinstance(item, dict) or item.get("role") != role:
                continue
            rel = item.get("path")
            if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
                continue
            posix = PurePosixPath(rel)
            win = PureWindowsPath(rel)
            if (
                posix.is_absolute()
                or win.is_absolute()
                or win.drive
                or ".." in posix.parts
            ):
                continue
            candidate = run_path.parent / Path(*posix.parts)
            symlink = False
            for part in (candidate, *candidate.parents):
                if part == run_path.parent:
                    break
                if part.is_symlink():
                    symlink = True
                    break
            if symlink:
                continue
            resolved = candidate.resolve()
            if run_root not in resolved.parents or not resolved.is_file():
                continue
            try:
                doc = json.loads(resolved.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            value: Any = doc
            for part in key_path:
                value = value.get(part) if isinstance(value, dict) else None
            if isinstance(value, str) and value:
                return value
    return ""


def _is_safe_https_url(value: Any) -> bool:
    if not isinstance(value, str) or not value or BAD_TEXT_RE.search(value):
        return False
    if any(ch in value for ch in "<>[]()\\") or any(
        0x80 <= ord(ch) <= 0x9F for ch in value
    ):
        return False
    parsed = urllib.parse.urlsplit(value)
    try:
        _ = parsed.port
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and bool(parsed.hostname)
        and parsed.username is None
        and parsed.password is None
    )


def _provenance_name(doc: Mapping[str, Any], field: str) -> str:
    provenance = doc.get("provenance")
    if not isinstance(provenance, Mapping):
        return ""
    section = provenance.get(field)
    if not isinstance(section, Mapping):
        return ""
    value = section.get("name")
    return value if isinstance(value, str) else ""


def _provenance_image(doc: Mapping[str, Any]) -> tuple[str, str, str]:
    provenance = doc.get("provenance")
    if not isinstance(provenance, Mapping):
        return "", "", ""
    image = provenance.get("image")
    if not isinstance(image, Mapping):
        return "", "", ""
    version = image.get("version")
    ref = image.get("ref")
    digest = image.get("digest")
    return (
        version if isinstance(version, str) else "",
        ref if isinstance(ref, str) else "",
        digest if isinstance(digest, str) else "",
    )


def record_lane(
    *,
    robot: str,
    scenario: str,
    world: str,
    verify_outcome: str,
    run_id: str,
    run_json: str,
    verdict: str,
    job_url: str,
    output_dir: Path,
    expected_image_ref: str | None = None,
) -> dict[str, Any]:
    """Build and write an explicit per-lane outcome record."""
    if robot not in ROBOTS:
        raise ScenarioPreviewError(f"Unknown robot {robot!r}.")
    if not SAFE_NAME_RE.fullmatch(scenario):
        raise ScenarioPreviewError(f"Invalid scenario identifier {scenario!r}.")
    expected_image: str | None = None
    expected_version = ""
    expected_digest = ""
    if expected_image_ref is not None:
        expected_image = expected_image_ref.strip()
        if not IMAGE_REF_RE.fullmatch(expected_image):
            raise ScenarioPreviewError(
                f"Expected image ref must be a digest-pinned ghcr.io/<repo>:<x.y.z>@sha256:<64-hex> "
                f"reference, got {expected_image!r}."
            )
        ref_without_digest, expected_digest = expected_image.rsplit("@", 1)
        expected_version = ref_without_digest.rsplit(":", 1)[1]
    simulator_name = ""
    recorded_robot = ""
    resolved_verdict = verdict.strip()
    status = "error"
    reason = ""

    run_path = Path(run_json) if run_json.strip() else None
    if run_id.strip() and run_path is not None and run_path.is_file():
        try:
            doc = json.loads(run_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            doc = None
            reason = f"Could not parse run.json: {exc}"
        if not isinstance(doc, dict):
            status = "error"
            if not reason:
                reason = "run.json must contain a JSON object."
            if not resolved_verdict:
                resolved_verdict = "ERROR"
        else:
            simulator_name = _provenance_name(doc, "simulator")
            recorded_robot = _provenance_name(doc, "robot")
            doc_verdict = doc.get("verdict")
            if isinstance(doc_verdict, str) and doc_verdict:
                resolved_verdict = doc_verdict
            trial_outcome = _trial_outcome_from_run(run_path, doc)
            recorded_image_version, recorded_image_ref, recorded_image_digest = (
                _provenance_image(doc)
            )
            if simulator_name != "gazebo":
                status = "error"
                reason = (
                    f"Expected provenance.simulator.name == 'gazebo', "
                    f"got {simulator_name!r}."
                )
            elif recorded_robot != robot:
                status = "error"
                reason = (
                    f"Expected provenance.robot.name == {robot!r}, "
                    f"got {recorded_robot!r}."
                )
            elif expected_image is not None and (
                recorded_image_version != expected_version
                or recorded_image_ref != expected_image
                or recorded_image_digest != expected_digest
            ):
                status = "error"
                reason = (
                    f"Expected provenance.image version={expected_version!r} "
                    f"ref={expected_image!r} digest={expected_digest!r}, got "
                    f"version={recorded_image_version!r} "
                    f"ref={recorded_image_ref!r} digest={recorded_image_digest!r}."
                )
                if trial_outcome == "ERROR" or verify_outcome == "failure":
                    reason += (
                        f" Trial execution also failed "
                        f"(verify_outcome={verify_outcome or 'unknown'}, "
                        f"trial_outcome={trial_outcome or 'unknown'}); inspect the lane log."
                    )
                if not resolved_verdict:
                    resolved_verdict = "ERROR"
            elif trial_outcome == "ERROR" or verify_outcome == "failure":
                status = "error"
                reason = (
                    f"Trial execution failed (verify_outcome={verify_outcome or 'unknown'}, "
                    f"trial_outcome={trial_outcome or 'unknown'}); inspect the lane log."
                )
                if not resolved_verdict:
                    resolved_verdict = "ERROR"
            else:
                status = "recorded"
                if not resolved_verdict:
                    resolved_verdict = "UNKNOWN"
    elif verify_outcome in {"failure", "success"}:
        status = "error"
        resolved_verdict = "ERROR"
        reason = (
            f"verify-action did not record a run (outcome={verify_outcome}); "
            "inspect the lane workflow log for the failure or refusal reason."
        )
    else:
        status = "error"
        resolved_verdict = "ERROR"
        reason = (
            f"verify-action did not run (outcome={verify_outcome or 'missing'}); "
            "setup or tooling failed before execution."
        )

    record = {
        "robot": robot,
        "scenario": scenario,
        "world": world,
        "status": status,
        "simulator": simulator_name,
        "recorded_robot": recorded_robot,
        "run_id": run_id.strip(),
        "verdict": resolved_verdict,
        "reason": reason,
        "job_url": job_url.strip(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    dest = output_dir / f"{robot}-{scenario}.json"
    dest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def load_lanes(lanes_dir: Path | None) -> list[dict[str, Any]]:
    """Read and validate lane-status JSON records under ``lanes_dir``."""
    if lanes_dir is None or not lanes_dir.exists():
        return []
    _assert_no_symlinks(lanes_dir)
    rows: list[dict[str, Any]] = []
    for path in sorted(lanes_dir.rglob("*.json")):
        if not path.is_file():
            continue
        loaded = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
        if not isinstance(loaded, dict):
            raise ScenarioPreviewError(f"Lane record {path} must be a JSON object.")
        status = loaded.get("status")
        if status not in LANE_STATUSES:
            raise ScenarioPreviewError(
                f"Lane record {path} has invalid status {status!r}."
            )
        for field in (
            "robot",
            "scenario",
            "world",
            "status",
            "simulator",
            "recorded_robot",
            "run_id",
            "verdict",
            "reason",
            "job_url",
        ):
            if not isinstance(loaded.get(field), str):
                raise ScenarioPreviewError(f"Lane record {path} has invalid {field}.")
        rows.append(
            {
                "robot": str(loaded.get("robot") or ""),
                "scenario": str(loaded.get("scenario") or ""),
                "world": str(loaded.get("world") or ""),
                "status": status,
                "simulator": str(loaded.get("simulator") or ""),
                "recorded_robot": str(loaded.get("recorded_robot") or ""),
                "run_id": str(loaded.get("run_id") or ""),
                "verdict": str(
                    loaded.get("verdict") or ("" if status == "missing" else "UNKNOWN")
                ),
                "reason": str(loaded.get("reason") or ""),
                "job_url": str(loaded.get("job_url") or ""),
            }
        )
    rows.sort(key=lambda item: (item["robot"], item["scenario"]))
    return rows


def reconcile_lanes(
    planned: list[dict[str, Any]],
    lanes: list[dict[str, Any]],
    merged_runs: Path,
    *,
    download_failed: bool = False,
) -> list[dict[str, Any]]:
    """Account for exactly the planned lanes without inventing run results."""
    expected: dict[tuple[str, str], str] = {}
    if not isinstance(planned, list) or not planned:
        raise ScenarioPreviewError("Expected a nonempty planned lane list.")
    for entry in planned:
        if (
            not isinstance(entry, dict)
            or entry.get("robot") not in ROBOTS
            or not isinstance(entry.get("scenario"), str)
            or not SAFE_NAME_RE.fullmatch(entry["scenario"])
            or not isinstance(entry.get("world"), str)
        ):
            raise ScenarioPreviewError(f"Malformed planned lane: {entry!r}")
        key = (entry["robot"], entry["scenario"])
        if key in expected:
            raise ScenarioPreviewError(f"Duplicate planned lane {key!r}.")
        expected[key] = entry["world"]

    observed: dict[tuple[str, str], dict[str, Any]] = {}
    run_ids: set[str] = set()
    for lane in lanes:
        key = (lane["robot"], lane["scenario"])
        if key not in expected or lane["world"] != expected[key]:
            raise ScenarioPreviewError(f"Unexpected lane or world {key!r}.")
        if key in observed:
            raise ScenarioPreviewError(f"Duplicate lane record {key!r}.")
        if lane["status"] == "missing":
            raise ScenarioPreviewError(f"Unexpected synthetic lane receipt {key!r}.")
        run_id = lane["run_id"]
        if lane["status"] == "recorded" and (
            not run_id
            or lane["simulator"] != "gazebo"
            or lane["recorded_robot"] != key[0]
        ):
            raise ScenarioPreviewError(
                f"Recorded lane lacks valid run provenance: {key!r}."
            )
        if run_id:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
                raise ScenarioPreviewError(f"Unsafe run id {run_id!r}.")
            if run_id in run_ids:
                raise ScenarioPreviewError(f"Duplicate lane run id {run_id!r}.")
            run_ids.add(run_id)
        observed[key] = lane

    if run_ids and download_failed:
        raise ScenarioPreviewError("Results download failed for recorded runs.")
    actual = {path.parent.name for path in merged_runs.glob("*/run.json")}
    if actual != run_ids:
        raise ScenarioPreviewError(
            f"Merged result mismatch: missing {sorted(run_ids - actual)}, "
            f"unexpected {sorted(actual - run_ids)}."
        )

    for key, world in expected.items():
        if key not in observed:
            robot, scenario = key
            observed[key] = {
                "robot": robot,
                "scenario": scenario,
                "world": world,
                "status": "missing",
                "simulator": "",
                "recorded_robot": "",
                "run_id": "",
                "verdict": "",
                "reason": "No lane receipt; completion and verdict are unverified.",
                "job_url": "",
            }
    return [observed[key] for key in sorted(observed)]


def _validate_zip_member(name: str, target_root: Path, *, is_dir: bool) -> Path:
    if "\x00" in name or "\\" in name:
        raise ScenarioPreviewError(f"Unsafe path in archive: {name!r}")
    posix = PurePosixPath(name)
    win = PureWindowsPath(name)
    if posix.is_absolute() or win.is_absolute() or win.drive or ".." in posix.parts:
        raise ScenarioPreviewError(f"Unsafe path in archive: {name!r}")
    dest = (target_root / Path(*posix.parts)).resolve()
    if dest != target_root and target_root not in dest.parents:
        raise ScenarioPreviewError(f"Archive path escapes target: {name!r}")
    if not is_dir and dest == target_root:
        raise ScenarioPreviewError(f"Unsafe file path in archive: {name!r}")
    return dest


def extract_prior_dispatches(
    zip_bytes: bytes,
    output_dir: Path,
    *,
    exclude_dir: str,
    max_keep: int = MAX_PRIOR_DISPATCHES,
    max_files: int = MAX_PRIOR_FILES,
    max_bytes: int = MAX_PRIOR_BYTES,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Safely extract prior ``<run_id>-<attempt>/`` directories and their metadata."""
    output_root = output_dir.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    prior_meta: list[dict[str, Any]] = []
    available_dirs: set[str] = set()
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for info in zf.infolist():
            mode = info.external_attr >> 16
            file_type = stat.S_IFMT(mode)
            if stat.S_ISLNK(mode) or file_type not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ScenarioPreviewError(
                    f"Unsafe entry in prior artifact: {info.filename!r}"
                )
            posix = PurePosixPath(info.filename)
            if not posix.parts or ".." in posix.parts or posix.is_absolute():
                raise ScenarioPreviewError(
                    f"Unsafe path in prior artifact: {info.filename!r}"
                )
            if (
                posix.parts[0] == "runs.json"
                and len(posix.parts) == 1
                and not info.is_dir()
                and file_type != stat.S_IFDIR
            ):
                if info.file_size > MAX_RUNS_JSON_BYTES:
                    raise ScenarioPreviewError(
                        "Prior runs.json exceeds extraction size limit."
                    )
                chunks: list[bytes] = []
                read_total = 0
                with zf.open(info, "r") as src:
                    while chunk := src.read(65536):
                        read_total += len(chunk)
                        if read_total > MAX_RUNS_JSON_BYTES:
                            raise ScenarioPreviewError(
                                "Prior runs.json exceeds extraction size limit."
                            )
                        chunks.append(chunk)
                try:
                    loaded = json.loads(b"".join(chunks).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    loaded = []
                if isinstance(loaded, list):
                    prior_meta = [item for item in loaded if isinstance(item, dict)]
                continue
            top = posix.parts[0]
            if not DISPATCH_DIR_RE.fullmatch(top) or top == exclude_dir:
                continue
            available_dirs.add(top)

        def _sort_key(dirname: str) -> tuple[int, int]:
            rid, att = dirname.split("-", 1)
            return (int(rid), int(att))

        kept = sorted(available_dirs, key=_sort_key, reverse=True)[:max_keep]
        kept_set = set(kept)
        extracted_files = 0
        extracted_bytes = 0
        for info in zf.infolist():
            posix = PurePosixPath(info.filename)
            if not posix.parts or posix.parts[0] not in kept_set:
                continue
            mode = info.external_attr >> 16
            file_type = stat.S_IFMT(mode)
            is_dir = info.is_dir() or file_type == stat.S_IFDIR
            dest = _validate_zip_member(info.filename, output_root, is_dir=is_dir)
            if is_dir:
                dest.mkdir(parents=True, exist_ok=True)
            else:
                extracted_files += 1
                if extracted_files > max_files:
                    raise ScenarioPreviewError(
                        "Prior overlay exceeds file count limit."
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, dest.open("wb") as out:
                    while chunk := src.read(65536):
                        extracted_bytes += len(chunk)
                        if extracted_bytes > max_bytes:
                            raise ScenarioPreviewError(
                                "Prior overlay exceeds byte size limit."
                            )
                        out.write(chunk)

    by_dir: dict[str, dict[str, Any]] = {}
    for item in prior_meta:
        dirname = item.get("dir")
        rid = str(item.get("run_id") or "")
        att = str(item.get("run_attempt") or "")
        if (
            isinstance(dirname, str)
            and dirname in kept_set
            and POS_INT_RE.fullmatch(rid)
            and POS_INT_RE.fullmatch(att)
            and dirname == f"{rid}-{att}"
            and dirname not in by_dir
        ):
            raw_results = item.get("results")
            results = (
                [row for row in raw_results if isinstance(row, dict)]
                if isinstance(raw_results, list)
                else []
            )
            raw_lanes = item.get("lanes")
            lanes = (
                [row for row in raw_lanes if isinstance(row, dict)]
                if isinstance(raw_lanes, list)
                else []
            )
            by_dir[dirname] = {
                **item,
                "run_id": rid,
                "run_attempt": att,
                "results": results,
                "lanes": lanes,
            }
    for dirname in kept:
        if dirname not in by_dir:
            rid, att = dirname.split("-", 1)
            by_dir[dirname] = {
                "dir": dirname,
                "run_id": rid,
                "run_attempt": att,
                "filter": "unknown",
                "created_at": "",
                "run_url": "",
                "results": [],
                "lanes": [],
            }
    return [by_dir[dirname] for dirname in kept], kept


def _positive_int(value: Any, default: int) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return default


def find_prior_overlay_url(
    repo: str,
    workflow: str,
    artifact_name: str,
    head_sha: str,
    current_run_id: int,
    get_json: Callable[[str], Any],
    *,
    head_branch: str = "",
) -> str | None:
    """Return the download URL of the newest earlier unexpired overlay for exact head_sha."""
    branch_filter = head_branch.strip()
    encoded_wf = urllib.parse.quote(workflow, safe="")
    encoded_artifact = urllib.parse.quote(artifact_name, safe="")
    runs_url = (
        f"{API}/repos/{repo}/actions/workflows/{encoded_wf}/runs"
        f"?head_sha={head_sha}&status=success"
    )
    runs = _paginate(get_json, runs_url, "workflow_runs")
    eligible = [
        run
        for run in runs
        if isinstance(run, Mapping)
        and run.get("head_sha") == head_sha
        and (not branch_filter or run.get("head_branch") == branch_filter)
        and run.get("conclusion") == "success"
        and run.get("event") in {"workflow_dispatch", "pull_request"}
        and isinstance(run.get("head_repository"), Mapping)
        and run["head_repository"].get("full_name") == repo
        and isinstance(run.get("id"), int)
        and not isinstance(run.get("id"), bool)
        and 0 < run["id"] < current_run_id
    ]
    eligible.sort(
        key=lambda r: (r["id"], _positive_int(r.get("run_attempt"), 1)), reverse=True
    )
    for run in eligible:
        artifacts_url = (
            f"{API}/repos/{repo}/actions/runs/{run['id']}/artifacts"
            f"?name={encoded_artifact}"
        )
        artifacts = [
            item
            for item in _paginate(get_json, artifacts_url, "artifacts")
            if isinstance(item, Mapping)
            and item.get("name") == artifact_name
            and item.get("expired") is False
            and isinstance(item.get("id"), int)
            and not isinstance(item.get("id"), bool)
            and item["id"] > 0
        ]
        artifacts.sort(key=lambda a: a["id"], reverse=True)
        for item in artifacts:
            url = item.get("archive_download_url")
            if _is_safe_https_url(url):
                return url
    return None


def _read_manifest_for_entry(report_dir: Path, manifest_rel: Any) -> dict[str, Any]:
    if not isinstance(manifest_rel, str) or not manifest_rel:
        return {}
    if "\x00" in manifest_rel or "\\" in manifest_rel:
        return {}
    posix = PurePosixPath(manifest_rel)
    win = PureWindowsPath(manifest_rel)
    if posix.is_absolute() or win.is_absolute() or win.drive or ".." in posix.parts:
        return {}
    root = report_dir.resolve()
    candidate = report_dir / Path(*posix.parts)
    for part in (candidate, *candidate.parents):
        if part == report_dir:
            break
        if part.is_symlink():
            return {}
    resolved = candidate.resolve()
    if root not in resolved.parents or not resolved.is_file():
        return {}
    try:
        loaded = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _format_scenario_label(raw_scenario: Any) -> str:
    if isinstance(raw_scenario, Mapping):
        scenario_id = str(raw_scenario.get("id") or "")
        version = raw_scenario.get("version")
        if scenario_id and version:
            return f"{scenario_id}@{version}"
        return scenario_id
    return str(raw_scenario or "")


def _format_trial_label(raw_trial: Any) -> str:
    if isinstance(raw_trial, Mapping):
        return str(raw_trial.get("name") or "")
    return str(raw_trial or "")


def summarize_report_index(report_dir: Path) -> list[dict[str, str]]:
    """Extract verdict and provenance rows from a Reporter-assembled index.json."""
    index_path = report_dir / "index.json"
    if not index_path.is_file():
        raise ScenarioPreviewError(f"Assembled report missing index.json: {report_dir}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    runs = index.get("runs")
    if not isinstance(runs, list):
        raise ScenarioPreviewError("Assembled report index.json missing 'runs' list.")
    rows: list[dict[str, str]] = []
    for item in runs:
        if not isinstance(item, dict):
            continue
        manifest = _read_manifest_for_entry(report_dir, item.get("manifest"))
        simulator = _provenance_name(manifest, "simulator")
        robot = _provenance_name(manifest, "robot")
        if not manifest or simulator != "gazebo":
            raise ScenarioPreviewError(
                f"Run {item.get('id') or manifest.get('id')!r} recorded "
                f"simulator {simulator!r}, expected 'gazebo'."
            )
        raw_scenario = item.get("scenario")
        if raw_scenario is None:
            raw_scenario = manifest.get("scenario")
        raw_trial = item.get("trial")
        if raw_trial is None:
            raw_trial = manifest.get("trial")
        rows.append(
            {
                "id": str(item.get("id") or manifest.get("id") or ""),
                "robot": robot,
                "simulator": simulator,
                "trial": _format_trial_label(raw_trial),
                "scenario": _format_scenario_label(raw_scenario),
                "verdict": str(
                    item.get("verdict") or manifest.get("verdict") or "UNKNOWN"
                ),
            }
        )
    return rows


_INDEX_PAGE_STYLE = """    body {
      font-family: system-ui, -apple-system, sans-serif;
      max-width: 56rem;
      margin: 2.5rem auto;
      padding: 0 1.25rem;
      line-height: 1.55;
      color: #1f2328;
    }
    h1 { font-size: 1.5rem; margin-bottom: 0.25rem; }
    h2 { font-size: 1.125rem; margin: 0 0 0.25rem; }
    .meta { color: #57606a; font-size: 0.9rem; margin: 0 0 0.5rem; }
    .dispatch {
      border: 1px solid #d0d7de;
      border-radius: 6px;
      padding: 1rem 1.25rem;
      margin: 1rem 0;
    }
    ul { margin: 0.25rem 0 0; padding-left: 1.25rem; }
    a { color: #0969da; text-decoration: none; }
    a:hover { text-decoration: underline; }
    code { font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.9em; }"""


def _render_unrecorded_report(
    dest_dir: Path,
    *,
    repo: str,
    head_sha: str,
    run_id: str,
    run_attempt: str,
    lanes: list[dict[str, Any]],
) -> None:
    """Write a minimal static dispatch page when zero runs were recorded."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / ".nojekyll").write_text("", encoding="utf-8")
    (dest_dir / "index.json").write_text(
        json.dumps({"runs": []}, indent=2) + "\n", encoding="utf-8"
    )
    items = []
    for lane in lanes:
        robot = html.escape(lane["robot"])
        scenario = html.escape(lane["scenario"])
        world = html.escape(lane["world"])
        verdict = html.escape(lane["verdict"] or "NOT RECORDED")
        reason = html.escape(lane["reason"] or "No recorded run.")
        items.append(
            f"<li><code>{robot}</code> / <code>{scenario}</code> "
            f"(<code>{world}</code>): <strong>{verdict}</strong> &mdash; {reason}</li>"
        )
    listing = "<ul>\n" + "\n".join(items) + "\n</ul>" if items else "<p>No lanes.</p>"
    (dest_dir / "index.html").write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Gazebo Dispatch {html.escape(run_id)} (attempt {html.escape(run_attempt)})</title>
  <style>
{_INDEX_PAGE_STYLE}
  </style>
</head>
<body>
  <h1>Gazebo Scenario Dispatch {html.escape(run_id)} (attempt {html.escape(run_attempt)})</h1>
  <p class="meta">Repository: <code>{html.escape(repo)}</code> &middot; Commit: <code>{html.escape(head_sha[:12])}</code> &middot; <a href="../">&larr; Back to scenario dispatches</a></p>
  <p>No runs were recorded in this dispatch.</p>
  <section class="dispatch">
    <h2>Failed or unrecorded lanes</h2>
    {listing}
  </section>
</body>
</html>
""",
        encoding="utf-8",
    )


def render_preview_index(
    repo: str,
    head_sha: str,
    dispatches: list[dict[str, Any]],
    *,
    is_default_branch: bool = False,
) -> str:
    """Render an accessible static HTML index for all dispatches on one commit."""
    sections = []
    for entry in dispatches:
        dirname = html.escape(str(entry.get("dir") or ""))
        run_id = html.escape(str(entry.get("run_id") or ""))
        attempt = html.escape(str(entry.get("run_attempt") or ""))
        filt = html.escape(str(entry.get("filter") or "all"))
        created = html.escape(str(entry.get("created_at") or ""))
        run_url = str(entry.get("run_url") or "")
        link_html = (
            f' &middot; <a href="{html.escape(run_url, quote=True)}">workflow run</a>'
            if _is_safe_https_url(run_url)
            else ""
        )
        list_items: list[str] = []
        lanes = entry.get("lanes") or []
        if lanes:
            for lane in lanes:
                robot = html.escape(str(lane.get("robot") or ""))
                scenario = html.escape(str(lane.get("scenario") or ""))
                world = html.escape(str(lane.get("world") or ""))
                sim = html.escape(str(lane.get("simulator") or "—"))
                verdict = html.escape(str(lane.get("verdict") or "NOT RECORDED"))
                reason = str(lane.get("reason") or "")
                suffix = f" &mdash; {html.escape(reason)}" if reason else ""
                world_bit = f" (<code>{world}</code>)" if world else ""
                list_items.append(
                    f"<li><code>{robot}</code> / <code>{scenario}</code>{world_bit} "
                    f"[{sim}]: <strong>{verdict}</strong>{suffix}</li>"
                )
        else:
            for row in entry.get("results") or []:
                label = html.escape(
                    str(row.get("scenario") or row.get("trial") or row.get("id") or "")
                )
                verdict = html.escape(str(row.get("verdict") or "UNKNOWN"))
                list_items.append(
                    f"<li><code>{label}</code>: <strong>{verdict}</strong></li>"
                )
        items_html = (
            "<ul>\n" + "\n".join(list_items) + "\n</ul>"
            if list_items
            else "<p>No lanes listed.</p>"
        )
        sections.append(
            f'<section class="dispatch">\n'
            f'  <h2><a href="./{dirname}/">Dispatch {run_id} (attempt {attempt})</a></h2>\n'
            f'  <p class="meta">Filter: <code>{filt}</code> &middot; {created}{link_html}</p>\n'
            f"  {items_html}\n"
            f"</section>"
        )
    body = (
        "\n".join(sections)
        if sections
        else "<p>No scenario dispatches recorded yet.</p>"
    )
    escaped_repo = html.escape(repo)
    escaped_sha = html.escape(head_sha[:12])
    back_label = "Back to manual" if is_default_branch else "Back to PR manual preview"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Gazebo Scenario Verification Reports — {escaped_repo}</title>
  <style>
{_INDEX_PAGE_STYLE}
  </style>
</head>
<body>
  <h1>Gazebo Scenario Verification Reports</h1>
  <p class="meta">
    Commit <code>{escaped_sha}</code> &middot; <a href="../">&larr; {back_label}</a>
  </p>
  <p>
    Measured results from manual non-blocking Gazebo dispatches across packaged robot
    scenarios. Honest FAIL, UNSUPPORTED, or INCONCLUSIVE runs are recorded with their
    reason and are not a required PR gate. Setup, provenance, or unrecorded-lane errors
    fail this workflow.
  </p>
{body}
</body>
</html>
"""


def _md_code_cell(value: str) -> str:
    cleaned = (
        value.replace("\r", " ")
        .replace("\n", " ")
        .replace("|", "\\|")
        .replace("`", "'")
    )
    return f"`{cleaned}`"


def render_summary(
    *,
    head_sha: str,
    run_id: str,
    run_attempt: str,
    filter_label: str,
    results: list[dict[str, str]],
    lanes: list[dict[str, Any]],
    verify_result: str,
    base_preview_url: str,
    pr_number: str,
    run_url: str,
    is_default_branch: bool = False,
) -> str:
    """Render a Markdown summary for GITHUB_STEP_SUMMARY."""
    dirname = f"{run_id}-{run_attempt}"
    run_url_display = run_url if _is_safe_https_url(run_url) else "(unavailable)"
    lines = [
        "### Gazebo scenario verification",
        "",
        f"- Commit: `{head_sha}`",
        f"- Filter: {_md_code_cell(filter_label)}",
        f"- Verify matrix result: `{verify_result}`",
        f"- Workflow run: {run_url_display}",
        "",
    ]
    if is_default_branch:
        base = base_preview_url.rstrip("/")
        index_url = f"{base}/scenarios/"
        lines.extend(
            [
                f"- Main scenario report index (published after this run completes with valid accounting): {index_url}",
                f"- This dispatch report: {index_url}{dirname}/",
            ]
        )
        if pr_number and POS_INT_RE.fullmatch(pr_number):
            pr_index_url = f"{base}/pr/{pr_number}/scenarios/"
            lines.append(
                f"- Matching open PR preview index: {pr_index_url} "
                f"(report: {pr_index_url}{dirname}/)"
            )
        lines.append("")
    elif pr_number and POS_INT_RE.fullmatch(pr_number):
        base = base_preview_url.rstrip("/")
        index_url = f"{base}/pr/{pr_number}/scenarios/"
        lines.extend(
            [
                f"- PR preview index (published after this run completes with valid accounting): {index_url}",
                f"- This dispatch report: {index_url}{dirname}/",
                "",
            ]
        )
    else:
        lines.extend(
            [
                (
                    "- Preview: none (no open same-repository PR matched this commit, "
                    "and this dispatch was not on the default branch). The `pr-preview-reports` "
                    "artifact is retained for 14 days on this workflow run."
                ),
                "",
            ]
        )
    if lanes:
        lines.extend(
            [
                "| Robot | Scenario | World | Simulator | Status | Verdict | Run ID / Reason |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for lane in lanes:
            detail = lane["run_id"] or lane["reason"] or "—"
            lines.append(
                f"| {_md_code_cell(lane['robot'])} | {_md_code_cell(lane['scenario'])} | "
                f"{_md_code_cell(lane['world'])} | {_md_code_cell(lane['simulator'] or '—')} | "
                f"{_md_code_cell(lane['status'])} | {_md_code_cell(lane['verdict'] or 'NOT RECORDED')} | "
                f"{_md_code_cell(detail)} |"
            )
    else:
        lines.extend(
            [
                "| Robot | Scenario | Simulator | Verdict | Run ID |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        if results:
            for row in results:
                lines.append(
                    f"| {_md_code_cell(row['robot'])} | {_md_code_cell(row['scenario'])} | "
                    f"{_md_code_cell(row['simulator'])} | {_md_code_cell(row['verdict'])} | "
                    f"{_md_code_cell(row['id'])} |"
                )
        else:
            lines.append("| (none recorded) | — | — | — | — |")
    lines.extend(
        [
            "",
            (
                "Honest `FAIL`, `UNSUPPORTED`, or `INCONCLUSIVE` runs are recorded with "
                "their reason. Setup, provenance, or unrecorded-lane errors fail this workflow."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _format_filter_label(robot_filter: str, scenario_filter: str) -> str:
    parts = []
    if robot_filter.strip():
        parts.append(f"robot={robot_filter.strip()}")
    if scenario_filter.strip():
        parts.append(f"scenario={scenario_filter.strip()}")
    return ", ".join(parts) if parts else "all robots and packaged scenarios"


def assemble_preview(
    *,
    repo: str,
    workflow: str,
    artifact_name: str,
    head_sha: str,
    head_branch: str = "",
    run_id: str,
    run_attempt: str,
    robot_filter: str = "",
    scenario_filter: str = "",
    report_dir: Path | None,
    lanes_dir: Path | None = None,
    output_dir: Path,
    pr_number: str = "",
    base_preview_url: str = BASE_PREVIEW_URL,
    run_url: str = "",
    verify_result: str = "unknown",
    is_default_branch: bool = False,
    token: str = "",
    summary_file: Path | None = None,
    get_json: Callable[[str], Any] | None = None,
    get_bytes: Callable[[str], bytes] | None = None,
) -> dict[str, Any]:
    """Build a non-colliding preview overlay containing this and prior dispatches."""
    if not SHA_RE.fullmatch(head_sha):
        raise ScenarioPreviewError(f"Invalid commit SHA {head_sha!r}.")
    if not POS_INT_RE.fullmatch(run_id) or not POS_INT_RE.fullmatch(run_attempt):
        raise ScenarioPreviewError(
            f"Invalid run id/attempt: {run_id!r}/{run_attempt!r}."
        )
    lanes = load_lanes(lanes_dir)
    results: list[dict[str, str]] = []
    has_report = (
        report_dir is not None
        and report_dir.is_dir()
        and (report_dir / "index.html").is_file()
        and (report_dir / "index.json").is_file()
    )
    if has_report:
        assert report_dir is not None
        _assert_no_symlinks(report_dir)
        results = summarize_report_index(report_dir)
    elif not lanes:
        raise ScenarioPreviewError(
            "Neither an assembled report nor lane status records were provided."
        )

    dirname = f"{run_id}-{run_attempt}"
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prior_meta: list[dict[str, Any]] = []
    if (get_json is None or get_bytes is None) and token:
        get_json, get_bytes = make_client(token)
    if get_json is not None and get_bytes is not None:
        try:
            prior_url = find_prior_overlay_url(
                repo,
                workflow,
                artifact_name,
                head_sha,
                int(run_id),
                get_json,
                head_branch=head_branch,
            )
            if prior_url is not None:
                with tempfile.TemporaryDirectory(prefix="gazebo-prior-") as stage:
                    stage_dir = Path(stage)
                    staged_meta, kept = extract_prior_dispatches(
                        get_bytes(prior_url), stage_dir, exclude_dir=dirname
                    )
                    for kept_dir in kept:
                        src = stage_dir / kept_dir
                        if src.is_dir():
                            shutil.copytree(src, output_dir / kept_dir, symlinks=False)
                    prior_meta = staged_meta
                print(
                    f"Carried forward {len(kept)} prior dispatch(es) for {head_sha[:12]}."
                )
        except (
            urllib.error.URLError,
            zipfile.BadZipFile,
            zipfile.LargeZipFile,
            zlib.error,
            EOFError,
            RuntimeError,
            ValueError,
            ScenarioPreviewError,
            OSError,
        ) as exc:
            print(
                f"Warning: could not carry forward prior dispatches: {exc}",
                file=sys.stderr,
            )

    dispatch_dir = output_dir / dirname
    if has_report:
        assert report_dir is not None
        shutil.copytree(report_dir, dispatch_dir, symlinks=False)
    else:
        _render_unrecorded_report(
            dispatch_dir,
            repo=repo,
            head_sha=head_sha,
            run_id=run_id,
            run_attempt=run_attempt,
            lanes=lanes,
        )
    if lanes:
        (dispatch_dir / "lanes.json").write_text(
            json.dumps(lanes, indent=2) + "\n", encoding="utf-8"
        )

    filter_label = _format_filter_label(robot_filter, scenario_filter)
    current = {
        "dir": dirname,
        "run_id": run_id,
        "run_attempt": run_attempt,
        "commit": head_sha,
        "filter": filter_label,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_url": run_url,
        "results": results,
        "lanes": lanes,
    }
    dispatches = [current, *prior_meta]
    dispatches.sort(
        key=lambda item: (
            int(item.get("run_id") or 0),
            int(item.get("run_attempt") or 0),
        ),
        reverse=True,
    )
    (output_dir / "runs.json").write_text(
        json.dumps(dispatches, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "index.html").write_text(
        render_preview_index(
            repo,
            head_sha,
            dispatches,
            is_default_branch=is_default_branch,
        ),
        encoding="utf-8",
    )
    if summary_file is not None:
        summary = render_summary(
            head_sha=head_sha,
            run_id=run_id,
            run_attempt=run_attempt,
            filter_label=filter_label,
            results=results,
            lanes=lanes,
            verify_result=verify_result,
            base_preview_url=base_preview_url,
            pr_number=pr_number,
            run_url=run_url,
            is_default_branch=is_default_branch,
        )
        with summary_file.open("a", encoding="utf-8") as handle:
            handle.write(summary)
    return current


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    select_cmd = sub.add_parser(
        "select-lanes", help="Validate filters and emit robot x scenario matrix"
    )
    select_cmd.add_argument("--robot", default="")
    select_cmd.add_argument("--scenario", default="")
    select_cmd.add_argument("--github-output", type=Path, default=None)

    timeout_cmd = sub.add_parser(
        "lane-timeout",
        help="Build the lane matrix with an optional manual timeout override",
    )
    timeout_cmd.add_argument("--lanes", required=True)
    timeout_cmd.add_argument("--event-name", required=True)
    timeout_cmd.add_argument("--timeout", default="")
    timeout_cmd.add_argument("--lane", default="")
    timeout_cmd.add_argument("--github-output", type=Path, default=None)

    write_cmd = sub.add_parser(
        "write-config", help="Export one packaged robot scenario config to JSON"
    )
    write_cmd.add_argument("--robot", required=True)
    write_cmd.add_argument("--scenario", required=True)
    write_cmd.add_argument("--output-dir", type=Path, required=True)

    lane_cmd = sub.add_parser("record-lane", help="Record one lane outcome as JSON")
    lane_cmd.add_argument("--robot", required=True)
    lane_cmd.add_argument("--scenario", required=True)
    lane_cmd.add_argument("--world", default="")
    lane_cmd.add_argument("--verify-outcome", default="")
    lane_cmd.add_argument("--run-id", default="")
    lane_cmd.add_argument("--run-json", default="")
    lane_cmd.add_argument("--verdict", default="")
    lane_cmd.add_argument("--expected-image-ref", default=None)
    lane_cmd.add_argument("--job-url", default="")
    lane_cmd.add_argument("--output-dir", type=Path, required=True)

    pr_cmd = sub.add_parser(
        "find-pr", help="Find an open same-repo PR matching head SHA"
    )
    pr_cmd.add_argument("--repo", required=True)
    pr_cmd.add_argument("--head-sha", required=True)
    pr_cmd.add_argument("--github-output", type=Path, default=None)

    decision_cmd = sub.add_parser(
        "preview-decision",
        help="Decide whether a completed scenario run should publish a preview",
    )
    decision_cmd.add_argument("--repo", required=True)
    decision_cmd.add_argument("--run-id", required=True)
    decision_cmd.add_argument(
        "--conclusion",
        default=None,
        help="Workflow conclusion; read from the run when omitted",
    )
    decision_cmd.add_argument("--github-output", type=Path, default=None)

    merge_cmd = sub.add_parser("merge-results", help="Merge per-lane runs/ folders")
    merge_cmd.add_argument("--raw-dir", type=Path, required=True)
    merge_cmd.add_argument("--merged-dir", type=Path, required=True)
    merge_cmd.add_argument("--github-output", type=Path, default=None)

    preview_cmd = sub.add_parser(
        "assemble-preview", help="Assemble non-colliding preview overlay"
    )
    preview_cmd.add_argument("--repo", required=True)
    preview_cmd.add_argument("--workflow", default="scenarios.yml")
    preview_cmd.add_argument("--artifact", default="pr-preview-reports")
    preview_cmd.add_argument("--head-sha", required=True)
    preview_cmd.add_argument("--head-branch", default="")
    preview_cmd.add_argument("--run-id", required=True)
    preview_cmd.add_argument("--run-attempt", required=True)
    preview_cmd.add_argument("--robot-filter", default="")
    preview_cmd.add_argument("--scenario-filter", default="")
    preview_cmd.add_argument("--report-dir", type=Path, default=None)
    preview_cmd.add_argument("--lanes-dir", type=Path, default=None)
    preview_cmd.add_argument("--output-dir", type=Path, required=True)
    preview_cmd.add_argument("--pr-number", default="")
    preview_cmd.add_argument("--base-preview-url", default=BASE_PREVIEW_URL)
    preview_cmd.add_argument("--run-url", default="")
    preview_cmd.add_argument("--verify-result", default="unknown")
    preview_cmd.add_argument("--is-default-branch", action="store_true")
    preview_cmd.add_argument("--summary-file", type=Path, default=None)

    args = parser.parse_args(argv)
    try:
        if args.command == "select-lanes":
            lanes = select_lanes(args.robot, args.scenario)
            _write_github_output(args.github_output, {"lanes": json.dumps(lanes)})
            return 0

        if args.command == "lane-timeout":
            matrix = apply_lane_timeout(
                json.loads(args.lanes),
                event_name=args.event_name,
                timeout=args.timeout,
                lane=args.lane,
            )
            _write_github_output(args.github_output, {"matrix": json.dumps(matrix)})
            return 0

        if args.command == "write-config":
            configs = load_packaged_configs(args.robot)
            if args.scenario not in configs:
                listed = ", ".join(sorted(configs))
                raise ScenarioPreviewError(
                    f"Unknown scenario {args.scenario!r} for {args.robot!r}. "
                    f"Available scenarios: {listed}."
                )
            prepared = prepare_gazebo_config(
                args.robot, args.scenario, configs[args.scenario]
            )
            args.output_dir.mkdir(parents=True, exist_ok=True)
            dest = args.output_dir / f"{args.robot}-{args.scenario}.json"
            dest.write_text(json.dumps(prepared, indent=2) + "\n", encoding="utf-8")
            print(f"Wrote {dest}")
            return 0

        if args.command == "record-lane":
            record = record_lane(
                robot=args.robot,
                scenario=args.scenario,
                world=args.world,
                verify_outcome=args.verify_outcome,
                run_id=args.run_id,
                run_json=args.run_json,
                verdict=args.verdict,
                expected_image_ref=args.expected_image_ref,
                job_url=args.job_url,
                output_dir=args.output_dir,
            )
            print(json.dumps(record))
            return 1 if record["status"] == "error" else 0

        if args.command == "find-pr":
            token = os.environ.get("GITHUB_TOKEN", "")
            pr_number = ""
            if token:
                try:
                    get_json, _ = make_client(token)
                    found = find_open_pr_number(args.repo, args.head_sha, get_json)
                    if found is not None:
                        pr_number = str(found)
                except (urllib.error.URLError, ScenarioPreviewError, OSError) as exc:
                    print(
                        f"Warning: could not resolve open PR number: {exc}",
                        file=sys.stderr,
                    )
            _write_github_output(args.github_output, {"pr_number": pr_number})
            return 0

        if args.command == "preview-decision":
            token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN", "")
            get_json, _ = make_client(token)
            conclusion = args.conclusion
            if conclusion is None:
                if not POS_INT_RE.fullmatch(args.run_id):
                    raise ScenarioPreviewError(
                        f"Invalid workflow run ID {args.run_id!r}."
                    )
                run = get_json(f"{API}/repos/{args.repo}/actions/runs/{args.run_id}")
                conclusion = str(run.get("conclusion") or "")
            publish = should_publish_scenario_preview(
                args.repo, args.run_id, conclusion, get_json
            )
            value = "true" if publish else "false"
            _write_github_output(args.github_output, {"publish": value})
            if args.github_output is not None:
                print(
                    f"Scenario run {args.run_id} ({conclusion}): publish preview = {value}."
                )
            return 0

        if args.command == "merge-results":
            merged = merge_results(args.raw_dir, args.merged_dir)
            print(f"Merged {len(merged)} run(s): {', '.join(merged)}")
            _write_github_output(args.github_output, {"count": str(len(merged))})
            return 0

        if args.command == "assemble-preview":
            token = os.environ.get("GITHUB_TOKEN", "")
            assemble_preview(
                repo=args.repo,
                workflow=args.workflow,
                artifact_name=args.artifact,
                head_sha=args.head_sha,
                head_branch=args.head_branch,
                run_id=args.run_id,
                run_attempt=args.run_attempt,
                robot_filter=args.robot_filter,
                scenario_filter=args.scenario_filter,
                report_dir=args.report_dir,
                lanes_dir=args.lanes_dir,
                output_dir=args.output_dir,
                pr_number=args.pr_number,
                base_preview_url=args.base_preview_url,
                run_url=args.run_url,
                verify_result=args.verify_result,
                is_default_branch=args.is_default_branch,
                token=token,
                summary_file=args.summary_file,
            )
            return 0
    except ScenarioPreviewError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
