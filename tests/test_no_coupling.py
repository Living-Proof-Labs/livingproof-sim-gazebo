# SPDX-License-Identifier: Apache-2.0
"""Guards: this package stays a Gazebo realization, not a second source of truth."""

import ast
import json
import subprocess
import tomllib
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "livingproof_sim_gazebo"
SCAN_ROOTS = [ROOT / "src", ROOT / "tools", ROOT / ".github"]
TASKFILES = sorted(ROOT.glob("Taskfile*.yml"))

IMPORT_PREFIXES = (
    "livingproof_unitree",
    "livingproof_booster",
    "lpl_",
    "livingproof_evaluator",
    "livingproof_verifier",
)
IMPORT_EXACT = {"livingproof_robot", "onnxruntime", "torch", "mcap"}
FORBIDDEN_TEXT = (
    "capability-verifier",
    "verification-reports",
    "capability-report",
    "livingproof-verification",
    "robot-capability-specs",
    "release_sha256",
    "livingproof-world-result",
    "livingproof-hallway-evidence",
)


def _forbidden_module(module: str) -> bool:
    root_name = module.split(".", 1)[0]
    return root_name in IMPORT_EXACT or any(
        root_name.startswith(prefix) for prefix in IMPORT_PREFIXES
    )


def _imported_modules(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


def _distribution_name(requirement: str) -> str:
    base = requirement.split(";", 1)[0].strip()
    base = base.split("[", 1)[0].strip()
    for separator in ("===", "==", ">=", "<=", "~=", "!=", ">", "<"):
        if separator in base:
            base = base.split(separator, 1)[0].strip()
            break
    return base.replace("-", "_").lower()


def _scanned_files():
    files = []
    for root in SCAN_ROOTS:
        files.extend(path for path in root.rglob("*") if path.is_file())
    files.extend(TASKFILES)
    return files


def test_package_has_no_vendored_world_or_contract():
    assert not (PACKAGE / "contract.py").exists()
    assert not (PACKAGE / "contract").exists()
    assert not (PACKAGE / "worlds" / "hallway-open").exists()
    assert not (PACKAGE / "worlds" / "pins.json").exists()
    vendored = sorted(
        path.relative_to(PACKAGE).as_posix()
        for path in PACKAGE.rglob("*")
        if path.is_file() and path.name in {"world.json", "release.json", "notes.md"}
    )
    assert vendored == []


def test_sources_do_not_import_forbidden_modules():
    offenders = []
    for path in [*(ROOT / "src").rglob("*.py"), *(ROOT / "tools").rglob("*.py")]:
        tree = ast.parse(path.read_text(), filename=str(path))
        for module in _imported_modules(tree):
            if _forbidden_module(module):
                offenders.append(f"{path.relative_to(ROOT)} imports {module}")
    assert offenders == []


def test_pyproject_omits_forbidden_packages():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    requirements = list(project["project"]["dependencies"])
    for group in project.get("dependency-groups", {}).values():
        requirements.extend(group)
    requirements.extend(project.get("build-system", {}).get("requires", []))
    forbidden = sorted(
        requirement
        for requirement in requirements
        if _forbidden_module(_distribution_name(requirement))
    )
    assert forbidden == []


def test_livingproof_sim_dependency_floor():
    """EndTrial needs livingproof-sim>=5.0.0 and setup start needs >=5.1.0."""
    import re

    def _floor(spec: str) -> tuple[int, int, int]:
        match = re.search(r">=\s*(\d+)(?:\.(\d+))?(?:\.(\d+))?", spec)
        assert match is not None, f"expected >=X[.Y[.Z]] floor in {spec!r}"
        major, minor, patch = (
            int(part) if part is not None else 0 for part in match.groups()
        )
        return (major, minor, patch)

    def _normalize_spec(spec: str) -> str:
        return ",".join(
            sorted(
                re.sub(r"\s+", "", clause)
                for clause in spec.split(",")
                if clause.strip()
            )
        )

    def _requirement_spec(req: str) -> str:
        head = req.split(";", 1)[0].strip()
        rest = re.sub(
            r"^[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?",
            "",
            head,
            count=1,
        ).strip()
        rest = re.sub(r"^\[[^\]]*\]", "", rest, count=1).strip()
        return _normalize_spec(rest)

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    sim_reqs = [
        req
        for req in project["project"]["dependencies"]
        if _distribution_name(req) == "livingproof_sim"
    ]
    assert len(sim_reqs) == 1, sim_reqs
    assert _floor(sim_reqs[0]) >= (5, 1, 0), sim_reqs[0]

    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    root_pkg = next(
        pkg for pkg in lock["package"] if pkg["name"] == "livingproof-sim-gazebo"
    )
    lock_reqs = [
        _normalize_spec(req["specifier"])
        for req in root_pkg["metadata"]["requires-dist"]
        if req["name"] == "livingproof-sim"
    ]
    assert lock_reqs == [_requirement_spec(sim_reqs[0])]


def test_common_runtime_build_and_lock_are_pinned_together():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    common = next(pkg for pkg in lock["package"] if pkg["name"] == "livingproof-common")
    expected = f"livingproof-common>={common['version']}"
    for requirements in (
        project["project"]["dependencies"],
        project["build-system"]["requires"],
    ):
        common_requirements = [
            req for req in requirements if req.startswith("livingproof-common")
        ]
        assert common_requirements == [expected]



def test_sources_do_not_name_retired_pipelines():
    hits = []
    for path in _scanned_files():
        if path.suffix == ".pyc" or "__pycache__" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").lower()
        for needle in FORBIDDEN_TEXT:
            if needle in text:
                hits.append(f"{path.relative_to(ROOT)} contains {needle}")
    assert hits == []


def test_realizations_declare_identity_and_refuse_mismatch(monkeypatch):
    from livingproof_sim_gazebo import realization

    files = sorted(realization.REALIZATIONS.glob("*.gazebo.json"))
    assert files, "expected at least one Gazebo realization"
    for path in files:
        data = json.loads(path.read_text())
        for key in ("world_id", "world_version", "world_format"):
            value = data.get(key)
            assert isinstance(value, str) and value.strip(), path.name
    calls = []

    def record(*args, **kwargs):
        calls.append(args)
        raise AssertionError("Gazebo started")

    monkeypatch.setattr(realization, "_worker", record)
    monkeypatch.setattr(realization.subprocess, "run", record)
    document = {
        "format": "livingproof-world/0.2",
        "id": "not-the-realization",
        "content_version": "9.9.9",
    }
    with pytest.raises(realization.SpecMismatch) as info:
        realization.translate(
            document,
            sha256="0" * 64,
            world_id=document["id"],
            content_version=document["content_version"],
        )
    text = str(info.value)
    assert "expected" in text and "received" in text
    for word in ("id", "version", "format"):
        assert word in text
    assert info.value.expected["id"]
    assert info.value.received == {
        "id": document["id"],
        "version": document["content_version"],
        "format": document["format"],
    }
    assert calls == []


def test_built_wheel_contains_no_world_json(tmp_path):
    out = tmp_path / "wheel"
    done = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert done.returncode == 0, done.stderr or done.stdout
    wheels = list(out.glob("*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as archive:
        world_files = [
            name for name in archive.namelist() if Path(name).name == "world.json"
        ]
    assert world_files == []
