# SPDX-License-Identifier: Apache-2.0
"""Exercise the report pruning demonstration against a fake reporter boundary."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FAKE = r"""#!/usr/bin/env python3
import json, os, shutil, sys
from pathlib import Path

args = sys.argv[1:]
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default

if args == ["--version"]:
    print("livingproof-reporter, version test")
    raise SystemExit(0)

def tree_size(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())

if args[0] == "versioned":
    out = Path(opt("--output"))
    out.mkdir(parents=True)
    if opt("--previous-dir"):
        shutil.copytree(opt("--previous-dir"), out, dirs_exist_ok=True)
    if opt("--version"):
        shutil.copytree(opt("--viewer-dir"), out / opt("--version"))
else:
    out = Path(opt("--site-dir")) / "reports"
    assert (out.parent / opt("--overlay") / "index.html").is_file()

versions = sorted(p.name for p in out.iterdir() if p.is_dir())
protected = opt("--protect", "1.0.0" if args[0] == "enforce-site-size" else None)
if "--keep" in args or "--max-site-size-mb" in args:
    victim = next(v for v in versions if v != protected)
    amount = tree_size(out / victim)
    shutil.rmtree(out / victim)
    versions.remove(victim)
    reason = "overlay size guard" if args[0] == "enforce-site-size" else "retention or size limit"
    if not os.environ.get("FAKE_SILENT_PRUNE"):
        print(f"Pruned version {victim} ({amount} bytes): reason: {reason}")
(out / "index.json").write_text(json.dumps({"versions": versions}))
for v in versions:
    (out / v / "files.json").write_text("{}")
"""


def load_demo():
    spec = importlib.util.spec_from_file_location(
        "report_pruning_demo", ROOT / "tools" / "report_pruning_demo.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def demo_run(tmp_path, monkeypatch):
    fake = tmp_path / "fake-reporter"
    fake.write_text(FAKE.replace("#!/usr/bin/env python3", "#!" + sys.executable))
    fake.chmod(0o755)
    output = tmp_path / "demo"
    monkeypatch.setattr(
        sys,
        "argv",
        ["report_pruning_demo", "--reporter", str(fake), "--output", str(output)],
    )
    return load_demo(), output


def test_demo_renders_each_pruning_log(demo_run):
    demo, output = demo_run
    demo.main()
    page = (output / "index.html").read_text()
    for key in ("keep", "size", "overlay"):
        catalog = json.loads((output / key / "reports/index.json").read_text())
        assert "1.0.0" in catalog["versions"]
        assert "1.1.0" not in catalog["versions"]
        assert f'id="{key}"' in page
        assert (output / key / "reports/1.0.0/index.html").is_file()
    assert page.count("Pruned version 1.1.0 (") == 3
    assert "reason: overlay size guard" in page
    assert "../assets/brand.css" in page


def test_demo_rejects_silent_pruning(demo_run, monkeypatch):
    demo, output = demo_run
    monkeypatch.setenv("FAKE_SILENT_PRUNE", "1")
    with pytest.raises(SystemExit, match="pruned versions do not match the log"):
        demo.main()
    assert not output.exists()
