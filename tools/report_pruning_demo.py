# SPDX-License-Identifier: Apache-2.0
"""Generate a static demonstration of versioned-report pruning logs.

Run with a released livingproof-reporter:
  python tools/report_pruning_demo.py --reporter path/to/livingproof-reporter
The input reports are small fictional examples, separate from published Gazebo reports.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def size(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reporter", default="livingproof-reporter")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "docs/report-pruning-demo"
    )
    args = parser.parse_args()
    reporter = shutil.which(args.reporter) or str(Path(args.reporter).resolve())
    env = dict(os.environ)
    env.pop("GITHUB_STEP_SUMMARY", None)

    def run(*command: str) -> str:
        proc = subprocess.run(
            [reporter, *command], env=env, text=True, capture_output=True, check=False
        )
        if proc.returncode:
            raise SystemExit(proc.stdout + proc.stderr)
        return proc.stderr + proc.stdout

    release = run("--version").strip()
    cases = []
    with tempfile.TemporaryDirectory(prefix="gazebo-pruning-demo-") as tmp:
        work = Path(tmp)
        viewer = work / "viewer"
        viewer.mkdir()
        (viewer / "index.html").write_text(
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            "<title>Example Gazebo report</title></head><body>"
            "<h1>Example Gazebo report</h1><p>Fictional data for the pruning demonstration.</p>"
            "</body></html>",
            encoding="utf-8",
        )
        (viewer / "index.json").write_text(json.dumps({"runs": []}), encoding="utf-8")
        (viewer / "evidence.bin").write_bytes(b"g" * 20_000)

        def publish(
            site: Path, version: str, previous: Path | None, *flags: str
        ) -> str:
            site.mkdir(exist_ok=True)
            command = [
                "versioned",
                "--version",
                version,
                "--viewer-dir",
                str(viewer),
                "--output",
                str(site / "reports"),
            ]
            if previous is not None:
                command += ["--previous-dir", str(previous / "reports")]
            return run(*command, *flags)

        previous = None
        initial = ["1.0.0", "1.1.0", "1.2.0"]
        for number, version in enumerate(initial):
            site = work / f"initial-{number}"
            publish(site, version, previous)
            previous = site
        assert previous is not None
        version_size = size(previous / "reports/1.2.0")

        destination = work / "demo"
        destination.mkdir()

        def record(
            key: str, title: str, site: Path, before: list[str], log: str
        ) -> None:
            catalog = json.loads((site / "reports/index.json").read_text())
            retained = list(catalog["versions"])
            pruned = [v for v in before if v not in retained]
            lines = [
                line for line in log.splitlines() if line.startswith("Pruned version ")
            ]
            if sorted(pruned) != sorted(line.split()[2] for line in lines):
                raise SystemExit(f"{key}: pruned versions do not match the log:\n{log}")
            target = destination / key
            shutil.copytree(site / "reports", target / "reports")
            # Apply the manual's shared branding to the published demonstration.
            for page in (target / "reports").rglob("*.html"):
                link = os.path.relpath(ROOT / "assets", ROOT).replace(os.sep, "/")
                depth = len(page.relative_to(destination).parts)
                brand = Path(*([".."] * depth)) / link / "brand.css"
                text = page.read_text(encoding="utf-8")
                page.write_text(
                    text.replace(
                        "<head>",
                        f'<head><link rel="stylesheet" href="{brand.as_posix()}">',
                        1,
                    ),
                    encoding="utf-8",
                )
            for manifest in (target / "reports").glob("*/files.json"):
                folder = manifest.parent
                files = {
                    path.relative_to(folder).as_posix(): sha256(
                        path.read_bytes()
                    ).hexdigest()
                    for path in sorted(folder.rglob("*"))
                    if path.is_file() and path != manifest
                }
                manifest.write_text(
                    json.dumps({"files": files}, separators=(",", ":"), sort_keys=True)
                    + chr(10),
                    encoding="utf-8",
                )
            cases.append((key, title, retained, pruned, lines))

        site = work / "keep"
        log = publish(site, "1.3.0", previous, "--keep", "2", "--protect", "1.0.0")
        record("keep", "Retention count", site, initial + ["1.3.0"], log)

        site = work / "size"
        limit = version_size * 2 + 9000
        log = publish(
            site,
            "1.3.0",
            previous,
            "--protect",
            "1.0.0",
            "--max-site-size-mb",
            f"{limit / 1_000_000:.6f}",
        )
        record(
            "size",
            "Site size before adding the overlay",
            site,
            initial + ["1.3.0"],
            log,
        )

        site = work / "overlay"
        site.mkdir()
        run(
            "versioned",
            "--preserve-previous",
            "--previous-dir",
            str(previous / "reports"),
            "--output",
            str(site / "reports"),
            "--protect",
            "1.0.0",
        )
        overlay = site / "scenarios"
        overlay.mkdir()
        (overlay / "index.html").write_text(
            "<!doctype html><title>Example scenarios</title><p>Example scenario overlay.</p>",
            encoding="utf-8",
        )
        (overlay / "evidence.bin").write_bytes(b"s" * 25_000)
        limit = version_size * 2 + size(overlay) + 9000
        log = run(
            "enforce-site-size",
            "--site-dir",
            str(site),
            "--overlay",
            "scenarios",
            "--max-site-size-mb",
            f"{limit / 1_000_000:.6f}",
        )
        record("overlay", "Combined site after adding /scenarios/", site, initial, log)

        sections = []
        for key, title, retained, pruned, lines in cases:
            links = ", ".join(
                f'<a href="{key}/reports/{v}/index.html">{html.escape(v)}</a>'
                for v in retained
            )
            sections.append(
                f'<section id="{key}"><h2>{html.escape(title)}</h2>'
                f"<p>Retained versions: {links}. Protected version: 1.0.0.</p>"
                f"<p>Pruned versions: {html.escape(', '.join(pruned) or 'none')}.</p>"
                f"<pre>{html.escape(chr(10).join(lines))}</pre></section>"
            )
        (destination / "index.html").write_text(
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Gazebo report pruning demonstration</title><link rel="stylesheet" href="../assets/brand.css">'
            "<style>body{font-family:system-ui,sans-serif;max-width:960px;margin:2rem auto;"
            "padding:0 1rem;line-height:1.5;color:#222}section{border-top:1px solid #ccc;"
            "margin-top:1.5rem}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f4f6;"
            "padding:1rem;border-radius:5px}</style></head><body>"
            "<h1>Gazebo report pruning demonstration</h1>"
            f"<p>Generated by {html.escape(release)} using small fictional reports. "
            "Each case protects version 1.0.0. This demonstration does not change the published "
            "Gazebo reports.</p>"
            + "".join(sections)
            + '<p><a href="../verification.html#versioned-reports">Back to Gazebo verification</a></p>'
            "</body></html>",
            encoding="utf-8",
        )
        if args.output.exists():
            shutil.rmtree(args.output)
        shutil.copytree(destination, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
