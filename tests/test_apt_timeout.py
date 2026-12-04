# SPDX-License-Identifier: Apache-2.0
"""A hung snapshot apt fetch must be cut off (issue #104).

These tests drive tools/apt-timeout.sh against a stub command that sleeps,
not against Dockerfile or workflow text.
"""

import os
import re
import stat
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "tools/apt-timeout.sh"

HANGING = """#!/bin/sh
exec /bin/sleep 600
"""

OK = """#!/bin/sh
printf 'ok %s\\n' "$*"
exit 0
"""


def run(tmp_path, stub_text, extra=None, args=None):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "apt-get"
    stub.write_text(stub_text)
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        **(extra or {}),
    }
    return subprocess.run(
        ["sh", str(SCRIPT), "apt-get", *(args or ["update"])],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )


def test_a_hanging_apt_fetch_is_cut_off_within_the_command_timeout(tmp_path):
    started = time.monotonic()
    try:
        result = run(tmp_path, HANGING, extra={"LPL_APT_CMD_TIMEOUT": "2"})
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(
            "wrapper did not cut off the hanging command within 30s"
        ) from exc
    elapsed = time.monotonic() - started
    assert result.returncode != 0
    assert elapsed < 20
    # GNU timeout exits 124 on SIGTERM.
    assert result.returncode == 124


def test_a_successful_command_is_not_killed(tmp_path):
    result = run(
        tmp_path, OK, extra={"LPL_APT_CMD_TIMEOUT": "5"}, args=["update", "--foo"]
    )
    assert result.returncode == 0, result.stderr
    assert "ok update --foo" in result.stdout


def test_the_wrapper_uses_a_kill_grace_and_defaults_to_two_minutes():
    text = SCRIPT.read_text()
    assert re.search(r'timeout -k 10 "\$\{LPL_APT_CMD_TIMEOUT:-120\}"', text), (
        "expected timeout -k 10 with a 120s default"
    )
