# SPDX-License-Identifier: Apache-2.0
"""Exercise the installed command and a real Gazebo falling world."""

import json
import os
import struct
import subprocess
import sys
import zlib


def _make_test_png(width: int = 320, height: int = 240) -> bytes:
    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"\x00" + b"\x00\x00\x00" * width
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw * height))
        + _chunk(b"IEND", b"")
    )


def _valid_evidence_json(steps: int = 1) -> str:
    import hashlib
    from pathlib import Path

    from livingproof_sim_gazebo import cli

    world_sha = hashlib.sha256(
        (Path(cli.__file__).parent / "models/falling.sdf").read_bytes()
    ).hexdigest()
    return (
        json.dumps(
            {
                "world_sha256": world_sha,
                "steps": steps,
                "timestep_seconds": 0.001,
                "simulation_time_seconds": steps * 0.001,
                "trajectory": [{"step": i, "z_m": 1.0} for i in range(1, steps + 1)],
            }
        )
        + "\n"
    )


def command(*args):
    return subprocess.run(
        [sys.executable, "-m", "livingproof_sim_gazebo.cli", *args],
        check=False,
        text=True,
        capture_output=True,
        timeout=100,
    )


def test_help():
    result = command("--help")
    assert result.returncode == 0
    assert "--steps" in result.stdout and "--timeout" in result.stdout


def test_invalid_steps():
    result = command("--steps", "0")
    assert result.returncode == 2
    assert "1 to 100000" in result.stderr


def test_timeout():
    result = command("--steps", "100000", "--timeout", "0.001")
    assert result.returncode == 124


def test_version():
    result = command("--version")
    assert result.returncode == 0, result.stderr
    assert "Gazebo Sim, version 8." in json.loads(result.stdout)["engine"]


def test_native_trajectory(tmp_path):
    output = tmp_path / "trajectory.json"
    result = command("--steps", "1000", "--timeout", "60", "--output", str(output))
    assert result.returncode == 0, result.stderr
    data = json.loads(output.read_text())
    assert data["steps"] == 1000
    assert len(data["trajectory"]) == 1000
    assert abs(data["trajectory"][0]["z_m"] - 1.99999019) < 1e-7
    assert abs(data["trajectory"][-1]["z_m"] - (-2.909905)) < 1e-5
    assert len(data["world_sha256"]) == 64


def test_headless_camera(tmp_path):
    from PIL import Image

    output = tmp_path / "frame.png"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "livingproof_sim_gazebo.cli",
            "--steps",
            "1000",
            "--timeout",
            "180",
            "--render-output",
            str(output),
        ],
        check=False,
        text=True,
        capture_output=True,
        timeout=190,
    )
    assert result.returncode == 0, result.stderr
    with Image.open(output) as image:
        assert image.size == (320, 240)
        pixels = image.convert("RGB").getcolors(320 * 240)
        assert len(pixels) > 2
        assert sum(count for count, color in pixels if max(color) < 20) > 20


def test_sigterm_stops_worker():
    import signal
    import time

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "livingproof_sim_gazebo.cli",
            "--steps",
            "100000",
            "--timeout",
            "120",
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    time.sleep(2)
    process.send_signal(signal.SIGTERM)
    process.communicate(timeout=10)
    assert process.returncode == 143


def test_missing_engine_is_actionable():
    result = subprocess.run(
        [sys.executable, "-m", "livingproof_sim_gazebo.cli", "--steps", "1"],
        check=False,
        env={**os.environ, "PATH": "/nonexistent"},
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert "Install Gazebo Sim 8" in result.stderr


def test_invalid_output_path():
    result = command("--steps", "1", "--output", "/dev/null/no-output.json")
    assert result.returncode == 2
    assert "Cannot write evidence" in result.stderr


def test_colliding_output_paths_fail_before_engine_or_writes(tmp_path):
    target = tmp_path / "evidence"
    target.write_bytes(b"original evidence")
    symlink = tmp_path / "symlink"
    symlink.symlink_to(target)
    directory_alias = tmp_path / "directory-alias"
    directory_alias.symlink_to(tmp_path, target_is_directory=True)
    hardlink = tmp_path / "hardlink"
    os.link(target, hardlink)
    cases = [
        (target, target),
        (target, tmp_path / "." / "evidence"),
        (target, symlink),
        (target, hardlink),
        (tmp_path / "new-file", directory_alias / "new-file"),
        (tmp_path / "new-file", tmp_path / "." / "new-file"),
    ]
    for trajectory, image in cases:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "livingproof_sim_gazebo.cli",
                "--output",
                str(trajectory),
                "--render-output",
                str(image),
            ],
            check=False,
            env={**os.environ, "PATH": "/nonexistent"},
            text=True,
            capture_output=True,
            timeout=10,
        )
        assert result.returncode == 2
        assert "must name different files" in result.stderr
        assert target.read_bytes() == b"original evidence"
    assert not (tmp_path / "new-file").exists()


def test_demo_worker_transport_and_callback_guards(tmp_path, monkeypatch):
    import ast
    import sys
    import types
    from pathlib import Path

    import pytest

    from livingproof_sim_gazebo import cli

    src = Path(__file__).resolve().parents[1] / "src" / "livingproof_sim_gazebo"
    tree = ast.parse((src / "_worker.py").read_text(encoding="utf-8"))
    main_guard = next(
        node
        for node in tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    )
    call_lines = [
        node.lineno
        for node in main_guard.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "configure_transport_env"
    ]
    gz_lines = [
        node.lineno
        for node in tree.body
        if (
            isinstance(node, ast.Import)
            and any(alias.name.startswith("gz.") for alias in node.names)
        )
        or (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("gz."))
    ]
    assert call_lines and gz_lines and min(call_lines) < min(gz_lines)

    callbacks = {}
    server_cfg = {"return_value": True, "z": 1.0, "boom": False}

    class _Pos:
        def z(self):
            return server_cfg["z"]

    class _Pose:
        def pos(self):
            return _Pos()

    class _Info:
        def __init__(self, iterations, paused=False):
            self.iterations = iterations
            self.paused = paused

    class _Link:
        def __init__(self, _ent):
            pass

        def world_pose(self, _ecm):
            if server_cfg["boom"]:
                raise AssertionError("demo callback boom")
            return _Pose()

    class _Model:
        def __init__(self, _ent):
            pass

        def link_by_name(self, _ecm, _name):
            return 1

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, _name):
            return 1

    class _Server:
        def run(self, _blocking, steps, _paused):
            callbacks["post"](_Info(0, paused=True), None)
            for idx in range(1, steps + 1):
                callbacks["post"](_Info(idx), None)
            return server_cfg["return_value"]

    class _TestFixture:
        def __init__(self, _path):
            pass

        def on_post_update(self, cb):
            callbacks["post"] = cb

        def finalize(self):
            pass

        def server(self):
            return _Server()

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_sim8 = types.ModuleType("gz.sim8")
    gz_sim8.Link = _Link
    gz_sim8.Model = _Model
    gz_sim8.TestFixture = _TestFixture
    gz_sim8.World = _World
    gz_sim8.world_entity = lambda _ecm: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math7)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)

    import importlib
    import io
    from contextlib import redirect_stdout

    import livingproof_sim_gazebo as pkg

    prev = sys.modules.pop("livingproof_sim_gazebo._worker", None)
    had_attr = hasattr(pkg, "_worker")
    prev_attr = getattr(pkg, "_worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._worker")
        monkeypatch.setenv("GZ_IP", "")
        monkeypatch.setenv("GZ_PARTITION", "")
        worker.configure_transport_env()
        assert os.environ["GZ_IP"] == "127.0.0.1"
        assert os.environ["GZ_PARTITION"].startswith("livingproof_demo_")

        sdf_path = tmp_path / "falling.sdf"
        sdf_path.write_text("<sdf/>", encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["_worker", str(sdf_path), "0"])
        with pytest.raises(SystemExit, match="positive integer"):
            worker.main()

        monkeypatch.setattr(sys, "argv", ["_worker", str(sdf_path), "2"])
        server_cfg.update({"return_value": False, "z": 1.0, "boom": False})
        with pytest.raises(RuntimeError, match="server.run\\(\\) returned False"):
            worker.main()

        server_cfg.update({"return_value": True, "z": float("nan"), "boom": False})
        with pytest.raises(RuntimeError, match="non-finite ball z"):
            worker.main()

        server_cfg.update({"return_value": True, "z": 1.0, "boom": True})
        with pytest.raises(AssertionError, match="demo callback boom"):
            worker.main()

        server_cfg.update({"return_value": True, "z": 1.5, "boom": False})
        buf = io.StringIO()
        with redirect_stdout(buf):
            worker.main()
        payload = json.loads(buf.getvalue().strip())
        assert payload["steps"] == 2
        assert payload["trajectory"] == [
            {"step": 1, "z_m": 1.5},
            {"step": 2, "z_m": 1.5},
        ]
    finally:
        if prev is None:
            sys.modules.pop("livingproof_sim_gazebo._worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._worker"] = prev
        if had_attr:
            pkg._worker = prev_attr
        elif hasattr(pkg, "_worker"):
            delattr(pkg, "_worker")

    # cli.main rejects NaN/non-dict JSON evidence and isolates GZ_IP/GZ_PARTITION.
    popen_calls = []

    class _FakeProc:
        pid = 999999
        returncode = 0

        def __init__(self, stdout):
            self._stdout = stdout

        def communicate(self, timeout=None):
            return self._stdout, ""

    monkeypatch.setattr(
        cli, "identity", lambda _t: {"engine": "Gazebo Sim, version 8."}
    )
    monkeypatch.setenv("GZ_IP", "")
    monkeypatch.setenv("GZ_PARTITION", "")
    for bad_out in (
        '{"z": NaN}\n',
        '{"z": 1e309}\n',
        '{"z": -1e309}\n',
        "[" * 10000 + "]" * 10000 + "\n",
        "[1, 2]\n",
        "   \n",
    ):
        monkeypatch.setattr(
            cli.subprocess,
            "Popen",
            lambda *args, out=bad_out, **kwargs: (
                popen_calls.append(kwargs) or _FakeProc(out)
            ),
        )
        monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
        assert cli.main() == 2
    assert popen_calls[0]["text"] is False
    assert popen_calls[0]["stderr"] is not subprocess.PIPE
    assert popen_calls[0]["env"]["GZ_IP"] == "127.0.0.1"
    assert popen_calls[0]["env"]["GZ_PARTITION"].startswith("livingproof_demo_")

    # killpg ProcessLookupError race during timeout still returns 124 cleanly,
    # ignores SIGINT/SIGTERM during cleanup, and bounds post-SIGKILL wait().
    import signal

    signal_events = []
    real_signal = signal.signal

    def track_signal(num, handler):
        if num in (signal.SIGINT, signal.SIGTERM):
            signal_events.append((num, handler))
        return real_signal(num, handler)

    class _TimeoutProc:
        pid = 999998
        returncode = None

        def __init__(self):
            self.calls = 0
            self.timeouts = []

        def communicate(self, timeout=None):
            self.calls += 1
            self.timeouts.append(timeout)
            raise subprocess.TimeoutExpired(cmd="gz", timeout=timeout or 1)

        def wait(self, timeout=None):
            self.timeouts.append(timeout)
            raise subprocess.TimeoutExpired(cmd="gz", timeout=timeout or 1)

        def send_signal(self, sig):
            self.timeouts.append(("send_signal", sig))

        def kill(self):
            self.timeouts.append(("kill", signal.SIGKILL))

    timeout_proc = _TimeoutProc()
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    killpg_calls = []

    def _race_killpg(pid, sig):
        killpg_calls.append((pid, sig))
        raise ProcessLookupError()

    monkeypatch.setattr(cli.signal, "signal", track_signal)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: timeout_proc)
    monkeypatch.setattr(cli.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(cli.os, "killpg", _race_killpg)
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    assert cli.main() == 124
    assert killpg_calls == [(999998, signal.SIGTERM), (999998, signal.SIGKILL)]
    assert timeout_proc.timeouts[1:] == [
        ("send_signal", signal.SIGTERM),
        2,
        ("kill", signal.SIGKILL),
        5,
    ]
    assert any(handler is signal.SIG_IGN for _num, handler in signal_events)
    assert signal.getsignal(signal.SIGINT) is prev_sigint
    assert signal.getsignal(signal.SIGTERM) is prev_sigterm

    # render.capture() or render.sdf read_bytes() OSError returns exit 2 instead of a raw traceback.
    monkeypatch.setattr(cli.signal, "signal", real_signal)
    monkeypatch.setattr(
        cli.subprocess, "Popen", lambda *a, **kw: _FakeProc('{"steps": 1}\n')
    )
    from livingproof_sim_gazebo import render as render_mod

    def _fail_capture(*_a, **_kw):
        raise OSError("missing render frame")

    monkeypatch.setattr(render_mod, "capture", _fail_capture)
    missing_render = cli.Path("/nonexistent/render-missing.png")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--render-output",
            str(missing_render),
        ],
    )
    assert cli.main() == 2


def test_cli_and_render_cleanup_and_signal_guards(tmp_path, monkeypatch):
    import signal
    import subprocess
    import time

    import pytest

    from livingproof_sim_gazebo import cli, render

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    killed = []
    monkeypatch.setattr(cli.os, "getpgid", lambda pid: pid if pid == 500 else 999)
    monkeypatch.setattr(cli.os, "killpg", lambda pid, sig: killed.append((pid, sig)))

    class _FakeStream:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    class _ErrorProc:
        def __init__(self, pid, returncode=None):
            self.pid = pid
            self.returncode = returncode
            self.stdout = _FakeStream()
            self.stderr = _FakeStream()
            self.timeouts = []

        def communicate(self, timeout=None):
            self.timeouts.append(timeout)
            if len(self.timeouts) == 1:
                raise OSError("synthetic communicate error")
            return "", ""

        def wait(self, timeout=None):
            self.timeouts.append(timeout)
            return 0

        def send_signal(self, sig):
            self.timeouts.append(("send_signal", sig))

        def kill(self):
            self.timeouts.append(("kill", signal.SIGKILL))

    # Non-timeout communicate error still terminates worker group and restores signals.
    monkeypatch.setattr(cli, "identity", lambda _t: {"version": "0.0.0"})
    err_proc = _ErrorProc(500)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: err_proc)
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    with pytest.raises(OSError, match="synthetic communicate error"):
        cli.main()
    assert killed == [(500, signal.SIGTERM)]
    assert err_proc.timeouts[1:] == [2]
    assert err_proc.stdout.closed and err_proc.stderr.closed
    assert signal.getsignal(signal.SIGINT) is prev_sigint
    assert signal.getsignal(signal.SIGTERM) is prev_sigterm

    # Non-leader pid and already-reaped returncode must never trigger os.killpg;
    # unreaped non-leader falls back to send_signal(SIGTERM).
    for pid, rc in ((501, None), (500, 0)):
        killed.clear()
        proc = _ErrorProc(pid, returncode=rc)
        monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, p=proc, **kw: p)
        with pytest.raises(OSError, match="synthetic communicate error"):
            cli.main()
        assert killed == []
        expected = [("send_signal", signal.SIGTERM), 2] if rc is None else [2]
        assert proc.timeouts[1:] == expected

    # render.capture restores signals when opening server.log fails.
    real_open = render.Path.open

    def _fail_server_log(self, *a, **kw):
        if self.name == "server.log":
            raise OSError("cannot open server.log")
        return real_open(self, *a, **kw)

    monkeypatch.setattr(render.Path, "open", _fail_server_log)
    with pytest.raises(OSError, match="cannot open server.log"):
        render.capture(tmp_path / "out.png", time.monotonic() + 5.0)
    assert signal.getsignal(signal.SIGINT) is prev_sigint
    assert signal.getsignal(signal.SIGTERM) is prev_sigterm
    monkeypatch.setattr(render.Path, "open", real_open)

    # render.capture skips non-leader/reaped killpg and still cleans up sibling on wait OSError.
    render_killed = []
    waits = []
    monkeypatch.setattr(render.os, "getpgid", lambda pid: pid if pid == 602 else 999)
    monkeypatch.setattr(
        render.os, "killpg", lambda pid, sig: render_killed.append((pid, sig))
    )

    render_fallback = []

    class _RenderProc:
        def __init__(self, cmd, **_kw):
            self.cmd = cmd
            self.pid = 601 if cmd[cmd.index("gz") + 1] == "sim" else 602
            self.returncode = None

        def poll(self):
            return 1 if self.cmd[self.cmd.index("gz") + 1] == "sim" else None

        def wait(self, timeout=None):
            waits.append((self.pid, timeout))
            if self.pid == 601:
                raise OSError("wait failed on first process")
            if timeout == 2:
                raise subprocess.TimeoutExpired(cmd=self.cmd, timeout=2)
            return 0

        def send_signal(self, sig):
            render_fallback.append((self.pid, sig))

        def kill(self):
            render_fallback.append((self.pid, signal.SIGKILL))

    monkeypatch.setattr(render.subprocess, "Popen", _RenderProc)
    with pytest.raises(RuntimeError, match="Gazebo stopped before producing"):
        render.capture(tmp_path / "out.png", time.monotonic() + 5.0)
    assert render_killed == [(602, signal.SIGTERM), (602, signal.SIGKILL)]
    assert render_fallback == [(601, signal.SIGTERM), (601, signal.SIGKILL)]
    assert waits == [(601, 2), (601, 5), (602, 2), (602, 5)]
    assert signal.getsignal(signal.SIGINT) is prev_sigint
    assert signal.getsignal(signal.SIGTERM) is prev_sigterm


def test_cli_normal_exit_ignores_signals_while_closing_and_render_retries_sig_ign(
    tmp_path, monkeypatch
):
    import signal
    import time

    import pytest

    from livingproof_sim_gazebo import cli, render

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    events = []
    real_signal = signal.signal

    def _track_cli_sig(num, handler):
        if num in (signal.SIGINT, signal.SIGTERM):
            events.append(("signal", num, handler))
        return real_signal(num, handler)

    class _Stream:
        def __init__(self, name):
            self.name = name
            self.closed = False

        def close(self):
            events.append(("close", self.name))
            self.closed = True

    class _OkProc:
        pid = 700
        returncode = 0

        def __init__(self):
            self.stdout = _Stream("stdout")
            self.stderr = _Stream("stderr")

        def communicate(self, timeout=None):
            return _valid_evidence_json(1), ""

    out_path = tmp_path / "traj.json"
    monkeypatch.setattr(cli, "identity", lambda _t: {"version": "0.0.0"})
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _OkProc())
    monkeypatch.setattr(cli.signal, "signal", _track_cli_sig)
    monkeypatch.setattr(
        sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1", "--output", str(out_path)],
    )
    assert cli.main() == 0
    ign_idx = next(
        i for i, e in enumerate(events) if e[0] == "signal" and e[2] is signal.SIG_IGN
    )
    close_idxs = [i for i, e in enumerate(events) if e[0] == "close"]
    assert close_idxs and all(i > ign_idx for i in close_idxs)
    assert out_path.read_text(encoding="utf-8").strip().startswith("{")
    assert signal.getsignal(signal.SIGINT) is prev_sigint
    assert signal.getsignal(signal.SIGTERM) is prev_sigterm

    # render.capture retries SIG_IGN if RenderInterrupted arrives between SIGINT and SIGTERM,
    # still cleaning up both child groups and restoring handlers.
    killed = []
    ign_raised = {"done": False}

    def _flaky_sig(num, handler):
        if (
            handler is signal.SIG_IGN
            and num == signal.SIGTERM
            and not ign_raised["done"]
        ):
            ign_raised["done"] = True
            raise render.RenderInterrupted(signal.SIGTERM)
        return real_signal(num, handler)

    class _EarlyExitGz:
        def __init__(self, cmd, **_kw):
            self.cmd = cmd
            self.pid = 711 if cmd[cmd.index("gz") + 1] == "sim" else 712
            self.returncode = None

        def poll(self):
            return 1 if self.cmd[self.cmd.index("gz") + 1] == "sim" else None

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(render.signal, "signal", _flaky_sig)
    monkeypatch.setattr(render.subprocess, "Popen", _EarlyExitGz)
    monkeypatch.setattr(render.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(render.os, "killpg", lambda pid, sig: killed.append((pid, sig)))
    with pytest.raises(RuntimeError, match="Gazebo stopped before producing"):
        render.capture(tmp_path / "out.png", time.monotonic() + 5.0)
    assert ign_raised["done"] is True
    assert killed == [(711, signal.SIGTERM), (712, signal.SIGTERM)]
    assert signal.getsignal(signal.SIGINT) is prev_sigint
    assert signal.getsignal(signal.SIGTERM) is prev_sigterm


def test_cli_help_stderr_cap_atomic_output_and_worker_steps_cap(
    tmp_path, monkeypatch, capsys
):
    import importlib
    import types

    import pytest

    from livingproof_sim_gazebo import cli
    from livingproof_sim_gazebo.realization import MAX_UINT64

    help_text = " ".join(cli.parser().format_help().split())
    assert "1 to 100000" in help_text
    for token in ("0 success", "2 invalid", "124 timeout", "130 interrupted", "143"):
        assert token in help_text

    monkeypatch.setattr(cli, "identity", lambda _t=10: {"gazebo": "8.0.0"})

    class _FailProc:
        returncode = 1

        def communicate(self, timeout=None):
            return ("", "")

    def _spawn_fail(*_a, **kw):
        kw["stderr"].write(b"X" * 3500)
        kw["stderr"].flush()
        return _FailProc()

    monkeypatch.setattr(cli.subprocess, "Popen", _spawn_fail)
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "X" * 2000 in err
    assert "X" * 2001 not in err

    # Atomic --output write leaves no .tmp file on success and preserves prior file on replace error.
    out_file = tmp_path / "traj.json"
    out_file.write_text('{"old": true}\n', encoding="utf-8")

    class _OkProc:
        returncode = 0

        def communicate(self, timeout=None):
            return (_valid_evidence_json(1), "")

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _OkProc())
    monkeypatch.setattr(
        sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1", "--output", str(out_file)],
    )
    assert cli.main() == 0
    assert json.loads(out_file.read_text(encoding="utf-8"))["steps"] == 1
    assert list(tmp_path.glob("*.tmp")) == []

    out_file.write_text('{"keep": true}\n', encoding="utf-8")

    def _fail_replace(_src, _dst):
        raise OSError("replace failed")

    monkeypatch.setattr(cli.os, "replace", _fail_replace)
    assert cli.main() == 2
    assert json.loads(out_file.read_text(encoding="utf-8")) == {"keep": True}
    assert list(tmp_path.glob("*.tmp")) == []

    # _worker.main rejects steps > MAX_UINT64.
    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_sim8 = types.ModuleType("gz.sim8")
    for name in ("Link", "Model", "TestFixture", "World"):
        setattr(gz_sim8, name, object)
    gz_sim8.world_entity = lambda _ecm: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math7)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)
    prev = sys.modules.pop("livingproof_sim_gazebo._worker", None)
    try:
        worker = importlib.import_module("livingproof_sim_gazebo._worker")
        monkeypatch.setattr(
            sys, "argv", ["_worker", str(tmp_path / "f.sdf"), str(MAX_UINT64 + 1)]
        )
        with pytest.raises(SystemExit, match=str(MAX_UINT64)):
            worker.main()
    finally:
        if prev is None:
            sys.modules.pop("livingproof_sim_gazebo._worker", None)
        else:
            sys.modules["livingproof_sim_gazebo._worker"] = prev


def test_write_atomic_bytes_permissions_and_signal_mask(tmp_path, monkeypatch):
    import os
    import signal
    import stat
    from pathlib import Path

    import pytest

    from livingproof_sim_gazebo import _worker_errors

    # Preserve existing regular-file permissions (e.g. 0o640).
    existing = tmp_path / "existing.json"
    existing.write_bytes(b"old")
    os.chmod(existing, 0o640)
    _worker_errors.write_atomic_bytes(existing, b"new")
    assert existing.read_bytes() == b"new"
    assert stat.S_IMODE(existing.stat().st_mode) == 0o640

    # Strip special mode bits (setuid/setgid/sticky) when rewriting an existing file.
    special_mode = _worker_errors._target_file_mode
    real_lstat = os.lstat

    def _fake_lstat(path):
        st = real_lstat(path)
        if Path(path) == existing:
            return os.stat_result(
                (stat.S_IFREG | 0o4755, *st[1:]),
            )
        return st

    monkeypatch.setattr(os, "lstat", _fake_lstat)
    assert special_mode(existing) == 0o755
    monkeypatch.setattr(os, "lstat", real_lstat)

    # Real _current_umask() reads /proc/self/status when available.
    real_umask = os.umask(0o027)
    try:
        assert _worker_errors._current_umask() == 0o027
        # Fallback when /proc/self/status cannot be read probes with 0o077 and restores.
        seen_probes = []
        real_os_umask = os.umask

        def _spy_umask(mask):
            seen_probes.append(mask)
            return real_os_umask(mask)

        real_read_text = Path.read_text

        def _fail_proc(self, *args, **kwargs):
            if str(self) == "/proc/self/status":
                raise OSError("proc unavailable")
            return real_read_text(self, *args, **kwargs)

        monkeypatch.setattr(Path, "read_text", _fail_proc)
        monkeypatch.setattr(os, "umask", _spy_umask)
        assert _worker_errors._current_umask() == 0o027
        assert seen_probes == [0o077, 0o027]
        assert real_os_umask(0o027) == 0o027
        monkeypatch.setattr(os, "umask", real_os_umask)
        monkeypatch.setattr(Path, "read_text", real_read_text)
    finally:
        os.umask(real_umask)

    # New files follow 0o666 & ~umask rather than mkstemp's 0o600.
    monkeypatch.setattr(_worker_errors, "_current_umask", lambda: 0o022)
    created = tmp_path / "created.png"
    _worker_errors.write_atomic_bytes(created, b"png")
    assert stat.S_IMODE(created.stat().st_mode) == 0o644

    # Symlink target is replaced using the umask-derived mode rather than following target mode.
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"keep")
    os.chmod(secret, 0o600)
    link = tmp_path / "link.bin"
    link.symlink_to(secret)
    _worker_errors.write_atomic_bytes(link, b"replaced")
    assert not link.is_symlink()
    assert link.read_bytes() == b"replaced"
    assert stat.S_IMODE(link.stat().st_mode) == 0o644
    assert secret.read_bytes() == b"keep"
    assert stat.S_IMODE(secret.stat().st_mode) == 0o600

    # Failures in write() and fchmod() clean up temp files and leave prior target intact.
    target = tmp_path / "keep.bin"
    target.write_bytes(b"original")
    if hasattr(os, "fchmod"):

        def _fail_fchmod(_fd, _mode):
            raise OSError("fchmod failed")

        with monkeypatch.context() as m:
            m.setattr(os, "fchmod", _fail_fchmod)
            with pytest.raises(OSError, match="fchmod failed"):
                _worker_errors.write_atomic_bytes(target, b"updated")
        assert target.read_bytes() == b"original"
        assert list(tmp_path.glob("*.tmp")) == []

    import builtins

    real_open = builtins.open

    def _fail_write_open(fd, mode="r", *args, **kwargs):
        if isinstance(fd, int):
            assert kwargs.get("closefd") is False
        fh = real_open(fd, mode, *args, **kwargs)

        class _BoomFile:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                fh.close()
                return False

            def write(self, _data):
                raise OSError("disk full")

            def fileno(self):
                return fh.fileno()

        return _BoomFile()

    monkeypatch.setattr(builtins, "open", _fail_write_open)
    with pytest.raises(OSError, match="disk full"):
        _worker_errors.write_atomic_bytes(target, b"updated")
    monkeypatch.setattr(builtins, "open", real_open)
    assert target.read_bytes() == b"original"
    assert list(tmp_path.glob("*.tmp")) == []

    # pthread_sigmask blocks SIGINT and SIGTERM during temp creation and replace, restoring mask.
    calls = []
    if hasattr(signal, "pthread_sigmask"):
        real_sigmask = signal.pthread_sigmask
        initial_mask = set(real_sigmask(signal.SIG_BLOCK, ()))

        def _spy_sigmask(how, mask):
            calls.append((how, set(mask)))
            return real_sigmask(how, mask)

        monkeypatch.setattr(signal, "pthread_sigmask", _spy_sigmask)
        masked_out = tmp_path / "masked.bin"
        _worker_errors.write_atomic_bytes(masked_out, b"ok")
        assert len(calls) == 4
        assert calls[0][0] == signal.SIG_BLOCK
        assert {signal.SIGINT, signal.SIGTERM} <= calls[0][1]
        assert calls[1] == (signal.SIG_SETMASK, initial_mask)
        assert calls[2][0] == signal.SIG_BLOCK
        assert {signal.SIGINT, signal.SIGTERM} <= calls[2][1]
        assert calls[3] == (signal.SIG_SETMASK, initial_mask)
        assert set(real_sigmask(signal.SIG_BLOCK, ())) == initial_mask
    assert list(tmp_path.glob("*.tmp")) == []


def test_cli_installs_signal_handlers_before_popen(tmp_path, monkeypatch, capsys):
    import signal
    import sys

    from livingproof_sim_gazebo import cli

    events = []
    real_signal = signal.signal
    prior_sigint = signal.getsignal(signal.SIGINT)
    prior_sigterm = signal.getsignal(signal.SIGTERM)

    def _spy_signal(num, handler):
        if num in (signal.SIGINT, signal.SIGTERM):
            events.append(("signal", num, handler))
        return real_signal(num, handler)

    real_popen = cli.subprocess.Popen
    observed_blocked = []
    observed_cmds = []

    def _spy_popen(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args", ())
        if isinstance(cmd, (list, tuple)) and "livingproof_sim_gazebo._worker" in cmd:
            events.append(("popen",))
            observed_cmds.append(cmd)
            if hasattr(signal, "pthread_sigmask"):
                observed_blocked.append(
                    set(signal.pthread_sigmask(signal.SIG_BLOCK, ()))
                )
            raise OSError("boom")
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(cli.signal, "signal", _spy_signal)
    monkeypatch.setattr(cli.subprocess, "Popen", _spy_popen)
    monkeypatch.setattr(cli, "identity", lambda *_a, **_kw: {"gazebo": "8.0.0"})
    monkeypatch.setattr(
        sys, "argv", ["livingproof-sim-gazebo", "--output", str(tmp_path / "o.json")]
    )
    assert cli.main() == 2
    assert "Gazebo worker could not be started: boom" in capsys.readouterr().err
    popen_idx = events.index(("popen",))
    sig_events_before = [e[1] for e in events[:popen_idx] if e[0] == "signal"]
    assert signal.SIGINT in sig_events_before
    assert signal.SIGTERM in sig_events_before
    if hasattr(signal, "pthread_sigmask"):
        initial_blocked = set(signal.pthread_sigmask(signal.SIG_BLOCK, ()))
        assert observed_blocked == [initial_blocked | {signal.SIGINT, signal.SIGTERM}]
        if not {signal.SIGINT, signal.SIGTERM}.issubset(initial_blocked):
            assert observed_cmds and "SIG_UNBLOCK" in observed_cmds[0][3]
    assert signal.getsignal(signal.SIGINT) is prior_sigint
    assert signal.getsignal(signal.SIGTERM) is prior_sigterm

    # A SIGTERM delivered during Popen is deferred until assignment, then terminates the child.
    terminated = []

    class _FakeChild:
        pid = 12345
        returncode = None
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            terminated.append(("communicate", timeout))
            self.returncode = -signal.SIGTERM
            return ("", "")

        def wait(self, timeout=None):
            terminated.append(("wait", timeout))
            self.returncode = -signal.SIGTERM
            return self.returncode

    def _deferred_popen(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args", ())
        if isinstance(cmd, (list, tuple)) and "livingproof_sim_gazebo._worker" in cmd:
            handler = signal.getsignal(signal.SIGTERM)
            handler(signal.SIGTERM, None)
            return _FakeChild()
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(cli.subprocess, "Popen", _deferred_popen)
    monkeypatch.setattr(
        cli,
        "signal_process_group",
        lambda proc, sig, **kw: terminated.append((proc.pid, sig, kw)) or True,
    )
    assert cli.main() == 128 + signal.SIGTERM
    assert terminated[0] == (12345, signal.SIGTERM, {"fallback_kill": True})
    assert signal.getsignal(signal.SIGINT) is prior_sigint
    assert signal.getsignal(signal.SIGTERM) is prior_sigterm


def test_write_atomic_bytes_char_device_and_cli_directory_and_popen_guards(
    tmp_path, monkeypatch, capsys
):
    import os
    import signal
    from pathlib import Path

    from livingproof_sim_gazebo import _worker_errors, cli

    # /dev/null is written directly rather than via mkstemp + os.replace.
    def _forbid(*_a, **_kw):
        raise AssertionError("atomic temp replace must not run on char device/FIFO")

    monkeypatch.setattr(_worker_errors.tempfile, "mkstemp", _forbid)
    monkeypatch.setattr(_worker_errors.os, "replace", _forbid)
    _worker_errors.write_atomic_bytes(Path("/dev/null"), b'{"ok": true}\n')

    # Directory targets and is_dir OSError are rejected before identity() or Popen.
    called = []
    monkeypatch.setattr(cli, "identity", lambda _t: called.append("identity") or {})
    monkeypatch.setattr(
        cli.subprocess, "Popen", lambda *a, **kw: called.append("popen")
    )
    out_dir = tmp_path / "out_dir"
    out_dir.mkdir()
    for flag in ("--output", "--render-output"):
        monkeypatch.setattr(
            sys, "argv", ["livingproof-sim-gazebo", "--steps", "1", flag, str(out_dir)]
        )
        assert cli.main() == 2
        assert "is a directory" in capsys.readouterr().err
    real_is_dir = Path.is_dir

    def _deny_is_dir(self):
        if self.name == "denied.json":
            raise PermissionError("permission denied")
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", _deny_is_dir)
    for flag, msg in (
        ("--output", "Cannot write evidence"),
        ("--render-output", "Headless camera capture failed"),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "livingproof-sim-gazebo",
                "--steps",
                "1",
                flag,
                str(tmp_path / "denied.json"),
            ],
        )
        assert cli.main() == 2
        assert msg in capsys.readouterr().err
    monkeypatch.setattr(Path, "is_dir", real_is_dir)
    assert called == []

    # Popen OSError returns exit code 2 without traceback.
    monkeypatch.setattr(cli, "identity", lambda _t: {"gazebo": "8.0.0"})

    def _fail_popen(*_a, **_kw):
        raise OSError("cannot exec worker")

    monkeypatch.setattr(cli.subprocess, "Popen", _fail_popen)
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    assert cli.main() == 2
    assert "could not be started" in capsys.readouterr().err

    # Signal arriving during a failing Popen preserves 128 + signal.
    prior_sigint = signal.getsignal(signal.SIGINT)
    prior_sigterm = signal.getsignal(signal.SIGTERM)

    def _signal_then_fail_popen(*_a, **_kw):
        handler = signal.getsignal(signal.SIGTERM)
        handler(signal.SIGTERM, None)
        raise OSError("exec failed after signal")

    monkeypatch.setattr(cli.subprocess, "Popen", _signal_then_fail_popen)
    assert cli.main() == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGINT) is prior_sigint
    assert signal.getsignal(signal.SIGTERM) is prior_sigterm

    # FIFO target is written directly and stays a FIFO (mkstemp/replace still forbidden).
    if hasattr(os, "mkfifo"):
        import stat

        fifo = tmp_path / "out.fifo"
        os.mkfifo(fifo)
        rfd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
        try:
            _worker_errors.write_atomic_bytes(fifo, b"fifo-data")
            assert os.read(rfd, 64) == b"fifo-data"
            assert stat.S_ISFIFO(os.lstat(fifo).st_mode)
        finally:
            os.close(rfd)


def test_render_capture_signal_deferral_restart_cap_multi_png_and_deadline(
    tmp_path, monkeypatch
):
    import signal
    import time
    from pathlib import Path

    import pytest

    from livingproof_sim_gazebo import render

    prior_sigint = signal.getsignal(signal.SIGINT)
    prior_sigterm = signal.getsignal(signal.SIGTERM)
    terminated = []
    monkeypatch.setattr(render.time, "sleep", lambda _s: None)
    monkeypatch.setattr(
        render,
        "signal_process_group",
        lambda proc, sig, **_kw: terminated.append((proc.pid, sig)) or True,
    )

    class _Proc:
        def __init__(self, pid, dead=False):
            self.pid = pid
            self.returncode = None
            self._dead = dead

        def poll(self):
            return 1 if self._dead else None

        def wait(self, timeout=None):
            return 0

    # Signal arriving mid-Popen for gz topic is deferred until tracked and cleaned up.
    spawn_count = {"n": 0}

    def _signal_on_topic(cmd, **_kw):
        spawn_count["n"] += 1
        if cmd[cmd.index("gz") + 1] == "topic":
            handler = signal.getsignal(signal.SIGTERM)
            handler(signal.SIGTERM, None)
            return _Proc(702)
        return _Proc(701)

    monkeypatch.setattr(render.subprocess, "Popen", _signal_on_topic)
    with pytest.raises(render.RenderInterrupted) as exc_info:
        render.capture(tmp_path / "frame.png", time.monotonic() + 5.0)
    assert exc_info.value.number == signal.SIGTERM
    assert terminated == [(701, signal.SIGTERM), (702, signal.SIGTERM)]
    assert signal.getsignal(signal.SIGINT) is prior_sigint
    assert signal.getsignal(signal.SIGTERM) is prior_sigterm

    # Signal arriving during a failing Popen still raises RenderInterrupted.
    terminated.clear()

    def _signal_then_fail_sim(_cmd, **_kw):
        handler = signal.getsignal(signal.SIGTERM)
        handler(signal.SIGTERM, None)
        raise OSError("gz sim exec failed")

    monkeypatch.setattr(render.subprocess, "Popen", _signal_then_fail_sim)
    with pytest.raises(render.RenderInterrupted) as exc_fail:
        render.capture(tmp_path / "frame_fail.png", time.monotonic() + 5.0)
    assert exc_fail.value.number == signal.SIGTERM
    assert signal.getsignal(signal.SIGINT) is prior_sigint
    assert signal.getsignal(signal.SIGTERM) is prior_sigterm

    # Repeated gz topic exits stop after the retry cap instead of looping forever.
    topic_spawns = {"n": 0}

    def _dead_topic(cmd, **_kw):
        if cmd[cmd.index("gz") + 1] == "sim":
            return _Proc(801, dead=False)
        topic_spawns["n"] += 1
        return _Proc(810 + topic_spawns["n"], dead=True)

    monkeypatch.setattr(render.subprocess, "Popen", _dead_topic)
    with pytest.raises(RuntimeError, match="stopped repeatedly"):
        render.capture(tmp_path / "frame2.png", time.monotonic() + 30.0)
    assert topic_spawns["n"] == 6  # initial launch + 5 restarts

    # Truncated images[0] does not block a complete images[1].
    valid_png = _make_test_png()

    def _write_two_pngs(cmd, **_kw):
        if cmd[cmd.index("gz") + 1] == "sim":
            world_path = Path(cmd[-1])
            frames_dir = world_path.parent / "frames"
            (frames_dir / "001.png").write_bytes(render._PNG_SIGNATURE + b"trunc")
            (frames_dir / "002.png").write_bytes(valid_png)
            return _Proc(901)
        return _Proc(902)

    out_png = tmp_path / "ok.png"
    monkeypatch.setattr(render.subprocess, "Popen", _write_two_pngs)
    render.capture(out_png, time.monotonic() + 5.0)
    assert out_png.read_bytes() == valid_png

    # Deadline expiry during the final 0.2s wait prevents writing output even if valid PNG lands.
    late_ref: dict[str, Path] = {}

    def _write_incomplete_png(cmd, **_kw):
        if cmd[cmd.index("gz") + 1] == "sim":
            world_path = Path(cmd[-1])
            frames_dir = world_path.parent / "frames"
            (frames_dir / "001.png").write_bytes(render._PNG_SIGNATURE + b"trunc")
            late_ref["frame"] = frames_dir / "001.png"
            return _Proc(903)
        return _Proc(904)

    clock = {"now": 10.0}

    def _fake_monotonic():
        return clock["now"]

    def _advance_clock(_s):
        if "frame" in late_ref:
            late_ref["frame"].write_bytes(valid_png)
        clock["now"] = 20.0

    monkeypatch.setattr(render.subprocess, "Popen", _write_incomplete_png)
    monkeypatch.setattr(render.time, "monotonic", _fake_monotonic)
    monkeypatch.setattr(render.time, "sleep", _advance_clock)
    out_late = tmp_path / "late.png"
    with pytest.raises(TimeoutError, match="before the deadline"):
        render.capture(out_late, 15.0)
    assert not out_late.exists()


def test_cli_render_hash_fifo_nonblock_parent_stat_timeout_and_render_guards(
    tmp_path, monkeypatch, capsys
):
    import errno
    import hashlib
    import json
    import os
    import sys
    from pathlib import Path

    import pytest

    from livingproof_sim_gazebo import _worker_errors, cli, render

    # 1. write_atomic_bytes fails fast with ENXIO on a FIFO with no reader and refuses symlink-to-dir.
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "no-reader.fifo"
        os.mkfifo(fifo)
        with pytest.raises(OSError) as exc_info:
            _worker_errors.write_atomic_bytes(fifo, b"hello")
        assert exc_info.value.errno == errno.ENXIO

    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    dir_link = tmp_path / "dir_link"
    dir_link.symlink_to(real_dir, target_is_directory=True)
    with pytest.raises(IsADirectoryError):
        _worker_errors.write_atomic_bytes(dir_link, b"nope")
    assert dir_link.is_symlink() and real_dir.is_dir()

    # 2. Pre-flight rejects /dev/null/out.json (not S_ISDIR), /dev/null/sub/out.json (ENOTDIR),
    #    and broken-symlink parent directories before identity() or Popen.
    broken_parent = tmp_path / "broken_parent"
    broken_parent.symlink_to(tmp_path / "does_not_exist")
    called = []
    monkeypatch.setattr(cli, "identity", lambda _t: called.append("identity") or {})
    monkeypatch.setattr(
        cli.subprocess, "Popen", lambda *a, **kw: called.append("popen")
    )
    for bad_path, expected_msg in (
        ("/dev/null/out.json", "not a directory"),
        ("/dev/null/sub/out.json", "not a directory"),
        (str(broken_parent / "sub" / "out.json"), "broken symlink"),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            ["livingproof-sim-gazebo", "--steps", "1", "--output", bad_path],
        )
        assert cli.main() == 2
        assert expected_msg in capsys.readouterr().err.lower()
    assert called == []

    # 2b. FIFO write > 64 KiB completes cleanly to an active reader after clearing O_NONBLOCK.
    if hasattr(os, "mkfifo"):
        import threading

        big_fifo = tmp_path / "big.fifo"
        os.mkfifo(big_fifo)
        big_payload = b"X" * (128 * 1024)
        chunks = []
        rfd = os.open(big_fifo, os.O_RDONLY | os.O_NONBLOCK)
        reader_done = threading.Event()

        def _drain():
            import select

            try:
                while len(b"".join(chunks)) < len(big_payload):
                    ready, _, _ = select.select([rfd], [], [], 2.0)
                    if not ready:
                        break
                    chunk = os.read(rfd, 65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
            finally:
                reader_done.set()

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        try:
            _worker_errors.write_atomic_bytes(big_fifo, big_payload)
            assert reader_done.wait(timeout=5.0)
            assert b"".join(chunks) == big_payload
        finally:
            os.close(rfd)

    # 3. Huge finite --timeout slices communicate() instead of overflowing INT32 ms,
    #    retrying on intermediate TimeoutExpired without losing buffered output;
    #    --render-output /dev/null records the PNG payload digest rather than sha256(b"").
    seen_timeouts = []
    seen_stdin = []
    comm_calls = {"n": 0}

    class _OkProc:
        args = ("worker",)
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            seen_timeouts.append(timeout)
            comm_calls["n"] += 1
            if comm_calls["n"] == 1:
                raise subprocess.TimeoutExpired(self.args, timeout)
            return (_valid_evidence_json(1), "")

    def _ok_popen(*_a, **kw):
        seen_stdin.append(kw.get("stdin"))
        return _OkProc()

    valid_png = _make_test_png()
    expected_sha = hashlib.sha256(valid_png).hexdigest()
    monkeypatch.setattr(
        cli, "identity", lambda _t: {"engine": "Gazebo Sim, version 8.0"}
    )
    monkeypatch.setattr(cli.subprocess, "Popen", _ok_popen)
    monkeypatch.setattr(render, "capture", lambda _out, _dl: expected_sha)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--timeout",
            "1000000000",
            "--render-output",
            "/dev/null",
        ],
    )
    assert cli.main() == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["render_sha256"] == expected_sha
    assert seen_timeouts == [2_000_000.0, 2_000_000.0]
    assert seen_stdin == [subprocess.DEVNULL]

    # 4. ValueError escaping render.capture() maps to exit code 2.
    def _boom_capture(_out, _dl):
        raise ValueError("bad env byte")

    monkeypatch.setattr(render, "capture", _boom_capture)
    assert cli.main() == 2
    assert "Headless camera capture failed: bad env byte" in capsys.readouterr().err

    # 5. render.capture() returns SHA-256, skips invalid-magic images[0] when images[1] is valid,
    #    re-globs after the 0.2s wait, and clamps sleeps to remaining deadline.
    monkeypatch.undo()
    slept = []
    clock = {"now": 100.0}

    class _RenderProc:
        def __init__(self, pid, frames_dir=None, write_on_sleep=False):
            self.pid = pid
            self.returncode = None
            self._frames = frames_dir
            self._write_on_sleep = write_on_sleep
            self._polled = False

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    sim_ref = {}

    def _magic_and_reglob_popen(cmd, **kw):
        assert kw.get("stdin") is subprocess.DEVNULL
        if cmd[cmd.index("gz") + 1] == "sim":
            frames_dir = Path(cmd[-1]).parent / "frames"
            (frames_dir / "001.png").write_bytes(b"NOT_A_PNG")
            p = _RenderProc(111, frames_dir=frames_dir, write_on_sleep=True)
            sim_ref["proc"] = p
            return p
        return _RenderProc(112)

    def _sleep_writes_valid(secs):
        slept.append(secs)
        clock["now"] += secs
        if "proc" in sim_ref and sim_ref["proc"]._write_on_sleep:
            sim_ref["proc"]._write_on_sleep = False
            (sim_ref["proc"]._frames / "002.png").write_bytes(valid_png)
            sim_ref["proc"].returncode = 0

    monkeypatch.setattr(render.subprocess, "Popen", _magic_and_reglob_popen)
    monkeypatch.setattr(render.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(render.time, "sleep", _sleep_writes_valid)
    monkeypatch.setattr(render, "signal_process_group", lambda _p, _s, **_kw: True)
    out_png = tmp_path / "reglob.png"
    assert render.capture(out_png, 105.0) == expected_sha
    assert out_png.read_bytes() == valid_png
    assert slept == [0.2]

    # 6. Clamped sleep never overshoots deadline and skips trailing 0.1s sleep.
    slept.clear()
    clock["now"] = 100.0

    def _trunc_popen(cmd, **kw):
        assert kw.get("stdin") is subprocess.DEVNULL
        if cmd[cmd.index("gz") + 1] == "sim":
            frames_dir = Path(cmd[-1]).parent / "frames"
            (frames_dir / "001.png").write_bytes(render._PNG_SIGNATURE + b"trunc")
        return _RenderProc(113)

    monkeypatch.setattr(render.subprocess, "Popen", _trunc_popen)
    out_clamped = tmp_path / "clamped.png"
    with pytest.raises(TimeoutError, match="before the deadline"):
        render.capture(out_clamped, 100.05)
    assert not out_clamped.exists()
    assert len(slept) == 1 and abs(slept[0] - 0.05) < 1e-9


def test_fifo_deadline_cli_write_signals_and_incomplete_png_polling(
    tmp_path, monkeypatch, capsys
):
    import os
    import signal
    import sys
    import threading
    import time
    from pathlib import Path

    import pytest

    from livingproof_sim_gazebo import _worker_errors, cli, render

    # 1. Connected-but-stalled FIFO reader times out when deadline is supplied
    #    (while an active draining reader completes > 64 KiB cleanly under deadline).
    if hasattr(os, "mkfifo"):
        stalled_fifo = tmp_path / "stalled.fifo"
        os.mkfifo(stalled_fifo)
        rfd = os.open(stalled_fifo, os.O_RDONLY | os.O_NONBLOCK)
        try:
            started = time.monotonic()
            with pytest.raises(TimeoutError, match="timed out writing"):
                _worker_errors.write_atomic_bytes(
                    stalled_fifo,
                    b"Z" * (512 * 1024),
                    deadline=started + 0.15,
                )
            assert (time.monotonic() - started) < 2.0
        finally:
            os.close(rfd)

        active_fifo = tmp_path / "active.fifo"
        os.mkfifo(active_fifo)
        payload = b"A" * (128 * 1024)
        chunks = []
        rfd2 = os.open(active_fifo, os.O_RDONLY | os.O_NONBLOCK)
        done = threading.Event()

        def _drain():
            import select

            try:
                while len(b"".join(chunks)) < len(payload):
                    ready, _, _ = select.select([rfd2], [], [], 2.0)
                    if not ready:
                        break
                    chunk = os.read(rfd2, 65536)
                    if not chunk:
                        break
                    chunks.append(chunk)
            finally:
                done.set()

        threading.Thread(target=_drain, daemon=True).start()
        try:
            _worker_errors.write_atomic_bytes(
                active_fifo, payload, deadline=time.monotonic() + 5.0
            )
            assert done.wait(timeout=5.0)
            assert b"".join(chunks) == payload
        finally:
            os.close(rfd2)

    # 2. Without deadline, O_NONBLOCK is cleared for S_ISCHR as well as S_ISFIFO.
    if _worker_errors.fcntl is not None and hasattr(os, "O_NONBLOCK"):
        cleared_fds = []
        real_fcntl = _worker_errors.fcntl.fcntl

        def _spy_fcntl(fd, cmd, *args):
            if cmd == _worker_errors.fcntl.F_SETFL:
                cleared_fds.append(args[0])
            return real_fcntl(fd, cmd, *args)

        monkeypatch.setattr(_worker_errors.fcntl, "fcntl", _spy_fcntl)
        _worker_errors.write_atomic_bytes(Path("/dev/null"), b"ok")
        assert cleared_fds and all(not (flags & os.O_NONBLOCK) for flags in cleared_fds)
        monkeypatch.setattr(_worker_errors.fcntl, "fcntl", real_fcntl)

    # 3. cli.main() passes deadline to write_atomic_bytes and maps TimeoutError -> 124
    #    and SIGTERM -> 143 with handlers restored.
    class _OkProc:
        pid = 123
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            return _valid_evidence_json(1), ""

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    seen_deadlines = []

    def _timeout_write(_target, _data, *, deadline=None):
        seen_deadlines.append(deadline)
        raise TimeoutError("stalled")

    monkeypatch.setattr(cli, "identity", lambda _t: {"version": "0.0.0"})
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: _OkProc())
    monkeypatch.setattr(cli, "write_atomic_bytes", _timeout_write)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--timeout",
            "30",
            "--output",
            str(tmp_path / "out.json"),
        ],
    )
    assert cli.main() == 124
    assert seen_deadlines and seen_deadlines[0] is not None
    assert "exceeded 30s while writing evidence" in capsys.readouterr().err
    assert signal.getsignal(signal.SIGINT) is prev_int
    assert signal.getsignal(signal.SIGTERM) is prev_term

    def _sigterm_write(_target, _data, *, deadline=None):
        handler = signal.getsignal(signal.SIGTERM)
        handler(signal.SIGTERM, None)

    monkeypatch.setattr(cli, "write_atomic_bytes", _sigterm_write)
    assert cli.main() == 128 + signal.SIGTERM
    assert signal.getsignal(signal.SIGINT) is prev_int
    assert signal.getsignal(signal.SIGTERM) is prev_term

    # Signal arriving while switching to SIG_IGN retries cleanly and restores handlers.
    real_sig = signal.signal
    flaky_done = {"done": False}

    def _flaky_write_sig(num, handler):
        if (
            handler is signal.SIG_IGN
            and num == signal.SIGTERM
            and not flaky_done["done"]
        ):
            flaky_done["done"] = True
            cur = signal.getsignal(signal.SIGTERM)
            cur(signal.SIGTERM, None)
        return real_sig(num, handler)

    monkeypatch.setattr(cli.signal, "signal", _flaky_write_sig)
    monkeypatch.setattr(cli, "write_atomic_bytes", _timeout_write)
    assert cli.main() == 124
    assert flaky_done["done"] is True
    assert signal.getsignal(signal.SIGINT) is prev_int
    assert signal.getsignal(signal.SIGTERM) is prev_term
    monkeypatch.setattr(cli.signal, "signal", real_sig)

    # 4. render.capture() wraps gz sim and gz topic with isolated PR_SET_PDEATHSIG on Linux
    #    and keeps polling when images[0] is invalid magic while images[1] is a 4-byte
    #    PNG signature prefix or an incomplete PNG without IEND.
    monkeypatch.undo()
    seen_cmds = []
    valid_png = _make_test_png()
    frames_ref = {}
    sleeps = {"n": 0}
    render_deadlines = []
    real_write_atomic = render.write_atomic_bytes

    def _spy_write(target, data, *, deadline=None):
        render_deadlines.append(deadline)
        return real_write_atomic(target, data, deadline=deadline)

    class _SimProc:
        def __init__(self, pid):
            self.pid = pid
            self.returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return 0

    def _popen(cmd, **_kw):
        seen_cmds.append(cmd)
        if cmd[cmd.index("gz") + 1] == "sim":
            frames_dir = Path(cmd[-1]).parent / "frames"
            frames_ref["dir"] = frames_dir
            (frames_dir / "001.png").write_bytes(b"NOT_A_PNG")
            (frames_dir / "002.png").write_bytes(render._PNG_SIGNATURE[:4])
            return _SimProc(901)
        return _SimProc(902)

    def _sleep(_secs):
        sleeps["n"] += 1
        if sleeps["n"] == 2:
            (frames_ref["dir"] / "002.png").write_bytes(
                render._PNG_SIGNATURE + b"writing"
            )
        elif sleeps["n"] == 4:
            (frames_ref["dir"] / "002.png").write_bytes(valid_png)

    monkeypatch.setattr(render, "write_atomic_bytes", _spy_write)
    monkeypatch.setattr(render.subprocess, "Popen", _popen)
    monkeypatch.setattr(render.time, "sleep", _sleep)
    monkeypatch.setattr(render, "signal_process_group", lambda _p, _s, **_kw: True)
    out_png = tmp_path / "mixed.png"
    target_deadline = time.monotonic() + 5.0
    render.capture(out_png, target_deadline)
    assert out_png.read_bytes() == valid_png
    assert render_deadlines == [target_deadline]
    assert sleeps["n"] >= 4
    if sys.platform == "linux":
        for cmd in seen_cmds:
            assert cmd[0] == sys.executable
            assert cmd[1:3] == ["-I", "-c"]
            assert "prctl(1, int(signal.SIGKILL)" in cmd[3]


def test_fifo_large_deadline_slices_selector_and_covers_edge_cases(
    tmp_path, monkeypatch
):
    """Large FIFO deadlines slice sel.select() instead of raising OverflowError."""
    import errno
    import os
    import selectors
    import signal
    import threading
    import time

    import pytest

    from livingproof_sim_gazebo import _worker_errors as we

    if not hasattr(os, "mkfifo"):
        pytest.skip("POSIX FIFOs required")

    fifo = tmp_path / "out.fifo"
    os.mkfifo(fifo)
    payload = b"X" * (256 * 1024)
    seen_timeouts: list[float] = []
    real_poll_cls = getattr(selectors, "PollSelector", selectors.SelectSelector)

    class _SpySelector:
        def __init__(self):
            self._inner = real_poll_cls()

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def register(self, fileobj, events, data=None):
            return self._inner.register(fileobj, events, data)

        def select(self, timeout=None):
            seen_timeouts.append(timeout)
            return self._inner.select(timeout)

    monkeypatch.setattr(we.selectors, "PollSelector", _SpySelector)
    chunks: list[bytes] = []
    rfd = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)

    def _reader():
        import select

        time.sleep(0.05)
        while True:
            ready, _, _ = select.select([rfd], [], [], 2.0)
            if not ready:
                break
            try:
                buf = os.read(rfd, 65536)
            except BlockingIOError:
                continue
            if not buf:
                break
            chunks.append(buf)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    try:
        we.write_atomic_bytes(
            fifo, payload, deadline=time.monotonic() + 1_000_000_000.0
        )
    finally:
        t.join(timeout=2.0)
        os.close(rfd)
    assert not t.is_alive()
    assert b"".join(chunks) == payload
    assert seen_timeouts and max(seen_timeouts) <= we.MAX_WAIT_SLICE

    # Expired and NaN deadlines fail before creating a regular file.
    missing = tmp_path / "expired.json"
    for bad_deadline in (time.monotonic() - 0.1, float("nan")):
        with pytest.raises(TimeoutError, match="timed out writing"):
            we.write_atomic_bytes(missing, b"{}", deadline=bad_deadline)
        assert not missing.exists()

    # SelectSelector fallback + closed reader propagates BrokenPipeError (EPIPE).
    monkeypatch.delattr(we.selectors, "PollSelector", raising=False)
    epipe_fifo = tmp_path / "epipe.fifo"
    os.mkfifo(epipe_fifo)
    r_fd = os.open(epipe_fifo, os.O_RDONLY | os.O_NONBLOCK)
    w_fd = os.open(epipe_fifo, os.O_WRONLY | os.O_NONBLOCK)
    os.close(r_fd)
    try:
        with pytest.raises(BrokenPipeError) as exc_ep:
            we._write_nonblocking_with_deadline(
                w_fd, b"abc", epipe_fifo, time.monotonic() + 1_000_000_000.0
            )
        assert exc_ep.value.errno == errno.EPIPE
    finally:
        os.close(w_fd)

    # Atomic close, replace, dir fsync, and error cleanup run with signals blocked.
    if hasattr(signal, "pthread_sigmask"):
        blocked_depth = 0
        events: list[tuple[str, bool]] = []
        real_mask = signal.pthread_sigmask
        real_replace = we.os.replace
        real_fsync = we.os.fsync
        real_close = we.os.close
        real_unlink = we.Path.unlink

        def _spy_mask(how, mask):
            nonlocal blocked_depth
            if how == signal.SIG_BLOCK:
                blocked_depth += 1
            elif how == signal.SIG_SETMASK:
                blocked_depth = max(0, blocked_depth - 1)
            return real_mask(how, mask)

        def _spy_replace(src, dst):
            events.append(("replace", blocked_depth > 0))
            return real_replace(src, dst)

        def _spy_fsync(fd):
            events.append(("fsync", blocked_depth > 0))
            return real_fsync(fd)

        def _spy_close(fd):
            events.append(("close", blocked_depth > 0))
            return real_close(fd)

        def _spy_unlink(self, *a, **kw):
            events.append(("unlink", blocked_depth > 0))
            return real_unlink(self, *a, **kw)

        monkeypatch.setattr(we.signal, "pthread_sigmask", _spy_mask)
        monkeypatch.setattr(we.os, "replace", _spy_replace)
        monkeypatch.setattr(we.os, "fsync", _spy_fsync)
        monkeypatch.setattr(we.os, "close", _spy_close)
        monkeypatch.setattr(we.Path, "unlink", _spy_unlink)
        out = tmp_path / "masked.json"
        we.write_atomic_bytes(out, b"{}")
        assert out.read_bytes() == b"{}"
        assert ("close", True) in events
        assert ("replace", True) in events
        replace_idx = events.index(("replace", True))
        assert ("fsync", True) in events[replace_idx + 1 :]

        def _boom_replace(_src, _dst):
            raise OSError("replace failed")

        events.clear()
        monkeypatch.setattr(we.os, "replace", _boom_replace)
        with pytest.raises(OSError, match="replace failed"):
            we.write_atomic_bytes(tmp_path / "cleanup.json", b"{}")
        assert ("unlink", True) in events

        # Ambiguous io.open failure still closes the temp fd exactly once (closefd=False).
        closed_fds: list[int] = []
        created_fds: list[int] = []
        real_mkstemp = we.tempfile.mkstemp

        def _spy_mkstemp(*a, **kw):
            fd, path = real_mkstemp(*a, **kw)
            created_fds.append(fd)
            return fd, path

        def _boom_open(fd, *a, **kw):
            assert kw.get("closefd") is False
            raise MemoryError("buffered writer boom")

        def _track_close(fd):
            closed_fds.append(fd)
            return real_close(fd)

        monkeypatch.setattr(we.tempfile, "mkstemp", _spy_mkstemp)
        monkeypatch.setattr(we.builtins, "open", _boom_open)
        monkeypatch.setattr(we.os, "close", _track_close)
        with pytest.raises(MemoryError, match="buffered writer boom"):
            we.write_atomic_bytes(tmp_path / "open-boom.json", b"{}")
        assert len(created_fds) == 1
        assert closed_fds == created_fds


def test_render_capture_short_non_png_fails_fast(tmp_path, monkeypatch):
    """A 1-7 byte non-PNG frame fails fast instead of polling until TimeoutError."""
    import time
    from pathlib import Path

    import pytest

    from livingproof_sim_gazebo import render

    class _SimProc:
        def __init__(self, pid):
            self.pid = pid

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    def _popen(cmd, **_kw):
        if cmd[cmd.index("gz") + 1] == "sim":
            frames_dir = Path(cmd[-1]).parent / "frames"
            (frames_dir / "001.png").write_bytes(b"BAD")
            return _SimProc(911)
        return _SimProc(912)

    monkeypatch.setattr(render.subprocess, "Popen", _popen)
    monkeypatch.setattr(render.time, "sleep", lambda _s: None)
    monkeypatch.setattr(render, "signal_process_group", lambda _p, _s, **_kw: True)
    with pytest.raises(RuntimeError, match="camera output was not a PNG"):
        render.capture(tmp_path / "bad.png", time.monotonic() + 5.0)


def test_render_capture_nan_deadline_png_chunks_races_and_home_fallback(
    tmp_path, monkeypatch
):
    """Cover NaN deadlines, chunk validation, polling/exit races, and writable HOME fallback."""
    import hashlib
    import time
    from pathlib import Path

    import pytest

    from livingproof_sim_gazebo import render

    spawned: list[list[str]] = []
    envs: list[dict] = []

    class _SimProc:
        def __init__(self, pid, returncode=None):
            self.pid = pid
            self.returncode = returncode

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return 0

    # 1. NaN deadline fails before spawning subprocesses.
    monkeypatch.setattr(
        render.subprocess, "Popen", lambda cmd, **_kw: spawned.append(cmd)
    )
    with pytest.raises(TimeoutError, match="before the deadline"):
        render.capture(tmp_path / "nan.png", float("nan"))
    assert spawned == []

    # 2. Invalid PNG chunk structures are rejected even with valid signature and IEND.
    valid_png = _make_test_png()
    bad_crc = bytearray(valid_png)
    bad_crc[20] ^= 0xFF
    ihdr_data = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    ihdr_chunk = (
        struct.pack(">I", 13)
        + b"IHDR"
        + ihdr_data
        + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF)
    )
    bad_payloads = [
        render._PNG_SIGNATURE + render._PNG_IEND,
        render._PNG_SIGNATURE + ihdr_chunk + render._PNG_IEND,
        render._PNG_SIGNATURE + ihdr_chunk + struct.pack(">I", 0x80000000) + b"IDAT",
        render._PNG_SIGNATURE
        + ihdr_chunk
        + struct.pack(">I", 0)
        + b"\x00\x01\x02\x03"
        + struct.pack(">I", zlib.crc32(b"\x00\x01\x02\x03") & 0xFFFFFFFF)
        + render._PNG_IEND,
        bytes(bad_crc),
        valid_png + b"extra",
        render._PNG_SIGNATURE
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">IIBBBBB", 0, 1, 8, 2, 0, 0, 0)
        + struct.pack(
            ">I",
            zlib.crc32(b"IHDR" + struct.pack(">IIBBBBB", 0, 1, 8, 2, 0, 0, 0))
            & 0xFFFFFFFF,
        )
        + render._PNG_IEND,
    ]
    monkeypatch.setattr(render.time, "sleep", lambda _s: None)
    monkeypatch.setattr(render, "signal_process_group", lambda _p, _s, **_kw: True)
    for idx, payload in enumerate(bad_payloads):

        def _bad_popen(cmd, _payload=payload, **_kw):
            if cmd[cmd.index("gz") + 1] == "sim":
                frames_dir = Path(cmd[-1]).parent / "frames"
                (frames_dir / "001.png").write_bytes(_payload)
                return _SimProc(920)
            return _SimProc(921)

        out = tmp_path / f"bad_chunk_{idx}.png"
        monkeypatch.setattr(render.subprocess, "Popen", _bad_popen)
        with pytest.raises(RuntimeError, match="camera output was not a PNG"):
            render.capture(out, time.monotonic() + 5.0)
        assert not out.exists()

    # 3. Complete PNG present with <0.2s remaining returns without sleeping into timeout.
    clock = {"now": 100.0}
    slept: list[float] = []

    def _sleep_advance(secs):
        slept.append(secs)
        clock["now"] += secs

    def _immediate_valid_popen(cmd, **kw):
        envs.append(kw.get("env", {}))
        if cmd[cmd.index("gz") + 1] == "sim":
            frames_dir = Path(cmd[-1]).parent / "frames"
            (frames_dir / "001.png").write_bytes(valid_png)
            return _SimProc(930)
        return _SimProc(931)

    monkeypatch.setenv("HOME", "")
    monkeypatch.setattr(render.subprocess, "Popen", _immediate_valid_popen)
    monkeypatch.setattr(render.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(render.time, "sleep", _sleep_advance)
    out_fast = tmp_path / "fast.png"
    assert render.capture(out_fast, 100.05) == hashlib.sha256(valid_png).hexdigest()
    assert out_fast.read_bytes() == valid_png
    assert slept == []
    assert envs[0]["HOME"] and envs[0]["XDG_CACHE_HOME"] == envs[0]["HOME"]

    # Non-directory HOME and non-directory XDG_CACHE_HOME also fall back cleanly.
    not_a_dir = tmp_path / "not_a_dir"
    not_a_dir.write_text("x", encoding="utf-8")
    envs.clear()
    monkeypatch.setenv("HOME", str(not_a_dir))
    assert (
        render.capture(tmp_path / "fast_file_home.png", 100.05)
        == hashlib.sha256(valid_png).hexdigest()
    )
    assert envs[0]["HOME"] != str(not_a_dir)
    assert envs[0]["XDG_CACHE_HOME"] == envs[0]["HOME"]
    envs.clear()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CACHE_HOME", str(not_a_dir))
    assert (
        render.capture(tmp_path / "fast_bad_cache.png", 100.05)
        == hashlib.sha256(valid_png).hexdigest()
    )
    assert envs[0]["HOME"] == str(tmp_path)
    assert envs[0]["XDG_CACHE_HOME"] != str(not_a_dir)

    # 4. PNG written right before gz sim exits (poll() == 0) is still captured.
    clock["now"] = 100.0
    sim_box: dict[str, _SimProc] = {}

    def _exit_race_popen(cmd, **_kw):
        if cmd[cmd.index("gz") + 1] == "sim":
            frames_dir = Path(cmd[-1]).parent / "frames"
            p = _SimProc(940)
            p._frames = frames_dir  # type: ignore[attr-defined]
            sim_box["sim"] = p
            return p
        return _SimProc(941)

    def _sleep_write_and_exit(secs):
        clock["now"] += secs
        p = sim_box["sim"]
        (p._frames / "001.png").write_bytes(valid_png)  # type: ignore[attr-defined]
        p.returncode = 0

    monkeypatch.setattr(render.subprocess, "Popen", _exit_race_popen)
    monkeypatch.setattr(render.time, "sleep", _sleep_write_and_exit)
    out_race = tmp_path / "race.png"
    assert render.capture(out_race, 105.0) == hashlib.sha256(valid_png).hexdigest()
    assert out_race.read_bytes() == valid_png


def test_write_atomic_bytes_cleans_temp_file_when_path_wrapper_fails(
    tmp_path, monkeypatch
):
    """If Path(raw_path) fails after mkstemp(), close FD and unlink the temp file."""
    from pathlib import Path

    import pytest

    from livingproof_sim_gazebo import _worker_errors as we

    created: list[tuple[int, str]] = []
    closed_fds: list[int] = []
    real_mkstemp = we.tempfile.mkstemp
    real_close = we.os.close

    def _spy_mkstemp(*a, **kw):
        fd, raw_path = real_mkstemp(*a, **kw)
        created.append((fd, raw_path))
        return fd, raw_path

    def _boom_path(val):
        if created and str(val) == created[0][1]:
            raise MemoryError("Path wrapper boom")
        return Path(val)

    def _track_close(fd):
        closed_fds.append(fd)
        return real_close(fd)

    monkeypatch.setattr(we.tempfile, "mkstemp", _spy_mkstemp)
    monkeypatch.setattr(we, "Path", _boom_path)
    monkeypatch.setattr(we.os, "close", _track_close)
    with pytest.raises(MemoryError, match="Path wrapper boom"):
        we.write_atomic_bytes(tmp_path / "target.json", b"{}")
    assert len(created) == 1
    assert closed_fds == [created[0][0]]
    assert list(tmp_path.iterdir()) == []


def test_strict_png_validation_render_guards_and_cli_nul_pdeathsig(
    tmp_path, monkeypatch, capsys
):
    import struct
    import sys
    import zlib

    import pytest

    from livingproof_sim_gazebo import _worker_errors as we
    from livingproof_sim_gazebo import cli, render

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    def _png(ihdr: bytes, chunks: list[tuple[bytes, bytes]]) -> bytes:
        out = bytearray(we.PNG_SIGNATURE)
        out += _chunk(b"IHDR", ihdr)
        for ctype, data in chunks:
            out += _chunk(ctype, data)
        out += _chunk(b"IEND", b"")
        return bytes(out)

    # Valid multi-IDAT RGB PNG, indexed PLTE PNG, and Adam7 interlaced PNG pass.
    raw_1x1 = b"\x00\x01\x02\x03"
    z_full = zlib.compress(raw_1x1)
    ihdr_1x1_rgb = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    assert (
        render._classify_png(
            _png(ihdr_1x1_rgb, [(b"IDAT", z_full[:-3]), (b"IDAT", z_full[-3:])])
        )
        == "valid"
    )
    ihdr_1x1_idx = struct.pack(">IIBBBBB", 1, 1, 8, 3, 0, 0, 0)
    assert (
        render._classify_png(
            _png(
                ihdr_1x1_idx,
                [(b"PLTE", b"\x01\x02\x03"), (b"IDAT", zlib.compress(b"\x00\x00"))],
            )
        )
        == "valid"
    )
    ihdr_adam7 = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 1)
    # 2x2 Adam7 passes: (0,0,8,8)->1x1 (4B), (1,0,2,2)->1x1 (4B), (0,1,1,2)->2x1 (7B)
    adam7_raw = (
        (b"\x00\x01\x02\x03")
        + (b"\x00\x04\x05\x06")
        + (b"\x00\x07\x08\x09\x0a\x0b\x0c")
    )
    assert (
        render._classify_png(_png(ihdr_adam7, [(b"IDAT", zlib.compress(adam7_raw))]))
        == "valid"
    )

    # Expected size check rejects wrong dimensions.
    assert (
        render._classify_png(
            _png(ihdr_1x1_rgb, [(b"IDAT", z_full)]), expected_size=(2, 2)
        )
        == "invalid"
    )

    # All malformed/corrupt/oversized PNG cases return "invalid".
    bad_cases = [
        _png(struct.pack(">IIBBBBB", 1, 1, 3, 99, 1, 1, 2), [(b"IDAT", z_full)]),
        _png(
            struct.pack(">IIBBBBB", 0xFFFFFFFF, 0xFFFFFFFF, 8, 2, 0, 0, 0),
            [(b"IDAT", z_full)],
        ),
        _png(ihdr_1x1_rgb, [(b"IDAT", b"not zlib at all")]),
        _png(
            ihdr_1x1_rgb,
            [(b"IDAT", z_full[:-2]), (b"tEXt", b"k\x00v"), (b"IDAT", z_full[-2:])],
        ),
        _png(ihdr_1x1_rgb, [(b"XYZW", b""), (b"IDAT", z_full)]),
        _png(ihdr_1x1_rgb, [(b"tExT", b"k\x00v"), (b"IDAT", z_full)]),
        _png(ihdr_1x1_idx, [(b"IDAT", zlib.compress(b"\x00\x00"))]),
        _png(
            struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0),
            [(b"PLTE", b"\x00\x00\x00"), (b"IDAT", zlib.compress(b"\x00\x00"))],
        ),
        _png(
            ihdr_1x1_idx,
            [
                (b"PLTE", b"\x00\x00\x00"),
                (b"PLTE", b"\x00\x00\x00"),
                (b"IDAT", zlib.compress(b"\x00\x00")),
            ],
        ),
        _png(ihdr_1x1_rgb, [(b"IDAT", z_full), (b"PLTE", b"\x00\x00\x00")]),
        _png(ihdr_1x1_rgb, [(b"IDAT", zlib.compress(b"\x00"))]),
        _png(ihdr_1x1_rgb, [(b"IDAT", zlib.compress(b"\x63\x01\x02\x03"))]),
        _png(ihdr_1x1_rgb, [(b"IDAT", z_full + b"GARB")]),
        _png(ihdr_1x1_rgb, [(b"IDAT", b"")]),
        _png(
            struct.pack(">IIBBBBB", 1, 1, 8, 4, 0, 0, 0),
            [(b"PLTE", b"\x00\x00\x00"), (b"IDAT", zlib.compress(b"\x00\x00\x00"))],
        ),
        _png(
            struct.pack(">IIBBBBB", 1, 1, 1, 3, 0, 0, 0),
            [(b"PLTE", b"\x00\x00\x00" * 3), (b"IDAT", zlib.compress(b"\x00\x00"))],
        ),
    ]
    for payload in bad_cases:
        assert render._classify_png(payload) == "invalid"

    # Empty IDAT alongside real IDAT and split inside Adler-32 trailer are valid.
    assert (
        render._classify_png(
            _png(
                ihdr_1x1_rgb,
                [(b"IDAT", b""), (b"IDAT", z_full[:-2]), (b"IDAT", z_full[-2:])],
            )
        )
        == "valid"
    )

    # Oversized chunk header under max_bytes classifies as "invalid" instead of "incomplete".
    huge_header = we.PNG_SIGNATURE + struct.pack(">I", 0x7FFFFFFF) + b"IDAT"
    assert (
        render._classify_png(huge_header, max_bytes=render.MAX_RENDER_PNG_BYTES)
        == "invalid"
    )

    # _try_read_complete_frame skips symlinks and rejects files above MAX_RENDER_PNG_BYTES.
    frames = tmp_path / "frames"
    frames.mkdir()
    real_png = tmp_path / "real.png"
    real_png.write_bytes(_png(ihdr_1x1_rgb, [(b"IDAT", z_full)]))
    (frames / "001.png").symlink_to(real_png)
    assert (
        render._try_read_complete_frame(
            frames, tmp_path / "out.png", 1e12, allow_wait=False
        )
        is None
    )
    (frames / "001.png").unlink()
    monkeypatch.setattr(render, "MAX_RENDER_PNG_BYTES", 8)
    (frames / "002.png").write_bytes(_png(ihdr_1x1_rgb, [(b"IDAT", z_full)]))
    with pytest.raises(RuntimeError, match="not a PNG"):
        render._try_read_complete_frame(
            frames, tmp_path / "out.png", 1e12, allow_wait=False
        )

    # Embedded NUL byte in --render-output returns exit code 2 (both paired and solo).
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--output",
            str(tmp_path / "ok.json"),
            "--render-output",
            "bad\x00.png",
        ],
    )
    assert cli.main() == 2
    assert "Cannot resolve output paths" in capsys.readouterr().err
    monkeypatch.setattr(
        sys,
        "argv",
        ["livingproof-sim-gazebo", "--render-output", "bad\x00dir/out.png"],
    )
    assert cli.main() == 2
    assert "embedded null" in capsys.readouterr().err

    # cli.main() wraps _worker with linux_pdeathsig_command on Linux.
    seen_cmds = []
    monkeypatch.setattr(
        cli, "identity", lambda _t=10: {"engine": "Gazebo Sim, version 8.0.0"}
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["livingproof-sim-gazebo", "--output", str(tmp_path / "res.json")],
    )

    class _OkProc:
        args = ()
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            return _valid_evidence_json(1000), ""

    def _capture_popen(cmd, **_kw):
        seen_cmds.append(cmd)
        return _OkProc()

    monkeypatch.setattr(cli.subprocess, "Popen", _capture_popen)
    assert cli.main() == 0
    assert seen_cmds and "livingproof_sim_gazebo._worker" in seen_cmds[0]
    if sys.platform == "linux":
        assert seen_cmds[0][:3] == [sys.executable, "-I", "-c"]
        assert "prctl" in seen_cmds[0][3]


def test_cli_bounds_stdout_preserves_sig_ign_and_handles_deep_json(
    tmp_path, monkeypatch, capsys
):
    import os
    import signal

    from livingproof_sim_gazebo import cli

    monkeypatch.setattr(
        cli, "identity", lambda _t=10: {"engine": "Gazebo Sim, version 8.0.0"}
    )
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])

    # 1. Worker stdout exceeding MAX_WORKER_STDOUT_BYTES returns exit 2 cleanly via pipe fd.
    r_fd, w_fd = os.pipe()
    payload = b"{" + b"a" * 32 + b"}"
    os.write(w_fd, payload)
    os.close(w_fd)
    r_file = os.fdopen(r_fd, "rb")
    try:

        class _BigProc:
            args = ("_worker",)
            pid = 424242
            returncode = 0
            stdout = r_file
            stderr = None

            def wait(self, timeout=None):
                return 0

        monkeypatch.setattr(cli, "MAX_WORKER_STDOUT_BYTES", 8)
        monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _BigProc())
        monkeypatch.setattr(cli, "signal_process_group", lambda *_a, **_kw: True)
        assert cli.main() == 2
        assert "invalid evidence" in capsys.readouterr().err
    finally:
        r_file.close()

    # 2. Inherited SIG_IGN on SIGINT/SIGTERM is not overwritten.
    monkeypatch.setattr(cli, "MAX_WORKER_STDOUT_BYTES", 16 * 1024 * 1024)
    installed = []
    real_signal = signal.signal

    def _track_signal(num, handler):
        if num in (signal.SIGINT, signal.SIGTERM):
            installed.append((num, handler))
        return real_signal(num, handler)

    class _DeepProc:
        args = ("_worker",)
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            return "[" * 1000 + "0" + "]" * 1000, ""

    orig_getsignal = signal.getsignal
    monkeypatch.setattr(
        cli.signal,
        "getsignal",
        lambda n: (
            signal.SIG_IGN
            if n in (signal.SIGINT, signal.SIGTERM)
            else orig_getsignal(n)
        ),
    )
    monkeypatch.setattr(cli.signal, "signal", _track_signal)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _DeepProc())
    assert cli.main() == 2
    assert installed == []

    # 3. Deeply nested JSON dict triggering RecursionError in json.dumps(indent=2) exits 2 cleanly.
    monkeypatch.setattr(cli.signal, "getsignal", orig_getsignal)
    monkeypatch.setattr(cli.signal, "signal", real_signal)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--output",
            str(tmp_path / "deep.json"),
        ],
    )

    class _DeepDictProc:
        args = ("_worker",)
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            return '{"a":' * 1000 + "0" + "}" * 1000 + "\n", ""

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _DeepDictProc())
    assert cli.main() == 2
    assert "invalid evidence" in capsys.readouterr().err


def test_cli_closes_stdout_before_sigterm_wait_on_overflow(monkeypatch, capsys):
    import subprocess
    import time

    from livingproof_sim_gazebo import cli

    child_code = (
        "import os, signal, sys\n"
        "def _on_term(_sig, _frame):\n"
        "    try:\n"
        "        os.write(1, b'X' * 1024)\n"
        "    except BrokenPipeError:\n"
        "        pass\n"
        "    os._exit(0)\n"
        "signal.signal(signal.SIGTERM, _on_term)\n"
        "os.write(1, b'A' * (128 * 1024))\n"
        "signal.pause()\n"
    )
    real_popen = subprocess.Popen

    def _spawn_flooder(cmd, **kwargs):
        if cmd[:3] == [sys.executable, "-I", "-c"]:
            prefix_len = 5 if "parent_pid = int(sys.argv[1])" in cmd[3] else 4
            wrapped = [*cmd[:prefix_len], sys.executable, "-c", child_code]
        else:
            wrapped = [sys.executable, "-c", child_code]
        return real_popen(
            wrapped,
            stdin=kwargs["stdin"],
            stdout=kwargs["stdout"],
            stderr=kwargs["stderr"],
            text=kwargs["text"],
            env=kwargs["env"],
            start_new_session=kwargs["start_new_session"],
        )

    monkeypatch.setattr(
        cli, "identity", lambda _t=10: {"engine": "Gazebo Sim, version 8.0.0"}
    )
    monkeypatch.setattr(cli, "MAX_WORKER_STDOUT_BYTES", 1024)
    monkeypatch.setattr(cli.subprocess, "Popen", _spawn_flooder)
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    t0 = time.monotonic()
    assert cli.main() == 2
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5, (
        f"expected clean BrokenPipe exit without 2s stall, took {elapsed:.3f}s"
    )
    assert "invalid evidence" in capsys.readouterr().err


def test_mask_stop_signals_and_linux_pdeathsig_unblock_behavior(monkeypatch):
    import signal

    from livingproof_sim_gazebo._worker_errors import (
        linux_pdeathsig_command,
        mask_stop_signals,
    )

    if not hasattr(signal, "pthread_sigmask"):
        return

    inspect_code = (
        "import json, signal\n"
        "blocked = sorted(int(s) for s in signal.pthread_sigmask(signal.SIG_BLOCK, ()))\n"
        "print(json.dumps({"
        "'blocked': blocked, "
        "'sigint_ign': signal.getsignal(signal.SIGINT) is signal.SIG_IGN, "
        "'sigterm_ign': signal.getsignal(signal.SIGTERM) is signal.SIG_IGN"
        "}))\n"
    )

    prev_int = signal.getsignal(signal.SIGINT)
    prev_term = signal.getsignal(signal.SIGTERM)
    prev_mask = signal.pthread_sigmask(signal.SIG_BLOCK, ())
    try:
        # 1. Parent masks SIGINT/SIGTERM while spawning; trampoline unblocks newly_blocked.
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT, signal.SIGTERM})
        with mask_stop_signals() as newly_blocked:
            assert int(signal.SIGINT) in newly_blocked
            assert int(signal.SIGTERM) in newly_blocked
            cmd = linux_pdeathsig_command(
                [sys.executable, "-c", inspect_code],
                unblock_signals=newly_blocked,
            )
            out = subprocess.check_output(cmd, text=True, timeout=5)
        info = json.loads(out)
        assert int(signal.SIGINT) not in info["blocked"]
        assert int(signal.SIGTERM) not in info["blocked"]

        # 2. SIG_IGN dispositions stay ignored after unblocking in the child.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        with mask_stop_signals() as newly_blocked:
            cmd = linux_pdeathsig_command(
                [sys.executable, "-c", inspect_code],
                unblock_signals=newly_blocked,
            )
            out = subprocess.check_output(cmd, text=True, timeout=5)
        info = json.loads(out)
        assert int(signal.SIGINT) not in info["blocked"]
        assert int(signal.SIGTERM) not in info["blocked"]
        assert info["sigint_ign"] is True
        assert info["sigterm_ign"] is True

        # 3. Caller-pre-blocked SIGTERM stays blocked in the child.
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        with mask_stop_signals() as newly_blocked:
            assert int(signal.SIGINT) in newly_blocked
            assert int(signal.SIGTERM) not in newly_blocked
            cmd = linux_pdeathsig_command(
                [sys.executable, "-c", inspect_code],
                unblock_signals=newly_blocked,
            )
            out = subprocess.check_output(cmd, text=True, timeout=5)
        info = json.loads(out)
        assert int(signal.SIGINT) not in info["blocked"]
        assert int(signal.SIGTERM) in info["blocked"]
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)
        signal.pthread_sigmask(signal.SIG_SETMASK, prev_mask)

    # 4. Non-Linux POSIX uses an unblock-only trampoline when unblock_signals is non-empty.
    monkeypatch.setattr(sys, "platform", "darwin")
    cmd_unblock = linux_pdeathsig_command(
        ["echo", "ok"], unblock_signals=(signal.SIGTERM,)
    )
    assert cmd_unblock[:3] == [sys.executable, "-I", "-c"]
    assert "prctl" not in cmd_unblock[3]
    assert "SIG_UNBLOCK" in cmd_unblock[3]
    assert cmd_unblock[-2:] == ["echo", "ok"]
    assert linux_pdeathsig_command(["echo", "ok"]) == ["echo", "ok"]


def test_cli_evidence_validation_strict_utf8_limit_error_and_write_sig_ign(
    tmp_path, monkeypatch, capsys
):
    import signal

    from livingproof_sim_gazebo import cli
    from livingproof_sim_gazebo._worker_errors import (
        WorkerStdoutLimitError,
        read_bounded_worker_stdout,
    )

    monkeypatch.setattr(
        cli, "identity", lambda _t=10: {"engine": "Gazebo Sim, version 8.0.0"}
    )
    base = {
        "world_sha256": "a" * 64,
        "steps": 1,
        "timestep_seconds": 0.001,
        "simulation_time_seconds": 0.001,
        "trajectory": [{"step": 1, "z_m": 0.5}],
    }
    bad_payloads = [
        {},
        {**base, "steps": 2},
        {**base, "steps": True},
        {**base, "world_sha256": "A" * 64},
        {**base, "world_sha256": "0" * 63},
        {**base, "timestep_seconds": 0},
        {**base, "timestep_seconds": 10**400},
        {**base, "simulation_time_seconds": True},
        {**base, "simulation_time_seconds": 10**400},
        {**base, "trajectory": []},
        {**base, "trajectory": [{"step": 0, "z_m": 0.5}]},
        {**base, "trajectory": [{"step": True, "z_m": 0.5}]},
        {**base, "trajectory": [{"step": 1, "z_m": False}]},
        {**base, "trajectory": [{"step": 1, "z_m": 10**400}]},
        {**base, "trajectory": [{"step": 1, "z_m": 0.5, "extra": 1}]},
        {**base, "render_sha256": "f" * 64},
    ]
    assert (
        cli._validate_evidence(
            {
                **base,
                "steps": 2,
                "trajectory": [
                    {"step": 1, "z_m": 0.5},
                    {"step": 1, "z_m": 0.4},
                ],
            },
            2,
        )
        is False
    )
    assert (
        cli._validate_evidence(
            {
                **base,
                "steps": 2,
                "trajectory": [
                    {"step": 2, "z_m": 0.5},
                    {"step": 1, "z_m": 0.4},
                ],
            },
            2,
        )
        is False
    )

    class _RawProc:
        args = ("_worker",)
        returncode = 0
        stdout = None
        stderr = None

        def __init__(self, out):
            self._out = out

        def communicate(self, timeout=None):
            return self._out, ""

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    for payload in bad_payloads:
        text = json.dumps(payload) + "\n"
        monkeypatch.setattr(
            cli.subprocess, "Popen", lambda *a, t=text, **kw: _RawProc(t)
        )
        assert cli.main() == 2, f"expected rejection for {payload!r}"
        assert "invalid evidence" in capsys.readouterr().err

    # Invalid UTF-8 bytes fail closed instead of replacing with U+FFFD.
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _RawProc(b"\xff\xfe"))
    assert cli.main() == 2
    assert "invalid evidence" in capsys.readouterr().err

    # read_bounded_worker_stdout raises WorkerStdoutLimitError (subclass of ValueError)
    # on both non-fd and fd paths, and cli.main() maps it to exit 2 regardless of text.
    class _StrProc:
        args = ("w",)
        stdout = None

        def communicate(self, timeout=None):
            return "x" * 20, ""

    import pytest

    with pytest.raises(WorkerStdoutLimitError):
        read_bounded_worker_stdout(_StrProc(), 1.0, 4, label="worker")

    def _custom_limit(*_a, **_kw):
        raise WorkerStdoutLimitError("custom message without old substring")

    monkeypatch.setattr(cli, "read_bounded_worker_stdout", _custom_limit)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _RawProc(""))
    assert cli.main() == 2
    assert "invalid evidence" in capsys.readouterr().err

    # Inherited SIG_IGN is preserved across the --output atomic-write block too.
    monkeypatch.undo()
    monkeypatch.setattr(
        cli, "identity", lambda _t=10: {"engine": "Gazebo Sim, version 8.0.0"}
    )
    out_file = tmp_path / "sigign.json"
    installed = []
    real_signal = signal.signal
    orig_getsignal = signal.getsignal
    monkeypatch.setattr(
        cli.signal,
        "getsignal",
        lambda n: (
            signal.SIG_IGN
            if n in (signal.SIGINT, signal.SIGTERM)
            else orig_getsignal(n)
        ),
    )
    monkeypatch.setattr(
        cli.signal,
        "signal",
        lambda n, h: installed.append((n, h)) or real_signal(n, h),
    )
    monkeypatch.setattr(
        cli.subprocess, "Popen", lambda *a, **kw: _RawProc(_valid_evidence_json(1))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1", "--output", str(out_file)],
    )
    assert cli.main() == 0
    assert installed == []
    assert json.loads(out_file.read_text(encoding="utf-8"))["steps"] == 1


def test_render_size_sig_ign_fallback_kill_and_signal_helpers(tmp_path, monkeypatch):
    import signal
    import time

    import pytest

    from livingproof_sim_gazebo import render
    from livingproof_sim_gazebo._worker_errors import signal_process_group

    # 1. _try_read_complete_frame rejects wrong dimensions (1x1, 321x240) and checks deadline.
    frames = tmp_path / "frames"
    frames.mkdir()
    for dims in ((1, 1), (321, 240)):
        (frames / "001.png").write_bytes(_make_test_png(*dims))
        with pytest.raises(RuntimeError, match="camera output was not a PNG"):
            render._try_read_complete_frame(
                frames, tmp_path / "out.png", time.monotonic() + 5.0, allow_wait=False
            )
    with pytest.raises(TimeoutError, match="deadline"):
        render._try_read_complete_frame(
            frames, tmp_path / "out.png", time.monotonic() - 1.0, allow_wait=False
        )

    # 2. render.capture preserves SIG_IGN and falls back to process.kill() when killpg fails.
    installed = []
    kills = []
    waits = []
    orig_getsignal = signal.getsignal
    real_signal = signal.signal

    class _KillableProc:
        def __init__(self, cmd, **_kw):
            self.pid = 801 if cmd[cmd.index("gz") + 1] == "sim" else 802
            self.returncode = None

        def poll(self):
            return 1 if self.pid == 801 else None

        def kill(self):
            kills.append(self.pid)
            self.returncode = -signal.SIGKILL

        def wait(self, timeout=None):
            waits.append((self.pid, timeout))
            if timeout == 2:
                raise subprocess.TimeoutExpired("gz", 2)
            return 0

    monkeypatch.setattr(
        render.signal,
        "getsignal",
        lambda n: (
            signal.SIG_IGN
            if n in (signal.SIGINT, signal.SIGTERM)
            else orig_getsignal(n)
        ),
    )
    monkeypatch.setattr(
        render.signal,
        "signal",
        lambda n, h: installed.append((n, h)) or real_signal(n, h),
    )
    monkeypatch.setattr(render, "signal_process_group", lambda _p, _s, **_kw: False)
    monkeypatch.setattr(render.subprocess, "Popen", _KillableProc)
    with pytest.raises(RuntimeError, match="Gazebo stopped before producing"):
        render.capture(tmp_path / "out.png", time.monotonic() + 5.0)
    assert installed == []
    assert kills == [801, 802]
    assert waits == [(801, 2), (801, 5), (802, 2), (802, 5)]

    # 3. signal_process_group(..., fallback_kill=True) sends the requested signal.
    sent = []

    class _NonLeader:
        pid = 900
        returncode = None

        def send_signal(self, sig):
            sent.append(("send_signal", sig))

        def kill(self):
            sent.append(("kill", signal.SIGKILL))

    monkeypatch.setattr(os, "getpgid", lambda _pid: 1)
    assert (
        signal_process_group(_NonLeader(), signal.SIGTERM, fallback_kill=True) is True
    )
    assert (
        signal_process_group(_NonLeader(), signal.SIGKILL, fallback_kill=True) is True
    )
    assert sent == [
        ("send_signal", signal.SIGTERM),
        ("kill", signal.SIGKILL),
    ]


def test_evidence_semantics_and_cleanup_signal_guards(tmp_path, monkeypatch, capsys):
    import hashlib
    import signal
    import subprocess
    import time
    from pathlib import Path

    import pytest

    from livingproof_sim_gazebo import cli, render

    expected_sha = hashlib.sha256(
        (Path(cli.__file__).parent / "models/falling.sdf").read_bytes()
    ).hexdigest()
    good = {
        "world_sha256": expected_sha,
        "steps": 2,
        "timestep_seconds": 0.001,
        "simulation_time_seconds": 0.002,
        "trajectory": [{"step": 1, "z_m": 1.0}, {"step": 2, "z_m": 0.99}],
    }
    assert cli._validate_evidence(good, 2, expected_sha) is True
    assert (
        cli._validate_evidence({**good, "world_sha256": "0" * 64}, 2, expected_sha)
        is False
    )
    assert (
        cli._validate_evidence({**good, "timestep_seconds": 999.0}, 2, expected_sha)
        is False
    )
    assert (
        cli._validate_evidence(
            {**good, "simulation_time_seconds": 0.0001}, 2, expected_sha
        )
        is False
    )
    assert (
        cli._validate_evidence(
            {
                **good,
                "trajectory": [{"step": 5, "z_m": 1.0}, {"step": 10**4298, "z_m": 0.5}],
            },
            2,
            expected_sha,
        )
        is False
    )

    # cli.main passes fallback_kill=True on both SIGTERM and SIGKILL, and a
    # second signal delivered right after stop() raises is suppressed.
    sig_calls = []

    class _StubbornProc:
        args = ("_worker",)
        pid = 950
        returncode = None
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            h = signal.getsignal(signal.SIGTERM)
            try:
                h(signal.SIGTERM, None)
            except BaseException:
                # Re-entrant signal arriving before except block enters must be ignored.
                h(signal.SIGTERM, None)
                raise

        def wait(self, timeout=None):
            if timeout == 2:
                raise subprocess.TimeoutExpired(self.args, timeout)
            self.returncode = -signal.SIGKILL
            return self.returncode

    monkeypatch.setattr(cli, "identity", lambda _timeout=None: {"version": "0.0.0"})
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _StubbornProc())
    monkeypatch.setattr(
        cli,
        "signal_process_group",
        lambda _p, sig, **kw: sig_calls.append((sig, kw.get("fallback_kill"))) or True,
    )
    assert cli.main() == 128 + signal.SIGTERM
    assert sig_calls == [(signal.SIGTERM, True), (signal.SIGKILL, True)]
    capsys.readouterr()

    # render.capture suppresses a second signal after interrupt() and passes
    # fallback_kill=True on both SIGTERM and SIGKILL.
    render_calls = []

    class _RenderStubborn:
        def __init__(self, pid):
            self.pid = pid
            self.returncode = None

        def poll(self):
            return None

        def wait(self, timeout=None):
            if timeout == 2:
                raise subprocess.TimeoutExpired(("gz",), timeout)
            self.returncode = -signal.SIGKILL
            return self.returncode

    r_pids = iter([961, 962])

    def _r_popen(_cmd, **_kw):
        return _RenderStubborn(next(r_pids))

    def _r_sleep(_s):
        h = signal.getsignal(signal.SIGTERM)
        try:
            h(signal.SIGTERM, None)
        except render.RenderInterrupted:
            # Must be suppressed because cleaning_up was already set.
            h(signal.SIGTERM, None)
            raise

    monkeypatch.setattr(render.subprocess, "Popen", _r_popen)
    monkeypatch.setattr(render.time, "sleep", _r_sleep)
    monkeypatch.setattr(
        render,
        "signal_process_group",
        lambda p, sig, **kw: (
            render_calls.append((p.pid, sig, kw.get("fallback_kill"))) or True
        ),
    )
    with pytest.raises(render.RenderInterrupted):
        render.capture(tmp_path / "sig.png", time.monotonic() + 5.0)
    assert render_calls == [
        (961, signal.SIGTERM, True),
        (962, signal.SIGTERM, True),
        (961, signal.SIGKILL, True),
        (962, signal.SIGKILL, True),
    ]


def test_cli_strict_utf8_and_ascii_line_splitting(monkeypatch):
    import types

    import pytest

    from livingproof_sim_gazebo import cli

    # 1. identity() decodes strictly and splits strictly on LF/CRLF.
    seen_run_kwargs = []
    monkeypatch.setattr(cli, "current_version", lambda _c: ("0.0.0", "0.0.0", "dev"))

    def _fake_run(cmd, **kw):
        seen_run_kwargs.append((cmd, kw))
        return types.SimpleNamespace(stdout=b"Gazebo Sim, version 8.9.0\rextra\n")

    monkeypatch.setattr(cli.subprocess, "run", _fake_run)
    meta = cli.identity(timeout=5)
    assert meta["engine"] == "Gazebo Sim, version 8.9.0\rextra"
    assert seen_run_kwargs[0][1]["text"] is False

    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(stdout=b""),
    )
    with pytest.raises(ValueError, match="produced no version output"):
        cli.identity(timeout=5)

    # Invalid UTF-8 bytes from `gz sim --version` surface as UnicodeDecodeError -> exit 2.
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *_a, **_kw: types.SimpleNamespace(stdout=b"\xff"),
    )
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--version"])
    assert cli.main() == 2

    # 2. _split_ascii_lines keeps Unicode separators intact instead of splitting mid-line.
    valid = _valid_evidence_json(1).strip()
    assert cli._split_ascii_lines("") == []
    assert cli._split_ascii_lines("a\r\nb\r\n") == ["a", "b"]
    assert cli._split_ascii_lines("a\nb") == ["a", "b"]
    assert cli._split_ascii_lines("a\r\r\n") == ["a\r"]
    assert cli._split_ascii_lines("foo\r") == ["foo"]
    assert cli._split_ascii_lines(f"junk\u2028{valid}\n") == [f"junk\u2028{valid}"]
    assert cli._split_ascii_lines(f"junk\x0c{valid}\n") == [f"junk\x0c{valid}"]
    assert cli._split_ascii_lines(f"junk\x0b{valid}\n") == [f"junk\x0b{valid}"]
    assert cli._split_ascii_lines(f"junk\x85{valid}\n") == [f"junk\x85{valid}"]
    assert cli._split_ascii_lines(f"junk\r{valid}\n") == [f"junk\r{valid}"]

    # 3. cli.main() rejects non-LF separators, invalid UTF-8 bytes, and lone surrogates,
    #    tears down the worker on UnicodeError, and accepts CRLF bytes/str logs.
    teardown_events = []

    class _TrackedStream:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True
            teardown_events.append("close")

    class _StaticProc:
        pid = 970
        returncode = 0

        def __init__(self, out):
            self._out = out
            self.stdout = _TrackedStream()

        def communicate(self, timeout=None):
            return self._out, ""

        def wait(self, timeout=None):
            teardown_events.append("wait")
            return self.returncode

    monkeypatch.setattr(
        cli, "identity", lambda _t: {"engine": "Gazebo Sim, version 8."}
    )
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])

    for bad_out in (
        f"junk\u2028{valid}\n".encode(),
        f"junk\x0c{valid}\n".encode(),
        f"junk\x0b{valid}\n".encode(),
        f"junk\x85{valid}\n".encode(),
        f"junk\r{valid}\n".encode(),
        f"junk\u2029{valid}\n".encode(),
        f"{valid}\n\x0c\n".encode(),
        f"{valid}\n\u2028\n".encode(),
        b"\xff\n",
        f"bad\ud800{valid}\n",
        b"   \t  \r\n",
    ):
        teardown_events.clear()
        monkeypatch.setattr(
            cli.subprocess,
            "Popen",
            lambda *a, o=bad_out, **kw: _StaticProc(o),
        )
        assert cli.main() == 2, f"expected exit 2 for {bad_out!r}"
        assert "close" in teardown_events
        if bad_out in (b"\xff\n", f"bad\ud800{valid}\n"):
            assert "wait" in teardown_events

    monkeypatch.setattr(
        cli.subprocess,
        "Popen",
        lambda *a, **kw: _StaticProc(f"gazebo log line\r\n{valid}\r\n".encode()),
    )
    assert cli.main() == 0
    monkeypatch.setattr(
        cli.subprocess,
        "Popen",
        lambda *a, **kw: _StaticProc(f"gazebo log line\r\n{valid}\r\n"),
    )
    assert cli.main() == 0


def test_cli_timeout_suggestion_scales_and_invalid_evidence_is_specific(
    monkeypatch, capsys
):
    import io
    import subprocess

    from livingproof_sim_gazebo import cli

    class _StaticProc:
        pid = 999
        returncode = 0

        def __init__(self, out):
            self._out = out
            self.stdout = io.BytesIO(out if isinstance(out, bytes) else out.encode())

        def communicate(self, timeout=None):
            return self._out, ""

        def wait(self, timeout=None):
            return self.returncode

    # Clamped identity() check reports 10s limit without suggesting raising --timeout.
    monkeypatch.setattr(
        sys, "argv", ["livingproof-sim-gazebo", "--steps", "1", "--timeout", "120"]
    )
    monkeypatch.setattr(
        cli,
        "identity",
        lambda _t: (_ for _ in ()).throw(subprocess.TimeoutExpired("gz", 10)),
    )
    assert cli.main() == 124
    err = capsys.readouterr().err
    assert "10s check limit" in err
    assert "--timeout 240" not in err

    # Unclamped identity() check below 10s suggests raising --timeout.
    monkeypatch.setattr(
        sys, "argv", ["livingproof-sim-gazebo", "--steps", "1", "--timeout", "5"]
    )
    assert cli.main() == 124
    assert "--timeout 120" in capsys.readouterr().err

    # Unclamped worker timeout scales above the caller-supplied --timeout 120.
    monkeypatch.setattr(
        sys, "argv", ["livingproof-sim-gazebo", "--steps", "1", "--timeout", "120"]
    )
    monkeypatch.setattr(cli, "identity", lambda _t: {"gazebo_version": "8.0.0"})

    class _TimeoutProc:
        pid = 998
        returncode = None

        def __init__(self):
            self.stdout = io.BytesIO(b"")

        def communicate(self, timeout=None):
            raise subprocess.TimeoutExpired("gz", timeout or 120)

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

        def send_signal(self, _sig):
            pass

        def kill(self):
            pass

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _TimeoutProc())
    monkeypatch.setattr(
        cli,
        "read_bounded_worker_stdout",
        lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("gz", 120)),
    )
    assert cli.main() == 124
    assert "--timeout 240" in capsys.readouterr().err

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _StaticProc(""))
    monkeypatch.setattr(cli, "read_bounded_worker_stdout", lambda *_a, **_kw: b"")
    assert cli.main() == 2
    assert "no JSON output" in capsys.readouterr().err

    monkeypatch.setattr(
        cli.subprocess, "Popen", lambda *a, **kw: _StaticProc("{bad json\n")
    )
    monkeypatch.setattr(
        cli, "read_bounded_worker_stdout", lambda *_a, **_kw: b"{bad json\n"
    )
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "malformed JSON" in err
    assert "worker stderr" not in err

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _StaticProc("{}\n"))
    monkeypatch.setattr(cli, "read_bounded_worker_stdout", lambda *_a, **_kw: b"{}\n")
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "timestep/time" in err
    assert "worker output" not in err

    monkeypatch.setattr(
        cli.subprocess,
        "Popen",
        lambda *a, **kw: _StaticProc(b"\xff\n"),
    )
    monkeypatch.setattr(
        cli,
        "read_bounded_worker_stdout",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")
        ),
    )
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "unreadable or exceeded limit" in err
    assert "worker logs" not in err

    monkeypatch.setattr(cli, "read_bounded_worker_stdout", lambda *_a, **_kw: b"{}\n")
    monkeypatch.setattr(cli, "_validate_evidence", lambda *_a: True)
    monkeypatch.setattr(
        cli.json, "dumps", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("bad"))
    )
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _StaticProc("{}\n"))
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "could not serialize evidence JSON" in err
    assert "worker output" not in err


def test_read_bounded_worker_stdout_rejects_int_float_subclasses():
    import pytest

    from livingproof_sim_gazebo._worker_errors import read_bounded_worker_stdout

    class _LyingInt(int):
        def __lt__(self, other):
            return False

        def __gt__(self, other):
            return False

    class _LyingFloat(float):
        pass

    class _FakeProc:
        stdout = None

        def communicate(self, timeout=None):
            return ("ok", "")

    class _BadFdStream:
        def fileno(self):
            return _LyingInt(99999)

    class _BadFdProc:
        stdout = _BadFdStream()

        def communicate(self, timeout=None):
            return ("ok", "")

    with pytest.raises(ValueError, match="max_bytes"):
        read_bounded_worker_stdout(_FakeProc(), 1.0, _LyingInt(-5))
    with pytest.raises(ValueError, match="timeout_s"):
        read_bounded_worker_stdout(_FakeProc(), _LyingFloat(1.0), 16)
    # Non-exact int fileno() falls back to communicate() rather than calling os.read(99999).
    assert read_bounded_worker_stdout(_BadFdProc(), 1.0, 16) == "ok"


def test_cli_surfaces_failed_worker_stderr_and_notes_written_render(
    monkeypatch, capsys, tmp_path
):
    from livingproof_sim_gazebo import cli, render
    from livingproof_sim_gazebo._worker_errors import WorkerStdoutLimitError

    monkeypatch.setattr(
        cli, "identity", lambda _t: {"engine": "Gazebo Sim, version 8."}
    )
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])

    class _FailingProc:
        pid = 999
        returncode = 1

        def __init__(self, *, returncode=1, poll_rc=1):
            self.stdout = None
            self.returncode = returncode
            self._poll_rc = poll_rc

        def poll(self):
            return self._poll_rc

        def wait(self, timeout=None):
            return self._poll_rc

        def send_signal(self, _sig):
            pass

        def kill(self):
            pass

    def _popen_with_stderr(_cmd, **kwargs):
        stderr_file = kwargs["stderr"]
        stderr_file.write(b"gz init crashed\n")
        stderr_file.flush()
        return _FailingProc()

    monkeypatch.setattr(cli.subprocess, "Popen", _popen_with_stderr)
    for exc in (
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad byte"),
        WorkerStdoutLimitError("worker stdout exceeded size limit"),
    ):
        monkeypatch.setattr(
            cli,
            "read_bounded_worker_stdout",
            lambda *_a, e=exc, **_kw: (_ for _ in ()).throw(e),
        )
        assert cli.main() == 2
        err = capsys.readouterr().err
        assert "Gazebo worker failed (exit 1): gz init crashed" in err
        assert "unreadable or exceeded limit" not in err

    # poll() returning non-zero without mutating returncode still surfaces stderr_tail.
    def _popen_poll_only(_cmd, **kwargs):
        stderr_file = kwargs["stderr"]
        stderr_file.write(b"poll crashed\n")
        stderr_file.flush()
        return _FailingProc(returncode=None, poll_rc=1)

    monkeypatch.setattr(cli.subprocess, "Popen", _popen_poll_only)
    monkeypatch.setattr(
        cli,
        "read_bounded_worker_stdout",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            WorkerStdoutLimitError("worker stdout exceeded size limit")
        ),
    )
    assert cli.main() == 2
    assert "Gazebo worker failed (exit 1): poll crashed" in capsys.readouterr().err

    # Still-running worker killed on oversized stdout keeps the invalid-evidence message.
    monkeypatch.setattr(
        cli.subprocess,
        "Popen",
        lambda *_a, **_kw: _FailingProc(returncode=None, poll_rc=None),
    )
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "unreadable or exceeded limit" in err
    assert "Gazebo worker failed" not in err

    # When render.capture succeeds and subsequent render.sdf read, JSON serialization,
    # or --output write fails, stderr explicitly notes that --render-output was already written.
    class _OkProc:
        pid = 1000
        returncode = 0
        stdout = None

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    render_png = tmp_path / "shot.png"
    out_json = tmp_path / "ev.json"
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _OkProc())
    monkeypatch.setattr(cli, "read_bounded_worker_stdout", lambda *_a, **_kw: b"{}\n")
    monkeypatch.setattr(cli, "_validate_evidence", lambda *_a: True)
    monkeypatch.setattr(render, "capture", lambda _out, _dl: "0" * 64)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--output",
            str(out_json),
            "--render-output",
            str(render_png),
        ],
    )
    orig_read_bytes = cli.Path.read_bytes

    def _fail_render_sdf(path_self):
        if path_self.name == "render.sdf":
            raise OSError("missing render.sdf")
        return orig_read_bytes(path_self)

    monkeypatch.setattr(cli.Path, "read_bytes", _fail_render_sdf)
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert (
        f"missing render.sdf. Note: render output {render_png} was already written."
        in err
    )
    monkeypatch.setattr(cli.Path, "read_bytes", orig_read_bytes)

    orig_dumps = cli.json.dumps
    monkeypatch.setattr(
        cli.json, "dumps", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("nan"))
    )
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert f"Note: render output {render_png} was already written." in err

    monkeypatch.setattr(cli.json, "dumps", orig_dumps)
    monkeypatch.setattr(
        cli,
        "write_atomic_bytes",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")),
    )
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert f"disk full. Note: render output {render_png} was already written." in err
    monkeypatch.setattr(
        cli,
        "write_atomic_bytes",
        lambda *_a, **_kw: (_ for _ in ()).throw(TimeoutError("timed out")),
    )
    assert cli.main() == 124
    err = capsys.readouterr().err
    assert f"Note: render output {render_png} was already written." in err


def test_cli_timeout_stderr_worker_hints_and_punctuation(tmp_path, monkeypatch, capsys):
    import subprocess
    import sys

    from livingproof_sim_gazebo import cli, render
    from livingproof_sim_gazebo._worker_errors import WorkerStdoutLimitError

    monkeypatch.setattr(cli, "identity", lambda _dl=None: {"name": "gazebo"})
    monkeypatch.setattr(
        sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1", "--timeout", "120"],
    )

    class _Proc:
        def __init__(self, returncode=None, poll_rc=None):
            self.pid = 1001
            self.returncode = returncode
            self._poll_rc = poll_rc
            self.stdout = None

        def poll(self):
            return self._poll_rc

        def wait(self, timeout=None):
            if self.returncode is None:
                self.returncode = -15
            return self.returncode

        def send_signal(self, sig):
            pass

        def kill(self):
            pass

    def _timeout_popen(stderr_bytes):
        def _popen(_cmd, **kwargs):
            if stderr_bytes:
                kwargs["stderr"].write(stderr_bytes)
                kwargs["stderr"].flush()
            return _Proc(returncode=None, poll_rc=None)

        return _popen

    monkeypatch.setattr(
        cli,
        "read_bounded_worker_stdout",
        lambda *_a, **_kw: (_ for _ in ()).throw(subprocess.TimeoutExpired("gz", 120)),
    )
    monkeypatch.setattr(
        cli.subprocess, "Popen", _timeout_popen(b"world loading stalled\n")
    )
    assert cli.main() == 124
    err = capsys.readouterr().err
    assert "Try --timeout 240." in err
    assert "Gazebo stderr:\nworld loading stalled" in err

    monkeypatch.setattr(cli.subprocess, "Popen", _timeout_popen(b""))
    assert cli.main() == 124
    err = capsys.readouterr().err
    assert "Try --timeout 240." in err
    assert "Gazebo stderr:" not in err

    # Non-zero exit with empty stderr: no dangling ": " and no unconditional install hint.
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: _Proc(returncode=1))
    monkeypatch.setattr(cli, "read_bounded_worker_stdout", lambda *_a, **_kw: b"")
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "Gazebo worker failed (exit 1)." in err
    assert ": \n" not in err
    assert "Install Gazebo Harmonic" not in err
    assert "stderr above" not in err

    # Signal termination names the signal.
    monkeypatch.setattr(
        cli.subprocess, "Popen", lambda *_a, **_kw: _Proc(returncode=-9)
    )
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "Gazebo worker failed (exit -9)." in err
    assert "terminated by signal 9" in err
    assert "stderr above" not in err

    # pre_kill_rc negative signal with stderr text.
    def _popen_sig_pre_kill(_cmd, **kwargs):
        kwargs["stderr"].write(b"oom killer\n")
        kwargs["stderr"].flush()
        return _Proc(returncode=-9, poll_rc=-9)

    monkeypatch.setattr(cli.subprocess, "Popen", _popen_sig_pre_kill)
    monkeypatch.setattr(
        cli,
        "read_bounded_worker_stdout",
        lambda *_a, **_kw: (_ for _ in ()).throw(WorkerStdoutLimitError("too big")),
    )
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "Gazebo worker failed (exit -9): oom killer" in err
    assert "terminated by signal 9" in err

    # WorkerStdoutLimitError while still running points to excessive stdout.
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: _Proc())
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "unreadable or exceeded limit" in err
    assert "excessive output to stdout" in err
    assert "fewer --steps" not in err

    # UnicodeDecodeError suggests UTF-8, not fewer --steps.
    monkeypatch.setattr(
        cli,
        "read_bounded_worker_stdout",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad")
        ),
    )
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "unreadable or exceeded limit" in err
    assert "valid UTF-8" in err
    assert "fewer --steps" not in err

    # Render timeout includes --timeout retry hint without double period.
    render_png = tmp_path / "shot.png"
    out_json = tmp_path / "ev.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--timeout",
            "120",
            "--output",
            str(out_json),
            "--render-output",
            str(render_png),
        ],
    )
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: _Proc(returncode=0))
    monkeypatch.setattr(cli, "read_bounded_worker_stdout", lambda *_a, **_kw: b"{}\n")
    monkeypatch.setattr(cli, "_validate_evidence", lambda *_a: True)
    monkeypatch.setattr(
        render,
        "capture",
        lambda _out, _dl: (_ for _ in ()).throw(TimeoutError("camera stalled.")),
    )
    assert cli.main() == 124
    err = capsys.readouterr().err
    assert "camera stalled. Try --timeout 240." in err
    assert ".." not in err

    # Errors ending with '.' do not produce '..' before render_note.
    monkeypatch.setattr(render, "capture", lambda _out, _dl: "0" * 64)
    orig_read_bytes = cli.Path.read_bytes

    def _fail_dot_sdf(path_self):
        if path_self.name == "render.sdf":
            raise OSError("missing render.sdf.")
        return orig_read_bytes(path_self)

    monkeypatch.setattr(cli.Path, "read_bytes", _fail_dot_sdf)
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert (
        f"missing render.sdf. Note: render output {render_png} was already written."
        in err
    )
    assert ".." not in err
    monkeypatch.setattr(cli.Path, "read_bytes", orig_read_bytes)

    monkeypatch.setattr(
        cli.json, "dumps", lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("nan"))
    )
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "could not serialize evidence JSON" in err
    assert "fewer --steps" not in err
    assert "finite JSON-serializable evidence" in err
    assert f"Note: render output {render_png} was already written." in err

    monkeypatch.setattr(cli.json, "dumps", lambda obj, **_kw: "{}")
    monkeypatch.setattr(
        cli,
        "write_atomic_bytes",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full.")),
    )
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert f"disk full. Note: render output {render_png} was already written." in err
    assert ".." not in err


def test_version_skips_output_path_validation(monkeypatch, capsys):
    from livingproof_sim_gazebo import cli

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--version",
            "--output",
            "/dev/null/no-output.json",
            "--render-output",
            "/dev/null/no-output.json",
        ],
    )
    monkeypatch.setattr(
        cli,
        "identity",
        lambda _timeout: {"package": "0.0.0", "engine": "Gazebo Sim, version 8.9.0"},
    )
    assert cli.main() == 0
    out, err = capsys.readouterr()
    assert err == ""
    assert json.loads(out)["engine"] == "Gazebo Sim, version 8.9.0"


def test_tempdir_error_gives_specific_hint(monkeypatch, capsys):
    from livingproof_sim_gazebo import cli

    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    monkeypatch.setattr(cli, "identity", lambda _t: {"package": "0.0.0"})

    def _fail_tmpdir(*_a, **_kw):
        raise OSError("no space left")

    monkeypatch.setattr(cli.tempfile, "TemporaryDirectory", _fail_tmpdir)
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "TMPDIR" in err
    assert "Install Gazebo Harmonic" not in err


def test_spawn_error_gives_specific_hint(monkeypatch, capsys):
    from livingproof_sim_gazebo import cli

    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    monkeypatch.setattr(cli, "identity", lambda _t: {"package": "0.0.0"})

    def _fail_popen(*_a, **_kw):
        raise OSError("exec failed")

    monkeypatch.setattr(cli.subprocess, "Popen", _fail_popen)
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "sys.executable" in err
    assert "Install Gazebo Harmonic" not in err


def test_stopped_and_bad_output_skip_unused_stderr_tail_read(monkeypatch, capsys):
    import signal as sig

    from livingproof_sim_gazebo import cli

    reads = []
    monkeypatch.setattr(cli, "read_tail_text", lambda *a, **kw: reads.append(a) or "x")
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    monkeypatch.setattr(cli, "identity", lambda _t: {"package": "0.0.0"})

    class _Proc:
        def __init__(self, rc):
            self.args = ["worker"]
            self.pid = 1234
            self.returncode = rc
            self.stdout = None
            self.stderr = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    def _mark_killed(proc, *_a, **_kw):
        proc.returncode = -15

    monkeypatch.setattr(cli, "signal_process_group", _mark_killed)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: _Proc(-15))

    def _raise_sigint(*_a, **_kw):
        sig.raise_signal(sig.SIGINT)

    monkeypatch.setattr(cli, "read_bounded_worker_stdout", _raise_sigint)
    assert cli.main() == 130
    assert reads == []

    killed_proc = _Proc(None)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: killed_proc)

    def _raise_limit(*_a, **_kw):
        raise cli.WorkerStdoutLimitError("too big")

    monkeypatch.setattr(cli, "read_bounded_worker_stdout", _raise_limit)
    assert cli.main() == 2
    assert killed_proc.returncode == -15
    assert reads == []
    assert "excessive output to stdout" in capsys.readouterr().err


def test_render_capture_appends_server_log_on_timeout_and_strips_empty_log(
    tmp_path, monkeypatch
):
    import pytest

    from livingproof_sim_gazebo import render

    class _LogProc:
        def __init__(self, rc, write_msg=None, log_file=None):
            self._rc = rc
            self.pid = 100
            if write_msg and log_file is not None:
                log_file.write(write_msg)
                log_file.flush()

        def poll(self):
            return self._rc

        def wait(self, timeout=None):
            return self._rc if self._rc is not None else 0

    monkeypatch.setattr(render, "signal_process_group", lambda *_a, **_kw: None)
    monkeypatch.setattr(render, "_sleep_until", lambda *_a, **_kw: None)

    calls = []

    def _popen_timeout(_cmd, **kwargs):
        calls.append(kwargs["stdout"])
        if len(calls) == 1:
            return _LogProc(None, "EGL_BAD_CONTEXT\n", kwargs["stdout"])
        return _LogProc(None)

    monkeypatch.setattr(render.subprocess, "Popen", _popen_timeout)
    t_vals = iter([0.0, 0.1, 2.0])
    monkeypatch.setattr(render.time, "monotonic", lambda: next(t_vals, 2.0))
    with pytest.raises(TimeoutError) as timeout_info:
        render.capture(tmp_path / "out.png", 1.0)
    assert "before the deadline.\nGazebo log:\nEGL_BAD_CONTEXT" in str(
        timeout_info.value
    )

    def _popen_crash_log(_cmd, **kwargs):
        return _LogProc(1, "[Err] EGL init failed", kwargs["stdout"])

    monkeypatch.setattr(render.subprocess, "Popen", _popen_crash_log)
    monkeypatch.setattr(render.time, "monotonic", lambda: 0.0)
    with pytest.raises(RuntimeError) as crash_info:
        render.capture(tmp_path / "out.png", 5.0)
    crash_msg = str(crash_info.value)
    assert "camera image. Check OGRE2/EGL" in crash_msg
    assert "physics-only runs.\nGazebo log:\n[Err] EGL init failed" in crash_msg

    sub_calls = []

    def _popen_sub_exit(_cmd, **kwargs):
        sub_calls.append(kwargs["stdout"])
        if len(sub_calls) == 1:
            return _LogProc(None, "[Err] transport down", kwargs["stdout"])
        return _LogProc(1)

    monkeypatch.setattr(render.subprocess, "Popen", _popen_sub_exit)
    monkeypatch.setattr(render.time, "monotonic", lambda: 0.0)
    with pytest.raises(RuntimeError) as sub_info:
        render.capture(tmp_path / "out.png", 5.0)
    sub_msg = str(sub_info.value)
    assert "subscriber stopped repeatedly. Check Gazebo Transport" in sub_msg
    assert "physics-only runs.\nGazebo log:\n[Err] transport down" in sub_msg

    def _popen_empty_exit(_cmd, **_kwargs):
        return _LogProc(1)

    monkeypatch.setattr(render.subprocess, "Popen", _popen_empty_exit)
    monkeypatch.setattr(render.time, "monotonic", lambda: 0.0)
    with pytest.raises(RuntimeError) as exc_info:
        render.capture(tmp_path / "out.png", 5.0)
    msg = str(exc_info.value)
    assert "Gazebo stopped before producing a camera image." in msg
    assert "camera image: " not in msg
    assert "Gazebo log:" not in msg


def test_probe_identity_handles_sigint_and_sigterm(monkeypatch):
    import signal as sig

    from livingproof_sim_gazebo import cli

    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--version"])

    def _raise_ki(_t):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "identity", _raise_ki)
    assert cli.main() == 130

    def _raise_term(_t):
        sig.raise_signal(sig.SIGTERM)

    monkeypatch.setattr(cli, "identity", _raise_term)
    assert cli.main() == 143


def test_cli_help_includes_defaults_timeout_scope_and_version_json():
    from livingproof_sim_gazebo import cli

    help_text = cli.parser().format_help()
    assert "(default: 1000)" in help_text
    assert "(default: 60.0)" in help_text
    assert "10s-capped identity check" in help_text
    assert "as JSON and exit" in help_text


def test_cli_handles_sigterm_during_stdout_decode(monkeypatch, capsys):
    import signal as sig

    from livingproof_sim_gazebo import cli

    class _SignalingBytes(bytes):
        def decode(self, encoding="utf-8", errors="strict"):
            sig.raise_signal(sig.SIGTERM)
            return super().decode(encoding, errors)

    class _Proc:
        args = ("worker",)
        pid = 4321
        returncode = 0
        stdout = None
        stderr = None

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--steps", "1"])
    monkeypatch.setattr(cli, "identity", lambda _t: {"package": "0.0.0"})
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: _Proc())
    monkeypatch.setattr(cli, "signal_process_group", lambda *_a, **_kw: None)
    monkeypatch.setattr(
        cli, "read_bounded_worker_stdout", lambda *_a, **_kw: _SignalingBytes(b"{}")
    )
    assert cli.main() == 143
    assert capsys.readouterr().out == ""


def test_cli_render_timeout_and_pre_capture_hints(tmp_path, monkeypatch, capsys):
    import hashlib
    from pathlib import Path

    from livingproof_sim_gazebo import cli, render

    orig_capture = render.capture
    orig_tempdir = render.tempfile.TemporaryDirectory
    world = Path(cli.__file__).parent / "models/falling.sdf"
    payload = json.dumps(
        {
            "ok": True,
            "steps": 1,
            "timestep": 0.001,
            "time": 0.001,
            "trajectory": [[0.0, 0.0, 0.0, 1.0]],
            "world_sha256": hashlib.sha256(world.read_bytes()).hexdigest(),
        }
    ).encode("utf-8")

    class _Proc:
        args = ("worker",)
        pid = 5678
        returncode = 0
        stdout = None
        stderr = None

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(cli, "identity", lambda _t: {"package": "0.0.0"})
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: _Proc())
    monkeypatch.setattr(cli, "read_bounded_worker_stdout", lambda *_a, **_kw: payload)
    monkeypatch.setattr(cli, "_validate_evidence", lambda *_a, **_kw: True)
    render_out = tmp_path / "frame.png"
    monkeypatch.setattr(
        sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1", "--render-output", str(render_out)],
    )

    def _timeout(_out, _deadline):
        raise TimeoutError(
            "Gazebo camera did not produce a frame before the deadline.\n"
            "Gazebo log:\n[Wrn] EGL unavailable"
        )

    monkeypatch.setattr(render, "capture", _timeout)
    assert cli.main() == 124
    timeout_err = capsys.readouterr().err
    assert (
        "before the deadline. Try --timeout 120.\nGazebo log:\n[Wrn] EGL unavailable"
        in timeout_err
    )

    def _timeout_empty(_out, _deadline):
        raise TimeoutError(
            "Gazebo camera did not produce a frame before the deadline.\nGazebo log:\n"
        )

    monkeypatch.setattr(render, "capture", _timeout_empty)
    assert cli.main() == 124
    empty_timeout_err = capsys.readouterr().err
    assert "before the deadline. Try --timeout 120." in empty_timeout_err
    assert "Gazebo log:" not in empty_timeout_err

    def _crash_with_log(_out, _deadline):
        raise RuntimeError(
            "Gazebo stopped before producing a camera image. "
            "Check OGRE2/EGL libraries (LIBGL_ALWAYS_SOFTWARE=1) or omit "
            "--render-output for physics-only runs.\n"
            "Gazebo log:\n[Err] EGL init failed"
        )

    monkeypatch.setattr(render, "capture", _crash_with_log)
    assert cli.main() == 2
    crash_err = capsys.readouterr().err
    assert "physics-only runs.\nGazebo log:\n[Err] EGL init failed\n" in crash_err
    assert "EGL init failed." not in crash_err

    def _missing_sdf(_out, _deadline):
        raise FileNotFoundError(2, "No such file or directory", ".../models/render.sdf")

    monkeypatch.setattr(render, "capture", _missing_sdf)
    assert cli.main() == 2
    sdf_err = capsys.readouterr().err
    assert "models/render.sdf" in sdf_err
    assert "OGRE2/EGL" not in sdf_err

    def _bad_tmpdir(*args, **kwargs):
        if kwargs.get("prefix") == "gazebo-render-":
            raise PermissionError(13, "Permission denied", "/tmp")
        return orig_tempdir(*args, **kwargs)

    monkeypatch.setattr(render, "capture", orig_capture)
    monkeypatch.setattr(render.tempfile, "TemporaryDirectory", _bad_tmpdir)
    assert cli.main() == 2
    tmp_err = capsys.readouterr().err
    assert "TMPDIR permissions and free space" in tmp_err
    assert "OGRE2/EGL" not in tmp_err

    # UnicodeDecodeError reading models/render.sdf gives the package-file hint.
    orig_read_text = render.Path.read_text

    def _bad_sdf_read(self, *args, **kwargs):
        if self.name == "render.sdf" and self.parent.name == "models":
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(render.tempfile, "TemporaryDirectory", orig_tempdir)
    monkeypatch.setattr(render.Path, "read_text", _bad_sdf_read)
    assert cli.main() == 2
    sdf_decode_err = capsys.readouterr().err
    assert "models/render.sdf" in sdf_decode_err
    assert "OGRE2/EGL" not in sdf_decode_err
    monkeypatch.setattr(render.Path, "read_text", orig_read_text)

    # OSError in frames.mkdir(), world.write_text(), and server.log open() gives TMPDIR hint.
    orig_mkdir = render.Path.mkdir
    orig_write_text = render.Path.write_text
    orig_path_open = render.Path.open

    def _bad_frames_mkdir(self, *args, **kwargs):
        if self.name == "frames":
            raise PermissionError(13, "Permission denied", str(self))
        return orig_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(render.Path, "mkdir", _bad_frames_mkdir)
    assert cli.main() == 2
    mkdir_err = capsys.readouterr().err
    assert "TMPDIR permissions and free space" in mkdir_err
    assert "OGRE2/EGL" not in mkdir_err
    monkeypatch.setattr(render.Path, "mkdir", orig_mkdir)

    def _bad_world_write(self, *args, **kwargs):
        if self.name == "render.sdf" and self.parent.name != "models":
            raise OSError(28, "No space left on device", str(self))
        return orig_write_text(self, *args, **kwargs)

    monkeypatch.setattr(render.Path, "write_text", _bad_world_write)
    assert cli.main() == 2
    write_err = capsys.readouterr().err
    assert "TMPDIR permissions and free space" in write_err
    assert "OGRE2/EGL" not in write_err
    monkeypatch.setattr(render.Path, "write_text", orig_write_text)

    def _bad_log_open(self, *args, **kwargs):
        if self.name == "server.log":
            raise PermissionError(13, "Permission denied", str(self))
        return orig_path_open(self, *args, **kwargs)

    monkeypatch.setattr(render.Path, "open", _bad_log_open)
    assert cli.main() == 2
    log_err = capsys.readouterr().err
    assert "TMPDIR permissions and free space" in log_err
    assert "OGRE2/EGL" not in log_err
    monkeypatch.setattr(render.Path, "open", orig_path_open)

    # OSError opening os.devnull gives the null-device hint and closes server.log.
    opened_logs = []

    def _bad_devnull(self, *args, **kwargs):
        if self.name == "server.log":
            fh = orig_path_open(self, *args, **kwargs)
            opened_logs.append(fh)
            return fh
        if str(self) == render.os.devnull:
            raise PermissionError(13, "Permission denied", str(self))
        return orig_path_open(self, *args, **kwargs)

    monkeypatch.setattr(render.Path, "open", _bad_devnull)
    assert cli.main() == 2
    null_err = capsys.readouterr().err
    assert "system null device" in null_err
    assert "OGRE2/EGL" not in null_err
    assert len(opened_logs) == 1 and opened_logs[0].closed


def test_identity_stderr_empty_stdout_render_partition_and_none_signal_handler(
    tmp_path, monkeypatch, capsys
):
    import signal
    import subprocess
    import time

    import pytest

    from livingproof_sim_gazebo import cli, render

    monkeypatch.setattr(cli, "current_version", lambda _c: ("0.0.0", "0.0.0", "dev"))

    # 1. CalledProcessError surfaces bounded stderr tail with single punctuation.
    def _fail_bytes(*_a, **_kw):
        raise subprocess.CalledProcessError(
            127,
            ["gz", "sim", "--version"],
            output=b"",
            stderr=b"missing libgz-sim8.so.8.\n",
        )

    monkeypatch.setattr(cli.subprocess, "run", _fail_bytes)
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--version"])
    assert cli.main() == 2
    err = capsys.readouterr().err
    assert "missing libgz-sim8.so.8" in err
    assert ".." not in err

    long_stderr = "x" * 700 + "TAIL_MARKER"
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            subprocess.CalledProcessError(
                1, ["gz", "sim", "--version"], output="", stderr=long_stderr
            )
        ),
    )
    assert cli.main() == 2
    long_err = capsys.readouterr().err
    assert "TAIL_MARKER" in long_err
    assert "x" * 600 not in long_err

    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            subprocess.CalledProcessError(
                1, ["gz", "sim", "--version"], output=b"", stderr=b"." * 600
            )
        ),
    )
    assert cli.main() == 2
    dot_err = capsys.readouterr().err
    assert ": ." not in dot_err
    assert ".." not in dot_err

    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            subprocess.CalledProcessError(
                1, ["gz", "sim", "--version"], output=b"", stderr=None
            )
        ),
    )
    assert cli.main() == 2
    none_err = capsys.readouterr().err
    assert "Gazebo Harmonic is unavailable:" in none_err
    assert ".." not in none_err

    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            subprocess.CalledProcessError(
                1, ["gz", "sim", "--version"], output=b"", stderr=b"\xff\xfe bad"
            )
        ),
    )
    assert cli.main() == 2
    invalid_utf8_err = capsys.readouterr().err
    assert "bad" in invalid_utf8_err

    # Leading continuation bytes <=512 bytes and orphan bytes >512 bytes keep U+FFFD.
    for raw_invalid in (
        b"\x80\x81 bad",
        b"z" * 20 + b"\x80" + b"y" * 511,
        b"z" * 20 + b"ab" + b"y" * 511,
    ):
        monkeypatch.setattr(
            cli.subprocess,
            "run",
            lambda *_a, s=raw_invalid, **_kw: (_ for _ in ()).throw(
                subprocess.CalledProcessError(
                    1, ["gz", "sim", "--version"], output=b"", stderr=s
                )
            ),
        )
        assert cli.main() == 2
        out_err = capsys.readouterr().err
        if raw_invalid.endswith(b"bad"):
            assert "\ufffd" in out_err
            assert "bad" in out_err
        elif b"\x80" in raw_invalid:
            assert "\ufffd" in out_err
            assert "y" * 511 in out_err
        else:
            # ASCII 'ab' before cut must NOT trigger continuation skipping of 'b'.
            assert "b" + "y" * 511 in out_err

    # Slicing >512 bytes across a valid UTF-8 sequence must not emit a leading U+FFFD.
    split_utf8_stderr = b"z" * 20 + "é".encode() + b"y" * 511
    monkeypatch.setattr(
        cli.subprocess,
        "run",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            subprocess.CalledProcessError(
                1, ["gz", "sim", "--version"], output=b"", stderr=split_utf8_stderr
            )
        ),
    )
    assert cli.main() == 2
    split_err = capsys.readouterr().err
    assert "\ufffd" not in split_err
    assert "y" * 511 in split_err

    # 2. Empty or whitespace-only version stdout raises clear ValueError (no IndexError).
    for raw_stdout in (b"", b"   \n"):
        monkeypatch.setattr(
            cli.subprocess,
            "run",
            lambda *_a, out=raw_stdout, **_kw: subprocess.CompletedProcess(
                ["gz", "sim", "--version"], 0, stdout=out, stderr=b""
            ),
        )
        assert cli.main() == 2
        empty_err = capsys.readouterr().err
        assert "produced no version output" in empty_err
        assert "list index out of range" not in empty_err

    # 3. render.capture preserves non-empty caller GZ_PARTITION and isolates empty ones.
    seen_envs = []

    class _DeadProc:
        pid = 999999
        returncode = 1

        def poll(self):
            return 1

        def wait(self, timeout=None):
            return 1

    def _fake_popen(*_a, **kwargs):
        seen_envs.append(kwargs["env"])
        return _DeadProc()

    monkeypatch.setattr(render.subprocess, "Popen", _fake_popen)
    monkeypatch.setenv("GZ_PARTITION", "caller_partition")
    with pytest.raises(RuntimeError, match="stopped before producing a camera image"):
        render.capture(tmp_path / "out1.png", time.monotonic() + 5.0)
    assert seen_envs[0]["GZ_PARTITION"] == "caller_partition"
    assert seen_envs[1]["GZ_PARTITION"] == "caller_partition"

    seen_envs.clear()
    monkeypatch.setenv("GZ_PARTITION", "")
    with pytest.raises(RuntimeError, match="stopped before producing a camera image"):
        render.capture(tmp_path / "out2.png", time.monotonic() + 5.0)
    assert seen_envs[0]["GZ_PARTITION"].startswith("livingproof_")
    assert seen_envs[0]["GZ_PARTITION"] == seen_envs[1]["GZ_PARTITION"]

    # 4. signal.getsignal returning None is skipped in render.capture() and cli.main().
    real_getsignal = signal.getsignal
    real_signal = signal.signal

    def _none_getsignal(sig):
        if sig in (signal.SIGINT, signal.SIGTERM):
            return None
        return real_getsignal(sig)

    def _forbid_none_handler(sig, handler):
        if handler is None:
            raise TypeError("must not restore None signal handler")
        return real_signal(sig, handler)

    monkeypatch.setattr(signal, "getsignal", _none_getsignal)
    monkeypatch.setattr(signal, "signal", _forbid_none_handler)

    with pytest.raises(RuntimeError, match="stopped before producing a camera image"):
        render.capture(tmp_path / "out3.png", time.monotonic() + 5.0)

    monkeypatch.setattr(
        cli, "identity", lambda _t: {"engine": "Gazebo Sim, version 8.0.0"}
    )

    class _OkProc:
        pid = 999999
        returncode = 0

        def communicate(self, timeout=None):
            return _valid_evidence_json(1).encode("utf-8"), b""

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: _OkProc())
    out_json = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1", "--output", str(out_json)],
    )
    assert cli.main() == 0
    assert out_json.exists()


def test_read_tail_text_utf8_split_probe_double_signal_and_render_exit_stack(
    tmp_path, monkeypatch
):
    import signal
    import sys

    import pytest

    from livingproof_sim_gazebo import cli, render
    from livingproof_sim_gazebo._worker_errors import read_tail_text

    # 1. read_tail_text strips split UTF-8 continuation bytes when limit == max_bytes.
    p1 = tmp_path / "tail1.log"
    p1.write_bytes("é".encode() + b"a" * 1999)
    t1 = read_tail_text(p1, max_bytes=2000, limit=2000)
    assert not t1.startswith("\ufffd")
    assert t1 == "a" * 1999

    p2 = tmp_path / "tail2.log"
    p2.write_bytes("é".encode() + b"b" * 65535)
    t2 = read_tail_text(p2, max_bytes=65536, limit=65536)
    assert not t2.startswith("\ufffd")
    assert t2 == "b" * 65535

    # 2. _probe_identity does not leak KeyboardInterrupt or overwrite rc=130
    #    if SIGTERM arrives during finally/unwinding after SIGINT.
    import contextlib

    installed_handlers = {}
    real_signal = signal.signal
    real_cli_mask = cli.mask_stop_signals
    mask_calls = [0]

    def _capture_signal(sig, handler):
        prev = real_signal(sig, handler)
        if sig in (signal.SIGINT, signal.SIGTERM) and callable(handler):
            installed_handlers[sig] = handler
        return prev

    @contextlib.contextmanager
    def _sigterm_on_restore():
        mask_calls[0] += 1
        # Call #1 installs handlers; call #2 is the finally restore path.
        if mask_calls[0] == 2 and signal.SIGTERM in installed_handlers:
            installed_handlers[signal.SIGTERM](signal.SIGTERM, None)
        with real_cli_mask() as newly:
            yield newly

    def _sigint_in_probe(_timeout):
        installed_handlers[signal.SIGINT](signal.SIGINT, None)

    monkeypatch.setattr(cli.signal, "signal", _capture_signal)
    monkeypatch.setattr(cli, "mask_stop_signals", _sigterm_on_restore)
    monkeypatch.setattr(cli, "identity", _sigint_in_probe)
    monkeypatch.setattr(sys, "argv", ["livingproof-sim-gazebo", "--version"])
    assert cli.main() == 130
    assert mask_calls[0] == 2

    # 3. render.capture() closes server.log inside mask_stop_signals() and suppresses
    #    OSError from log.close() if os.devnull open raises BaseException.
    close_masks = []
    render_mask_depth = [0]
    real_render_mask = render.mask_stop_signals
    real_path_open = render.Path.open

    @contextlib.contextmanager
    def _track_render_mask():
        render_mask_depth[0] += 1
        try:
            with real_render_mask() as newly:
                yield newly
        finally:
            render_mask_depth[0] -= 1

    class _FailCloseLog:
        def __init__(self, inner):
            self._inner = inner

        def close(self):
            close_masks.append(render_mask_depth[0])
            self._inner.close()
            raise OSError("close failed")

    def _track_open(self_path, *args, **kwargs):
        if str(self_path) == render.os.devnull:
            raise KeyboardInterrupt("null open interrupted")
        fh = real_path_open(self_path, *args, **kwargs)
        if self_path.name == "server.log":
            return _FailCloseLog(fh)
        return fh

    monkeypatch.setattr(render, "mask_stop_signals", _track_render_mask)
    monkeypatch.setattr(render.Path, "open", _track_open)
    with pytest.raises(KeyboardInterrupt, match="null open interrupted"):
        render.capture(tmp_path / "out.png", float("inf"))
    assert close_masks == [1]


def test_render_output_path_substrings_do_not_misroute_hints(
    tmp_path, monkeypatch, capsys
):
    from livingproof_sim_gazebo import cli, render

    class _Proc:
        stdout = None
        stderr = None
        returncode = 0

        def wait(self, timeout=None):
            return 0

        def poll(self):
            return 0

    payload = json.dumps({"steps": [{"step": 0, "time_s": 0.0, "z": 1.0}]})
    monkeypatch.setattr(cli, "identity", lambda _t: {"package": "0.0.0"})
    monkeypatch.setattr(cli.subprocess, "Popen", lambda *_a, **_kw: _Proc())
    monkeypatch.setattr(cli, "read_bounded_worker_stdout", lambda *_a, **_kw: payload)
    monkeypatch.setattr(cli, "_validate_evidence", lambda *_a, **_kw: True)
    orig_capture = render.capture
    monkeypatch.setattr(
        render,
        "capture",
        lambda out, _deadline: (_ for _ in ()).throw(
            PermissionError(13, "Permission denied", str(out))
        ),
    )
    for filename in (
        "models/render.sdf.png",
        "my--render-output.png",
        "temporary render directory.png",
        "null device.png",
        "models/render.sdf",
        "omit --render-output for physics-only runs.png",
    ):
        target = tmp_path / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        monkeypatch.setattr(
            cli.sys,
            "argv",
            ["livingproof-sim-gazebo", "--steps", "1", "--render-output", str(target)],
        )
        assert cli.main() == 2
        err = capsys.readouterr().err
        assert "Check OGRE2/EGL libraries and --render-output permissions" in err
        assert "Check the installed package files" not in err
        assert "TMPDIR permissions" not in err
        assert "system null device" not in err

    # Relative unnormalized --render-output matching exc.filename does not get the package hint.
    rel_target = tmp_path / "models" / ".." / "models" / "render.sdf"
    monkeypatch.setattr(
        render,
        "capture",
        lambda _out, _deadline: (_ for _ in ()).throw(
            PermissionError(13, "Permission denied", str(rel_target.resolve()))
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1", "--render-output", str(rel_target)],
    )
    assert cli.main() == 2
    assert "Check OGRE2/EGL libraries" in capsys.readouterr().err

    # bytes exc.filename pointing at package models/render.sdf still gets the package hint.
    monkeypatch.setattr(
        render,
        "capture",
        lambda _out, _deadline: (_ for _ in ()).throw(
            FileNotFoundError(2, "No such file or directory", b"/pkg/models/render.sdf")
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--render-output",
            str(tmp_path / "frame.png"),
        ],
    )
    assert cli.main() == 2
    bytes_err = capsys.readouterr().err
    assert "Check the installed package files (models/render.sdf)" in bytes_err

    # Ancestor directory named models/render.sdf on --render-output gets permissions hint.
    ancestor_target = tmp_path / "models" / "render.sdf" / "frame.png"
    monkeypatch.setattr(
        render,
        "capture",
        lambda _out, _deadline: (_ for _ in ()).throw(
            PermissionError(13, "Permission denied", str(ancestor_target.parent))
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--render-output",
            str(ancestor_target),
        ],
    )
    assert cli.main() == 2
    anc_err = capsys.readouterr().err
    assert "Check OGRE2/EGL libraries and --render-output permissions" in anc_err
    assert "Check the installed package files (models/render.sdf)" not in anc_err

    # render.capture() wraps OSError reading models/render.sdf with the package-file prefix.
    monkeypatch.setattr(render, "capture", orig_capture)
    orig_read_text = render.Path.read_text

    def _boom_read(self, *args, **kwargs):
        if self.name == "render.sdf":
            raise PermissionError(13, "Permission denied", str(self))
        return orig_read_text(self, *args, **kwargs)

    import pytest

    monkeypatch.setattr(render.Path, "read_text", _boom_read)
    with pytest.raises(
        OSError,
        match=r"^\[Errno 13\] cannot read models/render\.sdf: Permission denied:",
    ) as exc_info:
        render.capture(tmp_path / "out.png", 1e18)
    assert str(exc_info.value).count("[Errno 13]") == 1
    assert str(exc_info.value).count("render.sdf") == 2

    for err_obj in (
        OSError(13, "Permission denied"),
        OSError("plain boom"),
    ):
        monkeypatch.setattr(render, "capture", orig_capture)

        def _err_read(self, *args, _e=err_obj, **kwargs):
            if self.name == "render.sdf":
                raise _e
            return orig_read_text(self, *args, **kwargs)

        monkeypatch.setattr(render.Path, "read_text", _err_read)
        monkeypatch.setattr(
            cli.sys,
            "argv",
            [
                "livingproof-sim-gazebo",
                "--steps",
                "1",
                "--render-output",
                str(tmp_path / "frame.png"),
            ],
        )
        assert cli.main() == 2
        msg = capsys.readouterr().err
        assert "Check the installed package files (models/render.sdf)" in msg
        assert "[Errno None]" not in msg
        assert msg.count("[Errno 13]") <= 1

    # Ancestor named models/render.sdf before .. still gets the --render-output hint.
    dotdot_target = tmp_path / "models" / "render.sdf" / ".." / "frame.png"
    dotdot_parent = tmp_path / "models" / "render.sdf"
    monkeypatch.setattr(
        render,
        "capture",
        lambda _out, _deadline: (_ for _ in ()).throw(
            FileExistsError(17, "File exists", str(dotdot_parent))
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--render-output",
            str(dotdot_target),
        ],
    )
    assert cli.main() == 2
    dotdot_err = capsys.readouterr().err
    assert "Check OGRE2/EGL libraries and --render-output permissions" in dotdot_err
    assert "Check the installed package files (models/render.sdf)" not in dotdot_err

    # Relative --render-output with models/render.sdf/.. also matches relative exc.filename.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        render,
        "capture",
        lambda _out, _deadline: (_ for _ in ()).throw(
            FileExistsError(17, "File exists", "models/render.sdf")
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--render-output",
            "models/render.sdf/../frame.png",
        ],
    )
    assert cli.main() == 2
    rel_dotdot_err = capsys.readouterr().err
    assert "Check OGRE2/EGL libraries and --render-output permissions" in rel_dotdot_err
    assert "Check the installed package files (models/render.sdf)" not in rel_dotdot_err

    # Unrelated models/render.sdf sibling still gets the package-file hint.
    monkeypatch.setattr(
        render,
        "capture",
        lambda _out, _deadline: (_ for _ in ()).throw(
            FileNotFoundError(
                2,
                "No such file or directory",
                str(tmp_path / "other" / "models" / "render.sdf"),
            )
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--render-output",
            str(dotdot_target),
        ],
    )
    assert cli.main() == 2
    sibling_err = capsys.readouterr().err
    assert "Check the installed package files (models/render.sdf)" in sibling_err

    # Leading // on --render-output or exc.filename still matches the ancestor path.
    for ro, fn in (
        ("//models/render.sdf/../frame.png", "//models/render.sdf"),
        ("/models/render.sdf/../frame.png", "//models/render.sdf"),
    ):
        monkeypatch.setattr(
            render,
            "capture",
            lambda _out, _deadline, _fn=fn: (_ for _ in ()).throw(
                FileExistsError(17, "File exists", _fn)
            ),
        )
        monkeypatch.setattr(
            cli.sys,
            "argv",
            ["livingproof-sim-gazebo", "--steps", "1", "--render-output", ro],
        )
        assert cli.main() == 2
        dbl_err = capsys.readouterr().err
        assert "Check OGRE2/EGL libraries and --render-output permissions" in dbl_err
        assert "Check the installed package files (models/render.sdf)" not in dbl_err

    # Relative unrelated models/render.sdf still gets the package-file hint.
    monkeypatch.setattr(
        render,
        "capture",
        lambda _out, _deadline: (_ for _ in ()).throw(
            FileNotFoundError(2, "No such file or directory", "models/render.sdf")
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1", "--render-output", "frame.png"],
    )
    assert cli.main() == 2
    rel_sib_err = capsys.readouterr().err
    assert "Check the installed package files (models/render.sdf)" in rel_sib_err


def test_audit_fixes_fd_filename_enametoolong_tmpdir_signals_and_cr(
    tmp_path, monkeypatch, capsys
):
    import os
    import signal
    import time

    import pytest

    from livingproof_sim_gazebo import _worker_errors as we
    from livingproof_sim_gazebo import cli, render

    # 1. write_atomic_bytes supports valid 255-byte filenames without ENAMETOOLONG.
    name_max = os.pathconf(tmp_path, "PC_NAME_MAX")
    long_target = tmp_path / ("a" * min(255, name_max))
    we.write_atomic_bytes(long_target, b"ok")
    assert long_target.read_bytes() == b"ok"

    # 2. cli.main() handles integer OSError.filename without raising TypeError.
    monkeypatch.setattr(
        cli, "identity", lambda _t=10: {"engine": "Gazebo Sim, version 8.0.0"}
    )

    class _ValidProc:
        args = ("_worker",)
        returncode = 0
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            return '{"ok": true}\n\r\r\n', ""

    monkeypatch.setattr(cli.subprocess, "Popen", lambda *a, **kw: _ValidProc())
    monkeypatch.setattr(cli, "_validate_evidence", lambda *_a: True)
    orig_capture = render.capture
    monkeypatch.setattr(
        render,
        "capture",
        lambda _out, _deadline: (_ for _ in ()).throw(
            OSError(9, "Bad file descriptor", 7)
        ),
    )
    monkeypatch.setattr(
        cli.sys,
        "argv",
        [
            "livingproof-sim-gazebo",
            "--steps",
            "1",
            "--render-output",
            str(tmp_path / "fd.png"),
        ],
    )
    assert cli.main() == 2
    assert "Headless camera capture failed:" in capsys.readouterr().err

    # 3. Trailing \r\r\n after valid JSON is ignored by _split_ascii_lines filter.
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1"],
    )
    assert cli.main() == 0

    # 4. Hint routing handles OSError from os.path.abspath()/os.getcwd().
    orig_getcwd = os.getcwd
    orig_abspath = os.path.abspath

    def _boom_cwd():
        raise FileNotFoundError(2, "No such file or directory")

    def _boom_abs(_p):
        raise FileNotFoundError(2, "No such file or directory")

    def _capture_with_missing_cwd(_out, _deadline):
        monkeypatch.setattr(os, "getcwd", _boom_cwd)
        monkeypatch.setattr(os.path, "abspath", _boom_abs)
        raise FileNotFoundError(2, "No such file or directory", "models/render.sdf")

    monkeypatch.setattr(render, "capture", _capture_with_missing_cwd)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1", "--render-output", "frame.png"],
    )
    assert cli.main() == 2
    assert (
        "Check the installed package files (models/render.sdf)"
        in capsys.readouterr().err
    )
    monkeypatch.setattr(os, "getcwd", orig_getcwd)
    monkeypatch.setattr(os.path, "abspath", orig_abspath)
    # Missing cwd must not conflate relative --render-output with absolute /models/render.sdf.
    for rel_ro, abs_fn in (
        ("models/render.sdf", "/models/render.sdf"),
        ("models/render.sdf/out.png", "/models/render.sdf"),
        ("../models/render.sdf", "/models/render.sdf"),
    ):
        monkeypatch.setattr(os, "getcwd", orig_getcwd)
        monkeypatch.setattr(os.path, "abspath", orig_abspath)

        def _cap_abs(_out, _deadline, _fn=abs_fn):
            monkeypatch.setattr(os, "getcwd", _boom_cwd)
            monkeypatch.setattr(os.path, "abspath", _boom_abs)
            raise FileNotFoundError(2, "No such file or directory", _fn)

        monkeypatch.setattr(render, "capture", _cap_abs)
        monkeypatch.setattr(
            cli.sys,
            "argv",
            ["livingproof-sim-gazebo", "--steps", "1", "--render-output", rel_ro],
        )
        assert cli.main() == 2
        assert (
            "Check the installed package files (models/render.sdf)"
            in capsys.readouterr().err
        )
    monkeypatch.setattr(os, "getcwd", orig_getcwd)
    monkeypatch.setattr(os.path, "abspath", orig_abspath)
    monkeypatch.setattr(render, "capture", orig_capture)

    # 5. _check_output_target fails when relative Path(".") does not exist.
    orig_stat = os.stat

    def _stat_no_cwd(path, *a, **kw):
        if os.fspath(path) == ".":
            raise FileNotFoundError(2, "No such file or directory", ".")
        return orig_stat(path, *a, **kw)

    monkeypatch.setattr(os, "stat", _stat_no_cwd)
    monkeypatch.setattr(
        cli.sys,
        "argv",
        ["livingproof-sim-gazebo", "--steps", "1", "--output", "out.json"],
    )
    assert cli.main() == 2
    assert "current working directory does not exist" in capsys.readouterr().err
    monkeypatch.setattr(os, "stat", orig_stat)

    # 6. render.capture wraps lone surrogates / XML-invalid chars in TMPDIR and cleans up tmp_dir.
    created_dirs = []
    orig_tempdir = render.tempfile.TemporaryDirectory

    class _SpyTempDir:
        def __init__(self, prefix=""):
            self.name = str(tmp_path / f"{prefix}bad\x01name")
            os.makedirs(self.name, exist_ok=True)
            created_dirs.append(self.name)

        def cleanup(self):
            import shutil

            shutil.rmtree(self.name, ignore_errors=True)

    monkeypatch.setattr(render.tempfile, "TemporaryDirectory", _SpyTempDir)
    with pytest.raises(OSError, match="cannot prepare temporary render directory:"):
        render.capture(tmp_path / "x.png", time.monotonic() + 5.0)
    assert created_dirs and not os.path.exists(created_dirs[0])

    class _SurrogateTempDir(_SpyTempDir):
        def __init__(self, prefix=""):
            self.real = str(tmp_path / f"{prefix}surr")
            os.makedirs(self.real, exist_ok=True)
            self.name = self.real + "\udcff"

        def cleanup(self):
            import shutil

            # Only self.real exists on disk unless frames/ or render.sdf used self.name.
            shutil.rmtree(self.real, ignore_errors=True)
            shutil.rmtree(self.name, ignore_errors=True)

    monkeypatch.setattr(render.tempfile, "TemporaryDirectory", _SurrogateTempDir)
    with pytest.raises(OSError, match="cannot prepare temporary render directory:"):
        render.capture(tmp_path / "y.png", time.monotonic() + 5.0)

    # 7. render.capture installs SIGINT/SIGTERM handlers before TemporaryDirectory creation.
    events = []
    orig_signal = render.signal.signal

    def _spy_signal(num, handler):
        if num == signal.SIGTERM and getattr(handler, "__name__", None) == "interrupt":
            events.append(("signal", num))
        return orig_signal(num, handler)

    def _spy_mkdtemp(*a, **kw):
        events.append(("tempdir",))
        raise OSError("stop after tempdir")

    monkeypatch.setattr(render.signal, "signal", _spy_signal)
    monkeypatch.setattr(render.tempfile, "TemporaryDirectory", _spy_mkdtemp)
    with pytest.raises(OSError, match="cannot prepare temporary render directory:"):
        render.capture(tmp_path / "z.png", time.monotonic() + 5.0)
    monkeypatch.setattr(render.tempfile, "TemporaryDirectory", orig_tempdir)
    assert events == [("signal", signal.SIGTERM), ("tempdir",)]
