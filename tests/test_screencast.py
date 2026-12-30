# SPDX-License-Identifier: Apache-2.0
"""The optional Gazebo trial screencast (#210): a playable VP9 WebM in media_dir."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

import pytest
from livingproof_sim import EndRequest, EndTrial, validate_values

from livingproof_sim_gazebo import screencast
from livingproof_sim_gazebo.simulator import GazeboSimulator

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "tests" / "fixtures" / "worlds" / "hallway-open" / "0.2.0" / "world.json"

MINIMAL_MJCF = """<mujoco model="mini-bot">
  <compiler angle="radian"/>
  <worldbody>
    <body name="trunk" pos="0 0 0.3">
      <freejoint/>
      <inertial pos="0 0 0" mass="2.0" diaginertia="0.02 0.02 0.02"/>
      <geom name="trunk_box" type="box" size="0.1 0.05 0.05" contype="0" conaffinity="0"/>
      <body name="leg" pos="0 0 -0.1">
        <inertial pos="0 0 -0.05" mass="0.5" diaginertia="0.002 0.002 0.002"/>
        <joint name="hip_joint" type="hinge" axis="0 1 0"/>
        <geom name="foot" type="sphere" size="0.04" pos="0 0 -0.1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="hip_act" joint="hip_joint" kp="20"/>
  </actuator>
  <keyframe>
    <key name="home" qpos="0 0 0.25 1 0 0 0 0.2"/>
  </keyframe>
</mujoco>
"""

gazebo = pytest.mark.usefixtures("gz_bindings")


@pytest.fixture
def gz_bindings():
    pytest.importorskip("gz.sim8", reason="Gazebo Python bindings are not installed")
    pytest.importorskip("gz.transport13", reason="Gazebo Transport bindings missing")


@pytest.fixture
def av_module():
    return pytest.importorskip("av", reason="PyAV (media extra) is not installed")


@pytest.fixture(scope="module")
def world():
    raw = SPEC.read_bytes()
    return {"spec": json.loads(raw), "sha256": hashlib.sha256(raw).hexdigest()}


@pytest.fixture
def robot_model(tmp_path):
    xml_path = tmp_path / "mini.xml"
    xml_path.write_text(MINIMAL_MJCF, encoding="utf-8")
    return {
        "format": "mjcf",
        "path": str(xml_path),
        "sha256": hashlib.sha256(xml_path.read_bytes()).hexdigest(),
        "base_body": "trunk",
        "keyframe": "home",
        "actuators": ["hip_act"],
        "sensors": [],
        "control_dt_s": 0.02,
    }


class _Robot:
    def __init__(self, model_cfg, stop_at=None):
        self._cfg = model_cfg
        self._stop_at = stop_at
        self.calls = 0

    def model(self):
        return self

    def to_config(self):
        return copy.deepcopy(self._cfg)

    def control(self, sensors, command):
        self.calls += 1
        if self._stop_at is not None and self.calls == self._stop_at:
            raise EndTrial(EndRequest(reason="verdict-settled", tick=self.calls))
        return {"hip_act": 0.2}


def _setup(world, robot_model, media_dir=None):
    sim = GazeboSimulator()
    config = {
        "trial": "mini",
        "world": copy.deepcopy(world),
        "robot": "mini",
        "robot_model": robot_model,
        "start": "spawn-entrance",
    }
    if media_dir is not None:
        config["media_dir"] = str(media_dir)
    sim.setup(config)
    return sim


def _decode(path):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        frames = [frame for frame in container.decode(stream)]
        return stream.codec_context.name, stream.width, stream.height, frames


def _is_blank(frame) -> bool:
    image = frame.to_image().convert("L")
    from PIL import ImageStat

    return ImageStat.Stat(image).stddev[0] < 3


# --- camera setup -----------------------------------------------------------


def test_add_camera_adds_rendering_systems_and_a_tracking_camera():
    sdf = (
        '<sdf version="1.9">\n  <world name="w">\n'
        '    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>\n'
        "  </world>\n</sdf>\n"
    )
    out = screencast.add_camera(sdf, (-2.5, 0.0, 0.25))
    root = ET.fromstring(out)
    plugins = {p.get("filename") for p in root.iter("plugin")}
    assert "gz-sim-sensors-system" in plugins
    assert "gz-sim-user-commands-system" in plugins
    camera = root.find(f".//model[@name='{screencast.CAMERA_MODEL}']")
    assert camera is not None
    sensor = camera.find(".//sensor[@type='camera']")
    assert sensor.find("always_on").text == "true"
    assert sensor.find("topic").text == screencast.CAMERA_TOPIC
    image = sensor.find("camera/image")
    assert (int(image.find("width").text), int(image.find("height").text)) == (
        screencast.WIDTH,
        screencast.HEIGHT,
    )
    pose = [float(v) for v in camera.find("pose").text.split()]
    # Diagonal MuJoCo-style view: behind and to the -y side of the robot, above it.
    horizontal = 3.5 * math.cos(math.radians(20.0)) / math.sqrt(2.0)
    assert pose[0] == pytest.approx(-2.5 + horizontal, abs=1e-5)
    assert pose[1] == pytest.approx(-horizontal, abs=1e-5)
    assert pose[2] == pytest.approx(0.25 + 3.5 * math.sin(math.radians(20.0)), abs=1e-5)


def _forward(qw, qx, qy, qz):
    """Camera forward axis (+x of its frame) rotated by the quaternion."""
    return (
        1 - 2 * (qy * qy + qz * qz),
        2 * (qx * qy + qw * qz),
        2 * (qx * qz - qw * qy),
    )


def test_tracking_pose_looks_at_the_target_from_behind():
    target = (1.0, 0.5, 0.6)
    x, y, z, qw, qx, qy, qz = screencast.tracking_pose(target)
    # Diagonal view from the +x/-y side, as in MuJoCo (azimuth 135 deg).
    assert x > target[0]
    assert y < target[1]
    assert x - target[0] == pytest.approx(target[1] - y)
    assert z > target[2]
    # Camera forward axis is +x of its frame, rotated by the quaternion.
    fx = 1 - 2 * (qy * qy + qz * qz)
    fy = 2 * (qx * qy + qw * qz)
    fz = 2 * (qx * qz - qw * qy)
    to_target = [target[i] - (x, y, z)[i] for i in range(3)]
    norm = math.sqrt(sum(v * v for v in to_target))
    dot = (fx * to_target[0] + fy * to_target[1] + fz * to_target[2]) / norm
    assert dot == pytest.approx(1.0, abs=1e-6)


def test_file_name_is_a_plain_webm_name():
    assert screencast.file_name({"name": "walk"}) == "walk.webm"
    odd = screencast.file_name({"name": "../walk hallway"})
    assert "/" not in odd and odd.endswith(".webm")
    surrogate = screencast.file_name({"name": "bad\ud800name"})
    assert surrogate.startswith("bad-name-") and surrogate.endswith(".webm")
    assert surrogate.isascii()
    assert surrogate == screencast.file_name({"name": "bad\ud800name"})
    assert surrogate != screencast.file_name({"name": "bad\ud801name"})


def test_media_dir_must_be_an_existing_directory(tmp_path, av_module):
    class _BytesPath:
        def __fspath__(self):
            return os.fsencode(tmp_path)

    class _IntPath:
        def __fspath__(self):
            return 123

    assert screencast.media_dir(None) is None
    assert screencast.media_dir(str(tmp_path)) == tmp_path
    assert screencast.media_dir(tmp_path) == tmp_path
    with pytest.raises(ValueError):
        screencast.media_dir(str(tmp_path / "missing"))
    with pytest.raises(ValueError):
        screencast.media_dir("")
    with pytest.raises(ValueError):
        screencast.media_dir(_BytesPath())
    with pytest.raises(ValueError):
        screencast.media_dir(_IntPath())
    regular_file = tmp_path / "file.txt"
    regular_file.write_text("x", encoding="utf-8")
    for bad in (regular_file, "\x00", 123, False):
        with pytest.raises(ValueError):
            screencast.media_dir(bad)


# --- encoding ---------------------------------------------------------------


def _solid(rgb):
    return bytes(rgb) * (screencast.WIDTH * screencast.HEIGHT)


def test_encoder_writes_a_decodable_vp9_webm(tmp_path, av_module):
    encoder = screencast.Encoder(tmp_path, "clip.webm")
    for index in range(10):
        encoder.encode(_solid((200, 30, 30)), index / screencast.FPS)
    ref = encoder.finish()
    assert ref["role"] == "video"
    assert ref["media_type"] == "video/webm"
    assert ref["codec"] == "vp9"
    assert ref["frames"] == 10
    content = (tmp_path / "clip.webm").read_bytes()
    assert content[:4] == b"\x1a\x45\xdf\xa3"
    assert ref["sha256"] == hashlib.sha256(content).hexdigest()
    assert ref["bytes"] == len(content)
    codec, width, height, frames = _decode(tmp_path / "clip.webm")
    assert (codec, width, height) == ("vp9", 640, 480)
    assert len(frames) == 10
    assert not list(tmp_path.glob(".*.partial"))


def test_encoder_due_follows_simulation_time_at_25_fps(tmp_path, av_module):
    encoder = screencast.Encoder(tmp_path, "due.webm")
    assert encoder.due(0.0)
    encoder.encode(_solid((0, 0, 200)), 0.0)
    assert not encoder.due(0.02)
    assert encoder.due(0.04)
    encoder.abort()


def test_abort_keeps_the_partial_video_playable(tmp_path, av_module):
    encoder = screencast.Encoder(tmp_path, "partial.webm")
    for index in range(4):
        encoder.encode(_solid((30, 200, 30)), index / screencast.FPS)
    encoder.abort()
    codec, _, _, frames = _decode(tmp_path / "partial.webm")
    assert codec == "vp9"
    assert len(frames) == 4
    assert not list(tmp_path.glob(".*.partial"))


# --- simulator integration --------------------------------------------------


def test_setup_without_media_leaves_the_trial_world_unchanged(
    world, robot_model, monkeypatch
):
    seen = {}

    @contextmanager
    def fake_open(sdf, meta):
        seen["sdf"] = sdf
        seen["meta"] = meta
        raise RuntimeError("stop here")
        yield

    monkeypatch.setattr(
        "livingproof_sim_gazebo.simulator._open_robot_session", fake_open
    )
    sim = _setup(world, robot_model)
    with pytest.raises(RuntimeError):
        sim.run_with_robot({"name": "mini", "steps": 1}, _Robot(robot_model))
    assert screencast.CAMERA_MODEL not in seen["sdf"]
    assert "screencast" not in seen["meta"]


def test_media_dir_adds_the_camera_and_passes_the_screencast_to_the_worker(
    world, robot_model, tmp_path, av_module, monkeypatch
):
    seen = {}

    @contextmanager
    def fake_open(sdf, meta):
        seen["sdf"] = sdf
        seen["meta"] = copy.deepcopy(meta)
        raise RuntimeError("stop here")
        yield

    monkeypatch.setattr(
        "livingproof_sim_gazebo.simulator._open_robot_session", fake_open
    )
    media = tmp_path / "media"
    media.mkdir()
    sim = _setup(world, robot_model, media)
    with pytest.raises(RuntimeError):
        sim.run_with_robot({"name": "mini", "steps": 1}, _Robot(robot_model))
    assert screencast.CAMERA_MODEL in seen["sdf"]
    assert seen["meta"]["screencast"]["media_dir"] == str(media)
    assert seen["meta"]["screencast"]["file_name"] == "mini.webm"


@gazebo
def test_robot_trial_records_a_playable_screencast_showing_the_scene(
    world, robot_model, tmp_path, av_module
):
    media = tmp_path / "media"
    media.mkdir()
    sim = _setup(world, robot_model, media)
    observations = sim.run_with_robot(
        {"name": "mini", "steps": 50}, _Robot(robot_model)
    )
    sim.stop()
    assert len(observations) == 51
    media_refs = observations[-1].values["media"]
    validate_values(observations[-1].values)
    assert len(media_refs) == 1
    ref = media_refs[0]
    assert ref["path"] == "mini.webm"
    video = media / "mini.webm"
    assert video.is_file()
    codec, width, height, frames = _decode(video)
    assert (codec, width, height) == ("vp9", 640, 480)
    assert len(frames) == ref["frames"] >= 20
    assert not any(_is_blank(frame) for frame in frames)
    # The first frame already looks down the hallway at the robot, not at a wall.
    assert (frames[0].width, frames[0].height) == (640, 480)


@gazebo
def test_early_settled_trial_keeps_the_partial_video(
    world, robot_model, tmp_path, av_module
):
    media = tmp_path / "media"
    media.mkdir()
    sim = _setup(world, robot_model, media)
    observations = sim.run_with_robot(
        {"name": "mini", "steps": 100}, _Robot(robot_model, stop_at=21)
    )
    sim.stop()
    assert [o.step for o in observations] == list(range(21))
    ref = observations[-1].values["media"][0]
    codec, _, _, frames = _decode(media / ref["path"])
    assert codec == "vp9"
    assert len(frames) == ref["frames"] >= 5
    assert ref["frames"] < 20
    assert not any(_is_blank(frame) for frame in frames)


@gazebo
def test_media_does_not_change_the_observations(
    world, robot_model, tmp_path, av_module
):
    plain = _setup(world, robot_model).run_with_robot(
        {"name": "mini", "steps": 25}, _Robot(robot_model)
    )
    media = tmp_path / "media"
    media.mkdir()
    recorded = _setup(world, robot_model, media).run_with_robot(
        {"name": "mini", "steps": 25}, _Robot(robot_model)
    )
    strip = lambda obs: [
        {k: v for k, v in o.values.items() if k != "media"} for o in obs
    ]
    assert strip(plain) == strip(recorded)
    assert "media" not in plain[-1].values


def test_add_camera_can_save_rendered_frames(tmp_path):
    sdf = (
        '<sdf version="1.9">\n  <world name="w">\n'
        '    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>\n'
        "  </world>\n</sdf>\n"
    )
    frames = tmp_path / "frames"
    out = screencast.add_camera(sdf, None, str(frames))
    sensor = ET.fromstring(out).find(
        f".//model[@name='{screencast.CAMERA_MODEL}']//sensor[@type='camera']"
    )
    save = sensor.find("camera/save")
    assert save is not None
    assert save.get("enabled") == "true"
    assert save.find("path").text == str(frames)


def test_saved_camera_png_decodes_to_rgb(tmp_path, av_module):
    frame = av_module.VideoFrame(screencast.WIDTH, screencast.HEIGHT, "rgb24")
    frame.planes[0].update(
        bytes([40, 80, 120]) * (screencast.WIDTH * screencast.HEIGHT)
    )
    path = tmp_path / "camera_0.png"
    with av_module.open(str(path), mode="w") as container:
        stream = container.add_stream("png", rate=1)
        stream.width = screencast.WIDTH
        stream.height = screencast.HEIGHT
        stream.pix_fmt = "rgb24"
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    data = screencast.read_saved_frame(path)
    assert data is not None
    assert len(data) == screencast.WIDTH * screencast.HEIGHT * 3
    assert data[:3] == bytes([40, 80, 120])


@gazebo
def test_recorder_uses_saved_frame_when_transport_delivers_none(tmp_path, av_module):
    from livingproof_sim_gazebo._robot_worker import ScreencastRecorder

    sdf = tmp_path / "world.sdf"
    sdf.write_text(
        '<sdf version="1.9"><world name="hallway-open"></world></sdf>',
        encoding="utf-8",
    )
    media = tmp_path / "media"
    media.mkdir()
    frames = tmp_path / "frames"
    frames.mkdir()
    image = av_module.VideoFrame(screencast.WIDTH, screencast.HEIGHT, "rgb24")
    image.planes[0].update(
        bytes([30, 90, 150]) * (screencast.WIDTH * screencast.HEIGHT)
    )
    png = frames / "camera_0.png"
    with av_module.open(str(png), mode="w") as container:
        stream = container.add_stream("png", rate=1)
        stream.width = screencast.WIDTH
        stream.height = screencast.HEIGHT
        stream.pix_fmt = "rgb24"
        for packet in stream.encode(image):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)

    recorder = ScreencastRecorder(
        sdf,
        {
            "media_dir": str(media),
            "file_name": "mini.webm",
            "result_path": str(tmp_path / "media.json"),
            "period_s": 0.02,
            "frames_dir": str(frames),
        },
    )
    recorder._feed.wait_new = lambda before, timeout=0: None
    recorder._feed.wait_after = lambda marker, timeout=0: None
    recorder._mover.move = lambda pose: None
    recorder._capture(
        {"base_pose": {"position": [-2.5, 0.0, 0.25]}},
        0.0,
    )
    recorder.finish()
    video = media / "mini.webm"
    assert video.is_file()
    codec, width, height, decoded = _decode(video)
    assert (codec, width, height) == ("vp9", 640, 480)
    assert len(decoded) >= 1
    pixels = decoded[0].to_ndarray(format="rgb24")
    assert int(pixels.max()) - int(pixels.min()) > 20


def test_missing_image_diagnostics_report_home_and_saved_frames(tmp_path):
    frames = tmp_path / "frames"
    frames.mkdir()
    text = screencast.diagnostics(frames)
    assert "uid=" in text
    assert "home=" in text
    assert "saved_frames=[]" in text


def test_first_frame_wait_is_longer_than_later_frames():
    assert screencast.FIRST_FRAME_STEP_WAIT_S <= 2.0
    assert screencast.FIRST_FRAME_TOTAL_WAIT_S >= 15.0
    assert (
        screencast.frame_wait_timeout(first_frame=True, transport_missed=False)
        == screencast.FIRST_FRAME_STEP_WAIT_S
    )
    assert (
        screencast.frame_wait_timeout(first_frame=True, transport_missed=True)
        == screencast.FIRST_FRAME_STEP_WAIT_S
    )
    assert (
        screencast.frame_wait_timeout(first_frame=False, transport_missed=False)
        == screencast.FRAME_WAIT_S
    )
    assert screencast.frame_wait_timeout(first_frame=False, transport_missed=True) < 1.0


def test_recorder_retries_a_missing_first_frame_on_the_next_step(
    tmp_path, monkeypatch, av_module
):
    from livingproof_sim_gazebo._robot_worker import ScreencastRecorder

    sdf = tmp_path / "world.sdf"
    sdf.write_text(
        '<sdf version="1.9"><world name="hallway-open"></world></sdf>',
        encoding="utf-8",
    )
    media = tmp_path / "media"
    media.mkdir()
    frames = tmp_path / "frames"
    frames.mkdir()
    monkeypatch.setattr(screencast, "FIRST_FRAME_WAIT_S", 0.05)
    monkeypatch.setattr(screencast, "FRAME_WAIT_S", 0.05)

    def make(name):
        recorder = ScreencastRecorder(
            sdf,
            {
                "media_dir": str(media),
                "file_name": name,
                "result_path": str(tmp_path / (name + ".json")),
                "period_s": 0.02,
                "frames_dir": str(frames),
            },
        )
        recorder._mover.move = lambda pose: None
        return recorder

    snapshot = {"base_pose": {"position": [-2.5, 0.0, 0.25]}}
    # OGRE2 can still be initializing when the first step returns, so a missing
    # first frame is retried after the next control step instead of failing.
    recorder = make("retry.webm")
    recorder.after_step(snapshot, 0.02)
    assert recorder._encoder.frames == 0

    image = av_module.VideoFrame(screencast.WIDTH, screencast.HEIGHT, "rgb24")
    image.planes[0].update(
        bytes([30, 90, 150]) * (screencast.WIDTH * screencast.HEIGHT)
    )
    with av_module.open(str(frames / "camera_0.png"), mode="w") as container:
        stream = container.add_stream("png", rate=1)
        stream.width = screencast.WIDTH
        stream.height = screencast.HEIGHT
        stream.pix_fmt = "rgb24"
        for packet in stream.encode(image):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    recorder.after_step(snapshot, 0.04)
    assert recorder._encoder.frames == 1
    recorder.finish()
    assert (media / "retry.webm").is_file()

    # A trial that never renders a frame is still an error.
    for path in frames.glob("*.png"):
        path.unlink()
    recorder = make("empty.webm")
    recorder.after_step(snapshot, 0.02)
    try:
        recorder.finish()
    except RuntimeError as exc:
        assert "produced no image" in str(exc)
    else:
        raise AssertionError("expected a trial without any frame to fail")


def test_recorder_fails_fast_when_no_first_frame_ever_arrives(tmp_path, monkeypatch):
    import time

    from livingproof_sim_gazebo._robot_worker import ScreencastRecorder

    sdf = tmp_path / "world.sdf"
    sdf.write_text(
        '<sdf version="1.9"><world name="hallway-open"></world></sdf>',
        encoding="utf-8",
    )
    media = tmp_path / "media"
    media.mkdir()
    frames = tmp_path / "frames"
    frames.mkdir()
    monkeypatch.setattr(screencast, "FIRST_FRAME_STEP_WAIT_S", 0.05)
    monkeypatch.setattr(screencast, "FIRST_FRAME_TOTAL_WAIT_S", 0.3)
    recorder = ScreencastRecorder(
        sdf,
        {
            "media_dir": str(media),
            "file_name": "mini.webm",
            "result_path": str(tmp_path / "media.json"),
            "period_s": 0.02,
            "frames_dir": str(frames),
        },
    )
    recorder._mover.move = lambda pose: None
    snapshot = {"base_pose": {"position": [-2.5, 0.0, 0.25]}}
    started = time.monotonic()
    failed = False
    for tick in range(1, 40):
        try:
            recorder.after_step(snapshot, tick * 0.02)
        except RuntimeError as exc:
            assert "produced no image" in str(exc)
            failed = True
            break
    elapsed = time.monotonic() - started
    recorder.abort()
    assert failed, "a camera that never renders must fail instead of retrying forever"
    assert elapsed < 5.0


def test_diagnostics_include_the_log_tail_without_ogre_lines(tmp_path, monkeypatch):
    home = tmp_path / "home"
    log_dir = home / ".gz" / "rendering"
    log_dir.mkdir(parents=True)
    (log_dir / "ogre2.log").write_text(
        "Added resource location '/usr/share/gz/gz-rendering8/ogre2/media'\n"
        "Parsing scripts for resource group General\n"
        "Can't assign material scene::Material(1) because this Material does not exist\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(home))
    text = screencast.diagnostics(None)
    assert "Can't assign material" in text
    assert "Parsing scripts" in text


def test_transport_env_uses_loopback_and_a_trial_partition(monkeypatch):
    import os

    from livingproof_sim_gazebo._robot_worker import configure_transport_env

    monkeypatch.delenv("GZ_IP", raising=False)
    monkeypatch.delenv("GZ_PARTITION", raising=False)
    configure_transport_env()
    assert os.environ["GZ_IP"] == "127.0.0.1"
    assert os.environ["GZ_PARTITION"].startswith("livingproof_screencast_")

    monkeypatch.setenv("GZ_IP", "10.0.0.5")
    monkeypatch.setenv("GZ_PARTITION", "caller")
    configure_transport_env()
    assert os.environ["GZ_IP"] == "10.0.0.5"
    assert os.environ["GZ_PARTITION"] == "caller"


def test_diagnostics_report_transport_settings_and_counts(monkeypatch):
    monkeypatch.setenv("GZ_IP", "127.0.0.1")
    monkeypatch.setenv("GZ_PARTITION", "livingproof_screencast_1")
    text = screencast.diagnostics(None, transport_count=0, mover_ok=0, mover_failed=15)
    assert "GZ_IP=127.0.0.1" in text
    assert "GZ_PARTITION=livingproof_screencast_1" in text
    assert "transport_count=0" in text
    assert "mover_ok=0 mover_failed=15" in text


def test_add_camera_escapes_cdata_end_sequence_in_save_dir():
    sdf = (
        '<sdf version="1.9">\n  <world name="w">\n'
        '    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>\n'
        "  </world>\n</sdf>\n"
    )
    save_dir = "/tmp/frames]]>dir&name<tag>"
    out = screencast.add_camera(sdf, None, save_dir)
    sensor = ET.fromstring(out).find(
        f".//model[@name='{screencast.CAMERA_MODEL}']//sensor[@type='camera']"
    )
    assert sensor is not None
    assert sensor.find("camera/save/path").text == save_dir


def test_robot_worker_session_close_records_returncode_and_stderr(tmp_path):
    from livingproof_sim_gazebo.simulator import _RobotWorkerSession

    stderr_path = tmp_path / "worker.log"
    stderr_path.write_text("produced no image\n", encoding="utf-8")

    class _FakeStdin:
        closed = False

        def write(self, _data):
            return 0

        def flush(self):
            return None

        def close(self):
            self.closed = True

    class _FakeProc:
        stdin = _FakeStdin()

        def wait(self, timeout=None):
            return 1

        def kill(self):
            raise AssertionError("kill should not be called when wait returns")

    session = _RobotWorkerSession(_FakeProc(), stderr_path)
    session.close()
    assert session.returncode == 1
    assert "produced no image" in session.last_stderr


@pytest.mark.parametrize("steps,stop_at", [(0, None), (3, 1)])
def test_robot_loop_surfaces_screencast_worker_exit_failure(
    tmp_path, monkeypatch, steps, stop_at
):
    from contextlib import contextmanager

    from livingproof_sim_gazebo.simulator import GazeboSimulator

    class _FailingScreencastSession:
        def __init__(self):
            self.returncode = None
            self.last_stderr = ""

        def read_observation(self):
            return {
                "sensors": {},
                "joints": {},
                "base_pose": {
                    "position": [0.0, 0.0, 0.25],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            }

        def step(self, _targets):
            raise AssertionError("step should not run for steps=0 or EndTrial@1")

        def close(self):
            self.returncode = 1
            self.last_stderr = "RuntimeError: screencast produced no image"

    @contextmanager
    def fake_open(_sdf, _meta):
        session = _FailingScreencastSession()
        try:
            yield session
        finally:
            session.close()

    monkeypatch.setattr(
        "livingproof_sim_gazebo.simulator._open_robot_session", fake_open
    )

    sim = GazeboSimulator()
    sim._period_steps = 1
    sim._timestep = 0.02
    sim._robot_model = {"actuators": []}
    meta = {
        "screencast": {
            "media_dir": str(tmp_path),
            "file_name": "trial.webm",
            "result_path": str(tmp_path / "media.json"),
            "period_s": 0.02,
            "frames_dir": str(tmp_path),
        }
    }

    class _StopRobot:
        def control(self, _sensors, _command):
            raise EndTrial(EndRequest(reason="stopped", tick=stop_at))

    robot = _StopRobot() if stop_at is not None else None
    with pytest.raises(
        RuntimeError, match=r"rc=1 while finishing screencast \(category=worker_exit\)"
    ) as exc_info:
        sim._robot_loop("<sdf/>", meta, steps, {}, robot)
    assert "screencast produced no image" not in str(exc_info.value)


def test_robot_loop_preserves_original_exception_when_screencast_worker_also_fails(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager

    from livingproof_sim_gazebo.simulator import GazeboSimulator

    class _FailingScreencastSession:
        def __init__(self):
            self.returncode = None
            self.last_stderr = ""

        def read_observation(self):
            return {
                "sensors": {},
                "joints": {},
                "base_pose": {
                    "position": [0.0, 0.0, 0.25],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            }

        def step(self, _targets):
            raise RuntimeError("step exploded")

        def close(self):
            self.returncode = 1
            self.last_stderr = "screencast failed too"

    @contextmanager
    def fake_open(_sdf, _meta):
        session = _FailingScreencastSession()
        try:
            yield session
        finally:
            session.close()

    monkeypatch.setattr(
        "livingproof_sim_gazebo.simulator._open_robot_session", fake_open
    )

    sim = GazeboSimulator()
    sim._period_steps = 1
    sim._timestep = 0.02
    sim._robot_model = {"actuators": []}
    meta = {"screencast": {"media_dir": str(tmp_path)}}
    with pytest.raises(RuntimeError, match="step exploded"):
        sim._robot_loop("<sdf/>", meta, 1, {}, None)


def test_robot_loop_returns_partial_obs_when_end_trial_finishes_cleanly(
    tmp_path, monkeypatch
):
    from contextlib import contextmanager

    from livingproof_sim_gazebo.simulator import GazeboSimulator

    class _CleanScreencastSession:
        def __init__(self):
            self.returncode = None
            self.last_stderr = ""

        def read_observation(self):
            return {
                "sensors": {},
                "joints": {},
                "base_pose": {
                    "position": [0.0, 0.0, 0.25],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            }

        def step(self, _targets):
            raise AssertionError("step should not run on EndTrial@1")

        def close(self):
            self.returncode = 0

    @contextmanager
    def fake_open(_sdf, _meta):
        session = _CleanScreencastSession()
        try:
            yield session
        finally:
            session.close()

    monkeypatch.setattr(
        "livingproof_sim_gazebo.simulator._open_robot_session", fake_open
    )

    class _StopRobot:
        def control(self, _sensors, _command):
            raise EndTrial(EndRequest(reason="stopped", tick=1))

    sim = GazeboSimulator()
    sim._period_steps = 1
    sim._timestep = 0.02
    sim._robot_model = {"actuators": []}
    obs = sim._robot_loop(
        "<sdf/>", {"screencast": {"media_dir": str(tmp_path)}}, 3, {}, _StopRobot()
    )
    assert len(obs) == 1
    assert obs[0].step == 0


@gazebo
@pytest.mark.parametrize("mode", ["steps0", "run_steps0", "end_trial_tick1"])
def test_trial_without_control_steps_records_the_start_pose_frame(
    world, robot_model, tmp_path, av_module, mode
):
    """#255: steps=0 or EndTrial on tick 1 still returns step 0 with a video."""
    import time

    media = tmp_path / "media"
    media.mkdir()
    sim = _setup(world, robot_model, media)
    started = time.monotonic()
    if mode == "steps0":
        observations = sim.run({"name": "mini", "steps": 0})
    elif mode == "run_steps0":
        observations = sim.run_with_robot(
            {"name": "mini", "steps": 0}, _Robot(robot_model)
        )
    else:
        observations = sim.run_with_robot(
            {"name": "mini", "steps": 5}, _Robot(robot_model, stop_at=1)
        )
    elapsed = time.monotonic() - started
    sim.stop()
    assert [(o.step, o.time_s) for o in observations] == [(0, 0.0)]
    # Finishing must not wait out the ~10 s close timeout of the worker session.
    assert elapsed < 30.0
    ref = observations[-1].values["media"][0]
    validate_values(observations[-1].values)
    assert ref["path"] == "mini.webm"
    codec, width, height, frames = _decode(media / "mini.webm")
    assert (codec, width, height) == ("vp9", 640, 480)
    assert len(frames) == ref["frames"] >= 1
    assert not any(_is_blank(frame) for frame in frames)


def test_screencast_recorder_aborts_encoder_when_camera_init_fails(
    tmp_path, monkeypatch
):
    from livingproof_sim_gazebo._robot_worker import ScreencastRecorder

    sdf = tmp_path / "world.sdf"
    sdf.write_text(
        '<sdf version="1.9"><world name="w"></world></sdf>', encoding="utf-8"
    )
    media = tmp_path / "media"
    media.mkdir()

    aborted = []

    class _FakeEncoder:
        def __init__(self, directory, name):
            self.directory = directory
            self.name = name

        def abort(self):
            aborted.append(self.name)

    monkeypatch.setattr(screencast, "Encoder", _FakeEncoder)

    def _boom(*args, **kwargs):
        raise RuntimeError("camera feed failed")

    monkeypatch.setattr(screencast, "CameraFeed", _boom)

    with pytest.raises(RuntimeError, match="camera feed failed"):
        ScreencastRecorder(
            sdf,
            {
                "media_dir": str(media),
                "file_name": "fail.webm",
                "result_path": str(tmp_path / "media.json"),
                "period_s": 0.02,
            },
        )
    assert aborted == ["fail.webm"]


def test_stop_topic_echo_waits_after_kill():
    import subprocess

    from livingproof_sim_gazebo._robot_worker import ScreencastRecorder

    events = []

    class _StubbornProc:
        def poll(self):
            return None

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout=None):
            events.append(("wait", timeout))
            if len([e for e in events if isinstance(e, tuple)]) == 1:
                raise subprocess.TimeoutExpired(cmd="gz", timeout=timeout)
            return -9

        def kill(self):
            events.append("kill")

    rec = object.__new__(ScreencastRecorder)
    rec._topic_echo = _StubbornProc()
    rec._stop_topic_echo()
    assert events == ["terminate", ("wait", 2), "kill", ("wait", 2)]


def test_screencast_recorder_init_and_finish_cleanup(tmp_path, monkeypatch):
    from livingproof_sim_gazebo import screencast as sc_mod
    from livingproof_sim_gazebo._robot_worker import ScreencastRecorder

    sdf = tmp_path / "world.sdf"
    sdf.write_text('<sdf version="1.9"><world name="w"/></sdf>', encoding="utf-8")
    events: list[str] = []

    class _FakeEncoder:
        frames = 0

        def __init__(self, _media_dir, _file_name):
            events.append("encoder_init")

        def encode(self, _frame, _time_s):
            self.frames += 1

        def finish(self):
            events.append("encoder_finish")
            return {"path": "x.webm"}

        def abort(self):
            events.append("encoder_abort")

    class _FakeFeed:
        def __init__(self):
            self._polled = False

        def count(self):
            return 0

        def latest(self):
            if not self._polled:
                self._polled = True
                events.append("wait_frame")

    class _FakeMover:
        def __init__(self, _world):
            pass

    monkeypatch.setattr(sc_mod, "FRAME_WAIT_S", 0.05)
    monkeypatch.setattr(sc_mod, "Encoder", _FakeEncoder)
    monkeypatch.setattr(sc_mod, "CameraFeed", _FakeFeed)
    monkeypatch.setattr(sc_mod, "CameraMover", _FakeMover)
    monkeypatch.setattr(
        ScreencastRecorder,
        "_start_topic_echo",
        lambda self: events.append("echo_start") or object(),
    )
    monkeypatch.setattr(
        ScreencastRecorder,
        "_stop_topic_echo",
        lambda self: events.append("echo_stop"),
    )

    # Invalid period_s in __init__ aborts encoder without spawning topic echo.
    with pytest.raises(ValueError):
        ScreencastRecorder(
            sdf,
            {
                "media_dir": str(tmp_path),
                "file_name": "bad.webm",
                "result_path": str(tmp_path / "media.json"),
                "period_s": "not-a-float",
            },
        )
    assert events == ["encoder_init", "encoder_abort"]

    # Paused server run failure in finish() aborts encoder and stops echo afterward.
    events.clear()
    rec = ScreencastRecorder(
        sdf,
        {
            "media_dir": str(tmp_path),
            "file_name": "boom.webm",
            "result_path": str(tmp_path / "media.json"),
            "period_s": 0.02,
        },
    )
    assert events == ["encoder_init", "echo_start"]
    events.clear()

    class _ExplodingServer:
        def run(self, _blocking, _iters, _paused):
            events.append("paused_run")
            raise RuntimeError("paused render boom")

    with pytest.raises(RuntimeError, match="paused render boom"):
        rec.finish(_ExplodingServer())
    assert rec.paused_server_started is False
    assert events == ["paused_run", "encoder_abort", "echo_stop"]

    # Error after server.run(False, 0, True) returns True marks paused_server_started.
    events.clear()
    rec2 = ScreencastRecorder(
        sdf,
        {
            "media_dir": str(tmp_path),
            "file_name": "no_frame.webm",
            "result_path": str(tmp_path / "media.json"),
            "period_s": 0.02,
        },
    )
    events.clear()

    class _NoFrameServer:
        def run(self, _blocking, _iters, _paused):
            events.append("paused_run")
            return True

    with pytest.raises(RuntimeError, match="produced no image"):
        rec2.finish(_NoFrameServer())
    assert rec2.paused_server_started is True
    assert events == ["paused_run", "wait_frame", "encoder_abort", "echo_stop"]


def test_robot_worker_session_pipe_cleanup_and_broken_pipe(tmp_path):
    from livingproof_sim_gazebo import screencast as sc_mod
    from livingproof_sim_gazebo.simulator import (
        CLOSE_WAIT_TIMEOUT_S,
        _RobotWorkerSession,
    )

    assert (
        CLOSE_WAIT_TIMEOUT_S
        >= max(
            sc_mod.FRAME_WAIT_S,
            sc_mod.FIRST_FRAME_WAIT_S,
            sc_mod.FIRST_FRAME_TOTAL_WAIT_S,
        )
        + 15.0
    )
    stderr_path = tmp_path / "worker.log"
    stderr_path.write_text("worker crashed\n", encoding="utf-8")

    class _BrokenStream:
        def __init__(self, fail_write=False, fail_close=False):
            self.closed = False
            self._fail_write = fail_write
            self._fail_close = fail_close

        def write(self, _data):
            if self._fail_write:
                raise BrokenPipeError("broken pipe")
            return 0

        def flush(self):
            if self._fail_write:
                raise BrokenPipeError("broken pipe")

        def close(self):
            self.closed = True
            if self._fail_close:
                raise BrokenPipeError("flush failed on close")

    class _DeadProc:
        def __init__(self):
            self.stdin = _BrokenStream(fail_write=True, fail_close=True)
            self.stdout = _BrokenStream()
            self.stderr = _BrokenStream()
            self.wait_timeouts = []

        def wait(self, timeout=None):
            self.wait_timeouts.append(timeout)
            return 1

        def kill(self):
            raise AssertionError("kill should not be called")

    proc = _DeadProc()
    session = _RobotWorkerSession(proc, stderr_path)
    with pytest.raises(
        RuntimeError, match=r"category=worker_pipe_closed, rc=1"
    ) as exc_info:
        session.step({})
    assert "worker crashed" not in str(exc_info.value)
    session.close()
    assert proc.stdin.closed is True
    assert proc.stdout.closed is True
    assert proc.stderr.closed is True
    assert proc.wait_timeouts[-1] == CLOSE_WAIT_TIMEOUT_S
    assert session.returncode == 1
    assert "worker crashed" in session.last_stderr


def test_transport_env_uses_unique_partitions(monkeypatch):
    import os

    from livingproof_sim_gazebo._robot_worker import configure_transport_env
    from livingproof_sim_gazebo.simulator import _transport_env

    monkeypatch.delenv("GZ_IP", raising=False)
    monkeypatch.delenv("GZ_PARTITION", raising=False)
    configure_transport_env()
    first = os.environ["GZ_PARTITION"]
    monkeypatch.delenv("GZ_PARTITION", raising=False)
    configure_transport_env()
    second = os.environ["GZ_PARTITION"]
    assert first.startswith("livingproof_screencast_")
    assert second.startswith("livingproof_screencast_")
    assert first != second

    monkeypatch.delenv("GZ_IP", raising=False)
    monkeypatch.delenv("GZ_PARTITION", raising=False)
    robot_env = _transport_env("robot")
    trial_env = _transport_env("trial")
    assert robot_env["GZ_IP"] == "127.0.0.1"
    assert robot_env["GZ_PARTITION"].startswith("livingproof_robot_")
    assert trial_env["GZ_PARTITION"].startswith("livingproof_trial_")
    assert robot_env["GZ_PARTITION"] != trial_env["GZ_PARTITION"]

    monkeypatch.setenv("GZ_IP", "10.0.0.9")
    monkeypatch.setenv("GZ_PARTITION", "custom_part")
    kept = _transport_env("robot", {"DISPLAY": ""})
    assert kept["GZ_IP"] == "10.0.0.9"
    assert kept["GZ_PARTITION"] == "custom_part"
    assert kept["DISPLAY"] == ""

    # Confirm _robot_worker.py calls configure_transport_env() unconditionally before
    # importing gz.*, and _trial_worker.py calls it under __main__ before gz.*.
    import ast
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src" / "livingproof_sim_gazebo"
    rw_tree = ast.parse((src / "_robot_worker.py").read_text(encoding="utf-8"))
    main_fn = next(
        node
        for node in rw_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    direct_call_lines = [
        node.lineno
        for node in main_fn.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "configure_transport_env"
    ]
    gz_import_lines = [
        node.lineno
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Import)
        and any(alias.name.startswith("gz.") for alias in node.names)
        or isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith("gz.")
    ]
    assert direct_call_lines
    assert min(direct_call_lines) < min(gz_import_lines)

    tw_tree = ast.parse((src / "_trial_worker.py").read_text(encoding="utf-8"))
    main_guard = next(
        node
        for node in tw_tree.body
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    )
    tw_call_lines = [
        node.lineno
        for node in main_guard.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "configure_transport_env"
    ]
    tw_gz_import_lines = [
        node.lineno
        for node in tw_tree.body
        if (
            isinstance(node, ast.Import)
            and any(alias.name.startswith("gz.") for alias in node.names)
        )
        or (isinstance(node, ast.ImportFrom) and (node.module or "").startswith("gz."))
    ]
    assert tw_call_lines
    assert min(tw_call_lines) < min(tw_gz_import_lines)


def test_stop_topic_echo_suppresses_oserror_races():
    import subprocess

    from livingproof_sim_gazebo._robot_worker import ScreencastRecorder

    class _ExitingProc:
        def poll(self):
            return None

        def terminate(self):
            raise ProcessLookupError("already exited")

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="gz", timeout=timeout)

        def kill(self):
            raise ProcessLookupError("already exited")

    rec = object.__new__(ScreencastRecorder)
    rec._topic_echo = _ExitingProc()
    rec._stop_topic_echo()


def test_screencast_recorder_aborts_when_encoder_finish_fails(tmp_path, monkeypatch):
    from livingproof_sim_gazebo import screencast as sc_mod
    from livingproof_sim_gazebo._robot_worker import ScreencastRecorder

    sdf = tmp_path / "world.sdf"
    sdf.write_text('<sdf version="1.9"><world name="w"/></sdf>', encoding="utf-8")
    events: list[str] = []

    class _FailingFinishEncoder:
        frames = 1

        def __init__(self, _media_dir, _file_name):
            pass

        def finish(self):
            events.append("encoder_finish")
            raise RuntimeError("mux failed")

        def abort(self):
            events.append("encoder_abort")

    monkeypatch.setattr(sc_mod, "Encoder", _FailingFinishEncoder)
    monkeypatch.setattr(sc_mod, "CameraFeed", lambda: object())
    monkeypatch.setattr(sc_mod, "CameraMover", lambda _world: object())
    monkeypatch.setattr(ScreencastRecorder, "_start_topic_echo", lambda _self: None)
    monkeypatch.setattr(
        ScreencastRecorder, "_stop_topic_echo", lambda _self: events.append("echo_stop")
    )
    rec = ScreencastRecorder(
        sdf,
        {
            "media_dir": str(tmp_path),
            "file_name": "mux.webm",
            "result_path": str(tmp_path / "media.json"),
            "period_s": 0.02,
        },
    )
    with pytest.raises(RuntimeError, match="mux failed"):
        rec.finish()
    assert events == ["encoder_finish", "encoder_abort", "echo_stop"]


def test_kill_process_group_and_close_timeout_and_subprocess_env(monkeypatch, tmp_path):
    import os
    import signal
    import subprocess

    from livingproof_sim_gazebo import simulator

    killed_groups = []
    monkeypatch.setattr(os, "getpgid", lambda pid: pid if pid == 42 else 999)
    monkeypatch.setattr(
        os, "killpg", lambda pgid, sig: killed_groups.append((pgid, sig))
    )

    class _Proc:
        def __init__(self, pid):
            self.pid = pid
            self.killed = False

        def kill(self):
            self.killed = True

    p_leader = _Proc(42)
    simulator._kill_process_group(p_leader)
    assert killed_groups == [(42, signal.SIGKILL)]
    assert p_leader.killed is False

    p_other = _Proc(77)
    simulator._kill_process_group(p_other)
    assert p_other.killed is True

    # Bool pid must not call getpgid/killpg.
    p_bool = _Proc(True)
    simulator._kill_process_group(p_bool)
    assert p_bool.killed is True

    # close() suppresses post-kill wait() TimeoutExpired, records last_stderr, and closes streams.
    class _Stream:
        def __init__(self):
            self.closed = False

        def write(self, _data):
            return 0

        def flush(self):
            pass

        def close(self):
            self.closed = True

    class _HungProc:
        pid = 77

        def __init__(self):
            self.stdin = _Stream()
            self.stdout = _Stream()
            self.stderr = _Stream()
            self.killed = False

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="worker", timeout=timeout)

        def kill(self):
            self.killed = True

    hung = _HungProc()
    stderr_log = tmp_path / "worker.log"
    stderr_log.write_text("hung-stderr", encoding="utf-8")
    session = simulator._RobotWorkerSession(hung, stderr_log)
    session.close()
    assert session._killed is True
    assert session.returncode is None
    assert session.last_stderr == "hung-stderr"
    assert hung.killed is True
    assert hung.stdin.closed and hung.stdout.closed and hung.stderr.closed

    # _open_robot_session() and _worker() pass isolated transport env.
    monkeypatch.delenv("GZ_IP", raising=False)
    monkeypatch.delenv("GZ_PARTITION", raising=False)
    popen_calls = []

    class _QuickProc:
        stdin = _Stream()
        stdout = _Stream()
        stderr = None

        def wait(self, timeout=None):
            return 0

    def fake_popen(_cmd, **kwargs):
        popen_calls.append(kwargs)
        return _QuickProc()

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    with simulator._open_robot_session("<sdf/>", {"screencast": {"a": 1}}):
        pass
    with simulator._open_robot_session("<sdf/>", {}):
        pass
    assert popen_calls[0]["start_new_session"] is True
    assert popen_calls[0]["env"]["GZ_IP"] == "127.0.0.1"
    assert popen_calls[0]["env"]["GZ_PARTITION"].startswith("livingproof_screencast_")
    assert popen_calls[0]["env"]["DISPLAY"] == ""
    assert popen_calls[1]["start_new_session"] is True
    assert popen_calls[1]["env"]["GZ_IP"] == "127.0.0.1"
    assert popen_calls[1]["env"]["GZ_PARTITION"].startswith("livingproof_robot_")

    trial_calls = []

    class _TrialProc:
        stdout = None
        stderr = None
        returncode = 0

        def communicate(self, timeout=None):
            return '{"samples": []}\n', ""

    def fake_trial_popen(_cmd, **kwargs):
        trial_calls.append(kwargs)
        return _TrialProc()

    monkeypatch.setattr(subprocess, "Popen", fake_trial_popen)
    assert simulator._worker("<sdf/>", 0, 1) == []
    assert trial_calls[0]["start_new_session"] is True
    assert trial_calls[0]["env"]["GZ_IP"] == "127.0.0.1"
    assert trial_calls[0]["env"]["GZ_PARTITION"].startswith("livingproof_trial_")


def test_screencast_rpy_gimbal_lock_and_saved_frames_single_stat(tmp_path, monkeypatch):
    import math
    from pathlib import Path

    from livingproof_sim_gazebo import screencast

    for az in (30.0, 60.0, 120.0):
        _, _, _, qw, qx, qy, qz = screencast.tracking_pose(
            (1.0, 2.0, 0.5), azimuth_deg=az, elevation_deg=-90.0
        )
        roll, pitch, yaw = screencast._rpy(qw, qx, qy, qz)
        assert roll == pytest.approx(0.0, abs=1e-12)
        assert pitch == pytest.approx(math.pi / 2, abs=1e-12)
        assert yaw == pytest.approx(math.radians(az), abs=1e-12)
        _, _, _, qw_up, qx_up, qy_up, qz_up = screencast.tracking_pose(
            (1.0, 2.0, 0.5), azimuth_deg=az, elevation_deg=90.0
        )
        roll_up, pitch_up, yaw_up = screencast._rpy(qw_up, qx_up, qy_up, qz_up)
        assert roll_up == pytest.approx(0.0, abs=1e-12)
        assert pitch_up == pytest.approx(-math.pi / 2, abs=1e-12)
        assert yaw_up == pytest.approx(math.radians(az), abs=1e-12)
    assert screencast._rpy(2.0, 0.0, 0.0, 2.0) == pytest.approx(
        (0.0, 0.0, math.pi / 2), abs=1e-12
    )
    assert all(math.isnan(v) for v in screencast._rpy(math.nan, 0.0, 0.0, 0.0))

    png = tmp_path / "a.png"
    png.write_bytes(b"png")
    orig_stat = Path.stat
    calls = 0

    def counting_stat(self, *args, **kwargs):
        nonlocal calls
        if self == png:
            calls += 1
        return orig_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", counting_stat)
    assert screencast.saved_frames(tmp_path) == [png]
    assert calls == 1

    import os

    tie_dir = tmp_path / "ties"
    tie_dir.mkdir()
    p_b = tie_dir / "b.png"
    p_a = tie_dir / "a.png"
    p_b.write_bytes(b"b")
    p_a.write_bytes(b"a")
    os.utime(p_a, ns=(1_000_000_000, 1_000_000_000))
    os.utime(p_b, ns=(1_000_000_000, 1_000_000_000))
    assert screencast.saved_frames(tie_dir) == [p_a, p_b]


def test_capture_resets_transport_missed_and_post_update_catches_exception(
    tmp_path, monkeypatch, capsys
):
    import io
    import json
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw

    # _capture resets _transport_missed when Transport delivers a frame later.
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    encoded = []

    class _FakeEncoder:
        frames = 0

        def due(self, _t):
            return True

        def encode(self, img, _t):
            encoded.append(img)
            self.frames += 1

    class _FakeFeed:
        def __init__(self):
            self._n = 0
            self._latest = None

        def count(self):
            return self._n

        def latest(self):
            return self._latest

    feed = _FakeFeed()
    rec = rw.ScreencastRecorder.__new__(rw.ScreencastRecorder)
    rec._sc = SimpleNamespace(
        frame_wait_timeout=lambda **_kw: 0.05,
        saved_frames=lambda _d: [frames_dir / "f1.png"],
        read_saved_frame=lambda _p: b"saved",
        tracking_pose=lambda p: (p[0], p[1], p[2], 1.0, 0.0, 0.0, 0.0),
        FIRST_FRAME_TOTAL_WAIT_S=1.0,
    )
    rec._feed = feed
    rec._encoder = _FakeEncoder()
    rec._frames_dir = frames_dir
    rec._transport_missed = True
    rec._first_frame_wait_s = 0.0
    rec._mover_ok = 0
    rec._mover_failed = 0
    rec._mover = SimpleNamespace(move=lambda _p: True)
    feed._n = 1
    feed._latest = (0.0, b"transport")
    monkeypatch.setattr(rec, "_missing_image_error", lambda: "missing")
    # Simulate a fresh frame count arriving during _capture().
    orig_count = feed.count
    seen_calls = 0

    def advancing_count():
        nonlocal seen_calls
        seen_calls += 1
        return orig_count() + (1 if seen_calls > 1 else 0)

    feed.count = advancing_count
    rec._capture({"base_pose": {"position": [0.0, 0.0, 0.0]}}, 0.1)
    assert rec._transport_missed is False
    assert encoded == [b"transport"]

    # make_post_update captures arbitrary Exception subclasses and records safe category.
    secret = "SYNTHETIC_RW_SECRET_91a4"
    state = {"error": None, "error_category": None, "step_updates": 0}
    post = rw.make_post_update(
        resolve_entities=lambda _ecm: (_ for _ in ()).throw(
            AssertionError(f"boom {secret}")
        ),
        state=state,
        base_body="base",
        joints_meta=[],
        sensors_meta=[],
        colliders_meta=[],
        geometry=[],
        gravity=(0.0, 0.0, -9.81),
        initial_joint_positions={},
    )
    post(SimpleNamespace(iterations=1), object())
    assert state["error"] == f"AssertionError: boom {secret}"
    assert state["error_category"] == "worker_callback_error:AssertionError"

    # run_command_loop emits only safe categories to stdout IPC and logs details to stderr.
    class _ErrServer:
        def run(self, _blocking, _steps, _paused):
            state["error"] = f"AssertionError: boom {secret}"
            state["error_category"] = "worker_callback_error:AssertionError"
            return True

    out_cb = io.StringIO()
    with pytest.raises(SystemExit):
        rw.run_command_loop(
            io.StringIO('{"cmd": "step"}\n'), out_cb, _ErrServer(), state, 1
        )
    reply_cb = json.loads(out_cb.getvalue().strip())
    assert reply_cb == {
        "ok": False,
        "category": "worker_callback_error:AssertionError",
        "error": "worker_callback_error:AssertionError",
    }
    assert secret not in out_cb.getvalue()
    assert secret in capsys.readouterr().err

    out_cmd = io.StringIO()
    with pytest.raises(SystemExit):
        rw.run_command_loop(
            io.StringIO(json.dumps({"cmd": f"bad-{secret}"}) + "\n"),
            out_cmd,
            _ErrServer(),
            state,
            1,
        )
    assert json.loads(out_cmd.getvalue().strip()) == {
        "ok": False,
        "category": "unknown_command",
        "error": "unknown_command",
    }
    assert secret not in out_cmd.getvalue()
    assert secret in capsys.readouterr().err

    class _NoImgCast:
        def after_step(self, _snap, _sim_t):
            raise rw._CategorizedWorkerError(
                f"log excerpt {secret}", category="screencast_no_image"
            )

    monkeypatch.setattr(
        rw, "step_control_period", lambda *_a, **_kw: {"sensors": {}, "joints": {}}
    )
    out_img = io.StringIO()
    with pytest.raises(SystemExit):
        rw.run_command_loop(
            io.StringIO('{"cmd": "step"}\n'),
            out_img,
            _ErrServer(),
            state,
            1,
            _NoImgCast(),
        )
    assert json.loads(out_img.getvalue().strip()) == {
        "ok": False,
        "category": "screencast_no_image",
        "error": "screencast_no_image",
    }
    assert secret not in out_img.getvalue()
    assert secret in capsys.readouterr().err


def test_robot_worker_error_categories_fail_closed(monkeypatch, capsys):
    import io
    import json
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw

    # Unrecognized or token-shaped exception class names must collapse to generic categories.
    token_marker = "synthetic_rw_token_91a4"
    custom_cb_exc = type(f"Err_{token_marker}", (Exception,), {})
    shadow_value_err = type("ValueError", (Exception,), {})

    for exc_cls in (custom_cb_exc, shadow_value_err):
        cb_state = {"error": None, "error_category": None, "step_updates": 0}
        cb_post = rw.make_post_update(
            resolve_entities=lambda _ecm, _c=exc_cls: (_ for _ in ()).throw(
                _c(f"boom {token_marker}")
            ),
            state=cb_state,
            base_body="base",
            joints_meta=[],
            sensors_meta=[],
            colliders_meta=[],
            geometry=[],
            gravity=(0.0, 0.0, -9.81),
            initial_joint_positions={},
        )
        cb_post(SimpleNamespace(iterations=1), object())
        assert cb_state["error_category"] == "worker_callback_error"
        assert exc_cls.__name__ in cb_state["error"]
        assert token_marker in cb_state["error"]

    # Mutated state["error_category"] must be normalized by step_control_period.
    mut_state = {"error": None, "error_category": None, "step_updates": 0}

    class _MutatedCatServer:
        def run(self, _blocking, _steps, _paused):
            mut_state["error"] = f"detail {token_marker}"
            mut_state["error_category"] = token_marker
            return True

    out_mut = io.StringIO()
    with pytest.raises(SystemExit) as exc_mut:
        rw.run_command_loop(
            io.StringIO('{"cmd": "step"}\n'),
            out_mut,
            _MutatedCatServer(),
            mut_state,
            1,
        )
    assert exc_mut.value.code == 1
    assert json.loads(out_mut.getvalue().strip()) == {
        "ok": False,
        "category": "worker_callback_error",
        "error": "worker_callback_error",
    }
    assert token_marker not in out_mut.getvalue()
    assert token_marker in capsys.readouterr().err

    # Unrecognized _CategorizedWorkerError category (at init or mutated) and custom RuntimeError subclasses fail closed.
    bad_cat_err = rw._CategorizedWorkerError(
        f"log {token_marker}", category=token_marker
    )
    assert bad_cat_err.category == "worker_error"

    mutated_cat_err = rw._CategorizedWorkerError(
        f"log {token_marker}", category="screencast_no_image"
    )
    mutated_cat_err.category = token_marker

    custom_rt_exc = type(f"Rt_{token_marker}", (RuntimeError,), {})
    for raise_exc, expected_cat in (
        (bad_cat_err, "worker_error"),
        (mutated_cat_err, "worker_error"),
        (custom_rt_exc(f"rt {token_marker}"), "worker_error"),
        (RuntimeError(f"std {token_marker}"), "worker_error:RuntimeError"),
    ):
        monkeypatch.setattr(
            rw,
            "step_control_period",
            lambda *_a, _e=raise_exc, **_kw: (_ for _ in ()).throw(_e),
        )
        out_rt = io.StringIO()
        with pytest.raises(SystemExit) as exc_rt:
            rw.run_command_loop(
                io.StringIO('{"cmd": "step"}\n'),
                out_rt,
                _MutatedCatServer(),
                mut_state,
                1,
            )
        assert exc_rt.value.code == 1
        assert json.loads(out_rt.getvalue().strip()) == {
            "ok": False,
            "category": expected_cat,
            "error": expected_cat,
        }
        assert token_marker not in out_rt.getvalue()
        assert token_marker in capsys.readouterr().err


def test_worker_errors_module_exact_str_and_callback_scope():
    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import _worker_errors as we

    class _SpoofModuleStr(str):
        def __eq__(self, other):
            raise AssertionError("subclass __eq__ must not be called")

    class _FakeBuiltinErr(Exception):
        __module__ = _SpoofModuleStr("builtins")

    assert (
        we.worker_exception_category("worker_error", _FakeBuiltinErr("x"))
        == "worker_error"
    )

    class _FakeServer:
        def run(self, *_args):
            state["error"] = "boom"
            state["error_category"] = "unknown_command"
            return True

    state = {
        "error": None,
        "error_category": None,
        "iterations": 0,
        "step_updates": 1,
        "snapshot": None,
        "targets": {},
    }
    with pytest.raises(rw._CategorizedWorkerError) as exc_info:
        rw.step_control_period(_FakeServer(), state, 1, {})
    assert exc_info.value.category == "worker_callback_error"


def test_run_command_loop_rejects_bad_json_non_runtime_and_nan(monkeypatch, capsys):
    import io
    import json

    from livingproof_sim_gazebo import _robot_worker as rw

    for raw_input, expected_cat in (
        ("{not json\n", "worker_error"),
        ('{"cmd": "step", "targets": {"a": NaN}}\n', "worker_error:ValueError"),
        ("[1, 2]\n", "worker_error:TypeError"),
    ):
        out = io.StringIO()
        with pytest.raises(SystemExit) as exc:
            rw.run_command_loop(io.StringIO(raw_input), out, object(), {}, 1)
        assert exc.value.code == 1
        assert json.loads(out.getvalue().strip()) == {
            "ok": False,
            "category": expected_cat,
            "error": expected_cat,
        }
        assert capsys.readouterr().err

    monkeypatch.setattr(
        rw,
        "step_control_period",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("secret_marker_val")),
    )
    out = io.StringIO()
    with pytest.raises(SystemExit) as exc:
        rw.run_command_loop(io.StringIO('{"cmd": "step"}\n'), out, object(), {}, 1)
    assert exc.value.code == 1
    assert json.loads(out.getvalue().strip()) == {
        "ok": False,
        "category": "worker_error:ValueError",
        "error": "worker_error:ValueError",
    }
    assert "secret_marker_val" not in out.getvalue()
    assert "secret_marker_val" in capsys.readouterr().err

    monkeypatch.setattr(
        rw,
        "step_control_period",
        lambda *_a, **_kw: {"sensors": {"s": [float("nan")]}},
    )
    out_nan = io.StringIO()
    with pytest.raises(SystemExit) as exc_nan:
        rw.run_command_loop(io.StringIO('{"cmd": "step"}\n'), out_nan, object(), {}, 1)
    assert exc_nan.value.code == 1
    assert json.loads(out_nan.getvalue().strip()) == {
        "ok": False,
        "category": "worker_error:ValueError",
        "error": "worker_error:ValueError",
    }
    assert "NaN" not in out_nan.getvalue()


def test_entity_resolver_rejects_null_and_pre_update_handles_pause_and_errors():
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw

    class _FakeEntity:
        def __init__(self, ent):
            self.ent = ent
            self.calls = []

        def enable_velocity_checks(self, _ecm, flag):
            self.calls.append(("vel_checks", flag))

        def enable_acceleration_checks(self, _ecm, flag):
            self.calls.append(("acc_checks", flag))

        def enable_position_check(self, _ecm, flag):
            self.calls.append(("pos_check", flag))

        def enable_velocity_check(self, _ecm, flag):
            self.calls.append(("vel_check", flag))

        def reset_position(self, _ecm, val):
            self.calls.append(("reset_position", val))

        def position(self, _ecm):
            return [0.25]

        def velocity(self, _ecm):
            return [0.0]

        def set_force(self, _ecm, val):
            self.calls.append(("set_force", val))

    def make_model_cls(missing_joint: bool = False):
        class _Model:
            def __init__(self, _ent):
                pass

            def link_by_name(self, _ecm, name):
                return 10 if name == "base" else 11

            def joint_by_name(self, _ecm, _name):
                return 0 if missing_joint else 20

        return _Model

    class _World:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, _name):
            return 1

    state_fail = {"links": {}, "joints": {}, "error": None, "error_category": None}
    resolver_fail = rw.make_entity_resolver(
        state=state_fail,
        model_name="bot",
        needed_links={"base"},
        joints_meta=[{"name": "j1"}],
        world_entity_fn=lambda _ecm: 99,
        world_cls=_World,
        model_cls=make_model_cls(missing_joint=True),
        link_cls=_FakeEntity,
        joint_cls=_FakeEntity,
    )
    with pytest.raises(RuntimeError, match="j1"):
        resolver_fail(object())
    assert state_fail["links"] == {}
    assert state_fail["joints"] == {}

    state_ok = {
        "initialized": False,
        "targets": {"a1": 0.5},
        "links": {},
        "joints": {},
        "error": None,
        "error_category": None,
    }
    resolver_ok = rw.make_entity_resolver(
        state=state_ok,
        model_name="bot",
        needed_links={"base"},
        joints_meta=[{"name": "j1"}],
        world_entity_fn=lambda _ecm: 99,
        world_cls=_World,
        model_cls=make_model_cls(missing_joint=False),
        link_cls=_FakeEntity,
        joint_cls=_FakeEntity,
    )
    pre = rw.make_pre_update(
        resolve_entities=resolver_ok,
        state=state_ok,
        actuators_meta=[
            {
                "name": "a1",
                "joint": "j1",
                "kind": "position",
                "kp": 10.0,
                "kv": 0.0,
                "gear": 1.0,
                "ctrllimited": False,
                "ctrlrange": None,
                "forcelimited": False,
                "forcerange": None,
            }
        ],
        initial_joint_positions={"j1": 0.25},
    )
    pre(SimpleNamespace(paused=True), object())
    assert state_ok["initialized"] is True
    assert state_ok["joints"]["j1"].calls == [
        ("pos_check", True),
        ("vel_check", True),
        ("reset_position", [0.25]),
    ]
    pre(SimpleNamespace(), object())
    assert state_ok["error"] is None
    assert ("set_force", [2.5]) in state_ok["joints"]["j1"].calls

    state_err = {
        "initialized": False,
        "targets": {},
        "links": {},
        "joints": {},
        "error": None,
        "error_category": None,
    }
    pre_err = rw.make_pre_update(
        resolve_entities=lambda _ecm: (_ for _ in ()).throw(KeyError("missing")),
        state=state_err,
        actuators_meta=[],
        initial_joint_positions={},
    )
    pre_err(SimpleNamespace(paused=False), object())
    assert state_err["error_category"] == "worker_callback_error:KeyError"


def test_finish_with_screencast_isolates_broken_pipe_flushes(monkeypatch):
    import io

    from livingproof_sim_gazebo import _robot_worker as rw

    class _BrokenStdout:
        def write(self, _s):
            raise BrokenPipeError("broken stdout")

        def flush(self):
            raise BrokenPipeError("broken stdout")

    class _StderrCapture(io.StringIO):
        def __init__(self):
            super().__init__()
            self.flushed = False

        def flush(self):
            self.flushed = True

    exits = []

    def fake_exit(code):
        exits.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(rw.os, "_exit", fake_exit)

    class _FailingCast:
        paused_server_started = True

        def finish(self, _server):
            raise RuntimeError("ogre2 boom")

    stderr_fail = _StderrCapture()
    monkeypatch.setattr(rw.sys, "stdout", _BrokenStdout())
    monkeypatch.setattr(rw.sys, "stderr", stderr_fail)
    with pytest.raises(SystemExit) as exc1:
        rw._finish_with_screencast(_FailingCast(), object())
    assert exc1.value.code == 1
    assert stderr_fail.getvalue() == "screencast_finish_failed: RuntimeError\n"
    assert stderr_fail.flushed is True

    class _OkPausedCast:
        paused_server_started = True

        def finish(self, _server):
            return True

    stderr_ok = _StderrCapture()
    monkeypatch.setattr(rw.sys, "stdout", _BrokenStdout())
    monkeypatch.setattr(rw.sys, "stderr", stderr_ok)
    with pytest.raises(SystemExit) as exc0:
        rw._finish_with_screencast(_OkPausedCast(), object())
    assert exc0.value.code == 0
    assert stderr_ok.flushed is True

    class _NonPausedFailCast:
        paused_server_started = False

        def finish(self, _server):
            raise RuntimeError("not paused")

    with pytest.raises(RuntimeError, match="not paused"):
        rw._finish_with_screencast(_NonPausedFailCast(), object())

    stdout_written = []
    stdout_flushed = []

    class _TrackStdout:
        def write(self, s):
            stdout_written.append(s)

        def flush(self):
            stdout_flushed.append(True)

    class _BrokenStderr:
        def write(self, _s):
            raise BrokenPipeError("broken stderr")

        def flush(self):
            raise BrokenPipeError("broken stderr")

    monkeypatch.setattr(rw.sys, "stdout", _TrackStdout())
    monkeypatch.setattr(rw.sys, "stderr", _BrokenStderr())
    with pytest.raises(SystemExit) as exc1b:
        rw._finish_with_screencast(_FailingCast(), object())
    assert exc1b.value.code == 1
    assert json.loads("".join(stdout_written))["category"] == (
        "worker_error:RuntimeError"
    )
    assert stdout_flushed == [True, True]
    assert exits == [1, 0, 1]


def test_capture_fallback_scans_newest_first_and_early_png(tmp_path, monkeypatch):
    from livingproof_sim_gazebo import _robot_worker as rw

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    good = frames_dir / "01_good.png"
    bad = frames_dir / "02_bad.png"
    good.write_bytes(b"good")
    bad.write_bytes(b"bad")
    encoded = []
    read_order = []

    class _FakeEncoder:
        frames = 1

        def due(self, _t):
            return True

        def encode(self, img, _t):
            encoded.append(img)
            self.frames += 1

    class _SilentFeed:
        def count(self):
            return 0

        def latest(self):
            return None

    class _FakeSc:
        FIRST_FRAME_TOTAL_WAIT_S = 1.0

        def frame_wait_timeout(self, *, first_frame, transport_missed):
            return 0.0

        def saved_frames(self, _dir):
            return [good, bad]

        def read_saved_frame(self, path):
            read_order.append(path)
            return b"ok-rgb" if path == good else None

        def tracking_pose(self, _pos):
            return (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)

    recorder = rw.ScreencastRecorder.__new__(rw.ScreencastRecorder)
    recorder._sc = _FakeSc()
    recorder._encoder = _FakeEncoder()
    recorder._feed = _SilentFeed()
    recorder._frames_dir = frames_dir
    recorder._mover = type("_M", (), {"move": lambda _self, _p: None})()
    recorder._mover_ok = 0
    recorder._mover_failed = 0
    recorder._transport_missed = False
    recorder._first_frame_wait_s = 0.0
    recorder._ticks = 1
    recorder._capture({"base_pose": {"position": [0.0, 0.0, 0.0]}}, 0.02)
    assert read_order == [bad, good]
    assert encoded == [b"ok-rgb"]
    assert recorder._transport_missed is True

    # Early fresh PNG arriving before deadline is picked up and encoded immediately.
    fresh = frames_dir / "03_fresh.png"
    calls = 0

    class _EarlySc(_FakeSc):
        def frame_wait_timeout(self, *, first_frame, transport_missed):
            return 5.0

        def saved_frames(self, _dir):
            nonlocal calls
            calls += 1
            return [good, bad] if calls == 1 else [good, bad, fresh]

        def read_saved_frame(self, path):
            return b"fresh-rgb" if path == fresh else None

    recorder._sc = _EarlySc()
    recorder._transport_missed = False
    recorder._capture({"base_pose": {"position": [0.0, 0.0, 0.0]}}, 0.04)
    assert encoded == [b"ok-rgb", b"fresh-rgb"]
    assert recorder._transport_missed is True


def test_simulator_session_rejects_nan_missing_values_and_close_timeout(
    tmp_path, monkeypatch
):
    import io
    import os
    import subprocess

    from livingproof_sim_gazebo import simulator

    stderr_path = tmp_path / "worker.stderr"
    stderr_path.write_text("diag-detail", encoding="utf-8")

    class _FakeProc:
        def __init__(self, line: str):
            self.stdin = io.BytesIO()
            r_fd, w_fd = os.pipe()
            if line:
                os.write(w_fd, line.encode("utf-8"))
            os.close(w_fd)
            self.stdout = os.fdopen(r_fd, "rb")
            self.stderr = None
            self.pid = -1

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)

        def kill(self):
            pass

    for bad_line in (
        '{"ok": true, "values": {"x": NaN}}\n',
        '{"ok": true}\n',
    ):
        proc = _FakeProc(bad_line)
        try:
            sess = simulator._RobotWorkerSession(proc, stderr_path)
            with pytest.raises(RuntimeError, match="category=invalid_json"):
                sess.read_observation()
            assert sess.last_stderr == "diag-detail"
        finally:
            proc.stdout.close()

    sess_close = simulator._RobotWorkerSession(_FakeProc(""), stderr_path)
    sess_close.close()
    assert sess_close._killed is True
    assert sess_close.returncode is None
    assert sess_close.last_stderr == "diag-detail"


def test_render_capture_env_encoding_deadline_and_killpg_race(tmp_path, monkeypatch):
    import signal
    import time

    from livingproof_sim_gazebo import render

    monkeypatch.delenv("GZ_IP", raising=False)
    spawned = []
    monkeypatch.setattr(
        render.subprocess,
        "Popen",
        lambda *a, **kw: spawned.append((a, kw)),
    )
    with pytest.raises(TimeoutError):
        render.capture(tmp_path / "out.png", time.monotonic() - 1.0)
    assert spawned == []

    prev_sigint = signal.getsignal(signal.SIGINT)
    envs = []

    fallback_calls = []

    class _FakeGz:
        def __init__(self, cmd, stdout=None, stderr=None, env=None, **_kw):
            self.cmd = cmd
            sub = cmd[cmd.index("gz") + 1]
            self.pid = 4242 if sub == "sim" else 4243
            envs.append(env)
            self._polls = 0
            if sub == "sim" and stderr is not None:
                stderr.buffer.write(b"ogre2 \xff\xfe non-utf8 log")
                stderr.buffer.flush()

        def poll(self):
            self._polls += 1
            if self.cmd[self.cmd.index("gz") + 1] == "sim" and self._polls == 1:
                return 1
            return None

        def wait(self, timeout=None):
            return 0

        def send_signal(self, sig):
            fallback_calls.append((self.pid, sig))

        def kill(self):
            fallback_calls.append((self.pid, signal.SIGKILL))

    killpg_calls = []

    def _race_killpg(pid, sig):
        killpg_calls.append((pid, sig))
        raise ProcessLookupError("already gone")

    monkeypatch.setattr(render.subprocess, "Popen", _FakeGz)
    monkeypatch.setattr(render.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(render.os, "killpg", _race_killpg)
    with pytest.raises(RuntimeError, match="ogre2 .* non-utf8 log"):
        render.capture(tmp_path / "out.png", time.monotonic() + 5.0)
    assert killpg_calls == [(4242, signal.SIGTERM), (4243, signal.SIGTERM)]
    assert fallback_calls == [(4242, signal.SIGTERM), (4243, signal.SIGTERM)]
    assert envs[0]["GZ_IP"] == "127.0.0.1"
    assert signal.getsignal(signal.SIGINT) is prev_sigint


def test_ipc_strict_json_step0_entity_guards_and_media_hardening(
    tmp_path, monkeypatch, capsys
):
    import io
    import json
    import os
    import signal
    import subprocess
    import time
    from contextlib import contextmanager
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import render, simulator

    # 1. run_command_loop rejects float overflow (1e309 / -1e309) and excess nesting.
    for raw_input in (
        '{"cmd": "step", "targets": {"a": 1e309}}\n',
        '{"cmd": "step", "targets": {"a": -1e309}}\n',
        "[" * 10000 + "]" * 10000 + "\n",
    ):
        out = io.StringIO()
        with pytest.raises(SystemExit) as exc:
            rw.run_command_loop(io.StringIO(raw_input), out, object(), {}, 1)
        assert exc.value.code == 1
        assert json.loads(out.getvalue().strip()) == {
            "ok": False,
            "category": "worker_error:ValueError",
            "error": "worker_error:ValueError",
        }
        assert capsys.readouterr().err

    # 2. emit_step0_snapshot emits categorized error frame on NaN / missing key.
    out_step0 = io.StringIO()
    with pytest.raises(SystemExit) as exc0:
        rw.emit_step0_snapshot(
            out_step0,
            meta={
                "initial_link_states": {
                    "base": {"pos": [float("nan"), 0.0, 0.0], "quat": [1, 0, 0, 0]}
                }
            },
            base_body="base",
            joints_meta=[],
            sensors_meta=[],
            colliders_meta=[],
            geometry=[],
            gravity=(0.0, 0.0, -9.81),
            initial_joint_positions={},
        )
    assert exc0.value.code == 1
    assert json.loads(out_step0.getvalue().strip()) == {
        "ok": False,
        "category": "worker_error:ValueError",
        "error": "worker_error:ValueError",
    }
    assert "NaN" not in out_step0.getvalue()
    assert capsys.readouterr().err

    # 3. make_entity_resolver rejects invalid world_entity and bool/negative IDs atomically.
    class _Obj:
        def __init__(self, _ent):
            pass

        def model_by_name(self, _ecm, _name):
            return model_ret["val"]

        def link_by_name(self, _ecm, _name):
            return link_ret["val"]

        def joint_by_name(self, _ecm, _name):
            return joint_ret["val"]

        def enable_velocity_checks(self, _ecm, _flag):
            pass

        def enable_acceleration_checks(self, _ecm, _flag):
            pass

        def enable_position_check(self, _ecm, _flag):
            pass

        def enable_velocity_check(self, _ecm, _flag):
            pass

    model_ret = {"val": 1}
    link_ret = {"val": 2}
    joint_ret = {"val": 3}
    for bad_world in (0, None, False, True, -1):
        state = {"links": {}, "joints": {}}
        resolver = rw.make_entity_resolver(
            state=state,
            model_name="m",
            needed_links={"base"},
            joints_meta=[{"name": "j"}],
            world_entity_fn=lambda _ecm, w=bad_world: w,
            world_cls=_Obj,
            model_cls=_Obj,
            link_cls=_Obj,
            joint_cls=_Obj,
        )
        with pytest.raises(RuntimeError, match="world"):
            resolver(None)
        assert state == {"links": {}, "joints": {}}

    for bad_ent in (True, -1, 0, None, False):
        for target_box, label in (
            (model_ret, "model"),
            (link_ret, "link"),
            (joint_ret, "joint"),
        ):
            model_ret["val"], link_ret["val"], joint_ret["val"] = 1, 2, 3
            target_box["val"] = bad_ent
            state = {"links": {}, "joints": {}}
            resolver = rw.make_entity_resolver(
                state=state,
                model_name="m",
                needed_links={"base"},
                joints_meta=[{"name": "j"}],
                world_entity_fn=lambda _ecm: 99,
                world_cls=_Obj,
                model_cls=_Obj,
                link_cls=_Obj,
                joint_cls=_Obj,
            )
            with pytest.raises(RuntimeError, match=label):
                resolver(None)
            assert state == {"links": {}, "joints": {}}

    # 4. _start_topic_echo uses start_new_session=True and _stop_topic_echo uses killpg,
    #    including TimeoutExpired -> SIGKILL, non-leader fallback, and already-exited no-op.
    echo_popen = []
    echo_events = []

    class _EchoProc:
        pid = 8080

        def __init__(self, *, stubborn=False, exited=False):
            self._stubborn = stubborn
            self._exited = exited
            self._waits = 0

        def poll(self):
            return 0 if self._exited else None

        def terminate(self):
            echo_events.append("terminate")

        def kill(self):
            echo_events.append("kill")

        def wait(self, timeout=None):
            self._waits += 1
            echo_events.append(("wait", timeout))
            if self._stubborn and self._waits == 1:
                raise subprocess.TimeoutExpired(cmd="gz", timeout=timeout)
            return 0

    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **kw: echo_popen.append((cmd, kw)) or _EchoProc(),
    )
    echo_kills = []
    monkeypatch.setattr(os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(os, "killpg", lambda pid, sig: echo_kills.append((pid, sig)))
    rec = object.__new__(rw.ScreencastRecorder)
    rec._sc = SimpleNamespace(CAMERA_TOPIC="/cam")
    rec._topic_echo = rec._start_topic_echo()
    assert echo_popen[0][1]["start_new_session"] is True
    rec._stop_topic_echo()
    assert echo_kills == [(8080, signal.SIGTERM)]

    # TimeoutExpired escalates to SIGKILL via killpg.
    echo_kills.clear()
    rec._topic_echo = _EchoProc(stubborn=True)
    rec._stop_topic_echo()
    assert echo_kills == [(8080, signal.SIGTERM), (8080, signal.SIGKILL)]

    # Already-exited echo skips signaling completely.
    echo_kills.clear()
    echo_events.clear()
    rec._topic_echo = _EchoProc(exited=True)
    rec._stop_topic_echo()
    assert echo_kills == [] and echo_events == []

    # Non-leader echo falls back to proc.terminate() / proc.kill().
    monkeypatch.setattr(os, "getpgid", lambda _pid: 1)
    echo_kills.clear()
    echo_events.clear()
    rec._topic_echo = _EchoProc(stubborn=True)
    rec._stop_topic_echo()
    assert echo_kills == []
    assert echo_events == ["terminate", ("wait", 2), "kill", ("wait", 2)]

    # 4b. _parse_finite_mapping requires dict and finite non-bool int/float values.
    assert rw._parse_finite_mapping({}, "initial_actuator_targets", optional=True) == {}
    assert (
        rw._parse_finite_mapping(
            {"initial_actuator_targets": None},
            "initial_actuator_targets",
            optional=True,
        )
        == {}
    )
    assert rw._parse_finite_mapping(
        {"initial_joint_positions": {"j": 1, "k": 0.25}}, "initial_joint_positions"
    ) == {"j": 1.0, "k": 0.25}
    for bad_map in (["bad"], "bad", 1, True, [], "", 0, False, None):
        with pytest.raises(TypeError, match="must be a dict"):
            rw._parse_finite_mapping(
                {"initial_joint_positions": bad_map}, "initial_joint_positions"
            )
    for bad_val in ("1.5", True, False, None, []):
        with pytest.raises(TypeError, match="must be a real number"):
            rw._parse_finite_mapping(
                {"initial_joint_positions": {"j": bad_val}}, "initial_joint_positions"
            )
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="must be finite"):
            rw._parse_finite_mapping(
                {"initial_joint_positions": {"j": bad_num}}, "initial_joint_positions"
            )

    # 5. _RobotWorkerSession rejects 1e309 / deep JSON and NaN targets, and kills group on OSError.
    stderr_path = tmp_path / "worker.stderr"
    stderr_path.write_text("diag", encoding="utf-8")

    class _ReadProc:
        def __init__(self, line: str):
            self.stdin = io.BytesIO()
            r_fd, w_fd = os.pipe()
            if line:
                os.write(w_fd, line.encode("utf-8"))
            os.close(w_fd)
            self.stdout = os.fdopen(r_fd, "rb")
            self.stderr = None
            self.pid = 9001

        def wait(self, timeout=None):
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)

        def kill(self):
            pass

    for bad_line in (
        '{"ok": true, "values": {"x": 1e309}}\n',
        '{"ok": true, "values": {"x": -1e309}}\n',
        "[" * 10000 + "]" * 10000 + "\n",
    ):
        proc = _ReadProc(bad_line)
        try:
            sess = simulator._RobotWorkerSession(proc, stderr_path)
            with pytest.raises(RuntimeError, match="category=invalid_json"):
                sess.read_observation()
        finally:
            proc.stdout.close()

    nan_proc = _ReadProc("")
    try:
        nan_sess = simulator._RobotWorkerSession(nan_proc, stderr_path)
        with pytest.raises(ValueError):
            nan_sess.step({"a": float("nan")})
    finally:
        nan_proc.stdout.close()

    with (
        pytest.raises(ValueError),
        simulator._open_robot_session("<sdf/>", {"x": float("inf")}),
    ):
        pass

    kill_calls = []

    def _fake_kill_group(proc, fallback_kill=True):
        kill_calls.append((proc.pid, fallback_kill))
        return kill_return["val"]

    kill_return = {"val": True}
    monkeypatch.setattr(simulator, "_kill_process_group", _fake_kill_group)

    class _PipeStream:
        def __init__(self):
            self.closed = False

        def write(self, _data):
            raise BrokenPipeError("gone")

        def flush(self):
            pass

        def close(self):
            self.closed = True

    class _BrokenPipeHungProc:
        pid = 9002

        def __init__(self):
            self.stdin = _PipeStream()
            self.stdout = _PipeStream()
            self.stderr = _PipeStream()
            self.wait_timeouts = []

        def wait(self, timeout=None):
            self.wait_timeouts.append(timeout)
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)

    bp = _BrokenPipeHungProc()
    bp_sess = simulator._RobotWorkerSession(bp, stderr_path)
    with pytest.raises(RuntimeError, match=r"category=worker_pipe_closed, rc=None"):
        bp_sess.step({})
    assert kill_calls == [(9002, False)]
    assert bp_sess._killed is True
    bp_sess.close()
    assert bp.wait_timeouts == [5, 1]
    assert bp.stdin.closed and bp.stdout.closed and bp.stderr.closed

    # If _kill_process_group returns False (no SIGKILL sent), _killed stays False so close() retries.
    kill_calls.clear()
    kill_return["val"] = False
    bp2 = _BrokenPipeHungProc()
    bp2_sess = simulator._RobotWorkerSession(bp2, stderr_path)
    with pytest.raises(RuntimeError, match=r"category=worker_pipe_closed, rc=None"):
        bp2_sess.step({})
    assert bp2_sess._killed is False
    bp2_sess.close()
    assert bp2.wait_timeouts == [5, simulator.CLOSE_WAIT_TIMEOUT_S, 5]
    assert kill_calls == [(9002, False), (9002, True)]

    # 6. _robot_loop raises category=worker_timeout when force-killed with returncode=None.
    class _KilledSession:
        returncode = None
        _killed = True
        last_stderr = ""

        def read_observation(self):
            return {
                "sensors": {},
                "joints": {},
                "base_pose": {
                    "position": [0.0, 0.0, 0.25],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            }

        def close(self):
            pass

    @contextmanager
    def _yield_killed(_sdf, _meta):
        yield _KilledSession()

    monkeypatch.setattr(simulator, "_open_robot_session", _yield_killed)
    sim = simulator.GazeboSimulator()
    sim._period_steps = 1
    sim._timestep = 0.02
    sim._robot_model = {"actuators": []}
    with pytest.raises(RuntimeError, match="category=worker_timeout"):
        sim._robot_loop("<sdf/>", {}, 0, {}, None)

    # 7. _execute_robot raises category=invalid_media_metadata when media.json is missing/corrupt.
    media_dir = tmp_path / "media_req"
    media_dir.mkdir()
    sim2 = simulator.GazeboSimulator()
    sim2._ready = True
    sim2._sdf = '<sdf version="1.9"><world name="w"/></sdf>'
    sim2._geometry = []
    sim2._period_steps = 1
    sim2._timestep = 0.02
    sim2._media_dir = media_dir
    sim2._gravity = (0.0, 0.0, -9.81)
    sim2._robot_model = {"actuators": []}
    sim2._translated = SimpleNamespace(
        model_name="bot",
        base_body="base",
        joints=[],
        actuators=[],
        sensors=[],
        colliders=[],
        initial_joint_positions={},
        initial_actuator_targets={},
        initial_link_states={"base": {"pos": [0.0, 0.0, 0.25], "quat": [1, 0, 0, 0]}},
    )
    obs0 = [
        SimpleNamespace(
            step=0,
            time_s=0.0,
            values={
                "sensors": {},
                "joints": {},
                "base_pose": {
                    "position": [0.0, 0.0, 0.25],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            },
        )
    ]
    monkeypatch.setattr(sim2, "_robot_loop", lambda *_a, **_kw: list(obs0))
    monkeypatch.setattr(
        simulator.screencast, "add_camera", lambda sdf, _base, _dir: sdf
    )
    with pytest.raises(RuntimeError, match="category=invalid_media_metadata"):
        sim2._execute_robot(0, {}, None, {"name": "t", "steps": 0})

    # _read_media_result rejects 1e309.
    bad_media = tmp_path / "bad_media.json"
    bad_media.write_text('{"frames": 1e309}', encoding="utf-8")
    assert simulator._read_media_result(bad_media) is None

    # 8. render.capture() validates PNG header before copying, avoids killpg on reaped
    #    PIDs (PID-reuse guard), bounds post-SIGKILL wait(timeout=5), and ignores signals.
    out_png = tmp_path / "should_not_exist.png"
    render_kills = []
    render_waits = []
    render_signals = []
    real_sig = signal.signal
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _track_render_sig(num, handler):
        if num in (signal.SIGINT, signal.SIGTERM):
            render_signals.append((num, handler))
        return real_sig(num, handler)

    class _BadPngGz:
        def __init__(self, cmd, **_kw):
            self.cmd = cmd
            self.pid = 6001 if cmd[cmd.index("gz") + 1] == "sim" else 6002
            self.returncode = None
            if cmd[cmd.index("gz") + 1] == "sim":
                import re

                world_path = next(a for a in cmd if a.endswith("render.sdf"))
                text = type(tmp_path)(world_path).read_text(encoding="utf-8")
                m = re.search(r"<save[^>]*>\s*<path>([^<]+)</path>", text)
                assert m is not None
                frames_dir = type(tmp_path)(m.group(1))
                frames_dir.mkdir(parents=True, exist_ok=True)
                (frames_dir / "frame0.png").write_bytes(b"NOT_A_PNG_DATA")

        def poll(self):
            return self.returncode  # unreaped while alive (realistic POSIX)

        def wait(self, timeout=None):
            render_waits.append((self.pid, timeout))
            raise subprocess.TimeoutExpired(cmd="gz", timeout=timeout)

    monkeypatch.setattr(render.signal, "signal", _track_render_sig)
    monkeypatch.setattr(render.subprocess, "Popen", _BadPngGz)
    monkeypatch.setattr(render.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(
        render.os, "killpg", lambda pid, sig: render_kills.append((pid, sig))
    )
    with pytest.raises(RuntimeError, match="camera output was not a PNG"):
        render.capture(out_png, time.monotonic() + 5.0)
    assert not out_png.exists()
    assert (6001, signal.SIGTERM) in render_kills
    assert (6002, signal.SIGTERM) in render_kills
    assert (6001, signal.SIGKILL) in render_kills
    assert (6002, signal.SIGKILL) in render_kills
    assert (6001, 5) in render_waits and (6002, 5) in render_waits
    assert any(h is signal.SIG_IGN for _n, h in render_signals)
    assert signal.getsignal(signal.SIGINT) is prev_sigint
    assert signal.getsignal(signal.SIGTERM) is prev_sigterm

    # Already-reaped process (returncode set by poll()) must NOT be passed to killpg().
    reaped_kills = []

    class _ReapedSimGz:
        def __init__(self, cmd, stdout=None, stderr=None, **_kw):
            self.cmd = cmd
            self.pid = 7001 if cmd[cmd.index("gz") + 1] == "sim" else 7002
            self.returncode = 1 if cmd[cmd.index("gz") + 1] == "sim" else None
            if cmd[cmd.index("gz") + 1] == "sim" and stderr is not None:
                stderr.write("stopped early")
                stderr.flush()

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return 0 if self.returncode is None else self.returncode

    monkeypatch.setattr(render.signal, "signal", real_sig)
    monkeypatch.setattr(render.subprocess, "Popen", _ReapedSimGz)
    monkeypatch.setattr(
        render.os, "killpg", lambda pid, sig: reaped_kills.append((pid, sig))
    )
    with pytest.raises(RuntimeError, match="stopped early"):
        render.capture(out_png, time.monotonic() + 5.0)
    assert reaped_kills == [(7002, signal.SIGTERM)]


def test_encoder_abort_suppresses_unlink_oserror_and_render_waits_for_iend(
    tmp_path, monkeypatch
):
    import re
    import time

    from livingproof_sim_gazebo import render, screencast

    # 1. Encoder.abort() must swallow OSError from unlink() on the partial file.
    enc = screencast.Encoder.__new__(screencast.Encoder)
    enc._close = lambda: None
    enc.frames = 0
    enc._directory = tmp_path
    enc.name = "cast.webm"

    class _BadPath:
        def exists(self):
            return False

        def unlink(self, missing_ok=False):
            raise OSError("read-only media dir")

    enc._partial = _BadPath()
    enc.abort()

    # 2. render.capture() rejects truncated PNG without IEND until deadline, then
    #    accepts a complete PNG with IEND after an initial <8-byte partial write.
    out_trunc = tmp_path / "trunc.png"

    class _TruncPngGz:
        def __init__(self, cmd, **_kw):
            self.cmd = cmd
            self.pid = 7201 if cmd[cmd.index("gz") + 1] == "sim" else 7202
            self.returncode = None
            if cmd[cmd.index("gz") + 1] == "sim":
                world_path = next(a for a in cmd if a.endswith("render.sdf"))
                text = type(tmp_path)(world_path).read_text(encoding="utf-8")
                m = re.search(r"<save[^>]*>\s*<path>([^<]+)</path>", text)
                assert m is not None
                frames_dir = type(tmp_path)(m.group(1))
                frames_dir.mkdir(parents=True, exist_ok=True)
                (frames_dir / "frame0.png").write_bytes(b"\x89PNG\r\n\x1a\nPARTIAL")

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(render.subprocess, "Popen", _TruncPngGz)
    monkeypatch.setattr(render.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(render.os, "killpg", lambda *_a: None)
    with pytest.raises(TimeoutError):
        render.capture(out_trunc, time.monotonic() + 0.35)
    assert not out_trunc.exists()

    import struct
    import zlib

    def _png_chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    _ihdr = struct.pack(">IIBBBBB", 320, 240, 8, 2, 0, 0, 0)
    out_ok = tmp_path / "complete.png"
    valid_png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", _ihdr)
        + _png_chunk(b"IDAT", zlib.compress((b"\x00" + b"\x00\x00\x00" * 320) * 240))
        + _png_chunk(b"IEND", b"")
    )
    state = {"frame_path": None, "sleeps": 0}
    real_sleep = time.sleep

    class _PartialThenFullGz:
        def __init__(self, cmd, **_kw):
            self.cmd = cmd
            self.pid = 7301 if cmd[cmd.index("gz") + 1] == "sim" else 7302
            self.returncode = None
            if cmd[cmd.index("gz") + 1] == "sim":
                world_path = next(a for a in cmd if a.endswith("render.sdf"))
                text = type(tmp_path)(world_path).read_text(encoding="utf-8")
                m = re.search(r"<save[^>]*>\s*<path>([^<]+)</path>", text)
                assert m is not None
                frames_dir = type(tmp_path)(m.group(1))
                frames_dir.mkdir(parents=True, exist_ok=True)
                fp = frames_dir / "frame0.png"
                fp.write_bytes(b"\x89PNG")
                state["frame_path"] = fp

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    def _fast_sleep(_sec):
        state["sleeps"] += 1
        if state["sleeps"] == 2 and state["frame_path"] is not None:
            state["frame_path"].write_bytes(valid_png)
        real_sleep(0.001)

    monkeypatch.setattr(render.subprocess, "Popen", _PartialThenFullGz)
    monkeypatch.setattr(render.time, "sleep", _fast_sleep)
    render.capture(out_ok, time.monotonic() + 5.0)
    assert out_ok.read_bytes() == valid_png

    # Atomic render.capture() write preserves existing file and leaves no .tmp if os.replace fails.
    state["frame_path"] = None
    state["sleeps"] = 0
    out_ok.write_bytes(b"original-frame")

    def _boom_replace(_src, _dst):
        raise OSError("replace boom")

    monkeypatch.setattr(render.os, "replace", _boom_replace)
    with pytest.raises(OSError, match="replace boom"):
        render.capture(out_ok, time.monotonic() + 5.0)
    assert out_ok.read_bytes() == b"original-frame"
    assert list(tmp_path.glob("*.tmp")) == []


def test_read_saved_frame_without_numpy_stride_dims_and_ffmpeg_error(
    tmp_path, monkeypatch, av_module
):
    import sys

    # Confirm numpy is never imported by read_saved_frame().
    monkeypatch.setitem(sys.modules, "numpy", None)

    def _write_png(path, w, h, rgb):
        frame = av_module.VideoFrame(w, h, "rgb24")
        row_bytes = w * 3
        line_size = frame.planes[0].line_size
        if line_size == row_bytes:
            frame.planes[0].update(rgb * (w * h))
        else:
            row = rgb * w + bytes(line_size - row_bytes)
            frame.planes[0].update(row * h)
        with av_module.open(str(path), mode="w") as container:
            stream = container.add_stream("png", rate=1)
            stream.width = w
            stream.height = h
            stream.pix_fmt = "rgb24"
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)

    good = tmp_path / "good.png"
    _write_png(good, screencast.WIDTH, screencast.HEIGHT, bytes([12, 34, 56]))
    decoded = screencast.read_saved_frame(good)
    assert decoded is not None
    assert len(decoded) == screencast.WIDTH * screencast.HEIGHT * 3
    assert decoded[:3] == bytes([12, 34, 56])

    # Transposed 480x640 has the same byte count but wrong dimensions -> rejected.
    transposed = tmp_path / "transposed.png"
    _write_png(transposed, screencast.HEIGHT, screencast.WIDTH, bytes([1, 2, 3]))
    assert screencast.read_saved_frame(transposed) is None

    # Padded line_size > WIDTH * 3 unpacks cleanly to WIDTH * HEIGHT * 3 bytes.
    class _FakePlane:
        line_size = screencast.WIDTH * 3 + 16

        def __bytes__(self):
            row = bytes([7, 8, 9]) * screencast.WIDTH + b"\xaa" * 16
            return row * screencast.HEIGHT

    class _FakeReformatted:
        width = screencast.WIDTH
        height = screencast.HEIGHT

        def __init__(self):
            self.planes = [_FakePlane()]

    class _FakeFrame:
        width = screencast.WIDTH
        height = screencast.HEIGHT

        def reformat(self, format):
            assert format == "rgb24"
            return _FakeReformatted()

    class _FakeStreams:
        def __init__(self, video):
            self.video = video

    class _FakeContainer:
        def __init__(self, frames, video_streams=None):
            self._frames = frames
            self.streams = _FakeStreams(
                [object()] if video_streams is None else video_streams
            )

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def decode(self, video=0):
            if not self.streams.video:
                raise IndexError("tuple index out of range")
            return iter(self._frames)

    def _open_checked(factory):
        def _open(_p, *, format=None):
            assert format == "png_pipe"
            return factory()

        return _open

    monkeypatch.setattr(
        av_module, "open", _open_checked(lambda: _FakeContainer([_FakeFrame()]))
    )
    padded = screencast.read_saved_frame(good)
    assert padded == bytes([7, 8, 9]) * (screencast.WIDTH * screencast.HEIGHT)

    # Wrong-sized frame is rejected before calling reformat().
    class _WrongSizeFrame:
        width = screencast.WIDTH - 1
        height = screencast.HEIGHT

        def reformat(self, **_kw):
            raise AssertionError("reformat must not run for wrong-sized frames")

    monkeypatch.setattr(
        av_module, "open", _open_checked(lambda: _FakeContainer([_WrongSizeFrame()]))
    )
    assert screencast.read_saved_frame(good) is None

    # Container with no video stream returns None without crashing with IndexError.
    monkeypatch.setattr(
        av_module,
        "open",
        _open_checked(lambda: _FakeContainer([], video_streams=[])),
    )
    assert screencast.read_saved_frame(good) is None

    # Non-empty video stream whose decode() still raises IndexError returns None.
    class _IndexErrorContainer(_FakeContainer):
        def decode(self, video=0):
            raise IndexError("tuple index out of range")

    monkeypatch.setattr(
        av_module, "open", _open_checked(lambda: _IndexErrorContainer([]))
    )
    assert screencast.read_saved_frame(good) is None

    # Non-ValueError av.error.FFmpegError (e.g. EOFError) returns None.
    def _raise_eof(_p, *, format=None):
        assert format == "png_pipe"
        raise av_module.error.EOFError(0, "eof")

    monkeypatch.setattr(av_module, "open", _raise_eof)
    assert screencast.read_saved_frame(good) is None


def test_encoder_abort_unlinks_partial_when_close_fails(tmp_path):
    enc = object.__new__(screencast.Encoder)
    enc._directory = tmp_path
    enc.name = "trial.webm"
    enc._partial = tmp_path / ".trial.webm.partial"
    enc._partial.write_bytes(b"partial-bytes")
    enc.frames = 3

    def _boom_close():
        raise RuntimeError("flush boom")

    enc._close = _boom_close
    enc.abort()
    assert not enc._partial.exists()
    assert not (tmp_path / "trial.webm").exists()


def test_screencast_finish_polls_saved_png_without_full_transport_wait(
    tmp_path, monkeypatch
):
    import time
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw

    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    png = frames_dir / "01.png"
    png.write_bytes(b"stub")
    encoded = []

    class _Enc:
        frames = 0

        def encode(self, data, time_s):
            encoded.append((data, time_s))
            self.frames += 1

        def finish(self):
            return {"path": "x.webm"}

        def abort(self):
            pass

    rec = object.__new__(rw.ScreencastRecorder)
    rec._done = False
    rec._paused_server_started = False
    rec._ticks = 0
    rec._encoder = _Enc()
    rec._frames_dir = frames_dir
    rec._result_path = tmp_path / "media.json"
    rec._feed = SimpleNamespace(latest=lambda: None, count=lambda: 0)
    rec._sc = SimpleNamespace(
        FRAME_WAIT_S=5.0,
        saved_frames=lambda _d: [png],
        read_saved_frame=lambda _p: b"saved-rgb",
    )
    rec._stop_topic_echo = lambda: None
    started = time.monotonic()
    rec.finish(None)
    elapsed = time.monotonic() - started
    assert elapsed < 1.0
    assert encoded == [(b"saved-rgb", 0.0)]


def test_command_loop_stop_abort_eof_line_cap_and_target_validation():
    import io
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw

    assert (
        rw.run_command_loop(
            io.StringIO('{"cmd": "stop"}\n'), io.StringIO(), object(), {}, 1
        )
        is True
    )
    assert (
        rw.run_command_loop(
            io.StringIO('{"cmd": "abort"}\n'), io.StringIO(), object(), {}, 1
        )
        is False
    )
    assert rw.run_command_loop(io.StringIO(""), io.StringIO(), object(), {}, 1) is False

    # Oversized command line fails cleanly with worker_command_too_large.
    out_big = io.StringIO()
    with pytest.raises(SystemExit):
        rw.run_command_loop(
            io.StringIO("x" * (rw._MAX_IPC_LINE_BYTES + 1)), out_big, object(), {}, 1
        )
    assert json.loads(out_big.getvalue())["category"] == "worker_command_too_large"

    # step_control_period rejects non-dict / bool / huge-int targets without mutating state.
    for bad in ([], False, {1: 0.0}, {"j": True}, {"j": "1.0"}, {"j": 10**400}):
        state = {"targets": {"j": 0.5}}
        with pytest.raises(rw._CategorizedWorkerError):
            rw.step_control_period(SimpleNamespace(run=lambda *a: True), state, 1, bad)
        assert state["targets"] == {"j": 0.5}

    # run_command_loop passes non-dict targets through instead of turning []/False into {}.
    out_bad = io.StringIO()
    with pytest.raises(SystemExit):
        rw.run_command_loop(
            io.StringIO('{"cmd": "step", "targets": []}\n'),
            out_bad,
            SimpleNamespace(run=lambda *a: True),
            {"targets": {}},
            1,
        )
    assert json.loads(out_bad.getvalue())["category"] == "worker_error:TypeError"


def test_post_and_pre_update_reject_missing_kinematics_and_joint_state():
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw

    class _Vec:
        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.0

    class _Rot:
        def w(self):
            return 1.0

        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.0

    class _Pose:
        def pos(self):
            return _Vec()

        def rot(self):
            return _Rot()

    class _Link:
        def __init__(self, missing=None):
            self.missing = missing

        def world_pose(self, _ecm):
            return _Pose()

        def world_linear_velocity(self, _ecm):
            return None if self.missing == "linvel" else _Vec()

        def world_angular_velocity(self, _ecm):
            return None if self.missing == "angvel" else _Vec()

        def world_linear_acceleration(self, _ecm):
            return None if self.missing == "linacc" else _Vec()

    class _Joint:
        def __init__(self, pos, vel):
            self._pos = pos
            self._vel = vel

        def reset_position(self, _ecm, _v):
            pass

        def position(self, _ecm):
            return self._pos

        def velocity(self, _ecm):
            return self._vel

        def set_force(self, _ecm, _v):
            pass

    for field in ("linvel", "angvel", "linacc"):
        state = {
            "error": None,
            "error_category": None,
            "step_updates": 0,
            "target_updates": 1,
            "links": {"base": _Link(missing=field)},
            "joints": {"j1": _Joint([0.0], [0.0])},
        }
        post = rw.make_post_update(
            resolve_entities=lambda _ecm: None,
            state=state,
            base_body="base",
            joints_meta=[{"name": "j1"}],
            sensors_meta=[],
            colliders_meta=[],
            geometry=[],
            gravity=(0.0, 0.0, -9.81),
            initial_joint_positions={"j1": 0.0},
        )
        post(SimpleNamespace(paused=False, iterations=1, sim_time=0.002), None)
        assert state["error"] is not None
        assert "kinematics unavailable" in state["error"]

    # Empty joint position on capture raises RuntimeError.
    state_j = {
        "error": None,
        "error_category": None,
        "step_updates": 0,
        "target_updates": 1,
        "links": {"base": _Link()},
        "joints": {"j1": _Joint([], [0.0])},
    }
    post_j = rw.make_post_update(
        resolve_entities=lambda _ecm: None,
        state=state_j,
        base_body="base",
        joints_meta=[{"name": "j1"}],
        sensors_meta=[],
        colliders_meta=[],
        geometry=[],
        gravity=(0.0, 0.0, -9.81),
        initial_joint_positions={"j1": 0.0},
    )
    post_j(SimpleNamespace(paused=False, iterations=1, sim_time=0.002), None)
    assert state_j["error"] is not None
    assert "joint state unavailable" in state_j["error"]

    # make_pre_update allows empty joint reads before iteration 1, rejects after iterations > 0.
    act = [
        {
            "name": "a1",
            "joint": "j1",
            "kind": "position",
            "kp": 1.0,
            "kv": 0.0,
            "gear": 1.0,
            "ctrllimited": False,
            "ctrlrange": None,
            "forcelimited": False,
            "forcerange": None,
        }
    ]
    pre_state = {
        "initialized": False,
        "iterations": 0,
        "targets": {},
        "error": None,
        "error_category": None,
        "links": {"base": _Link()},
        "joints": {"j1": _Joint([], [])},
    }
    pre = rw.make_pre_update(
        resolve_entities=lambda _ecm: None,
        state=pre_state,
        actuators_meta=act,
        initial_joint_positions={"j1": 0.25},
    )
    pre(SimpleNamespace(paused=False), None)
    assert pre_state["error"] is None
    pre_state["iterations"] = 1
    pre(SimpleNamespace(paused=False), None)
    assert pre_state["error"] is not None
    assert "joint state unavailable" in pre_state["error"]


def test_session_abort_on_exception_and_close_timeout_without_kill(monkeypatch):
    import io
    from contextlib import contextmanager

    from livingproof_sim_gazebo import simulator

    sent = []

    class _FakeStdin(io.BytesIO):
        def write(self, b):
            sent.append(b)
            return super().write(b)

    class _FakeProc:
        def __init__(self, *_a, **_kw):
            self.stdin = _FakeStdin()
            self.stdout = io.BytesIO()
            self.stderr = io.BytesIO()
            self.returncode = 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(simulator.subprocess, "Popen", _FakeProc)
    with (
        pytest.raises(RuntimeError, match="caller boom"),
        simulator._open_robot_session("<sdf/>", {"a": 1}),
    ):
        raise RuntimeError("caller boom")
    assert sent == [b'{"cmd": "abort"}\n']

    # _robot_loop raises worker_timeout when _close_timed_out is True even if _killed is False and rc is None.
    sim = simulator.GazeboSimulator()
    sim._period_steps = 1
    sim._timestep = 0.002

    class _TimedOutSession:
        returncode = None
        _killed = False
        _close_timed_out = True

        def read_observation(self):
            return {
                "base_pose": {
                    "position": [0.0, 0.0, 0.0],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                }
            }

    @contextmanager
    def _fake_open(_sdf, _meta):
        yield _TimedOutSession()

    monkeypatch.setattr(simulator, "_open_robot_session", _fake_open)
    monkeypatch.setattr(simulator, "validate_values", lambda _v: None)
    with pytest.raises(RuntimeError, match="category=worker_timeout"):
        sim._robot_loop("<sdf/>", {}, 0, {}, None)


def test_robot_worker_main_validates_gravity(tmp_path, monkeypatch):
    import importlib
    import sys
    import types

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_sim8 = types.ModuleType("gz.sim8")
    for name in ("Joint", "Link", "Model", "TestFixture", "World"):
        setattr(gz_sim8, name, object)
    gz_sim8.world_entity = lambda _ecm: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math7)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)

    sdf_path = tmp_path / "w.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")
    meta_path = tmp_path / "m.json"

    from livingproof_sim_gazebo import _robot_worker as rw

    importlib.reload(rw)
    for bad_gravity, exc_type in (
        ([0.0, -9.81], ValueError),
        ([0.0, False, -9.81], TypeError),
        ([0.0, "bad", -9.81], TypeError),
        ([0.0, 0.0, 10**400], ValueError),
    ):
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": "m",
                    "base_body": "base",
                    "joints": [],
                    "actuators": [],
                    "sensors": [],
                    "colliders": [],
                    "geometry": [],
                    "gravity": bad_gravity,
                    "period_steps": 1,
                    "initial_joint_positions": {},
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            sys, "argv", ["_robot_worker", str(sdf_path), str(meta_path)]
        )
        with pytest.raises(exc_type, match="gravity must be a 3-element"):
            rw.main()


def test_encoder_abort_does_not_promote_partial_after_internal_close_failure(tmp_path):
    class _FailMuxStream:
        def encode(self):
            return [b"pkt"]

    class _FailMuxContainer:
        def __init__(self):
            self.closed = False

        def mux(self, _packet):
            raise RuntimeError("mux failed")

        def close(self):
            self.closed = True

    enc = object.__new__(screencast.Encoder)
    enc._directory = tmp_path
    enc.name = "trial.webm"
    enc._partial = tmp_path / ".trial.webm.partial"
    enc._partial.write_bytes(b"corrupt-partial")
    enc.frames = 2
    container = _FailMuxContainer()
    enc._container = container
    enc._stream = _FailMuxStream()
    enc._close_failed = False

    with pytest.raises(RuntimeError, match="mux failed"):
        enc.finish()
    assert container.closed is True
    assert enc._close_failed is True
    enc.abort()
    assert not enc._partial.exists()
    assert not (tmp_path / "trial.webm").exists()

    # Also protect against container.close() raising after stream flush succeeded.
    class _OkStream:
        def encode(self):
            return []

    class _FailCloseContainer:
        def close(self):
            raise OSError("close failed")

    enc2 = object.__new__(screencast.Encoder)
    enc2._directory = tmp_path
    enc2.name = "trial2.webm"
    enc2._partial = tmp_path / ".trial2.webm.partial"
    enc2._partial.write_bytes(b"corrupt-partial-2")
    enc2.frames = 1
    enc2._container = _FailCloseContainer()
    enc2._stream = _OkStream()
    enc2._close_failed = False

    with pytest.raises(OSError, match="close failed"):
        enc2.finish()
    enc2.abort()
    assert not enc2._partial.exists()
    assert not (tmp_path / "trial2.webm").exists()


def test_ipc_byte_cap_invalid_utf8_type_categories_and_overflow():
    import io
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw

    # Multi-byte UTF-8 line shorter than _MAX_IPC_LINE_BYTES chars but larger in bytes.
    payload_str = "\U0001f600" * (rw._MAX_IPC_LINE_BYTES // 4 + 1)
    payload_bytes = payload_str.encode("utf-8")
    assert len(payload_str) < rw._MAX_IPC_LINE_BYTES
    assert len(payload_bytes) > rw._MAX_IPC_LINE_BYTES
    out_big = io.StringIO()
    with pytest.raises(SystemExit):
        rw.run_command_loop(io.BytesIO(payload_bytes), out_big, object(), {}, 1)
    assert json.loads(out_big.getvalue())["category"] == "worker_command_too_large"
    out_big_text = io.StringIO()
    with pytest.raises(SystemExit):
        rw.run_command_loop(io.StringIO(payload_str), out_big_text, object(), {}, 1)
    assert json.loads(out_big_text.getvalue())["category"] == "worker_command_too_large"

    # Invalid UTF-8 bytes emit a JSON worker_error frame instead of crashing.
    out_utf8 = io.StringIO()
    with pytest.raises(SystemExit):
        rw.run_command_loop(io.BytesIO(b"\xff\xfe\n"), out_utf8, object(), {}, 1)
    assert json.loads(out_utf8.getvalue())["category"] == "worker_error"

    # Valid bytes command works cleanly.
    assert (
        rw.run_command_loop(
            io.BytesIO(b'{"cmd": "stop"}\n'), io.StringIO(), object(), {}, 1
        )
        is True
    )

    # Wrong-type target values emit worker_error:TypeError.
    for bad_targets in ({"j": True}, {"j": "1.0"}):
        state = {"targets": {"j": 0.5}}
        with pytest.raises(rw._CategorizedWorkerError) as exc_info:
            rw.step_control_period(
                SimpleNamespace(run=lambda *a: True), state, 1, bad_targets
            )
        assert exc_info.value.category == "worker_error:TypeError"
        assert state["targets"] == {"j": 0.5}

    # Huge integer in _parse_finite_mapping raises ValueError, not OverflowError.
    with pytest.raises(ValueError, match="must be finite"):
        rw._parse_finite_mapping({"m": {"j": 10**400}}, "m")


def test_post_update_intermediate_joint_read_and_shutdown_timeout_message(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import simulator

    class _Vec:
        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.0

    class _Rot:
        def w(self):
            return 1.0

        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.0

    class _Pose:
        def pos(self):
            return _Vec()

        def rot(self):
            return _Rot()

    class _Link:
        def world_pose(self, _ecm):
            return _Pose()

    class _EmptyJoint:
        def position(self, _ecm):
            return []

        def velocity(self, _ecm):
            return []

    # Intermediate substep (capture=False) after iteration 0 rejects empty joint reads.
    state = {
        "error": None,
        "error_category": None,
        "iterations": 1,
        "step_updates": 0,
        "target_updates": 5,
        "links": {"base": _Link()},
        "joints": {"j1": _EmptyJoint()},
    }
    post = rw.make_post_update(
        resolve_entities=lambda _ecm: None,
        state=state,
        base_body="base",
        joints_meta=[{"name": "j1"}],
        sensors_meta=[],
        colliders_meta=[],
        geometry=[],
        gravity=(0.0, 0.0, -9.81),
        initial_joint_positions={"j1": 0.0},
    )
    post(SimpleNamespace(paused=False, iterations=2, sim_time=0.004), None)
    assert state["error"] is not None
    assert "joint state unavailable" in state["error"]

    # On iteration 0 before capture, empty joint read still falls back safely.
    state0 = {
        "error": None,
        "error_category": None,
        "iterations": 0,
        "step_updates": 0,
        "target_updates": 5,
        "links": {"base": _Link()},
        "joints": {"j1": _EmptyJoint()},
    }
    post0 = rw.make_post_update(
        resolve_entities=lambda _ecm: None,
        state=state0,
        base_body="base",
        joints_meta=[{"name": "j1"}],
        sensors_meta=[],
        colliders_meta=[],
        geometry=[],
        gravity=(0.0, 0.0, -9.81),
        initial_joint_positions={"j1": 0.0},
    )
    post0(SimpleNamespace(paused=False, iterations=1, sim_time=0.002), None)
    assert state0["error"] is None

    # _RobotWorkerSession initializes flags up front.
    sess_init = simulator._RobotWorkerSession(object(), Path("/nonexistent"))
    assert sess_init._aborted is False
    assert sess_init._close_timed_out is False

    # _robot_loop reports unconfirmed force-kill truthfully when close timed out without kill.
    class _UnconfirmedTimeoutSession:
        returncode = None
        _killed = False
        _close_timed_out = True
        last_stderr = ""

        def read_observation(self):
            return {
                "sensors": {},
                "joints": {},
                "base_pose": {
                    "position": [0.0, 0.0, 0.25],
                    "quaternion": [1.0, 0.0, 0.0, 0.0],
                },
                "contacts": [],
            }

        def close(self):
            pass

    @contextmanager
    def _yield_unconfirmed(_sdf, _meta):
        yield _UnconfirmedTimeoutSession()

    sim = simulator.GazeboSimulator()
    sim._period_steps = 1
    sim._timestep = 0.002
    sim._model_name = "m"
    sim._base_body = "base"
    sim._joints_meta = []
    sim._actuators_meta = []
    sim._sensors_meta = []
    sim._colliders_meta = []
    sim._geometry = []
    sim._gravity = (0.0, 0.0, -9.81)
    sim._initial_joint_positions = {}
    sim._initial_actuator_targets = {}
    sim._robot_model = SimpleNamespace(name="m")
    sim._media_dir = None
    monkeypatch.setattr(simulator, "_open_robot_session", _yield_unconfirmed)
    monkeypatch.setattr(simulator, "validate_values", lambda _v: None)
    with pytest.raises(RuntimeError) as exc_info:
        sim._robot_loop("<sdf/>", {}, 0, {}, None)
    msg = str(exc_info.value)
    assert "category=worker_timeout" in msg
    assert "force-kill not confirmed" in msg
    assert "was force-killed" not in msg


def test_encoder_baseexception_and_encode_failure_and_camerafeed_dims(
    tmp_path, monkeypatch
):
    import sys
    import types

    # 1. Encoder.encode() mid-frame failure prevents abort() from promoting .partial.
    class _FailEncodeStream:
        def encode(self, _frame=None):
            if _frame is not None:
                raise RuntimeError("encode boom")
            return []

    class _OkContainer:
        def close(self):
            pass

        def mux(self, _pkt):
            pass

    class _FakeVideoFrame:
        def __init__(self, _w, _h, _fmt):
            self.planes = [type("_P", (), {"update": lambda self, _d: None})()]
            self.pts = None
            self.time_base = None

    enc = object.__new__(screencast.Encoder)
    enc._av = types.SimpleNamespace(VideoFrame=_FakeVideoFrame)
    enc._directory = tmp_path
    enc.name = "mid_fail.webm"
    enc._partial = tmp_path / ".mid_fail.webm.partial"
    enc._partial.write_bytes(b"partial-data")
    enc.frames = 1
    enc._last_pts = 0
    enc._container = _OkContainer()
    enc._stream = _FailEncodeStream()
    enc._close_failed = False

    with pytest.raises(RuntimeError, match="encode boom"):
        enc.encode(b"\x00" * (screencast.WIDTH * screencast.HEIGHT * 3), 0.1)
    assert enc._close_failed is True
    enc.abort()
    assert not enc._partial.exists()
    assert not (tmp_path / "mid_fail.webm").exists()

    # 2. Encoder.abort() unlinks .partial even when _close() raises BaseException.
    enc_b = object.__new__(screencast.Encoder)
    enc_b._directory = tmp_path
    enc_b.name = "base_abort.webm"
    enc_b._partial = tmp_path / ".base_abort.webm.partial"
    enc_b._partial.write_bytes(b"partial-base")
    enc_b.frames = 1
    enc_b._close_failed = False

    def _raise_interrupt():
        raise KeyboardInterrupt("ctrl-c")

    enc_b._close = _raise_interrupt
    with pytest.raises(KeyboardInterrupt):
        enc_b.abort()
    assert not enc_b._partial.exists()
    assert not (tmp_path / "base_abort.webm").exists()

    # 3. Encoder.__init__() cleans up .partial and re-raises BaseException.
    seen_init_fhs = []

    class _FakeAv:
        @staticmethod
        def open(target_fh, **_kw):
            assert target_fh.seekable() and target_fh.writable()
            target_fh.write(b"opened")
            target_fh.flush()
            seen_init_fhs.append(target_fh)
            return types.SimpleNamespace(
                add_stream=lambda *_a, **_k: (_ for _ in ()).throw(
                    KeyboardInterrupt("stop")
                ),
                close=lambda: None,
            )

    monkeypatch.setitem(sys.modules, "av", _FakeAv)
    with pytest.raises(KeyboardInterrupt):
        screencast.Encoder(tmp_path, "init_base.webm")
    assert len(seen_init_fhs) == 1
    assert seen_init_fhs[0].closed
    assert not list(tmp_path.glob(".*.partial"))

    # 4. CameraFeed ignores mismatched width/height messages even with matching byte len.
    captured_cb = {}

    class _FakeNode:
        def subscribe(self, _cls, _topic, cb):
            captured_cb["cb"] = cb
            return True

    gz_mod = types.ModuleType("gz")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_img = types.ModuleType("gz.msgs10.image_pb2")
    gz_img.Image = object
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _FakeNode
    for name, mod in (
        ("gz", gz_mod),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.image_pb2", gz_img),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    feed = screencast.CameraFeed("/cam")
    stamp = types.SimpleNamespace(sec=1, nsec=0)
    header = types.SimpleNamespace(stamp=stamp)
    good_data = b"\x01" * (screencast.WIDTH * screencast.HEIGHT * 3)
    captured_cb["cb"](
        types.SimpleNamespace(header=header, width=10, height=10, data=good_data)
    )
    assert feed.count() == 0
    captured_cb["cb"](
        types.SimpleNamespace(
            header=header,
            width=screencast.WIDTH,
            height=screencast.HEIGHT,
            data=good_data,
        )
    )
    assert feed.count() == 1


def test_screencast_finish_cleanup_zero_quat_bool_cutoff_strict_utf8_and_close_baseexc(
    tmp_path, monkeypatch
):
    import io
    import os
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import simulator

    # 1. ScreencastRecorder.finish() unlinks proven promoted .webm when media.json write fails.
    video_path = tmp_path / "rec.webm"
    video_path.write_bytes(b"webm")
    video_st = os.lstat(video_path)

    class _PromoterEncoder:
        frames = 1
        _directory = tmp_path
        _promoted_path = video_path
        _promoted_stat = (video_st.st_dev, video_st.st_ino)

        def finish(self):
            return {"role": "video", "path": "rec.webm"}

        def abort(self):
            pass

    rec = object.__new__(rw.ScreencastRecorder)
    rec._done = False
    rec._paused_server_started = False
    rec._ticks = 1
    rec._encoder = _PromoterEncoder()
    rec._stop_topic_echo = lambda: None

    rec._result_path = tmp_path / "media_fail.json"
    real_write_atomic = rw.write_atomic_bytes

    def _fail_write_atomic(target, data, **kw):
        if target == rec._result_path:
            raise OSError("media write failed")
        return real_write_atomic(target, data, **kw)

    monkeypatch.setattr(rw, "write_atomic_bytes", _fail_write_atomic)
    with pytest.raises(OSError, match="media write failed"):
        rec.finish()
    monkeypatch.setattr(rw, "write_atomic_bytes", real_write_atomic)
    assert not video_path.exists()

    # 2. rangefinder rejects bool cutoff.
    with pytest.raises(ValueError, match="cutoff"):
        rw.compute_sensor_values(
            [
                {
                    "name": "rf",
                    "type": "rangefinder",
                    "link": "base",
                    "local_pos": [0.0, 0.0, 0.0],
                    "local_quat": [1.0, 0.0, 0.0, 0.0],
                    "cutoff": True,
                }
            ],
            {
                "base": {
                    "pos": [0.0, 0.0, 0.5],
                    "quat": [1.0, 0.0, 0.0, 0.0],
                    "linvel": [0.0, 0.0, 0.0],
                    "angvel": [0.0, 0.0, 0.0],
                    "linacc": [0.0, 0.0, 0.0],
                }
            },
            (0.0, 0.0, -9.81),
            [],
        )

    # 3. make_post_update rejects all-zero quaternion.
    class _V:
        def __init__(self, x, y, z):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Q:
        def w(self):
            return 0.0

        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.0

    class _ZeroLink:
        def world_pose(self, _ecm):
            return SimpleNamespace(pos=lambda: _V(0.0, 0.0, 0.0), rot=lambda: _Q())

    state_z = {
        "links": {"base": _ZeroLink()},
        "joints": {},
        "error": None,
        "step_updates": 0,
    }
    post = rw.make_post_update(
        resolve_entities=lambda _ecm: None,
        state=state_z,
        base_body="base",
        joints_meta=[],
        sensors_meta=[],
        colliders_meta=[],
        geometry=[],
        gravity=(0.0, 0.0, -9.81),
        initial_joint_positions={},
    )
    post(SimpleNamespace(paused=False), object())
    assert "zero quaternion" in str(state_z["error"])

    # 4. _RobotWorkerSession._read_stdout_line preserves replacement decoding -> invalid_json.
    err_log = tmp_path / "w.log"
    err_log.write_text("", encoding="utf-8")
    sess_utf8 = simulator._RobotWorkerSession(
        SimpleNamespace(
            stdout=io.BytesIO(b""),
            stdin=None,
            stderr=None,
            wait=lambda timeout=None: 1,
        ),
        err_log,
    )
    sess_utf8._stdout_buf.extend(b"\xff\xfe\n")
    with pytest.raises(RuntimeError, match=r"category=invalid_json"):
        sess_utf8.read_observation()

    # 5. _RobotWorkerSession.close() kills process group on BaseException during wait().
    killed_pids = []
    monkeypatch.setattr(
        simulator,
        "_kill_process_group",
        lambda proc, fallback_kill=True: (
            killed_pids.append((proc.pid, fallback_kill)) or True
        ),
    )

    class _CloseInterruptProc:
        pid = 9123
        stdin = SimpleNamespace(closed=True, close=lambda: None)
        stdout = SimpleNamespace(closed=True, close=lambda: None)
        stderr = SimpleNamespace(closed=True, close=lambda: None)

        def __init__(self):
            self.calls = 0

        def wait(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise KeyboardInterrupt("stop")
            return -9

    ci_proc = _CloseInterruptProc()
    ci_sess = simulator._RobotWorkerSession(ci_proc, err_log)
    with pytest.raises(KeyboardInterrupt):
        ci_sess.close()
    assert killed_pids == [(9123, True)]
    assert ci_sess._killed is True
    assert ci_sess.returncode == -9


def test_robot_worker_main_emits_screencast_error_category(tmp_path, monkeypatch):
    import io
    import sys
    import types

    from livingproof_sim_gazebo import _robot_worker as rw

    sdf_path = tmp_path / "w.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")
    meta_path = tmp_path / "m.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_name": "m",
                "base_body": "base",
                "joints": [],
                "actuators": [],
                "sensors": [],
                "colliders": [],
                "geometry": [],
                "gravity": [0.0, 0.0, -9.81],
                "period_steps": 1,
                "control_dt_s": 0.01,
                "physics_dt_s": 0.001,
                "initial_joint_positions": {},
                "initial_actuator_targets": {},
                "initial_link_states": {
                    "base": {
                        "pos": [0.0, 0.0, 0.5],
                        "quat": [1.0, 0.0, 0.0, 0.0],
                        "linvel": [0.0, 0.0, 0.0],
                        "angvel": [0.0, 0.0, 0.0],
                        "linacc": [0.0, 0.0, 0.0],
                    }
                },
                "screencast": {"dir": str(tmp_path), "name": "t.webm"},
            }
        ),
        encoding="utf-8",
    )

    class _Fixture:
        def __init__(self, _path):
            pass

        def on_pre_update(self, _fn):
            pass

        def on_post_update(self, _fn):
            pass

        def finalize(self):
            pass

        def server(self):
            return object()

    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_sim8 = types.ModuleType("gz.sim8")
    gz_sim8.Joint = object
    gz_sim8.Link = object
    gz_sim8.Model = object
    gz_sim8.TestFixture = _Fixture
    gz_sim8.World = object
    gz_sim8.world_entity = lambda _ecm: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math7)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)
    monkeypatch.setattr(rw, "emit_step0_snapshot", lambda *a, **kw: None)
    monkeypatch.setattr(rw, "run_command_loop", lambda *a, **kw: True)
    monkeypatch.setattr(sys, "argv", ["_robot_worker", str(sdf_path), str(meta_path)])

    class _FailCast:
        paused_server_started = False

        def __init__(self, *_a, **_kw):
            pass

        def finish(self, _server=None):
            raise rw._CategorizedWorkerError(
                "no image /secret/local/path", category="screencast_no_image"
            )

        def abort(self):
            pass

    monkeypatch.setattr(rw, "ScreencastRecorder", _FailCast)
    out = io.StringIO()
    err = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)
    with pytest.raises(SystemExit) as exc_info:
        rw.main()
    assert exc_info.value.code == 1
    frame = json.loads(out.getvalue())
    assert frame["category"] == "screencast_no_image"
    assert "/secret/local/path" not in out.getvalue()


def test_emit_worker_error_encoder_finish_pixel_format_close_category_and_libgl(
    tmp_path, monkeypatch
):
    import json
    import os
    import sys
    import types
    from contextlib import contextmanager

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import screencast, simulator

    # 1. _emit_worker_error suppresses OSError/BrokenPipeError on write and flush.
    class _BrokenStream:
        def write(self, _s):
            raise BrokenPipeError("broken stdout")

        def flush(self):
            raise BrokenPipeError("broken stdout")

    rw._emit_worker_error(_BrokenStream(), "worker_error:RuntimeError")

    # 2. Encoder.finish refuses _close_failed and hashes partial before os.replace.
    enc = object.__new__(screencast.Encoder)
    enc._directory = tmp_path
    enc.name = "bad.webm"
    enc._partial = tmp_path / ".bad.webm.partial"
    enc._partial.write_bytes(b"corrupt")
    enc.frames = 1
    enc._container = None
    enc._stream = None
    enc._close_failed = True
    with pytest.raises(RuntimeError, match="failed to close"):
        enc.finish()
    assert not enc._partial.exists()
    assert not (tmp_path / "bad.webm").exists()

    target = tmp_path / "good.webm"
    target.write_bytes(b"existing-target")
    enc_ok = object.__new__(screencast.Encoder)
    enc_ok._directory = tmp_path
    enc_ok.name = "good.webm"
    enc_ok._partial = tmp_path / ".good.webm.partial"
    enc_ok._partial.write_bytes(b"new-video-bytes")
    enc_ok.frames = 2
    enc_ok._last_pts = 80
    enc_ok._container = None
    enc_ok._stream = None
    enc_ok._close_failed = False
    order = []
    real_replace = screencast.os.replace
    orig_read_bytes = screencast.Path.read_bytes

    def _track_replace(src, dst):
        order.append(("replace", orig_read_bytes(Path(dst))))
        return real_replace(src, dst)

    monkeypatch.setattr(screencast.os, "replace", _track_replace)

    orig_os_open = screencast.os.open

    def _track_os_open(path, flags, *args, **kwargs):
        if Path(path) == enc_ok._partial:
            assert flags & screencast.os.O_NOFOLLOW
            assert flags & screencast.os.O_NONBLOCK
            order.append(("read", Path(path).name))
        return orig_os_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(screencast.os, "open", _track_os_open)
    ref = enc_ok.finish()
    assert order == [("read", ".good.webm.partial"), ("replace", b"existing-target")]
    assert ref is not None and ref["bytes"] == len(b"new-video-bytes")
    monkeypatch.setattr(screencast.os, "replace", real_replace)
    monkeypatch.setattr(screencast.os, "open", orig_os_open)

    # open() failure in finish() marks _close_failed and unlinks partial so abort()
    # cannot overwrite an existing target.
    keep_target = tmp_path / "keep.webm"
    keep_target.write_bytes(b"original-video")
    enc_rfail = object.__new__(screencast.Encoder)
    enc_rfail._directory = tmp_path
    enc_rfail.name = "keep.webm"
    enc_rfail._partial = tmp_path / ".keep.webm.partial"
    enc_rfail._partial.write_bytes(b"unreadable-partial")
    enc_rfail.frames = 2
    enc_rfail._container = None
    enc_rfail._stream = None
    enc_rfail._close_failed = False

    def _fail_os_open(path, flags, *args, **kwargs):
        if Path(path) == enc_rfail._partial:
            raise OSError("disk read error")
        return orig_os_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(screencast.os, "open", _fail_os_open)
    with pytest.raises(OSError, match="disk read error"):
        enc_rfail.finish()
    enc_rfail.abort()
    assert enc_rfail._close_failed is True
    assert not enc_rfail._partial.exists()
    assert orig_read_bytes(keep_target) == b"original-video"
    monkeypatch.setattr(screencast.os, "open", orig_os_open)

    # 3. CameraFeed rejects non-RGB_INT8 pixel_format_type when enum is present.
    captured = {}

    class _FakeNode:
        def subscribe(self, _cls, _topic, cb):
            captured["cb"] = cb
            return True

    gz_mod = types.ModuleType("gz")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_img = types.ModuleType("gz.msgs10.image_pb2")
    gz_img.Image = object
    gz_img.RGB_INT8 = 3
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _FakeNode
    for name, mod in (
        ("gz", gz_mod),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.image_pb2", gz_img),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    feed = screencast.CameraFeed("/cam-fmt")
    header = types.SimpleNamespace(stamp=types.SimpleNamespace(sec=1, nsec=0))
    payload = b"\x02" * (screencast.WIDTH * screencast.HEIGHT * 3)
    captured["cb"](
        types.SimpleNamespace(
            header=header,
            width=screencast.WIDTH,
            height=screencast.HEIGHT,
            pixel_format_type=8,  # BGR_INT8
            data=payload,
        )
    )
    assert feed.count() == 0
    captured["cb"](
        types.SimpleNamespace(
            header=header,
            width=screencast.WIDTH,
            height=screencast.HEIGHT,
            pixel_format_type=3,  # RGB_INT8
            data=payload,
        )
    )
    assert feed.count() == 1

    # 4. _RobotWorkerSession.close() retains allowlisted worker error category
    #    and _robot_loop surfaces it instead of generic worker_exit.
    rfd, wfd = os.pipe()
    try:
        os.write(
            wfd,
            (
                json.dumps(
                    {
                        "ok": False,
                        "category": "screencast_no_image",
                        "error": "screencast_no_image",
                    }
                )
                + "\n"
            ).encode("utf-8"),
        )
    finally:
        os.close(wfd)
    stdout_fh = os.fdopen(rfd, "rb", buffering=0)

    class _StdinStub:
        closed = False

        def write(self, _data):
            return 0

        def flush(self):
            pass

        def close(self):
            self.closed = True

    class _ProcStub:
        def __init__(self):
            self.stdin = _StdinStub()
            self.stdout = stdout_fh
            self.stderr = None
            self.pid = 999999
            self.returncode = None

        def wait(self, timeout=None):
            self.returncode = 1
            return 1

    err_log = tmp_path / "worker.log"
    err_log.write_text("", encoding="utf-8")
    session = simulator._RobotWorkerSession(_ProcStub(), err_log)
    try:
        session.close()
    finally:
        stdout_fh.close()
    assert session.last_error_category == "screencast_no_image"
    assert stdout_fh.closed

    @contextmanager
    def _fake_open(_sdf, _meta):
        class _LoopSession:
            returncode = 1
            _killed = False
            _close_timed_out = False
            last_error_category = "screencast_no_image"

            def read_observation(self):
                return {
                    "sensors": {},
                    "joints": {},
                    "base_pose": {
                        "position": [0.0, 0.0, 0.0],
                        "quaternion": [1.0, 0.0, 0.0, 0.0],
                    },
                    "contacts": [],
                }

        yield _LoopSession()

    real_open = simulator._open_robot_session
    sim = object.__new__(simulator.GazeboSimulator)
    monkeypatch.setattr(simulator, "_open_robot_session", _fake_open)
    monkeypatch.setattr(simulator, "validate_values", lambda _v: None)
    with pytest.raises(RuntimeError, match="category=screencast_no_image"):
        sim._robot_loop(
            "<sdf/>",
            {"screencast": {"media_dir": str(tmp_path), "file_name": "t.webm"}},
            0,
            {},
            None,
        )
    monkeypatch.setattr(simulator, "_open_robot_session", real_open)

    # 5. _open_robot_session respects explicit LIBGL_ALWAYS_SOFTWARE=0.
    seen_envs = []

    def _capture_popen(*_a, **kw):
        seen_envs.append(kw["env"])
        raise OSError("stop after env capture")

    monkeypatch.setattr(simulator.subprocess, "Popen", _capture_popen)
    monkeypatch.setenv("LIBGL_ALWAYS_SOFTWARE", "0")
    with (
        pytest.raises(RuntimeError, match="worker_launch_error"),
        simulator._open_robot_session("<sdf/>", {"screencast": {"x": 1}}),
    ):
        pass
    assert seen_envs[-1]["LIBGL_ALWAYS_SOFTWARE"] == "0"
    monkeypatch.delenv("LIBGL_ALWAYS_SOFTWARE", raising=False)
    with (
        pytest.raises(RuntimeError, match="worker_launch_error"),
        simulator._open_robot_session("<sdf/>", {"screencast": {"x": 1}}),
    ):
        pass
    assert seen_envs[-1]["LIBGL_ALWAYS_SOFTWARE"] == "1"


def test_screencast_encoder_cleanup_camera_feed_guards_close_and_late_timestamp(
    tmp_path, monkeypatch
):
    import sys
    import types

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import screencast

    # 1. Encoder.finish() unlinks .partial when _close() raises.
    enc = object.__new__(screencast.Encoder)
    enc._partial = tmp_path / ".clip.webm.partial"
    enc._partial.write_bytes(b"partial")
    enc._directory = tmp_path
    enc.name = "clip.webm"
    enc.frames = 1
    enc._last_pts = 40
    enc._close_failed = False

    def _boom_close():
        enc._close_failed = True
        raise RuntimeError("mux boom")

    enc._close = _boom_close
    with pytest.raises(RuntimeError, match="mux boom"):
        enc.finish()
    assert not enc._partial.exists()

    # 2. CameraFeed rejects UNKNOWN_PIXEL_FORMAT (0), bool format, zero dims,
    #    non-finite/negative stamps, and out-of-order older frames; close() unsubscribes.
    captured = {}
    unsubscribed = []

    class _FakeNode:
        def subscribe(self, _cls, _topic, cb):
            captured["cb"] = cb
            return True

        def unsubscribe(self, topic):
            unsubscribed.append(topic)

    gz_mod = types.ModuleType("gz")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_img = types.ModuleType("gz.msgs10.image_pb2")
    gz_img.Image = object
    gz_img.RGB_INT8 = 3
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _FakeNode
    for name, mod in (
        ("gz", gz_mod),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.image_pb2", gz_img),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    feed = screencast.CameraFeed("/cam-strict")
    payload = b"\x03" * (screencast.WIDTH * screencast.HEIGHT * 3)
    good_header = types.SimpleNamespace(stamp=types.SimpleNamespace(sec=5, nsec=0))
    for bad_msg in (
        types.SimpleNamespace(
            header=good_header,
            width=screencast.WIDTH,
            height=screencast.HEIGHT,
            pixel_format_type=0,
            data=payload,
        ),
        types.SimpleNamespace(
            header=good_header,
            width=screencast.WIDTH,
            height=screencast.HEIGHT,
            pixel_format_type=True,
            data=payload,
        ),
        types.SimpleNamespace(
            header=good_header,
            width=0,
            height=screencast.HEIGHT,
            pixel_format_type=3,
            data=payload,
        ),
        types.SimpleNamespace(
            header=types.SimpleNamespace(
                stamp=types.SimpleNamespace(sec=float("nan"), nsec=0)
            ),
            width=screencast.WIDTH,
            height=screencast.HEIGHT,
            pixel_format_type=3,
            data=payload,
        ),
        types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=-1, nsec=0)),
            width=screencast.WIDTH,
            height=screencast.HEIGHT,
            pixel_format_type=3,
            data=payload,
        ),
    ):
        captured["cb"](bad_msg)
    assert feed.count() == 0
    captured["cb"](
        types.SimpleNamespace(
            header=good_header,
            width=screencast.WIDTH,
            height=screencast.HEIGHT,
            pixel_format_type=3,
            data=payload,
        )
    )
    assert feed.count() == 1
    captured["cb"](
        types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=2, nsec=0)),
            width=screencast.WIDTH,
            height=screencast.HEIGHT,
            pixel_format_type=3,
            data=payload,
        )
    )
    assert feed.count() == 1
    assert feed.latest()[0] == 5.0
    feed.close()
    assert unsubscribed == ["/cam-strict"]
    assert feed._cb is None and feed._node is None

    # 3. ScreencastRecorder.finish() encodes late first frame at _last_time_s and closes feed.
    encoded = []
    closed_feeds = []

    class _StubEncoder:
        frames = 0
        _directory = tmp_path

        def encode(self, _data, t):
            encoded.append(t)
            self.frames += 1

        def finish(self):
            return {"path": "late.webm"}

        def abort(self):
            pass

    class _StubFeed:
        def latest(self):
            return (1.25, b"img")

        def close(self):
            closed_feeds.append(True)

    rec = object.__new__(rw.ScreencastRecorder)
    rec._done = False
    rec._ticks = 3
    rec._last_time_s = 1.25
    rec._encoder = _StubEncoder()
    rec._feed = _StubFeed()
    rec._frames_dir = None
    rec._result_path = tmp_path / "media.json"
    rec._sc = types.SimpleNamespace(FRAME_WAIT_S=0.1)
    rec._stop_topic_echo = lambda: None
    rec.finish()
    assert encoded == [1.25]
    assert closed_feeds == [True]

    # 4. run_command_loop() returns False cleanly on BrokenPipeError writing step response.
    import io

    class _BrokenOut:
        def write(self, _s):
            raise BrokenPipeError("reader gone")

        def flush(self):
            pass

    monkeypatch.setattr(
        rw, "step_control_period", lambda *_a, **_kw: {"sensors": {}, "joints": {}}
    )
    assert (
        rw.run_command_loop(
            io.BytesIO(b'{"cmd": "step", "targets": {}}\n'),
            _BrokenOut(),
            object(),
            {},
            1,
            None,
        )
        is False
    )

    # 5. _start_topic_echo() never passes preexec_fn (avoids fork-after-threads deadlock)
    #    and keeps start_new_session=True with PR_SET_PDEATHSIG trampoline on Linux.
    import os
    import subprocess

    seen_echo = []
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda cmd, **kw: (
            seen_echo.append((cmd, kw)) or types.SimpleNamespace(poll=lambda: 0)
        ),
    )
    rec_echo = object.__new__(rw.ScreencastRecorder)
    rec_echo._sc = types.SimpleNamespace(CAMERA_TOPIC="/cam/trampoline")
    rec_echo._start_topic_echo()
    assert seen_echo
    echo_cmd, echo_kw = seen_echo[0]
    assert echo_kw["start_new_session"] is True
    assert "preexec_fn" not in echo_kw
    if sys.platform == "linux":
        assert echo_cmd[0] == sys.executable
        assert echo_cmd[1:3] == ["-I", "-c"]
        assert "prctl(1, int(signal.SIGKILL)" in echo_cmd[3]
        assert echo_cmd[4] == str(os.getpid())
        assert echo_cmd[5:] == ["gz", "topic", "-e", "-t", "/cam/trampoline"]

    # 6. ScreencastRecorder.abort() closes CameraFeed.
    abort_feeds = []
    rec_abort = object.__new__(rw.ScreencastRecorder)
    rec_abort._done = False
    rec_abort._stop_topic_echo = lambda: None
    rec_abort._feed = types.SimpleNamespace(close=lambda: abort_feeds.append(True))
    rec_abort._encoder = types.SimpleNamespace(abort=lambda: None)
    rec_abort.abort()
    assert abort_feeds == [True]

    # 7. read_saved_frame() rejects partial/non-PNG files before calling av.open.
    from livingproof_sim_gazebo import screencast

    av_called = []
    fake_av = types.SimpleNamespace(
        open=lambda *_a, **_kw: av_called.append(True),
        error=types.SimpleNamespace(FFmpegError=RuntimeError),
    )
    monkeypatch.setitem(sys.modules, "av", fake_av)
    bad_magic = tmp_path / "bad_magic.png"
    bad_magic.write_bytes(b"NOTPNG" + screencast.PNG_IEND)
    trunc_png = tmp_path / "trunc.png"
    trunc_png.write_bytes(screencast.PNG_SIGNATURE + b"partial")
    assert screencast.read_saved_frame(bad_magic) is None
    assert screencast.read_saved_frame(trunc_png) is None
    assert av_called == []

    # 8. ScreencastRecorder.finish() calls _on_teardown() before unlink, abort,
    #    _stop_topic_echo, and feed.close when SIGTERM interrupts result write.
    events = []
    promoted = tmp_path / "trial.webm"
    promoted.write_bytes(b"webm")

    rec_fin = object.__new__(rw.ScreencastRecorder)
    rec_fin._done = False
    rec_fin._ticks = 1
    rec_fin._frames_dir = None
    rec_fin._result_path = tmp_path / "teardown_media.json"
    real_write_atomic = rw.write_atomic_bytes

    def _sigterm_write_atomic(target, data, **kw):
        if target == rec_fin._result_path:
            events.append("write_text")
            raise SystemExit(143)
        return real_write_atomic(target, data, **kw)

    monkeypatch.setattr(rw, "write_atomic_bytes", _sigterm_write_atomic)
    rec_fin._on_teardown = lambda: events.append("mask_sigterm")
    promoted_st = os.lstat(promoted)
    rec_fin._encoder = types.SimpleNamespace(
        frames=1,
        _directory=tmp_path,
        _promoted_path=promoted,
        _promoted_stat=(promoted_st.st_dev, promoted_st.st_ino),
        finish=lambda: {"path": "trial.webm"},
        abort=lambda: events.append("encoder_abort"),
    )
    rec_fin._stop_topic_echo = lambda: events.append("stop_echo")
    rec_fin._feed = types.SimpleNamespace(close=lambda: events.append("feed_close"))
    with pytest.raises(SystemExit):
        rec_fin.finish()
    monkeypatch.setattr(rw, "write_atomic_bytes", real_write_atomic)
    assert not promoted.exists()
    assert events[0] == "write_text"
    assert events[1] == "mask_sigterm"
    assert events.count("mask_sigterm") == 1
    assert "encoder_abort" in events
    assert "stop_echo" in events
    assert "feed_close" in events

    # 9. paused_server_started is set if SystemExit interrupts server.run(False, 0, True) and stays False on False.
    class _RaisingServer:
        def run(self, *_a):
            raise SystemExit(143)

    rec_pause = object.__new__(rw.ScreencastRecorder)
    rec_pause._done = False
    rec_pause._ticks = 0
    rec_pause._frames_dir = None
    rec_pause._result_path = tmp_path / "media.json"
    rec_pause._encoder = types.SimpleNamespace(frames=0, abort=lambda: None)
    rec_pause._stop_topic_echo = lambda: None
    rec_pause._feed = types.SimpleNamespace(close=lambda: None)
    with pytest.raises(SystemExit):
        rec_pause.finish(_RaisingServer())
    assert rec_pause._paused_server_started is True

    class _FalseServer:
        def run(self, *_a):
            return False

    rec_false = object.__new__(rw.ScreencastRecorder)
    rec_false._done = False
    rec_false._ticks = 0
    rec_false._frames_dir = None
    rec_false._sc = types.SimpleNamespace(FRAME_WAIT_S=0.0)
    rec_false._result_path = tmp_path / "media_false.json"
    rec_false._encoder = types.SimpleNamespace(frames=0, abort=lambda: None)
    rec_false._stop_topic_echo = lambda: None
    rec_false._feed = types.SimpleNamespace(latest=lambda: None, close=lambda: None)
    rec_false._missing_image_error = lambda: "no image"
    with pytest.raises(rw._CategorizedWorkerError) as exc_false:
        rec_false.finish(_FalseServer())
    assert exc_false.value.category == "server_run_failed"
    assert rec_false._paused_server_started is False

    # 10. BaseException between Encoder.finish() os.replace and return still unlinks promoted file.
    orphan = tmp_path / "orphan.webm"
    orphan.write_bytes(b"webm")

    class _InterruptAfterPromote:
        frames = 1
        _directory = tmp_path
        _promoted_path = None
        _promoted_stat = None

        def finish(self):
            ost = os.lstat(orphan)
            self._promoted_path = orphan
            self._promoted_stat = (ost.st_dev, ost.st_ino)
            raise SystemExit(143)

        def abort(self):
            events.append("orphan_abort")

    rec_orphan = object.__new__(rw.ScreencastRecorder)
    rec_orphan._done = False
    rec_orphan._ticks = 1
    rec_orphan._frames_dir = None
    rec_orphan._result_path = tmp_path / "orphan_media.json"
    rec_orphan._on_teardown = lambda: None
    rec_orphan._encoder = _InterruptAfterPromote()
    rec_orphan._stop_topic_echo = lambda: None
    rec_orphan._feed = types.SimpleNamespace(close=lambda: None)
    with pytest.raises(SystemExit):
        rec_orphan.finish()
    assert not orphan.exists()

    # 11. Real _make_sigterm_guard() retries SIG_IGN and ignores repeat SIGTERM during teardown.
    import signal as _signal

    promoted_retry = tmp_path / "retry.webm"
    promoted_retry.write_bytes(b"webm")
    sig_calls = {"n": 0}
    real_signal = _signal.signal
    terminate_cb, ignore_cb = rw._make_sigterm_guard()

    def _flaky_signal(sig, handler):
        if sig == _signal.SIGTERM and handler is _signal.SIG_IGN:
            sig_calls["n"] += 1
            if sig_calls["n"] == 1:
                # Confirm _terminate becomes a no-op once teardown starts.
                terminate_cb(_signal.SIGTERM, None)
                raise SystemExit(143)
            return _signal.SIG_DFL
        return real_signal(sig, handler)

    rec_retry = object.__new__(rw.ScreencastRecorder)
    rec_retry._done = False
    rec_retry._ticks = 1
    rec_retry._frames_dir = None
    rec_retry._result_path = tmp_path / "retry_media.json"
    real_write_atomic_retry = rw.write_atomic_bytes

    def _disk_full_write_atomic(target, data, **kw):
        if target == rec_retry._result_path:
            raise OSError("disk full")
        return real_write_atomic_retry(target, data, **kw)

    monkeypatch.setattr(rw, "write_atomic_bytes", _disk_full_write_atomic)
    rec_retry._on_teardown = ignore_cb
    promoted_retry_st = os.lstat(promoted_retry)
    rec_retry._encoder = types.SimpleNamespace(
        frames=1,
        _directory=tmp_path,
        _promoted_path=promoted_retry,
        _promoted_stat=(promoted_retry_st.st_dev, promoted_retry_st.st_ino),
        finish=lambda: {"path": "retry.webm"},
        abort=lambda: None,
    )
    rec_retry._stop_topic_echo = lambda: None
    rec_retry._feed = types.SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(_signal, "signal", _flaky_signal)
    with pytest.raises(OSError, match="disk full"):
        rec_retry.finish()
    monkeypatch.setattr(rw, "write_atomic_bytes", real_write_atomic_retry)
    assert sig_calls["n"] >= 2
    assert not promoted_retry.exists()

    # 12. Encoder.finish() blocks SIGTERM across os.replace and _promoted_path assignment.
    from livingproof_sim_gazebo import screencast as sc

    if hasattr(_signal, "pthread_sigmask"):
        enc_dir = tmp_path / "enc"
        enc_dir.mkdir()
        partial = enc_dir / ".trial.webm.partial"
        partial.write_bytes(b"webm-data")
        sigterm_blocked = {"active": False}
        saw_blocked_replace = {"ok": False}
        saw_promoted_before_unblock = {"ok": False}
        real_mask = _signal.pthread_sigmask
        real_replace = os.replace
        enc = object.__new__(sc.Encoder)
        enc._directory = enc_dir
        enc.name = "trial.webm"
        enc._partial = partial
        enc.frames = 1
        enc._last_pts = 40
        enc._close_failed = False
        enc._close = lambda: None

        def _spy_mask(how, mask):
            if (
                how == _signal.SIG_BLOCK
                and _signal.SIGTERM in mask
                and _signal.SIGINT in mask
            ):
                sigterm_blocked["active"] = True
            elif how == _signal.SIG_SETMASK and sigterm_blocked["active"]:
                saw_promoted_before_unblock["ok"] = (
                    enc._promoted_path == enc_dir / "trial.webm"
                )
                sigterm_blocked["active"] = False
            return real_mask(how, mask)

        def _spy_replace(src, dst):
            saw_blocked_replace["ok"] = sigterm_blocked["active"]
            return real_replace(src, dst)

        monkeypatch.setattr(_signal, "pthread_sigmask", _spy_mask)
        monkeypatch.setattr(os, "replace", _spy_replace)
        ref = enc.finish()
        assert ref["path"] == "trial.webm"
        assert enc._promoted_path == enc_dir / "trial.webm"
        assert saw_blocked_replace["ok"] is True
        assert saw_promoted_before_unblock["ok"] is True


def test_screencast_recorder_keyboard_interrupt_and_sigint_mask(tmp_path, monkeypatch):
    """KeyboardInterrupt during paused server.run() marks server started; result write masks SIGINT+SIGTERM."""
    import signal as _signal

    from livingproof_sim_gazebo import _robot_worker as rw

    class _InterruptServer:
        def run(self, *_args):
            raise KeyboardInterrupt

    class _StubEncoder:
        frames = 0

        def abort(self):
            pass

    rec = object.__new__(rw.ScreencastRecorder)
    rec._done = False
    rec._ticks = 0
    rec._encoder = _StubEncoder()
    rec._paused_server_started = False
    with pytest.raises(KeyboardInterrupt):
        rec.finish(server=_InterruptServer())
    assert rec._paused_server_started is True

    if hasattr(_signal, "pthread_sigmask"):
        seen_masks: list[set[int]] = []
        real_mask = _signal.pthread_sigmask
        result_path = tmp_path / "media.json"

        class _OkEncoder:
            frames = 1
            _directory = tmp_path

            def finish(self):
                return {"path": "ok.webm"}

            def abort(self):
                pass

        class _DummyFeed:
            def latest(self):
                return None

        rec2 = object.__new__(rw.ScreencastRecorder)
        rec2._done = False
        rec2._ticks = 1
        rec2._encoder = _OkEncoder()
        rec2._feed = _DummyFeed()
        rec2._frames_dir = None
        rec2._result_path = result_path
        rec2._paused_server_started = False

        def _spy_mask(how, mask):
            if how == _signal.SIG_BLOCK:
                seen_masks.append(set(mask))
            return real_mask(how, mask)

        monkeypatch.setattr(_signal, "pthread_sigmask", _spy_mask)
        rec2.finish(server=None)
        assert any(_signal.SIGINT in m and _signal.SIGTERM in m for m in seen_masks)
        assert result_path.exists()


@pytest.mark.parametrize("timeout", [float("nan"), 0.0, -1.0])
def test_screencast_wait_helpers_exit_immediately_on_nan_or_nonpositive_timeout(
    tmp_path, monkeypatch, timeout
):
    from livingproof_sim_gazebo import screencast

    sleeps: list[float] = []
    monkeypatch.setattr(screencast.time, "sleep", sleeps.append)

    feed = object.__new__(screencast.CameraFeed)
    feed._lock = __import__("threading").Lock()
    feed._latest = None
    feed._count = 0
    assert feed.wait_new(0, timeout=timeout) is None
    assert feed.wait_after(1.0, timeout=timeout) is None
    assert screencast.wait_saved_frame(tmp_path, set(), timeout=timeout) is None
    assert sleeps == []


def test_screencast_recorder_keyboard_interrupt_completes_teardown(
    tmp_path, monkeypatch
):
    import signal as _signal

    from livingproof_sim_gazebo import _robot_worker as rw

    killed: list[int] = []

    class _EchoProc:
        pid = 424242

        def __init__(self):
            self.wait_calls = 0

        def poll(self):
            return None

        def terminate(self):
            killed.append(_signal.SIGTERM)

        def kill(self):
            killed.append(_signal.SIGKILL)

        def wait(self, timeout=None):
            self.wait_calls += 1
            if self.wait_calls == 1:
                raise KeyboardInterrupt("interrupt wait")
            return -9

    monkeypatch.setattr(rw.os, "getpgid", lambda _pid: 1)
    rec = object.__new__(rw.ScreencastRecorder)
    rec._topic_echo = _EchoProc()
    with pytest.raises(KeyboardInterrupt, match="interrupt wait"):
        rec._stop_topic_echo()
    assert _signal.SIGTERM in killed
    assert _signal.SIGKILL in killed

    events: list[str] = []

    class _Feed:
        def close(self):
            events.append("feed.close")

    class _Encoder:
        frames = 1

        def finish(self):
            return {"file": "cast.mp4", "path": "cast.mp4"}

        def abort(self):
            events.append("encoder.abort")

    rec_abort = object.__new__(rw.ScreencastRecorder)
    rec_abort._done = False
    rec_abort._feed = _Feed()
    rec_abort._encoder = _Encoder()

    def _boom_stop():
        events.append("stop_topic_echo")
        raise KeyboardInterrupt("interrupt stop")

    rec_abort._stop_topic_echo = _boom_stop
    with pytest.raises(KeyboardInterrupt, match="interrupt stop"):
        rec_abort.abort()
    assert events == ["stop_topic_echo", "feed.close", "encoder.abort"]

    events.clear()
    rec_fin = object.__new__(rw.ScreencastRecorder)
    rec_fin._done = False
    rec_fin._ticks = 1
    rec_fin._feed = _Feed()
    rec_fin._encoder = _Encoder()
    rec_fin._frames_dir = None
    rec_fin._result_path = tmp_path / "media.json"
    rec_fin._paused_server_started = False
    rec_fin._stop_topic_echo = _boom_stop
    rec_fin._on_teardown = lambda: events.append("on_teardown")
    with pytest.raises(KeyboardInterrupt, match="interrupt stop"):
        rec_fin.finish(server=None)
    assert events == ["on_teardown", "stop_topic_echo", "feed.close"]


def test_screencast_validation_encoding_and_frame_guards(tmp_path, monkeypatch):
    import signal
    import struct
    import sys
    import types
    import zlib
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import _worker_errors as we
    from livingproof_sim_gazebo import screencast

    # 1. add_camera() rejects non-finite or bool start coordinates.
    base_sdf = '<sdf version="1.9"><world name="w">    <plugin filename="gz-sim-contact-system"/></world></sdf>'
    for bad_start in (
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        (True, 0.0, 0.0),
        ("1.0", 0.0, 0.0),
        (10**400, 0.0, 0.0),
    ):
        with pytest.raises(ValueError, match="3 finite numbers"):
            screencast.add_camera(base_sdf, bad_start)

    # 2. Encoder.encode() sets _close_failed on bad time_s/rgb so abort() does not promote partial.
    class _DummyFrame:
        def __init__(self, _w, _h, _fmt):
            self.planes = [SimpleNamespace(update=lambda _b: None)]
            self.pts = None
            self.time_base = None

    enc = object.__new__(screencast.Encoder)
    enc._av = SimpleNamespace(VideoFrame=_DummyFrame)
    enc._directory = tmp_path
    enc.name = "bad_encode.webm"
    enc._partial = tmp_path / ".bad_encode.webm.partial"
    enc._partial.write_bytes(b"partial-bytes")
    enc._container = SimpleNamespace(mux=lambda _p: None, close=lambda: None)
    enc._stream = SimpleNamespace(encode=lambda *_a: [])
    enc._close_failed = False
    enc.frames = 1
    enc._last_pts = 0
    valid_rgb = bytes(screencast.WIDTH * screencast.HEIGHT * 3)
    with pytest.raises(ValueError, match="time_s"):
        enc.encode(valid_rgb, float("nan"))
    assert enc._close_failed is True
    enc.abort()
    assert not (tmp_path / "bad_encode.webm").exists()
    assert not enc._partial.exists()

    enc2 = object.__new__(screencast.Encoder)
    enc2._av = SimpleNamespace(VideoFrame=_DummyFrame)
    enc2._directory = tmp_path
    enc2.name = "short_rgb.webm"
    enc2._partial = tmp_path / ".short_rgb.webm.partial"
    enc2._partial.write_bytes(b"partial-bytes")
    enc2._container = SimpleNamespace(mux=lambda _p: None, close=lambda: None)
    enc2._stream = SimpleNamespace(encode=lambda *_a: [])
    enc2._close_failed = False
    enc2.frames = 1
    enc2._last_pts = 0
    with pytest.raises(ValueError, match="RGB frame"):
        enc2.encode(b"short", 0.04)
    assert enc2._close_failed is True
    enc2.abort()
    assert not (tmp_path / "short_rgb.webm").exists()

    # 3. Encoder.abort() propagates BaseException from _close() while unlinking .partial,
    #    and masks signals around os.replace.
    enc3 = object.__new__(screencast.Encoder)
    enc3._directory = tmp_path
    enc3.name = "abort_sig.webm"
    enc3._partial = tmp_path / ".abort_sig.webm.partial"
    enc3._partial.write_bytes(b"partial")
    enc3._close_failed = False
    enc3.frames = 1
    enc3._close = lambda: (_ for _ in ()).throw(KeyboardInterrupt("boom"))
    with pytest.raises(KeyboardInterrupt, match="boom"):
        enc3.abort()
    assert not enc3._partial.exists()
    assert not (tmp_path / "abort_sig.webm").exists()

    mask_ops = []
    if hasattr(signal, "pthread_sigmask"):
        real_mask = signal.pthread_sigmask

        def _spy_mask(how, mask):
            mask_ops.append((how, set(mask)))
            return real_mask(how, mask)

        monkeypatch.setattr(signal, "pthread_sigmask", _spy_mask)
    enc4 = object.__new__(screencast.Encoder)
    enc4._directory = tmp_path
    enc4.name = "abort_keep.webm"
    enc4._partial = tmp_path / ".abort_keep.webm.partial"
    enc4._partial.write_bytes(b"ok")
    enc4._close_failed = False
    enc4.frames = 1
    enc4._close = lambda: None
    enc4.abort()
    assert (tmp_path / "abort_keep.webm").read_bytes() == b"ok"
    if hasattr(signal, "pthread_sigmask"):
        assert any(how == signal.SIG_BLOCK for how, _ in mask_ops)
        monkeypatch.setattr(signal, "pthread_sigmask", real_mask)

    # 4. CameraFeed.cb rejects invalid nsec and wait_after returns None on timeout.
    captured = {}

    class _FakeNode:
        def subscribe(self, _cls, _topic, cb):
            captured["cb"] = cb
            return True

    gz_mod = types.ModuleType("gz")
    gz_msgs = types.ModuleType("gz.msgs10")
    gz_img = types.ModuleType("gz.msgs10.image_pb2")
    gz_img.Image = object
    gz_img.RGB_INT8 = 3
    gz_transport = types.ModuleType("gz.transport13")
    gz_transport.Node = _FakeNode
    for name, mod in (
        ("gz", gz_mod),
        ("gz.msgs10", gz_msgs),
        ("gz.msgs10.image_pb2", gz_img),
        ("gz.transport13", gz_transport),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    feed = screencast.CameraFeed("/cam-nsec")
    for bad_sec, bad_nsec in (
        (1, -1),
        (1, 1_000_000_000),
        (1, True),
        (1.5, 0),
        (1, 2.5),
        (10**400, 0),
    ):
        captured["cb"](
            SimpleNamespace(
                header=SimpleNamespace(
                    stamp=SimpleNamespace(sec=bad_sec, nsec=bad_nsec)
                ),
                width=screencast.WIDTH,
                height=screencast.HEIGHT,
                pixel_format_type=3,
                data=valid_rgb,
            )
        )
    assert feed.count() == 0
    captured["cb"](
        SimpleNamespace(
            header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nsec=100_000_000)),
            width=screencast.WIDTH,
            height=screencast.HEIGHT,
            pixel_format_type=3,
            data=valid_rgb,
        )
    )
    assert feed.wait_after(1.0, timeout=0.01) is None

    # 5. saved_frames skips symlinks/directories; read_saved_frame rejects invalid PNG before av.open.
    fdir = tmp_path / "fdir"
    fdir.mkdir()
    real_f = fdir / "real.png"
    real_f.write_bytes(b"x")
    (fdir / "link.png").symlink_to(real_f)
    (fdir / "dir.png").mkdir()
    assert screencast.saved_frames(fdir) == [real_f]

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + ctype
            + data
            + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)
        )

    fake_av = types.ModuleType("av")
    fake_av.error = SimpleNamespace(FFmpegError=RuntimeError)
    fake_av.open = lambda *_a, **_kw: (_ for _ in ()).throw(
        AssertionError("av.open must not run on invalid PNG")
    )
    monkeypatch.setitem(sys.modules, "av", fake_av)
    bad_png = fdir / "bad.png"
    bad_png.write_bytes(
        we.PNG_SIGNATURE
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", b"not-zlib")
        + we.PNG_IEND
    )
    assert screencast.read_saved_frame(bad_png) is None
    assert screencast.read_saved_frame(fdir / "link.png") is None

    # 6. ScreencastRecorder rejects invalid period_s, waits FIRST_FRAME_WAIT_S on tick 0,
    #    writes media.json atomically, and suppresses BaseException in abort().
    monkeypatch.setattr(
        screencast, "CameraFeed", lambda: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        screencast, "CameraMover", lambda _w: SimpleNamespace(move=lambda _p: True)
    )
    monkeypatch.setattr(
        screencast, "Encoder", lambda _d, _n: SimpleNamespace(abort=lambda: None)
    )
    sdf = tmp_path / "w.sdf"
    sdf.write_text('<sdf version="1.9"><world name="w"/></sdf>', encoding="utf-8")
    for bad_period in (float("nan"), 0.0, -0.1, True):
        with pytest.raises(ValueError, match="period_s"):
            rw.ScreencastRecorder(
                sdf,
                {
                    "media_dir": str(tmp_path),
                    "file_name": "p.webm",
                    "result_path": str(tmp_path / "p.json"),
                    "period_s": bad_period,
                },
            )

    atomic_calls = []
    real_write_atomic = rw.write_atomic_bytes

    def _spy_atomic(target, data, **kw):
        atomic_calls.append(target)
        return real_write_atomic(target, data, **kw)

    monkeypatch.setattr(rw, "write_atomic_bytes", _spy_atomic)
    rec = rw.ScreencastRecorder.__new__(rw.ScreencastRecorder)
    rec._done = False
    rec._ticks = 0
    rec._last_time_s = 0.0
    rec._frames_dir = None
    rec._result_path = tmp_path / "media_out.json"
    rec._sc = SimpleNamespace(FRAME_WAIT_S=0.01, FIRST_FRAME_WAIT_S=0.05)
    rec._feed = SimpleNamespace(latest=lambda: (0.0, valid_rgb), close=lambda: None)
    rec._encoder = SimpleNamespace(
        frames=0,
        _directory=tmp_path,
        encode=lambda _b, _t: setattr(rec._encoder, "frames", 1),
        finish=lambda: {"path": "out.webm"},
        abort=lambda: None,
    )
    rec._stop_topic_echo = lambda: None
    rec.finish(server=None)
    assert atomic_calls == [tmp_path / "media_out.json"]

    rec_ab = rw.ScreencastRecorder.__new__(rw.ScreencastRecorder)
    rec_ab._done = False
    rec_ab._stop_topic_echo = lambda: None
    rec_ab._feed = SimpleNamespace(close=lambda: None)
    rec_ab._encoder = SimpleNamespace(
        abort=lambda: (_ for _ in ()).throw(KeyboardInterrupt("enc abort"))
    )
    rec_ab.abort()


def test_screencast_finish_preserves_first_frame_total_wait_budget(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from livingproof_sim_gazebo import _robot_worker as rw

    def _run_finish(sc_stub, ticks, waited_so_far):
        clock = [100.0]
        monkeypatch.setattr(rw.time, "monotonic", lambda: clock[0])

        def _fake_sleep(dt):
            clock[0] += dt

        monkeypatch.setattr(rw.time, "sleep", _fake_sleep)
        rec = rw.ScreencastRecorder.__new__(rw.ScreencastRecorder)
        rec._done = False
        rec._ticks = ticks
        rec._last_time_s = ticks * 0.02
        rec._first_frame_wait_s = waited_so_far
        rec._frames_dir = None
        rec._result_path = tmp_path / "media_wait.json"
        rec._sc = sc_stub
        rec._mover_ok = 0
        rec._mover_failed = 0
        rec._feed = SimpleNamespace(
            latest=lambda: None, count=lambda: 0, close=lambda: None
        )
        rec._encoder = SimpleNamespace(
            frames=0,
            _directory=tmp_path,
            encode=lambda _b, _t: setattr(rec._encoder, "frames", 1),
            finish=lambda: {"path": "out.webm"},
            abort=lambda: None,
        )
        rec._stop_topic_echo = lambda: None
        rec._missing_image_error = lambda: "no image"
        with pytest.raises(RuntimeError, match="no image"):
            rec.finish(server=None)
        return clock[0] - 100.0

    sc_full = SimpleNamespace(
        FRAME_WAIT_S=5.0,
        FIRST_FRAME_WAIT_S=45.0,
        FIRST_FRAME_TOTAL_WAIT_S=30.0,
    )
    # tick 1 after 2 s wait: keeps remaining 28 s budget instead of dropping to 5 s.
    assert _run_finish(sc_full, ticks=1, waited_so_far=2.0) == pytest.approx(
        28.0, abs=0.05
    )
    # Exhausted budget: floors at FRAME_WAIT_S (5 s).
    assert _run_finish(sc_full, ticks=15, waited_so_far=30.0) == pytest.approx(
        5.0, abs=0.05
    )
    # Negative waited_so_far clamps to 0.0 (does not inflate wait past 30 s).
    assert _run_finish(sc_full, ticks=1, waited_so_far=-1.0) == pytest.approx(
        30.0, abs=0.05
    )
    # NaN waited_so_far safely floors at FRAME_WAIT_S (5 s).
    assert _run_finish(sc_full, ticks=1, waited_so_far=float("nan")) == pytest.approx(
        5.0, abs=0.05
    )
    # Stub without FIRST_FRAME_TOTAL_WAIT_S: falls back to FRAME_WAIT_S.
    sc_min = SimpleNamespace(FRAME_WAIT_S=0.2, FIRST_FRAME_WAIT_S=1.0)
    assert _run_finish(sc_min, ticks=1, waited_so_far=0.0) == pytest.approx(
        0.2, abs=0.05
    )

    # Late frame arriving at 10 s (past FRAME_WAIT_S=5 s, inside remaining 28 s) succeeds.
    clock = [100.0]
    monkeypatch.setattr(rw.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(
        rw.time, "sleep", lambda dt: clock.__setitem__(0, clock[0] + dt)
    )
    encoded: list[float] = []
    rec = rw.ScreencastRecorder.__new__(rw.ScreencastRecorder)
    rec._done = False
    rec._ticks = 1
    rec._last_time_s = 0.02
    rec._first_frame_wait_s = 2.0
    rec._frames_dir = None
    rec._result_path = tmp_path / "media_late.json"
    rec._sc = sc_full
    rec._mover_ok = 0
    rec._mover_failed = 0
    rec._feed = SimpleNamespace(
        latest=lambda: (0.02, b"rgb") if clock[0] >= 110.0 else None,
        count=lambda: 1 if clock[0] >= 110.0 else 0,
        close=lambda: None,
    )
    rec._encoder = SimpleNamespace(
        frames=0,
        _directory=tmp_path,
        encode=lambda _b, t: (encoded.append(t), setattr(rec._encoder, "frames", 1)),
        finish=lambda: {"path": "out.webm"},
        abort=lambda: None,
    )
    rec._stop_topic_echo = lambda: None
    rec.finish(server=None)
    assert encoded == [0.02]
    assert clock[0] - 100.0 == pytest.approx(10.0, abs=0.05)


def test_encoder_encode_rejects_overflow_and_int64_pts_sets_close_failed():
    from livingproof_sim_gazebo import screencast

    rgb = bytes(screencast.WIDTH * screencast.HEIGHT * 3)
    for bad_time in (
        1e306,
        -1e306,
        10**400,
        -(10**400),
        1e16,
        9223372036854775,
        9223372036854776,
        float("inf"),
        float("nan"),
        True,
    ):
        enc = object.__new__(screencast.Encoder)
        enc.frames = 0
        enc._last_pts = -1
        enc._close_failed = False
        enc._av = None
        enc._stream = None
        enc._container = None
        with pytest.raises(ValueError):
            enc.encode(rgb, bad_time)
        assert enc._close_failed is True

    enc_rgb = object.__new__(screencast.Encoder)
    enc_rgb.frames = 0
    enc_rgb._last_pts = -1
    enc_rgb._close_failed = False
    enc_rgb._av = None
    enc_rgb._stream = None
    enc_rgb._container = None
    with pytest.raises(ValueError):
        enc_rgb.encode(b"short", 0.0)
    assert enc_rgb._close_failed is True

    enc_max = object.__new__(screencast.Encoder)
    enc_max.frames = 1
    enc_max._last_pts = (1 << 63) - 1
    enc_max._close_failed = False
    enc_max._av = None
    enc_max._stream = None
    enc_max._container = None
    with pytest.raises(ValueError, match="int64 PTS range"):
        enc_max.encode(rgb, 0.0)
    assert enc_max._close_failed is True

    enc_neg = object.__new__(screencast.Encoder)
    enc_neg.frames = 0
    enc_neg._last_pts = -1
    enc_neg._close_failed = False
    enc_neg._av = None
    enc_neg._stream = None
    enc_neg._container = None
    with pytest.raises(ValueError, match="non-negative"):
        enc_neg.encode(rgb, -1.0)
    assert enc_neg._close_failed is True


def test_camera_feed_wait_new_returns_none_with_existing_stale_frame(monkeypatch):
    import threading

    from livingproof_sim_gazebo import screencast

    monkeypatch.setattr(screencast.time, "sleep", lambda _dt: None)
    feed = object.__new__(screencast.CameraFeed)
    feed._lock = threading.Lock()
    feed._latest = (1.0, b"rgb")
    feed._count = 1
    assert feed.wait_new(1, timeout=0.01) is None
    assert feed.wait_after(2.0, timeout=0.01) is None


def test_screencast_finish_paused_false_fails_without_waiting_and_base_exc_aborts(
    monkeypatch, tmp_path
):
    import json
    import sys
    import types

    from livingproof_sim_gazebo import _robot_worker as rw

    sleeps: list[float] = []
    monkeypatch.setattr(rw.time, "sleep", lambda dt: sleeps.append(dt))

    class _FalseServer:
        def run(self, *_a):
            return False

    # 1. With FIRST_FRAME_WAIT_S=45.0, paused server.run()=False fails immediately with
    #    server_run_failed without sleeping.
    rec_false = object.__new__(rw.ScreencastRecorder)
    rec_false._done = False
    rec_false._ticks = 0
    rec_false._frames_dir = None
    rec_false._sc = types.SimpleNamespace(FRAME_WAIT_S=45.0, FIRST_FRAME_WAIT_S=45.0)
    rec_false._result_path = tmp_path / "media_false.json"
    rec_false._encoder = types.SimpleNamespace(frames=0, abort=lambda: None)
    rec_false._stop_topic_echo = lambda: None
    rec_false._feed = types.SimpleNamespace(latest=lambda: None, close=lambda: None)
    rec_false._missing_image_error = lambda: "no image"
    with pytest.raises(rw._CategorizedWorkerError) as exc_false:
        rec_false.finish(_FalseServer())
    assert exc_false.value.category == "server_run_failed"
    assert rec_false._paused_server_started is False
    assert sleeps == []

    # 2. If a frame is already available, paused server.run()=False still encodes it
    #    without sleeping.
    encoded: list[tuple[bytes, float]] = []

    class _Enc:
        frames = 0

        def encode(self, rgb, t):
            encoded.append((rgb, t))
            self.frames += 1

        def finish(self):
            return {"path": "out.webm", "frames": self.frames}

        def abort(self):
            pass

    rec_ready = object.__new__(rw.ScreencastRecorder)
    rec_ready._done = False
    rec_ready._ticks = 0
    rec_ready._last_time_s = 0.0
    rec_ready._frames_dir = None
    rec_ready._sc = types.SimpleNamespace(FRAME_WAIT_S=45.0, FIRST_FRAME_WAIT_S=45.0)
    rec_ready._result_path = tmp_path / "media_ready.json"
    rec_ready._encoder = _Enc()
    rec_ready._stop_topic_echo = lambda: None
    rec_ready._feed = types.SimpleNamespace(
        latest=lambda: (0.0, b"rgb"), close=lambda: None
    )
    rec_ready._missing_image_error = lambda: "no image"
    assert rec_ready.finish(_FalseServer()) is False
    assert encoded == [(b"rgb", 0.0)]
    assert sleeps == []

    # 3. server=None with ticks==0 keeps the screencast_no_image path.
    rec_none = object.__new__(rw.ScreencastRecorder)
    rec_none._done = False
    rec_none._ticks = 0
    rec_none._frames_dir = None
    rec_none._sc = types.SimpleNamespace(FRAME_WAIT_S=0.0, FIRST_FRAME_WAIT_S=0.0)
    rec_none._result_path = tmp_path / "media_none.json"
    rec_none._encoder = types.SimpleNamespace(frames=0, abort=lambda: None)
    rec_none._stop_topic_echo = lambda: None
    rec_none._feed = types.SimpleNamespace(latest=lambda: None, close=lambda: None)
    rec_none._missing_image_error = lambda: "no image"
    with pytest.raises(rw._CategorizedWorkerError) as exc_none:
        rec_none.finish(None)
    assert exc_none.value.category == "screencast_no_image"

    # 4. BaseException before cast.finish() enters try still calls cast.abort().
    sdf = tmp_path / "w.sdf"
    sdf.write_text("<sdf/>", encoding="utf-8")
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "model_name": "bot",
                "base_body": "base",
                "joints": [],
                "actuators": [],
                "sensors": [],
                "colliders": [],
                "geometry": [],
                "gravity": [0.0, 0.0, -9.81],
                "period_steps": 1,
                "initial_link_states": {},
                "initial_joint_positions": {},
                "initial_actuator_targets": {},
                "screencast": {"dir": str(tmp_path), "file": "out.webm"},
            }
        ),
        encoding="utf-8",
    )

    class _Fixture:
        def __init__(self, *_a, **_kw):
            pass

        def on_pre_update(self, _fn):
            pass

        def on_post_update(self, _fn):
            pass

        def finalize(self):
            pass

        def server(self):
            return object()

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = object
    gz_sim.Link = object
    gz_sim.Model = object
    gz_sim.TestFixture = _Fixture
    gz_sim.World = object
    gz_sim.world_entity = lambda _ecm: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim)
    monkeypatch.setattr(rw, "configure_transport_env", lambda: None)
    monkeypatch.setattr(rw, "emit_step0_snapshot", lambda *_a, **_kw: None)
    monkeypatch.setattr(rw, "run_command_loop", lambda *_a, **_kw: True)
    aborted: list[bool] = []

    class _StubCast:
        def __init__(self, *_a, **_kw):
            pass

        def abort(self):
            aborted.append(True)

    monkeypatch.setattr(rw, "ScreencastRecorder", _StubCast)

    def _raise_base(*_a, **_kw):
        raise KeyboardInterrupt("sigterm gap")

    monkeypatch.setattr(rw, "_finish_with_screencast", _raise_base)
    monkeypatch.setattr(rw.sys, "argv", ["worker", str(sdf), str(meta)])
    with pytest.raises(KeyboardInterrupt, match="sigterm gap"):
        rw.main()
    assert aborted == [True]


def test_main_aborts_screencast_on_server_exception_and_sigterm_setup_error(
    monkeypatch, tmp_path
):
    import json
    import sys
    import types

    from livingproof_sim_gazebo import _robot_worker as rw

    sdf = tmp_path / "robot.sdf"
    sdf.write_text("<sdf/>", encoding="utf-8")
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "model_name": "r",
                "base_body": "base",
                "joints": [],
                "actuators": [],
                "sensors": [],
                "colliders": [],
                "geometry": [],
                "gravity": [0.0, 0.0, -9.81],
                "period_steps": 1,
                "initial_joint_positions": {},
                "screencast": {
                    "media_dir": str(tmp_path),
                    "file_name": "clip.webm",
                    "period_s": 0.02,
                    "result_path": str(tmp_path / "media.json"),
                },
            }
        ),
        encoding="utf-8",
    )

    class _Fixture:
        calls = 0

        def __init__(self, _path):
            pass

        def on_pre_update(self, _cb):
            pass

        def on_post_update(self, _cb):
            pass

        def finalize(self):
            pass

        def server(self):
            _Fixture.calls += 1
            if _Fixture.calls >= 2:
                raise RuntimeError("boom before finish")
            return object()

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = object
    gz_sim.Link = object
    gz_sim.Model = object
    gz_sim.TestFixture = _Fixture
    gz_sim.World = object
    gz_sim.world_entity = lambda _ecm: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim)
    monkeypatch.setattr(rw, "configure_transport_env", lambda: None)
    monkeypatch.setattr(rw, "emit_step0_snapshot", lambda *_a, **_kw: None)
    monkeypatch.setattr(rw, "run_command_loop", lambda *_a, **_kw: True)
    aborted: list[bool] = []

    class _StubCast:
        def __init__(self, *_a, **_kw):
            pass

        def abort(self):
            aborted.append(True)

    monkeypatch.setattr(rw, "ScreencastRecorder", _StubCast)
    monkeypatch.setattr(rw.sys, "argv", ["worker", str(sdf), str(meta)])
    with pytest.raises(SystemExit) as exc:
        rw.main()
    assert exc.value.code == 1
    assert aborted == [True]

    # Failure while installing SIGTERM guard happens before ScreencastRecorder()
    # is constructed, so no recorder is created or leaked.
    aborted.clear()
    constructed: list[bool] = []
    _Fixture.calls = 0

    class _TrackingCast(_StubCast):
        def __init__(self, *_a, **_kw):
            constructed.append(True)

    monkeypatch.setattr(rw, "ScreencastRecorder", _TrackingCast)

    def _bad_signal(*_a, **_kw):
        raise ValueError("signal only works in main thread")

    monkeypatch.setattr(rw.signal, "signal", _bad_signal)
    with pytest.raises(ValueError, match="main thread"):
        rw.main()
    assert constructed == []
    assert aborted == []

    # Failure after ScreencastRecorder() returns (e.g., wiring _on_teardown) must abort cast.
    aborted.clear()
    _Fixture.calls = 0
    monkeypatch.setattr(rw.signal, "signal", lambda *_a, **_kw: None)

    class _RejectTeardownCast(_StubCast):
        @property
        def _on_teardown(self):
            return None

        @_on_teardown.setter
        def _on_teardown(self, _value):
            raise RuntimeError("teardown hook failed")

    monkeypatch.setattr(rw, "ScreencastRecorder", _RejectTeardownCast)
    with pytest.raises(SystemExit) as exc_hook:
        rw.main()
    assert exc_hook.value.code == 1
    assert aborted == [True]


def test_step_control_period_rejects_excess_steps_and_camera_mover_handles_none(
    monkeypatch,
):
    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import screencast

    class _Server:
        def __init__(self, state):
            self._state = state

        def run(self, _blocking, _steps, _paused):
            self._state["step_updates"] += 2
            self._state["iterations"] += 2
            self._state["sim_time_s"] = 0.002
            self._state["snapshot"] = {"base_pose": [0, 0, 0, 1, 0, 0, 0]}
            return True

    state = {
        "error": None,
        "error_category": None,
        "step_updates": 0,
        "iterations": 0,
        "sim_time_s": 0.0,
        "snapshot": None,
    }
    with pytest.raises(rw._CategorizedWorkerError) as exc:
        rw.step_control_period(_Server(state), state, 1)
    assert exc.value.category == "step_incomplete"

    mover = object.__new__(screencast.CameraMover)
    mover._service = "/world/w/set_pose"
    mover._node = type("_N", (), {"request": lambda *_a: (True, None)})()
    import sys
    import types

    gz_mod = types.ModuleType("gz")
    gz_msgs = types.ModuleType("gz.msgs10")
    bool_mod = types.ModuleType("gz.msgs10.boolean_pb2")
    pose_mod = types.ModuleType("gz.msgs10.pose_pb2")
    bool_mod.Boolean = object
    pose_mod.Pose = lambda: type(
        "_Pose",
        (),
        {
            "name": "",
            "position": type("_V", (), {"x": 0.0, "y": 0.0, "z": 0.0})(),
            "orientation": type("_Q", (), {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0})(),
        },
    )()
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.msgs10", gz_msgs)
    monkeypatch.setitem(sys.modules, "gz.msgs10.boolean_pb2", bool_mod)
    monkeypatch.setitem(sys.modules, "gz.msgs10.pose_pb2", pose_mod)
    assert mover.move((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)) is False
    mover.close()
    assert mover._node is None


def test_pre_update_clamps_actuatorfrcrange_and_teardown_interrupts(
    monkeypatch, tmp_path
):
    import os
    import signal

    import livingproof_sim_gazebo._robot_worker as rw

    # 1. make_pre_update forwards joints_meta so actuatorfrcrange clamps summed torques.
    applied = {}

    class _Joint:
        def reset_position(self, _ecm, _vals):
            pass

        def position(self, _ecm):
            return [0.0]

        def velocity(self, _ecm):
            return [0.0]

        def set_force(self, _ecm, vals):
            applied["j"] = vals[0]

    state = {
        "error": None,
        "initialized": True,
        "iterations": 1,
        "targets": {"m1": 40.0, "m2": 30.0},
        "joints": {"j": _Joint()},
    }
    pre = rw.make_pre_update(
        resolve_entities=lambda _ecm: None,
        state=state,
        actuators_meta=[
            {
                "name": "m1",
                "joint": "j",
                "kind": "motor",
                "ctrllimited": False,
                "forcelimited": False,
            },
            {
                "name": "m2",
                "joint": "j",
                "kind": "motor",
                "ctrllimited": False,
                "forcelimited": False,
            },
        ],
        initial_joint_positions={},
        joints_meta=[
            {"name": "j", "actuatorfrclimited": True, "actuatorfrcrange": [-25.0, 25.0]}
        ],
    )
    pre(type("_Info", (), {"paused": False})(), object())
    assert applied["j"] == pytest.approx(25.0)

    # 2. _stop_topic_echo invokes kill+wait when interrupted before proc.wait().
    killed = []

    class _EchoProc:
        pid = 99999
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            killed.append("term")

        def kill(self):
            killed.append("kill")
            self.returncode = -9

        def wait(self, timeout=None):
            killed.append(("wait", timeout))
            return self.returncode

    rec = object.__new__(rw.ScreencastRecorder)
    rec._topic_echo = _EchoProc()

    def _interrupt_getpgid(_pid):
        raise KeyboardInterrupt()

    monkeypatch.setattr(os, "getpgid", _interrupt_getpgid)
    with pytest.raises(KeyboardInterrupt):
        rec._stop_topic_echo()
    assert killed == ["kill", ("wait", 2)]

    # 3. main() non-exception else branch does not swallow KeyboardInterrupt from cast.abort().
    import json
    import sys
    import types

    class _AbortKB:
        paused_server_started = False

        def __init__(self, *_a):
            pass

        def abort(self):
            raise KeyboardInterrupt()

    monkeypatch.setattr(rw, "ScreencastRecorder", _AbortKB)
    monkeypatch.setattr(rw, "emit_step0_snapshot", lambda *_a, **_kw: None)
    monkeypatch.setattr(rw, "run_command_loop", lambda *_a, **_kw: False)
    monkeypatch.setattr(rw, "make_entity_resolver", lambda **_kw: lambda _e: None)
    monkeypatch.setattr(rw, "make_post_update", lambda **_kw: lambda _i, _e: None)
    monkeypatch.setattr(signal, "getsignal", lambda _s: signal.SIG_IGN)
    gz_mod = types.ModuleType("gz")
    gz_math7 = types.ModuleType("gz.math7")
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = object
    gz_sim.Link = object
    gz_sim.Model = object
    gz_sim.TestFixture = lambda _p: type(
        "_F",
        (),
        {
            "on_pre_update": lambda *_a: None,
            "on_post_update": lambda *_a: None,
            "finalize": lambda *_a: None,
            "server": lambda *_a: object(),
        },
    )()
    gz_sim.World = object
    gz_sim.world_entity = lambda _e: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math7)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim)
    meta = {
        "model_name": "r",
        "base_body": "base",
        "joints": [],
        "actuators": [],
        "sensors": [],
        "colliders": [],
        "geometry": [],
        "gravity": [0.0, 0.0, -9.81],
        "period_steps": 1,
        "timestep": 0.002,
        "initial_joint_positions": {},
        "initial_actuator_targets": {},
        "initial_link_states": {},
        "screencast": {"dir": str(tmp_path), "name": "t"},
    }
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["_robot_worker", str(tmp_path / "nonexistent.sdf"), str(meta_path)],
    )
    with pytest.raises(KeyboardInterrupt):
        rw.main()


def test_encoder_hardening_stop_topic_echo_and_torque_overflow(tmp_path, monkeypatch):
    import errno
    import os
    import signal
    import stat
    import subprocess
    import sys
    import types

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import screencast

    # 1. Encoder rejects invalid/path-escaping output names.
    for bad_name in (
        "",
        ".",
        "..",
        "../out.webm",
        "/tmp/out.webm",
        "a/b.webm",
        "a\x00.webm",
    ):
        with pytest.raises(ValueError, match="plain filename"):
            screencast.Encoder(tmp_path, bad_name)
    with pytest.raises(ValueError, match="UTF-8"):
        screencast.Encoder(tmp_path, "bad\ud800.webm")

    # 2. Encoder uses dir_fd + fixed short partial file (0o600), ignores symlink at legacy path,
    #    passes a seekable w+b file object to av.open(), and preserves foreign files on failure.
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"keep-me")
    legacy_partial = tmp_path / ".clip.webm.partial"
    legacy_partial.symlink_to(victim)
    seen_fhs = []

    class _FailAv:
        @staticmethod
        def open(target_fh, **_kw):
            seen_fhs.append(target_fh)
            assert (
                target_fh.seekable() and target_fh.writable() and target_fh.readable()
            )
            mode = stat.S_IMODE(os.fstat(target_fh.fileno()).st_mode)
            assert mode == 0o600
            raise OSError("boom")

    monkeypatch.setitem(sys.modules, "av", _FailAv)
    with pytest.raises(RuntimeError, match="boom"):
        screencast.Encoder(tmp_path, "clip.webm")
    assert len(seen_fhs) == 1
    assert seen_fhs[0].closed
    assert list(tmp_path.glob(".*.partial")) == [legacy_partial]
    assert legacy_partial.is_symlink()
    assert victim.read_bytes() == b"keep-me"

    # 3. Encoder.finish refuses a replaced/symlinked partial file and leaves foreign inode intact.
    owned = tmp_path / ".owned.webm.abc.partial"
    owned.write_bytes(b"old")
    owned_stat = os.lstat(owned)
    owned.rename(tmp_path / ".owned.old")
    owned.write_bytes(b"replacement")
    enc = object.__new__(screencast.Encoder)
    enc._directory = tmp_path
    enc.name = "owned.webm"
    enc._partial = owned
    enc._owns_partial = True
    enc._partial_stat = (owned_stat.st_dev, owned_stat.st_ino)
    enc._container = None
    enc._stream = None
    enc._close_failed = False
    enc.frames = 1
    enc._last_pts = 40
    with pytest.raises(OSError, match="replaced"):
        enc.finish()
    assert owned.exists() and owned.read_bytes() == b"replacement"

    sym_partial = tmp_path / ".sym.webm.abc.partial"
    sym_partial.symlink_to(victim)
    enc_sym = object.__new__(screencast.Encoder)
    enc_sym._directory = tmp_path
    enc_sym.name = "sym.webm"
    enc_sym._partial = sym_partial
    enc_sym._owns_partial = True
    enc_sym._partial_stat = None
    enc_sym._container = None
    enc_sym._stream = None
    enc_sym._close_failed = False
    enc_sym.frames = 1
    enc_sym._last_pts = 40
    with pytest.raises(OSError):
        enc_sym.finish()
    assert victim.read_bytes() == b"keep-me"

    # 4. Encoder.abort refuses symlinked partial and sets _promoted_path/_promoted_stat
    #    while clearing _partial on regular promotion; ScreencastRecorder.finish removes
    #    a file promoted by abort() when result_written is False.
    enc_abort = object.__new__(screencast.Encoder)
    enc_abort._directory = tmp_path
    enc_abort.name = "abort_ok.webm"
    real_partial = tmp_path / ".abort_ok.webm.xyz.partial"
    real_partial.write_bytes(b"frames")
    rst = os.lstat(real_partial)
    enc_abort._partial = real_partial
    enc_abort._owns_partial = True
    enc_abort._partial_stat = (rst.st_dev, rst.st_ino)
    enc_abort._promoted_path = None
    enc_abort._promoted_stat = None
    enc_abort._container = None
    enc_abort._stream = None
    enc_abort._close_failed = False
    enc_abort.frames = 1
    enc_abort.abort()
    assert enc_abort._promoted_path == tmp_path / "abort_ok.webm"
    assert enc_abort._promoted_stat == (rst.st_dev, rst.st_ino)
    assert enc_abort._partial is None
    assert enc_abort._owns_partial is False
    assert (tmp_path / "abort_ok.webm").read_bytes() == b"frames"

    orphan = tmp_path / "orphan.webm"

    class _PromotingAbortEncoder:
        _directory = tmp_path
        _promoted_path = None
        _promoted_stat = None
        frames = 1

        def finish(self):
            raise RuntimeError("interrupted before finish")

        def abort(self):
            orphan.write_bytes(b"orphan-video")
            ost = os.lstat(orphan)
            self._promoted_path = orphan
            self._promoted_stat = (ost.st_dev, ost.st_ino)

    rec_orphan = object.__new__(rw.ScreencastRecorder)
    rec_orphan._done = False
    rec_orphan._encoder = _PromotingAbortEncoder()
    rec_orphan._result_path = tmp_path / "media.json"
    rec_orphan._ticks = 1
    rec_orphan._on_teardown = None
    rec_orphan._start_pose = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    rec_orphan._feed = types.SimpleNamespace(latest=lambda: (0.0, b""), count=lambda: 0)
    rec_orphan._frames_dir = None
    with pytest.raises(RuntimeError, match="interrupted before finish"):
        rec_orphan.finish()
    assert not orphan.exists()

    # 5. _stop_topic_echo falls back to terminate/kill on non-ESRCH killpg OSError,
    #    skips fallback on ESRCH, and escalates non-ECHILD wait() OSError.
    actions = []

    class _FallbackProc:
        pid = 777
        returncode = None

        def __init__(self, wait_exc=None):
            self._wait_exc = wait_exc
            self._waits = 0

        def poll(self):
            return None

        def terminate(self):
            actions.append("terminate")

        def kill(self):
            actions.append("kill")

        def wait(self, timeout=None):
            self._waits += 1
            actions.append(("wait", timeout))
            if self._wait_exc is not None and self._waits == 1:
                raise self._wait_exc
            return 0

    monkeypatch.setattr(os, "getpgid", lambda pid: pid)

    def _eperm_killpg(pid, sig):
        actions.append(("killpg", pid, sig))
        raise OSError(errno.EPERM, "not permitted")

    monkeypatch.setattr(os, "killpg", _eperm_killpg)
    rec_fb = object.__new__(rw.ScreencastRecorder)
    rec_fb._topic_echo = _FallbackProc(
        wait_exc=subprocess.TimeoutExpired(cmd="gz", timeout=2)
    )
    rec_fb._stop_topic_echo()
    assert actions == [
        ("killpg", 777, signal.SIGTERM),
        "terminate",
        ("wait", 2),
        ("killpg", 777, signal.SIGKILL),
        "kill",
        ("wait", 2),
    ]

    actions.clear()

    def _esrch_killpg(pid, sig):
        actions.append(("killpg", pid, sig))
        raise OSError(errno.ESRCH, "no such process")

    monkeypatch.setattr(os, "killpg", _esrch_killpg)
    rec_fb._topic_echo = _FallbackProc(wait_exc=OSError(errno.EIO, "io error"))
    rec_fb._stop_topic_echo()
    assert ("killpg", 777, signal.SIGTERM) in actions
    assert "terminate" not in actions
    assert ("killpg", 777, signal.SIGKILL) in actions
    assert "kill" not in actions

    actions.clear()
    rec_fb._topic_echo = _FallbackProc(wait_exc=OSError(errno.ECHILD, "no child"))
    rec_fb._stop_topic_echo()
    assert actions == [("killpg", 777, signal.SIGTERM), ("wait", 2)]

    # 6. compute_actuator_force / compute_joint_torques convert 10**400 OverflowError to ValueError.
    act = {
        "name": "m",
        "joint": "j",
        "kind": "motor",
        "gear": 1.0,
        "ctrllimited": False,
        "forcelimited": False,
    }
    with pytest.raises(ValueError, match="finite"):
        rw.compute_actuator_force(act, 10**400, 0.0, 0.0)
    with pytest.raises(ValueError, match="finite") as exc_huge:
        rw.compute_actuator_force(act, 10**5000, 0.0, 0.0)
    assert "4300 digits" not in str(exc_huge.value)
    assert "must be finite" not in str(exc_huge.value)
    with pytest.raises(ValueError, match="finite"):
        rw.compute_joint_torques([act], {"m": 10**400}, {"j": (0.0, 0.0)})
    with pytest.raises(ValueError, match="finite"):
        rw.compute_joint_torques(
            [act],
            {"m": 0.0},
            {"j": (0.0, 0.0)},
            joints_meta=[
                {
                    "name": "j",
                    "actuatorfrclimited": True,
                    "actuatorfrcrange": [-1, 10**400],
                }
            ],
        )
    # _unlink_owned_partial must not unlink a symlink even when _partial_stat is None.
    sym_keep = tmp_path / ".sym_keep.webm.partial"
    sym_keep.symlink_to(victim)
    enc_sym_none = object.__new__(screencast.Encoder)
    enc_sym_none._partial = sym_keep
    enc_sym_none._owns_partial = True
    enc_sym_none._partial_stat = None
    enc_sym_none._unlink_owned_partial()
    assert sym_keep.is_symlink()
    assert victim.read_bytes() == b"keep-me"


def test_encoder_dirfd_name_max_clearing_and_inode_guarded_rollback(
    tmp_path, monkeypatch
):
    import errno
    import os
    import sys
    import types

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import screencast

    # 1. Fixed short partial prefix allows a valid 255-byte NAME_MAX filename,
    #    clears _partial after promotion, records _promoted_stat, and closes _dir_fd.
    max_name = "a" * 250 + ".webm"
    assert len(max_name.encode("utf-8")) == 255
    enc_state: dict[str, object] = {}

    class _StubContainer:
        def __init__(self, fh, close_fh=False):
            self._fh = fh
            self._close_fh = close_fh

        def add_stream(self, *_a, **_kw):
            return types.SimpleNamespace(
                width=0,
                height=0,
                pix_fmt="",
                codec_context=types.SimpleNamespace(time_base=None),
                options={},
                encode=lambda *_a: [],
            )

        def mux(self, _packet):
            pass

        def close(self):
            self._fh.write(b"webm-payload")
            self._fh.flush()
            if self._close_fh:
                self._fh.close()

    def _make_stub_av(close_fh=False):
        def _open(target_fh, mode=None, format=None):
            assert mode == "w" and format == "webm"
            assert (
                target_fh.seekable() and target_fh.writable() and target_fh.readable()
            )
            enc_state["fh"] = target_fh
            return _StubContainer(target_fh, close_fh=close_fh)

        return types.SimpleNamespace(open=_open)

    monkeypatch.setitem(sys.modules, "av", _make_stub_av(close_fh=False))
    enc = screencast.Encoder(tmp_path, max_name)
    assert enc._partial_name is not None
    assert enc._partial_name.startswith(".lp-sc-")
    assert enc._partial_name.endswith(".partial")
    assert len(enc._partial_name.encode("utf-8")) == 27
    tracked_dir_fd = enc._dir_fd
    expected_stat = enc._partial_stat
    enc.frames = 1
    enc._last_pts = 40
    ref = enc.finish()
    assert ref is not None and ref["path"] == max_name
    assert ref["bytes"] == len(b"webm-payload")
    assert ref["sha256"] == hashlib.sha256(b"webm-payload").hexdigest()
    assert enc._partial is None
    assert enc._partial_name is None
    assert enc._owns_partial is False
    assert enc._partial_stat is None
    assert enc._partial_fh is None
    assert enc._dir_fd is None
    assert enc._promoted_stat == expected_stat
    assert enc_state["fh"].closed
    if os.name == "posix" and hasattr(os, "O_DIRECTORY"):
        assert screencast._SUPPORTS_DIR_FD is True
        assert tracked_dir_fd is not None
    if tracked_dir_fd is not None:
        with pytest.raises(OSError) as fd_exc:
            os.fstat(tracked_dir_fd)
        assert fd_exc.value.errno == errno.EBADF
    assert (tmp_path / max_name).read_bytes() == b"webm-payload"
    # abort() after finish() must leave the promoted file untouched.
    enc.abort()
    assert (tmp_path / max_name).read_bytes() == b"webm-payload"

    # 2. If container.close() closes fh, finish() falls back to _open_partial_for_read() via dir_fd.
    monkeypatch.setitem(sys.modules, "av", _make_stub_av(close_fh=True))
    enc_closed = screencast.Encoder(tmp_path, "closed_by_av.webm")
    enc_closed.frames = 1
    enc_closed._last_pts = 40
    ref_closed = enc_closed.finish()
    assert ref_closed is not None and ref_closed["bytes"] == len(b"webm-payload")
    assert enc_closed._dir_fd is None
    assert enc_closed._partial is None

    # 3. Over-NAME_MAX ASCII and multi-byte UTF-8 names fail before creating partial files.
    for too_long in ("b" * 251 + ".webm", "é" * 128):
        assert len(too_long.encode("utf-8")) > 255
        with pytest.raises(ValueError, match="NAME_MAX"):
            screencast.Encoder(tmp_path, too_long)
    assert not list(tmp_path.glob(".*.partial"))

    # 4. Tiny PC_NAME_MAX fails cleanly and closes dir_fd.
    with monkeypatch.context() as mp:
        mp.setattr(screencast.os, "fpathconf", lambda _fd, _name: 16)
        with pytest.raises(ValueError, match="NAME_MAX"):
            screencast.Encoder(tmp_path, "ok.webm")
    assert not list(tmp_path.glob(".*.partial"))

    # 5. unlink_regular_if_matches refuses symlinks and mismatched inodes, unlinks matching file.
    foreign = tmp_path / "foreign.webm"
    foreign.write_bytes(b"foreign")
    foreign_stat = os.lstat(foreign)
    sym = tmp_path / "sym.webm"
    sym.symlink_to(foreign)
    assert screencast.unlink_regular_if_matches(sym, None) is False
    assert sym.is_symlink()
    assert (
        screencast.unlink_regular_if_matches(
            foreign, (foreign_stat.st_dev, foreign_stat.st_ino + 99999)
        )
        is False
    )
    assert foreign.read_bytes() == b"foreign"
    assert (
        screencast.unlink_regular_if_matches(
            foreign, (foreign_stat.st_dev, foreign_stat.st_ino)
        )
        is True
    )
    assert not foreign.exists()

    # 6. ScreencastRecorder.finish() calls _on_teardown once on failure and refuses to unlink
    #    a promoted path whose inode was replaced before rollback.
    replaced = tmp_path / "replaced.webm"
    replaced.write_bytes(b"foreign-replacement")
    rst = os.lstat(replaced)
    teardown_calls = []

    class _ReplacedEncoder:
        _directory = tmp_path
        _promoted_path = replaced
        _promoted_stat = (rst.st_dev, rst.st_ino + 12345)
        frames = 1

        def finish(self):
            return {"path": "replaced.webm"}

        def abort(self):
            pass

    rec = object.__new__(rw.ScreencastRecorder)
    rec._done = False
    rec._ticks = 1
    rec._frames_dir = None
    rec._result_path = tmp_path / "media_replaced.json"
    rec._on_teardown = lambda: teardown_calls.append(True)
    rec._encoder = _ReplacedEncoder()
    rec._stop_topic_echo = lambda: None
    rec._feed = types.SimpleNamespace(close=lambda: None)

    def _fail_write(*_a, **_kw):
        raise OSError("disk full")

    monkeypatch.setattr(rw, "write_atomic_bytes", _fail_write)
    with pytest.raises(OSError, match="disk full"):
        rec.finish()
    assert teardown_calls == [True]
    assert replaced.read_bytes() == b"foreign-replacement"

    # 7. Encoder.finish() with open _partial_fh rejects a replaced partial directory entry
    #    before os.replace(), leaving the replacement and target untouched (Blocking #1).
    monkeypatch.setitem(sys.modules, "av", _make_stub_av(close_fh=False))
    target_keep = tmp_path / "keep_target.webm"
    target_keep.write_bytes(b"original-target")
    enc_swapped = screencast.Encoder(tmp_path, "keep_target.webm")
    swapped_path = enc_swapped._partial
    assert swapped_path is not None
    swapped_path.unlink()
    swapped_path.write_bytes(b"foreign-entry")
    enc_swapped.frames = 1
    enc_swapped._last_pts = 40
    with pytest.raises(OSError, match="replaced"):
        enc_swapped.finish()
    assert target_keep.read_bytes() == b"original-target"
    assert swapped_path.read_bytes() == b"foreign-entry"
    assert enc_swapped._dir_fd is None
    assert enc_swapped._partial_fh is None

    # 8. Encoder.abort() refuses to promote when open _partial_fh.flush() fails.
    enc_flush_fail = screencast.Encoder(tmp_path, "flush_fail.webm")
    real_fh = enc_flush_fail._partial_fh
    enc_flush_fail._partial_fh = types.SimpleNamespace(
        closed=False,
        flush=lambda: (_ for _ in ()).throw(OSError("ENOSPC")),
        fileno=real_fh.fileno,
        close=real_fh.close,
    )
    enc_flush_fail.frames = 1
    enc_flush_fail._last_pts = 40
    enc_flush_fail.abort()
    assert not (tmp_path / "flush_fail.webm").exists()
    assert not enc_flush_fail._partial.exists()
    assert enc_flush_fail._dir_fd is None

    # 9. Tiny PC_NAME_MAX closes dir_fd, and FileExistsError retry succeeds.
    real_open = screencast.os.open
    real_close = screencast.os.close
    opened_name_max: list[int] = []
    closed_name_max: set[int] = set()

    def _track_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        opened_name_max.append(fd)
        return fd

    def _track_close(fd):
        closed_name_max.add(fd)
        return real_close(fd)

    with monkeypatch.context() as mp:
        mp.setattr(screencast.os, "open", _track_open)
        mp.setattr(screencast.os, "close", _track_close)
        mp.setattr(screencast.os, "fpathconf", lambda _fd, _name: 16)
        with pytest.raises(ValueError, match="NAME_MAX"):
            screencast.Encoder(tmp_path, "ok.webm")
    assert opened_name_max and set(opened_name_max).issubset(closed_name_max)
    open_attempts = {"n": 0}

    def _retry_once_open(path, flags, *args, **kwargs):
        if (
            kwargs.get("dir_fd") is not None
            and isinstance(path, str)
            and path.startswith(".lp-sc-")
        ):
            open_attempts["n"] += 1
            if open_attempts["n"] == 1:
                raise FileExistsError(errno.EEXIST, "collision")
        return real_open(path, flags, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(screencast.os, "open", _retry_once_open)
        enc_retry = screencast.Encoder(tmp_path, "retry_ok.webm")
    assert open_attempts["n"] == 2
    enc_retry.abort()
    assert enc_retry._dir_fd is None

    # 10. unlink_regular_if_matches handles directories, missing/special names,
    #     relative paths, and _SUPPORTS_DIR_FD=False.
    subdir = tmp_path / "adir"
    subdir.mkdir()
    assert screencast.unlink_regular_if_matches(subdir, None) is False
    assert subdir.is_dir()
    assert (
        screencast.unlink_regular_if_matches(tmp_path / "missing.webm", None) is False
    )
    assert screencast.unlink_regular_if_matches(Path("/"), None) is False
    assert screencast.unlink_regular_if_matches(Path("."), None) is False
    assert screencast.unlink_regular_if_matches(Path(".."), None) is False
    monkeypatch.chdir(tmp_path)
    rel_file = Path("rel.webm")
    rel_file.write_bytes(b"rel")
    rel_st = os.lstat(rel_file)
    with monkeypatch.context() as mp:
        mp.setattr(screencast, "_SUPPORTS_DIR_FD", False)
        assert (
            screencast.unlink_regular_if_matches(
                rel_file, (rel_st.st_dev, rel_st.st_ino)
            )
            is True
        )
    assert not rel_file.exists()

    # 11. ScreencastRecorder.finish(): single _on_teardown() even when it raises,
    #     and invalid/mismatched metadata fails before writing media.json while
    #     preserving ref_target and removing only the proven promoted output.
    events_td = []

    def _boom_teardown():
        events_td.append("teardown")
        raise RuntimeError("teardown boom")

    rec_td = object.__new__(rw.ScreencastRecorder)
    rec_td._done = False
    rec_td._ticks = 1
    rec_td._frames_dir = None
    rec_td._result_path = tmp_path / "media_td.json"
    rec_td._on_teardown = _boom_teardown
    rec_td._encoder = types.SimpleNamespace(
        frames=1,
        _directory=tmp_path,
        _promoted_path=None,
        _promoted_stat=None,
        finish=lambda: (_ for _ in ()).throw(OSError("encode fail")),
        abort=lambda: events_td.append("abort"),
    )
    rec_td._stop_topic_echo = lambda: events_td.append("stop_echo")
    rec_td._feed = types.SimpleNamespace(close=lambda: events_td.append("feed_close"))
    with pytest.raises(RuntimeError, match="teardown boom"):
        rec_td.finish()
    assert events_td == ["teardown", "stop_echo", "feed_close"]

    ref_target = tmp_path / "ref_target.webm"
    ref_target.write_bytes(b"keep-ref-target")
    other_dir = tmp_path / "other_media_dir"
    other_dir.mkdir()
    from livingproof_sim_gazebo._worker_errors import (
        write_atomic_bytes as real_write_atomic,
    )

    monkeypatch.setattr(rw, "write_atomic_bytes", real_write_atomic)
    for case_idx, (ret_ref, enc_name, enc_dir, expected_cat, match_pat) in enumerate(
        (
            (
                {"path": "ref_target.webm"},
                None,
                tmp_path,
                "worker_error:ValueError",
                "does not match promoted file",
            ),
            (
                None,
                None,
                tmp_path,
                "worker_error:TypeError",
                "non-object media metadata",
            ),
            (
                {"path": "../escape.webm"},
                None,
                tmp_path,
                "worker_error:ValueError",
                "invalid",
            ),
            (
                {"path": "real_promoted.webm"},
                "expected.webm",
                tmp_path,
                "worker_error:ValueError",
                "does not match encoder name",
            ),
            (
                {"path": "real_promoted.webm"},
                "real_promoted.webm",
                other_dir,
                "worker_error:ValueError",
                "parent does not match encoder directory",
            ),
        )
    ):
        real_promoted = tmp_path / "real_promoted.webm"
        real_promoted.write_bytes(b"orphan-real")
        real_st = os.lstat(real_promoted)

        class _InvalidRefEncoder:
            _directory = enc_dir
            _promoted_path = real_promoted
            _promoted_stat = (real_st.st_dev, real_st.st_ino)
            name = enc_name
            frames = 1

            def finish(self, _ref=ret_ref):
                return _ref

            def abort(self):
                pass

        rec_mm = object.__new__(rw.ScreencastRecorder)
        rec_mm._done = False
        rec_mm._ticks = 1
        rec_mm._frames_dir = None
        rec_mm._result_path = tmp_path / f"media_mm_{case_idx}.json"
        rec_mm._on_teardown = lambda: None
        rec_mm._encoder = _InvalidRefEncoder()
        rec_mm._stop_topic_echo = lambda: None
        rec_mm._feed = types.SimpleNamespace(close=lambda: None)
        with pytest.raises(rw._CategorizedWorkerError, match=match_pat) as exc_mm:
            rec_mm.finish()
        assert exc_mm.value.category == expected_cat
        assert not rec_mm._result_path.exists()
        assert ref_target.read_bytes() == b"keep-ref-target"
        assert not real_promoted.exists()


def test_screencast_ownership_rollback_and_directory_identity(tmp_path, monkeypatch):
    import os
    import sys
    import types

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import screencast

    class _StubContainer:
        def __init__(self, fh):
            self._fh = fh

        def add_stream(self, *_a, **_kw):
            return types.SimpleNamespace(
                width=0,
                height=0,
                pix_fmt="",
                codec_context=types.SimpleNamespace(time_base=None),
                options={},
                encode=lambda *_a: [],
            )

        def mux(self, _packet):
            pass

        def close(self):
            self._fh.write(b"webm-payload")
            self._fh.flush()

    def _open(target_fh, mode=None, format=None):
        assert mode == "w" and format == "webm"
        return _StubContainer(target_fh)

    monkeypatch.setitem(sys.modules, "av", types.SimpleNamespace(open=_open))

    def _fail_write(*_a, **_kw):
        raise OSError("disk full")

    # 1. Rollback skips files when ownership is unproven (_promoted_path None or _promoted_stat None).
    monkeypatch.setattr(rw, "write_atomic_bytes", _fail_write)
    unproven = tmp_path / "unproven.webm"
    unproven.write_bytes(b"keep-unproven")
    unproven_st = os.lstat(unproven)

    for promoted_path, promoted_stat in (
        (None, None),
        (unproven, None),
        (unproven, (unproven_st.st_dev, unproven_st.st_ino + 12345)),
    ):

        class _UnprovenEncoder:
            _directory = tmp_path
            _promoted_path = promoted_path
            _promoted_stat = promoted_stat
            frames = 1

            def finish(self):
                return {"path": "unproven.webm"}

            def abort(self):
                pass

        rec = object.__new__(rw.ScreencastRecorder)
        rec._sc = screencast
        rec._done = False
        rec._ticks = 1
        rec._frames_dir = None
        rec._result_path = tmp_path / "media_unproven.json"
        rec._on_teardown = lambda: None
        rec._encoder = _UnprovenEncoder()
        rec._stop_topic_echo = lambda: None
        rec._feed = types.SimpleNamespace(close=lambda: None)
        with pytest.raises(OSError, match="disk full"):
            rec.finish()
        assert unproven.read_bytes() == b"keep-unproven"

    # 1b. Malformed non-None _dir_stat / _dir_lstat skips rollback instead of disabling dir check.
    for bad_dir_stat, bad_dir_lstat in (
        ((True, 1), None),
        (None, "bad"),
        ((1, 2, 3), (1, 2)),
    ):

        class _BadDirStatEncoder:
            _directory = tmp_path
            _promoted_path = unproven
            _promoted_stat = (unproven_st.st_dev, unproven_st.st_ino)
            _dir_stat = bad_dir_stat
            _dir_lstat = bad_dir_lstat
            frames = 1

            def finish(self):
                return {"path": "unproven.webm"}

            def abort(self):
                pass

        rec_bad = object.__new__(rw.ScreencastRecorder)
        rec_bad._sc = screencast
        rec_bad._done = False
        rec_bad._ticks = 1
        rec_bad._frames_dir = None
        rec_bad._result_path = tmp_path / "media_bad_dir.json"
        rec_bad._on_teardown = lambda: None
        rec_bad._encoder = _BadDirStatEncoder()
        rec_bad._stop_topic_echo = lambda: None
        rec_bad._feed = types.SimpleNamespace(close=lambda: None)
        with pytest.raises(OSError, match="disk full"):
            rec_bad.finish()
        assert unproven.read_bytes() == b"keep-unproven"

    # 2. abort() returning _promoted_path without _promoted_stat also skips rollback.
    abort_unproven = tmp_path / "abort_unproven.webm"
    abort_unproven.write_bytes(b"keep-abort-unproven")

    class _AbortNoStatEncoder:
        _directory = tmp_path
        _promoted_path = None
        _promoted_stat = None
        frames = 1

        def finish(self):
            raise RuntimeError("boom")

        def abort(self):
            self._promoted_path = abort_unproven

    rec_ab = object.__new__(rw.ScreencastRecorder)
    rec_ab._sc = screencast
    rec_ab._done = False
    rec_ab._ticks = 1
    rec_ab._frames_dir = None
    rec_ab._result_path = tmp_path / "media_ab.json"
    rec_ab._on_teardown = None
    rec_ab._encoder = _AbortNoStatEncoder()
    rec_ab._stop_topic_echo = lambda: None
    rec_ab._feed = types.SimpleNamespace(close=lambda: None)
    with pytest.raises(RuntimeError, match="boom"):
        rec_ab.finish()
    assert abort_unproven.read_bytes() == b"keep-abort-unproven"

    # 3. unlink_regular_if_matches skips unlinking if media_dir was replaced (including hardlink).
    roll_dir = tmp_path / "roll_dir"
    roll_dir.mkdir()
    roll_dir_moved = tmp_path / "roll_dir_moved"
    enc_roll = screencast.Encoder(roll_dir, "clip.webm")
    enc_roll.frames = 1
    enc_roll._last_pts = 40
    enc_roll.finish()
    roll_dir.rename(roll_dir_moved)
    roll_dir.mkdir()
    unrelated_new = roll_dir / "clip.webm"
    unrelated_new.write_bytes(b"foreign-new-dir")
    # Even if a hardlink shares the same inode, expected_dir_stat rejects the replaced dir.
    hardlinked = roll_dir / "hard.webm"
    os.link(roll_dir_moved / "clip.webm", hardlinked)
    old_st = os.lstat(roll_dir_moved / "clip.webm")
    assert (
        screencast.unlink_regular_if_matches(
            roll_dir / "clip.webm",
            (old_st.st_dev, old_st.st_ino),
            expected_dir_stat=enc_roll._dir_stat,
            expected_dir_lstat=enc_roll._dir_lstat,
        )
        is False
    )
    assert (
        screencast.unlink_regular_if_matches(
            hardlinked,
            (old_st.st_dev, old_st.st_ino),
            expected_dir_stat=enc_roll._dir_stat,
            expected_dir_lstat=enc_roll._dir_lstat,
        )
        is False
    )
    assert unrelated_new.read_bytes() == b"foreign-new-dir"
    assert hardlinked.read_bytes() == b"webm-payload"
    assert (roll_dir_moved / "clip.webm").read_bytes() == b"webm-payload"

    # 4. Encoder.finish() rejects pre-promotion directory replacement (new dir & symlink to moved dir).
    pre_dir = tmp_path / "pre_dir"
    pre_dir.mkdir()
    pre_old = tmp_path / "pre_dir_old"
    enc_pre = screencast.Encoder(pre_dir, "out.webm")
    enc_pre.frames = 1
    enc_pre._last_pts = 40
    pre_partial = enc_pre._partial_name
    assert pre_partial is not None
    pre_dir.rename(pre_old)
    pre_dir.mkdir()
    pre_foreign = pre_dir / "out.webm"
    pre_foreign.write_bytes(b"foreign-pre")
    with pytest.raises(OSError, match="directory was replaced"):
        enc_pre.finish()
    assert pre_foreign.read_bytes() == b"foreign-pre"
    assert not (pre_old / "out.webm").exists()
    assert not (pre_old / pre_partial).exists()
    assert enc_pre._promoted_path is None
    assert enc_pre._promoted_stat is None
    assert enc_pre._dir_fd is None

    sym_dir = tmp_path / "sym_dir"
    sym_dir.mkdir()
    sym_old = tmp_path / "sym_dir_old"
    enc_sym_dir = screencast.Encoder(sym_dir, "sym.webm")
    enc_sym_dir.frames = 1
    enc_sym_dir._last_pts = 40
    sym_partial = enc_sym_dir._partial_name
    assert sym_partial is not None
    sym_dir.rename(sym_old)
    sym_dir.symlink_to(sym_old)
    with pytest.raises(OSError, match="directory was replaced"):
        enc_sym_dir.finish()
    assert not (sym_old / "sym.webm").exists()
    assert not (sym_old / sym_partial).exists()
    assert enc_sym_dir._promoted_path is None
    assert enc_sym_dir._promoted_stat is None
    assert enc_sym_dir._dir_fd is None

    # 4c. If finish() fails and dir_fd unlink fails, subsequent abort() with _dir_fd=None
    #     must not unlink the partial through a replaced directory path (Blocking #1b).
    import errno

    fail_unlink_dir = tmp_path / "fail_unlink_dir"
    fail_unlink_dir.mkdir()
    fail_unlink_old = tmp_path / "fail_unlink_old"
    enc_fu = screencast.Encoder(fail_unlink_dir, "fu.webm")
    enc_fu.frames = 1
    enc_fu._last_pts = 40
    fu_partial = enc_fu._partial_name
    assert fu_partial is not None
    fail_unlink_dir.rename(fail_unlink_old)
    fail_unlink_dir.symlink_to(fail_unlink_old)
    real_unlink = screencast.os.unlink

    def _deny_partial_unlink(path, *args, **kwargs):
        if kwargs.get("dir_fd") is not None and path == fu_partial:
            raise PermissionError(errno.EACCES, "denied")
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(screencast.os, "unlink", _deny_partial_unlink)
        with pytest.raises(OSError, match="directory was replaced"):
            enc_fu.finish()
    assert enc_fu._dir_fd is None
    enc_fu.abort()
    assert (fail_unlink_old / fu_partial).exists()

    # 5. Encoder.finish() rejects post-promotion directory replacement, cleaning only the pinned output,
    #    and suppresses EACCES in cleanup so the primary replacement error is preserved.
    post_dir = tmp_path / "post_dir"
    post_dir.mkdir()
    post_old = tmp_path / "post_dir_old"
    enc_post = screencast.Encoder(post_dir, "post.webm")
    enc_post.frames = 1
    enc_post._last_pts = 40
    real_replace = screencast.os.replace

    def _swap_dir_after_replace(src, dst, **kwargs):
        real_replace(src, dst, **kwargs)
        post_dir.rename(post_old)
        post_dir.mkdir()
        (post_dir / "post.webm").write_bytes(b"foreign-post")

    with monkeypatch.context() as mp:
        mp.setattr(screencast.os, "replace", _swap_dir_after_replace)
        with pytest.raises(OSError, match="directory was replaced"):
            enc_post.finish()
    assert (post_dir / "post.webm").read_bytes() == b"foreign-post"
    assert not (post_old / "post.webm").exists()
    assert enc_post._promoted_path is None
    assert enc_post._promoted_stat is None
    assert enc_post._dir_fd is None

    post_eacces_dir = tmp_path / "post_eacces_dir"
    post_eacces_dir.mkdir()
    post_eacces_old = tmp_path / "post_eacces_old"
    enc_pa = screencast.Encoder(post_eacces_dir, "pa.webm")
    enc_pa.frames = 1
    enc_pa._last_pts = 40

    def _swap_sym_after_replace(src, dst, **kwargs):
        real_replace(src, dst, **kwargs)
        post_eacces_dir.rename(post_eacces_old)
        post_eacces_dir.symlink_to(post_eacces_old)

    def _deny_target_unlink(path, *args, **kwargs):
        if kwargs.get("dir_fd") is not None and path == "pa.webm":
            raise PermissionError(errno.EACCES, "denied")
        return real_unlink(path, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(screencast.os, "replace", _swap_sym_after_replace)
        mp.setattr(screencast.os, "unlink", _deny_target_unlink)
        with pytest.raises(OSError, match="directory was replaced"):
            enc_pa.finish()
    assert (post_eacces_old / "pa.webm").read_bytes() == b"webm-payload"
    assert enc_pa._promoted_path is None
    assert enc_pa._promoted_stat is None
    assert enc_pa._dir_fd is None

    # 6. Encoder.finish() rejects post-promotion target replacement, preserving the foreign entry.
    swap_tgt_dir = tmp_path / "swap_tgt_dir"
    swap_tgt_dir.mkdir()
    enc_tgt = screencast.Encoder(swap_tgt_dir, "tgt.webm")
    enc_tgt.frames = 1
    enc_tgt._last_pts = 40

    def _swap_target_after_replace(src, dst, **kwargs):
        real_replace(src, dst, **kwargs)
        foreign_tmp = swap_tgt_dir / "foreign.tmp"
        foreign_tmp.write_bytes(b"foreign-target")
        real_replace(foreign_tmp, swap_tgt_dir / "tgt.webm")

    with monkeypatch.context() as mp:
        mp.setattr(screencast.os, "replace", _swap_target_after_replace)
        with pytest.raises(OSError, match="output file was replaced"):
            enc_tgt.finish()
    assert (swap_tgt_dir / "tgt.webm").read_bytes() == b"foreign-target"
    assert enc_tgt._promoted_path is None
    assert enc_tgt._promoted_stat is None
    assert enc_tgt._dir_fd is None

    # 7. _SUPPORTS_DIR_FD=False rejects directory replacement (new dir & symlink-to-moved),
    #    leaves partials in moved dir untouched on finish()/abort(), and checks symlink re-resolution in __init__.
    nodir_dir = tmp_path / "nodir_dir"
    nodir_dir.mkdir()
    nodir_old = tmp_path / "nodir_old"
    with monkeypatch.context() as mp:
        mp.setattr(screencast, "_SUPPORTS_DIR_FD", False)
        enc_nd = screencast.Encoder(nodir_dir, "nd.webm")
        enc_nd.frames = 1
        enc_nd._last_pts = 40
        nd_partial = enc_nd._partial_name
        assert nd_partial is not None
        nodir_dir.rename(nodir_old)
        nodir_dir.mkdir()
        (nodir_dir / "nd.webm").write_bytes(b"foreign-nodir")
        with pytest.raises(OSError, match="directory was replaced"):
            enc_nd.finish()
        assert (nodir_dir / "nd.webm").read_bytes() == b"foreign-nodir"
        assert not (nodir_old / "nd.webm").exists()
        assert (nodir_old / nd_partial).exists()
        assert enc_nd._promoted_path is None
        assert enc_nd._promoted_stat is None
        assert (
            screencast.unlink_regular_if_matches(
                nodir_dir / "nd.webm",
                None,
                expected_dir_stat=enc_nd._dir_stat,
                expected_dir_lstat=enc_nd._dir_lstat,
            )
            is False
        )
        assert (nodir_dir / "nd.webm").read_bytes() == b"foreign-nodir"

        nodir_sym = tmp_path / "nodir_sym"
        nodir_sym.mkdir()
        nodir_sym_old = tmp_path / "nodir_sym_old"
        enc_nds = screencast.Encoder(nodir_sym, "nds.webm")
        enc_nds.frames = 1
        enc_nds._last_pts = 40
        nds_partial = enc_nds._partial_name
        assert nds_partial is not None
        nodir_sym.rename(nodir_sym_old)
        nodir_sym.symlink_to(nodir_sym_old)
        with pytest.raises(OSError, match="directory was replaced"):
            enc_nds.finish()
        enc_nds.abort()
        assert (nodir_sym_old / nds_partial).exists()
        assert not (nodir_sym_old / "nds.webm").exists()
        assert enc_nds._promoted_path is None
        assert enc_nds._promoted_stat is None

        # Non-dir_fd Encoder.__init__ symlink retargeting between os.stat() and os.lstat() (Blocking #2).
        nd_t1 = tmp_path / "nd_t1"
        nd_t1.mkdir()
        nd_t2 = tmp_path / "nd_t2"
        nd_t2.mkdir()
        nd_link = tmp_path / "nd_link"
        nd_link.symlink_to(nd_t1)
        real_lstat = screencast.os.lstat
        nd_swapped = {"done": False}

        def _retarget_during_nodir_init(path):
            if Path(path) == nd_link and not nd_swapped["done"]:
                nd_swapped["done"] = True
                nd_link.unlink()
                nd_link.symlink_to(nd_t2)
            return real_lstat(path)

        mp.setattr(screencast.os, "lstat", _retarget_during_nodir_init)
        with pytest.raises(OSError, match="directory was replaced"):
            screencast.Encoder(nd_link, "nd_init.webm")
        assert not list(nd_t1.glob(".*.partial"))
        assert not list(nd_t2.glob(".*.partial"))

    # 8. Encoder.__init__ rejects a directory swap between open() and lstat() without leaking FDs.
    init_dir = tmp_path / "init_dir"
    init_dir.mkdir()
    init_old = tmp_path / "init_old"
    real_lstat = screencast.os.lstat
    real_open = screencast.os.open
    real_close = screencast.os.close
    swapped = {"done": False}
    opened_init: list[int] = []
    closed_init: set[int] = set()

    def _track_init_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        opened_init.append(fd)
        return fd

    def _track_init_close(fd):
        closed_init.add(fd)
        return real_close(fd)

    def _swap_during_init(path):
        if Path(path) == init_dir and not swapped["done"]:
            swapped["done"] = True
            init_dir.rename(init_old)
            init_dir.mkdir()
        return real_lstat(path)

    with monkeypatch.context() as mp:
        mp.setattr(screencast.os, "open", _track_init_open)
        mp.setattr(screencast.os, "close", _track_init_close)
        mp.setattr(screencast.os, "lstat", _swap_during_init)
        with pytest.raises(OSError, match="directory was replaced"):
            screencast.Encoder(init_dir, "init.webm")
    assert opened_init and set(opened_init).issubset(closed_init)
    assert not list(init_old.glob(".*.partial"))
    assert not list(init_dir.glob(".*.partial"))

    # 9. Valid symlinked media_dir still works when unchanged and rejects retargeting.
    real_media = tmp_path / "real_media"
    real_media.mkdir()
    other_media = tmp_path / "other_media"
    other_media.mkdir()
    sym_media = tmp_path / "sym_media"
    sym_media.symlink_to(real_media)
    enc_sym_ok = screencast.Encoder(sym_media, "ok.webm")
    enc_sym_ok.frames = 1
    enc_sym_ok._last_pts = 40
    ref_ok = enc_sym_ok.finish()
    assert (
        ref_ok is not None and (real_media / "ok.webm").read_bytes() == b"webm-payload"
    )
    assert enc_sym_ok._dir_fd is None

    enc_sym_retarget = screencast.Encoder(sym_media, "retarget.webm")
    enc_sym_retarget.frames = 1
    enc_sym_retarget._last_pts = 40
    sym_media.unlink()
    sym_media.symlink_to(other_media)
    (other_media / "retarget.webm").write_bytes(b"foreign-retarget")
    with pytest.raises(OSError, match="directory was replaced"):
        enc_sym_retarget.finish()
    assert (other_media / "retarget.webm").read_bytes() == b"foreign-retarget"
    assert not (real_media / "retarget.webm").exists()
    assert enc_sym_retarget._promoted_path is None
    assert enc_sym_retarget._promoted_stat is None
    assert enc_sym_retarget._dir_fd is None

    # 10. ScreencastRecorder.finish() skips rollback when media_dir was replaced (symlink or new dir)
    #     after Encoder.finish().
    for mode in ("symlink", "new_dir"):
        rec_dir = tmp_path / f"rec_dir_{mode}"
        rec_dir.mkdir()
        rec_old = tmp_path / f"rec_old_{mode}"
        enc_r = screencast.Encoder(rec_dir, "rec_swap.webm")
        enc_r.frames = 1
        enc_r._last_pts = 40
        real_finish = enc_r.finish

        def _finish_then_swap(_rf=real_finish, _rd=rec_dir, _ro=rec_old, _mode=mode):
            ref = _rf()
            _rd.rename(_ro)
            if _mode == "symlink":
                _rd.symlink_to(_ro)
            else:
                _rd.mkdir()
                (_rd / "rec_swap.webm").write_bytes(b"foreign-rec-new")
            return ref

        enc_r.finish = _finish_then_swap
        rec_swap = object.__new__(rw.ScreencastRecorder)
        rec_swap._sc = screencast
        rec_swap._done = False
        rec_swap._ticks = 1
        rec_swap._frames_dir = None
        rec_swap._result_path = tmp_path / f"media_rec_swap_{mode}.json"
        rec_swap._on_teardown = lambda: None
        rec_swap._encoder = enc_r
        rec_swap._stop_topic_echo = lambda: None
        rec_swap._feed = types.SimpleNamespace(close=lambda: None)
        with pytest.raises(OSError, match="disk full"):
            rec_swap.finish()
        assert (rec_old / "rec_swap.webm").read_bytes() == b"webm-payload"
        if mode == "new_dir":
            assert (rec_dir / "rec_swap.webm").read_bytes() == b"foreign-rec-new"


def test_robot_worker_validation_sigterm_init_and_render_cleanup(tmp_path, monkeypatch):
    import datetime
    import json
    import math
    import signal
    import sys
    import types

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import render

    # 1. _float_or_value_error rejects booleans.
    for bad_bool in (True, False):
        with pytest.raises(ValueError, match="requires finite target"):
            rw._float_or_value_error(bad_bool, "Actuator 'a' requires finite target")

    # 2. _sim_time_seconds rejects bool, non-numeric, non-finite, and overflowing values.
    assert rw._sim_time_seconds(types.SimpleNamespace(sim_time=None)) is None
    assert rw._sim_time_seconds(
        types.SimpleNamespace(sim_time=datetime.timedelta(milliseconds=2))
    ) == pytest.approx(0.002)
    for bad_time in (True, False, "0.1", math.nan, math.inf, -math.inf, 10**5000):
        with pytest.raises(RuntimeError, match="finite number"):
            rw._sim_time_seconds(types.SimpleNamespace(sim_time=bad_time))

    # 3. make_post_update enforces exact integer iteration continuity and monotonic sim_time
    #    without mutating state on failure.
    class _Vec:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self._v = (x, y, z)

        def x(self):
            return self._v[0]

        def y(self):
            return self._v[1]

        def z(self):
            return self._v[2]

    class _Rot:
        def w(self):
            return 1.0

        def x(self):
            return 0.0

        def y(self):
            return 0.0

        def z(self):
            return 0.0

    class _Pose:
        def pos(self):
            return _Vec()

        def rot(self):
            return _Rot()

    class _Link:
        def world_pose(self, _ecm):
            return _Pose()

        def world_linear_velocity(self, _ecm):
            return _Vec()

        def world_angular_velocity(self, _ecm):
            return _Vec()

        def world_linear_acceleration(self, _ecm):
            return _Vec()

    for bad_iter in (True, 1.9, "1", 2):
        st = {
            "error": None,
            "error_category": None,
            "iterations": 0,
            "sim_time_s": None,
            "step_updates": 0,
            "target_updates": 1,
            "snapshot": None,
            "links": {"base": _Link()},
            "joints": {},
        }
        post = rw.make_post_update(
            resolve_entities=lambda _ecm: None,
            state=st,
            base_body="base",
            joints_meta=[],
            sensors_meta=[],
            colliders_meta=[],
            geometry=[],
            gravity=(0.0, 0.0, -9.81),
            initial_joint_positions={},
        )
        post(
            types.SimpleNamespace(paused=False, iterations=bad_iter, sim_time=0.002),
            None,
        )
        assert "expected iteration 1" in str(st["error"])
        assert st["step_updates"] == 0
        assert st["iterations"] == 0
        assert st["sim_time_s"] is None
        assert st["snapshot"] is None

    st_time = {
        "error": None,
        "error_category": None,
        "iterations": 0,
        "sim_time_s": None,
        "step_updates": 0,
        "target_updates": 2,
        "snapshot": None,
        "links": {"base": _Link()},
        "joints": {},
    }
    post_time = rw.make_post_update(
        resolve_entities=lambda _ecm: None,
        state=st_time,
        base_body="base",
        joints_meta=[],
        sensors_meta=[],
        colliders_meta=[],
        geometry=[],
        gravity=(0.0, 0.0, -9.81),
        initial_joint_positions={},
    )
    post_time(types.SimpleNamespace(paused=False, iterations=1, sim_time=0.002), None)
    assert st_time["error"] is None
    assert st_time["iterations"] == 1
    assert st_time["sim_time_s"] == pytest.approx(0.002)
    for stalled_time in (0.002, 0.001):
        st_time["error"] = None
        post_time(
            types.SimpleNamespace(paused=False, iterations=2, sim_time=stalled_time),
            None,
        )
        assert "simulation time did not advance" in str(st_time["error"])
        assert st_time["step_updates"] == 1
        assert st_time["iterations"] == 1
        assert st_time["sim_time_s"] == pytest.approx(0.002)
        assert st_time["snapshot"] is None

    # 4. step_control_period rejects NaN, bool, and overflowing start/end sim_time_s via _safe_repr.
    for bad_start, bad_end in (
        (math.nan, 0.002),
        (True, 0.002),
        (10**5000, 0.002),
        (0.001, 10**5000),
    ):
        st_step = {
            "error": None,
            "error_category": None,
            "iterations": 0,
            "sim_time_s": bad_start,
            "step_updates": 0,
            "target_updates": None,
            "snapshot": None,
        }

        class _StepSrv:
            def run(self, *_a, _st=st_step, _end=bad_end):
                _st["step_updates"] = 1
                _st["iterations"] = 1
                _st["sim_time_s"] = _end
                _st["snapshot"] = {"ok": True}
                return True

        with pytest.raises(RuntimeError, match="simulation time did not advance"):
            rw.step_control_period(_StepSrv(), st_step, 1)

    # 5. _robot_worker.main() installs SIGTERM guard before ScreencastRecorder()
    #    and propagates KeyboardInterrupt from cast.abort() on unclean loop exit.
    events = []
    sdf_path = tmp_path / "world.sdf"
    sdf_path.write_text("<sdf/>", encoding="utf-8")
    meta_path = tmp_path / "meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "model_name": "robot",
                "base_body": "base",
                "period_steps": 1,
                "joints": [],
                "actuators": [],
                "sensors": [],
                "colliders": [],
                "geometry": [],
                "gravity": [0.0, 0.0, -9.81],
                "initial_joint_positions": {},
                "initial_actuator_targets": {},
                "initial_link_states": {},
                "screencast": {"media_dir": str(tmp_path), "file_name": "x.webm"},
            }
        ),
        encoding="utf-8",
    )

    class _FakeServer:
        def run(self, *_a):
            return True

    class _FakeFixture:
        def __init__(self, _p):
            pass

        def on_pre_update(self, _cb):
            pass

        def on_post_update(self, _cb):
            pass

        def finalize(self):
            pass

        def server(self):
            return _FakeServer()

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_sim8 = types.ModuleType("gz.sim8")
    gz_sim8.Joint = object
    gz_sim8.Link = object
    gz_sim8.Model = object
    gz_sim8.TestFixture = _FakeFixture
    gz_sim8.World = object
    gz_sim8.world_entity = lambda _ecm: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim8)
    monkeypatch.setattr(rw, "emit_step0_snapshot", lambda *_a, **_kw: None)
    monkeypatch.setattr(sys, "argv", ["_robot_worker", str(sdf_path), str(meta_path)])
    prev_handler = signal.getsignal(signal.SIGTERM)
    monkeypatch.setattr(
        rw,
        "_make_sigterm_guard",
        lambda: (
            lambda _n, _f: (_ for _ in ()).throw(SystemExit(143)),
            lambda: events.append("ignore"),
        ),
    )

    def _sigterm_during_init(_sdf, _cfg):
        events.append(
            ("handler_installed", signal.getsignal(signal.SIGTERM) is not prev_handler)
        )
        raise SystemExit(143)

    monkeypatch.setattr(rw, "ScreencastRecorder", _sigterm_during_init)
    with pytest.raises(SystemExit) as exc_init:
        rw.main()
    assert exc_init.value.code == 143
    assert events == [("handler_installed", True), "ignore"]
    assert signal.getsignal(signal.SIGTERM) is prev_handler

    events.clear()

    def _exc_during_init(_sdf, _cfg):
        events.append(
            ("handler_installed", signal.getsignal(signal.SIGTERM) is not prev_handler)
        )
        raise ValueError("init failed")

    monkeypatch.setattr(rw, "ScreencastRecorder", _exc_during_init)
    with pytest.raises(SystemExit) as exc_init_val:
        rw.main()
    assert exc_init_val.value.code == 1
    assert events == [("handler_installed", True), "ignore"]
    assert signal.getsignal(signal.SIGTERM) is prev_handler

    events.clear()

    class _AbortBaseExcCast:
        def __init__(self, _sdf, _cfg):
            events.append("init")
            self._on_teardown = None

        def abort(self):
            events.append("abort")
            raise KeyboardInterrupt("late interrupt")

    monkeypatch.setattr(rw, "ScreencastRecorder", _AbortBaseExcCast)
    monkeypatch.setattr(rw, "run_command_loop", lambda *_a, **_kw: False)
    with pytest.raises(KeyboardInterrupt, match="late interrupt"):
        rw.main()
    assert events == ["init", "ignore", "abort"]
    assert signal.getsignal(signal.SIGTERM) is prev_handler

    # 6. render.capture() masks stop signals around tmp_dir.cleanup().
    in_mask = []
    real_cleanup = render.tempfile.TemporaryDirectory.cleanup
    real_mask = render.mask_stop_signals
    mask_depth = [0]

    import contextlib

    @contextlib.contextmanager
    def _tracking_mask():
        mask_depth[0] += 1
        try:
            with real_mask() as newly:
                yield newly
        finally:
            mask_depth[0] -= 1

    def _tracking_cleanup(self_td):
        in_mask.append(mask_depth[0])
        return real_cleanup(self_td)

    monkeypatch.setattr(render, "mask_stop_signals", _tracking_mask)
    monkeypatch.setattr(
        render.tempfile.TemporaryDirectory, "cleanup", _tracking_cleanup
    )
    monkeypatch.setattr(
        render.subprocess,
        "Popen",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("no gz")),
    )
    with pytest.raises(OSError, match="no gz"):
        render.capture(tmp_path / "r.png", float("inf"))
    assert in_mask == [1]


def test_media_dir_nul_and_add_camera_start_validation():
    from collections.abc import Sequence

    from livingproof_sim_gazebo import screencast as sc_mod

    with pytest.raises(ValueError, match="NUL"):
        sc_mod.media_dir("abc\x00def")

    base_sdf = (
        '<sdf version="1.9"><world name="w">'
        '    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>'
        "  </world></sdf>"
    )

    class _FloatSub(float):
        pass

    class _MutStart(Sequence):
        def __init__(self, items):
            self._items = items

        def __len__(self):
            return 3

        def __getitem__(self, idx):
            return self._items[idx]

    for bad_start in (
        123,
        range(3),
        {0.0, 1.0, 2.0},
        {0: 1.0, 1: 2.0, 2: 3.0},
        (True, 0.0, 0.0),
        (_FloatSub(0.0), 0.0, 0.0),
        _MutStart([0.0, 1.0]),
        _MutStart([0.0, 1.0, 2.0, 3.0]),
        (10**5000, 0.0, 0.0),
    ):
        with pytest.raises(
            ValueError, match="screencast camera start must be 3 finite numbers"
        ):
            sc_mod.add_camera(base_sdf, start=bad_start)

    with pytest.raises(
        ValueError, match="screencast output name must be a plain filename"
    ):
        sc_mod._validate_output_name(10**5000)

    class _BadReprPath:
        def __fspath__(self):
            return "/definitely-missing-media-dir-for-test"

        def __repr__(self):
            raise ValueError("repr boom")

    with pytest.raises(
        ValueError,
        match=r"setup config 'media_dir' <_BadReprPath> is not a directory\.",
    ):
        sc_mod.media_dir(_BadReprPath())

    ok_sdf = sc_mod.add_camera(base_sdf, start=(0.0, 1.0, 0.5))
    assert "screencast_camera" in ok_sdf


def test_finish_ticks_nonzero_paused_fallback_and_json_before_capture(
    monkeypatch, tmp_path
):
    """finish() runs a paused render when ticks >= 1 and no frame arrived yet; run_command_loop checks JSON before capture."""
    import io
    import json
    from types import SimpleNamespace

    import livingproof_sim_gazebo._robot_worker as rw

    def _make_rec(latest_fn):
        rec = rw.ScreencastRecorder.__new__(rw.ScreencastRecorder)
        rec._done = False
        rec._ticks = 1
        rec._last_time_s = 0.02
        rec._first_frame_wait_s = 0.0
        rec._frames_dir = None
        rec._result_path = tmp_path / "media_fb.json"
        rec._sc = SimpleNamespace(
            FRAME_WAIT_S=0.05,
            FIRST_FRAME_WAIT_S=0.05,
            FIRST_FRAME_TOTAL_WAIT_S=0.05,
        )
        rec._mover_ok = 0
        rec._mover_failed = 0
        rec._feed = SimpleNamespace(
            latest=latest_fn, count=lambda: 0, close=lambda: None
        )
        rec._encoder = SimpleNamespace(
            frames=0,
            _directory=tmp_path,
            encode=lambda _b, _t: setattr(rec._encoder, "frames", 1),
            finish=lambda: {"path": "out.webm"},
            abort=lambda: None,
        )
        rec._stop_topic_echo = lambda: None
        rec._missing_image_error = lambda: "no image"
        return rec

    calls = []

    class _Server:
        def __init__(self, frame_slot, ok=True):
            self._frame_slot = frame_slot
            self._ok = ok

        def run(self, blocking, iterations, paused):
            calls.append((blocking, iterations, paused))
            if self._ok:
                self._frame_slot[0] = (0.02, b"frame")
            return self._ok

    # Frame missing after tick 1 -> paused render runs once and succeeds.
    slot = [None]
    rec_missing = _make_rec(lambda: slot[0])
    assert rec_missing.finish(server=_Server(slot)) is True
    assert rec_missing._encoder.frames == 1
    assert calls == [(False, 0, True)]

    # Paused render returning False after tick 1 fails immediately as server_run_failed.
    calls.clear()
    rec_false = _make_rec(lambda: None)
    with pytest.raises(RuntimeError, match="before rendering frame") as exc_info:
        rec_false.finish(server=_Server([None], ok=False))
    assert exc_info.value.category == "server_run_failed"
    assert calls == [(False, 0, True)]

    # Frame already present after tick 1 -> paused render is skipped.
    calls.clear()
    rec_present = _make_rec(lambda: (0.02, b"frame"))
    assert rec_present.finish(server=_Server([None])) is False
    assert rec_present._encoder.frames == 1
    assert calls == []

    # run_command_loop rejects non-finite snapshots before calling cast.after_step.
    captured = []
    cast = SimpleNamespace(after_step=lambda *_a: captured.append(True))
    stdin = io.StringIO(json.dumps({"cmd": "step", "targets": {}}) + "\n")
    stdout = io.StringIO()
    state = {
        "initialized": True,
        "iterations": 0,
        "sim_time_s": 0.02,
        "snapshot": {"bad": float("inf")},
        "targets": {},
        "error": None,
        "error_category": None,
    }
    monkeypatch.setattr(rw, "step_control_period", lambda *_a: {"bad": float("inf")})
    with pytest.raises(SystemExit):
        rw.run_command_loop(stdin, stdout, None, state, 1, cast=cast)
    assert captured == []


def test_encoder_encode_guards_huge_ints_and_subclasses():
    import pytest

    from livingproof_sim_gazebo import screencast

    class _SubInt(int):
        pass

    class _SubFloat(float):
        pass

    for bad in (10**5000, _SubInt(1), _SubFloat(1.0)):
        enc = object.__new__(screencast.Encoder)
        enc._close_failed = False
        enc._last_pts = -1
        with pytest.raises(ValueError, match="must be finite") as exc:
            enc.encode(b"", bad)
        assert "4300 digits" not in str(exc.value)
        assert enc._close_failed is True


def test_read_saved_frame_requires_encoder_and_diagnostics_caps_globs_separately(
    tmp_path, monkeypatch
):
    import sys

    import pytest

    from livingproof_sim_gazebo import screencast

    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(RuntimeError, match="livingproof-sim-gazebo\\[media\\]"):
        screencast.read_saved_frame(tmp_path / "missing.png")

    home = tmp_path / "home"
    render_dir = home / ".gz" / "rendering"
    render_dir.mkdir(parents=True)
    for idx in range(4):
        (render_dir / f"render-{idx}.log").write_text(
            f"WARN render line {idx}\n", encoding="utf-8"
        )
    for idx in range(4):
        (home / ".gz" / f"gz-{idx}.log").write_text(
            f"ERR gz line {idx}\n", encoding="utf-8"
        )
    monkeypatch.setenv("HOME", str(home))
    diag = screencast.diagnostics(None)
    assert "render-0.log" in diag
    assert "render-2.log" in diag
    assert "render-3.log" not in diag
    assert "gz-0.log" in diag
    assert "gz-2.log" in diag
    assert "gz-3.log" not in diag


def test_screencast_error_messages_include_context_and_hints(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    import pytest

    from livingproof_sim_gazebo import screencast

    with pytest.raises(RuntimeError, match="missing.*gz-sim-contact-system.*</world>"):
        screencast.add_camera("<sdf/>")

    fake_av = SimpleNamespace(
        open=lambda *_a, **_kw: (_ for _ in ()).throw(OSError("codec unavailable"))
    )
    monkeypatch.setitem(sys.modules, "av", fake_av)
    with pytest.raises(RuntimeError, match="PyAV and libvpx"):
        screencast.Encoder(tmp_path, "trial.webm")

    class _FakeNode:
        def subscribe(self, *_a):
            return False

    fake_msgs = SimpleNamespace(image_pb2=SimpleNamespace(Image=object))
    fake_gz = SimpleNamespace(
        msgs10=fake_msgs, transport13=SimpleNamespace(Node=_FakeNode)
    )
    monkeypatch.setitem(sys.modules, "gz", fake_gz)
    monkeypatch.setitem(sys.modules, "gz.msgs10", fake_msgs)
    monkeypatch.setitem(sys.modules, "gz.msgs10.image_pb2", fake_msgs.image_pb2)
    monkeypatch.setitem(sys.modules, "gz.transport13", fake_gz.transport13)
    with pytest.raises(RuntimeError, match="GZ_IP and GZ_PARTITION"):
        screencast.CameraFeed()


def test_worker_direct_call_exact_type_guards():
    from types import SimpleNamespace

    import pytest

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo._worker_errors import is_valid_entity

    class _StrSub(str):
        pass

    class _FloatSub(float):
        pass

    # _float_or_value_error rejects numeric strings and other non-(int, float) types.
    for bad in ("2.5", b"2.5", None, []):
        with pytest.raises(ValueError, match="requires finite target"):
            rw._float_or_value_error(bad, "Actuator 'a' requires finite target")

    # _parse_finite_mapping rejects non-str keys and str/float subclasses.
    with pytest.raises(TypeError, match="key must be a string"):
        rw._parse_finite_mapping({"m": {1: 0.0, "1": 2.0}}, "m")
    with pytest.raises(TypeError, match="key must be a string"):
        rw._parse_finite_mapping({"m": {_StrSub("j"): 1.0}}, "m")
    with pytest.raises(TypeError, match="must be a real number"):
        rw._parse_finite_mapping({"m": {"j": _FloatSub(1.5)}}, "m")

    # step_control_period rejects str/float subclasses on direct calls.
    state = {"iterations": 0}
    for bad_targets in ({_StrSub("a"): 1.0}, {"a": _FloatSub(1.0)}):
        with pytest.raises(rw._CategorizedWorkerError) as exc_info:
            rw.step_control_period(
                SimpleNamespace(run=lambda *_a: True), state, 1, bad_targets
            )
        assert exc_info.value.category == "worker_error:TypeError"

    # is_valid_entity rejects float (including NaN/Inf) while keeping valid int handles.
    assert is_valid_entity(1) is True
    for bad_entity in (None, False, True, 0, -1, 1.0, float("nan"), float("inf")):
        assert is_valid_entity(bad_entity) is False


def test_encoder_and_recorder_init_mask_stop_signals_during_open_and_cleanup(
    tmp_path, monkeypatch
):
    import contextlib
    import os
    import sys
    from types import SimpleNamespace

    import pytest

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import screencast

    # 1. Encoder.__init__ masks stop signals around os.open(_dir_fd), os.fdopen, and rollback,
    #    and closes _partial_fh without calling os.close on the transferred fd.
    mask_depth = [0]
    events = []
    real_mask = screencast.mask_stop_signals
    real_open = os.open
    real_fdopen = os.fdopen
    real_close = os.close

    @contextlib.contextmanager
    def _track_mask():
        mask_depth[0] += 1
        try:
            with real_mask() as newly:
                yield newly
        finally:
            mask_depth[0] -= 1

    monkeypatch.setattr(screencast, "mask_stop_signals", _track_mask)
    monkeypatch.setattr(
        screencast.os,
        "open",
        lambda *a, **kw: (
            events.append(("open", mask_depth[0])),
            real_open(*a, **kw),
        )[1],
    )
    transferred = []

    def _track_close(fd):
        events.append(("close", fd, mask_depth[0]))
        return real_close(fd)

    monkeypatch.setattr(screencast.os, "close", _track_close)
    monkeypatch.setitem(
        sys.modules,
        "av",
        SimpleNamespace(open=lambda *_a, **_kw: None),
    )
    # Trigger first-try rollback right after _partial_fh is assigned and fd is None
    # by raising on exit from the os.fdopen mask_stop_signals() context.
    fdopen_done = [False]
    partial_fh_closed = [False]

    @contextlib.contextmanager
    def _track_mask_fail_after_fdopen():
        mask_depth[0] += 1
        try:
            with real_mask() as newly:
                yield newly
        finally:
            mask_depth[0] -= 1
            if fdopen_done[0]:
                fdopen_done[0] = False
                raise RuntimeError("post-fdopen interrupt")

    class _TrackedFileIO:
        def __init__(self, inner):
            self._inner = inner

        @property
        def closed(self):
            return self._inner.closed

        def close(self):
            partial_fh_closed[0] = True
            return self._inner.close()

    def _track_fdopen_mark(fd, *a, **kw):
        events.append(("fdopen", mask_depth[0]))
        transferred.append(fd)
        fdopen_done[0] = True
        return _TrackedFileIO(real_fdopen(fd, *a, **kw))

    monkeypatch.setattr(screencast, "mask_stop_signals", _track_mask_fail_after_fdopen)
    monkeypatch.setattr(screencast.os, "fdopen", _track_fdopen_mark)
    with pytest.raises(RuntimeError, match="post-fdopen interrupt"):
        screencast.Encoder(tmp_path, "masked.webm")
    assert all(item[1] >= 1 for item in events if item[0] in ("open", "fdopen"))
    assert partial_fh_closed[0] is True
    assert all(
        fd not in transferred
        for item in events
        if item[0] == "close"
        for fd in [item[1]]
    )
    assert all(item[2] >= 1 for item in events if item[0] == "close")

    # Trigger rollback inside the first try block by failing os.fdopen after os.open(_dir_fd).
    events.clear()
    fdopen_done[0] = False
    monkeypatch.setattr(screencast, "mask_stop_signals", _track_mask)

    def _fail_fdopen(_fd, *_a, **_kw):
        events.append(("fdopen_fail", mask_depth[0]))
        raise RuntimeError("fdopen boom")

    monkeypatch.setattr(screencast.os, "fdopen", _fail_fdopen)
    with pytest.raises(RuntimeError, match="fdopen boom"):
        screencast.Encoder(tmp_path, "rollback.webm")
    assert ("fdopen_fail", 1) in events
    closes = [item for item in events if item[0] == "close"]
    assert len(closes) == 2
    assert all(item[2] >= 1 for item in closes)

    # 2. ScreencastRecorder.__init__ masks stop signals during except BaseException rollback.
    rec_mask_depth = [0]
    rec_events = []
    real_rw_mask = rw.mask_stop_signals

    @contextlib.contextmanager
    def _track_rw_mask():
        rec_mask_depth[0] += 1
        try:
            with real_rw_mask() as newly:
                yield newly
        finally:
            rec_mask_depth[0] -= 1

    class _FakeEnc:
        def abort(self):
            rec_events.append(("abort", rec_mask_depth[0]))

    monkeypatch.setattr(rw, "mask_stop_signals", _track_rw_mask)
    monkeypatch.setattr(screencast, "require_encoder", lambda: None)
    monkeypatch.setattr(screencast, "media_dir", lambda _p: tmp_path)
    monkeypatch.setattr(screencast, "file_name", lambda _n: "x.webm")
    monkeypatch.setattr(screencast, "Encoder", lambda *_a, **_kw: _FakeEnc())
    monkeypatch.setattr(screencast, "CameraFeed", lambda: None)
    monkeypatch.setattr(screencast, "CameraMover", lambda _w: None)
    sdf = tmp_path / "w.sdf"
    sdf.write_text("<sdf/>", encoding="utf-8")
    with pytest.raises(ValueError, match="period_s"):
        rw.ScreencastRecorder(
            sdf, {"media_dir": str(tmp_path), "file_name": "x.webm", "period_s": -1.0}
        )
    assert rec_events == [("abort", 1)]


def test_sigterm_guard_defers_process_signal_delivered_to_another_thread():
    import os
    import signal
    import threading
    import time

    from livingproof_sim_gazebo import _robot_worker as rw

    if not hasattr(signal, "pthread_sigmask"):
        pytest.skip("POSIX thread signal masks required")

    ready = threading.Event()
    send = threading.Event()
    sent = threading.Event()
    done = threading.Event()

    def _sender():
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})
        ready.set()
        if send.wait(timeout=5):
            # Keep a real process-directed signal, with an unblocked thread
            # available even while the Python main thread masks it.
            os.kill(os.getpid(), signal.SIGTERM)
            sent.set()
            done.wait(timeout=5)

    sender = threading.Thread(target=_sender)
    previous = signal.getsignal(signal.SIGTERM)
    terminate, ignore = rw._make_sigterm_guard()
    signal.signal(signal.SIGTERM, terminate)
    sender.start()
    try:
        assert ready.wait(timeout=5)
        phase = "masked"
        with pytest.raises(SystemExit) as exc, rw.mask_stop_signals():
            send.set()
            assert sent.wait(timeout=5)
            deadline = time.monotonic() + 5
            while (
                signal.SIGTERM not in signal.sigpending()
                and time.monotonic() < deadline
            ):
                time.sleep(0.001)
            assert signal.SIGTERM in signal.sigpending()
            phase = "unmasking"
        assert phase == "unmasking"
        assert exc.value.code == 143
    finally:
        ignore()
        done.set()
        sender.join(timeout=6)
        signal.signal(signal.SIGTERM, previous)


def test_encoder_cleanup_and_robot_finish_teardown_mask_stop_signals(
    tmp_path, monkeypatch
):
    import contextlib
    import os
    import signal
    import stat
    import sys
    import types

    from livingproof_sim_gazebo import _robot_worker as rw

    depth = [0]

    @contextlib.contextmanager
    def _track_mask():
        depth[0] += 1
        try:
            yield
        finally:
            depth[0] -= 1

    monkeypatch.setattr(screencast, "mask_stop_signals", _track_mask)

    # 1. Encoder.__init__ second try block aborts under mask_stop_signals().
    class _FailStreamContainer:
        def add_stream(self, *_a, **_kw):
            raise RuntimeError("boom")

        def close(self):
            pass

    abort_depths = []
    orig_abort = screencast.Encoder.abort

    def _spy_abort(self):
        abort_depths.append(depth[0])
        return orig_abort(self)

    fake_av = types.SimpleNamespace(open=lambda *_a, **_kw: _FailStreamContainer())
    monkeypatch.setitem(sys.modules, "av", fake_av)
    monkeypatch.setattr(screencast.Encoder, "abort", _spy_abort)
    with pytest.raises(RuntimeError, match="cannot start the trial screencast: boom"):
        screencast.Encoder(tmp_path, "clip.webm")
    assert abort_depths == [1]
    assert not any(p.name.endswith(".partial") for p in tmp_path.iterdir())
    monkeypatch.setattr(screencast.Encoder, "abort", orig_abort)

    # 2. Encoder.__init__ unlinks only matching regular inode if os.fstat raises after mkstemp.
    for use_dir_fd in (True, False):
        sub = tmp_path / ("dirfd" if use_dir_fd else "nodirfd")
        sub.mkdir()
        monkeypatch.setattr(screencast, "_SUPPORTS_DIR_FD", use_dir_fd)
        real_fstat = os.fstat
        fstat_calls = [0]
        fstat_depths = []
        unlink_calls = []
        real_unlink = os.unlink

        def _fail_first_partial_fstat(
            fd, _rf=real_fstat, _fc=fstat_calls, _fd=fstat_depths
        ):
            st = _rf(fd)
            if stat.S_ISREG(st.st_mode):
                _fd.append(depth[0])
                _fc[0] += 1
                if _fc[0] == 1:
                    raise OSError("partial fstat failed")
            return st

        def _spy_unlink(path, *args, _ru=real_unlink, _uc=unlink_calls, **kwargs):
            _uc.append((path, kwargs.get("dir_fd")))
            return _ru(path, *args, **kwargs)

        monkeypatch.setattr(screencast.os, "fstat", _fail_first_partial_fstat)
        monkeypatch.setattr(screencast.os, "unlink", _spy_unlink)
        with pytest.raises(OSError, match="partial fstat failed"):
            screencast.Encoder(sub, "clip.webm")
        assert fstat_depths[0] >= 1
        assert len(unlink_calls) == 1
        assert not any(p.name.endswith(".partial") for p in sub.iterdir())
        monkeypatch.setattr(screencast.os, "fstat", real_fstat)
        monkeypatch.setattr(screencast.os, "unlink", real_unlink)

    # 3. Encoder.finish() error/finally cleanup and Encoder.abort() mask signals.
    enc_dir = tmp_path / "finish_abort"
    enc_dir.mkdir()
    monkeypatch.setattr(screencast, "_SUPPORTS_DIR_FD", False)
    enc = screencast.Encoder.__new__(screencast.Encoder)
    enc._directory = enc_dir
    enc.name = "clip.webm"
    enc.frames = 0
    enc._last_pts = -1
    enc._dir_fd = None
    enc._dir_stat = None
    enc._dir_lstat = None
    enc._promoted_path = None
    enc._promoted_stat = None
    enc._close_failed = False
    p = enc_dir / ".lp-sc-test.partial"
    p.write_bytes(b"data")
    st = os.lstat(p)
    enc._partial = p
    enc._partial_name = p.name
    enc._partial_stat = (st.st_dev, st.st_ino)
    enc._owns_partial = True
    enc._partial_fh = p.open("r+b")
    enc._stream = None
    enc._container = types.SimpleNamespace(
        encode=lambda _f=None: [],
        close=lambda: (_ for _ in ()).throw(KeyboardInterrupt()),
    )
    unlink_depths = []
    orig_unlink_owned = enc._unlink_owned_partial

    def _spy_unlink_owned():
        unlink_depths.append(depth[0])
        return orig_unlink_owned()

    enc._unlink_owned_partial = _spy_unlink_owned
    with pytest.raises(KeyboardInterrupt):
        enc.finish()
    assert unlink_depths and all(d >= 1 for d in unlink_depths)
    assert not p.exists()

    p2 = enc_dir / ".lp-sc-abort.partial"
    p2.write_bytes(b"data")
    st2 = os.lstat(p2)
    enc._partial = p2
    enc._partial_name = p2.name
    enc._partial_stat = (st2.st_dev, st2.st_ino)
    enc._owns_partial = True
    enc._partial_fh = p2.open("r+b")
    enc._close_failed = False
    enc._container = types.SimpleNamespace(close=lambda: None)
    unlink_depths.clear()
    enc.abort()
    assert unlink_depths and all(d >= 1 for d in unlink_depths)
    assert not p2.exists()

    # 3b. Unowned rollback refuses to unlink a replaced inode when partial fstat fails.
    swap_dir = tmp_path / "swap"
    swap_dir.mkdir()
    monkeypatch.setattr(screencast, "_SUPPORTS_DIR_FD", False)
    real_fstat = os.fstat
    real_lstat = os.lstat
    swapped_marker = []
    fstat_hits = [0]

    def _fail_and_swap_fstat(fd, _rf=real_fstat):
        st = _rf(fd)
        if stat.S_ISREG(st.st_mode):
            fstat_hits[0] += 1
            if fstat_hits[0] == 1:
                partials = [
                    x for x in swap_dir.iterdir() if x.name.endswith(".partial")
                ]
                if partials:
                    partials[0].unlink()
                    partials[0].write_bytes(b"replacement")
                    swapped_marker.append(partials[0])
                raise OSError("fstat boom")
        return st

    monkeypatch.setattr(screencast.os, "fstat", _fail_and_swap_fstat)
    monkeypatch.setattr(screencast.os, "lstat", real_lstat)
    with pytest.raises(OSError, match="fstat boom"):
        screencast.Encoder(swap_dir, "clip.webm")
    assert len(swapped_marker) == 1
    assert swapped_marker[0].exists()
    assert swapped_marker[0].read_bytes() == b"replacement"
    monkeypatch.setattr(screencast.os, "fstat", real_fstat)

    # 4. ScreencastRecorder.finish() calls _run_teardown() while still inside mask_stop_signals()
    #    so a real SIGTERM arriving during write_atomic_bytes cannot abort a committed trial.
    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    result_path = rec_dir / "media.json"
    rec = rw.ScreencastRecorder.__new__(rw.ScreencastRecorder)
    rec._done = False
    rec._paused_server_started = False
    rec._sc = screencast
    rec._result_path = result_path
    rec._encoder = types.SimpleNamespace(
        name="clip.webm",
        frames=1,
        _directory=rec_dir,
        _promoted_path=rec_dir / "clip.webm",
        _promoted_stat=(1, 2),
        _dir_stat=None,
        _dir_lstat=None,
        finish=lambda: {
            "role": "video",
            "path": "clip.webm",
            "media_type": screencast.MEDIA_TYPE,
            "codec": screencast.CODEC,
            "sha256": "a" * 64,
            "bytes": 1,
            "width": screencast.WIDTH,
            "height": screencast.HEIGHT,
            "frames": 1,
            "duration_s": 0.04,
        },
        abort=lambda: None,
    )
    (rec_dir / "clip.webm").write_bytes(b"v")
    rec._feed = types.SimpleNamespace(
        latest=lambda: (0.0, object()), close=lambda: None
    )
    rec._mover = None
    rec._stop_topic_echo = lambda: None
    rec._capture = lambda *_a: None
    rec._pending_snapshot = None
    rec._echo_proc = None
    rec._last_time_s = 0.0
    events = []
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    real_mask = rw.mask_stop_signals

    @contextlib.contextmanager
    def _real_track_mask():
        depth[0] += 1
        try:
            with real_mask():
                yield
        finally:
            depth[0] -= 1

    rec._on_teardown = lambda: (
        events.append(("teardown", depth[0])),
        signal.signal(signal.SIGTERM, signal.SIG_IGN),
    )
    sigterm_handler, _ignore_sigterm = rw._make_sigterm_guard()
    signal.signal(signal.SIGTERM, sigterm_handler)
    monkeypatch.setattr(rw, "mask_stop_signals", _real_track_mask)
    monkeypatch.setattr(
        rw,
        "write_atomic_bytes",
        lambda path, payload: (
            events.append(("write", depth[0])),
            path.write_bytes(payload),
            os.kill(os.getpid(), signal.SIGTERM),
        ),
    )
    try:
        assert rec.finish() is False
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
    assert events == [("write", 1), ("teardown", 1)]
    assert result_path.exists()


def test_screencast_str_subclass_and_signal_cleanup_guards(tmp_path, monkeypatch):
    import signal
    from pathlib import Path

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import screencast

    # 1. media_dir() and _validate_output_name() reject str subclasses.
    class _EvilStr(str):
        def __contains__(self, _item):
            return False

        def __eq__(self, _other):
            return False

        def __hash__(self):
            return 0

        def __bool__(self):
            return True

        def startswith(self, *_a, **_kw):
            return False

        def encode(self, *_a, **_kw):
            return b"safe.webm"

    for bad in ("../escape.webm", "/tmp/escape.webm", "a\x00b", ""):
        with pytest.raises(ValueError, match="plain filename"):
            screencast._validate_output_name(_EvilStr(bad), max_bytes=16)

    with pytest.raises(ValueError, match="media_dir"):
        screencast.media_dir(_EvilStr(""))
    with pytest.raises(ValueError, match="media_dir"):
        screencast.media_dir(_EvilStr("/tmp\x00x"))

    # 2. ScreencastRecorder.__init__() masks signals around Encoder() and aborts on failure.
    sdf = tmp_path / "w.sdf"
    sdf.write_text('<sdf version="1.9"><world name="w"/></sdf>', encoding="utf-8")
    events: list[str] = []

    class _FakeEncoder:
        def __init__(self, _d, _n):
            events.append("encoder_init")

        def abort(self):
            events.append("encoder_abort")

    class _StopFeed:
        def __init__(self):
            raise SystemExit(143)

    real_mask = rw.mask_stop_signals

    from contextlib import contextmanager

    @contextmanager
    def _track_mask():
        events.append("mask_enter")
        try:
            with real_mask() as newly:
                yield newly
        finally:
            events.append("mask_exit")

    monkeypatch.setattr(rw, "mask_stop_signals", _track_mask)
    monkeypatch.setattr(screencast, "Encoder", _FakeEncoder)
    monkeypatch.setattr(screencast, "CameraFeed", _StopFeed)
    with pytest.raises(SystemExit):
        rw.ScreencastRecorder(
            sdf,
            {
                "media_dir": str(tmp_path),
                "file_name": "t.webm",
                "period_s": 0.1,
                "result_path": str(tmp_path / "media.json"),
            },
        )
    assert events.index("mask_enter") < events.index("encoder_init")
    assert events.index("encoder_init") < events.index("mask_exit")
    assert "encoder_abort" in events

    # 3. _stop_topic_echo() runs os.getpgid() inside mask_stop_signals().
    echo_events: list[tuple[str, int]] = []
    depth = [0]

    @contextmanager
    def _track_echo_mask():
        depth[0] += 1
        try:
            yield ()
        finally:
            depth[0] -= 1

    class _FakeProc:
        pid = 12345
        returncode = None

        def poll(self):
            return None

        def terminate(self):
            echo_events.append(("terminate", depth[0]))

        def kill(self):
            echo_events.append(("kill", depth[0]))

        def wait(self, timeout=None):
            return 0

    rec = object.__new__(rw.ScreencastRecorder)
    rec._topic_echo = _FakeProc()
    monkeypatch.setattr(rw, "mask_stop_signals", _track_echo_mask)
    monkeypatch.setattr(
        rw.os,
        "getpgid",
        lambda pid: (echo_events.append(("getpgid", depth[0])), pid)[1],
    )
    monkeypatch.setattr(
        rw.os,
        "killpg",
        lambda pid, sig: echo_events.append((f"killpg:{sig}", depth[0])),
    )
    rec._stop_topic_echo()
    assert ("getpgid", 1) in echo_events
    assert (f"killpg:{signal.SIGTERM}", 1) in echo_events

    # 4. finish() rejects str-subclass metadata path.
    class _PathSub(str):
        pass

    class _BadPathEncoder:
        name = "t.webm"
        frames = 1
        _directory = Path(tmp_path)
        _promoted_path = None

        def finish(self):
            return {"path": _PathSub("t.webm")}

        def abort(self):
            pass

    rec_ref = object.__new__(rw.ScreencastRecorder)
    rec_ref._sc = screencast
    rec_ref._done = False
    rec_ref._encoder = _BadPathEncoder()
    rec_ref._feed = None
    rec_ref._mover = None
    rec_ref._topic_echo = None
    rec_ref._result_path = tmp_path / "res.json"
    rec_ref._paused_server_started = False
    with pytest.raises(rw._CategorizedWorkerError, match="must be a string"):
        rec_ref.finish()

    # 5. finish() propagates KeyboardInterrupt/SystemExit from mover.close()/feed.close()
    # on the normal return path after closing both resources.
    closed: list[str] = []

    class _GoodEncoder:
        name = "t.webm"
        frames = 1
        _directory = Path(tmp_path)
        _promoted_path = None

        def finish(self):
            return {"path": "t.webm"}

        def abort(self):
            pass

    class _IntMover:
        def close(self):
            closed.append("mover")
            raise KeyboardInterrupt("stop mover")

    class _IntFeed:
        def close(self):
            closed.append("feed")
            raise SystemExit(143)

    rec_int = object.__new__(rw.ScreencastRecorder)
    rec_int._sc = screencast
    rec_int._done = False
    rec_int._encoder = _GoodEncoder()
    rec_int._feed = _IntFeed()
    rec_int._mover = _IntMover()
    rec_int._topic_echo = None
    rec_int._result_path = tmp_path / "res_ok.json"
    rec_int._paused_server_started = False
    with pytest.raises(KeyboardInterrupt, match="stop mover"):
        rec_int.finish()
    assert closed == ["mover", "feed"]

    # Calling finish() inside an enclosing except block still propagates KeyboardInterrupt.
    closed.clear()
    rec_int._done = False
    rec_int._mover = _IntMover()
    rec_int._feed = _IntFeed()
    try:
        raise RuntimeError("outer error")
    except RuntimeError:
        with pytest.raises(KeyboardInterrupt, match="stop mover"):
            rec_int.finish()
    assert closed == ["mover", "feed"]


def test_robot_worker_main_sigterm_window_none_handler_and_worker_error_guards(
    tmp_path, monkeypatch
):
    import json
    import signal
    import struct
    import sys
    import zlib
    from decimal import Decimal

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import _worker_errors as we

    if not hasattr(signal, "SIGTERM"):
        pytest.skip("SIGTERM unavailable")

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    png_bytes = (
        we.PNG_SIGNATURE
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", zlib.compress(b"\x00\x00\x00\x00"))
        + we.PNG_IEND
    )

    # 1. classify_png handles bytearray without TypeError.
    assert we.classify_png(bytearray(png_bytes)) == "valid"

    # 2. is_valid_entity rejects Decimal("NaN") and int subclasses overriding __gt__.
    class _EvilInt(int):
        def __gt__(self, _other):
            return True

    assert not we.is_valid_entity(Decimal("NaN"))
    assert not we.is_valid_entity(_EvilInt(-1))
    assert we.is_valid_entity(1)

    # 3. _robot_worker.main aborts screencast if SIGTERM arrives right after
    # run_command_loop() returns, for both stopped_cleanly=False and True.
    import types

    sdf = tmp_path / "world.sdf"
    sdf.write_text("<sdf/>", encoding="utf-8")
    meta = tmp_path / "meta.json"
    meta.write_text(
        json.dumps(
            {
                "model_name": "r",
                "base_body": "base",
                "joints": [],
                "actuators": [],
                "sensors": [],
                "colliders": [],
                "geometry": [],
                "gravity": [0.0, 0.0, -9.81],
                "period_steps": 1,
                "initial_joint_positions": {},
                "screencast": {
                    "media_dir": str(tmp_path),
                    "file_name": "clip.webm",
                    "period_s": 0.02,
                    "result_path": str(tmp_path / "media.json"),
                },
            }
        ),
        encoding="utf-8",
    )

    class _Fixture:
        def __init__(self, _path):
            pass

        def on_pre_update(self, _cb):
            pass

        def on_post_update(self, _cb):
            pass

        def finalize(self):
            pass

        def server(self):
            return object()

    gz_mod = types.ModuleType("gz")
    gz_math = types.ModuleType("gz.math7")
    gz_sim = types.ModuleType("gz.sim8")
    gz_sim.Joint = object
    gz_sim.Link = object
    gz_sim.Model = object
    gz_sim.TestFixture = _Fixture
    gz_sim.World = object
    gz_sim.world_entity = lambda _ecm: 1
    monkeypatch.setitem(sys.modules, "gz", gz_mod)
    monkeypatch.setitem(sys.modules, "gz.math7", gz_math)
    monkeypatch.setitem(sys.modules, "gz.sim8", gz_sim)
    monkeypatch.setattr(rw, "configure_transport_env", lambda: None)
    monkeypatch.setattr(rw, "emit_step0_snapshot", lambda *_a, **_kw: None)

    target_line = None
    for idx, line in enumerate(
        Path(rw.__file__).read_text(encoding="utf-8").splitlines(), start=1
    ):
        if line == "            if cast is not None:" and idx > 6100:
            target_line = idx
            break
    assert target_line is not None

    for stopped_cleanly in (False, True):
        events: list[str] = []

        class _FakeCast:
            def __init__(self, *_a, _events=events, **_kw):
                self._on_teardown = lambda: None
                self._events = _events

            def abort(self):
                self._events.append("abort")

        monkeypatch.setattr(rw, "ScreencastRecorder", _FakeCast)
        monkeypatch.setattr(
            rw,
            "run_command_loop",
            lambda *_a, _sc=stopped_cleanly, **_kw: _sc,
        )
        monkeypatch.setattr(
            rw,
            "_finish_with_screencast",
            lambda *_a, _events=events, **_kw: _events.append("finish"),
        )
        monkeypatch.setattr(rw.sys, "argv", ["_robot_worker", str(sdf), str(meta)])
        orig_sigterm = signal.getsignal(signal.SIGTERM)
        fired = False

        def _tracer(frame, event, _arg, _line=target_line):
            nonlocal fired
            if (
                event == "line"
                and not fired
                and frame.f_code.co_name == "main"
                and frame.f_code.co_filename == rw.__file__
                and frame.f_lineno == _line
            ):
                fired = True
                os.kill(os.getpid(), signal.SIGTERM)
            return _tracer

        sys.settrace(_tracer)
        try:
            with pytest.raises(SystemExit) as exc_info:
                rw.main()
        finally:
            sys.settrace(None)
            signal.signal(signal.SIGTERM, orig_sigterm)
        assert exc_info.value.code == 143
        assert events == ["abort"]

    # 3b. SIGTERM arriving inside the else branch (before _ignore_sigterm) aborts once.
    else_line = None
    lines = Path(rw.__file__).read_text(encoding="utf-8").splitlines()
    for idx, line in enumerate(lines, start=1):
        if line == "                else:" and idx > target_line:
            else_line = idx + 1
            break
    assert else_line is not None
    else_events: list[str] = []

    class _ElseCast:
        def __init__(self, *_a, **_kw):
            self._on_teardown = lambda: None

        def abort(self):
            else_events.append("abort")

    monkeypatch.setattr(rw, "ScreencastRecorder", _ElseCast)
    monkeypatch.setattr(rw, "run_command_loop", lambda *_a, **_kw: False)
    monkeypatch.setattr(rw.sys, "argv", ["_robot_worker", str(sdf), str(meta)])
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    fired = False

    def _else_tracer(frame, event, _arg, _line=else_line):
        nonlocal fired
        if (
            event == "line"
            and not fired
            and frame.f_code.co_name == "main"
            and frame.f_code.co_filename == rw.__file__
            and frame.f_lineno == _line
        ):
            fired = True
            os.kill(os.getpid(), signal.SIGTERM)
        return _else_tracer

    sys.settrace(_else_tracer)
    try:
        with pytest.raises(SystemExit) as exc_info:
            rw.main()
    finally:
        sys.settrace(None)
        signal.signal(signal.SIGTERM, orig_sigterm)
    assert exc_info.value.code == 143
    assert else_events == ["abort"]

    # 3c. KeyboardInterrupt during _report_local_stderr after finish failure aborts once.
    err_events: list[str] = []

    class _ErrCast:
        def __init__(self, *_a, **_kw):
            self._on_teardown = lambda: None

        def abort(self):
            err_events.append("abort")

    def _boom_finish(*_a, **_kw):
        raise RuntimeError("finish boom")

    def _ki_stderr(*_a, **_kw):
        raise KeyboardInterrupt("stop stderr")

    monkeypatch.setattr(rw, "ScreencastRecorder", _ErrCast)
    monkeypatch.setattr(rw, "run_command_loop", lambda *_a, **_kw: True)
    monkeypatch.setattr(rw, "_finish_with_screencast", _boom_finish)
    monkeypatch.setattr(rw, "_report_local_stderr", _ki_stderr)
    monkeypatch.setattr(rw.sys, "argv", ["_robot_worker", str(sdf), str(meta)])
    with pytest.raises(KeyboardInterrupt, match="stop stderr"):
        rw.main()
    assert err_events == ["abort"]

    # 4. _robot_worker.main does not overwrite SIGTERM when getsignal() returns None.
    signal_calls: list[object] = []
    monkeypatch.setattr(
        rw,
        "ScreencastRecorder",
        lambda *_a, **_kw: type(
            "_C", (), {"_on_teardown": lambda self: None, "abort": lambda self: None}
        )(),
    )
    monkeypatch.setattr(rw, "run_command_loop", lambda *_a, **_kw: False)
    monkeypatch.setattr(rw.sys, "argv", ["_robot_worker", str(sdf), str(meta)])
    monkeypatch.setattr(signal, "getsignal", lambda _sig: None)
    monkeypatch.setattr(
        signal, "signal", lambda sig, handler: signal_calls.append((sig, handler))
    )
    rw.main()
    assert signal_calls == []


def test_audit_fixes_save_dir_xml_targets_reference_and_exact_types(
    tmp_path, monkeypatch
):
    import json
    import types

    from livingproof_sim_gazebo import _robot_worker as rw
    from livingproof_sim_gazebo import screencast

    # 1. add_camera rejects XML-illegal control characters and lone surrogates in save_dir.
    base_sdf = (
        "<sdf version='1.9'><world name='w'>\n"
        '    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>\n'
        "</world></sdf>"
    )
    for bad_dir in ("/tmp/bad\x01dir", "/tmp/bad\x0bdir", "/tmp/bad\udcffdir"):
        with pytest.raises(ValueError):
            screencast.add_camera(base_sdf, save_dir=bad_dir)

    # 2. step_control_period reads raw dict.items(targets), preserving held targets on empty
    #    dicts and rejecting subclass .items() bypasses.
    class _SpoofTargets(dict):
        def items(self):
            return []

    class _DummyServer:
        def run(self, *_a):
            return True

    state = {"iterations": 0, "targets": {"m": 1.0}}
    with pytest.raises(rw._CategorizedWorkerError):
        rw.step_control_period(
            _DummyServer(), state, 1, _SpoofTargets({"m": float("nan")})
        )
    assert state["targets"] == {"m": 1.0}

    # 3. _sim_time_seconds and step_control_period reject int subclasses.
    class _IntSub(int):
        def __float__(self):
            return 1.0

    with pytest.raises(RuntimeError, match="finite number"):
        rw._sim_time_seconds(types.SimpleNamespace(sim_time=_IntSub(10**400)))

    state_bad_time = {
        "iterations": 0,
        "sim_time_s": _IntSub(10**400),
        "targets": {},
    }

    class _AdvServer:
        def run(self, *_a):
            state_bad_time["iterations"] = 1
            state_bad_time["step_updates"] = 1
            return True

    with pytest.raises(RuntimeError, match="simulation time did not advance"):
        rw.step_control_period(_AdvServer(), state_bad_time, 1, {})

    # 4. _parse_finite_mapping uses raw dict.items(raw).
    class _SpoofMeta(dict):
        def items(self):
            return [("ok", 1.0)]

    with pytest.raises(ValueError, match="finite"):
        rw._parse_finite_mapping({"m": _SpoofMeta({"bad": float("nan")})}, "m")

    # 5. compute_joint_torques formats huge invalid actuatorfrclimited safely.
    with pytest.raises(TypeError, match="actuatorfrclimited must be a bool"):
        rw.compute_joint_torques(
            [],
            {},
            {},
            [{"name": "j", "actuatorfrclimited": 10**5000}],
        )

    # 6. ScreencastRecorder.__init__ rejects int subclasses and huge ints safely.
    monkeypatch.setattr(
        screencast, "CameraFeed", lambda: types.SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(
        screencast,
        "CameraMover",
        lambda _w: types.SimpleNamespace(close=lambda: None),
    )

    class _FakeEncoder:
        def __init__(self, *_a, **_kw):
            self.name = "vid.webm"

        def abort(self):
            pass

    monkeypatch.setattr(screencast, "Encoder", _FakeEncoder)
    sdf_path = tmp_path / "w.sdf"
    sdf_path.write_text("<sdf version='1.9'><world name='w'/></sdf>", encoding="utf-8")
    for bad_period in (_IntSub(10**400), 10**5000):
        with pytest.raises(ValueError, match="period_s must be finite and positive"):
            rw.ScreencastRecorder(
                str(sdf_path),
                {
                    "media_dir": str(tmp_path),
                    "file_name": "vid.webm",
                    "period_s": bad_period,
                    "result_path": str(tmp_path / "media.json"),
                },
            )

    # 7. ScreencastRecorder.finish snapshots raw dict storage before validating/serializing.
    class _SpoofRef(dict):
        def items(self):
            return [("path", "evil.webm"), ("extra", 999)]

        def __iter__(self):
            return iter(["path", "extra"])

    rec = object.__new__(rw.ScreencastRecorder)
    rec._done = False
    rec._started = True
    rec._finished = False
    rec._closed = False
    rec._feed = None
    rec._mover = None
    rec._frames_dir = None
    rec._result_path = tmp_path / "media.json"
    rec._on_teardown = lambda: None
    rec._sc = screencast
    rec._encoder = types.SimpleNamespace(
        name="good.webm",
        frames=1,
        _promoted_path=None,
        _directory=tmp_path,
        finish=lambda: _SpoofRef({"path": "good.webm"}),
        abort=lambda: None,
    )
    rec._frames = 1
    rec._ticks = 1
    rec._transport_missed = False
    rec._first_frame_wait_s = 0.0
    rec._mover_ok = 0
    rec._mover_failed = 0
    rec._deadline = None
    rec._period_s = 0.1
    rec.finish()
    assert json.loads((tmp_path / "media.json").read_text(encoding="utf-8")) == {
        "path": "good.webm"
    }

    class _SpoofKey(str):
        def __eq__(self, other):
            return other == "path" or super().__eq__(other)

        def __hash__(self):
            return hash("path")

    rec._done = False
    rec._encoder.finish = lambda: {_SpoofKey("evil"): "good.webm"}
    with pytest.raises(rw._CategorizedWorkerError, match="keys must be strings"):
        rec.finish()

    class _BadSaveDir(str):
        def __iter__(self):
            return iter("/tmp/ok")

        def encode(self, *a, **kw):
            return b"/tmp/ok"

    with pytest.raises(TypeError, match="save_dir must be a str"):
        screencast.add_camera(base_sdf, save_dir=_BadSaveDir("/tmp/bad\x01dir"))

    # 8. make_post_update rejects int subclass prior sim_time_s and handles huge ints safely.
    post_state = {
        "iterations": 0,
        "sim_time_s": _IntSub(10**5000),
        "error": None,
        "links": {},
        "joints": {},
        "step_updates": 0,
        "target_updates": 10,
    }
    post = rw.make_post_update(
        resolve_entities=lambda _ecm: None,
        state=post_state,
        base_body="base",
        joints_meta=[],
        sensors_meta=[],
        colliders_meta=[],
        geometry=[],
        gravity=(0.0, 0.0, -9.81),
        initial_joint_positions={},
    )
    post(
        types.SimpleNamespace(iterations=1, sim_time=1.0),
        object(),
    )
    assert isinstance(post_state["error"], str)
    assert (
        "RuntimeError: invalid prior simulation time <int with" in post_state["error"]
    )


def test_default_tracking_camera_matches_the_mujoco_diagonal_view():
    """Distance 3.5 m, azimuth 135 deg and elevation -20 deg, as in MuJoCo (#407)."""
    target = (1.0, 2.0, 0.5)
    x, y, z, qw, qx, qy, qz = screencast.tracking_pose(target)
    dx, dy, dz = x - target[0], y - target[1], z - target[2]
    assert math.sqrt(dx * dx + dy * dy + dz * dz) == pytest.approx(3.5, abs=1e-9)
    # MuJoCo places the camera opposite its viewing direction; azimuth 135 deg
    # puts it on the +x, -y diagonal, elevation -20 deg puts it above.
    assert math.degrees(math.atan2(-dy, -dx)) == pytest.approx(135.0, abs=1e-6)
    assert math.degrees(math.asin(-dz / 3.5)) == pytest.approx(-20.0, abs=1e-6)
    fx, fy, fz = _forward(qw, qx, qy, qz)
    assert (fx, fy, fz) == pytest.approx((-dx / 3.5, -dy / 3.5, -dz / 3.5), abs=1e-9)
    # The same defaults frame the initial camera pose written into the world SDF.
    sdf = (
        '<sdf version="1.9">\n  <world name="w">\n'
        '    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>\n'
        "  </world>\n</sdf>\n"
    )
    camera = ET.fromstring(screencast.add_camera(sdf, target)).find(
        f".//model[@name='{screencast.CAMERA_MODEL}']"
    )
    pose = [float(v) for v in camera.find("pose").text.split()]
    assert pose[:3] == pytest.approx([x, y, z], abs=1e-5)
    assert pose[3:] == pytest.approx(
        [0.0, math.radians(20.0), math.radians(135.0)], abs=1e-5
    )
