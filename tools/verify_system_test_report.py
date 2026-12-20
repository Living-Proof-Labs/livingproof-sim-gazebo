# SPDX-License-Identifier: Apache-2.0
"""Verify Gazebo system-test report artifacts, MCAP readability, and PASS verdicts."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MCAP_MAGIC = b"\x89MCAP0\r\n"
OP_HEADER = 0x01
OP_FOOTER = 0x02
OP_MESSAGE = 0x05
OP_CHUNK = 0x06


@dataclass(frozen=True)
class McapSummary:
    path: Path
    message_count: int
    first_log_time_ns: int
    last_log_time_ns: int


def _read_u16(buf: memoryview, offset: int) -> tuple[int, int]:
    if offset + 2 > len(buf):
        raise ValueError("unexpected EOF reading uint16")
    return struct.unpack_from("<H", buf, offset)[0], offset + 2


def _read_u32(buf: memoryview, offset: int) -> tuple[int, int]:
    if offset + 4 > len(buf):
        raise ValueError("unexpected EOF reading uint32")
    return struct.unpack_from("<I", buf, offset)[0], offset + 4


def _read_u64(buf: memoryview, offset: int) -> tuple[int, int]:
    if offset + 8 > len(buf):
        raise ValueError("unexpected EOF reading uint64")
    return struct.unpack_from("<Q", buf, offset)[0], offset + 8


def _read_string(buf: memoryview, offset: int) -> tuple[str, int]:
    length, offset = _read_u32(buf, offset)
    if offset + length > len(buf):
        raise ValueError("unexpected EOF reading MCAP string")
    raw = bytes(buf[offset : offset + length])
    return raw.decode("utf-8"), offset + length


def _decompress_chunk(compression: str, payload: bytes) -> bytes:
    if compression == "":
        return payload
    if compression == "zstd":
        try:
            import zstandard  # type: ignore[import-not-found]
        except ImportError:
            zstd_bin = shutil.which("zstd") or shutil.which("unzstd")
            if not zstd_bin:
                raise ValueError(
                    "MCAP chunk uses zstd compression, but neither zstandard nor zstd CLI is available"
                ) from None
            proc = subprocess.run(
                [zstd_bin, "-d", "-c"],
                input=payload,
                capture_output=True,
                check=False,
            )
            if proc.returncode != 0:
                detail = proc.stderr.decode("utf-8", errors="replace").strip()
                raise ValueError(f"zstd decompression failed: {detail}") from None
            return proc.stdout
        decompressor = zstandard.ZstdDecompressor()
        with decompressor.stream_reader(payload) as reader:
            return reader.read()
    raise ValueError(f"unsupported MCAP chunk compression {compression!r}")


def _parse_message_records(
    buf: memoryview,
    last_time_by_channel: dict[int, int],
    stats: dict[str, int | None],
) -> None:
    offset = 0
    end = len(buf)
    while offset < end:
        if offset + 9 > end:
            raise ValueError("truncated record header inside MCAP chunk")
        opcode = buf[offset]
        length = struct.unpack_from("<Q", buf, offset + 1)[0]
        body_start = offset + 9
        body_end = body_start + length
        if body_end > end:
            raise ValueError("truncated record body inside MCAP chunk")
        if opcode == OP_MESSAGE:
            if length < 22:
                raise ValueError("truncated MCAP message record")
            channel_id, _sequence, log_time, _publish_time = struct.unpack_from(
                "<HIQQ", buf, body_start
            )
            prev = last_time_by_channel.get(channel_id)
            if prev is not None and log_time < prev:
                raise ValueError(
                    f"MCAP channel {channel_id} log_time decreased ({prev} -> {log_time})"
                )
            last_time_by_channel[channel_id] = log_time
            stats["count"] = (stats["count"] or 0) + 1
            if stats["min_time"] is None or log_time < stats["min_time"]:
                stats["min_time"] = log_time
            if stats["max_time"] is None or log_time > stats["max_time"]:
                stats["max_time"] = log_time
        offset = body_end


def verify_mcap_file(path: Path) -> McapSummary:
    """Open an MCAP file, parse its records, and confirm time-ordered messages."""
    if not path.is_file():
        raise ValueError(f"observation MCAP not found at {path}")
    data = path.read_bytes()
    if len(data) < 2 * len(MCAP_MAGIC):
        raise ValueError(
            f"observation MCAP {path.name} is too small ({len(data)} bytes)"
        )
    if not data.startswith(MCAP_MAGIC) or not data.endswith(MCAP_MAGIC):
        raise ValueError(f"observation MCAP {path.name} has invalid MCAP magic bytes")

    view = memoryview(data)
    offset = len(MCAP_MAGIC)
    end = len(data) - len(MCAP_MAGIC)
    saw_header = False
    saw_footer = False
    last_time_by_channel: dict[int, int] = {}
    stats: dict[str, int | None] = {"count": 0, "min_time": None, "max_time": None}

    while offset < end:
        if offset + 9 > end:
            raise ValueError(
                f"observation MCAP {path.name} has truncated record header"
            )
        opcode = view[offset]
        length = struct.unpack_from("<Q", view, offset + 1)[0]
        body_start = offset + 9
        body_end = body_start + length
        if body_end > end:
            raise ValueError(f"observation MCAP {path.name} has truncated record body")
        body = view[body_start:body_end]

        if opcode == OP_HEADER:
            saw_header = True
        elif opcode == OP_FOOTER:
            saw_footer = True
        elif opcode == OP_MESSAGE:
            _parse_message_records(view[offset:body_end], last_time_by_channel, stats)
        elif opcode == OP_CHUNK:
            pos = 0
            _msg_start, pos = _read_u64(body, pos)
            _msg_end, pos = _read_u64(body, pos)
            uncompressed_size, pos = _read_u64(body, pos)
            uncompressed_crc, pos = _read_u32(body, pos)
            compression, pos = _read_string(body, pos)
            records_len, pos = _read_u64(body, pos)
            if pos + records_len != len(body):
                raise ValueError(
                    f"observation MCAP {path.name} chunk payload length mismatch"
                )
            raw_records = _decompress_chunk(
                compression, bytes(body[pos : pos + records_len])
            )
            if len(raw_records) != uncompressed_size:
                raise ValueError(
                    f"observation MCAP {path.name} chunk uncompressed size mismatch "
                    f"({len(raw_records)} != {uncompressed_size})"
                )
            if uncompressed_crc != 0:
                actual_crc = zlib.crc32(raw_records) & 0xFFFFFFFF
                if actual_crc != uncompressed_crc:
                    raise ValueError(
                        f"observation MCAP {path.name} chunk CRC32 mismatch "
                        f"({actual_crc:#x} != {uncompressed_crc:#x})"
                    )
            _parse_message_records(memoryview(raw_records), last_time_by_channel, stats)
        offset = body_end

    if not saw_header or not saw_footer:
        raise ValueError(
            f"observation MCAP {path.name} missing header or footer record"
        )
    count = int(stats["count"] or 0)
    min_time = stats["min_time"]
    max_time = stats["max_time"]
    if count < 2 or min_time is None or max_time is None:
        raise ValueError(
            f"observation MCAP {path.name} has fewer than 2 messages ({count})"
        )
    if max_time <= min_time:
        raise ValueError(
            f"observation MCAP {path.name} message timestamps do not increase "
            f"({min_time} -> {max_time})"
        )
    return McapSummary(
        path=path,
        message_count=count,
        first_log_time_ns=min_time,
        last_log_time_ns=max_time,
    )


def _extract_trial_outcome(
    report_run_dir: Path, artifacts: list[dict[str, Any]]
) -> tuple[str, str]:
    """Return (outcome, source_role) from evidence-manifest or stop-record."""
    for role, key_path in (
        ("evidence-manifest", ("trial", "outcome")),
        ("stop-record", ("outcome",)),
    ):
        found = next(
            (
                report_run_dir / item["path"]
                for item in artifacts
                if isinstance(item, dict)
                and item.get("role") == role
                and isinstance(item.get("path"), str)
            ),
            None,
        )
        if found and found.is_file():
            doc = json.loads(found.read_text(encoding="utf-8"))
            value: Any = doc
            for part in key_path:
                value = value.get(part) if isinstance(value, dict) else None
            if isinstance(value, str) and value:
                return value, role
    return "missing", "none"


def verify_report(env: dict[str, str]) -> tuple[list[str], str]:
    """Verify report artifacts and return (errors, markdown_summary)."""
    errors: list[str] = []
    expected_robot = env.get("EXPECTED_ROBOT", "go1")
    verify_outcome = env.get("VERIFY_OUTCOME") or "unknown"
    run_id = env.get("RUN_ID") or ""
    run_json_raw = env.get("RUN_JSON") or ""
    report_dir_raw = env.get("REPORT_DIR") or ""

    if verify_outcome != "success":
        errors.append(
            f"verify-action step outcome was {verify_outcome!r}, expected 'success'."
        )
    if not run_id:
        errors.append("verify-action did not produce a run_id.")

    sim: dict[str, Any] = {}
    robot: dict[str, Any] = {}
    run_doc: dict[str, Any] = {}
    if not run_json_raw or not Path(run_json_raw).is_file():
        errors.append(f"run.json not found at {run_json_raw!r}.")
    else:
        try:
            run_doc = json.loads(Path(run_json_raw).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"run.json could not be parsed: {exc}")
        else:
            provenance = run_doc.get("provenance") or {}
            sim = provenance.get("simulator") or {}
            if sim.get("name") != "gazebo":
                errors.append(
                    f"Expected provenance.simulator.name == 'gazebo', got {sim!r}."
                )
            robot = provenance.get("robot") or {}
            if robot.get("name") != expected_robot:
                errors.append(
                    f"Expected provenance.robot.name == {expected_robot!r}, got {robot!r}."
                )

    trial_outcome = "missing"
    trial_source = "none"
    mcap_summaries: list[McapSummary] = []
    report_dir = Path(report_dir_raw) if report_dir_raw else None
    if report_dir is None or not report_dir.is_dir():
        errors.append(f"Report directory not found at {report_dir_raw!r}.")
    else:
        for name in ("index.html", "index.json", ".nojekyll"):
            path = report_dir / name
            if not path.is_file():
                errors.append(f"Report missing {name} at {path}.")
        index_html_path = report_dir / "index.html"
        if index_html_path.is_file():
            index_html = index_html_path.read_text(encoding="utf-8")
            for marker in ("runs-list", "run-detail"):
                if marker not in index_html:
                    errors.append(
                        f"Report index.html missing expected viewer marker {marker!r}."
                    )
        index_json_path = report_dir / "index.json"
        if index_json_path.is_file():
            try:
                index_doc = json.loads(index_json_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"Report index.json could not be parsed: {exc}")
            else:
                runs = index_doc.get("runs")
                if not isinstance(runs, list) or not any(
                    isinstance(entry, dict) and entry.get("id") == run_id
                    for entry in runs
                ):
                    errors.append(f"Report index.json missing run {run_id!r}.")

        report_run_json = report_dir / "runs" / run_id / "run.json" if run_id else None
        if report_run_json is None or not report_run_json.is_file():
            errors.append(f"Report missing per-run data at {report_run_json}.")
        else:
            try:
                report_run_doc = json.loads(report_run_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                errors.append(f"Per-run run.json could not be parsed: {exc}")
            else:
                artifacts = report_run_doc.get("artifacts") or []
                obs_paths = [
                    report_run_json.parent / item["path"]
                    for item in artifacts
                    if isinstance(item, dict)
                    and item.get("role") == "observation"
                    and isinstance(item.get("path"), str)
                ]
                if not obs_paths:
                    errors.append("Report missing observation MCAP artifact.")
                for obs_path in obs_paths:
                    try:
                        mcap_summaries.append(verify_mcap_file(obs_path))
                    except ValueError as exc:
                        errors.append(str(exc))
                trial_outcome, trial_source = _extract_trial_outcome(
                    report_run_json.parent, artifacts
                )

    if trial_outcome == "missing":
        errors.append(
            "Report has neither an evidence-manifest nor a stop-record with a trial outcome."
        )
    elif trial_outcome != "PASS":
        errors.append(
            f"Expected trial outcome 'PASS', got {trial_outcome!r} (from {trial_source})."
        )

    verdict = run_doc.get("verdict") or env.get("VERDICT") or "none"
    if verdict != "PASS":
        errors.append(f"Expected verdict 'PASS', got {verdict!r}.")

    mcap_detail = (
        ", ".join(
            f"{item.path.name} ({item.message_count} msgs)" for item in mcap_summaries
        )
        if mcap_summaries
        else "none"
    )
    summary_lines = [
        f"### Gazebo system test report ({expected_robot})",
        "",
        f"- Base image: `{env.get('IMAGE_REF', '')}`",
        f"- Overlaid wheel: `{env.get('WHEEL_NAME', '')}` (sha256: `{env.get('WHEEL_SHA256', '')}`)",
        f"- Verifier version: `{env.get('VERIFIER_VERSION', '')}`",
        (
            f"- Simulator: `{sim.get('name')}`, "
            f"{sim.get('distribution')} {sim.get('version')}, "
            f"entry point `{sim.get('entry_point')}`"
        ),
        f"- Robot: `{robot.get('name') or expected_robot}`",
        f"- Run ID: `{run_id or 'none'}`",
        f"- Verify step outcome: `{verify_outcome}`",
        f"- Trial outcome: `{trial_outcome}` (source: `{trial_source}`)",
        f"- Verdict: `{verdict}`",
        f"- Observation MCAPs verified: `{len(mcap_summaries) > 0 and not any('MCAP' in e for e in errors)}` ({mcap_detail})",
        f"- Report artifact: `{env.get('REPORT_ARTIFACT', '')}`",
        f"- Results artifact ID: `{env.get('RESULTS_ARTIFACT_ID', '')}`",
    ]
    if errors:
        summary_lines.append("")
        summary_lines.append("#### Failures")
        summary_lines.extend(f"- {err}" for err in errors)
    return errors, "\n".join(summary_lines) + "\n"


def main() -> int:
    errors, summary = verify_report(dict(os.environ))
    print(summary, end="")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "")
    if summary_path:
        with open(summary_path, "a", encoding="utf-8") as handle:
            handle.write(summary)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
