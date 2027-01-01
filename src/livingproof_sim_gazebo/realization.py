# SPDX-License-Identifier: Apache-2.0
"""Build a caller-supplied world spec into Gazebo SDF.

The world document, its SHA-256, the world id and the content version all come
from the caller. This package does not open, vendor or download a world spec.
Gazebo-only settings live in an allowlisted realization that names the spec it
builds. A spec whose id, version or format does not match is refused before
Gazebo starts.
"""

from __future__ import annotations

import copy
import errno
import itertools
import json
import math
import os
import re
import signal
import stat
import subprocess
import sys
import tempfile
import uuid
from collections import UserString
from collections.abc import Sequence
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from xml.sax.saxutils import quoteattr

from livingproof_sim_gazebo._worker_errors import (
    MAX_JSON_FILE_BYTES,
    linux_pdeathsig_command,
    mask_stop_signals,
    read_bounded_worker_stdout,
    read_regular_file_text,
    signal_process_group,
    split_ascii_lines,
    strict_json_loads,
)

REALIZATIONS = Path(__file__).parent / "realizations"
SUPPORTED_FORMAT = "livingproof-world/0.1"
FORMAT_04 = "livingproof-world/0.4"
SUPPORTED_FORMATS = (SUPPORTED_FORMAT, "livingproof-world/0.3", FORMAT_04)
SHA256 = re.compile(r"^[0-9a-f]{64}$")
IDENTITY_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+-]{0,127}")
_INVALID_XML_10_RE = re.compile(
    r"[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]"
)
_EPS = 1e-6  # floor-contact tolerance for rounded authoring coordinates
_BOUND_EPS = 1e-9  # wall_height and zero-pitch tolerance matching livingproof-worlds
_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)
MAX_UINT64 = (1 << 64) - 1
MAX_RAMP_STEPS = 1024  # defensive simulator bound; world-0.4 schema omits maximum
BASE_ROLES = ("floor", "wall")
RAISED_ROLES = ("threshold", "coaming", "obstacle", "step")
WORLD_04_ROLES = (*BASE_ROLES, *RAISED_ROLES, "ramp")
GEOMETRY_KEYS = {"name", "type", "role", "centre", "size"}
PITCHED_RAMP_KEYS = GEOMETRY_KEYS | {"axis", "pitch_deg"}
STEPPED_RAMP_KEYS = GEOMETRY_KEYS | {"axis", "steps", "uphill"}
PLACE_KEYS = {
    "segment": {"name", "type", "points", "reference"},
    "region": {"name", "type", "x", "y"},
    "polyline": {"name", "type", "points"},
    "pose": {"name", "type", "position", "yaw_deg"},
}
WORLD_04_PLACE_KEYS = {
    **PLACE_KEYS,
    "region": {"name", "type", "x", "y", "z"},
}
TRAVERSAL_KEYS = {"name", "from", "start", "route", "finish"}
TRAVERSAL_PLACE_FIELDS = ("from", "start", "route", "finish")
TRAVERSAL_PLACE_TYPES = {
    "from": "segment",
    "start": "pose",
    "route": "polyline",
    "finish": "segment",
}
RESERVED_MODEL_NAMES = frozenset(
    {"places", "probe", "robot", "livingproof_screencast_camera", "world"}
)
WORLD_KEYS = {
    "format",
    "id",
    "content_version",
    "title",
    "description",
    "specification",
    "units",
    "frame",
    "dimensions",
    "geometry",
    "places",
    "tolerances",
    "provenance",
    "license",
    # livingproof-worlds 0.5 contract: the region a runner ends a trial at. The simulator
    # never ends a trial, so it is checked for shape and builds nothing; the walls and floor
    # edges it names are the geometry built from "geometry".
    "boundaries",
    # livingproof-world/0.3 adds named traversals referencing declared places. The
    # simulator checks shape and place references and builds nothing extra.
    "traversals",
}
WORLD_04_DIMENSIONS_KEYS = {
    "clear_width",
    "wall_height",
    "wall_thickness",
    "floor_thickness",
}
BOUNDARY_KINDS = ("wall", "floor-edge", "finish-line")
ROLE_COLOURS = {
    "floor": "0.80 0.82 0.85 1",
    "wall": "0.45 0.50 0.58 0.45",
    "threshold": "0.88 0.62 0.15 1",
    "coaming": "0.78 0.42 0.10 1",
    "obstacle": "0.80 0.30 0.45 1",
    "step": "0.30 0.55 0.82 1",
    "ramp": "0.18 0.66 0.60 1",
}
# Tall doorway jambs use the obstacle role and are full wall height, so from the
# diagonal tracking camera they hide the robot like an opaque wall would. Their
# visual (never their collision) is translucent, but denser than the walls so the
# maroon jambs still mark the doorway.
TALL_OBSTACLE_MIN_HEIGHT = 1.0
TALL_OBSTACLE_COLOUR = "0.80 0.30 0.45 0.65"
# Allowlist for *.gazebo.json. ZERO_ONLY keys would move the collision boundary.
EXTENSION_KEYS = {
    "": {
        "world_id",
        "world_version",
        "world_format",
        "note",
        "physics",
        "surface",
        "probe",
    },
    "physics": {"engine", "max_step_size", "gravity"},
    "surface": {"mu", "mu2", "kp", "kd", "max_vel", "min_depth", "soft_cfm"},
    "probe": {"radius", "density", "mu", "drive", "effort_limit", "max_speed"},
}
ZERO_ONLY = {("surface", "min_depth"), ("surface", "soft_cfm")}
ENGINES = {"dartsim"}
REQUIRED = {
    "physics": ("engine", "max_step_size", "gravity"),
    "surface": ("mu", "mu2", "kp", "kd", "max_vel", "min_depth", "soft_cfm"),
    "probe": ("radius", "density", "mu", "drive", "effort_limit", "max_speed"),
}
DEFAULT_REALIZATION_SETTINGS = {
    "note": (
        "Gazebo-only settings. Geometry and named places come from the caller's "
        "world spec and are never overridden here."
    ),
    "physics": {
        "engine": "dartsim",
        "max_step_size": 0.001,
        "gravity": [0.0, 0.0, -9.81],
    },
    "surface": {
        "mu": 1.0,
        "mu2": 1.0,
        "kp": 1000000000000.0,
        "kd": 1.0,
        "max_vel": 0.01,
        "min_depth": 0.0,
        "soft_cfm": 0.0,
    },
    "probe": {
        "radius": 0.1,
        "density": 1000.0,
        "mu": 0.1,
        "drive": "joint velocity command on x and y prismatic joints",
        "effort_limit": 50.0,
        "max_speed": 0.25,
    },
}


class SpecError(Exception):
    """The caller did not pass a parsed world spec this translator can accept."""


class SpecMismatch(Exception):
    """The world spec does not match the realization. Gazebo has not been started."""

    def __init__(
        self,
        expected: dict,
        received: dict,
        *,
        reason: str | None = None,
        root: Path | None = None,
    ):
        self.expected = expected
        self.received = received
        self.reason = reason
        location = (
            "the built-in realizations directory"
            if root is None or Path(root).resolve() == REALIZATIONS.resolve()
            else f"realizations directory {_safe_repr(str(root))}"
        )
        if reason == "duplicate_request":
            message = (
                "multiple Gazebo realizations are registered for the requested world "
                "spec, so Gazebo was not started: expected id "
                f"{_safe_repr(expected['id'])}, "
                f"version {_safe_repr(expected['version'])} "
                "(duplicate realization files); "
                f"received id {_safe_repr(received['id'])}, "
                f"version {_safe_repr(received['version'])}, "
                f"format {_safe_repr(received['format'])}. "
                "Keep only one matching *.gazebo.json realization file for the "
                f"requested world id and version in {location}."
            )
        elif reason == "duplicate_document":
            message = (
                "multiple Gazebo realizations are registered for the received world "
                "spec, so Gazebo was not started: requested id "
                f"{_safe_repr(expected['id'])}, "
                f"version {_safe_repr(expected['version'])}; "
                f"received id {_safe_repr(received['id'])}, "
                f"version {_safe_repr(received['version'])}, "
                f"format {_safe_repr(received['format'])} "
                "(duplicate realization files). "
                "Keep only one matching *.gazebo.json realization file for the "
                f"received world id and version in {location}."
            )
        elif reason == "invalid_identity_file":
            message = (
                "the registered Gazebo realization has a missing or invalid "
                "world_id or world_version, so Gazebo was not started: expected id "
                f"{_safe_repr(expected['id'])}, "
                f"version {_safe_repr(expected['version'])}, "
                f"format {_safe_repr(expected['format'])}; "
                f"received id {_safe_repr(received['id'])}, "
                f"version {_safe_repr(received['version'])}, "
                f"format {_safe_repr(received['format'])}. "
                "Set world_id and world_version to non-empty strings in that "
                f"*.gazebo.json realization file in {location}."
            )
        elif reason == "invalid_format":
            message = (
                "the registered Gazebo realization has a missing or invalid "
                "world_format, so Gazebo was not started: expected id "
                f"{_safe_repr(expected['id'])}, "
                f"version {_safe_repr(expected['version'])}, "
                f"format {_safe_repr(expected['format'])}; "
                f"received id {_safe_repr(received['id'])}, "
                f"version {_safe_repr(received['version'])}, "
                f"format {_safe_repr(received['format'])}. "
                "Set world_format to a non-empty string in that *.gazebo.json "
                f"realization file in {location}."
            )
        elif reason == "invalid_identity":
            message = (
                "world spec identity is not valid for default Gazebo realization, so "
                f"Gazebo was not started: expected id {_safe_repr(expected['id'])}, "
                f"version {_safe_repr(expected['version'])}; "
                f"received id {_safe_repr(received['id'])}, "
                f"version {_safe_repr(received['version'])}, "
                f"format {_safe_repr(received['format'])}. "
                "Pass matching ASCII world_id and content_version tokens (1 to 128 "
                "characters starting with an ASCII letter or digit, followed by ASCII "
                "letters, digits, '.', '_', '+', or '-')."
            )
        elif reason == "unregistered":
            if root is not None and Path(root).resolve() != REALIZATIONS.resolve():
                remediation = (
                    f"Add a matching *.gazebo.json realization file in {location}, "
                    f"or pass a {FORMAT_04} world spec with the built-in realizations "
                    "directory."
                )
            else:
                remediation = (
                    f"Use a {FORMAT_04} world spec with matching valid world_id and "
                    f"content_version with {location}, or add a matching *.gazebo.json "
                    "realization file."
                )
            message = (
                "world spec has no matching Gazebo realization, so Gazebo was not "
                f"started: expected id {_safe_repr(expected['id'])}, "
                f"version {_safe_repr(expected['version'])} "
                "(no registered realization); "
                f"received id {_safe_repr(received['id'])}, "
                f"version {_safe_repr(received['version'])}, "
                f"format {_safe_repr(received['format'])}. "
                f"{remediation}"
            )
        else:
            message = (
                "world spec does not match this Gazebo realization, so Gazebo was not "
                f"started: expected id {_safe_repr(expected['id'])}, "
                f"version {_safe_repr(expected['version'])}, "
                f"format {_safe_repr(expected['format'])}; "
                f"received id {_safe_repr(received['id'])}, "
                f"version {_safe_repr(received['version'])}, "
                f"format {_safe_repr(received['format'])}. "
                "Pass the parsed world document, the SHA-256 of those bytes, and the same "
                "world id and content version. Example: translate(document, sha256=digest, "
                f"world_id={_safe_repr(expected['id'])}, "
                f"content_version={_safe_repr(expected['version'])})."
            )
        super().__init__(message)


class Unsupported(Exception):
    """A declared feature or extension setting has no faithful Gazebo mapping."""

    def __init__(self, world: object, version_: object, feature: str):
        self.world, self.version, self.feature = world, version_, feature
        world_text = world if type(world) is str else _safe_repr(world)
        version_text = version_ if type(version_) is str else _safe_repr(version_)
        super().__init__(f"UNSUPPORTED: {world_text} {version_text}: {feature}")


def _identity(world_id, version, world_format) -> dict:
    return {"id": world_id, "version": version, "format": world_format}


def _require_sha256(digest: str) -> None:
    if type(digest) is not str or SHA256.fullmatch(digest) is None:
        raise SpecError(
            "sha256 must be the 64-character lowercase hexadecimal digest of the "
            f"world spec bytes. Received {_safe_repr(digest)}. "
            "Example: translate(document, sha256=hashlib.sha256(raw).hexdigest(), "
            "world_id='hallway-open', content_version='0.1.0')."
        )


_MISSING = object()


def _raw_get(mapping: dict, key: str, default=None):
    """Read ``key`` from raw ``dict`` storage, bypassing subclass ``.get()`` overrides."""
    return dict.get(mapping, key, default)


def _optional_value(mapping: dict, key: str):
    """Read an optional key from raw ``dict`` storage, bypassing subclass overrides."""
    return dict.get(mapping, key, _MISSING)


def _require_document(document) -> dict:
    if not isinstance(document, dict):
        raise SpecError(
            "document must be the parsed world spec object, not a path and not "
            f"{type(document).__name__}. Pass the object together with its SHA-256, "
            "world id and content version."
        )
    return {
        "id": _raw_get(document, "id"),
        "version": _raw_get(document, "content_version"),
        "format": _raw_get(document, "format"),
    }


def load_realizations(root: Path = REALIZATIONS) -> list[dict]:
    """Return the Gazebo realization files shipped with this package."""
    root_path = Path(root)
    try:
        lst = os.lstat(root_path)
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as exc:
        detail = (
            exc.strerror
            if isinstance(exc, OSError) and exc.strerror
            else type(exc).__name__
        )
        raise SpecError(f"{root_path} could not be accessed: {detail}.") from exc
    if stat.S_ISLNK(lst.st_mode):
        try:
            st = os.stat(root_path)
        except OSError as exc:
            if isinstance(exc, (FileNotFoundError, NotADirectoryError)) or (
                exc.errno == errno.ELOOP
            ):
                raise SpecError(f"{root_path} is not a directory.") from exc
            detail = exc.strerror or type(exc).__name__
            raise SpecError(f"{root_path} could not be accessed: {detail}.") from exc
    else:
        st = lst
    if not stat.S_ISDIR(st.st_mode):
        raise SpecError(f"{root_path} is not a directory.")
    loaded = []
    try:
        with os.scandir(root_path) as it:
            paths = sorted(
                (
                    Path(entry.path)
                    for entry in it
                    if entry.name.endswith(".gazebo.json")
                ),
                key=str,
            )
    except (OSError, ValueError) as exc:
        detail = (
            exc.strerror
            if isinstance(exc, OSError) and exc.strerror
            else type(exc).__name__
        )
        raise SpecError(f"{root_path} could not be listed: {detail}.") from exc
    for path in paths:
        try:
            text = read_regular_file_text(path)
        except UnicodeDecodeError as exc:
            raise SpecError(f"{path.name} is not valid UTF-8: {exc.reason}.") from exc
        except (OSError, ValueError) as exc:
            detail = (
                exc.strerror
                if isinstance(exc, OSError) and exc.strerror
                else type(exc).__name__
            )
            raise SpecError(f"{path.name} could not be read: {detail}.") from exc
        try:
            data = strict_json_loads(text)
        except json.JSONDecodeError as exc:
            raise SpecError(f"{path.name} is not valid JSON: {exc.msg}.") from exc
        except ValueError as exc:
            raise SpecError(f"{path.name} is not valid JSON: {exc}.") from exc
        if not isinstance(data, dict):
            raise SpecError(
                f"{path.name} must contain a JSON object, got {type(data).__name__}."
            )
        if "_path" in data:
            raise SpecError(
                f"{path.name} must not define reserved internal key '_path'."
            )
        data["_path"] = path.name
        loaded.append(data)
    return loaded


_EXACT_SCALAR_TYPES = (type(None), str, int, float, bool)


def _same_value(left, right) -> bool:
    return (
        type(left) is type(right)
        and type(left) in _EXACT_SCALAR_TYPES
        and left == right
    )


def _same_identity(left: tuple, right: tuple) -> bool:
    return len(left) == len(right) and all(
        _same_value(a, b) for a, b in zip(left, right)
    )


def _unvalidated_key_sig(key) -> tuple | None:
    """Return an unambiguous exact-type, NaN-reflexive hashable signature for a dict key."""
    tokens: list = []
    stack = [key]
    while stack:
        item = stack.pop()
        item_type = type(item)
        if item_type is float:
            tokens.append((float, "nan" if math.isnan(item) else item))
        elif item_type in _EXACT_SCALAR_TYPES:
            tokens.append((item_type, item))
        elif item_type is tuple:
            tokens.append(("tuple", len(item)))
            stack.extend(reversed(item))
        else:
            return None
    return tuple(tokens)


def _same_unvalidated_value(left, right) -> bool:
    """Compare identity values iteratively with exact types, treating NaN as equal to NaN."""
    memo: dict[tuple[int, int], bool] = {}
    active: list[tuple[int, int]] = []
    active_index: dict[tuple[int, int], int] = {}
    inf_dep = 1 << 60
    frames: list[dict] = []
    result = True
    result_dep = inf_dep
    pending: tuple[object, object] | None = (left, right)

    while True:
        if pending is not None:
            a, b = pending
            pending = None
            a_type = type(a)
            if a_type is not type(b):
                result, result_dep = False, inf_dep
            elif a_type is float:
                result, result_dep = (
                    ((math.isnan(a) and math.isnan(b)) or a == b),
                    inf_dep,
                )
            elif a_type in _EXACT_SCALAR_TYPES:
                result, result_dep = (a == b), inf_dep
            elif a_type in (list, tuple):
                if len(a) != len(b):
                    result, result_dep = False, inf_dep
                elif not a:
                    result, result_dep = True, inf_dep
                else:
                    pair = (id(a), id(b))
                    cached = memo.get(pair)
                    if cached is not None:
                        result, result_dep = cached, inf_dep
                    elif (hit := active_index.get(pair)) is not None:
                        result, result_dep = True, hit
                    else:
                        pairs = list(zip(a, b))
                        entry = len(active)
                        active.append(pair)
                        active_index[pair] = entry
                        frames.append(
                            {
                                "kind": "pairs",
                                "pair": pair,
                                "entry": entry,
                                "min_dep": inf_dep,
                                "pairs": pairs,
                                "idx": 0,
                            }
                        )
                        pending = pairs[0]
                        continue
            elif a_type is dict:
                if len(a) != len(b):
                    result, result_dep = False, inf_dep
                elif not a:
                    result, result_dep = True, inf_dep
                else:
                    pair = (id(a), id(b))
                    cached = memo.get(pair)
                    if cached is not None:
                        result, result_dep = cached, inf_dep
                    elif (hit := active_index.get(pair)) is not None:
                        result, result_dep = True, hit
                    elif all(type(k) is str for k in a) and all(
                        type(k) is str for k in b
                    ):
                        pairs = []
                        missing = False
                        for key, value in a.items():
                            if key not in b:
                                missing = True
                                break
                            pairs.append((value, b[key]))
                        if missing:
                            result, result_dep = False, inf_dep
                        else:
                            entry = len(active)
                            active.append(pair)
                            active_index[pair] = entry
                            frames.append(
                                {
                                    "kind": "pairs",
                                    "pair": pair,
                                    "entry": entry,
                                    "min_dep": inf_dep,
                                    "pairs": pairs,
                                    "idx": 0,
                                }
                            )
                            pending = pairs[0]
                            continue
                    else:
                        a_groups: dict[tuple, list] = {}
                        b_groups: dict[tuple, list] = {}
                        valid = True
                        for key, value in a.items():
                            sig = _unvalidated_key_sig(key)
                            if sig is None:
                                valid = False
                                break
                            a_groups.setdefault(sig, []).append(value)
                        if valid:
                            for key, value in b.items():
                                sig = _unvalidated_key_sig(key)
                                if sig is None:
                                    valid = False
                                    break
                                b_groups.setdefault(sig, []).append(value)
                        if not valid or len(a_groups) != len(b_groups):
                            result, result_dep = False, inf_dep
                        else:
                            singles = []
                            multis = []
                            for sig, a_vals in a_groups.items():
                                b_vals = b_groups.get(sig)
                                if b_vals is None or len(a_vals) != len(b_vals):
                                    valid = False
                                    break
                                if len(a_vals) == 1:
                                    singles.append((a_vals[0], b_vals[0]))
                                else:
                                    multis.append((a_vals, b_vals))
                            if not valid:
                                result, result_dep = False, inf_dep
                            else:
                                entry = len(active)
                                active.append(pair)
                                active_index[pair] = entry
                                if multis:
                                    frame = {
                                        "kind": "groups",
                                        "pair": pair,
                                        "entry": entry,
                                        "min_dep": inf_dep,
                                        "singles": singles,
                                        "s_idx": 0,
                                        "multis": multis,
                                        "m_idx": 0,
                                        "a_idx": 0,
                                        "unmatched": [],
                                        "u_pos": 0,
                                    }
                                    frames.append(frame)
                                    if singles:
                                        pending = singles[0]
                                    else:
                                        a_vals, b_vals = multis[0]
                                        frame["unmatched"] = list(range(len(b_vals)))
                                        pending = (a_vals[0], b_vals[0])
                                else:
                                    frames.append(
                                        {
                                            "kind": "pairs",
                                            "pair": pair,
                                            "entry": entry,
                                            "min_dep": inf_dep,
                                            "pairs": singles,
                                            "idx": 0,
                                        }
                                    )
                                    pending = singles[0]
                                continue
            else:
                result, result_dep = False, inf_dep

        while frames:
            frame = frames[-1]
            frame["min_dep"] = min(frame["min_dep"], result_dep)
            if frame["kind"] == "pairs":
                if not result:
                    done_val = False
                else:
                    frame["idx"] += 1
                    if frame["idx"] < len(frame["pairs"]):
                        pending = frame["pairs"][frame["idx"]]
                        break
                    done_val = True
            elif frame["s_idx"] < len(frame["singles"]):
                if not result:
                    done_val = False
                else:
                    frame["s_idx"] += 1
                    if frame["s_idx"] < len(frame["singles"]):
                        pending = frame["singles"][frame["s_idx"]]
                        break
                    a_vals, b_vals = frame["multis"][0]
                    frame["unmatched"] = list(range(len(b_vals)))
                    pending = (a_vals[0], b_vals[0])
                    break
            else:
                a_vals, b_vals = frame["multis"][frame["m_idx"]]
                if result:
                    frame["unmatched"].pop(frame["u_pos"])
                    frame["a_idx"] += 1
                    if frame["a_idx"] < len(a_vals):
                        frame["u_pos"] = 0
                        pending = (
                            a_vals[frame["a_idx"]],
                            b_vals[frame["unmatched"][0]],
                        )
                        break
                    frame["m_idx"] += 1
                    if frame["m_idx"] < len(frame["multis"]):
                        next_a, next_b = frame["multis"][frame["m_idx"]]
                        frame["a_idx"] = 0
                        frame["unmatched"] = list(range(len(next_b)))
                        frame["u_pos"] = 0
                        pending = (next_a[0], next_b[0])
                        break
                    done_val = True
                else:
                    frame["u_pos"] += 1
                    if frame["u_pos"] < len(frame["unmatched"]):
                        pending = (
                            a_vals[frame["a_idx"]],
                            b_vals[frame["unmatched"][frame["u_pos"]]],
                        )
                        break
                    done_val = False

            frames.pop()
            pair = frame["pair"]
            active.pop()
            active_index.pop(pair)
            dep = frame["min_dep"]
            if dep >= frame["entry"]:
                memo[pair] = done_val
                result_dep = inf_dep
            else:
                result_dep = dep
            result = done_val
        else:
            return result


def _same_unvalidated_identity(left: tuple, right: tuple) -> bool:
    return len(left) == len(right) and all(
        _same_unvalidated_value(a, b) for a, b in zip(left, right)
    )


def _declared_expected_and_reason(
    declared: list[dict],
    world_id: str,
    content_version: str,
    received: dict | None = None,
) -> tuple[dict, str | None]:
    """Identity and refusal reason the SpecMismatch error should report.

    The realization declared for the requested id and version, else the one declared for
    the document that arrived, else the only one declared.
    """
    scope = "request"
    chosen = [
        item
        for item in declared
        if _same_value(item.get("world_id"), world_id)
        and _same_value(item.get("world_version"), content_version)
    ]
    if not chosen and received is not None:
        scope = "document"
        chosen = [
            item
            for item in declared
            if _same_value(item.get("world_id"), received["id"])
            and _same_value(item.get("world_version"), received["version"])
        ]
    if len(chosen) > 1:
        reason = "duplicate_request" if scope == "request" else "duplicate_document"
        return _identity(world_id, content_version, None), reason
    if len(chosen) == 1:
        item = chosen[0]
    elif len(declared) == 1:
        item = declared[0]
    else:
        return _identity(world_id, content_version, None), "unregistered"
    world_id_val = item.get("world_id")
    world_version_val = item.get("world_version")
    world_format = item.get("world_format")
    if (
        type(world_id_val) is not str
        or not world_id_val
        or type(world_version_val) is not str
        or not world_version_val
    ):
        reason = "invalid_identity_file"
    elif type(world_format) is not str or not world_format:
        reason = "invalid_format"
    else:
        reason = None
    return _identity(world_id_val, world_version_val, world_format), reason


def default_realization(
    world_id: str, world_version: str, *, world_format: str = FORMAT_04
) -> dict:
    """Return canonical Gazebo-only realization settings for a world identity."""
    return {
        "world_id": world_id,
        "world_version": world_version,
        "world_format": world_format,
        **copy.deepcopy(DEFAULT_REALIZATION_SETTINGS),
    }


def _valid_identity_token(value) -> bool:
    return type(value) is str and IDENTITY_TOKEN.fullmatch(value) is not None


def accept(
    document: dict,
    *,
    sha256: str,
    world_id: str,
    content_version: str,
    root: Path = REALIZATIONS,
) -> dict:
    """Return the realization that builds this spec, or refuse before Gazebo starts.

    ``document`` is the parsed world spec. ``sha256`` is the digest of the bytes
    the caller parsed. Nothing in this package opens a world file.

    Explicit ``*.gazebo.json`` realizations always take precedence and cannot be
    bypassed by format drift. When using the built-in ``REALIZATIONS`` directory,
    any ``livingproof-world/0.4`` spec whose identity matches the caller's
    request and has no explicit realization dispatches to
    :func:`default_realization`.
    """
    _require_sha256(sha256)
    received = _require_document(document)
    declared = load_realizations(root)
    request_declared = [
        item
        for item in declared
        if _same_value(item.get("world_id"), world_id)
        and _same_value(item.get("world_version"), content_version)
    ]
    matches = [
        item
        for item in request_declared
        if all(
            type(item.get(key)) is str and item.get(key)
            for key in ("world_id", "world_version", "world_format")
        )
        and _same_value(item.get("world_id"), received["id"])
        and _same_value(item.get("world_version"), received["version"])
        and _same_value(item.get("world_format"), received["format"])
    ]
    if len(request_declared) == 1 and len(matches) == 1:
        return matches[0]
    declared_for_request_or_doc = bool(request_declared) or any(
        _same_identity(
            (item.get("world_id"), item.get("world_version")),
            (received["id"], received["version"]),
        )
        for item in declared
    )
    if (
        Path(root).resolve() == REALIZATIONS.resolve()
        and not declared_for_request_or_doc
        and _same_value(received["format"], FORMAT_04)
        and _valid_identity_token(world_id)
        and _valid_identity_token(content_version)
        and _same_identity(
            (world_id, content_version), (received["id"], received["version"])
        )
    ):
        return default_realization(world_id, content_version, world_format=FORMAT_04)
    expected, reason = _declared_expected_and_reason(
        declared, world_id, content_version, received
    )
    if (
        reason == "unregistered"
        and Path(root).resolve() == REALIZATIONS.resolve()
        and not declared_for_request_or_doc
        and _same_value(received["format"], FORMAT_04)
        and _same_unvalidated_identity(
            (world_id, content_version), (received["id"], received["version"])
        )
        and not (
            _valid_identity_token(world_id) and _valid_identity_token(content_version)
        )
    ):
        reason = "invalid_identity"
    # When the request names a spec the document itself does not, and expected
    # resolved to the document's declared realization, report the request.
    # Otherwise report the document, which is the spec that arrived.
    if not _same_identity(
        (world_id, content_version), (received["id"], received["version"])
    ) and _same_identity(
        (expected["id"], expected["version"]), (received["id"], received["version"])
    ):
        received = _identity(world_id, content_version, received["format"])
    raise SpecMismatch(expected, received, reason=reason, root=root)


def _visual_colour(geometry: dict) -> str:
    """Visual RGBA for a world geometry element (rendering only)."""
    if geometry["role"] == "obstacle":
        size = geometry.get("size")
        try:
            height = float(size[2])
        except (TypeError, ValueError, IndexError):
            height = 0.0
        if height >= TALL_OBSTACLE_MIN_HEIGHT:
            return TALL_OBSTACLE_COLOUR
    return ROLE_COLOURS[geometry["role"]]


def _visual_material(colour: str) -> str:
    """SDF material for an RGBA string, plus the visual <transparency> OGRE2 honours.

    OGRE2 does not treat the alpha channel of <diffuse>/<ambient> as opacity; the
    SDF <transparency> element of the visual (0 = opaque, 1 = fully transparent)
    is what makes a visual translucent in rendered frames.
    """
    xml = f"<material><diffuse>{colour}</diffuse><ambient>{colour}</ambient></material>"
    try:
        alpha = float(colour.split()[3])
    except (IndexError, ValueError):
        alpha = 1.0
    if alpha < 1.0:
        xml += f"<transparency>{round(1.0 - alpha, 6)!r}</transparency>"
    return xml


def translate(
    document: dict,
    *,
    sha256: str,
    world_id: str,
    content_version: str,
    root: Path = REALIZATIONS,
) -> str:
    """Translate the caller's world spec to SDF. Gazebo is not started."""
    return to_sdf(
        document,
        accept(
            document,
            sha256=sha256,
            world_id=world_id,
            content_version=content_version,
            root=root,
        ),
        sha256=sha256,
    )


def _number(value) -> bool:
    return type(value) in (int, float)


def _finite_number(value) -> bool:
    if not _number(value):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


_SAFE_REPR_MAX_ITEMS = 8
_SAFE_REPR_MAX_DEPTH = 4


def _safe_repr(value, *, _depth: int = 0, _seen: set[int] | None = None) -> str:
    """Format ``value`` without hitting Python's integer string-length or recursion limits.

    On ``ValueError`` or ``RecursionError``, exact ``tuple`` and ``list`` containers
    are summarized recursively with bounded item count, depth, and cycle markers.
    """
    try:
        return repr(value)
    except (ValueError, RecursionError):
        if isinstance(value, int):
            return f"<int with {int.bit_length(value)} bits>"
        if type(value) in (tuple, list) and _depth < _SAFE_REPR_MAX_DEPTH:
            seen = set() if _seen is None else _seen
            obj_id = id(value)
            if obj_id in seen:
                return "(...)" if type(value) is tuple else "[...]"
            seen.add(obj_id)
            try:
                total = len(value)
                snapshot = list(value[:_SAFE_REPR_MAX_ITEMS])
                parts = [
                    _safe_repr(item, _depth=_depth + 1, _seen=seen) for item in snapshot
                ]
            finally:
                seen.discard(obj_id)
            if total > _SAFE_REPR_MAX_ITEMS:
                parts.append(f"... ({total} items)")
            if type(value) is tuple:
                suffix = "," if total == 1 else ""
                return f"({', '.join(parts)}{suffix})"
            return f"[{', '.join(parts)}]"
        return f"<{type(value).__name__}>"


def _first_unknown_key(mapping, allowed):
    """Return the first key in ``mapping`` outside ``allowed`` without mixed-type or huge-int errors."""
    raw_keys = list(dict.keys(mapping)) if isinstance(mapping, dict) else []
    keys = raw_keys + list(mapping)
    extra = [key for key in keys if type(key) is not str or key not in allowed]
    if not extra:
        return None
    return min(
        extra,
        key=lambda key: (
            (0, key) if type(key) is str else (1, type(key).__name__, _safe_repr(key))
        ),
    )


def _probe_mass_inertia(radius_raw, density_raw) -> tuple[float, float] | None:
    """Return finite positive ``(mass, inertia)`` for a probe sphere, else ``None``."""
    try:
        radius = float(radius_raw)
        density = float(density_raw)
    except OverflowError:
        return None
    if not (
        math.isfinite(radius)
        and radius > 0.0
        and math.isfinite(density)
        and density > 0.0
    ):
        return None
    r3 = math.nan
    mass = math.nan
    inertia = math.nan
    try:
        r3 = radius**3
        mass = density * 4.0 / 3.0 * math.pi * r3
        inertia = 0.4 * mass * radius * radius
    except OverflowError:
        pass
    if not (
        math.isfinite(r3)
        and r3 >= sys.float_info.min
        and density >= sys.float_info.min
        and math.isfinite(mass)
        and mass >= sys.float_info.min
        and 0.4 * mass >= sys.float_info.min
        and math.isfinite(inertia)
        and inertia >= sys.float_info.min
    ):
        # Avoid premature overflow/underflow or subnormal precision loss when the
        # true mass and inertia are representable finite positive floats.
        m_coef, e_coef = math.frexp(4.0 / 3.0 * math.pi)
        m_d, e_d = math.frexp(density)
        m_r, e_r = math.frexp(radius)
        mass_m, mass_e_extra = math.frexp(m_coef * m_d * (m_r**3))
        mass_e = e_coef + e_d + 3 * e_r + mass_e_extra
        inertia_m, inertia_e_extra = math.frexp(0.4 * mass_m * (m_r**2))
        inertia_e = mass_e + 2 * e_r + inertia_e_extra
        try:
            mass = math.ldexp(mass_m, mass_e)
            inertia = math.ldexp(inertia_m, inertia_e)
        except OverflowError:
            return None
        if not (
            math.isfinite(mass)
            and mass > 0.0
            and math.isfinite(inertia)
            and inertia > 0.0
        ):
            return None
    return mass, inertia


def _list_snapshot(
    value: object, *, exact_len: int | None = None, min_len: int = 0
) -> list | None:
    """Validate ``value`` is a ``list`` and reject lying-``__len__`` subclasses."""
    if not isinstance(value, list):
        return None
    if type(value) is list:
        n = len(value)
        if exact_len is not None and n != exact_len:
            return None
        if n < min_len:
            return None
        return list(value)
    try:
        if exact_len is not None:
            if len(value) != exact_len:
                return None
            items = list(itertools.islice(value, exact_len + 1))
            if len(items) != exact_len or len(value) != exact_len:
                return None
            return items
        n = len(value)
        if n < min_len or n > sys.maxsize - 1:
            return None
        items = list(itertools.islice(value, n + 1))
        if len(items) != n or len(value) != n:
            return None
        return items
    except OverflowError:
        return None


def _snapshot_vec3(
    value, label: str, *, positive: bool = False
) -> tuple[list | None, str | None]:
    items = _list_snapshot(value, exact_len=3)
    if items is None or not all(_finite_number(item) for item in items):
        return None, f"{label} must be a list of 3 finite numbers"
    if positive and any(item <= 0 for item in items):
        return None, f"{label} values must be positive"
    return items, None


def _vec3_problem(value, label: str, *, positive: bool = False) -> str | None:
    _, problem = _snapshot_vec3(value, label, positive=positive)
    return problem


def is_pitched_ramp(geometry: dict) -> bool:
    return geometry.get("role") == "ramp" and geometry.get("type") == "box"


def is_stepped_ramp(geometry: dict) -> bool:
    return geometry.get("role") == "ramp" and geometry.get("type") == "steps"


def _axis_index(geometry: dict) -> int:
    return 0 if geometry["axis"] == "x" else 1


def _quat_conj(
    q: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (q[0], -q[1], -q[2], -q[3])


def _quat_from_axis_angle(
    axis: tuple[float, float, float], angle_rad: float
) -> tuple[float, float, float, float]:
    ax, ay, az = axis
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    if norm < 1e-12:
        return _IDENTITY_QUAT
    half = 0.5 * angle_rad
    s = math.sin(half) / norm
    return (math.cos(half), ax * s, ay * s, az * s)


def _quat_rotate(
    q: tuple[float, float, float, float], v: tuple[float, float, float]
) -> tuple[float, float, float]:
    w, x, y, z = q
    vx, vy, vz = v
    max_abs = max(abs(vx), abs(vy), abs(vz))
    scale = 1.0
    if max_abs > 0.25 * sys.float_info.max and math.isfinite(max_abs):
        # Exact power-of-two downscale keeps (2*y)*vz - (2*z)*vy finite without rounding.
        vx *= 0.25
        vy *= 0.25
        vz *= 0.25
        scale = 4.0
    if math.isfinite(max_abs):
        tx = (2.0 * y) * vz - (2.0 * z) * vy
        ty = (2.0 * z) * vx - (2.0 * x) * vz
        tz = (2.0 * x) * vy - (2.0 * y) * vx
    else:
        tx = 2.0 * (y * vz - z * vy)
        ty = 2.0 * (z * vx - x * vz)
        tz = 2.0 * (x * vy - y * vx)
    rx = vx + w * tx + (y * tz - z * ty)
    ry = vy + w * ty + (z * tx - x * tz)
    rz = vz + w * tz + (x * ty - y * tx)
    if scale != 1.0:
        return (rx * scale, ry * scale, rz * scale)
    return (rx, ry, rz)


def pitched_ramp_box(
    geometry: dict,
) -> tuple[list[float], tuple[float, float, float], tuple[float, float, float, float]]:
    """Return ``(local_size, rpy, quat)`` matching livingproof-world/0.4 pitched ramps.

    In livingproof-world/0.4, ``size`` is ``[length, width, thickness]`` in the ramp's
    own frame where ``length`` runs along ``axis`` and positive ``pitch_deg`` raises
    the ``+axis`` end. SDF applies ``R = Rz(yaw) * Ry(pitch) * Rx(roll)``.
    """
    length, width, thickness = (float(v) for v in geometry["size"])
    theta = math.radians(float(geometry["pitch_deg"]))
    if geometry["axis"] == "x":
        return (
            [length, width, thickness],
            (0.0, -theta, 0.0),
            _quat_from_axis_angle((0.0, 1.0, 0.0), -theta),
        )
    return (
        [width, length, thickness],
        (theta, 0.0, 0.0),
        _quat_from_axis_angle((1.0, 0.0, 0.0), theta),
    )


def _fraction_to_float(val: Fraction) -> float:
    try:
        return float(val)
    except OverflowError:
        return -math.inf if val < 0 else math.inf


def _pitched_ramp_corners_exact(
    local_size: list[float],
    quat: tuple[float, float, float, float],
    centre: tuple[float, float, float],
) -> list[tuple[Fraction, Fraction, Fraction]] | None:
    """Exact rational world-frame corners of a pitched ramp box, or None if non-finite."""
    if not all(_finite_number(v) for v in (*local_size, *quat, *centre)):
        return None
    q_f = (
        Fraction(quat[0]),
        Fraction(quat[1]),
        Fraction(quat[2]),
        Fraction(quat[3]),
    )
    is_zero_quat = not any(q_f)
    c_f = (Fraction(centre[0]), Fraction(centre[1]), Fraction(centre[2]))
    hx_f, hy_f, hz_f = (Fraction(v) / 2 for v in local_size)
    corners_exact: list[tuple[Fraction, Fraction, Fraction]] = []
    for sx_i in (-1, 1):
        for sy_i in (-1, 1):
            for sz_i in (-1, 1):
                local_off = (sx_i * hx_f, sy_i * hy_f, sz_i * hz_f)
                off_f = (
                    local_off if is_zero_quat else _quat_rotate_rational(q_f, local_off)
                )
                corners_exact.append(
                    (
                        c_f[0] + off_f[0],
                        c_f[1] + off_f[1],
                        c_f[2] + off_f[2],
                    )
                )
    return corners_exact


def pitched_ramp_corners(geometry: dict) -> list[tuple[float, float, float]]:
    """Eight world-frame corners of a pitched ramp box."""
    local_size, _, quat = pitched_ramp_box(geometry)
    centre = geometry["centre"]
    raw_size = geometry["size"]
    axis_idx = _axis_index(geometry)
    local_size_exact = (
        [raw_size[0], raw_size[1], raw_size[2]]
        if axis_idx == 0
        else [raw_size[1], raw_size[0], raw_size[2]]
    )
    c = (float(centre[0]), float(centre[1]), float(centre[2]))
    all_finite = all(math.isfinite(v) for v in (*local_size, *quat, *c))

    def _exact_corners() -> list[tuple[float, float, float]]:
        norm_size = [v if type(v) is int else float(v) for v in local_size_exact]
        norm_centre = (
            centre[0] if type(centre[0]) is int else float(centre[0]),
            centre[1] if type(centre[1]) is int else float(centre[1]),
            centre[2] if type(centre[2]) is int else float(centre[2]),
        )
        corners_exact = _pitched_ramp_corners_exact(norm_size, quat, norm_centre)
        assert corners_exact is not None
        return [
            (
                _fraction_to_float(corner[0]),
                _fraction_to_float(corner[1]),
                _fraction_to_float(corner[2]),
            )
            for corner in corners_exact
        ]

    if all_finite and (
        any(2.0 * (0.5 * v) != v for v in local_size)
        or _has_subnormal((*local_size, *c))
        or any(abs(v) > 1e6 for v in (*local_size, *c))
    ):
        return _exact_corners()
    hx, hy, hz = (0.5 * v for v in local_size)
    plane_scale = max(abs(hy if axis_idx == 1 else hx), abs(hz))
    corners: list[tuple[float, float, float]] = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                off = _quat_rotate(quat, (sx * hx, sy * hy, sz * hz))
                corner = (c[0] + off[0], c[1] + off[1], c[2] + off[2])
                if all_finite and (
                    not all(math.isfinite(v) for v in (*off, *corner))
                    or abs(off[axis_idx]) <= 1e-6 * plane_scale
                    or abs(off[2]) <= 1e-6 * plane_scale
                    or any(
                        (scale := max(abs(c[i]), abs(off[i]))) > 0.0
                        and abs(corner[i]) <= 1e-6 * scale
                        for i in range(3)
                    )
                ):
                    return _exact_corners()
                corners.append(corner)
    return corners


def stepped_ramp_steps(geometry: dict) -> list[dict]:
    """Expand a stepped ramp into axis-aligned step boxes (low to high).

    Each box has equal horizontal run and cross-width, with cumulatively
    increasing height (``(k + 1) * rise``) resting on the ramp base.
    """
    axis = _axis_index(geometry)
    count = int(geometry["steps"])
    centre_in = geometry["centre"]
    size_in = geometry["size"]
    run = float(size_in[axis]) / count
    rise = float(size_in[2]) / count
    base = float(centre_in[2]) - float(size_in[2]) / 2.0
    sign = 1.0 if geometry["uphill"] == "+" else -1.0
    start = float(centre_in[axis]) - sign * float(size_in[axis]) / 2.0
    boxes = []
    for k in range(count):
        lo, hi = sorted((start + sign * k * run, start + sign * (k + 1) * run))
        height = (k + 1) * rise
        centre = [0.0, 0.0, base + height / 2.0]
        size = [0.0, 0.0, height]
        midpoint = lo + 0.5 * (hi - lo) if (lo < 0.0) == (hi < 0.0) else 0.5 * (lo + hi)
        centre[axis], size[axis] = midpoint, run
        centre[1 - axis], size[1 - axis] = (
            float(centre_in[1 - axis]),
            float(size_in[1 - axis]),
        )
        boxes.append(
            {
                "name": f"{geometry['name']}-step-{k + 1}",
                "collision_name": f"step-{k + 1}",
                "centre": centre,
                "size": size,
            }
        )
    return boxes


def geometry_primitives(geometry: list[dict]) -> list[dict]:
    """Expand world geometry items into solid oriented-box primitives.

    Each primitive keeps the declared world geometry ``name`` so contact reports
    always match the world document verbatim (including stepped ramp sub-boxes).
    """
    primitives: list[dict] = []
    for item in geometry:
        name = item["name"]
        role = item.get("role", "wall")
        if is_pitched_ramp(item):
            local_size, rpy, quat = pitched_ramp_box(item)
            primitives.append(
                {
                    "name": name,
                    "collision_name": "collision",
                    "role": role,
                    "centre": [float(v) for v in item["centre"]],
                    "size": local_size,
                    "rpy": rpy,
                    "quat": quat,
                }
            )
        elif is_stepped_ramp(item):
            for step in stepped_ramp_steps(item):
                primitives.append(
                    {
                        "name": name,
                        "collision_name": step["collision_name"],
                        "role": role,
                        "centre": step["centre"],
                        "size": step["size"],
                        "rpy": (0.0, 0.0, 0.0),
                        "quat": _IDENTITY_QUAT,
                    }
                )
        else:
            primitives.append(
                {
                    "name": name,
                    "collision_name": "collision",
                    "role": role,
                    "centre": [float(v) for v in item["centre"]],
                    "size": [float(v) for v in item["size"]],
                    "rpy": (0.0, 0.0, 0.0),
                    "quat": _IDENTITY_QUAT,
                }
            )
    return primitives


def _point_aabb_distance(
    point: tuple[float, float, float], half: tuple[float, float, float]
) -> float:
    return math.hypot(
        *(max(-half[i] - point[i], 0.0, point[i] - half[i]) for i in range(3))
    )


def _normalize_quat_float(
    quat: tuple[float, float, float, float] | list[float],
) -> tuple[float, float, float, float]:
    qf = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
    if not all(math.isfinite(v) for v in qf):
        return (math.nan, math.nan, math.nan, math.nan)
    if qf == _IDENTITY_QUAT:
        return _IDENTITY_QUAT
    qscale = max(abs(v) for v in qf)
    if qscale == 0.0:
        return _IDENTITY_QUAT
    qs = (qf[0] / qscale, qf[1] / qscale, qf[2] / qscale, qf[3] / qscale)
    qnorm = math.sqrt(sum(v * v for v in qs))
    return (qs[0] / qnorm, qs[1] / qnorm, qs[2] / qnorm, qs[3] / qnorm)


_FLOAT64_EPS = math.ldexp(1.0, -52)


def _two_sum_err(a: float, b: float) -> float:
    """Rounding error of IEEE-754 ``a + b`` (``inf`` on overflow or non-finite inputs)."""
    s = a + b
    b_virt = s - a
    a_virt = s - b_virt
    err = (a - a_virt) + (b - b_virt)
    return (
        err
        if math.isfinite(s)
        and math.isfinite(b_virt)
        and math.isfinite(a_virt)
        and math.isfinite(err)
        else math.inf
    )


def _has_subnormal(values) -> bool:
    return any(0.0 < abs(v) < sys.float_info.min for v in values)


def _safe_float(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        out = float(value)  # type: ignore[arg-type]
    except (OverflowError, TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _safe_vec(
    value: object, length: int, *, exact: bool = False
) -> tuple[float, ...] | None:
    """Return ``length`` finite floats, rejecting strings, bytes, and ranges.

    When ``exact=True``, each element must also be an exact ``int`` or ``float``.
    """
    if not isinstance(value, Sequence) or isinstance(
        value, (str, UserString, bytes, bytearray, memoryview, range)
    ):
        return None
    try:
        if len(value) != length:
            return None
    except OverflowError:
        return None
    out: list[float] = []
    for v in value:
        if len(out) == length:
            return None
        if exact and not _number(v):
            return None
        fval = _safe_float(v)
        if fval is None:
            return None
        out.append(fval)
    if len(out) != length:
        return None
    return tuple(out)


def _safe_raw_and_float_vec(
    value: object, length: int
) -> tuple[tuple[int | float, ...], tuple[float, ...]] | None:
    """Return exact raw ``int``/``float`` values and finite float values in one pass."""
    if not isinstance(value, Sequence) or isinstance(
        value, (str, UserString, bytes, bytearray, memoryview, range)
    ):
        return None
    try:
        if len(value) != length:
            return None
    except OverflowError:
        return None
    raw_out: list[int | float] = []
    float_out: list[float] = []
    for v in value:
        if len(raw_out) == length:
            return None
        if not _number(v):
            return None
        fval = _safe_float(v)
        if fval is None:
            return None
        raw_out.append(v)
        float_out.append(fval)
    if len(raw_out) != length:
        return None
    return tuple(raw_out), tuple(float_out)


def _safe_distance_raw_and_float_vec(
    value: object, length: int
) -> tuple[tuple[int | float, ...], tuple[float, ...]] | None:
    """Return raw exact ``int``/``float`` values (parsing plain ``str``) and finite floats.

    Rejects ``bool`` and subclasses of ``int``, ``float``, ``Decimal``, and ``str``,
    while preserving plain numeric-string inputs accepted by ``ray_box_distance``.
    """
    if not isinstance(value, Sequence) or isinstance(
        value, (str, UserString, bytes, bytearray, memoryview, range)
    ):
        return None
    try:
        if len(value) != length:
            return None
    except OverflowError:
        return None
    raw_out: list[int | float] = []
    float_out: list[float] = []
    for v in value:
        if len(raw_out) == length:
            return None
        if type(v) not in (int, float, str):
            return None
        fval = _safe_float(v)
        if fval is None:
            return None
        raw_out.append(v if type(v) in (int, float) else fval)
        float_out.append(fval)
    if len(raw_out) != length:
        return None
    return tuple(raw_out), tuple(float_out)


def point_box_distance(
    point: tuple[float, float, float] | list[float], box: dict
) -> float:
    """Euclidean distance from a world-frame point to a solid oriented box (0 inside)."""
    signed = point_box_signed_distance(point, box)
    return signed if math.isnan(signed) else max(0.0, signed)


def _quat_rotate_rational(
    q: tuple[Fraction, Fraction, Fraction, Fraction],
    v: tuple[Fraction, Fraction, Fraction],
) -> tuple[Fraction, Fraction, Fraction]:
    """Rotate vector v by non-zero quaternion q using exact rational normalization."""
    w, x, y, z = q
    norm_sq = w * w + x * x + y * y + z * z
    vx, vy, vz = v
    r00 = w * w + x * x - y * y - z * z
    r01 = 2 * (x * y - w * z)
    r02 = 2 * (x * z + w * y)
    r10 = 2 * (x * y + w * z)
    r11 = w * w - x * x + y * y - z * z
    r12 = 2 * (y * z - w * x)
    r20 = 2 * (x * z - w * y)
    r21 = 2 * (y * z + w * x)
    r22 = w * w - x * x - y * y + z * z
    return (
        (r00 * vx + r01 * vy + r02 * vz) / norm_sq,
        (r10 * vx + r11 * vy + r12 * vz) / norm_sq,
        (r20 * vx + r21 * vy + r22 * vz) / norm_sq,
    )


def _point_box_margins_fraction(
    point: tuple[Fraction, Fraction, Fraction],
    centre: tuple[int | float, int | float, int | float] | list[int | float],
    size: tuple[int | float, int | float, int | float] | list[int | float],
    quat: tuple[int | float, int | float, int | float, int | float],
) -> tuple[Fraction, Fraction, Fraction]:
    rel = (
        point[0] - Fraction(centre[0]),
        point[1] - Fraction(centre[1]),
        point[2] - Fraction(centre[2]),
    )
    if quat != _IDENTITY_QUAT:
        inv_f = tuple(Fraction(v) for v in _quat_conj(quat))
        if inv_f != (Fraction(0), Fraction(0), Fraction(0), Fraction(0)):
            rel = _quat_rotate_rational(inv_f, rel)
    half = (
        Fraction(size[0]) / 2,
        Fraction(size[1]) / 2,
        Fraction(size[2]) / 2,
    )
    return (
        half[0] - abs(rel[0]),
        half[1] - abs(rel[1]),
        half[2] - abs(rel[2]),
    )


def _point_box_signed_distance_exact(
    point: tuple[int | float, int | float, int | float] | list[int | float],
    centre: tuple[int | float, int | float, int | float] | list[int | float],
    size: tuple[int | float, int | float, int | float] | list[int | float],
    quat: tuple[int | float, int | float, int | float, int | float],
) -> float:
    margins = _point_box_margins_fraction(
        (Fraction(point[0]), Fraction(point[1]), Fraction(point[2])),
        centre,
        size,
        quat,
    )
    if all(m >= 0 for m in margins):
        best = min(margins)
        if best == 0:
            return 0.0
        try:
            depth = -float(best)
            return 0.0 if depth == 0.0 else depth
        except OverflowError:
            return -math.inf
    excess = tuple(max(Fraction(0), -m) for m in margins)
    try:
        return math.hypot(float(excess[0]), float(excess[1]), float(excess[2]))
    except OverflowError:
        return math.inf


def _point_box_signed_distance_with_err(
    point: tuple[float, float, float] | list[float], box: dict
) -> tuple[float, float]:
    """Return ``(signed_distance, err_bound)`` for a point vs a solid oriented box."""
    centre = box["centre"]
    size = box["size"]
    quat = box.get("quat", _IDENTITY_QUAT)
    p_pair = _safe_distance_raw_and_float_vec(point, 3)
    c_pair = _safe_distance_raw_and_float_vec(centre, 3)
    s_pair = _safe_distance_raw_and_float_vec(size, 3)
    q_pair = _safe_distance_raw_and_float_vec(quat, 4)
    if p_pair is None or c_pair is None or s_pair is None or q_pair is None:
        return (math.nan, 0.0)
    p_raw, pf = p_pair
    c_raw, cf = c_pair
    s_raw, sf = s_pair
    q_raw, qf_raw = q_pair
    if any(s < 0.0 for s in sf):
        return (math.nan, 0.0)

    def _exact() -> tuple[float, float]:
        d_exact = _point_box_signed_distance_exact(p_raw, c_raw, s_raw, q_raw)  # type: ignore[arg-type]
        if not math.isfinite(d_exact):
            return (d_exact, 0.0)
        if d_exact != 0.0:
            return (d_exact, 2.0 * math.ulp(d_exact))
        margins = _point_box_margins_fraction(
            (Fraction(p_raw[0]), Fraction(p_raw[1]), Fraction(p_raw[2])),
            c_raw,  # type: ignore[arg-type]
            s_raw,  # type: ignore[arg-type]
            q_raw,  # type: ignore[arg-type]
        )
        if all(m >= 0 for m in margins):
            return (0.0, math.nextafter(0.0, 1.0) if min(margins) > 0 else 0.0)
        return (0.0, math.nextafter(0.0, 1.0))

    if any(
        type(v) is int and abs(v) > (1 << 53) for v in (*p_raw, *c_raw, *s_raw, *q_raw)
    ):
        return _exact()
    qf = _normalize_quat_float(qf_raw)  # type: ignore[arg-type]
    if qf == _IDENTITY_QUAT and any(v != 0.0 for v in qf_raw[1:]):
        return _exact()
    rel_in = (pf[0] - cf[0], pf[1] - cf[1], pf[2] - cf[2])
    half = (0.5 * sf[0], 0.5 * sf[1], 0.5 * sf[2])
    if (
        not all(math.isfinite(v) for v in (*rel_in, *half))
        or max(abs(v) for v in (*rel_in, *half)) > 1e6
        or any(2.0 * half[i] != sf[i] for i in range(3))
    ):
        return _exact()
    rel = rel_in
    sub_errs = (
        abs(_two_sum_err(pf[0], -cf[0])),
        abs(_two_sum_err(pf[1], -cf[1])),
        abs(_two_sum_err(pf[2], -cf[2])),
    )
    if qf != _IDENTITY_QUAT:
        rel = _quat_rotate(_quat_conj(qf), rel_in)
        if (
            not all(math.isfinite(v) for v in (*sub_errs, *rel))
            or max(abs(v) for v in (*rel, *half)) > 1e6
            or _has_subnormal((*pf, *cf, *sf, *rel_in, *rel, *half, *qf_raw, *qf))
        ):
            return _exact()
        rel_mag = max(abs(v) for v in (*rel_in, *rel))
        pos_err = 2.0 * max(sub_errs) + 64.0 * _FLOAT64_EPS * rel_mag
        pos_errs = (pos_err, pos_err, pos_err)
    else:
        if not all(math.isfinite(v) for v in sub_errs) or _has_subnormal(
            (*pf, *cf, *sf, *rel_in, *half)
        ):
            return _exact()
        pos_errs = sub_errs
    margins = tuple(half[i] - abs(rel[i]) for i in range(3))
    margin_errs = tuple(
        pos_errs[i] + abs(_two_sum_err(half[i], -abs(rel[i]))) for i in range(3)
    )
    if any(
        not math.isfinite(e) or (e > 0.0 and abs(m) <= e)
        for m, e in zip(margins, margin_errs)
    ):
        return _exact()
    if all(m >= 0.0 for m in margins):
        depth = min(margins)
        max_margin_err = max(margin_errs)
        if max_margin_err > 0.0 and max_margin_err > 1e-10 * depth:
            return _exact()
        if depth == 0.0:
            return (0.0, 0.0)
        return (-depth, max_margin_err + math.ulp(depth))
    dist = _point_aabb_distance(rel, half)
    neg_errs = [e for m, e in zip(margins, margin_errs) if m < 0.0]
    excess_err = math.hypot(*neg_errs)
    if excess_err > 0.0 and excess_err > 1e-10 * dist:
        return _exact()
    if len(neg_errs) == 1 and excess_err == 0.0:
        return (dist, 0.0)
    return (dist, excess_err + (math.ulp(dist) if dist > 0.0 else 0.0))


def point_box_signed_distance(
    point: tuple[float, float, float] | list[float], box: dict
) -> float:
    """Signed distance from a world-frame point to a solid oriented box (negative inside)."""
    return _point_box_signed_distance_with_err(point, box)[0]


def _segment_aabb_excess_exact(
    a: tuple[Fraction, Fraction, Fraction],
    b: tuple[Fraction, Fraction, Fraction],
    half: tuple[Fraction, Fraction, Fraction],
) -> tuple[Fraction, Fraction, Fraction]:
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])

    def excess(t: Fraction) -> tuple[Fraction, Fraction, Fraction]:
        out = []
        for i in range(3):
            over = abs(a[i] + t * d[i]) - half[i]
            out.append(over if over > 0 else Fraction(0))
        return (out[0], out[1], out[2])

    def dist_sq(e: tuple[Fraction, Fraction, Fraction]) -> Fraction:
        return e[0] * e[0] + e[1] * e[1] + e[2] * e[2]

    breakpoints: set[Fraction] = {Fraction(0), Fraction(1)}
    for i in range(3):
        if d[i] == 0:
            continue
        for bound in (-half[i], half[i]):
            t = (bound - a[i]) / d[i]
            if 0 < t < 1:
                breakpoints.add(t)
    ts = sorted(breakpoints)
    best_e = excess(Fraction(0))
    best_sq = dist_sq(best_e)
    cand_e = excess(Fraction(1))
    cand_sq = dist_sq(cand_e)
    if cand_sq < best_sq:
        best_e, best_sq = cand_e, cand_sq
    for idx in range(len(ts) - 1):
        t0, t1 = ts[idx], ts[idx + 1]
        mid = (t0 + t1) / 2
        q2 = Fraction(0)
        q1_half = Fraction(0)
        for i in range(3):
            val = a[i] + mid * d[i]
            if val < -half[i]:
                u0 = a[i] + t0 * d[i] + half[i]
            elif val > half[i]:
                u0 = a[i] + t0 * d[i] - half[i]
            else:
                continue
            q2 += d[i] * d[i]
            q1_half += u0 * d[i]
        if q2 > 0:
            dt = -q1_half / q2
            span = t1 - t0
            if dt < 0:
                t_star = t0
            elif dt > span:
                t_star = t1
            else:
                t_star = t0 + dt
        else:
            t_star = mid
        e = excess(t_star)
        sq = dist_sq(e)
        if sq < best_sq:
            best_e, best_sq = e, sq
    return best_e


def _segment_aabb_distance_exact(
    a: tuple[Fraction, Fraction, Fraction],
    b: tuple[Fraction, Fraction, Fraction],
    half: tuple[Fraction, Fraction, Fraction],
) -> float:
    best_e = _segment_aabb_excess_exact(a, b, half)
    try:
        return math.hypot(float(best_e[0]), float(best_e[1]), float(best_e[2]))
    except OverflowError:
        return math.inf


def _segment_box_excess_fraction(
    p0: tuple[Fraction, Fraction, Fraction],
    p1: tuple[Fraction, Fraction, Fraction],
    centre: tuple[int | float, int | float, int | float] | list[int | float],
    size: tuple[int | float, int | float, int | float] | list[int | float],
    quat: tuple[int | float, int | float, int | float, int | float],
) -> tuple[Fraction, Fraction, Fraction]:
    a = (
        p0[0] - Fraction(centre[0]),
        p0[1] - Fraction(centre[1]),
        p0[2] - Fraction(centre[2]),
    )
    b = (
        p1[0] - Fraction(centre[0]),
        p1[1] - Fraction(centre[1]),
        p1[2] - Fraction(centre[2]),
    )
    if quat != _IDENTITY_QUAT:
        inv_f = tuple(Fraction(v) for v in _quat_conj(quat))
        if inv_f != (Fraction(0), Fraction(0), Fraction(0), Fraction(0)):
            a = _quat_rotate_rational(inv_f, a)
            b = _quat_rotate_rational(inv_f, b)
    half = (
        Fraction(size[0]) / 2,
        Fraction(size[1]) / 2,
        Fraction(size[2]) / 2,
    )
    return _segment_aabb_excess_exact(a, b, half)


def _segment_box_distance_exact(
    p0: tuple[int | float, int | float, int | float] | list[int | float],
    p1: tuple[int | float, int | float, int | float] | list[int | float],
    centre: tuple[int | float, int | float, int | float] | list[int | float],
    size: tuple[int | float, int | float, int | float] | list[int | float],
    quat: tuple[int | float, int | float, int | float, int | float],
) -> float:
    best_e = _segment_box_excess_fraction(
        (Fraction(p0[0]), Fraction(p0[1]), Fraction(p0[2])),
        (Fraction(p1[0]), Fraction(p1[1]), Fraction(p1[2])),
        centre,
        size,
        quat,
    )
    try:
        return math.hypot(float(best_e[0]), float(best_e[1]), float(best_e[2]))
    except OverflowError:
        return math.inf


def _segment_box_distance_with_err(
    p0: tuple[float, float, float] | list[float],
    p1: tuple[float, float, float] | list[float],
    box: dict,
) -> tuple[float, float]:
    """Return ``(distance, err_bound)`` for segment p0..p1 vs a solid oriented box."""
    centre = box["centre"]
    size = box["size"]
    quat = box.get("quat", _IDENTITY_QUAT)
    p0_pair = _safe_distance_raw_and_float_vec(p0, 3)
    p1_pair = _safe_distance_raw_and_float_vec(p1, 3)
    c_pair = _safe_distance_raw_and_float_vec(centre, 3)
    s_pair = _safe_distance_raw_and_float_vec(size, 3)
    q_pair = _safe_distance_raw_and_float_vec(quat, 4)
    if (
        p0_pair is None
        or p1_pair is None
        or c_pair is None
        or s_pair is None
        or q_pair is None
    ):
        return (math.nan, 0.0)
    p0_raw, p0f = p0_pair
    p1_raw, p1f = p1_pair
    c_raw, cf = c_pair
    s_raw, sf = s_pair
    q_raw, qf_raw = q_pair
    if any(s < 0.0 for s in sf):
        return (math.nan, 0.0)

    def _exact() -> tuple[float, float]:
        d_exact = _segment_box_distance_exact(p0_raw, p1_raw, c_raw, s_raw, q_raw)  # type: ignore[arg-type]
        if not math.isfinite(d_exact):
            return (d_exact, 0.0)
        if d_exact > 0.0:
            return (d_exact, 2.0 * math.ulp(d_exact))
        best_e = _segment_box_excess_fraction(
            (Fraction(p0_raw[0]), Fraction(p0_raw[1]), Fraction(p0_raw[2])),
            (Fraction(p1_raw[0]), Fraction(p1_raw[1]), Fraction(p1_raw[2])),
            c_raw,  # type: ignore[arg-type]
            s_raw,  # type: ignore[arg-type]
            q_raw,  # type: ignore[arg-type]
        )
        if any(e > 0 for e in best_e):
            return (0.0, math.nextafter(0.0, 1.0))
        return (0.0, 0.0)

    if any(
        type(v) is int and abs(v) > (1 << 53)
        for v in (*p0_raw, *p1_raw, *c_raw, *s_raw, *q_raw)
    ):
        return _exact()
    qf = _normalize_quat_float(qf_raw)  # type: ignore[arg-type]
    if qf == _IDENTITY_QUAT and any(v != 0.0 for v in qf_raw[1:]):
        return _exact()
    a_in = (p0f[0] - cf[0], p0f[1] - cf[1], p0f[2] - cf[2])
    b_in = (p1f[0] - cf[0], p1f[1] - cf[1], p1f[2] - cf[2])
    half = (0.5 * sf[0], 0.5 * sf[1], 0.5 * sf[2])
    if (
        not all(math.isfinite(v) for v in (*a_in, *b_in, *half))
        or max(abs(v) for v in (*a_in, *b_in, *half)) > 1e6
        or any(2.0 * half[i] != sf[i] for i in range(3))
    ):
        return _exact()
    a, b = a_in, b_in
    if qf != _IDENTITY_QUAT:
        inv = _quat_conj(qf)
        a = _quat_rotate(inv, a_in)
        b = _quat_rotate(inv, b_in)
    d = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    if (
        not all(math.isfinite(v) for v in (*a, *b, *d))
        or max(abs(v) for v in (*a, *b, *half)) > 1e6
    ):
        return _exact()
    a_sub_errs = tuple(abs(_two_sum_err(p0f[i], -cf[i])) for i in range(3))
    b_sub_errs = tuple(abs(_two_sum_err(p1f[i], -cf[i])) for i in range(3))
    d_sub_errs = tuple(abs(_two_sum_err(b[i], -a[i])) for i in range(3))
    if not all(
        math.isfinite(v) for v in (*a_sub_errs, *b_sub_errs, *d_sub_errs)
    ) or _has_subnormal((*p0f, *p1f, *cf, *sf, *a_in, *b_in, *a, *b, *d, *half)):
        return _exact()
    if qf != _IDENTITY_QUAT:
        if _has_subnormal((*qf_raw, *qf)):
            return _exact()
        ab_mag = max(abs(v) for v in (*a_in, *b_in, *a, *b))
        pos_err = 2.0 * max(*a_sub_errs, *b_sub_errs) + 64.0 * _FLOAT64_EPS * ab_mag
        pos_errs = (pos_err, pos_err, pos_err)
    else:
        pos_errs = (
            max(a_sub_errs[0], b_sub_errs[0]),
            max(a_sub_errs[1], b_sub_errs[1]),
            max(a_sub_errs[2], b_sub_errs[2]),
        )
    # Strict interior endpoints guarantee zero distance without risking false hits.
    if all(half[i] - abs(a[i]) > pos_errs[i] for i in range(3)) or all(
        half[i] - abs(b[i]) > pos_errs[i] for i in range(3)
    ):
        return (0.0, 0.0)

    # f(t) = sum_i max(0, |a_i + t*d_i| - half_i)^2 is piecewise quadratic on [0, 1].
    breakpoints = {0.0, 1.0}
    max_err = max(pos_errs)
    for i in range(3):
        for bound in (-half[i], half[i]):
            num = bound - a[i]
            num_err = abs(_two_sum_err(bound, -a[i])) + pos_errs[i]
            if not (math.isfinite(num) and math.isfinite(num_err)):
                return _exact()
            if d[i] == 0.0:
                if num_err > 0.0 and abs(num) <= num_err:
                    return _exact()
                continue
            max_err = max(max_err, num_err)
            if (pos_errs[i] > 0.0 or d_sub_errs[i] > 0.0) and abs(
                d[i]
            ) <= 2.0 * pos_errs[i] + d_sub_errs[i]:
                return _exact()
            t = num / d[i]
            if (
                not math.isfinite(t)
                or (num != 0.0 and t == 0.0)
                or _has_subnormal((t,))
            ):
                return _exact()
            if 0.0 < t < 1.0:
                breakpoints.add(t)
    ts = sorted(breakpoints)
    best = min(
        _point_aabb_distance(a, half),
        _point_aabb_distance(b, half),
    )
    for idx in range(len(ts) - 1):
        t0, t1 = ts[idx], ts[idx + 1]
        mid = 0.5 * (t0 + t1)
        if not math.isfinite(mid) or mid <= t0 or mid >= t1 or _has_subnormal((mid,)):
            return _exact()
        active: list[tuple[float, float]] = []
        for i in range(3):
            td = mid * d[i]
            val = a[i] + td
            if (
                not math.isfinite(val)
                or (mid != 0.0 and d[i] != 0.0 and td == 0.0)
                or _has_subnormal((td, val))
            ):
                return _exact()
            val_err = (
                pos_errs[i]
                + abs(_two_sum_err(a[i], td))
                + (4.0 * _FLOAT64_EPS * (abs(a[i]) + abs(td)) if td != 0.0 else 0.0)
            )
            if not math.isfinite(val_err):
                return _exact()
            max_err = max(max_err, val_err)
            if val < -half[i]:
                u = a[i] + half[i]
                max_err = max(max_err, pos_errs[i] + abs(_two_sum_err(a[i], half[i])))
            elif val > half[i]:
                u = a[i] - half[i]
                max_err = max(max_err, pos_errs[i] + abs(_two_sum_err(a[i], -half[i])))
            else:
                continue
            if not math.isfinite(u) or _has_subnormal((u,)):
                return _exact()
            active.append((u, d[i]))
        scale = max((max(abs(u), abs(di)) for u, di in active), default=0.0)
        if scale > 0.0:
            q2 = 0.0
            q1 = 0.0
            for u, di in active:
                us = u / scale
                ds = di / scale
                q2 += ds * ds
                q1 += 2.0 * ds * us
            if q2 > 0.0:
                raw_t = -q1 / (2.0 * q2)
                if (
                    not math.isfinite(raw_t)
                    or (q1 != 0.0 and raw_t == 0.0)
                    or _has_subnormal((raw_t,))
                ):
                    return _exact()
                t_star = max(t0, min(t1, raw_t))
            else:
                t_star = mid
            max_err = max(
                max_err,
                max(pos_errs)
                + 16.0 * _FLOAT64_EPS * scale * (1.0 if qf != _IDENTITY_QUAT else 0.0),
            )
        else:
            t_star = mid
        pt = (a[0] + t_star * d[0], a[1] + t_star * d[1], a[2] + t_star * d[2])
        if not all(math.isfinite(v) for v in pt):
            return _exact()
        for i in range(3):
            td = t_star * d[i]
            if (t_star != 0.0 and d[i] != 0.0 and td == 0.0) or _has_subnormal(
                (td, pt[i])
            ):
                return _exact()
            if td != 0.0:
                max_err = max(
                    max_err,
                    pos_errs[i]
                    + abs(_two_sum_err(a[i], td))
                    + 8.0 * _FLOAT64_EPS * (abs(a[i]) + abs(td)),
                )
        best = min(best, _point_aabb_distance(pt, half))
    max_err = max(max_err, *d_sub_errs)
    euclid_err = math.sqrt(3.0) * max_err
    if (
        not math.isfinite(euclid_err)
        or not math.isfinite(best)
        or _has_subnormal((best,))
        or (euclid_err > 0.0 and (best <= euclid_err or euclid_err > 1e-10 * best))
    ):
        return _exact()
    return (best, euclid_err + (math.ulp(best) if best > 0.0 else 0.0))


def segment_box_distance(
    p0: tuple[float, float, float] | list[float],
    p1: tuple[float, float, float] | list[float],
    box: dict,
) -> float:
    """Exact Euclidean distance from segment p0..p1 to a solid oriented box (0 if touching)."""
    return _segment_box_distance_with_err(p0, p1, box)[0]


def _ray_box_distance_fraction(
    origin: tuple[Fraction, Fraction, Fraction],
    direction: tuple[Fraction, Fraction, Fraction],
    centre: tuple[int | float, int | float, int | float],
    size: tuple[int | float, int | float, int | float],
    quat: tuple[int | float, int | float, int | float, int | float],
) -> Fraction | None:
    rel_o = (
        origin[0] - Fraction(centre[0]),
        origin[1] - Fraction(centre[1]),
        origin[2] - Fraction(centre[2]),
    )
    rel_d = direction
    if quat != _IDENTITY_QUAT:
        inv_f = tuple(Fraction(v) for v in _quat_conj(quat))
        if inv_f != (Fraction(0), Fraction(0), Fraction(0), Fraction(0)):
            rel_o = _quat_rotate_rational(inv_f, rel_o)
            rel_d = _quat_rotate_rational(inv_f, rel_d)
    if all(d == 0 for d in rel_d):
        return None
    tmin: Fraction | None = None
    tmax: Fraction | None = None
    for i in range(3):
        half = Fraction(size[i]) / 2
        lo, hi = -half, half
        d = rel_d[i]
        o = rel_o[i]
        if d == 0:
            if o < lo or o > hi:
                return None
            continue
        t1 = (lo - o) / d
        t2 = (hi - o) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = t1 if tmin is None or t1 > tmin else tmin
        tmax = t2 if tmax is None or t2 < tmax else tmax
        if tmin > tmax:
            return None
    if tmax is None or tmax < 0:
        return None
    return tmin if tmin is not None and tmin > 0 else Fraction(0)


def _ray_box_distance_exact(
    origin: tuple[int | float, int | float, int | float],
    direction: tuple[int | float, int | float, int | float],
    centre: tuple[int | float, int | float, int | float],
    size: tuple[int | float, int | float, int | float],
    quat: tuple[int | float, int | float, int | float, int | float],
) -> float | None:
    hit_f = _ray_box_distance_fraction(
        (Fraction(origin[0]), Fraction(origin[1]), Fraction(origin[2])),
        (Fraction(direction[0]), Fraction(direction[1]), Fraction(direction[2])),
        centre,
        size,
        quat,
    )
    if hit_f is None:
        return None
    try:
        hit = float(hit_f)
    except OverflowError:
        return None
    return hit if math.isfinite(hit) else None


def ray_box_distance(
    origin: tuple[float, float, float],
    direction: tuple[float, float, float],
    box: dict,
) -> float | None:
    """Nearest non-negative ray hit distance against a solid oriented box."""
    centre = box["centre"]
    size = box["size"]
    quat = box.get("quat", _IDENTITY_QUAT)
    o_pair = _safe_distance_raw_and_float_vec(origin, 3)
    d_pair = _safe_distance_raw_and_float_vec(direction, 3)
    c_pair = _safe_distance_raw_and_float_vec(centre, 3)
    s_pair = _safe_distance_raw_and_float_vec(size, 3)
    q_pair = _safe_distance_raw_and_float_vec(quat, 4)
    if (
        o_pair is None
        or d_pair is None
        or c_pair is None
        or s_pair is None
        or q_pair is None
    ):
        return None
    o_raw, of = o_pair
    d_raw, df = d_pair
    c_raw, cf = c_pair
    s_raw, sf = s_pair
    q_raw, qf_raw = q_pair
    if any(s < 0.0 for s in sf):
        return None
    if all(d == 0.0 for d in df):
        return None

    def _exact() -> float | None:
        return _ray_box_distance_exact(o_raw, d_raw, c_raw, s_raw, q_raw)  # type: ignore[arg-type]

    if any(
        type(v) is int and abs(v) > (1 << 53)
        for v in (*o_raw, *d_raw, *c_raw, *s_raw, *q_raw)
    ):
        return _exact()
    qf = _normalize_quat_float(qf_raw)  # type: ignore[arg-type]
    if qf == _IDENTITY_QUAT and any(v != 0.0 for v in qf_raw[1:]):
        return _exact()
    rel_o_in = (of[0] - cf[0], of[1] - cf[1], of[2] - cf[2])
    rel_o = rel_o_in
    rel_d = df
    half = (0.5 * sf[0], 0.5 * sf[1], 0.5 * sf[2])
    if (
        not all(math.isfinite(v) for v in (*rel_o_in, *half))
        or max(abs(v) for v in (*rel_o_in, *half)) > 1e6
        or any(2.0 * half[i] != sf[i] for i in range(3))
    ):
        return _exact()
    if qf != _IDENTITY_QUAT:
        inv = _quat_conj(qf)
        rel_o = _quat_rotate(inv, rel_o_in)  # type: ignore[arg-type]
        rel_d = _quat_rotate(inv, df)  # type: ignore[arg-type]
    if (
        not all(math.isfinite(v) for v in (*rel_o, *rel_d))
        or all(d == 0.0 for d in rel_d)
        or max(abs(v) for v in (*rel_o, *half)) > 1e6
        or (
            qf != _IDENTITY_QUAT
            and _has_subnormal(
                (*of, *df, *cf, *sf, *rel_o_in, *rel_o, *rel_d, *half, *qf_raw, *qf)
            )
        )
    ):
        return _exact()
    o_sub_errs = (
        abs(_two_sum_err(of[0], -cf[0])),
        abs(_two_sum_err(of[1], -cf[1])),
        abs(_two_sum_err(of[2], -cf[2])),
    )
    if qf != _IDENTITY_QUAT:
        if not all(math.isfinite(v) for v in o_sub_errs):
            return _exact()
        o_mag = max(abs(v) for v in (*rel_o_in, *rel_o))
        d_mag = max(abs(v) for v in (*df, *rel_d))
        o_err_base = 2.0 * max(o_sub_errs) + 64.0 * _FLOAT64_EPS * o_mag
        d_err_base = 64.0 * _FLOAT64_EPS * d_mag
        o_errs = (o_err_base, o_err_base, o_err_base)
        d_errs = (d_err_base, d_err_base, d_err_base)
    else:
        if not all(math.isfinite(v) for v in o_sub_errs):
            return _exact()
        o_errs = o_sub_errs
        d_errs = (0.0, 0.0, 0.0)
    tmin = -math.inf
    tmin_lo = -math.inf
    tmin_hi = -math.inf
    tmax_lo = math.inf
    tmax_hi = math.inf
    zero_d_axes: list[tuple[float, float, float, float, float, float]] = []
    for i in range(3):
        lo, hi = -half[i], half[i]
        d = rel_d[i]
        o = rel_o[i]
        o_err_lo = o_errs[i] + abs(_two_sum_err(lo, -o))
        o_err_hi = o_errs[i] + abs(_two_sum_err(hi, -o))
        d_err = d_errs[i]
        if not (math.isfinite(o_err_lo) and math.isfinite(o_err_hi)):
            return _exact()
        if d == 0.0:
            zero_d_axes.append((o, lo, hi, o_err_lo, o_err_hi, d_err))
            continue
        if d_err > 0.0 and (abs(d) <= d_err or d_err > 1e-10 * abs(d)):
            return _exact()
        num_lo = lo - o
        num_hi = hi - o
        if not (math.isfinite(num_lo) and math.isfinite(num_hi)):
            return _exact()
        if (o_err_lo > 0.0 and abs(num_lo) <= o_err_lo) or (
            o_err_hi > 0.0 and abs(num_hi) <= o_err_hi
        ):
            return _exact()
        t1 = num_lo / d
        t2 = num_hi / d
        if not (math.isfinite(t1) and math.isfinite(t2)):
            return _exact()
        denom = abs(d) - d_err
        if not math.isfinite(denom) or denom <= 0.0:
            return _exact()
        e1 = (o_err_lo + abs(t1) * d_err) / denom + (math.ulp(t1) if t1 != 0.0 else 0.0)
        e2 = (o_err_hi + abs(t2) * d_err) / denom + (math.ulp(t2) if t2 != 0.0 else 0.0)
        if not (math.isfinite(e1) and math.isfinite(e2)):
            return _exact()
        if t1 > t2:
            t1, t2 = t2, t1
            e1, e2 = e2, e1
        lo1 = math.nextafter(t1 - e1, -math.inf) if e1 > 0.0 else t1
        hi1 = math.nextafter(t1 + e1, math.inf) if e1 > 0.0 else t1
        lo2 = math.nextafter(t2 - e2, -math.inf) if e2 > 0.0 else t2
        hi2 = math.nextafter(t2 + e2, math.inf) if e2 > 0.0 else t2
        if not all(math.isfinite(v) for v in (lo1, hi1, lo2, hi2)):
            return _exact()
        tmin = max(tmin, t1)
        tmin_lo = max(tmin_lo, lo1)
        tmin_hi = max(tmin_hi, hi1)
        tmax_lo = min(tmax_lo, lo2)
        tmax_hi = min(tmax_hi, hi2)
    if tmin_lo > tmax_hi:
        return None
    if tmin_hi >= tmax_lo:
        return _exact()
    if tmax_hi < 0.0:
        return None
    if tmax_lo <= 0.0 <= tmax_hi:
        return _exact()
    for o, lo, hi, o_err_lo, o_err_hi, d_err in zero_d_axes:
        drift = tmax_hi * d_err
        if not math.isfinite(drift):
            return _exact()
        err_lo = o_err_lo + drift
        err_hi = o_err_hi + drift
        if not (math.isfinite(err_lo) and math.isfinite(err_hi)):
            return _exact()
        if o < lo:
            if err_lo > 0.0 and lo - o <= err_lo:
                return _exact()
            return None
        if o > hi:
            if err_hi > 0.0 and o - hi <= err_hi:
                return _exact()
            return None
        if (err_lo > 0.0 and o - lo <= err_lo) or (err_hi > 0.0 and hi - o <= err_hi):
            return _exact()
    if tmin_lo < tmin_hi and tmin_lo <= 0.0 <= tmin_hi:
        return _exact()
    if tmin_hi > 0.0 and (tmin_hi - tmin_lo) > 1e-10 * tmin_hi:
        return _exact()
    hit = max(0.0, tmin)
    return hit if math.isfinite(hit) else None


def _box_bounds_problem(centre, size, label: str) -> str | None:
    for i, axis in enumerate(("x", "y", "z")):
        c = float(centre[i])
        s = float(size[i])
        lo = c - 0.5 * s
        hi = c + 0.5 * s
        if not (math.isfinite(lo) and math.isfinite(hi) and math.isfinite(hi - lo)):
            return f"{label} bounds on {axis} overflow finite floats"
    return None


def _span_exact_if_needed(
    centre: float, size: float
) -> tuple[float | Fraction, float | Fraction]:
    if type(centre) is int or type(size) is int:
        cf = Fraction(centre)
        hf = Fraction(size) / 2
        return cf - hf, cf + hf
    half = 0.5 * size
    if 2.0 * half == size:
        lo = centre - half
        hi = centre + half
        if (
            math.isfinite(lo)
            and math.isfinite(hi)
            and _two_sum_err(centre, -half) == 0.0
            and _two_sum_err(centre, half) == 0.0
        ):
            return lo, hi
    cf = Fraction(centre)
    hf = Fraction(size) / 2
    return cf - hf, cf + hf


def _abs_diff_gt(a: float | Fraction, b: float | Fraction, tol: float) -> bool:
    if isinstance(a, Fraction) or isinstance(b, Fraction):
        af = a if isinstance(a, Fraction) else Fraction(a)
        bf = b if isinstance(b, Fraction) else Fraction(b)
        return abs(af - bf) > Fraction(tol)
    return abs(a - b) > tol


def _fmt_bound(value: float | Fraction) -> str:
    fv = float(value)
    if isinstance(value, Fraction) and Fraction(fv) != value:
        return f"{fv!r} (rounded from exact extent)"
    return repr(fv)


def _at_or_above_wall_limit(value: float | Fraction, wall_height: float) -> bool:
    """Return True iff ``value >= wall_height - _BOUND_EPS`` without float64 rounding loss."""
    if isinstance(value, Fraction) or type(value) is int or type(wall_height) is int:
        return Fraction(value) >= Fraction(wall_height) - Fraction(_BOUND_EPS)
    wall_limit = wall_height - _BOUND_EPS
    err = abs(_two_sum_err(wall_height, -_BOUND_EPS))
    diff = value - wall_limit
    if (
        math.isfinite(wall_limit)
        and math.isfinite(err)
        and math.isfinite(diff)
        and (err == 0.0 or abs(diff) > 2.0 * err + math.ulp(diff))
    ):
        return value >= wall_limit
    return Fraction(value) >= Fraction(wall_height) - Fraction(_BOUND_EPS)


def _validate_world_04_geometry(
    geometry: dict, wall_height: float, *, name: str | None = None
) -> tuple[dict | None, str | None]:
    if name is None:
        name = _raw_get(geometry, "name")
    if type(name) is not str or not name:
        return None, "geometry name must be a non-empty string"
    role = _raw_get(geometry, "role")
    if type(role) is not str or role not in WORLD_04_ROLES:
        return None, f"geometry {name!r} role {_safe_repr(role)}"
    gtype = _raw_get(geometry, "type")
    if role in BASE_ROLES or role in RAISED_ROLES:
        if type(gtype) is not str or gtype != "box":
            return None, f"geometry {name!r} type {_safe_repr(gtype)}"
        unknown = _first_unknown_key(geometry, GEOMETRY_KEYS)
        if unknown is not None:
            return None, f"geometry {name!r} field {_safe_repr(unknown)}"
        centre, problem = _snapshot_vec3(
            _raw_get(geometry, "centre"), f"geometry {name!r} centre"
        )
        if problem:
            return None, problem
        assert centre is not None
        size, problem = _snapshot_vec3(
            _raw_get(geometry, "size"), f"geometry {name!r} size", positive=True
        )
        if problem:
            return None, problem
        assert size is not None
        problem = _box_bounds_problem(centre, size, f"geometry {name!r}")
        if problem:
            return None, problem
        if role in RAISED_ROLES:
            bottom, top = _span_exact_if_needed(centre[2], size[2])
            off_floor = (
                abs(bottom) > Fraction(_EPS)
                if isinstance(bottom, Fraction)
                else abs(bottom) > _EPS
            )
            if off_floor:
                return (
                    None,
                    (
                        f"geometry {name!r} ({role}) must stand on the floor "
                        f"(bottom at z = 0, got {_fmt_bound(bottom)})"
                    ),
                )
            if _at_or_above_wall_limit(top, wall_height):
                return (
                    None,
                    (
                        f"geometry {name!r} ({role}) top z = {_fmt_bound(top)} must be below "
                        f"wall_height {wall_height!r}"
                    ),
                )
        return (
            {
                "name": name,
                "type": "box",
                "role": role,
                "centre": centre,
                "size": size,
            },
            None,
        )
    # role == "ramp"
    if type(gtype) is str and gtype == "box":
        unknown = _first_unknown_key(geometry, PITCHED_RAMP_KEYS)
        if unknown is not None:
            return None, f"geometry {name!r} field {_safe_repr(unknown)}"
        centre, problem = _snapshot_vec3(
            _raw_get(geometry, "centre"), f"geometry {name!r} centre"
        )
        if problem:
            return None, problem
        assert centre is not None
        size, problem = _snapshot_vec3(
            _raw_get(geometry, "size"), f"geometry {name!r} size", positive=True
        )
        if problem:
            return None, problem
        assert size is not None
        axis = _raw_get(geometry, "axis")
        if type(axis) is not str or axis not in ("x", "y"):
            return None, f"geometry {name!r} axis {_safe_repr(axis)}"
        pitch_deg = _raw_get(geometry, "pitch_deg")
        if (
            not _finite_number(pitch_deg)
            or abs(float(pitch_deg)) <= _BOUND_EPS
            or abs(float(pitch_deg)) > 45.0
        ):
            return None, f"geometry {name!r} pitch_deg {_safe_repr(pitch_deg)}"
        clean_geom = {
            "name": name,
            "type": "box",
            "role": role,
            "centre": centre,
            "size": size,
            "axis": axis,
            "pitch_deg": pitch_deg,
        }
        _, _, quat = pitched_ramp_box(clean_geom)
        local_size_exact: list[float] = (
            [size[0], size[1], size[2]] if axis == "x" else [size[1], size[0], size[2]]
        )
        corners_exact = _pitched_ramp_corners_exact(
            local_size_exact,
            quat,
            (centre[0], centre[1], centre[2]),
        )
        if corners_exact is None or not all(
            math.isfinite(_fraction_to_float(coord))
            for corner in corners_exact
            for coord in corner
        ):
            return None, f"geometry {name!r} (ramp) corners overflow finite floats"
        for axis_i, axis_label in enumerate(("x", "y", "z")):
            coords_f = [_fraction_to_float(corner[axis_i]) for corner in corners_exact]
            if not math.isfinite(max(coords_f) - min(coords_f)):
                return (
                    None,
                    f"geometry {name!r} (ramp) bounds on {axis_label} overflow finite floats",
                )
        zs = [corner[2] for corner in corners_exact]
        min_z = min(zs)
        max_z = max(zs)
        if min_z < -Fraction(_EPS):
            return (
                None,
                (
                    f"geometry {name!r} (ramp) extends below floor "
                    f"(min z = {_fmt_bound(min_z)})"
                ),
            )
        if _at_or_above_wall_limit(max_z, wall_height):
            return (
                None,
                (
                    f"geometry {name!r} (ramp) top z = {_fmt_bound(max_z)} must be below "
                    f"wall_height {wall_height!r}"
                ),
            )
        return clean_geom, None
    if type(gtype) is str and gtype == "steps":
        unknown = _first_unknown_key(geometry, STEPPED_RAMP_KEYS)
        if unknown is not None:
            return None, f"geometry {name!r} field {_safe_repr(unknown)}"
        centre, problem = _snapshot_vec3(
            _raw_get(geometry, "centre"), f"geometry {name!r} centre"
        )
        if problem:
            return None, problem
        assert centre is not None
        size, problem = _snapshot_vec3(
            _raw_get(geometry, "size"), f"geometry {name!r} size", positive=True
        )
        if problem:
            return None, problem
        assert size is not None
        problem = _box_bounds_problem(centre, size, f"geometry {name!r}")
        if problem:
            return None, problem
        axis = _raw_get(geometry, "axis")
        if type(axis) is not str or axis not in ("x", "y"):
            return None, f"geometry {name!r} axis {_safe_repr(axis)}"
        steps = _raw_get(geometry, "steps")
        if (
            type(steps) is not int
            or not _finite_number(steps)
            or steps < 2
            or steps > MAX_RAMP_STEPS
        ):
            return None, f"geometry {name!r} steps {_safe_repr(steps)}"
        uphill = _raw_get(geometry, "uphill")
        if type(uphill) is not str or uphill not in ("+", "-"):
            return None, f"geometry {name!r} uphill {_safe_repr(uphill)}"
        clean_geom = {
            "name": name,
            "type": "steps",
            "role": role,
            "centre": centre,
            "size": size,
            "axis": axis,
            "steps": steps,
            "uphill": uphill,
        }
        origin = centre
        axis_idx = _axis_index(clean_geom)
        run = float(size[axis_idx]) / int(steps)
        rise = float(size[2]) / int(steps)
        tol = 1e-6 * run
        z_tol = 1e-6 * rise
        decl_lo, decl_hi = _span_exact_if_needed(origin[axis_idx], size[axis_idx])
        decl_base, decl_top = _span_exact_if_needed(origin[2], size[2])
        prev_centre: float | None = None
        prev_z_centre: float | None = None
        prev_z_hi: float | Fraction | None = None
        spans: list[
            tuple[
                float | Fraction,
                float | Fraction,
                float | Fraction,
                float | Fraction,
            ]
        ] = []
        for step in stepped_ramp_steps(clean_geom):
            offsets = (step["centre"][i] - float(origin[i]) for i in range(3))
            if not all(
                math.isfinite(val) for val in (*step["centre"], *step["size"], *offsets)
            ) or not all(val > 0.0 for val in step["size"]):
                return (
                    None,
                    f"geometry {name!r} (ramp) steps overflow or underflow floats",
                )
            if prev_centre is not None and step["centre"][axis_idx] == prev_centre:
                return (
                    None,
                    f"geometry {name!r} (ramp) steps collapse in floating point",
                )
            if prev_z_centre is not None and step["centre"][2] == prev_z_centre:
                return (
                    None,
                    f"geometry {name!r} (ramp) steps collapse in floating point",
                )
            lo, hi = _span_exact_if_needed(
                step["centre"][axis_idx], step["size"][axis_idx]
            )
            z_lo, z_hi = _span_exact_if_needed(step["centre"][2], step["size"][2])
            if not all(
                math.isfinite(_fraction_to_float(val))
                if isinstance(val, Fraction)
                else math.isfinite(val)
                for val in (lo, hi, z_lo, z_hi)
            ):
                return (
                    None,
                    f"geometry {name!r} (ramp) steps overflow or underflow floats",
                )
            if prev_z_hi is not None and z_hi <= prev_z_hi:
                return (
                    None,
                    f"geometry {name!r} (ramp) steps collapse in floating point",
                )
            prev_centre = step["centre"][axis_idx]
            prev_z_centre = step["centre"][2]
            prev_z_hi = z_hi
            spans.append((lo, hi, z_lo, z_hi))
        prev_lo: float | Fraction | None = None
        prev_hi: float | Fraction | None = None
        min_lo: float | Fraction = math.inf
        max_hi: float | Fraction = -math.inf
        min_z_lo: float | Fraction = math.inf
        max_z_lo: float | Fraction = -math.inf
        max_z_hi: float | Fraction = -math.inf
        for lo, hi, z_lo, z_hi in spans:
            if prev_hi is not None and prev_lo is not None:
                if uphill == "+":
                    gap_exceeded = _abs_diff_gt(lo, prev_hi, tol)
                else:
                    gap_exceeded = _abs_diff_gt(hi, prev_lo, tol)
                if gap_exceeded:
                    return (
                        None,
                        f"geometry {name!r} (ramp) steps overlap or separate in floating point",
                    )
            if _abs_diff_gt(z_lo, decl_base, z_tol):
                return (
                    None,
                    f"geometry {name!r} (ramp) steps deviate from declared bounds in floating point",
                )
            prev_lo = lo
            prev_hi = hi
            min_lo = min(min_lo, lo)
            max_hi = max(max_hi, hi)
            min_z_lo = min(min_z_lo, z_lo)
            max_z_lo = max(max_z_lo, z_lo)
            max_z_hi = max(max_z_hi, z_hi)
        if (
            _abs_diff_gt(min_lo, decl_lo, tol)
            or _abs_diff_gt(max_hi, decl_hi, tol)
            or _abs_diff_gt(max_z_hi, decl_top, z_tol)
        ):
            return (
                None,
                f"geometry {name!r} (ramp) steps deviate from declared bounds in floating point",
            )
        for bottom in (decl_base, min_z_lo, max_z_lo):
            off_floor = (
                abs(bottom) > Fraction(_EPS)
                if isinstance(bottom, Fraction)
                else abs(bottom) > _EPS
            )
            if off_floor:
                return (
                    None,
                    (
                        f"geometry {name!r} (ramp) must stand on the floor "
                        f"(bottom at z = 0, got {_fmt_bound(bottom)})"
                    ),
                )
        top = max(decl_top, max_z_hi)
        if _at_or_above_wall_limit(top, wall_height):
            return (
                None,
                (
                    f"geometry {name!r} (ramp) top z = {_fmt_bound(top)} must be below "
                    f"wall_height {wall_height!r}"
                ),
            )
        return clean_geom, None
    return None, f"geometry {name!r} type {_safe_repr(gtype)}"


def _world_04_geometry_problem(geometry: dict, wall_height: float) -> str | None:
    _, problem = _validate_world_04_geometry(geometry, wall_height)
    return problem


def _snapshot_interval(value, label: str) -> tuple[list | None, str | None]:
    items = _list_snapshot(value, exact_len=2)
    if items is None or not all(_finite_number(item) for item in items):
        return None, f"{label} must be a list of 2 finite numbers"
    lo, hi = float(items[0]), float(items[1])
    if lo >= hi:
        if items[0] < items[1]:
            return None, f"{label} collapses in floating point"
        return None, f"{label} must be strictly increasing"
    if not (math.isfinite(hi - lo) and math.isfinite(lo + hi)):
        return None, f"{label} must have finite span and centre"
    return items, None


def _interval_problem(value, label: str) -> str | None:
    _, problem = _snapshot_interval(value, label)
    return problem


def _place_z_problem(value: float, label: str, wall_height: float) -> str | None:
    if value < 0:
        return f"{label} z must be >= 0"
    if _at_or_above_wall_limit(value, wall_height):
        return f"{label} z {value!r} must be below wall_height {wall_height!r}"
    return None


def _validate_places(
    places,
    *,
    allow_z: bool = False,
    wall_height: float | None = None,
    reserved_names: set[str] | None = None,
) -> tuple[list | None, str | None]:
    places_items = _list_snapshot(places)
    if places_items is None:
        return None, "places must be a list"
    if not places_items:
        return None, "places must be a non-empty list"
    if allow_z and wall_height is None:
        raise ValueError("wall_height is required when allow_z is True")
    key_map = WORLD_04_PLACE_KEYS if allow_z else PLACE_KEYS
    seen_names: set[str] = set()
    clean_places: list[dict] = []
    for place in places_items:
        if not isinstance(place, dict):
            return None, "place item must be an object"
        name = _raw_get(place, "name")
        if type(name) is not str or not name:
            return None, "place name must be a non-empty string"
        if _INVALID_XML_10_RE.search(name):
            return None, f"place name {name!r} contains invalid XML characters"
        if name in seen_names:
            return None, f"place name {name!r} is duplicated"
        if reserved_names is not None and name in reserved_names:
            return None, f"place name {name!r} collides with a geometry name"
        seen_names.add(name)
        kind = _raw_get(place, "type")
        if type(kind) is not str or kind not in key_map:
            return None, f"place {name!r} type {_safe_repr(kind)}"
        allowed = key_map[kind]
        unknown = _first_unknown_key(place, allowed)
        if unknown is not None:
            return None, f"place {name!r} field {_safe_repr(unknown)}"
        if kind == "region":
            x_vals, problem = _snapshot_interval(
                _raw_get(place, "x"), f"place {name!r} x"
            )
            if problem:
                return None, problem
            assert x_vals is not None
            y_vals, problem = _snapshot_interval(
                _raw_get(place, "y"), f"place {name!r} y"
            )
            if problem:
                return None, problem
            assert y_vals is not None
            clean_place: dict = {
                "name": name,
                "type": kind,
                "x": x_vals,
                "y": y_vals,
            }
            if allow_z:
                assert wall_height is not None
                z_val = _optional_value(place, "z")
                if z_val is _MISSING:
                    problem = _place_z_problem(0.0, f"place {name!r}", wall_height)
                    if problem:
                        return None, problem
                else:
                    if not _finite_number(z_val):
                        return None, f"place {name!r} z {_safe_repr(z_val)}"
                    problem = _place_z_problem(z_val, f"place {name!r}", wall_height)
                    if problem:
                        return None, problem
                    clean_place["z"] = z_val
            clean_places.append(clean_place)
        elif kind == "pose":
            pos, problem = _snapshot_vec3(
                _raw_get(place, "position"), f"place {name!r} position"
            )
            if problem:
                return None, problem
            assert pos is not None
            if allow_z:
                assert wall_height is not None
                problem = _place_z_problem(
                    pos[2], f"place {name!r} position", wall_height
                )
                if problem:
                    return None, problem
            yaw_deg = _raw_get(place, "yaw_deg")
            if not _finite_number(yaw_deg):
                return None, f"place {name!r} yaw_deg {_safe_repr(yaw_deg)}"
            clean_places.append(
                {
                    "name": name,
                    "type": kind,
                    "position": pos,
                    "yaw_deg": yaw_deg,
                }
            )
        elif kind == "segment":
            pts = _list_snapshot(_raw_get(place, "points"), exact_len=2)
            if pts is None:
                return None, f"place {name!r} points must have 2 points"
            clean_pts: list[list] = []
            for idx, pt in enumerate(pts):
                pt_vals, problem = _snapshot_vec3(pt, f"place {name!r} points[{idx}]")
                if problem:
                    return None, problem
                assert pt_vals is not None
                if allow_z:
                    assert wall_height is not None
                    problem = _place_z_problem(
                        pt_vals[2], f"place {name!r} points[{idx}]", wall_height
                    )
                    if problem:
                        return None, problem
                clean_pts.append(pt_vals)
            ref, problem = _snapshot_vec3(
                _raw_get(place, "reference"), f"place {name!r} reference"
            )
            if problem:
                return None, problem
            assert ref is not None
            if allow_z:
                assert wall_height is not None
                problem = _place_z_problem(
                    ref[2],
                    f"place {name!r} reference",
                    wall_height,
                )
                if problem:
                    return None, problem
            clean_places.append(
                {
                    "name": name,
                    "type": kind,
                    "points": clean_pts,
                    "reference": ref,
                }
            )
        elif kind == "polyline":
            pts = _list_snapshot(_raw_get(place, "points"), min_len=2)
            if pts is None:
                return None, f"place {name!r} points must have at least 2 points"
            clean_pts = []
            for idx, pt in enumerate(pts):
                pt_vals, problem = _snapshot_vec3(pt, f"place {name!r} points[{idx}]")
                if problem:
                    return None, problem
                assert pt_vals is not None
                if allow_z:
                    assert wall_height is not None
                    problem = _place_z_problem(
                        pt_vals[2], f"place {name!r} points[{idx}]", wall_height
                    )
                    if problem:
                        return None, problem
                clean_pts.append(pt_vals)
            clean_places.append({"name": name, "type": kind, "points": clean_pts})
    seen_links: set[str] = set()
    for marker, _, _ in place_points({"places": clean_places}):
        lname = link_name(marker)
        if lname in seen_links:
            return None, f"place link name {lname!r} is duplicated"
        seen_links.add(lname)
    for place in clean_places:
        if place["type"] == "region":
            lname = f"region-visual--{place['name']}"
            if lname in seen_links:
                return None, f"place link name {lname!r} is duplicated"
            seen_links.add(lname)
    return clean_places, None


def _places_problem(
    places,
    *,
    allow_z: bool = False,
    wall_height: float | None = None,
    reserved_names: set[str] | None = None,
) -> str | None:
    _, problem = _validate_places(
        places,
        allow_z=allow_z,
        wall_height=wall_height,
        reserved_names=reserved_names,
    )
    return problem


def _world_04_places_problem(
    places, wall_height: float, *, reserved_names: set[str] | None = None
) -> str | None:
    return _places_problem(
        places,
        allow_z=True,
        wall_height=wall_height,
        reserved_names=reserved_names,
    )


def _validate_geometry_name(
    geometry: dict, seen_names: set[str]
) -> tuple[str | None, str | None]:
    name = _raw_get(geometry, "name")
    if type(name) is not str or not name:
        return None, "geometry name must be a non-empty string"
    if _INVALID_XML_10_RE.search(name):
        return None, f"geometry name {name!r} contains invalid XML characters"
    if name in RESERVED_MODEL_NAMES:
        return None, f"geometry name {name!r} is reserved for Gazebo models"
    if name in seen_names:
        return None, f"geometry name {name!r} is duplicated"
    return name, None


def _geometry_name_problem(geometry: dict, seen_names: set[str]) -> str | None:
    _, problem = _validate_geometry_name(geometry, seen_names)
    return problem


def _validate_and_snapshot(world: dict, extension: dict) -> tuple[dict, dict]:
    """Validate world/extension and return clean plain copies consumed by to_sdf()."""
    if not isinstance(world, dict):
        raise Unsupported("?", "?", "world must be an object")
    raw_id = _optional_value(world, "id")
    raw_ver = _optional_value(world, "content_version")
    missing = _MISSING
    fid = "?" if raw_id is missing else raw_id
    ver = "?" if raw_ver is missing else raw_ver
    if type(fid) is str and _INVALID_XML_10_RE.search(fid):
        raise Unsupported(fid, ver, f"world id {fid!r} contains invalid XML characters")
    if type(ver) is str and _INVALID_XML_10_RE.search(ver):
        raise Unsupported(
            fid, ver, f"world content_version {ver!r} contains invalid XML characters"
        )
    world_format = _raw_get(world, "format")
    if type(world_format) is not str or world_format not in SUPPORTED_FORMATS:
        raise Unsupported(fid, ver, f"world format {_safe_repr(world_format)}")
    unknown = _first_unknown_key(world, WORLD_KEYS)
    if unknown is not None:
        raise Unsupported(fid, ver, f"top-level field {_safe_repr(unknown)}")
    boundaries = _optional_value(world, "boundaries")
    if boundaries is not _MISSING:
        problem = _boundaries_problem(boundaries)
        if problem:
            raise Unsupported(fid, ver, problem)
    if (
        _same_value(world_format, SUPPORTED_FORMAT)
        and _optional_value(world, "traversals") is not _MISSING
    ):
        raise Unsupported(fid, ver, f"traversals in world format {world_format!r}")
    units = _raw_get(world, "units")
    if not _same_value(units, "m"):
        raise Unsupported(fid, ver, f"units {_safe_repr(units)}")
    clean_geometries: list[dict] = []
    if world_format == FORMAT_04:
        dimensions = _raw_get(world, "dimensions")
        if isinstance(dimensions, dict):
            unknown = _first_unknown_key(dimensions, WORLD_04_DIMENSIONS_KEYS)
            if unknown is not None:
                raise Unsupported(fid, ver, f"dimensions field {_safe_repr(unknown)}")
            wall_height = _raw_get(dimensions, "wall_height")
        else:
            wall_height = None
        if not _finite_number(wall_height) or float(wall_height) <= 0.0:
            raise Unsupported(
                fid, ver, f"dimensions.wall_height {_safe_repr(wall_height)}"
            )
        if isinstance(dimensions, dict):
            for dim_key in ("clear_width", "wall_thickness", "floor_thickness"):
                dim_val = _optional_value(dimensions, dim_key)
                if dim_val is _MISSING:
                    continue
                if not _finite_number(dim_val) or float(dim_val) <= 0.0:
                    raise Unsupported(
                        fid, ver, f"dimensions.{dim_key} {_safe_repr(dim_val)}"
                    )
        geometries = _list_snapshot(_raw_get(world, "geometry"), min_len=1)
        if geometries is None:
            raise Unsupported(fid, ver, "geometry must be a non-empty list")
        seen_names: set[str] = set()
        compiled_names: set[str] = set()
        for geometry in geometries:
            if not isinstance(geometry, dict):
                raise Unsupported(fid, ver, "geometry item must be an object")
            geom_name, problem = _validate_geometry_name(geometry, seen_names)
            if problem:
                raise Unsupported(fid, ver, problem)
            assert geom_name is not None
            if geom_name in compiled_names:
                raise Unsupported(
                    fid,
                    ver,
                    f"geometry name {geom_name!r} collides with a stepped-ramp expanded name",
                )
            seen_names.add(geom_name)
            clean_geom, problem = _validate_world_04_geometry(
                geometry, wall_height, name=geom_name
            )
            if problem:
                raise Unsupported(fid, ver, problem)
            assert clean_geom is not None
            if is_stepped_ramp(clean_geom):
                for step in stepped_ramp_steps(clean_geom):
                    step_name = step["name"]
                    if step_name in seen_names or step_name in compiled_names:
                        raise Unsupported(
                            fid,
                            ver,
                            f"geometry {geom_name!r} expanded step name {step_name!r} "
                            "collides with another geometry name",
                        )
                    compiled_names.add(step_name)
            else:
                compiled_names.add(geom_name)
            clean_geometries.append(clean_geom)
        # Stepped-ramp expanded names are excluded because they are not emitted
        # as Gazebo model/link names and neither livingproof-worlds nor MuJoCo
        # reserves them against places.
        clean_places, problem = _validate_places(
            _raw_get(world, "places"),
            allow_z=True,
            wall_height=wall_height,
            reserved_names=seen_names,
        )
        if problem:
            raise Unsupported(fid, ver, problem)
        assert clean_places is not None
        problem = _traversals_problem(world, places_items=clean_places)
        if problem:
            raise Unsupported(fid, ver, problem)
    else:
        geometries = _list_snapshot(_raw_get(world, "geometry"), min_len=1)
        if geometries is None:
            raise Unsupported(fid, ver, "geometry must be a non-empty list")
        seen_names = set()
        for geometry in geometries:
            if not isinstance(geometry, dict):
                raise Unsupported(fid, ver, "geometry item must be an object")
            geom_name, problem = _validate_geometry_name(geometry, seen_names)
            if problem:
                raise Unsupported(fid, ver, problem)
            assert geom_name is not None
            seen_names.add(geom_name)
            geom_type = _raw_get(geometry, "type")
            if type(geom_type) is not str or geom_type != "box":
                raise Unsupported(
                    fid,
                    ver,
                    f"geometry {geom_name!r} type {_safe_repr(geom_type)}",
                )
            geom_role = _raw_get(geometry, "role")
            if type(geom_role) is not str or geom_role not in BASE_ROLES:
                raise Unsupported(
                    fid,
                    ver,
                    f"geometry {geom_name!r} role {_safe_repr(geom_role)}",
                )
            unknown = _first_unknown_key(geometry, GEOMETRY_KEYS)
            if unknown is not None:
                raise Unsupported(
                    fid, ver, f"geometry {geom_name!r} field {_safe_repr(unknown)}"
                )
            centre, problem = _snapshot_vec3(
                _raw_get(geometry, "centre"), f"geometry {geom_name!r} centre"
            )
            if problem:
                raise Unsupported(fid, ver, problem)
            assert centre is not None
            size, problem = _snapshot_vec3(
                _raw_get(geometry, "size"),
                f"geometry {geom_name!r} size",
                positive=True,
            )
            if problem:
                raise Unsupported(fid, ver, problem)
            assert size is not None
            problem = _box_bounds_problem(centre, size, f"geometry {geom_name!r}")
            if problem:
                raise Unsupported(fid, ver, problem)
            clean_geometries.append(
                {
                    "name": geom_name,
                    "type": "box",
                    "role": geom_role,
                    "centre": centre,
                    "size": size,
                }
            )
        clean_places, problem = _validate_places(
            _raw_get(world, "places"), allow_z=False, reserved_names=seen_names
        )
        if problem:
            raise Unsupported(fid, ver, problem)
        assert clean_places is not None
        if world_format == "livingproof-world/0.3":
            problem = _traversals_problem(world, places_items=clean_places)
            if problem:
                raise Unsupported(fid, ver, problem)
    if not isinstance(extension, dict):
        raise Unsupported(fid, ver, "extension must be an object")
    unknown = _first_unknown_key(extension, EXTENSION_KEYS[""] | {"_path"})
    if unknown is not None:
        raise Unsupported(fid, ver, f"extension field {_safe_repr(unknown)}")
    note = _optional_value(extension, "note")
    if note is not _MISSING and type(note) is not str:
        raise Unsupported(fid, ver, f"extension note {_safe_repr(note)}")
    ext_path = _optional_value(extension, "_path")
    if ext_path is not _MISSING and type(ext_path) is not str:
        raise Unsupported(fid, ver, f"extension _path {_safe_repr(ext_path)}")
    if not _same_identity(
        (
            _raw_get(extension, "world_id"),
            _raw_get(extension, "world_version"),
            _raw_get(extension, "world_format"),
        ),
        (fid, ver, world_format),
    ):
        raise Unsupported(
            fid, ver, "extension written for another world, version, or format"
        )
    if (
        raw_id is missing
        or raw_ver is missing
        or type(raw_id) is not str
        or not raw_id
        or type(raw_ver) is not str
        or not raw_ver
    ):
        raise Unsupported(
            fid, ver, "world id and content_version must be non-empty strings"
        )
    clean_extension: dict = {}
    for section in ("physics", "surface", "probe"):
        values = _raw_get(extension, section)
        if not isinstance(values, dict):
            raise Unsupported(fid, ver, f"extension section {section!r} missing")
        unknown = _first_unknown_key(values, EXTENSION_KEYS[section])
        if unknown is not None:
            raise Unsupported(
                fid, ver, f"extension field {section}.{_safe_repr(unknown)}"
            )
        clean_values: dict = {}
        for key in sorted(EXTENSION_KEYS[section]):
            val = _optional_value(values, key)
            if val is not _MISSING:
                clean_values[key] = val
        for key in REQUIRED[section]:
            if key not in clean_values:
                raise Unsupported(fid, ver, f"extension field {section}.{key} missing")
        for key in sorted(clean_values):
            if (section, key) in ZERO_ONLY and (
                not _finite_number(clean_values[key]) or clean_values[key] != 0
            ):
                raise Unsupported(
                    fid,
                    ver,
                    f"extension {section}.{key} = {_safe_repr(clean_values[key])} would move the "
                    "collision boundary (must be 0)",
                )
        clean_extension[section] = clean_values
    step = clean_extension["physics"].get("max_step_size")
    if not _finite_number(step) or step <= 0:
        raise Unsupported(
            fid, ver, f"extension physics.max_step_size {_safe_repr(step)}"
        )
    gravity = clean_extension["physics"].get("gravity")
    gravity_items = _list_snapshot(gravity, exact_len=3)
    if gravity_items is None or not all(_finite_number(v) for v in gravity_items):
        raise Unsupported(fid, ver, f"extension physics.gravity {_safe_repr(gravity)}")
    clean_extension["physics"]["gravity"] = gravity_items
    engine = clean_extension["physics"].get("engine")
    if type(engine) is not str or engine not in ENGINES:
        raise Unsupported(fid, ver, f"physics engine {_safe_repr(engine)}")
    for key in ("mu", "mu2", "kp", "kd", "max_vel"):
        value = clean_extension["surface"].get(key)
        if not _finite_number(value) or value < 0:
            raise Unsupported(fid, ver, f"extension surface.{key} {_safe_repr(value)}")
    for key in ("radius", "density"):
        value = clean_extension["probe"].get(key)
        if not _finite_number(value) or value <= 0:
            raise Unsupported(fid, ver, f"extension probe.{key} {_safe_repr(value)}")
    if (
        _probe_mass_inertia(
            clean_extension["probe"]["radius"], clean_extension["probe"]["density"]
        )
        is None
    ):
        raise Unsupported(
            fid,
            ver,
            "extension probe.radius and probe.density must produce finite positive "
            "mass and inertia",
        )
    drive = clean_extension["probe"].get("drive")
    if type(drive) is not str or not drive:
        raise Unsupported(fid, ver, f"extension probe.drive {_safe_repr(drive)}")
    for key in ("mu", "effort_limit", "max_speed"):
        value = clean_extension["probe"].get(key)
        if not _finite_number(value) or value < 0:
            raise Unsupported(fid, ver, f"extension probe.{key} {_safe_repr(value)}")
    clean_world = {
        "id": fid,
        "content_version": ver,
        "format": world_format,
        "geometry": clean_geometries,
        "places": clean_places,
    }
    return clean_world, clean_extension


def supported(world: dict, extension: dict) -> None:
    """Raise Unsupported for the first declared feature that cannot be mapped."""
    _validate_and_snapshot(world, extension)


def _boundaries_problem(value) -> str | None:
    """Why ``boundaries`` is malformed, or None: 3+ floor-plane vertices, one named edge each."""
    if not isinstance(value, dict):
        return "boundaries must be an object"
    unknown = _first_unknown_key(value, {"vertices", "edges"})
    if unknown is not None:
        return f"boundaries has an unknown field {_safe_repr(unknown)}"
    vertices = _list_snapshot(_raw_get(value, "vertices"))
    edges = _list_snapshot(_raw_get(value, "edges"))
    if vertices is None or edges is None:
        return "boundaries vertices and edges must be lists"
    if len(vertices) < 3:
        return "boundaries vertices must have at least 3 points"
    for index, vertex in enumerate(vertices):
        vertex_items = _list_snapshot(vertex, exact_len=2)
        if vertex_items is None or not all(_finite_number(n) for n in vertex_items):
            return f"boundaries vertices[{index}] must be a list of 2 finite numbers"
    if len(edges) != len(vertices):
        return "boundaries must have one edge per vertex"
    seen_edge_names: set[str] = set()
    for index, edge in enumerate(edges):
        if not isinstance(edge, dict):
            return f"boundaries edges[{index}] must have exactly name and kind"
        iter_keys = [k for k in edge]
        raw_keys = list(dict.keys(edge))
        if (
            len(raw_keys) != 2
            or len(iter_keys) != 2
            or any(type(k) is not str for k in raw_keys)
            or any(type(k) is not str for k in iter_keys)
            or set(raw_keys) != {"name", "kind"}
            or set(iter_keys) != {"name", "kind"}
        ):
            return f"boundaries edges[{index}] must have exactly name and kind"
        try:
            edge_name = edge["name"]
            edge_kind = edge["kind"]
        except KeyError:
            return f"boundaries edges[{index}] must have exactly name and kind"
        if type(edge_name) is not str or not edge_name:
            return f"boundaries edges[{index}] name must be a non-empty string"
        if edge_name in seen_edge_names:
            return f"boundaries edges[{index}] name {edge_name!r} is duplicated"
        seen_edge_names.add(edge_name)
        if type(edge_kind) is not str or edge_kind not in BOUNDARY_KINDS:
            return f"boundaries edges[{index}] kind must be one of {BOUNDARY_KINDS}"
        if type(edge) is not dict:
            raw_edge_name = dict.get(edge, "name", _MISSING)
            raw_edge_kind = dict.get(edge, "kind", _MISSING)
            if type(raw_edge_name) is not str or not raw_edge_name:
                return f"boundaries edges[{index}] name must be a non-empty string"
            if raw_edge_name != edge_name and raw_edge_name in seen_edge_names:
                return f"boundaries edges[{index}] name {raw_edge_name!r} is duplicated"
            seen_edge_names.add(raw_edge_name)
            if type(raw_edge_kind) is not str or raw_edge_kind not in BOUNDARY_KINDS:
                return f"boundaries edges[{index}] kind must be one of {BOUNDARY_KINDS}"
    return None


def _traversals_problem(world: dict, *, places_items: list | None = None) -> str | None:
    """Why ``traversals`` is malformed or references unknown places, or None."""
    traversals = _list_snapshot(_raw_get(world, "traversals"), min_len=1)
    if traversals is None:
        return "traversals must be a non-empty list"
    raw_places = (
        places_items
        if places_items is not None
        else _list_snapshot(_raw_get(world, "places", []))
    )
    if raw_places is None:
        return "places must be a list"
    places: dict[str, object] = {}
    for place in raw_places:
        if isinstance(place, dict):
            pname = _raw_get(place, "name")
            if type(pname) is str:
                places[pname] = _raw_get(place, "type")
    seen_names: set[str] = set()
    for index, item in enumerate(traversals):
        if not isinstance(item, dict):
            return f"traversals[{index}] must be an object"
        iter_keys = [k for k in item]
        raw_keys = list(dict.keys(item))
        if (
            len(raw_keys) != len(TRAVERSAL_KEYS)
            or len(iter_keys) != len(TRAVERSAL_KEYS)
            or any(type(k) is not str for k in raw_keys)
            or any(type(k) is not str for k in iter_keys)
            or set(raw_keys) != TRAVERSAL_KEYS
            or set(iter_keys) != TRAVERSAL_KEYS
        ):
            return (
                f"traversals[{index}] must have exactly "
                f"{', '.join(sorted(TRAVERSAL_KEYS))}"
            )
        try:
            name = item["name"]
        except KeyError:
            return (
                f"traversals[{index}] must have exactly "
                f"{', '.join(sorted(TRAVERSAL_KEYS))}"
            )
        if type(name) is not str or not name:
            return f"traversals[{index}].name must be a non-empty string"
        if name in seen_names:
            return f"traversals[{index}].name {name!r} is duplicated"
        seen_names.add(name)
        if type(item) is not dict:
            raw_name = dict.get(item, "name", _MISSING)
            if type(raw_name) is not str or not raw_name:
                return f"traversals[{index}].name must be a non-empty string"
            if raw_name != name and raw_name in seen_names:
                return f"traversals[{index}].name {raw_name!r} is duplicated"
            seen_names.add(raw_name)
        resolved: dict[str, str] = {}
        raw_resolved: dict[str, str] = {}
        for field in TRAVERSAL_PLACE_FIELDS:
            try:
                target = item[field]
            except KeyError:
                return (
                    f"traversals[{index}] must have exactly "
                    f"{', '.join(sorted(TRAVERSAL_KEYS))}"
                )
            if type(target) is not str or not target:
                return f"traversals[{index}].{field} must be a non-empty string"
            if target not in places:
                return f"traversals[{index}].{field} names unknown place {target!r}"
            expected_type = TRAVERSAL_PLACE_TYPES[field]
            if type(places[target]) is not str or places[target] != expected_type:
                return (
                    f"traversals[{index}].{field} place {target!r} must have type "
                    f"{expected_type!r}"
                )
            resolved[field] = target
            if type(item) is not dict:
                raw_target = dict.get(item, field, _MISSING)
                if type(raw_target) is not str or not raw_target:
                    return f"traversals[{index}].{field} must be a non-empty string"
                if raw_target not in places:
                    return f"traversals[{index}].{field} names unknown place {raw_target!r}"
                if (
                    type(places[raw_target]) is not str
                    or places[raw_target] != expected_type
                ):
                    return (
                        f"traversals[{index}].{field} place {raw_target!r} must have "
                        f"type {expected_type!r}"
                    )
                raw_resolved[field] = raw_target
        if resolved["from"] == resolved["finish"] or (
            type(item) is not dict and raw_resolved["from"] == raw_resolved["finish"]
        ):
            return f"traversals[{index}] endpoints 'from' and 'finish' must be distinct"
    return None


def _no_neg_zero(value):
    return 0.0 if type(value) is float and value == 0.0 else value


def _v(values) -> str:
    return " ".join(repr(0.0 if (f := float(v)) == 0.0 else f) for v in values)


def _pose(xyz, yaw_deg=0.0) -> str:
    rad = math.radians(math.remainder(float(yaw_deg), 360.0))
    if rad == 0.0:
        rad = 0.0
    return f"{_v(xyz)} 0 0 {rad!r}"


def _pose_rpy(xyz, rpy: tuple[float, float, float]) -> str:
    r, p, y = (0.0 if a == 0.0 else a for a in rpy)
    return f"{_v(xyz)} {r!r} {p!r} {y!r}"


def place_points(world: dict) -> list[tuple[str, list[float], float | None]]:
    """(marker name, xyz, yaw or None) for every named place."""
    out = []
    for place in world["places"]:
        name, kind = place["name"], place["type"]
        if kind == "segment":
            out.append((name, place["reference"], None))
            out += [
                (f"{name}/{i}", point, None) for i, point in enumerate(place["points"])
            ]
        elif kind == "polyline":
            out += [
                (f"{name}/{i}", point, None) for i, point in enumerate(place["points"])
            ]
        elif kind == "pose":
            out.append((name, place["position"], float(place["yaw_deg"])))
        elif kind == "region":
            z = float(place.get("z", 0.0))
            out.append((f"{name}/min", [place["x"][0], place["y"][0], z], None))
            out.append((f"{name}/max", [place["x"][1], place["y"][1], z], None))
    return out


def link_name(marker: str) -> str:
    return marker.replace("/", "--")


def to_sdf(
    world: dict,
    extension: dict,
    probe: list[float] | None = None,
    cameras: str = "",
    robot_sdf: str = "",
    *,
    sha256: str | None = None,
) -> str:
    """Translate a world spec to SDF 1.9. Geometry is copied verbatim."""
    if sha256 is not None:
        _require_sha256(sha256)
    clean_world, clean_extension = _validate_and_snapshot(world, extension)
    return _to_sdf_validated(
        clean_world,
        clean_extension,
        probe=probe,
        cameras=cameras,
        robot_sdf=robot_sdf,
        sha256=sha256,
    )


def _to_sdf_validated(
    clean_world: dict,
    clean_extension: dict,
    probe: list[float] | None = None,
    cameras: str = "",
    robot_sdf: str = "",
    *,
    sha256: str | None = None,
) -> str:
    """Translate an already validated/snapshotted world and extension to SDF 1.9."""
    if sha256 is not None:
        _require_sha256(sha256)
    physics, surface_values = clean_extension["physics"], clean_extension["surface"]
    min_depth = _no_neg_zero(surface_values["min_depth"])
    soft_cfm = _no_neg_zero(surface_values["soft_cfm"])
    mu = _no_neg_zero(surface_values["mu"])
    mu2 = _no_neg_zero(surface_values["mu2"])
    kp = _no_neg_zero(surface_values["kp"])
    kd = _no_neg_zero(surface_values["kd"])
    max_vel = _no_neg_zero(surface_values["max_vel"])
    surface = (
        f"<surface><friction><ode><mu>{mu}</mu>"
        f"<mu2>{mu2}</mu2></ode></friction>"
        f"<contact><ode><kp>{kp}</kp><kd>{kd}</kd>"
        f"<max_vel>{max_vel}</max_vel>"
        f"<min_depth>{min_depth}</min_depth>"
        f"<soft_cfm>{soft_cfm}</soft_cfm></ode>"
        "</contact></surface>"
    )
    out = [
        '<?xml version="1.0" ?>',
        '<sdf version="1.9">',
        f"  <world name={quoteattr(clean_world['id'])}>",
    ]
    if clean_world["format"] == FORMAT_04:
        provenance = {
            "world_id": clean_world["id"],
            "world_version": clean_world["content_version"],
            "world_format": clean_world["format"],
        }
        if sha256 is not None:
            provenance["sha256"] = sha256
        provenance_json = (
            json.dumps(
                provenance, ensure_ascii=True, separators=(",", ":"), sort_keys=True
            )
            .replace("--", "\\u002d\\u002d")
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("\x7f", "\\u007f")
        )
        out.append(f"    <!-- livingproof:world {provenance_json} -->")
    gravity_line = f"    <gravity>{_v(physics['gravity'])}</gravity>"
    out += [
        gravity_line,
        (
            '    <physics name="fixed" type="ignored">'
            f"<max_step_size>{physics['max_step_size']}</max_step_size>"
            "<real_time_factor>0</real_time_factor></physics>"
        ),
        (
            '    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics">'
            f"<engine><filename>gz-physics-{physics['engine']}-plugin</filename></engine>"
            "</plugin>"
        ),
        '    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>',
        (
            '    <plugin filename="gz-sim-scene-broadcaster-system" '
            'name="gz::sim::systems::SceneBroadcaster"/>'
        ),
        (
            "    <scene><ambient>0.6 0.6 0.6 1</ambient><background>0.12 0.14 0.18 1"
            "</background><shadows>false</shadows></scene>"
        ),
        (
            '    <light name="sun" type="directional"><pose>0 0 8 0 0 0</pose>'
            "<direction>-0.3 0.2 -1</direction><diffuse>0.9 0.9 0.9 1</diffuse></light>"
        ),
    ]
    for geometry in clean_world["geometry"]:
        colour = _visual_colour(geometry)
        if is_pitched_ramp(geometry):
            local_size, rpy, _ = pitched_ramp_box(geometry)
            box = f"<geometry><box><size>{_v(local_size)}</size></box></geometry>"
            out.append(
                f"    <model name={quoteattr(geometry['name'])}><static>true</static>"
                f'<pose>{_pose_rpy(geometry["centre"], rpy)}</pose><link name="link">'
                f'<collision name="collision">{box}{surface}</collision>'
                f'<visual name="visual">{box}' + _visual_material(colour) + "</visual>"
                "</link></model>"
            )
        elif is_stepped_ramp(geometry):
            origin = geometry["centre"]
            parts = []
            for step in stepped_ramp_steps(geometry):
                offset = [step["centre"][i] - origin[i] for i in range(3)]
                box = f"<geometry><box><size>{_v(step['size'])}</size></box></geometry>"
                cname = quoteattr(step["collision_name"])
                vname = quoteattr(f"visual-{step['collision_name']}")
                parts.append(
                    f"<collision name={cname}><pose>{_pose(offset)}</pose>"
                    f"{box}{surface}</collision>"
                    f"<visual name={vname}><pose>{_pose(offset)}</pose>"
                    f"{box}" + _visual_material(colour) + "</visual>"
                )
            out.append(
                f"    <model name={quoteattr(geometry['name'])}><static>true</static>"
                f'<pose>{_pose(origin)}</pose><link name="link">'
                + "".join(parts)
                + "</link></model>"
            )
        else:
            box = f"<geometry><box><size>{_v(geometry['size'])}</size></box></geometry>"
            out.append(
                f"    <model name={quoteattr(geometry['name'])}><static>true</static>"
                f'<pose>{_pose(geometry["centre"])}</pose><link name="link">'
                f'<collision name="collision">{box}{surface}</collision>'
                f'<visual name="visual">{box}' + _visual_material(colour) + "</visual>"
                "</link></model>"
            )
    out.append('    <model name="places"><static>true</static>')
    for marker, xyz, yaw in place_points(clean_world):
        size = "0.24 0.06 0.01" if yaw is not None else "0.04 0.04 0.01"
        rgba = "0.1 0.3 0.9 1" if yaw is not None else "1 0.5 0 1"
        out.append(
            f"      <link name={quoteattr(link_name(marker))}>"
            f"<pose>{_pose(xyz, yaw or 0.0)}</pose>"
            f'<visual name="v"><geometry><box><size>{size}</size></box></geometry>'
            f"<material><diffuse>{rgba}</diffuse><ambient>{rgba}</ambient></material>"
            "</visual></link>"
        )
    for region in clean_world["places"]:
        if region["type"] != "region":
            continue
        centre = [
            (region["x"][0] + region["x"][1]) / 2,
            (region["y"][0] + region["y"][1]) / 2,
            float(region.get("z", 0.0)) + 0.0006,
        ]
        size = [region["x"][1] - region["x"][0], region["y"][1] - region["y"][0], 0.001]
        out.append(
            f"      <link name={quoteattr(f'region-visual--{region["name"]}')}>"
            f"<pose>{_pose(centre)}</pose>"
            f'<visual name="v"><geometry><box><size>{_v(size)}</size></box></geometry>'
            "<material><diffuse>0.1 0.6 0.5 1</diffuse><ambient>0.1 0.6 0.5 1</ambient>"
            "</material></visual></link>"
        )
    out.append("    </model>")
    if probe is not None:
        probe_vals = _safe_vec(probe, 3, exact=True)
        if probe_vals is None:
            raise ValueError(
                f"probe must be a sequence of 3 finite numbers, got {_safe_repr(probe)}"
            )
        probe_values = clean_extension["probe"]
        radius = probe_values["radius"]
        probe_inertia = _probe_mass_inertia(radius, probe_values["density"])
        assert probe_inertia is not None
        mass, inertia = probe_inertia
        small = (
            "<inertial><mass>0.01</mass><inertia><ixx>1e-5</ixx><iyy>1e-5</iyy>"
            "<izz>1e-5</izz></inertia></inertial>"
        )
        probe_effort = _no_neg_zero(probe_values["effort_limit"])
        probe_speed = _no_neg_zero(probe_values["max_speed"])
        probe_mu = _no_neg_zero(probe_values["mu"])
        limit = (
            f"<limit><lower>-1e6</lower><upper>1e6</upper>"
            f"<effort>{probe_effort}</effort>"
            f"<velocity>{probe_speed}</velocity></limit>"
        )
        out += [
            f'    <model name="probe"><pose>{_v(probe_vals)} 0 0 0</pose>',
            f'      <link name="slide-x">{small}</link><link name="slide-y">{small}</link>',
            (
                f'      <link name="ball"><inertial><mass>{mass!r}</mass><inertia>'
                f"<ixx>{inertia!r}</ixx><iyy>{inertia!r}</iyy><izz>{inertia!r}</izz>"
                "</inertia></inertial>"
                f'<collision name="collision"><geometry><sphere><radius>{radius}</radius>'
                "</sphere></geometry>"
                f"<surface><friction><ode><mu>{probe_mu}</mu>"
                f"<mu2>{probe_mu}</mu2></ode></friction>"
                f"<contact><ode><kp>{kp}</kp><kd>{kd}</kd>"
                f"<max_vel>{max_vel}</max_vel>"
                "<min_depth>0</min_depth></ode></contact></surface></collision>"
                f'<visual name="visual"><geometry><sphere><radius>{radius}</radius></sphere>'
                "</geometry><material><diffuse>0.95 0.45 0.1 1</diffuse></material></visual>"
                '<sensor name="contact" type="contact"><always_on>true</always_on>'
                "<update_rate>0</update_rate><contact><collision>collision</collision>"
                "<topic>/probe/contact</topic></contact></sensor></link>"
            ),
            (
                f'      <joint name="probe-x" type="prismatic"><parent>world</parent>'
                f"<child>slide-x</child><axis><xyz>1 0 0</xyz>{limit}</axis></joint>"
            ),
            (
                f'      <joint name="probe-y" type="prismatic"><parent>slide-x</parent>'
                f"<child>slide-y</child><axis><xyz>0 1 0</xyz>{limit}</axis></joint>"
            ),
            (
                '      <joint name="probe-z" type="prismatic"><parent>slide-y</parent>'
                "<child>ball</child><axis><xyz>0 0 1</xyz>"
                "<limit><lower>-1e6</lower><upper>1e6</upper></limit></axis></joint>"
            ),
            "    </model>",
        ]
    if robot_sdf:
        out.append(robot_sdf)
    if cameras:
        out.insert(
            out.index(gravity_line) + 1,
            '    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">'
            "<render_engine>ogre2</render_engine></plugin>",
        )
        out.append(cameras)
    out += ["  </world>", "</sdf>"]
    return "\n".join(out) + "\n"


def sdf_check(path: Path) -> dict:
    """Native SDFormat validation with `gz sdf -k`."""
    done = subprocess.run(
        ["gz", "sdf", "-k", str(path)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    all_lines = split_ascii_lines(done.stdout) + split_ascii_lines(done.stderr)
    stripped_lines = [line.strip(" \t") for line in all_lines]
    has_valid = any(line in ("Valid", "Valid.") for line in stripped_lines)
    has_error = any(
        re.match(
            r"(?i)(?:\[(?:err|error)\](?:$|[\s:\[(.])"
            r"|(?:err|errors?|invalid)(?:$|[\s:\[\],=/]"
            r"|\.(?:$|[\s:\[\](])"
            r"|code(?:\b|\d)"
            r"|-\d+"
            r"|\(\d))",
            part,
        )
        is not None
        for line in all_lines
        for part in (
            segment.strip(" \t") for segment in re.split(r"[\r\v\f\x00]", line)
        )
    )
    raw_text = done.stdout + done.stderr
    text = raw_text.strip(" \t\r\n")
    return {
        "status": (
            "PASS" if done.returncode == 0 and has_valid and not has_error else "FAIL"
        ),
        "method": "gz sdf -k",
        "output": text[-500:],
    }


def _kill_worker_group(proc: subprocess.Popen[str]) -> None:
    """Best-effort kill of a worker process group on timeout."""
    signal_process_group(proc, signal.SIGKILL, fallback_kill=True)


def _worker(sdf: str, scenario: dict, timeout: float = 300) -> dict:
    if not _finite_number(timeout) or timeout <= 0:
        raise ValueError(
            f"world worker timeout {_safe_repr(timeout)} must be a finite positive number."
        )
    env = os.environ.copy()
    if not env.get("GZ_IP"):
        env["GZ_IP"] = "127.0.0.1"
    if not env.get("GZ_PARTITION"):
        env["GZ_PARTITION"] = f"livingproof_world_{uuid.uuid4().hex}"
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        try:
            tmp_dir = tempfile.TemporaryDirectory(prefix="gazebo-world-")
            tmp_path = Path(tmp_dir.name)
            path = tmp_path / "world.sdf"
            scenario_path = tmp_path / "scenario.json"
            path.write_text(sdf, encoding="utf-8")
            scenario_path.write_text(
                json.dumps(scenario, allow_nan=False), encoding="utf-8"
            )
        except (OSError, ValueError, TypeError):
            raise RuntimeError(
                "Gazebo world worker setup failed (category=world_worker_setup_error)"
            ) from None
        proc = None
        try:
            try:
                with mask_stop_signals() as newly_blocked:
                    try:
                        proc = subprocess.Popen(
                            linux_pdeathsig_command(
                                [
                                    sys.executable,
                                    "-m",
                                    "livingproof_sim_gazebo._world_worker",
                                    str(path),
                                    f"@{scenario_path}",
                                ],
                                unblock_signals=newly_blocked,
                            ),
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL,
                            text=False,
                            env=env,
                            start_new_session=True,
                        )
                    except (OSError, ValueError, TypeError):
                        raise RuntimeError(
                            "Gazebo world worker could not be started "
                            "(category=world_worker_launch_error)"
                        ) from None
                raw_stdout = read_bounded_worker_stdout(
                    proc, float(timeout), MAX_JSON_FILE_BYTES, label="world worker"
                )
            except subprocess.TimeoutExpired:
                if proc is not None:
                    with mask_stop_signals():
                        with suppress(OSError):
                            _kill_worker_group(proc)
                        with suppress(
                            subprocess.TimeoutExpired, OSError, ValueError, UnicodeError
                        ):
                            proc.wait(timeout=5)
                raise RuntimeError(
                    f"Gazebo world worker timed out after {timeout:g}s "
                    "(category=world_worker_timeout)"
                ) from None
            except (OSError, ValueError, UnicodeError):
                if proc is not None:
                    with mask_stop_signals():
                        with suppress(OSError):
                            _kill_worker_group(proc)
                        with suppress(
                            subprocess.TimeoutExpired, OSError, ValueError, UnicodeError
                        ):
                            proc.wait(timeout=5)
                raise RuntimeError(
                    "Gazebo world worker I/O failed (category=world_worker_io_error)"
                ) from None
            except BaseException:
                if proc is not None:
                    with mask_stop_signals():
                        with suppress(OSError):
                            _kill_worker_group(proc)
                        with suppress(
                            subprocess.TimeoutExpired, OSError, ValueError, UnicodeError
                        ):
                            proc.wait(timeout=5)
                raise
        finally:
            if proc is not None:
                with mask_stop_signals():
                    for stream_name in ("stdout", "stderr"):
                        stream = getattr(proc, stream_name, None)
                        if stream is not None and not getattr(stream, "closed", True):
                            with suppress(OSError):
                                stream.close()
    finally:
        with mask_stop_signals():
            if tmp_dir is not None:
                with suppress(OSError):
                    tmp_dir.cleanup()
    if proc.returncode != 0:
        raise RuntimeError(
            f"Gazebo world worker failed "
            f"(category=world_worker_exit, rc={proc.returncode})"
        )
    if isinstance(raw_stdout, (bytes, bytearray)):
        try:
            stdout = raw_stdout.decode("utf-8")
        except UnicodeDecodeError:
            raise RuntimeError(
                "Gazebo world worker returned invalid JSON "
                "(category=world_worker_invalid_json)"
            ) from None
    else:
        stdout = raw_stdout
    lines = [line for line in split_ascii_lines(stdout) if line.strip(" \t")]
    if not lines:
        raise RuntimeError(
            f"Gazebo world worker returned no output "
            f"(category=world_worker_no_output, rc={proc.returncode})"
        )
    try:
        payload = strict_json_loads(lines[-1])
    except ValueError:
        raise RuntimeError(
            "Gazebo world worker returned invalid JSON "
            "(category=world_worker_invalid_json)"
        ) from None
    if not isinstance(payload, dict):
        raise RuntimeError(  # noqa: TRY004 -- preserve worker RuntimeError contract
            "Gazebo world worker returned invalid JSON payload "
            "(category=world_worker_invalid_json)"
        )
    return payload


def _aabb_within_tol_exact(
    centre: tuple[int | float, int | float, int | float],
    lo: tuple[int | float, int | float, int | float],
    hi: tuple[int | float, int | float, int | float],
    radius: float,
    tol: float,
) -> bool:
    threshold = Fraction(radius) + Fraction(tol)
    if threshold < 0:
        return False
    excess = tuple(
        max(
            Fraction(lo[i]) - Fraction(centre[i]),
            Fraction(0),
            Fraction(centre[i]) - Fraction(hi[i]),
        )
        for i in range(3)
    )
    dist_sq = excess[0] * excess[0] + excess[1] * excess[1] + excess[2] * excess[2]
    return dist_sq <= threshold * threshold


def boxes_reached(
    samples: list[dict], boxes: dict, radius: float, tol: float, skip=("floor",)
) -> list[str]:
    """Names of boxes whose surface the sphere came within ``tol`` of.

    Uses the sampled probe centre and the loaded world's axis-aligned boxes
    (rotated pitched ramps and stepped ramps therefore use their inflated/outer
    ``world_aabb()`` bounds — for stepped ramps, that box covers empty air
    above lower steps; ``simulator._contacts()`` and
    ``compute_collider_contacts()`` use exact oriented boxes). Uses the signed sum ``radius + tol`` as the effective reach
    threshold (returning ``[]`` when ``radius + tol < 0``). Validates exact
    numeric inputs and falls back to exact rational arithmetic near the
    tolerance boundary, for exact integers above ``2**53`` that fit in
    ``float``, on subnormals, or when subtraction overflows (exact integer
    inputs overflowing ``float`` are ignored). Callers evaluating ``livingproof-world/0.4`` specs should pass
    ``skip`` derived from ``role == "floor"`` geometry names (for example,
    ``{g["name"] for g in world["geometry"] if g["role"] == "floor"}``) rather
    than relying on the legacy ``("floor",)`` default.
    """
    if isinstance(skip, (str, UserString, bytes, bytearray, memoryview, range)):
        raise TypeError("skip must be a collection of box names, not a string or bytes")
    if isinstance(samples, (str, UserString, bytes, bytearray, memoryview, range)):
        raise TypeError(
            "samples must be a collection of sample dicts, not a string, bytes, or range"
        )
    skip_items = (
        skip if type(skip) in (list, tuple, set, frozenset) else tuple(x for x in skip)
    )
    sample_items = (
        samples if type(samples) in (list, tuple) else tuple(x for x in samples)
    )
    radius_f = _safe_float(radius) if _number(radius) else None
    tol_f = _safe_float(tol) if _number(tol) else None
    if radius_f is None or tol_f is None:
        return []
    scalar_needs_exact = (type(radius) is int and abs(radius) > (1 << 53)) or (
        type(tol) is int and abs(tol) > (1 << 53)
    )
    hit = set()
    for name, box in boxes.items():
        if name in skip_items:
            continue
        lo_pair = _safe_raw_and_float_vec(box["min"], 3)
        hi_pair = _safe_raw_and_float_vec(box["max"], 3)
        if lo_pair is None or hi_pair is None:
            continue
        lo_raw: tuple[int | float, int | float, int | float] = lo_pair[0]  # type: ignore[assignment]
        lo: tuple[float, float, float] = lo_pair[1]  # type: ignore[assignment]
        hi_raw: tuple[int | float, int | float, int | float] = hi_pair[0]  # type: ignore[assignment]
        hi: tuple[float, float, float] = hi_pair[1]  # type: ignore[assignment]
        if any(lo_raw[i] > hi_raw[i] for i in range(3)):
            continue
        box_needs_exact = scalar_needs_exact or any(
            type(v) is int and abs(v) > (1 << 53) for v in (*lo_raw, *hi_raw)
        )
        for sample in sample_items:
            centre_pair = _safe_raw_and_float_vec(
                (sample["x"], sample["y"], sample["z"]), 3
            )
            if centre_pair is None:
                continue
            centre_raw: tuple[int | float, int | float, int | float] = centre_pair[0]  # type: ignore[assignment]
            centre: tuple[float, float, float] = centre_pair[1]  # type: ignore[assignment]
            if box_needs_exact or any(
                type(v) is int and abs(v) > (1 << 53) for v in centre_raw
            ):
                if _aabb_within_tol_exact(centre_raw, lo_raw, hi_raw, radius, tol):
                    hit.add(name)
                    break
                continue
            lo_diffs = tuple(lo[i] - centre[i] for i in range(3))
            hi_diffs = tuple(centre[i] - hi[i] for i in range(3))
            excess = tuple(max(lo_diffs[i], 0.0, hi_diffs[i]) for i in range(3))
            if not all(math.isfinite(v) for v in (*lo_diffs, *hi_diffs, *excess)):
                if _aabb_within_tol_exact(centre_raw, lo_raw, hi_raw, radius, tol):
                    hit.add(name)
                    break
                continue
            distance = math.hypot(*excess)
            diff = distance - radius_f
            margin = diff - tol_f
            ex_errs = tuple(
                abs(_two_sum_err(lo[i], -centre[i]))
                if excess[i] > 0.0 and lo_diffs[i] >= hi_diffs[i]
                else (abs(_two_sum_err(centre[i], -hi[i])) if excess[i] > 0.0 else 0.0)
                for i in range(3)
            )
            ex_err = math.hypot(*ex_errs)
            guard = (
                ex_err
                + 1e-9 * max(abs(distance), abs(radius_f), abs(tol_f))
                + 4.0 * sys.float_info.min
            )
            if (
                not (
                    math.isfinite(distance)
                    and math.isfinite(diff)
                    and math.isfinite(margin)
                    and math.isfinite(ex_err)
                    and math.isfinite(guard)
                )
                or _has_subnormal(
                    (*centre, *lo, *hi, *excess, distance, radius_f, tol_f)
                )
                or abs(margin) <= guard
            ):
                if _aabb_within_tol_exact(centre_raw, lo_raw, hi_raw, radius, tol):
                    hit.add(name)
                    break
                continue
            if margin <= 0.0:
                hit.add(name)
                break
    return sorted(hit)


def _local_z_is_positive(
    point: list[float] | tuple[float, float, float],
    centre: list[float] | tuple[float, float, float],
    quat: tuple[float, float, float, float],
    rel: tuple[float, float, float],
) -> bool:
    """Return True iff ``point`` lies strictly above the pitched ramp's midplane."""
    if not all(math.isfinite(v) for v in rel):
        return False
    mag = max(1.0, abs(rel[0]), abs(rel[1]), abs(rel[2]))
    if abs(rel[2]) > 1e-12 * mag:
        return rel[2] > 0.0
    rel_in = (
        Fraction(float(point[0])) - Fraction(float(centre[0])),
        Fraction(float(point[1])) - Fraction(float(centre[1])),
        Fraction(float(point[2])) - Fraction(float(centre[2])),
    )
    inv_q = tuple(Fraction(float(v)) for v in _quat_conj(quat))
    if inv_q == (Fraction(0), Fraction(0), Fraction(0), Fraction(0)):
        return rel_in[2] > 0
    return _quat_rotate_rational(inv_q, rel_in)[2] > 0


def _surface_pose_and_normal_at(
    point: list[float] | tuple[float, float, float],
    geometry: list[dict],
    radius: float,
) -> tuple[list[float], tuple[float, float, float]]:
    """Surface contact point and upward unit normal for ``point``, else ``(point, +z)``.

    Preserves the priority rules of ``_surface_normal_at`` and projects ``point``
    onto the supporting top plane when it lies strictly below that face within
    the 1 mm surface tolerance band (so ``probe_start`` does not penetrate the
    surface). For pitched ramps whose perpendicular local-face check misses, a
    vertical top-plane projection within ``1e-3 + 1e-12`` m is also checked so
    rounded poses near the low or high top corner stay matched (downward-rounded
    poses snap vertically; upward-rounded poses stay unprojected). When a pose
    past the high top corner still falls inside the local face within the
    perpendicular ``1e-3`` m band, that sloped-face snap takes precedence over
    the end-cap branch. Otherwise, poses over a pitched ramp's exposed high end
    cap (at or past the high top corner, from ``-gap_tol`` where ``gap_tol``
    scales ``1e-12`` m up with ``8 * sys.float_info.epsilon`` times
    ``max(1.0, |centre[axis]|, |base[axis]|, |high_top_along|)`` for float
    rounding up to ``thickness * sin(|pitch_deg|) + 1e-6 + gap_tol`` m, on or
    above the ramp's bottom face ``rel[2] >= -hz - 1e-6``, and within
    ``1e-3 + 1e-12`` m of the high top edge height, matching ``livingproof-worlds``) snap straight up to
    that edge height with ``+z`` normal when below the edge; poses strictly
    above the edge do not override another pitched ramp's snap and return
    ``(point, +z)`` only when no pitched ramp matches. Tied pitched-ramp seams
    are not projected along either ramp normal to avoid pushing into the
    opposing slope.
    """
    point_raw = (point[0], point[1], point[2])
    base = [float(point_raw[0]), float(point_raw[1]), float(point_raw[2])]
    candidates: list[
        tuple[float, tuple[float, float, float], tuple[float, float, float]]
    ] = []
    flat_dist: float | None = None
    flat_inside = False
    flat_snap_z = base[2]
    for item in geometry:
        if is_pitched_ramp(item):
            local_size, _, quat = pitched_ramp_box(item)
            centre_seq = item["centre"]
            centre = (centre_seq[0], centre_seq[1], centre_seq[2])
            rel = (
                base[0] - float(centre[0]),
                base[1] - float(centre[1]),
                base[2] - float(centre[2]),
            )
            rel = _quat_rotate(_quat_conj(quat), rel)
            hx, hy, hz = (0.5 * float(v) for v in local_size)
            in_local_face = abs(rel[0]) <= hx + _EPS and abs(rel[1]) <= hy + _EPS
            vertical_snap_dz: float | None = None
            if not in_local_face:
                up_local = _quat_rotate(_quat_conj(quat), (0.0, 0.0, 1.0))
                if up_local[2] > _EPS:
                    dz_to_top = (hz - rel[2]) / up_local[2]
                    if abs(dz_to_top) <= 1e-3 + 1e-12:
                        proj_x = rel[0] + dz_to_top * up_local[0]
                        proj_y = rel[1] + dz_to_top * up_local[1]
                        if abs(proj_x) <= hx + _EPS and abs(proj_y) <= hy + _EPS:
                            in_local_face = True
                            vertical_snap_dz = max(0.0, dz_to_top)
            matched_ramp = False
            if in_local_face:
                dist = abs(rel[2] - hz)
                dist_tol = 1e-3 + 1e-12 if vertical_snap_dz is not None else 1e-3
                if dist <= dist_tol and _local_z_is_positive(
                    point_raw, centre, quat, rel
                ):
                    normal = _quat_rotate(quat, (0.0, 0.0, 1.0))
                    if normal[2] < 0.0:
                        normal = (-normal[0], -normal[1], -normal[2])
                        snap_offset = (0.0, 0.0, 0.0)
                    elif vertical_snap_dz is not None:
                        snap_offset = (0.0, 0.0, vertical_snap_dz)
                    else:
                        lift = max(0.0, hz - rel[2])
                        snap_offset = (
                            lift * normal[0],
                            lift * normal[1],
                            lift * normal[2],
                        )
                    candidates.append((dist, snap_offset, normal))
                    matched_ramp = True
            if not matched_ramp:
                axis_idx = _axis_index(item)
                cross_idx = 1 - axis_idx
                length, width, thickness = (float(v) for v in item["size"])
                if (
                    abs(base[cross_idx] - float(centre[cross_idx]))
                    <= 0.5 * width + _EPS
                ):
                    theta = math.radians(float(item["pitch_deg"]))
                    cos_t, sin_t = math.cos(theta), math.sin(theta)
                    sign = 1.0 if sin_t >= 0.0 else -1.0
                    high_top_along = (
                        sign * 0.5 * length * cos_t - 0.5 * thickness * sin_t
                    )
                    centre_along = float(centre[axis_idx])
                    along = base[axis_idx] - centre_along
                    gap = (along - high_top_along) * sign
                    gap_tol = max(
                        1e-12,
                        8.0
                        * sys.float_info.epsilon
                        * max(
                            1.0,
                            abs(centre_along),
                            abs(base[axis_idx]),
                            abs(high_top_along),
                        ),
                    )
                    if (
                        -gap_tol <= gap <= thickness * abs(sin_t) + _EPS + gap_tol
                        and rel[2] >= -hz - _EPS
                    ):
                        high_z = (
                            float(centre[2])
                            + 0.5 * length * abs(sin_t)
                            + 0.5 * thickness * cos_t
                        )
                        dz_high = high_z - base[2]
                        if abs(dz_high) <= 1e-3 + 1e-12:
                            if dz_high > 0.0:
                                flat_inside = True
                                flat_snap_z = max(flat_snap_z, high_z)
                            elif dz_high == 0.0:
                                flat_dist = 0.0
        else:
            if item.get("role") not in ("floor", "step", "ramp"):
                continue
            pz = base[2]
            for prim in geometry_primitives([item]):
                centre = prim["centre"]
                hx, hy, hz = (0.5 * float(v) for v in prim["size"])
                if (
                    abs(base[0] - centre[0]) <= hx + _EPS
                    and abs(base[1] - centre[1]) <= hy + _EPS
                ):
                    top = centre[2] + hz
                    bottom = centre[2] - hz
                    dist = abs(pz - top)
                    if dist <= 1e-3:
                        if bottom <= pz <= top:
                            flat_inside = True
                            flat_snap_z = max(flat_snap_z, top)
                        elif pz > top and (flat_dist is None or dist < flat_dist):
                            flat_dist = dist
    if flat_inside:
        return [base[0], base[1], flat_snap_z], (0.0, 0.0, 1.0)
    if not candidates:
        return base, (0.0, 0.0, 1.0)
    min_ramp_dist = min(dist for dist, _, _ in candidates)
    if flat_dist is not None and (
        flat_dist <= _EPS or flat_dist <= min_ramp_dist + _EPS
    ):
        return base, (0.0, 0.0, 1.0)
    in_band = [
        (snap_offset, normal)
        for dist, snap_offset, normal in candidates
        if dist <= min_ramp_dist + _EPS
    ]
    if len(in_band) == 1:
        snap_offset, normal = in_band[0]
        snapped = (
            [
                base[0] + snap_offset[0],
                base[1] + snap_offset[1],
                base[2] + snap_offset[2],
            ]
            if any(snap_offset)
            else base
        )
        return snapped, normal
    primitives = geometry_primitives(geometry)
    best_normal = (0.0, 0.0, 1.0)
    best_clearance = -math.inf
    for normal in [(0.0, 0.0, 1.0), *(n for _, n in in_band)]:
        probe_pos = (
            base[0] + radius * normal[0],
            base[1] + radius * normal[1],
            base[2] + radius * normal[2],
        )
        clearance = min(
            point_box_signed_distance(probe_pos, prim) for prim in primitives
        )
        if clearance > best_clearance + 1e-12:
            best_clearance = clearance
            best_normal = normal
    return base, best_normal


def _surface_normal_at(
    point: list[float] | tuple[float, float, float],
    geometry: list[dict],
    radius: float,
) -> tuple[float, float, float]:
    """Upward unit normal for the supporting surface at ``point``, else +z.

    Walkable flat tops (floor, step, stepped ramp) take priority over pitched
    ramps when ``point`` lies inside a walkable flat box within the 1 mm top
    band, touches a flat top within ``_EPS``, or is at least as close (within
    ``_EPS``) to the flat top as to the nearest pitched ramp, so a probe
    spawned at a ramp-floor or ramp-landing junction (or inside an overlapping
    landing slab) lifts vertically rather than sinking into the flat surface.
    A point strictly above flat tops by more than ``_EPS`` and closer to a
    pitched ramp top face (on the upper half, ``rel[2] > 0.0``, checked with
    exact rationals near ``rel[2] == 0.0`` so thin-ramp undersides do not match)
    by more than ``_EPS`` lifts along the ramp normal. Non-walkable roles (wall,
    threshold, coaming, obstacle) and walkable flat boxes whose bottom lies
    above ``point`` are ignored. When multiple pitched ramps tie
    within ``_EPS`` of the nearest supporting face, selects the candidate normal
    (including +z) with greatest minimum signed clearance across all world
    geometry.
    """
    return _surface_pose_and_normal_at(point, geometry, radius)[1]


def probe_start(world: dict, extension: dict, start: str | None = None) -> list[float]:
    """Sphere centre at ``start`` (or ``spawn-centre``), lifted by the realization radius.

    Offsets straight up on flat floors, stepped ramps, and flat-to-ramp
    junctions, or along the outward top-face normal when the pose lies
    solely on a pitched ramp, projecting poses authored up to 1 mm below a
    supporting surface plane onto that face first so the probe starts tangent
    rather than penetrating it.
    """
    poses = [place for place in world["places"] if place["type"] == "pose"]
    if start is not None:
        centre = (
            next(
                (
                    place["position"]
                    for place in poses
                    if type(place["name"]) is str and place["name"] == start
                ),
                None,
            )
            if type(start) is str
            else None
        )
        if centre is None:
            raise ValueError(
                f"world {_safe_repr(world.get('id'))} has no pose place named "
                f"{_safe_repr(start)}."
            )
    else:
        centre = next(
            (
                place["position"]
                for place in poses
                if type(place["name"]) is str and place["name"] == "spawn-centre"
            ),
            poses[0]["position"] if poses else [0.0, 0.0, 0.0],
        )
    radius = float(extension["probe"]["radius"])
    snapped, normal = _surface_pose_and_normal_at(
        centre, world.get("geometry", []), radius
    )
    return [
        snapped[0] + radius * normal[0],
        snapped[1] + radius * normal[1],
        snapped[2] + radius * normal[2],
    ]


def observe(sdf: str, world: dict, extension: dict) -> dict:
    """Run the probe in Gazebo and return geometry, places, gravity and a reload.

    The return value is the raw readback. It is not a run-result document.
    """
    models = [geometry["name"] for geometry in world["geometry"]]
    markers = [marker for marker, _, _ in place_points(world)]
    step = extension["physics"]["max_step_size"]
    scenario = {
        "reset": {"speed": extension["probe"]["max_speed"], "seconds": 1.0},
        "markers": markers,
        "models": models,
        "dt": step,
    }
    driven = _worker(sdf, scenario)
    if (
        not isinstance(driven, dict)
        or not isinstance(driven.get("before"), dict)
        or not _finite_number(driven.get("moved_x"))
    ):
        raise RuntimeError(
            "Gazebo world worker returned invalid observe payload "
            "(category=world_worker_invalid_json)"
        )
    reloaded = _worker(sdf, {**scenario, "reset": {"speed": 0.0, "seconds": 0.0}})
    if not isinstance(reloaded, dict) or not isinstance(reloaded.get("before"), dict):
        raise RuntimeError(  # noqa: TRY004 -- preserve worker RuntimeError contract
            "Gazebo world worker returned invalid observe payload "
            "(category=world_worker_invalid_json)"
        )
    return {
        "before": driven["before"],
        "after": reloaded["before"],
        "moved_x": driven["moved_x"],
    }
