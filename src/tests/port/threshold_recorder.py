# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pytest plugin that records real calls to port-scope functions for the TS replay gate.

Functions come from ts/port_modules.json, so adding a module to the manifest also
records it. Inert unless OMR_TS_RECORD points at an output JSONL path. Each distinct
call (function, arguments in signature order, result) is written once, sorted.
"""

from __future__ import annotations

import importlib
import inspect
import json
import numbers
import os
import sys
from collections.abc import Mapping
from dataclasses import is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

RECORD_ENV_VAR = "OMR_TS_RECORD"
REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "ts" / "port_modules.json"

TS_REPLAY_CORE = REPO_ROOT / "ts" / "src" / "testing" / "replay_core.ts"
# Functions that take or return OpenCV images. Their recorded pixel lists were 95% of the
# recording and the TS replay skips them (replay_core.ts MAT_VALUED_FUNCTIONS); the sample gates
# cover them end to end. test_recorder_skips_exactly_the_ts_mat_valued_functions keeps the lists equal.
MAT_VALUED_FUNCTIONS = frozenset(
    {
        "prepare_scan_image",
        "normalize_scan",
        "erode_by_five",
        "normalize_marker",
        "prepare_marker",
        "crop_box",
        "best_marker_match",
        "resize_image",
        "normalize_image",
        "adjust_gamma",
        "copy_make_border_constant",
        "morph_line_zone",
        "pad_image_from_center",
        "rotate_image",
        "rotate_keep_shape",
        "find_canny_corners",
        "patch_corners_for_scanner",
        "overlay_image",
        "extract_contours_from_find_result",
    }
)

_calls: dict[str, dict[str, Any]] = {}


def _manifest_targets() -> dict[str, str]:
    """Maps each recorded function name to its Python module name (image-valued functions excluded)."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    targets: dict[str, str] = {}
    for entry in manifest["modules"]:
        module_name = entry["python"].removesuffix(".py").replace("/", ".")
        for function_name in entry["functions"]:
            if function_name not in MAT_VALUED_FUNCTIONS:
                targets[function_name] = module_name
    return targets


def _to_json_value(value: Any) -> Any:  # noqa: ANN401, PLR0911
    if hasattr(value, "tolist"):
        # NumPy arrays and scalars: record their Python equivalents, as the TS replay reads them.
        value = value.tolist()
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _to_json_value(item) for key, item in vars(value).items()}
    if isinstance(value, Mapping):
        return {str(key): _to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_value(item) for item in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    return value


def _wrap(name: str, original: Callable[..., Any]) -> Callable[..., Any]:
    signature = inspect.signature(original)

    def recorded(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        result = original(*args, **kwargs)
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        payload = {
            "function": name,
            "args": [_to_json_value(value) for value in bound.arguments.values()],
            "result": _to_json_value(result),
        }
        _calls[json.dumps(payload, sort_keys=True)] = payload
        return result

    return recorded


def _install_wrappers() -> None:
    """Replaces every loaded module attribute that is a recorded function."""
    for function_name, module_name in _manifest_targets().items():
        original = getattr(importlib.import_module(module_name), function_name)
        wrapped = _wrap(function_name, original)
        for loaded in list(sys.modules.values()):
            if not getattr(loaded, "__name__", "").startswith("src."):
                continue
            for attribute, value in list(vars(loaded).items()):
                if value is original:
                    setattr(loaded, attribute, wrapped)


def pytest_configure(config: Any) -> None:  # noqa: ANN401, ARG001
    if os.environ.get(RECORD_ENV_VAR):
        _install_wrappers()


def pytest_sessionfinish(session: Any, exitstatus: int) -> None:  # noqa: ANN401, ARG001
    output = os.environ.get(RECORD_ENV_VAR)
    if not output:
        return
    lines = sorted(_calls)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
