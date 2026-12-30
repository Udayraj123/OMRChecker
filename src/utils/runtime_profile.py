# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Runtime capability profile: native, container, or Pyodide.

Call sites refuse features the current profile does not support instead of
import-time stubs. Tests may override the profile with
``use_runtime_capabilities``.
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from src.utils.env import env
from src.utils.exceptions import InputConfigurationError

if TYPE_CHECKING:
    from collections.abc import Iterator


class RuntimeKind(StrEnum):
    NATIVE = "native"
    CONTAINER = "container"
    PYODIDE = "pyodide"


@dataclass(frozen=True)
class RuntimeCapabilities:
    kind: RuntimeKind
    supports_pdf: bool
    supports_barcode: bool
    supports_ocr: bool
    supports_sift_alignment: bool
    supports_feature_based_alignment: bool
    supports_gui_windows: bool
    supports_parallel_workers: bool
    supports_share_gif: bool
    supports_set_layout_roi: bool
    supports_metrics_listener: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "supports_pdf": self.supports_pdf,
            "supports_barcode": self.supports_barcode,
            "supports_ocr": self.supports_ocr,
            "supports_sift_alignment": self.supports_sift_alignment,
            "supports_feature_based_alignment": self.supports_feature_based_alignment,
            "supports_gui_windows": self.supports_gui_windows,
            "supports_parallel_workers": self.supports_parallel_workers,
            "supports_share_gif": self.supports_share_gif,
            "supports_set_layout_roi": self.supports_set_layout_roi,
            "supports_metrics_listener": self.supports_metrics_listener,
        }


def capabilities_for(kind: RuntimeKind) -> RuntimeCapabilities:
    if kind is RuntimeKind.PYODIDE:
        return RuntimeCapabilities(
            kind=kind,
            supports_pdf=False,
            supports_barcode=False,
            supports_ocr=False,
            supports_sift_alignment=True,
            supports_feature_based_alignment=True,
            supports_gui_windows=False,
            supports_parallel_workers=False,
            supports_share_gif=False,
            supports_set_layout_roi=False,
            supports_metrics_listener=False,
        )
    if kind is RuntimeKind.CONTAINER:
        return RuntimeCapabilities(
            kind=kind,
            supports_pdf=True,
            supports_barcode=True,
            supports_ocr=True,
            supports_sift_alignment=True,
            supports_feature_based_alignment=True,
            supports_gui_windows=False,
            supports_parallel_workers=True,
            supports_share_gif=True,
            # Tests / CI mock the ROI GUI; only Pyodide refuses setLayout.
            supports_set_layout_roi=True,
            supports_metrics_listener=True,
        )
    return RuntimeCapabilities(
        kind=RuntimeKind.NATIVE,
        supports_pdf=True,
        supports_barcode=True,
        supports_ocr=True,
        supports_sift_alignment=True,
        supports_feature_based_alignment=True,
        supports_gui_windows=True,
        supports_parallel_workers=True,
        supports_share_gif=True,
        supports_set_layout_roi=True,
        supports_metrics_listener=True,
    )


def detect_runtime_kind() -> RuntimeKind:
    """Resolve kind from OMR_CHECKER_RUNTIME, then platform / container env."""
    explicit = os.environ.get("OMR_CHECKER_RUNTIME", "").strip().lower()
    if explicit:
        try:
            return RuntimeKind(explicit)
        except ValueError as error:
            allowed = ", ".join(kind.value for kind in RuntimeKind)
            msg = f"OMR_CHECKER_RUNTIME must be one of: {allowed} (got {explicit!r})"
            raise InputConfigurationError(msg) from error

    if sys.platform == "emscripten" or "pyodide" in sys.modules:
        return RuntimeKind.PYODIDE

    if env.OMR_CHECKER_CONTAINER:
        return RuntimeKind.CONTAINER
    return RuntimeKind.NATIVE


_override: RuntimeCapabilities | None = None


def get_runtime_capabilities() -> RuntimeCapabilities:
    if _override is not None:
        return _override
    return capabilities_for(detect_runtime_kind())


def set_runtime_capabilities_override(
    capabilities: RuntimeCapabilities | None,
) -> None:
    """Test / host hook. Pass None to restore auto-detection."""
    global _override  # noqa: PLW0603
    _override = capabilities


@contextmanager
def use_runtime_capabilities(
    capabilities: RuntimeCapabilities,
) -> Iterator[RuntimeCapabilities]:
    previous = _override
    set_runtime_capabilities_override(capabilities)
    try:
        yield capabilities
    finally:
        set_runtime_capabilities_override(previous)


def require_capability(flag_name: str, *, feature: str) -> None:
    """Raise InputConfigurationError when a boolean capability flag is false."""
    capabilities = get_runtime_capabilities()
    if not hasattr(capabilities, flag_name):
        msg = f"Unknown runtime capability flag: {flag_name}"
        raise InputConfigurationError(msg)
    if getattr(capabilities, flag_name):
        return
    kind = capabilities.kind.value
    msg = (
        f"{feature} is not supported in the {kind} runtime "
        f"(capability {flag_name}=false)"
    )
    raise InputConfigurationError(msg)
