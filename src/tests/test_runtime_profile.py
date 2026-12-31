# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from dotmap import DotMap

from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.exceptions import InputConfigurationError

if TYPE_CHECKING:
    from pathlib import Path
from src.utils.image import ImageUtils
from src.utils.runtime_profile import (
    RuntimeCapabilities,
    RuntimeKind,
    capabilities_for,
    get_runtime_capabilities,
    require_capability,
    use_runtime_capabilities,
)


def test_pyodide_profile_refuses_out_of_scope_features() -> None:
    caps = capabilities_for(RuntimeKind.PYODIDE)
    assert caps.supports_pdf is False
    assert caps.supports_barcode is False
    assert caps.supports_ocr is False
    assert caps.supports_gui_windows is False
    assert caps.supports_parallel_workers is False
    assert caps.supports_share_gif is False
    assert caps.supports_set_layout_roi is False
    assert caps.supports_metrics_listener is False
    assert caps.supports_feature_based_alignment is True
    assert caps.supports_sift_alignment is True


def test_native_profile_enables_gui_and_pdf() -> None:
    caps = capabilities_for(RuntimeKind.NATIVE)
    assert caps.supports_pdf is True
    assert caps.supports_gui_windows is True
    assert caps.supports_set_layout_roi is True


def test_require_capability_raises_with_feature_name() -> None:
    with (
        use_runtime_capabilities(capabilities_for(RuntimeKind.PYODIDE)),
        pytest.raises(InputConfigurationError, match="PDF input"),
    ):
        require_capability("supports_pdf", feature="PDF input")


def test_use_runtime_capabilities_restores_previous() -> None:
    before = get_runtime_capabilities()
    with use_runtime_capabilities(capabilities_for(RuntimeKind.PYODIDE)):
        assert get_runtime_capabilities().kind is RuntimeKind.PYODIDE
    assert get_runtime_capabilities() is before or (
        get_runtime_capabilities().kind == before.kind
    )


def test_prepare_sheet_images_refuses_pdf_under_pyodide(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "sheet.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    tuning = DotMap(CONFIG_DEFAULTS.toDict(), _dynamic=False)
    with (
        use_runtime_capabilities(capabilities_for(RuntimeKind.PYODIDE)),
        pytest.raises(InputConfigurationError, match="PDF input"),
    ):
        ImageUtils.prepare_sheet_images(pdf_path, tuning, tmp_path / "render")


def test_override_can_enable_gui_on_pyodide_kind() -> None:
    custom = RuntimeCapabilities(
        kind=RuntimeKind.PYODIDE,
        supports_pdf=False,
        supports_barcode=False,
        supports_ocr=False,
        supports_sift_alignment=True,
        supports_feature_based_alignment=True,
        supports_gui_windows=True,
        supports_parallel_workers=False,
        supports_share_gif=False,
        supports_set_layout_roi=False,
        supports_metrics_listener=False,
    )
    with use_runtime_capabilities(custom):
        assert get_runtime_capabilities().supports_gui_windows is True


def test_container_profile_keeps_set_layout_for_mocked_gui() -> None:
    caps = capabilities_for(RuntimeKind.CONTAINER)
    assert caps.supports_set_layout_roi is True
    assert caps.supports_gui_windows is False
