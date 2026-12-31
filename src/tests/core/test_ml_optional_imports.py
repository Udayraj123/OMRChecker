# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Optional ML stays unloaded on the classical (flags-off) sheet path."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.core.process_sheet import process_sheet

ALIGNMENT_SAMPLE = Path("samples/experimental/2-template-shifts/alignment")
MOBILE_SAMPLE = Path("samples/1-mobile-camera")

ML_MODULES_THAT_MUST_STAY_OUT = (
    "src.ml.pipeline_corrector",
    "src.ml.geometry_corrector",
    "src.ml.block_shift_model",
    "src.ml.block_shift_training",
    "src.ml.distortion",
    "src.ml.sample_sheets",
)


def _purge_src_ml_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    # Never delete torch from sys.modules: it cannot re-init in-process.
    # monkeypatch restores the originals so later tests keep one module object.
    for name in list(sys.modules):
        if name.startswith("src.ml"):
            monkeypatch.delitem(sys.modules, name)


@pytest.mark.skipif(
    not (ALIGNMENT_SAMPLE / "omr-1.png").is_file(),
    reason="alignment sample missing",
)
def test_classical_alignment_sheet_does_not_import_optional_ml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _purge_src_ml_modules(monkeypatch)
    torch_already_loaded = "torch" in sys.modules

    process_sheet(
        image=ALIGNMENT_SAMPLE / "omr-1.png",
        template_json=ALIGNMENT_SAMPLE / "template.json",
        config_json=ALIGNMENT_SAMPLE / "config.json",
        output_dir=tmp_path / "out",
    )

    loaded = [name for name in ML_MODULES_THAT_MUST_STAY_OUT if name in sys.modules]
    assert loaded == [], f"classical path imported optional ML: {loaded}"
    if not torch_already_loaded:
        assert "torch" not in sys.modules


@pytest.mark.skipif(
    not (MOBILE_SAMPLE / "MobileCamera" / "sheet1.jpg").is_file(),
    reason="mobile sample missing",
)
def test_classical_mobile_sheet_does_not_import_optional_ml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _purge_src_ml_modules(monkeypatch)
    torch_already_loaded = "torch" in sys.modules

    process_sheet(
        image=MOBILE_SAMPLE / "MobileCamera" / "sheet1.jpg",
        template_json=MOBILE_SAMPLE / "template.json",
        config_json=MOBILE_SAMPLE / "config.json",
        output_dir=tmp_path / "out",
    )

    loaded = [name for name in ML_MODULES_THAT_MUST_STAY_OUT if name in sys.modules]
    assert loaded == [], f"classical path imported optional ML: {loaded}"
    if not torch_already_loaded:
        assert "torch" not in sys.modules
