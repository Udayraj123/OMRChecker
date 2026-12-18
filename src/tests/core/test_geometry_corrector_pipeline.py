# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Geometry corrector production hook: off by default; nudge scan boxes when enabled."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from dotmap import DotMap

import src.ml.pipeline_corrector as pipeline_corrector_module
from src.core.process_sheet import process_sheet
from src.ml.geometry_corrector import (
    CorrectorTrainingSettings,
    build_training_base,
    save_model_weights,
    train_corner_drift_model,
)
from src.ml.pipeline_corrector import apply_geometry_corrector_if_enabled
from src.ml.sample_sheets import draw_scan_box_mask, load_aligned_sheets
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.exceptions import InputConfigurationError
from src.utils.parsing import open_config_with_defaults
from src.utils.sheet_context import SheetContext

pytest.importorskip("torch")

SAMPLE_DIR = Path("samples/1-mobile-camera")
SAMPLE_IMAGE = SAMPLE_DIR / "MobileCamera" / "sheet1.jpg"
SAMPLE_TEMPLATE = SAMPLE_DIR / "template.json"
SAMPLE_CONFIG = SAMPLE_DIR / "config.json"
TINY_INPUT_SIZE = 64


def test_geometry_corrector_defaults_disabled() -> None:
    assert CONFIG_DEFAULTS.extensions.training.geometry_corrector.enabled is False
    assert CONFIG_DEFAULTS.extensions.training.geometry_corrector.weights == ""
    assert CONFIG_DEFAULTS.extensions.training.geometry_corrector.refinement_steps == 1


def test_config_schema_accepts_geometry_corrector_flag(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "extensions": {
                    "training": {
                        "geometry_corrector": {
                            "enabled": True,
                            "weights": "model.pt",
                            "refinement_steps": 2,
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    loaded = open_config_with_defaults(
        config_path, {"outputMode": "default", "debug": False}
    )

    assert loaded.extensions.training.geometry_corrector.enabled is True
    assert loaded.extensions.training.geometry_corrector.weights == "model.pt"
    assert loaded.extensions.training.geometry_corrector.refinement_steps == 2


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_enabling_geometry_corrector_without_weights_raises(tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    sample_config = json.loads(SAMPLE_CONFIG.read_text(encoding="utf-8"))
    sample_config["extensions"] = {
        "training": {"geometry_corrector": {"enabled": True, "weights": ""}}
    }
    config_path.write_text(json.dumps(sample_config), encoding="utf-8")

    with pytest.raises(InputConfigurationError, match=r"geometry_corrector\.weights"):
        process_sheet(
            image=SAMPLE_IMAGE,
            template_json=SAMPLE_TEMPLATE,
            config_json=config_path,
            output_dir=tmp_path / "out",
        )


@pytest.fixture(scope="module")
def tiny_corrector_weights(tmp_path_factory) -> Path:
    sheets = load_aligned_sheets(SAMPLE_DIR)
    assert sheets
    sheet = sheets[0]
    settings = CorrectorTrainingSettings(
        steps=2, batch_size=2, input_size=TINY_INPUT_SIZE, seed=0
    )
    mask = draw_scan_box_mask(sheet.file_template, (TINY_INPUT_SIZE, TINY_INPUT_SIZE))
    base = build_training_base(sheet.gray_image, mask, TINY_INPUT_SIZE)
    model, _history = train_corner_drift_model([base], settings)
    weights_path = tmp_path_factory.mktemp("weights") / "model.pt"
    save_model_weights(model, weights_path, {"input_size": TINY_INPUT_SIZE})
    return weights_path


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_process_sheet_with_geometry_corrector_enabled(
    tmp_path: Path, tiny_corrector_weights: Path, mocker
) -> None:
    config_path = tmp_path / "config.json"
    sample_config = json.loads(SAMPLE_CONFIG.read_text(encoding="utf-8"))
    sample_config["extensions"] = {
        "training": {
            "geometry_corrector": {
                "enabled": True,
                "weights": str(tiny_corrector_weights),
                "refinement_steps": 1,
            }
        }
    }
    config_path.write_text(json.dumps(sample_config), encoding="utf-8")
    apply_spy = mocker.spy(
        pipeline_corrector_module, "apply_geometry_corrector_if_enabled"
    )

    result = process_sheet(
        image=SAMPLE_IMAGE,
        template_json=SAMPLE_TEMPLATE,
        config_json=config_path,
        output_dir=tmp_path / "out",
    )

    assert result.error_code is None
    assert result.response["Roll"] == "E503110026"
    assert apply_spy.call_count == 1
    enabled = apply_spy.call_args.args[
        0
    ].tuning_config.extensions.training.geometry_corrector.enabled
    assert enabled is True


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_enabled_corrector_nudges_scan_boxes_from_predicted_offsets(
    tiny_corrector_weights: Path, mocker
) -> None:
    sheets = load_aligned_sheets(SAMPLE_DIR)
    sheet = sheets[0]
    template = sheet.file_template.get_copy_for_file(
        sheet.file_template.template_layout.get_copy_for_shifting(),
        SheetContext.create_for_file(
            sheet.image_path, sheet.file_template.tuning_config
        ),
    )
    forced_offsets = np.zeros((4, 2), dtype=np.float32)
    forced_offsets[:, 0] = 8.0
    mocker.patch(
        "src.ml.pipeline_corrector.predict_corner_offsets",
        return_value=forced_offsets,
    )
    tuning = deepcopy(CONFIG_DEFAULTS.toDict())
    tuning["extensions"] = {
        "training": {
            "geometry_corrector": {
                "enabled": True,
                "weights": str(tiny_corrector_weights),
                "refinement_steps": 1,
            }
        }
    }
    template.tuning_config = DotMap(tuning, _dynamic=False)
    scan_box = template.all_fields[0].scan_boxes[0]
    before = list(scan_box.shifts)

    apply_geometry_corrector_if_enabled(template, sheet.gray_image)

    assert list(scan_box.shifts) != before


@pytest.mark.skipif(not SAMPLE_IMAGE.is_file(), reason="sample image missing")
def test_geometry_corrector_disabled_matches_classical(
    tmp_path: Path, tiny_corrector_weights: Path
) -> None:
    classical = process_sheet(
        image=SAMPLE_IMAGE,
        template_json=SAMPLE_TEMPLATE,
        config_json=SAMPLE_CONFIG,
        output_dir=tmp_path / "classical",
    )
    config_path = tmp_path / "config.json"
    sample_config = json.loads(SAMPLE_CONFIG.read_text(encoding="utf-8"))
    sample_config["extensions"] = {
        "training": {
            "geometry_corrector": {
                "enabled": False,
                "weights": str(tiny_corrector_weights),
            }
        }
    }
    config_path.write_text(json.dumps(sample_config), encoding="utf-8")
    with_flag_off = process_sheet(
        image=SAMPLE_IMAGE,
        template_json=SAMPLE_TEMPLATE,
        config_json=config_path,
        output_dir=tmp_path / "flag-off",
    )

    assert with_flag_off.response == classical.response
