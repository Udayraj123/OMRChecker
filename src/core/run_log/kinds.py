# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Hierarchical L0 event kind names.

Convention: every child kind is a dotted extension of its parent kind, so the
tree is readable from the name alone (``omr.file.detection.bubbles_threshold``
is under ``omr.file.detection``).
"""

from __future__ import annotations

from typing import Final

# Directory
KIND_DIRECTORY_PROCESS: Final = "omr.directory.process"
KIND_DIRECTORY_SETUP: Final = "omr.directory.setup"
KIND_DIRECTORY_LOAD_TEMPLATE: Final = "omr.directory.setup.load_template"
KIND_DIRECTORY_LOAD_CONFIG: Final = "omr.directory.setup.load_config"
KIND_DIRECTORY_LOAD_EVALUATION_CONFIG: Final = (
    "omr.directory.setup.load_evaluation_config"
)

# File envelope
KIND_FILE_PROCESS: Final = "omr.file.process"
KIND_FILE_READ_IMAGE: Final = "omr.file.read_image"
KIND_FILE_PREPROCESSING: Final = "omr.file.preprocessing"
KIND_FILE_TEMPLATE_ALIGNMENT: Final = "omr.file.template_alignment"
KIND_FILE_ROUTED: Final = "omr.file.process.routed"
# Coarse plant bay for factory3d (decision 24); attrs.bay is a topology node id.
KIND_FILE_LOCATED: Final = "omr.file.process.located"

# Detection / interpretation / evaluation / output
KIND_FILE_DETECTION: Final = "omr.file.detection"
KIND_FILE_INTERPRETATION: Final = "omr.file.interpretation"
KIND_FILE_THRESHOLD_CALCULATION: Final = (
    "omr.file.interpretation.bubbles_threshold.threshold_calculation"
)
KIND_FILE_EVALUATION: Final = "omr.file.evaluation"
KIND_FILE_EVALUATION_ANSWER_MATCHING: Final = "omr.file.evaluation.answer_matching"
KIND_FILE_EVALUATION_SCORE_CALCULATION: Final = "omr.file.evaluation.score_calculation"
KIND_FILE_EVALUATION_QUESTION_SCORED: Final = "omr.file.evaluation.question_scored"
KIND_FILE_EVALUATION_EXPLANATION: Final = "omr.file.evaluation.explanation_generation"
KIND_FILE_OUTPUT_GENERATION: Final = "omr.file.output_generation"
KIND_FILE_OUTPUT_DRAW: Final = "omr.file.output_generation.draw_interpretation"
KIND_FILE_OUTPUT_SAVE_MARKED: Final = "omr.file.output_generation.save_marked_image"
KIND_FILE_OUTPUT_SAVE_RESULTS: Final = "omr.file.output_generation.save_results"

STATUS_STARTED: Final = "started"
STATUS_FINISHED: Final = "finished"


def preprocessor_kind(name: str) -> str:
    """``CropOnMarkers`` → ``omr.file.preprocessor.crop_on_markers``."""
    snake = _to_snake(name)
    return f"omr.file.preprocessor.{snake}"


def preprocessor_step_kind(preprocessor_name: str, step: str) -> str:
    return f"{preprocessor_kind(preprocessor_name)}.{step}"


def detection_kind(field_detection_type: str) -> str:
    return f"omr.file.detection.{_detection_suffix(field_detection_type)}"


def interpretation_kind(field_detection_type: str) -> str:
    return f"omr.file.interpretation.{_detection_suffix(field_detection_type)}"


def _detection_suffix(field_detection_type: str) -> str:
    lowered = field_detection_type.lower()
    if lowered == "barcode_qr":
        return "barcode"
    return lowered


def _to_snake(name: str) -> str:
    chars: list[str] = []
    for index, char in enumerate(name):
        if char.isupper() and index > 0:
            chars.append("_")
        chars.append(char.lower())
    return "".join(chars)
