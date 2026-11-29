# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.algorithm.template.detection.template_file_runner import TemplateFileRunner
from src.processors.constants import FIELD_DETECTION_TYPES_IN_ORDER

if TYPE_CHECKING:
    from src.algorithm.template.template import Template

# Per-sheet CPU seconds, calibrated on the bundled samples (rough, ±3x).
SECONDS_PER_SHEET_READ = 0.01
TEMPLATE_ALIGNMENT_SECONDS = 0.9
DEFAULT_PREPROCESSOR_SECONDS = 0.05
PREPROCESSOR_SECONDS_BY_NAME = {
    "AutoRotate": 0.3,
    "Contrast": 0.005,
    "CropOnMarkers": 0.06,
    "CropPage": 0.02,
    "FeatureBasedAlignment": 0.03,
    "GaussianBlur": 0.005,
    "Levels": 0.005,
    "MedianBlur": 0.005,
}


@dataclass(frozen=True)
class FieldTypeEstimate:
    field_detection_type: str
    field_count: int
    compute_device: str
    missing_modules: tuple[str, ...]
    warmup_seconds: float
    seconds_per_sheet: float


@dataclass(frozen=True)
class RunEstimate:
    sheet_count: int
    seconds_per_sheet: float
    warmup_seconds: float
    field_type_estimates: tuple[FieldTypeEstimate, ...]

    @property
    def total_seconds(self) -> float:
        return self.warmup_seconds + self.sheet_count * self.seconds_per_sheet

    @property
    def missing_modules(self) -> tuple[str, ...]:
        return tuple(
            module_name
            for field_type_estimate in self.field_type_estimates
            for module_name in field_type_estimate.missing_modules
        )


def estimate_field_type(
    template: Template, field_detection_type: str
) -> FieldTypeEstimate:
    run_estimate_class = TemplateFileRunner.field_detection_type_to_run_estimate[
        field_detection_type
    ]
    field_type_run_estimate = run_estimate_class()
    fields = [
        field
        for field in template.all_fields
        if field.field_detection_type == field_detection_type
    ]
    compute_device = field_type_run_estimate.get_compute_device()
    return FieldTypeEstimate(
        field_detection_type=field_detection_type,
        field_count=len(fields),
        compute_device=compute_device,
        missing_modules=tuple(field_type_run_estimate.find_missing_modules()),
        warmup_seconds=field_type_run_estimate.estimate_warmup_seconds(compute_device),
        seconds_per_sheet=sum(
            field_type_run_estimate.estimate_field_seconds(field, compute_device)
            for field in fields
        ),
    )


def estimate_sheet_overhead_seconds(template: Template) -> float:
    preprocessor_seconds = sum(
        PREPROCESSOR_SECONDS_BY_NAME.get(name, DEFAULT_PREPROCESSOR_SECONDS)
        for name in template.get_pre_processor_names()
    )
    alignment_seconds = (
        TEMPLATE_ALIGNMENT_SECONDS
        if template.alignment["reference_image_path"] is not None
        else 0.0
    )
    return SECONDS_PER_SHEET_READ + preprocessor_seconds + alignment_seconds


def estimate_run(template: Template, sheet_count: int) -> RunEstimate:
    field_type_estimates = tuple(
        estimate_field_type(template, field_detection_type)
        for field_detection_type in FIELD_DETECTION_TYPES_IN_ORDER
        if field_detection_type in template.all_field_detection_types
    )
    return RunEstimate(
        sheet_count=sheet_count,
        seconds_per_sheet=estimate_sheet_overhead_seconds(template)
        + sum(estimate.seconds_per_sheet for estimate in field_type_estimates),
        warmup_seconds=sum(
            estimate.warmup_seconds for estimate in field_type_estimates
        ),
        field_type_estimates=field_type_estimates,
    )
