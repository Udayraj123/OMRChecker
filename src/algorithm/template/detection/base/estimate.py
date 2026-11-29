# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from src.algorithm.template.layout.field.base import Field


class FieldTypeRunEstimate(ABC):
    """Static cost model for one fieldDetectionType, evaluated before a run starts."""

    required_modules: ClassVar[tuple[str, ...]] = ()

    def find_missing_modules(self) -> list[str]:
        missing_modules = []
        for module_name in self.required_modules:
            try:
                importlib.import_module(module_name)
            except ImportError:
                missing_modules.append(module_name)
        return missing_modules

    def get_compute_device(self) -> str:
        return "cpu"

    def estimate_warmup_seconds(self, _compute_device: str) -> float:
        return 0.0

    @abstractmethod
    def estimate_field_seconds(self, field: Field, compute_device: str) -> float:
        raise NotImplementedError
