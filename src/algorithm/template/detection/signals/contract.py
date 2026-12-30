# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Per-field-detection-type adapters for factory / replay signal attrs.

Emit side only: cheap summaries on field / reduce spans. Visualization strategies
in ``src.visualizers.bay_activity`` consume these attrs; they do not invent values.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from src.algorithm.template.detection.template_file_runner import TemplateFileRunner


class FieldTypeSignalAdapter(Protocol):
    """One field detection type's contribution to run-event attrs (OCP extension point)."""

    field_detection_type: str

    def get_detection_attrs(self, detection: object) -> dict[str, object]:
        """Attrs for a finished detection / produce field point."""
        ...

    def reduce_attrs(
        self, template_file_runner: TemplateFileRunner
    ) -> dict[str, object]:
        """Attrs for the file-level reduce / threshold span (empty when unused)."""
        ...


_ADAPTERS: dict[str, FieldTypeSignalAdapter] = {}


def register_signal_adapter(adapter: FieldTypeSignalAdapter) -> FieldTypeSignalAdapter:
    """Register (or replace) the adapter for ``adapter.field_detection_type``."""
    _ADAPTERS[adapter.field_detection_type] = adapter
    return adapter


def signal_adapter_for(field_detection_type: str) -> FieldTypeSignalAdapter | None:
    return _ADAPTERS.get(field_detection_type)


def detection_signal_attrs(
    field_detection_type: str, detection: object
) -> dict[str, object]:
    adapter = signal_adapter_for(field_detection_type)
    if adapter is None:
        return {}
    return adapter.get_detection_attrs(detection)


def reduce_signal_attrs(
    field_detection_type: str, template_file_runner: TemplateFileRunner
) -> dict[str, object]:
    adapter = signal_adapter_for(field_detection_type)
    if adapter is None:
        return {}
    return adapter.reduce_attrs(template_file_runner)


def interpretation_signal_attrs(
    field_detection_type: str, interpretation: object
) -> dict[str, object]:
    adapter = signal_adapter_for(field_detection_type)
    if adapter is None:
        return {}
    method = getattr(adapter, "get_interpretation_attrs", None)
    if not callable(method):
        return {}
    attrs = method(interpretation)
    return attrs if isinstance(attrs, dict) else {}
