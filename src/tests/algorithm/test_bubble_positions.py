# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Detection attrs carry each bubble's centre in processed-sheet pixels."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from src.algorithm.template.detection.signals.bubbles import (
    BubblesThresholdSignalAdapter,
)
from src.core.run_log.events import read_run_events
from src.processors.constants import FieldDetectionType
from src.tests.typed_access import as_dict, as_list

if TYPE_CHECKING:
    from src.algorithm.template.detection.template_file_runner import (
        TemplateFileRunner,
    )


def _item(mean: float, x: float, y: float, size: tuple[int, int]) -> SimpleNamespace:
    reference = SimpleNamespace(
        field_label="q1",
        name=f"q1_{x}",
        bubble_value="A",
        bubble_dimensions=size,
        get_shifted_position=lambda: [x, y],
    )
    return SimpleNamespace(mean_value=mean, item_reference=reference)


def test_detection_items_report_read_rectangle_centre() -> None:
    detection = SimpleNamespace(
        field=SimpleNamespace(field_label="q1"),
        field_bubble_means=[
            _item(200.0, 100, 40, (30, 20)),
            _item(60.0, 140, 40, (30, 20)),
        ],
    )

    attrs = as_dict(BubblesThresholdSignalAdapter().get_detection_attrs(detection))

    centres = [
        (row["center_x_px"], row["center_y_px"])
        for row in as_list(attrs["bubble_items"])
    ]
    assert centres == [(115.0, 50.0), (155.0, 50.0)]
    assert {
        (row["bubble_width_px"], row["bubble_height_px"])
        for row in as_list(attrs["bubble_items"])
    } == {(30.0, 20.0)}


def test_items_without_geometry_omit_centre() -> None:
    bare = SimpleNamespace(mean_value=90.0, item_reference=None)
    detection = SimpleNamespace(field=None, field_bubble_means=[bare])

    attrs = as_dict(BubblesThresholdSignalAdapter().get_detection_attrs(detection))
    (row,) = as_list(attrs["bubble_items"])

    assert "center_x_px" not in row


def test_reduce_attrs_report_sheet_dimensions() -> None:
    bubbles_runner = SimpleNamespace(
        get_file_level_interpretation_aggregates=dict,
        get_file_level_detection_aggregates=dict,
    )
    runner = SimpleNamespace(
        template=SimpleNamespace(template_dimensions=[1189, 1682]),
        field_detection_type_file_runners={
            FieldDetectionType.BUBBLES_THRESHOLD: bubbles_runner
        },
    )

    attrs = BubblesThresholdSignalAdapter().reduce_attrs(
        cast("TemplateFileRunner", runner)
    )

    assert attrs["sheet_dimensions_px"] == [1189, 1682]


FACTORY_TRACES = sorted(
    (Path(__file__).resolve().parents[3] / "docs/v2/samples/factory").glob(
        "*.ndjson.gz"
    )
)
DETECTION = "omr.file.detection.bubbles_threshold"
REDUCE = "omr.file.interpretation.bubbles_threshold.threshold_calculation"


@pytest.mark.parametrize(
    "trace", FACTORY_TRACES, ids=lambda path: path.name.split(".")[0]
)
def test_exported_bubbles_lie_inside_their_sheet(trace: Path) -> None:
    events = read_run_events(trace)
    dimensions = {
        event["sheet_id"]: event["attrs"]["sheet_dimensions_px"]
        for event in events
        if event.get("kind") == REDUCE and event.get("status") == "finished"
    }
    rows = [
        (event["sheet_id"], row)
        for event in events
        if event.get("kind") == DETECTION and event.get("status") == "finished"
        for row in event["attrs"].get("bubble_items", [])
    ]
    assert rows
    for sheet_id, row in rows:
        width, height = dimensions[sheet_id]
        assert 0 <= row["center_x_px"] <= width
        assert 0 <= row["center_y_px"] <= height
        assert row["bubble_width_px"] > 0
        assert row["bubble_height_px"] > 0
