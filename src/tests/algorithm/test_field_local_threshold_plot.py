# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Per-field mean + local_threshold plot at show_image_level ALL (6)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

from src.algorithm.template.detection.bubbles_threshold import global_threshold_plot
from src.algorithm.template.detection.bubbles_threshold.objects import (
    BubblesFieldInterpretation,
)
from src.algorithm.template.detection.signals.bubbles import (
    BubblesThresholdSignalAdapter,
)
from src.utils.debug_images import DebugLevel


def _mean_item(name: str, mean: float) -> SimpleNamespace:
    return SimpleNamespace(
        mean_value=mean,
        item_reference=SimpleNamespace(
            name=name, bubble_value=name, plot_bin_name="q1"
        ),
    )


def test_plot_field_local_threshold_draws_local_line() -> None:
    items = [_mean_item("A", 80.0), _mean_item("B", 200.0)]
    recorded: dict[str, list[tuple[float, object]]] = {"lines": []}

    def fake_axhline(value: float, **kwargs: object) -> SimpleNamespace:
        recorded["lines"].append((float(value), kwargs.get("color")))
        return SimpleNamespace(set_label=lambda _label: None)

    capabilities = SimpleNamespace(supports_gui_windows=True)
    fake_ax = SimpleNamespace(
        bar=lambda *a, **k: SimpleNamespace(),  # noqa: ARG005
        bar_label=lambda *a, **k: None,  # noqa: ARG005
        set_title=lambda *_a: None,
        axhline=fake_axhline,
        legend=lambda: None,
        set_ylabel=lambda *_a: None,
        set_xlabel=lambda *_a: None,
    )
    with (
        patch.object(
            global_threshold_plot,
            "get_runtime_capabilities",
            return_value=capabilities,
        ),
        patch.object(
            global_threshold_plot.plt,
            "subplots",
            return_value=(None, fake_ax),
        ),
        patch.object(global_threshold_plot.plt, "ylim"),
        patch.object(global_threshold_plot.plt, "title"),
        patch.object(global_threshold_plot.plt, "show") as show,
    ):
        global_threshold_plot.plot_field_local_threshold(
            items, "Field means · q1", 140.0, 150.0
        )
    assert show.called
    colors = {color for _value, color in recorded["lines"]}
    assert "green" in colors
    assert "gray" in colors


def test_interpretation_skips_plot_below_level_all() -> None:
    field = SimpleNamespace(field_label="q1", empty_value="")
    detection_aggs = {
        "field_label_wise_aggregates": {
            "q1": {
                "field_bubble_means": [_mean_item("A", 90.0), _mean_item("B", 190.0)],
                "field_bubble_means_std": SimpleNamespace(mean_value=1.0),
            }
        }
    }
    interpret_aggs = {
        "file_level_fallback_threshold": 150.0,
        "outlier_deviation_threshold_for_file": 10.0,
        "global_max_jump": 20.0,
    }
    tuning = SimpleNamespace(
        outputs=SimpleNamespace(show_image_level=DebugLevel.INTERMEDIATES),
        thresholding=SimpleNamespace(
            MIN_JUMP=30.0,
            MIN_GAP_TWO_BUBBLES=10.0,
            MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK=20.0,
        ),
    )
    with patch(
        "src.algorithm.template.detection.bubbles_threshold.objects.plot_field_local_threshold"
    ) as plot:
        BubblesFieldInterpretation(
            tuning, cast("Any", field), detection_aggs, interpret_aggs
        )
    plot.assert_not_called()


def test_interpretation_plots_at_level_all() -> None:
    field = SimpleNamespace(field_label="q1", empty_value="")
    detection_aggs = {
        "field_label_wise_aggregates": {
            "q1": {
                "field_bubble_means": [_mean_item("A", 90.0), _mean_item("B", 190.0)],
                "field_bubble_means_std": SimpleNamespace(mean_value=1.0),
            }
        }
    }
    interpret_aggs = {
        "file_level_fallback_threshold": 150.0,
        "outlier_deviation_threshold_for_file": 10.0,
        "global_max_jump": 20.0,
    }
    tuning = SimpleNamespace(
        outputs=SimpleNamespace(show_image_level=DebugLevel.ALL),
        thresholding=SimpleNamespace(
            MIN_JUMP=30.0,
            MIN_GAP_TWO_BUBBLES=10.0,
            MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK=20.0,
        ),
    )
    with patch(
        "src.algorithm.template.detection.bubbles_threshold.objects.plot_field_local_threshold"
    ) as plot:
        BubblesFieldInterpretation(
            tuning, cast("Any", field), detection_aggs, interpret_aggs
        )
    plot.assert_called_once()
    args = plot.call_args.args
    assert "q1" in args[1]
    assert isinstance(args[2], float)


def test_interpretation_signal_attrs_emit_local_threshold() -> None:
    interpretation = SimpleNamespace(
        local_threshold_for_field=142.5,
        file_level_fallback_threshold=150.0,
    )
    attrs = BubblesThresholdSignalAdapter().get_interpretation_attrs(interpretation)
    assert attrs["local_threshold_for_field"] == 142.5
    assert attrs["file_level_fallback_threshold"] == 150.0
