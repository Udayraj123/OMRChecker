# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Oracle for the threshold chart config in ts/src/app/threshold_chart.ts.

The real plot_global_threshold runs with GUI windows enabled on the Agg backend, so nothing is shown.
The recorded values are the ones matplotlib holds after the call: bar order and heights, bar labels,
the y-limits, the legend order and the threshold lines. Bar colours are random in Python, so they
are not recorded.
"""

from __future__ import annotations

import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import matplotlib as mpl

mpl.use("Agg")

from typing import TYPE_CHECKING

from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

from src.algorithm.template.detection.bubbles_threshold import (
    global_threshold_plot,
    objects,
)
from src.utils.debug_images import DebugLevel

if TYPE_CHECKING:
    from src.algorithm.template.detection.bubbles_threshold.thresholds import (
        GlobalThreshold,
    )

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "ts"
    / "fixtures"
    / "threshold_plot_cases.json"
)


def _item(name: str, bin_name: str, mean: float) -> SimpleNamespace:
    return SimpleNamespace(
        mean_value=mean,
        item_reference=SimpleNamespace(name=name, plot_bin_name=bin_name),
    )


CASES = [
    {
        "title": "Q1 bubbles",
        "threshold": 120.0,
        "debugThreshold": 100.0,
        "items": [
            ("A", "Q1", 201.0),
            ("B", "Q1", 60.0),
            ("C", "Q2", 150.0),
            ("D", "Q2", 90.0),
        ],
    },
    {
        "title": "natural order",
        "threshold": 130.5,
        "debugThreshold": 128.0,
        "items": [
            ("Q10_A", "Q10", 170.0),
            ("Q2_B", "Q2", 40.0),
            ("Q1_C", "Q1", 99.0),
            ("Q2_D", "Q2", 180.0),
            ("Q10_E", "Q10", 75.0),
        ],
    },
]


def _record(case: dict[str, object]) -> dict[str, object]:
    items_spec = case["items"]
    assert isinstance(items_spec, list)
    items = [_item(name, bin_name, mean) for name, bin_name, mean in items_spec]
    capabilities = SimpleNamespace(supports_gui_windows=True)
    with patch.object(
        global_threshold_plot, "get_runtime_capabilities", return_value=capabilities
    ):
        global_threshold_plot.plot_global_threshold(
            items,
            str(case["title"]),
            float(case["threshold"]),  # type: ignore[arg-type]
            float(case["debugThreshold"]),  # type: ignore[arg-type]
        )
    ax = plt.gca()
    bars = [patch.get_height() for patch in ax.patches if isinstance(patch, Rectangle)]
    bar_labels = [text.get_text() for text in ax.texts]
    legend = ax.get_legend()
    legend_labels = [text.get_text() for text in legend.get_texts()] if legend else []
    lines = [
        {"label": line.get_label(), "y": float(line.get_ydata()[0])}  # type: ignore[index]
        for line in ax.get_lines()
    ]
    low, high = ax.get_ylim()
    record = {
        "title": ax.get_title(),
        "bars": bars,
        "barLabels": bar_labels,
        "ylim": [float(low), float(high)],
        "legendLabels": legend_labels,
        "lines": lines,
    }
    plt.close("all")
    return {"input": case, "expected": record}


def build_cases() -> dict[str, object]:
    return {
        "cases": [_record(case) for case in CASES],
        "sampleCalls": record_sample_plot_calls(),
    }


def write_fixture() -> Path:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(
        json.dumps(build_cases(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return FIXTURE


SAMPLE = "1-mobile-camera"
SAMPLES = Path(__file__).resolve().parents[3] / "samples"
REPO_ROOT = Path(__file__).resolve().parents[3]
MARKER = "RECORDED_PLOT_CALLS "


def record_sample_plot_calls() -> list[dict[str, object]]:
    """Runs sample 1 with show_image_level ALL in a child process and returns its plot calls."""
    environment = {
        **os.environ,
        "OMR_CHECKER_CONTAINER": "true",
        "QT_QPA_PLATFORM": "offscreen",
    }
    completed = subprocess.run(
        [sys.executable, "-m", "src.tests.port.threshold_plot_fixture", "--child"],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    line = next(
        text for text in completed.stdout.splitlines() if text.startswith(MARKER)
    )
    return json.loads(line[len(MARKER) :])


def _run_in_child() -> None:
    calls: list[dict[str, object]] = []
    latest_threshold: dict[str, object] = {}
    original_global_threshold = objects.global_threshold

    def spy_global_threshold(
        values: list[float],
        page_threshold: float,
        min_jump: float,
        jump_delta: float,
        looseness: int | None = None,
    ) -> GlobalThreshold:
        if looseness is None:
            result = original_global_threshold(
                values, page_threshold, min_jump, jump_delta
            )
        else:
            result = original_global_threshold(
                values, page_threshold, min_jump, jump_delta, looseness
            )
        latest_threshold.clear()
        latest_threshold.update(
            {
                "values": [float(value) for value in values],
                "pageThreshold": float(page_threshold),
                "minJump": float(min_jump),
                "jumpDelta": float(jump_delta),
                "looseness": looseness,
                "threshold": float(result.threshold),
                "debugThreshold": float(result.debug_threshold),
            }
        )
        return result

    def recorder(items, plot_title, threshold, debug_threshold) -> None:
        calls.append(
            {
                # The file path in the title changes per run; the plot kind does not.
                "title": plot_title.split(" for ")[0].split(":")[0],
                "items": [
                    {
                        "name": item.item_reference.name,
                        "binName": item.item_reference.plot_bin_name,
                        "mean": float(item.mean_value),
                    }
                    for item in items
                ],
                "threshold": float(threshold),
                "debugThreshold": float(debug_threshold),
                "thresholdCall": dict(latest_threshold),
            }
        )

    with tempfile.TemporaryDirectory() as scratch_name:
        scratch = Path(scratch_name)
        copy = scratch / SAMPLE
        shutil.copytree(SAMPLES / SAMPLE, copy)
        for config_path in [copy / "config.json", *copy.glob("*/config.json")]:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            config["outputs"]["show_image_level"] = int(DebugLevel.ALL)
            config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        sys.argv = ["main.py", "-i", str(copy), "-o", str(scratch / "out")]
        with (
            patch.object(objects, "plot_global_threshold", recorder),
            patch.object(objects, "global_threshold", spy_global_threshold),
        ):
            runpy.run_path(str(REPO_ROOT / "main.py"), run_name="__main__")
    sys.stdout.write(MARKER + json.dumps(calls) + "\n")


if __name__ == "__main__" and "--child" in sys.argv:
    _run_in_child()
