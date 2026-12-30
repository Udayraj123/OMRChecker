# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Debug plot for the global threshold. Not port scope: matplotlib is never ported."""

from __future__ import annotations

import math
import random
import re

import numpy as np
from matplotlib import colormaps
from matplotlib import pyplot as plt

from src.utils.runtime_profile import get_runtime_capabilities


def plot_global_threshold(
    mean_values_with_source,
    plot_title: str,
    threshold: float,
    debug_threshold: float,
) -> None:
    if not get_runtime_capabilities().supports_gui_windows:
        return
    sorted_means_with_source = sorted(
        mean_values_with_source,
        key=lambda mean_with_source: mean_with_source.mean_value,
    )
    _, ax = plt.subplots()

    plot_values = [
        mean_with_source.mean_value for mean_with_source in sorted_means_with_source
    ]
    original_bin_names = [
        mean_with_source.item_reference.plot_bin_name
        for mean_with_source in sorted_means_with_source
    ]

    sorted_unique_bin_names, unique_label_indices = np.unique(
        original_bin_names, return_inverse=True
    )

    plot_color_sampler = colormaps["Spectral"].resampled(len(sorted_unique_bin_names))

    shuffled_color_indices = random.sample(
        list(unique_label_indices), len(unique_label_indices)
    )
    plot_colors = plot_color_sampler(
        [shuffled_color_indices[i] for i in unique_label_indices]
    )
    plot_labels = [
        mean_with_source.item_reference.name
        for mean_with_source in sorted_means_with_source
    ]
    bar_container = ax.bar(
        range(len(sorted_means_with_source)),
        plot_values,
        color=plot_colors,
        label=plot_labels,
    )

    low = min(plot_values)
    high = max(plot_values)
    margin_factor = 0.1
    plt.ylim(
        (
            float(math.ceil(low - margin_factor * (high - low))),
            float(math.ceil(high + margin_factor * (high - low))),
        )
    )

    ax.bar_label(bar_container, labels=plot_labels)
    handles, labels = ax.get_legend_handles_labels()
    # Naturally sorted unique legend labels https://stackoverflow.com/a/27512450/6242649
    ax.legend(
        *zip(
            *sorted(
                [
                    (handle, label)
                    for i, (handle, label) in enumerate(
                        zip(handles, labels, strict=False)
                    )
                    if label not in labels[:i]
                ],
                key=lambda legend_entry: [
                    int(label_chunk) if label_chunk.isdigit() else label_chunk.lower()
                    for label_chunk in re.split("(\\d+)", legend_entry[1])
                ],
            ),
            strict=False,
        )
    )
    ax.set_title(plot_title)
    ax.axhline(threshold, color="green", ls="--", linewidth=5).set_label(
        "Global Threshold"
    )
    ax.axhline(debug_threshold, color="red", ls=":", linewidth=3).set_label("THR2 Line")
    ax.set_ylabel("Values")
    ax.set_xlabel("Position")

    plt.title(plot_title)
    plt.show()


def plot_field_local_threshold(
    mean_values_with_source,
    plot_title: str,
    local_threshold: float,
    file_fallback_threshold: float | None = None,
) -> None:
    """Per-field mean bars + local_threshold (show_image_level >= ALL / 6)."""
    if not get_runtime_capabilities().supports_gui_windows:
        return
    if not mean_values_with_source:
        return
    sorted_means_with_source = sorted(
        mean_values_with_source,
        key=lambda mean_with_source: mean_with_source.mean_value,
    )
    _, ax = plt.subplots()
    plot_values = [
        mean_with_source.mean_value for mean_with_source in sorted_means_with_source
    ]
    plot_labels = [
        getattr(getattr(mean_with_source, "item_reference", None), "name", None)
        or getattr(
            getattr(mean_with_source, "item_reference", None), "bubble_value", None
        )
        or str(index)
        for index, mean_with_source in enumerate(sorted_means_with_source)
    ]
    bar_container = ax.bar(
        range(len(sorted_means_with_source)),
        plot_values,
        color="#38bdf8",
        label=plot_labels,
    )
    low = min(plot_values)
    high = max(plot_values)
    for line_threshold in (local_threshold, file_fallback_threshold):
        if line_threshold is None:
            continue
        low = min(low, float(line_threshold))
        high = max(high, float(line_threshold))
    margin_factor = 0.1
    span = high - low
    plt.ylim(
        (
            float(math.ceil(low - margin_factor * span)),
            float(math.ceil(high + margin_factor * span)),
        )
    )
    ax.bar_label(bar_container, labels=[str(label) for label in plot_labels])
    ax.set_title(plot_title)
    ax.axhline(local_threshold, color="green", ls="--", linewidth=4).set_label(
        f"local_threshold={round(float(local_threshold), 1)}"
    )
    if file_fallback_threshold is not None:
        ax.axhline(
            float(file_fallback_threshold),
            color="gray",
            ls=":",
            linewidth=2,
        ).set_label(f"file_fallback={round(float(file_fallback_threshold), 1)}")
    ax.legend()
    ax.set_ylabel("Mean intensity")
    ax.set_xlabel("Bubble (sorted by mean)")
    plt.title(plot_title)
    plt.show()
