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
    items,
    plot_title: str,
    threshold: float,
    debug_threshold: float,
) -> None:
    if not get_runtime_capabilities().supports_gui_windows:
        return
    plot_items = sorted(items, key=lambda item: item.mean_value)
    _, ax = plt.subplots()

    plot_values = [x.mean_value for x in plot_items]
    original_bin_names = [x.item_reference.plot_bin_name for x in plot_items]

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
    plot_labels = [x.item_reference.name for x in plot_items]
    bar_container = ax.bar(
        range(len(plot_items)),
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
                key=lambda s: [
                    int(t) if t.isdigit() else t.lower()
                    for t in re.split("(\\d+)", s[1])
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
