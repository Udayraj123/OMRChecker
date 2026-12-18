# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Pure mean-value statistics for bubble fields. Port scope: plain lists and floats only."""

import statistics


def mean_value_std(mean_values: list[float]) -> float:
    return float(statistics.pstdev(mean_values))
