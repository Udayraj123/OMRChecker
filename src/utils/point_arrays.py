# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Declarations for numpy point conversions; python2ts replaces each call with a shim function.

Port scope uses these names instead of numpy so the generated code calls the shim
(ts/src/runtime/cv2_shim.ts). The bodies are never transpiled; the Python meaning is noted per function.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cv2.typing import MatLike


def point_pairs(points: MatLike) -> list[tuple[float, float]]:
    # np.squeeze of a contour, as [x, y] pairs.
    return [(float(x), float(y)) for x, y in points]


def int_pairs(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    # np.intp cast: truncates toward zero.
    return [(float(int(x)), float(int(y))) for x, y in points]


def float32_pairs(points: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    # np.asarray(points, dtype=np.float32): each coordinate rounded to float32.
    return [(float(x), float(y)) for x, y in points]
