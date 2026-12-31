# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Mean value base class shared by bubble and field mean values (not port scope; see bubble_field_detection)."""

from __future__ import annotations

import functools
from typing import Any, Generic, TypeVar, override

ItemReferenceT = TypeVar("ItemReferenceT", bound=Any)


@functools.total_ordering
class MeanValueWithSource(Generic[ItemReferenceT]):
    def __init__(self, mean_value: float, item_reference: ItemReferenceT) -> None:
        self.mean_value = mean_value
        self.item_reference = item_reference

    @override
    def __str__(self) -> str:
        return f"{self.item_reference} : {round(self.mean_value, 2)}"

    def extract_mean_value(
        self, other: MeanValueWithSource[Any] | float
    ) -> float | int:
        if isinstance(other, MeanValueWithSource):
            return other.mean_value
        if isinstance(other, (float, int)):
            return other
        raise NotImplementedError

    @override
    def __eq__(self, other: MeanValueWithSource[Any] | float) -> bool:
        value = self.extract_mean_value(other)
        return self.mean_value == value

    def __lt__(self, other: MeanValueWithSource[Any] | float) -> bool:
        value = self.extract_mean_value(other)
        return self.mean_value < value
