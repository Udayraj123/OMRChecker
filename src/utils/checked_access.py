# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# Lookups that raise like Python. Port-scope modules call these, and python2ts maps each one to
# its checked counterpart in ts/src/runtime/py_runtime.ts, so the TypeScript side throws too.
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cv2.typing import MatLike

Item = TypeVar("Item")
Value = TypeVar("Value")


def require_key[Value](mapping: dict[str, Value], key: str) -> Value:
    return mapping[key]


def require_index[Item](items: Sequence[Item], index: int) -> Item:
    return items[index]


def contains[Item](item: Item, items: Sequence[Item]) -> bool:
    return item in items


def set_key[Value](mapping: dict[str, Value], key: str, value: Value) -> None:
    mapping[key] = value


def crop_region(
    image: MatLike, top: int, bottom: int, left: int, right: int
) -> MatLike:
    return image[top:bottom, left:right]
