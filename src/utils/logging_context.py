# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator

SHEET_ID_CONTEXT: ContextVar[str | None] = ContextVar("omr_sheet_id", default=None)
REQUEST_ID_CONTEXT: ContextVar[str | None] = ContextVar("omr_request_id", default=None)


@contextmanager
def bind_logging_context(
    *, sheet_id: str | None = None, request_id: str | None = None
) -> Iterator[None]:
    """Bind correlation values for the current execution context, then restore them."""
    sheet_token = None if sheet_id is None else SHEET_ID_CONTEXT.set(sheet_id)
    request_token = None if request_id is None else REQUEST_ID_CONTEXT.set(request_id)
    try:
        yield
    finally:
        if request_token is not None:
            REQUEST_ID_CONTEXT.reset(request_token)
        if sheet_token is not None:
            SHEET_ID_CONTEXT.reset(sheet_token)


def get_logging_context() -> dict[str, str | None]:
    """Return correlation values for log adapters and structured event exporters."""
    return {
        "sheet_id": SHEET_ID_CONTEXT.get(),
        "request_id": REQUEST_ID_CONTEXT.get(),
    }
