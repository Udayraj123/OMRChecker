# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Optional barrier so parallel sheets meet on the detect bay together."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.utils.sheet_context import SheetContext


class DetectRendezvous:
    """All parties ``wait`` once after entering detect; ``abort`` on early failure."""

    def __init__(self, parties: int, *, timeout_s: float = 120.0) -> None:
        if parties < 2:
            msg = "DetectRendezvous needs at least 2 parties"
            raise ValueError(msg)
        self._barrier = threading.Barrier(parties)
        self._timeout_s = timeout_s

    def wait_for_parties(self) -> None:
        try:
            self._barrier.wait(timeout=self._timeout_s)
        except threading.BrokenBarrierError:
            return

    def close_rendezvous(self) -> None:
        self._barrier.abort()


def wait_for_detect_rendezvous(sheet_context: SheetContext) -> None:
    """Block once per sheet when ``detect_rendezvous`` is configured."""
    rendezvous = sheet_context.detect_rendezvous
    if rendezvous is None or sheet_context.detect_rendezvous_done:
        return
    sheet_context.detect_rendezvous_done = True
    rendezvous.wait_for_parties()
