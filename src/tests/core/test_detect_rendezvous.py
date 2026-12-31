# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import threading
from pathlib import Path

from src.core.run_log.detect_rendezvous import (
    DetectRendezvous,
    wait_for_detect_rendezvous,
)
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.sheet_context import SheetContext

SHEET = Path("sheet.jpg")


def test_detect_rendezvous_releases_all_waiters() -> None:
    barrier = DetectRendezvous(3, timeout_s=5.0)
    released: list[int] = []
    lock = threading.Lock()

    def worker(index: int) -> None:
        barrier.wait_for_parties()
        with lock:
            released.append(index)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
    assert sorted(released) == [0, 1, 2]


def test_wait_for_detect_rendezvous_is_once_per_sheet() -> None:
    calls = {"n": 0}

    class _Counter:
        def wait_for_parties(self) -> None:
            calls["n"] += 1

    context = SheetContext.create_for_file(SHEET, CONFIG_DEFAULTS)
    context.detect_rendezvous = _Counter()
    wait_for_detect_rendezvous(context)
    wait_for_detect_rendezvous(context)
    assert calls["n"] == 1
    assert context.detect_rendezvous_done is True
