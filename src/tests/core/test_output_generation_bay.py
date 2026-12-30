# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Which plant bay a sheet is in while its outputs are written."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core import directory_runner
from src.core.run_log.trace import EventTrace


@pytest.mark.parametrize(
    ("evaluation_config", "bay"), [(object(), "evaluate"), (None, "collector")]
)
def test_outputs_are_written_where_the_sheet_already_is(
    monkeypatch: pytest.MonkeyPatch, evaluation_config: object, bay: str
) -> None:
    monkeypatch.setattr(directory_runner, "export_sheet_artifacts", lambda *_: None)
    processed = SimpleNamespace(evaluation_config_for_response=evaluation_config)
    tuning_config = SimpleNamespace(outputs=SimpleNamespace(save_detections=False))
    trace = EventTrace(sheet_id="s1")

    directory_runner._record_output_spans(  # noqa: SLF001
        trace, processed, Path("s1.png"), tuning_config, "default"
    )

    located = trace.get_events()[0]["attrs"]
    assert located == {"bay": bay, "junction": "output_generation"}
