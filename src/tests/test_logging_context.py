# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from src.utils.logging_context import bind_logging_context, get_logging_context


def test_logging_context_binds_and_restores_values() -> None:
    assert get_logging_context() == {"sheet_id": None, "request_id": None}

    with bind_logging_context(sheet_id="sheet-1", request_id="request-1"):
        assert get_logging_context() == {
            "sheet_id": "sheet-1",
            "request_id": "request-1",
        }
        with bind_logging_context(sheet_id="sheet-2"):
            assert get_logging_context() == {
                "sheet_id": "sheet-2",
                "request_id": "request-1",
            }

        assert get_logging_context()["sheet_id"] == "sheet-1"

    assert get_logging_context() == {"sheet_id": None, "request_id": None}
