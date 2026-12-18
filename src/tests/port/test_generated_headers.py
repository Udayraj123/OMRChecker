# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Only generated TS files carry the generated header; hand-written files must not."""

from __future__ import annotations

from pathlib import Path

from src.tests.architecture.port_conventions import GENERATED_HEADER_MARKER

TS_SRC = Path(__file__).resolve().parents[3] / "ts" / "src"


def _ts_sources() -> list[Path]:
    return sorted(TS_SRC.rglob("*.ts"))


def test_generated_files_carry_the_header() -> None:
    generated = [path for path in _ts_sources() if path.name.endswith(".gen.ts")]
    assert generated, "expected generated TS files under ts/src"
    missing = [
        path.name
        for path in generated
        if GENERATED_HEADER_MARKER not in path.read_text(encoding="utf-8")
    ]
    assert missing == []


def test_hand_written_files_do_not_claim_generation() -> None:
    claimed = [
        path.name
        for path in _ts_sources()
        if not path.name.endswith(".gen.ts")
        and GENERATED_HEADER_MARKER in path.read_text(encoding="utf-8")
    ]
    assert claimed == []
