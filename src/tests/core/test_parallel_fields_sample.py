# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Phase 4 exit: max_parallel_fields > 1 matches sequential CSVs on a real sample."""

from __future__ import annotations

import csv
import json
import shutil
from importlib.util import find_spec
from pathlib import Path

import pytest

from src import entry

SAMPLE_DIR = Path("samples/3-answer-key/weighted-answers")
MIXED_OCR_SAMPLE = Path("samples/experimental/5-ocr")
ANSWER_COLUMNS = ("file_id", "score", "q1", "q2", "q3", "q4", "q5")
requires_easyocr = pytest.mark.skipif(
    find_spec("easyocr") is None, reason="easyocr extra not installed"
)


def _run_with_field_workers(
    tmp_path: Path,
    sample_dir: Path,
    max_parallel_fields: int,
    *,
    label: str,
) -> Path:
    input_dir = tmp_path / f"inputs_{label}_{max_parallel_fields}"
    shutil.copytree(sample_dir, input_dir)
    (input_dir / "config.json").write_text(
        json.dumps(
            {
                "processing": {
                    "max_parallel_workers": 1,
                    "max_parallel_fields": max_parallel_fields,
                }
            }
        )
    )
    output_dir = tmp_path / f"outputs_{label}_{max_parallel_fields}"
    entry.entry_point(
        input_dir,
        {
            "debug": True,
            "outputMode": "default",
            "setLayout": False,
            "output_dir": str(output_dir),
        },
    )
    return output_dir


def _answer_rows(
    output_images: Path, columns: tuple[str, ...] | None = None
) -> list[tuple[str, ...]]:
    csv_paths = sorted(output_images.rglob("Results_*.csv"))
    assert csv_paths, f"no Results CSV under {output_images}"
    rows: list[tuple[str, ...]] = []
    for path in csv_paths:
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if columns is None:
                fieldnames = tuple(
                    name
                    for name in (reader.fieldnames or [])
                    if name not in {"input_path", "output_path"}
                )
            else:
                fieldnames = columns
            rows.extend(tuple(row[name] for name in fieldnames) for row in reader)
    return rows


def test_parallel_fields_match_sequential_sample_csv(tmp_path: Path) -> None:
    sequential = _run_with_field_workers(
        tmp_path, SAMPLE_DIR, max_parallel_fields=1, label="bubbles"
    )
    parallel = _run_with_field_workers(
        tmp_path, SAMPLE_DIR, max_parallel_fields=4, label="bubbles"
    )
    assert _answer_rows(parallel, ANSWER_COLUMNS) == _answer_rows(
        sequential, ANSWER_COLUMNS
    )


@requires_easyocr
def test_parallel_fields_match_on_bubbles_ocr_barcode_sample(tmp_path: Path) -> None:
    sequential = _run_with_field_workers(
        tmp_path, MIXED_OCR_SAMPLE, max_parallel_fields=1, label="mixed"
    )
    parallel = _run_with_field_workers(
        tmp_path, MIXED_OCR_SAMPLE, max_parallel_fields=4, label="mixed"
    )
    assert _answer_rows(parallel) == _answer_rows(sequential)
