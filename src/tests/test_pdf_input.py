# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path

import pytest
from dotmap import DotMap

from src.entry import collect_omr_files
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.image import ImageUtils

PDF_FIXTURES = Path(__file__).parent / "__fixtures__" / "pdf"
ADRIAN_PDF = (
    Path(__file__).resolve().parents[2]
    / "samples"
    / "experimental"
    / "9-pdf"
    / "AdrianSample.pdf"
)


@pytest.mark.parametrize(
    ("page_spec", "doc_len", "expected"),
    [
        (None, 5, [1, 2, 3, 4, 5]),
        (3, 5, [3]),
        ("3", 5, [3]),
        ("1-5", 5, [1, 2, 3, 4, 5]),
        ("3-", 5, [3, 4, 5]),
        ([1, "3-5"], 5, [1, 3, 4, 5]),
        ([1, 1, "2-3"], 5, [1, 2, 3]),
    ],
)
def test_resolve_pdf_pages(
    page_spec: object, doc_len: int, expected: list[int]
) -> None:
    assert ImageUtils.resolve_pdf_pages(page_spec, doc_len) == expected


def test_render_pdf_pages_adrian_single_page(tmp_path: Path) -> None:
    assert ADRIAN_PDF.is_file()
    tuning = DotMap(CONFIG_DEFAULTS.toDict(), _dynamic=False)
    pages = ImageUtils.render_pdf_pages(ADRIAN_PDF, tuning, tmp_path)
    assert len(pages) == 1
    name, path = pages[0]
    assert name == "AdrianSample_p1.png"
    assert path.is_file()
    gray, _colored = ImageUtils.read_image_util(path, tuning)
    assert gray.ndim == 2
    assert gray.shape[0] > 100
    assert gray.shape[1] > 100


def test_render_pdf_pages_respects_page_range(tmp_path: Path) -> None:
    multi = PDF_FIXTURES / "multiple-images.pdf"
    assert multi.is_file()
    tuning = DotMap(CONFIG_DEFAULTS.toDict(), _dynamic=False)
    tuning.pdf_params.pdf_page = [1, 3]
    pages = ImageUtils.render_pdf_pages(multi, tuning, tmp_path)
    assert [name for name, _path in pages] == [
        "multiple-images_p1.png",
        "multiple-images_p3.png",
    ]


def test_collect_omr_files_includes_pdf(tmp_path: Path) -> None:
    (tmp_path / "a.png").write_bytes(b"")
    (tmp_path / "b.PDF").write_bytes(b"")
    (tmp_path / "c.txt").write_bytes(b"")
    names = {path.name for path in collect_omr_files(tmp_path)}
    assert names == {"a.png", "b.PDF"}
