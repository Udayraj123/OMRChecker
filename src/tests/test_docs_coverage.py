# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Fail when docs drift from supported processors, field types or samples."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.processors.constants import FIELD_DETECTION_TYPES_IN_ORDER
from src.utils.constants import SUPPORTED_PROCESSOR_NAMES

DOCS_ROOT = Path("docs")
PREPROCESSOR_DOCS = DOCS_ROOT / "v2" / "preprocessors"
REFERENCE_DIR = DOCS_ROOT / "v2" / "reference"
# A sample path is repo-relative or relative to the page that links it.
SAMPLE_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])`?((?:docs/v2/)?samples/[A-Za-z0-9_./-]+)`?"
)


def test_each_preprocessor_has_a_guide_page() -> None:
    missing = [
        name
        for name in SUPPORTED_PROCESSOR_NAMES
        if not (PREPROCESSOR_DOCS / f"{name}.md").is_file()
    ]
    assert missing == [], f"Missing preprocessor docs: {missing}"


def test_generated_reference_lists_every_preprocessor() -> None:
    text = (REFERENCE_DIR / "preprocessors.md").read_text(encoding="utf-8")
    missing = [name for name in SUPPORTED_PROCESSOR_NAMES if name not in text]
    assert missing == [], f"Reference missing processors: {missing}"


def test_generated_reference_lists_field_detection_types() -> None:
    text = (REFERENCE_DIR / "field-detection-types.md").read_text(encoding="utf-8")
    missing = [name for name in FIELD_DETECTION_TYPES_IN_ORDER if name not in text]
    assert missing == [], f"Reference missing field types: {missing}"


def test_docs_sample_paths_exist() -> None:
    missing: list[str] = []
    for path in DOCS_ROOT.rglob("*.md"):
        if "node_modules" in path.parts:
            continue
        matches = SAMPLE_PATH_RE.findall(path.read_text(encoding="utf-8"))
        missing.extend(
            f"{path}: {match}"
            for match in matches
            if not (Path(match).exists() or (path.parent / match).exists())
        )
    assert missing == [], "Docs link missing sample paths:\n" + "\n".join(missing)


@pytest.mark.parametrize("name", SUPPORTED_PROCESSOR_NAMES)
def test_preprocessor_page_mentions_a_sample_or_snippet(name: str) -> None:
    text = (PREPROCESSOR_DOCS / f"{name}.md").read_text(encoding="utf-8")
    has_sample = "samples/" in text
    has_snippet = "docs/snippets/" in text or "--8<--" in text
    assert has_sample or has_snippet, (
        f"{name}.md needs a sample path or snippet include"
    )
