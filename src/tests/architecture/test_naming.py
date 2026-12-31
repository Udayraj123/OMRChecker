# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.tests.architecture.conventions import (
    FIELD_DETECTION_TYPE_TO_PACKAGE,
    collect_plugin_naming_violations,
    collect_source_tree_naming_violations,
    method_starts_with_allowlisted_verb,
    read_naming_baseline,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "package_name",
    sorted(FIELD_DETECTION_TYPE_TO_PACKAGE.values()),
)
def test_plugin_public_symbols_follow_naming_conventions(package_name: str) -> None:
    violations = collect_plugin_naming_violations(package_name)
    assert violations == [], violations


def test_source_tree_naming_violations_match_baseline() -> None:
    current = set(collect_source_tree_naming_violations())
    baseline = read_naming_baseline()
    assert sorted(current - baseline) == [], "new naming violations"
    assert sorted(baseline - current) == [], (
        "fixed violations still listed in naming_baseline.txt; delete those lines"
    )


def test_source_tree_scan_skips_tests_and_vendored_code(tmp_path: Path) -> None:
    bad_class_source = "class Thing:\n    def go(self):\n        pass\n"
    for relative_dir in ("pkg", "tests", "frontend/node_modules/lib"):
        module_dir = tmp_path / relative_dir
        module_dir.mkdir(parents=True)
        (module_dir / "module.py").write_text(bad_class_source, encoding="utf-8")

    violations = collect_source_tree_naming_violations(tmp_path)

    assert len(violations) == 2
    assert all("/pkg/module.py" in violation for violation in violations)


def test_property_methods_are_exempt_from_verb_rule(tmp_path: Path) -> None:
    (tmp_path / "module.py").write_text(
        "class RunTotals:\n    @property\n    def total_seconds(self):\n"
        "        return 0\n",
        encoding="utf-8",
    )
    assert collect_source_tree_naming_violations(tmp_path) == []


@pytest.mark.parametrize(
    ("method_name", "is_allowed"),
    [
        ("to_json", True),
        ("to_dict", True),
        ("get_field_value", True),
        ("is_field_marked", True),
        ("to_bgr", False),
        ("from_scan_zone", False),
        ("with_defaults", False),
        ("field_value", False),
        ("bubble_means", False),
        ("threshold_values", False),
    ],
)
def test_method_names_need_a_verb_not_a_noun_or_preposition(
    method_name: str, *, is_allowed: bool
) -> None:
    assert method_starts_with_allowlisted_verb(method_name) is is_allowed
