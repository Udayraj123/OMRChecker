# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

from src.tests.architecture.conventions import (
    FIELD_DETECTION_TYPE_TO_PACKAGE,
    collect_contract_violations,
)


@pytest.mark.parametrize(
    "package_name",
    sorted(FIELD_DETECTION_TYPE_TO_PACKAGE.values()),
)
def test_plugin_runners_and_passes_subclass_required_bases(package_name: str) -> None:
    violations = collect_contract_violations(package_name)
    assert violations == [], violations
