# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from src.tests.architecture.conventions import collect_registry_parity_violations


def test_field_detection_registries_stay_in_parity() -> None:
    violations = collect_registry_parity_violations()
    assert violations == [], violations
