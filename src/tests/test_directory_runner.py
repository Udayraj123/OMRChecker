# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from src import entry
from src.core.directory_runner import (
    get_parallel_field_count,
    get_parallel_worker_count,
    run_planned_directory,
)
from src.schemas.defaults import CONFIG_DEFAULTS
from src.utils.runtime_profile import (
    RuntimeKind,
    capabilities_for,
    use_runtime_capabilities,
)


def test_pyodide_forces_sequential_workers() -> None:
    tuning = CONFIG_DEFAULTS
    with use_runtime_capabilities(capabilities_for(RuntimeKind.PYODIDE)):
        assert get_parallel_worker_count(tuning, file_count=8) == 1
        assert get_parallel_field_count(tuning, sheet_worker_count=1) == 1


def test_container_allows_parallel_when_gui_off() -> None:
    tuning = CONFIG_DEFAULTS
    with use_runtime_capabilities(capabilities_for(RuntimeKind.CONTAINER)):
        count = get_parallel_worker_count(tuning, file_count=8)
    assert count >= 1
    assert count == min(tuning.processing.max_parallel_workers, 8)


def test_field_workers_default_to_one() -> None:
    assert CONFIG_DEFAULTS.processing.max_parallel_fields == 1
    with use_runtime_capabilities(capabilities_for(RuntimeKind.NATIVE)):
        assert get_parallel_field_count(CONFIG_DEFAULTS, sheet_worker_count=1) == 1


def test_rendezvous_at_detect_defaults_off() -> None:
    assert CONFIG_DEFAULTS.processing.rendezvous_at_detect is False


def test_field_workers_disabled_while_sheet_workers_overlap() -> None:
    tuning = deepcopy(CONFIG_DEFAULTS)
    tuning.processing.max_parallel_fields = 4
    with use_runtime_capabilities(capabilities_for(RuntimeKind.NATIVE)):
        assert get_parallel_field_count(tuning, sheet_worker_count=2) == 1
        assert get_parallel_field_count(tuning, sheet_worker_count=1) == 4


def test_entry_reexports_run_planned_directory() -> None:
    assert entry.run_planned_directory is run_planned_directory
    assert Path("src/core/directory_runner.py").is_file()
