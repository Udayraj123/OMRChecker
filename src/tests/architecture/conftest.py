# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import pytest

# Set by git while it runs a hook; they would point a temporary repo at this one.
HOOK_REPOSITORY_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX",
)


@pytest.fixture(autouse=True)
def _isolate_temporary_repositories(monkeypatch: pytest.MonkeyPatch) -> None:
    for variable in HOOK_REPOSITORY_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
