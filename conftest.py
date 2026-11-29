# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

# This will inject the fixture to pytest
import os

# Must run before any src import: src.utils.env reads it at import time
os.environ.setdefault("OMR_CHECKER_CONTAINER", "true")

import pytest

from src.tests.__fixtures__.pytest_image_snapshot import (
    image_snapshot_fixture,
    image_snapshot_parser_hook,
)
from src.tests.__fixtures__.run_sample import run_sample_fixture


# Register a custom image_snapshot fixture
@pytest.fixture
def image_snapshot(request):
    return image_snapshot_fixture(request)


# Register the run_sample fixture
@pytest.fixture
def run_sample(tmp_path):
    return run_sample_fixture(tmp_path)


# Add hook
def pytest_addoption(parser) -> None:
    image_snapshot_parser_hook(parser)
