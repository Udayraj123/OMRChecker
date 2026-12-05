# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

from jsonschema import Draft202012Validator

from src.schemas.defaults import TEMPLATE_DEFAULTS
from src.schemas.template_schema import TEMPLATE_SCHEMA
from src.tests.port.template_schema_fixture import cases
from src.utils.parsing import OVERRIDE_MERGER

REPO_ROOT = Path(__file__).resolve().parents[3]
EXPORTER = REPO_ROOT / "scripts" / "export_template_schema.py"
GENERATED = REPO_ROOT / "ts" / "src" / "schemas" / "generated"


def test_exported_schema_and_defaults_are_current() -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(EXPORTER), "--check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={"PYTHONPATH": str(REPO_ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_exported_files_match_python_objects() -> None:
    schema = json.loads(
        (GENERATED / "template_schema.json").read_text(encoding="utf-8")
    )
    defaults = json.loads(
        (GENERATED / "template_defaults.json").read_text(encoding="utf-8")
    )
    assert schema == json.loads(json.dumps(TEMPLATE_SCHEMA))
    assert defaults == json.loads(json.dumps(TEMPLATE_DEFAULTS))


def test_fixture_verdicts_follow_production_merge() -> None:
    validator = Draft202012Validator(TEMPLATE_SCHEMA)
    for case in cases():
        merged = OVERRIDE_MERGER.merge(
            deepcopy(TEMPLATE_DEFAULTS), deepcopy(case["template"])
        )
        assert validator.is_valid(merged) is case["python_valid"], case["name"]
