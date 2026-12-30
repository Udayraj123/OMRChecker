# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING

from src.tests.architecture.naming_judge import LEDGER_PATH, find_adoption_base
from src.tests.architecture.new_symbols import run_git

if TYPE_CHECKING:
    from pathlib import Path


def commit_file(root: Path, path: str, text: str) -> str:
    (root / path).parent.mkdir(parents=True, exist_ok=True)
    (root / path).write_text(text, encoding="utf-8")
    run_git(root, "add", path)
    run_git(root, "commit", "-m", path, "--no-verify")
    return run_git(root, "rev-parse", "HEAD").strip()


def test_adoption_base_is_the_commit_before_the_ledger(tmp_path: Path) -> None:
    run_git(tmp_path, "init", "-q")
    run_git(tmp_path, "config", "user.email", "test@example.com")
    run_git(tmp_path, "config", "user.name", "test")
    before_adoption = commit_file(tmp_path, "first.py", "a = 1\n")
    commit_file(tmp_path, str(LEDGER_PATH), "")
    commit_file(tmp_path, str(LEDGER_PATH), "{}\n")

    assert find_adoption_base(tmp_path) == before_adoption
