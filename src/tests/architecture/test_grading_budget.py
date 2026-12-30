# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from src.tests.architecture.naming_judge import (
    BUDGET_VARIABLE,
    PENDING_FILENAME,
    estimate_grading_tokens,
    main,
)
from src.tests.architecture.new_symbols import run_git

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("pending_characters", "name_count", "measured_tokens"),
    [(49_507, 48, 37_600), (66_352, 64, 47_257), (11_400, 11, 17_120)],
)
def test_estimate_matches_measured_grading_runs(
    pending_characters: int, name_count: int, measured_tokens: int
) -> None:
    estimate = estimate_grading_tokens(pending_characters, name_count, grader_count=1)
    assert estimate == pytest.approx(measured_tokens, rel=0.08)
    assert estimate_grading_tokens(pending_characters, name_count, 3) == 3 * estimate


@pytest.fixture
def staged_repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    run_git(tmp_path, "init", "-q")
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    hooks = ("-c", "core.hooksPath=/dev/null")
    run_git(tmp_path, *identity, *hooks, "commit", "-qm", "init", "--allow-empty")
    (tmp_path / "loader.py").write_text("def load_sheet_image():\n    pass\n")
    run_git(tmp_path, "add", "loader.py")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRE_COMMIT_FROM_REF", raising=False)
    monkeypatch.delenv(BUDGET_VARIABLE, raising=False)
    return tmp_path


def test_cost_within_budget_is_shown_and_graded(
    staged_repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check", "--enforce"]) == 1
    assert "tokens" in capsys.readouterr().out
    assert (staged_repository / ".git" / PENDING_FILENAME).is_file()


@pytest.mark.parametrize(("arguments", "exit_code"), [(["--enforce"], 1), ([], 0)])
def test_cost_over_budget_stops_before_grading(
    staged_repository: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
    exit_code: int,
) -> None:
    stale_pending = staged_repository / ".git" / PENDING_FILENAME
    stale_pending.write_text("[]")
    monkeypatch.setenv(BUDGET_VARIABLE, "1000")
    assert main(["check", *arguments]) == exit_code
    report = capsys.readouterr().out
    assert "over the budget" in report
    assert "loader.py: 1" in report
    assert "record" not in report
    assert not stale_pending.exists()
