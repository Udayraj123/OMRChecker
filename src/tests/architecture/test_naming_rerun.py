# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from src.tests.architecture.naming_judge import (
    BUDGET_VARIABLE,
    LEDGER_PATH,
    PENDING_FILENAME,
    main,
    read_verdicts,
)
from src.tests.architecture.new_symbols import run_git

if TYPE_CHECKING:
    from pathlib import Path

CRITERIA = ("meaning", "distinctness", "vocabulary", "shape")


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    run_git(tmp_path, "init", "-q")
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    hooks = ("-c", "core.hooksPath=/dev/null")
    run_git(tmp_path, *identity, *hooks, "commit", "-qm", "init", "--allow-empty")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRE_COMMIT_FROM_REF", raising=False)
    monkeypatch.delenv(BUDGET_VARIABLE, raising=False)
    return tmp_path


def stage(root: Path, path: str, source: str) -> None:
    (root / path).write_text(source)
    run_git(root, "add", path)


def read_pending_keys(root: Path) -> dict[str, str]:
    entries = json.loads((root / ".git" / PENDING_FILENAME).read_text())
    return {entry["qualified_name"]: entry["key"] for entry in entries}


def write_grades(root: Path, grades_filename: str, levels: dict[str, int]) -> str:
    grades = [
        {
            "key": key,
            **dict.fromkeys(CRITERIA, level),
            "reason": "because",
            "suggestions": ["load_sheet_page"],
        }
        for key, level in levels.items()
    ]
    (root / grades_filename).write_text(json.dumps(grades))
    return grades_filename


def recorded_names(root: Path) -> list[str]:
    verdicts = read_verdicts(root / LEDGER_PATH).values()
    return sorted(verdict["qualified_name"] for verdict in verdicts)


def test_clear_passes_need_one_grader_and_others_two_more(repository: Path) -> None:
    stage(
        repository,
        "loader.py",
        "def load_scan():\n    pass\n\ndef do_it():\n    pass\n",
    )
    main(["check"])
    keys = read_pending_keys(repository)
    first = write_grades(repository, "a.json", {keys["load_scan"]: 2, keys["do_it"]: 1})
    assert main(["record", first]) == 0
    assert recorded_names(repository) == ["load_scan"]
    assert list(read_pending_keys(repository)) == ["do_it"]

    # A re-run keeps the first grade and still asks only for the other two.
    main(["check"])
    assert list(read_pending_keys(repository)) == ["do_it"]
    others = [
        write_grades(repository, name, {keys["do_it"]: 2})
        for name in ("b.json", "c.json")
    ]
    assert main(["record", *others]) == 0
    assert recorded_names(repository) == ["do_it", "load_scan"]


def test_bad_and_stale_grades_do_not_waste_the_good_ones(
    repository: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    stage(
        repository,
        "loader.py",
        "def load_scan():\n    pass\n\ndef load_page():\n    pass\n",
    )
    main(["check"])
    keys = read_pending_keys(repository)
    levels = {keys["load_scan"]: 2, keys["load_page"]: 7, "0000000000000000": 2}
    first = write_grades(repository, "a.json", levels)
    assert main(["record", first]) == 1
    assert "load_page" in capsys.readouterr().out
    assert recorded_names(repository) == ["load_scan"]
    assert main(["record", first]) == 1
    assert recorded_names(repository) == ["load_scan"]


@pytest.mark.parametrize(
    ("old_path", "new_path", "source"),
    [
        ("loader.py", "loader.py", "def read_scan(sheet_path):\n    pass\n"),
        ("loader.py", "reader.py", "def load_scan(sheet_path):\n    pass\n"),
    ],
)
def test_renaming_the_owner_or_moving_keeps_verdicts(
    repository: Path, old_path: str, new_path: str, source: str
) -> None:
    stage(repository, old_path, "def load_scan(sheet_path):\n    pass\n")
    main(["check"])
    levels = dict.fromkeys(read_pending_keys(repository).values(), 2)
    main(["record", write_grades(repository, "a.json", levels)])
    if new_path != old_path:
        run_git(repository, "rm", "-qf", old_path)
    stage(repository, new_path, source)
    main(["check"])
    renamed = [] if new_path != old_path else ["read_scan"]
    expected_pending = renamed
    if expected_pending:
        assert list(read_pending_keys(repository)) == expected_pending
    else:
        assert main(["check", "--enforce"]) == 0


def test_a_commit_check_saves_and_stages_reused_verdicts(repository: Path) -> None:
    stage(repository, "loader.py", "def load_scan(sheet_path):\n    pass\n")
    main(["check"])
    levels = dict.fromkeys(read_pending_keys(repository).values(), 2)
    main(["record", write_grades(repository, "a.json", levels)])
    run_git(repository, "rm", "-qf", "loader.py")
    stage(repository, "reader.py", "def load_scan(sheet_path):\n    pass\n")
    ledger = repository / LEDGER_PATH
    recorded = ledger.read_text()

    main(["check"])
    assert ledger.read_text() == recorded

    assert main(["check", "--enforce"]) == 0
    moved = [
        entry["qualified_name"]
        for entry in read_verdicts(ledger).values()
        if entry["path"] == "reader.py"
    ]
    assert sorted(moved) == ["load_scan", "load_scan.sheet_path"]
    assert run_git(repository, "diff", "--name-only", "--", str(LEDGER_PATH)) == ""
    assert str(LEDGER_PATH) in run_git(repository, "diff", "--cached", "--name-only")
