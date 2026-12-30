# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

import pytest

from scripts.fold_into_layers import fold_staged_changes, run_git

if TYPE_CHECKING:
    from pathlib import Path


def commit(root: Path, subject: str, **contents: str) -> None:
    for name, text in contents.items():
        (root / f"{name}.txt").write_text(text)
    run_git(root, "add", ".")
    run_git(root, "commit", "-q", "-m", subject)


def subjects_and_files(root: Path) -> list[tuple[str, list[str]]]:
    log = run_git(root, "log", "--reverse", "--format=%H %s", "base..HEAD")
    return [
        (subject, run_git(root, "show", "--name-only", "--format=", sha).split())
        for sha, subject in (line.split(" ", 1) for line in log.splitlines())
    ]


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)  # noqa: S603, S607
    run_git(tmp_path, "config", "user.email", "test@example.com")
    run_git(tmp_path, "config", "user.name", "Test")
    commit(tmp_path, "start", readme="x\n")
    run_git(tmp_path, "tag", "base")
    commit(tmp_path, "feat(core): pipeline", core="one\n")
    commit(tmp_path, "feat(server): adapter", server="one\n")
    return tmp_path


def test_each_file_joins_the_layer_that_last_touched_it(repository: Path) -> None:
    (repository / "core.txt").write_text("two\n")
    (repository / "added.txt").write_text("new\n")
    run_git(repository, "add", ".")

    fold_staged_changes(repository, "base", {"added.txt": "feat(server)"})

    assert subjects_and_files(repository) == [
        ("feat(core): pipeline", ["core.txt"]),
        ("feat(server): adapter", ["added.txt", "server.txt"]),
    ]
    assert (repository / "core.txt").read_text() == "two\n"
    assert run_git(repository, "status", "--porcelain") == ""


@pytest.mark.parametrize(
    ("unstaged_text", "new_file", "problem"),
    [("edit\n", None, "unstaged"), (None, "added.txt", "no layer")],
)
def test_refusals_leave_history_alone(
    repository: Path, unstaged_text, new_file, problem
) -> None:
    (repository / "core.txt").write_text("two\n")
    if new_file:
        (repository / new_file).write_text("new\n")
    run_git(repository, "add", ".")
    if unstaged_text:
        (repository / "server.txt").write_text(unstaged_text)
    head_before = run_git(repository, "rev-parse", "HEAD")

    with pytest.raises(ValueError, match=problem):
        fold_staged_changes(repository, "base", {})

    assert run_git(repository, "rev-parse", "HEAD") == head_before


def test_a_conflicting_fold_restores_the_staged_change(repository: Path) -> None:
    commit(repository, "feat(docs): guide", core="one\nlater\n")
    run_git(repository, "tag", "before")
    (repository / "core.txt").write_text("changed\nlater\n")
    run_git(repository, "add", ".")

    with pytest.raises(ValueError, match="conflict"):
        fold_staged_changes(repository, "base", {"core.txt": "feat(core)"})

    assert run_git(repository, "rev-parse", "HEAD") == run_git(
        repository, "rev-parse", "before"
    )
    assert run_git(repository, "diff", "--cached", "--name-only").split() == [
        "core.txt"
    ]
