# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Folds the staged changes into the layer commits that own them.

Each file joins the commit since ``--base`` that last touched it. A new file needs
``--into PATH=SUBJECT_PREFIX``. A backup branch is left behind; hooks are not run.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def run_git(root: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *arguments],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
        env=os.environ | {"GIT_SEQUENCE_EDITOR": ":"},
    ).stdout.rstrip("\n")


def find_owning_commits(
    root: Path, base_ref: str, paths: list[str], new_file_layers: dict[str, str]
) -> dict[str, list[str]]:
    """Commit id to the staged paths it should absorb."""
    commits = [
        line.split(" ", 1)
        for line in run_git(
            root, "log", "--format=%H %s", f"{base_ref}..HEAD"
        ).splitlines()
    ]
    paths_by_commit: dict[str, list[str]] = {}
    homeless: list[str] = []
    for path in paths:
        if subject_prefix := new_file_layers.get(path):
            owner = next(
                (sha for sha, text in commits if text.startswith(subject_prefix)), ""
            )
        else:
            owner = run_git(
                root, "log", "-1", "--format=%H", f"{base_ref}..HEAD", "--", path
            )
        if owner:
            paths_by_commit.setdefault(owner, []).append(path)
        else:
            homeless.append(path)
    if homeless:
        message = f"no layer for {', '.join(homeless)}; pass --into PATH=SUBJECT_PREFIX"
        raise ValueError(message)
    return paths_by_commit


def fold_staged_changes(
    root: Path, base_ref: str, new_file_layers: dict[str, str]
) -> str:
    """Rewrites ``base_ref..HEAD`` and returns the backup branch name."""
    if run_git(root, "diff", "--name-only"):
        message = "there are unstaged changes to tracked files; stage or set them aside"
        raise ValueError(message)
    paths = run_git(
        root, "diff", "--cached", "--name-only", "--no-renames"
    ).splitlines()
    if not paths:
        message = "nothing is staged"
        raise ValueError(message)
    paths_by_commit = find_owning_commits(root, base_ref, paths, new_file_layers)
    head_before = run_git(root, "rev-parse", "HEAD")
    backup_branch = f"backup/pre-fold-{time.strftime('%Y%m%d-%H%M%S')}"
    run_git(root, "branch", "-f", backup_branch, head_before)

    run_git(root, "commit", "-q", "--no-verify", "-m", "fold snapshot")
    snapshot = run_git(root, "rev-parse", "HEAD")
    run_git(root, "reset", "-q", "--mixed", head_before)
    try:
        for owner, owned_paths in paths_by_commit.items():
            run_git(root, "add", "-A", "--", *owned_paths)
            run_git(root, "commit", "-q", "--no-verify", f"--fixup={owner}")
        run_git(root, "rebase", "-q", "-i", "--autosquash", base_ref)
        run_git(root, "diff", "--quiet", snapshot, "HEAD")
    except subprocess.CalledProcessError as failure:
        _restore(root, head_before, snapshot)
        message = f"fold stopped on a conflict or mismatch; nothing changed: {failure}"
        raise ValueError(message) from failure
    return backup_branch


def _restore(root: Path, head_before: str, snapshot: str) -> None:
    git_directory = Path(run_git(root, "rev-parse", "--absolute-git-dir"))
    if (git_directory / "rebase-merge").exists():
        run_git(root, "rebase", "--abort")
    # Put the files and index back to the snapshot, then re-stage it on the old tip
    run_git(root, "read-tree", "--reset", "-u", snapshot)
    run_git(root, "reset", "-q", "--soft", head_before)


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="origin/master")
    parser.add_argument(
        "--into", action="append", default=[], metavar="PATH=SUBJECT_PREFIX"
    )
    options = parser.parse_args(arguments)
    new_file_layers = dict(choice.split("=", 1) for choice in options.into)
    try:
        backup_branch = fold_staged_changes(Path.cwd(), options.base, new_file_layers)
    except ValueError as refusal:
        sys.stderr.write(f"{refusal}\n")
        return 1
    sys.stdout.write(f"Folded. The old tip is on {backup_branch}.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
