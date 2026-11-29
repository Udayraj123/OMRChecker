# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Run every sample directory through the CLI and compare two output trees.

Usage (from repo root):
    uv run python scripts/compare_sample_outputs.py run <out_root>
    uv run python scripts/compare_sample_outputs.py compare <left_root> <right_root>

`run` writes `<out_root>/exit_codes.txt`; `compare` reports exit-code changes and
byte differences with output roots and the hourly Results_<HOUR>.csv suffix normalized.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

EXIT_CODES_FILE = "exit_codes.txt"
HOUR_SUFFIX = re.compile(r"_\d{1,2}[AP]M(?=\.csv$)")


def run_all_samples(out_root: Path) -> None:
    out_root.mkdir(parents=True, exist_ok=True)
    sample_dirs = sorted(
        {path.parent for path in Path("samples").rglob("template.json")}
    )
    environment = {**os.environ, "OMR_CHECKER_CONTAINER": "true"}
    exit_code_lines = []
    for sample_dir in sample_dirs:
        completed = subprocess.run(
            [
                sys.executable,
                "main.py",
                "-i",
                str(sample_dir),
                "-o",
                str(out_root / sample_dir),
            ],
            env=environment,
            capture_output=True,
            check=False,
        )
        exit_code_lines.append(f"{completed.returncode} {sample_dir}")
        print(exit_code_lines[-1])
    (out_root / EXIT_CODES_FILE).write_text("\n".join(exit_code_lines) + "\n")


def index_output_files(root: Path) -> dict[str, Path]:
    return {
        HOUR_SUFFIX.sub("_<HOUR>", str(path.relative_to(root))): path
        for path in root.rglob("*")
        if path.is_file() and path.name != EXIT_CODES_FILE
    }


def read_exit_codes(root: Path) -> dict[str, str]:
    exit_codes_path = root / EXIT_CODES_FILE
    if not exit_codes_path.is_file():
        return {}
    pairs = (line.split(" ", 1) for line in exit_codes_path.read_text().splitlines())
    return {sample_dir: exit_code for exit_code, sample_dir in pairs}


def compare_output_trees(left_root: Path, right_root: Path) -> int:
    left_exit_codes, right_exit_codes = (
        read_exit_codes(left_root),
        read_exit_codes(right_root),
    )
    exit_code_changes = [
        f"EXIT {sample_dir}: {left_exit_codes.get(sample_dir)} -> {right_exit_codes.get(sample_dir)}"
        for sample_dir in sorted(left_exit_codes.keys() | right_exit_codes.keys())
        if left_exit_codes
        and right_exit_codes
        and left_exit_codes.get(sample_dir) != right_exit_codes.get(sample_dir)
    ]
    failing_samples = sorted(
        sample_dir
        for sample_dir, exit_code in right_exit_codes.items()
        if exit_code != "0"
    )

    left_files, right_files = (
        index_output_files(left_root),
        index_output_files(right_root),
    )
    differing = [
        relative
        for relative in sorted(left_files.keys() & right_files.keys())
        if left_files[relative].read_bytes().replace(str(left_root).encode(), b"ROOT")
        != right_files[relative].read_bytes().replace(str(right_root).encode(), b"ROOT")
    ]
    only_left = sorted(left_files.keys() - right_files.keys())
    only_right = sorted(right_files.keys() - left_files.keys())

    print(
        f"compared={len(left_files.keys() & right_files.keys())} differing={len(differing)} "
        f"only_left={len(only_left)} only_right={len(only_right)} "
        f"exit_code_changes={len(exit_code_changes)} failing_samples={len(failing_samples)}"
    )
    for line in exit_code_changes:
        print(line)
    for label, items in (
        ("DIFF", differing),
        ("ONLY_LEFT", only_left),
        ("ONLY_RIGHT", only_right),
    ):
        for item in items:
            print(label, item)
    for sample_dir in failing_samples:
        print("FAILING", sample_dir)
    return 1 if (exit_code_changes or differing or only_left or only_right) else 0


if __name__ == "__main__":
    if sys.argv[1:2] == ["run"] and len(sys.argv) == 3:
        run_all_samples(Path(sys.argv[2]))
    elif sys.argv[1:2] == ["compare"] and len(sys.argv) == 4:
        sys.exit(compare_output_trees(Path(sys.argv[2]), Path(sys.argv[3])))
    else:
        sys.exit(__doc__)
