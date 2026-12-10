# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Lists every port-convention violation in the modules the generator reads, in one run.

Run before generating (`npm run port:preflight` in ts/). It checks the whole manifest, not only
the modules already in PORT_SCOPE_MODULES, so a new module gets all its violations at once.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.tests.architecture.port_conventions import (
    PURE_MODULES,
    find_port_violations,
    flatten_targets_by_module,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def preflight(root: Path = REPO_ROOT) -> dict[str, list[str]]:
    manifest = json.loads(
        (root / "ts" / "port_modules.json").read_text(encoding="utf-8")
    )
    targets = flatten_targets_by_module(root)
    report: dict[str, list[str]] = {}
    for entry in manifest["modules"]:
        relative = entry["python"]
        path = root / relative
        if not path.is_file():
            report[relative] = ["module listed in port_modules.json does not exist"]
            continue
        violations = find_port_violations(
            path.read_text(encoding="utf-8"),
            pure=relative in PURE_MODULES,
            flatten_targets=targets.get(relative, frozenset()),
        )
        if violations:
            report[relative] = [
                f"line {v.line} [{v.rule}] {v.message}" for v in violations
            ]
    return report


def main() -> int:
    report = preflight()
    for relative, lines in report.items():
        print(relative)  # noqa: T201 - command-line report
        for line in lines:
            print(f"  {line}")  # noqa: T201 - command-line report
    total = sum(len(lines) for lines in report.values())
    print(f"{len(report)} module(s) with violations, {total} violation(s)")  # noqa: T201
    return 1 if report else 0


if __name__ == "__main__":
    sys.exit(main())
