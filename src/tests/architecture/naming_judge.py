# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT

"""Gates new names on saved rubric verdicts (docs/v2/naming-judge/rubric.md).

The script never calls an AI: it asks the running one for grades and computes the score.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from src.tests.architecture.new_symbols import (
    Symbol,
    extract_symbols,
    find_new_symbols,
    read_changes,
    read_usages,
    run_git,
)
from src.tests.architecture.rename_symbol import plan_rename, read_tracked_files

RUBRIC_VERSION = 2
PASS_SCORE = 60
CRITERION_WEIGHTS = {
    "meaning": 40,
    "distinctness": 25,
    "vocabulary": 20,
    "shape": 15,
}
MAX_CRITERION_LEVEL = 2
GRADER_COUNT = 3
MAX_SUGGESTIONS = 5
# One grader settles a name at this score; lower scores get two more graders.
CLEAR_PASS_SCORE = 80
# Fitted to measured runs of the naming-grader agent (plan.md, "Cost").
TOKENS_PER_GRADER_SETUP = 10_000
TOKENS_PER_GRADED_NAME = 90
CHARACTERS_PER_TOKEN = 4
DEFAULT_TOKEN_BUDGET = 150_000
BUDGET_VARIABLE = "NAMING_JUDGE_TOKEN_BUDGET"
CONVENTIONAL_SHORT_NAMES = frozenset({"i", "x", "y", "cv", "id"})
BANNED_NAMES = frozenset(
    {"tmp", "temp", "foo", "bar", "stuff", "thing", "obj", "val", "res", "ret"}
)
RUBRIC_PATH = "docs/v2/naming-judge/rubric.md"
LEDGER_PATH = Path("docs/v2/naming-judge/verdicts.jsonl")
PENDING_FILENAME = "naming-pending.json"
FIRST_GRADES_FILENAME = "naming-first-grades.json"
GRADER_COMMAND = (
    "claude -p 'Pending file: {pending} . Output path: {output}' --agent naming-grader "
    "--strict-mcp-config --disable-slash-commands --tools Read,Write "
    "--permission-mode acceptEdits --add-dir {pending_directory} {output_directory} "
    "--output-format json > {usage}"
)
# Labels for the token counts in a `claude -p --output-format json` report.
USAGE_COUNTERS = {
    "inputTokens": "input",
    "cacheCreationInputTokens": "cache write",
    "cacheReadInputTokens": "cache read",
    "outputTokens": "output",
}


@dataclass(frozen=True)
class CheckReport:
    pending_symbols: list[Symbol]
    failures: list[tuple[Symbol, str]]


def verdict_key(symbol: Symbol) -> str:
    # The body is left out so that editing it does not ask for a new grade.
    identity = (RUBRIC_VERSION, symbol.kind, symbol.path, symbol.qualified_name)
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:16]


def compute_score(grade: dict) -> int:
    total = sum(weight * grade[name] for name, weight in CRITERION_WEIGHTS.items())
    return total // MAX_CRITERION_LEVEL


def passes_rubric(grade: dict) -> bool:
    return grade["meaning"] > 0 and compute_score(grade) >= PASS_SCORE


def read_verdicts(ledger: Path) -> dict[str, dict]:
    if not ledger.is_file():
        return {}
    lines = ledger.read_text(encoding="utf-8").splitlines()
    return {entry["key"]: entry for entry in map(json.loads, filter(None, lines))}


def _describe_failure(verdict: dict) -> str:
    suggested_names = ", ".join(verdict["suggestions"])
    return f"score {verdict['score']}: {verdict['reason']}\n    try: {suggested_names}"


def check_symbols(symbols: list[Symbol], verdicts: dict[str, dict]) -> CheckReport:
    report = CheckReport([], [])
    for symbol in symbols:
        verdict = verdicts.get(verdict_key(symbol))
        if symbol.name in CONVENTIONAL_SHORT_NAMES or (
            verdict is not None and verdict.get("override_reason")
        ):
            continue
        if symbol.name.strip("_").lower() in BANNED_NAMES:
            report.failures.append((symbol, "banned vague name"))
        elif verdict is None:
            report.pending_symbols.append(symbol)
        elif not passes_rubric(verdict):
            report.failures.append((symbol, _describe_failure(verdict)))
    return report


def _append_entries(entries: list[dict], ledger: Path) -> None:
    if not entries:
        return
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.open("a", encoding="utf-8") as handle:
        handle.writelines(json.dumps(entry) + "\n" for entry in entries)


def _describe_symbol(symbol: Symbol) -> dict:
    return {
        "key": verdict_key(symbol),
        "kind": symbol.kind,
        "qualified_name": symbol.qualified_name,
        "path": symbol.path,
    }


def _is_usable_suggestion(suggested_name: str, current_name: str) -> bool:
    return (
        suggested_name.isidentifier()
        and suggested_name != current_name
        and suggested_name.strip("_").lower() not in BANNED_NAMES
    )


def _build_entry(grade: dict, symbol: Symbol) -> dict:
    for name in CRITERION_WEIGHTS:
        if (
            type(grade.get(name)) is not int
            or not 0 <= grade[name] <= MAX_CRITERION_LEVEL
        ):
            message = f"grade for {symbol.qualified_name}: {name} must be 0, 1 or 2"
            raise ValueError(message)
    if not str(grade.get("reason", "")).strip():
        message = f"grade for {symbol.qualified_name}: reason is missing"
        raise ValueError(message)
    suggested_names = [
        suggested
        for suggested in dict.fromkeys(grade.get("suggestions", []))
        if _is_usable_suggestion(suggested, symbol.name)
    ][:MAX_SUGGESTIONS]
    is_passing = passes_rubric(grade)
    if not is_passing and not suggested_names:
        message = f"grade for {symbol.qualified_name}: a failure needs suggestions"
        raise ValueError(message)
    return {
        **_describe_symbol(symbol),
        **{name: grade[name] for name in CRITERION_WEIGHTS},
        "score": compute_score(grade),
        "reason": grade["reason"],
        "suggestions": [] if is_passing else suggested_names,
    }


def combine_grades(grade_lists: list[list[dict]]) -> list[dict]:
    """One grade per name: the grade of the median-scoring grader, levels taken per criterion."""
    if len(grade_lists) != GRADER_COUNT:
        message = f"pass {GRADER_COUNT} grade files, one per independent grader"
        raise ValueError(message)
    by_key = [{grade["key"]: grade for grade in grades} for grades in grade_lists]
    if any(grades.keys() != by_key[0].keys() for grades in by_key):
        message = "every grader must grade the same names"
        raise ValueError(message)
    combined: list[dict] = []
    for key in by_key[0]:
        ranked = sorted((grades[key] for grades in by_key), key=compute_score)
        middle = len(ranked) // 2
        medians = {
            name: sorted(grade[name] for grade in ranked)[middle]
            for name in CRITERION_WEIGHTS
        }
        # Names that more graders offered come first.
        offer_counts = Counter(
            suggested
            for grade in ranked
            for suggested in dict.fromkeys(grade.get("suggestions", []))
        )
        suggestions = [suggested for suggested, _ in offer_counts.most_common()]
        combined.append({**ranked[middle], **medians, "suggestions": suggestions})
    return combined


def record_grades(
    grades: list[dict], symbols: list[Symbol], ledger: Path, grader_count: int = 1
) -> None:
    """Saves every valid new grade, then raises for the invalid ones."""
    symbols_by_key = {verdict_key(symbol): symbol for symbol in symbols}
    graded_keys = set(read_verdicts(ledger))
    entries: list[dict] = []
    problems: list[str] = []
    for grade in grades:
        key = grade.get("key")
        # A stale or repeated grade is dropped; the first verdict of a name stands.
        if key in graded_keys or key not in symbols_by_key:
            continue
        try:
            entry = _build_entry(grade, symbols_by_key[key])
        except ValueError as problem:
            problems.append(str(problem))
            continue
        graded_keys.add(key)
        entries.append({**entry, "graders": grader_count})
    _append_entries(entries, ledger)
    if problems:
        raise ValueError("; ".join(problems))


def _is_clear_pass(grade: dict) -> bool:
    return passes_rubric(grade) and compute_score(grade) >= CLEAR_PASS_SCORE


def record_first_grades(
    grades: list[dict], symbols: list[Symbol], ledger: Path, held: dict[str, dict]
) -> None:
    """Saves clear passes and holds the other grades for two more graders."""
    symbols_by_key = {verdict_key(symbol): symbol for symbol in symbols}
    clear_grades: list[dict] = []
    problems: list[str] = []
    for grade in grades:
        key = grade.get("key")
        if key in held or key not in symbols_by_key:
            continue
        try:
            _build_entry(grade, symbols_by_key[key])
        except ValueError as problem:
            problems.append(str(problem))
            continue
        if _is_clear_pass(grade):
            clear_grades.append(grade)
        else:
            held[key] = grade
    record_grades(clear_grades, symbols, ledger)
    if problems:
        raise ValueError("; ".join(problems))


def settle_held_grades(
    grade_lists: list[list[dict]],
    symbols: list[Symbol],
    ledger: Path,
    held: dict[str, dict],
) -> None:
    """Settles held names by the median of the first grade and two more."""
    by_key = [{grade.get("key"): grade for grade in grades} for grades in grade_lists]
    keys = [key for key in held if all(key in grades for grades in by_key)]
    symbols_by_key = {verdict_key(symbol): symbol for symbol in symbols}
    problems: list[str] = []
    usable_keys: list[str] = []
    for key in keys:
        try:
            for grades in by_key:
                _build_entry(grades[key], symbols_by_key[key])
        except ValueError as problem:
            problems.append(str(problem))
            continue
        usable_keys.append(key)
    lists = [[held[key] for key in usable_keys]]
    lists += [[grades[key] for key in usable_keys] for grades in by_key]
    record_grades(combine_grades(lists), symbols, ledger, GRADER_COUNT)
    for key in usable_keys:
        del held[key]
    if problems:
        raise ValueError("; ".join(problems))


def record_override(symbol: Symbol, reason: str, ledger: Path) -> None:
    if not reason.strip():
        message = "an override needs a reason"
        raise ValueError(message)
    _append_entries([{**_describe_symbol(symbol), "override_reason": reason}], ledger)


def estimate_grading_tokens(
    pending_characters: int, name_count: int, grader_count: int
) -> int:
    per_grader = (
        TOKENS_PER_GRADER_SETUP
        # The grader reads the pending file, then carries it while writing.
        + 2 * pending_characters // CHARACTERS_PER_TOKEN
        + TOKENS_PER_GRADED_NAME * name_count
    )
    return grader_count * per_grader


def _describe_over_budget(symbols: list[Symbol], estimate: int, budget: int) -> str:
    names_per_path = Counter(symbol.path for symbol in symbols)
    largest = "".join(
        f"    {path}: {count}\n" for path, count in names_per_path.most_common(5)
    )
    return (
        f"Not grading: {len(symbols)} new names could need {estimate:,} tokens, "
        f"over the budget of {budget:,}.\n"
        f"Files with the most new names:\n{largest}"
        "AI agents: tell the user and wait; do not grade, skip or raise the budget "
        "yourself.\n"
        f"Choices: set {BUDGET_VARIABLE} for this run, SKIP=naming-judge, or commit "
        "fewer files (each commit pays the grader setup again).\n"
    )


def _git_dir_path(root: Path, filename: str) -> Path:
    return root / run_git(root, "rev-parse", "--git-dir").strip() / filename


def _read_held_grades(root: Path, symbols: list[Symbol]) -> dict[str, dict]:
    path = _git_dir_path(root, FIRST_GRADES_FILENAME)
    held = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    pending_keys = {verdict_key(symbol) for symbol in symbols}
    return {key: grade for key, grade in held.items() if key in pending_keys}


def carry_over_verdicts(
    symbols: list[Symbol], verdicts: dict[str, dict], root: Path
) -> dict[str, dict]:
    """Reuses a verdict when only the owner was renamed or the file moved."""
    identities_by_path: dict[str, set[tuple[str, str]]] = {}

    def still_exists(verdict: dict) -> bool:
        path = verdict["path"]
        if path not in identities_by_path:
            source = root / path
            found = (
                extract_symbols(source.read_text(encoding="utf-8"), path)
                if source.is_file()
                else []
            )
            identities_by_path[path] = {(s.kind, s.qualified_name) for s in found}
        return (verdict["kind"], verdict["qualified_name"]) in identities_by_path[path]

    carried = dict(verdicts)
    used_keys: set[str] = set()
    for symbol in symbols:
        if verdict_key(symbol) in carried:
            continue
        for key, verdict in verdicts.items():
            old = Symbol(
                verdict["kind"],
                verdict["qualified_name"].rsplit(".", 1)[-1],
                verdict["qualified_name"],
                verdict["path"],
                0,
                "",
            )
            if (
                key not in used_keys
                and key == verdict_key(old)
                and (old.kind, old.name) == (symbol.kind, symbol.name)
                and (
                    old.path == symbol.path
                    or old.qualified_name == symbol.qualified_name
                )
                and not still_exists(verdict)
            ):
                carried[verdict_key(symbol)] = verdict
                used_keys.add(key)
                break
    return carried


def save_reused_verdicts(
    symbols: list[Symbol], verdicts: dict[str, dict], ledger: Path
) -> bool:
    """Writes reused verdicts under their new names, so any later check finds them."""
    saved = read_verdicts(ledger)
    entries = [
        {**verdicts[key], **_describe_symbol(symbol)}
        for symbol in symbols
        if (key := verdict_key(symbol)) in verdicts and key not in saved
    ]
    _append_entries(entries, ledger)
    return bool(entries)


def find_adoption_base(root: Path) -> str:
    """The commit before the ledger was added: names since then must be graded."""
    added = run_git(
        root, "log", "--diff-filter=A", "--format=%H", "--", str(LEDGER_PATH)
    ).split()
    return run_git(root, "rev-parse", f"{added[-1]}^").strip()


def _describe_fix(symbol: Symbol, new_name: str, root: Path) -> str:
    try:
        plan_rename(read_tracked_files(root, symbol.name), symbol, new_name)
    except ValueError as refusal:
        return f"    rename by hand: {refusal}\n"
    return (
        "    fix: uv run python -m src.tests.architecture.naming_judge rename "
        f"{verdict_key(symbol)} {new_name}\n"
    )


def _rename(symbol: Symbol, new_name: str, root: Path) -> None:
    files = read_tracked_files(root, symbol.name)
    for path, source in plan_rename(files, symbol, new_name).items():
        (root / path).write_text(source, encoding="utf-8")
        sys.stdout.write(f"renamed in {path}\n")
    sys.stdout.write(
        "Review `git diff`, run the tests (and `cd ts && npm run generate` for a "
        "ported module), then stage and commit; the new name is graded next.\n"
    )


def _usage_path(grade_file: Path) -> Path:
    return grade_file.with_suffix(".usage.json")


def grader_command(pending_path: Path, output_path: Path) -> str:
    return GRADER_COMMAND.format(
        pending=pending_path,
        output=output_path,
        pending_directory=pending_path.parent,
        output_directory=output_path.parent,
        usage=_usage_path(output_path),
    )


def _read_usage_report(grade_file: Path) -> dict | None:
    path = _usage_path(grade_file)
    # A report older than its grades is left over from an earlier run.
    if not path.is_file() or path.stat().st_mtime < grade_file.stat().st_mtime:
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return report if "modelUsage" in report else None


def describe_token_usage(grade_files: list[Path]) -> str:
    """What the graders spent, when their `claude -p` reports are beside the grades."""
    reports = [r for r in map(_read_usage_report, grade_files) if r is not None]
    if not reports:
        return ""
    counts = {
        label: sum(
            model.get(counter, 0)
            for report in reports
            for model in report["modelUsage"].values()
        )
        for counter, label in USAGE_COUNTERS.items()
    }
    details = ", ".join(f"{label} {count:,}" for label, count in counts.items())
    cost = sum(report.get("total_cost_usd", 0) for report in reports)
    return f"Grader tokens used: {sum(counts.values()):,} ({details}), ${cost:.2f}\n"


def _grader_instructions(pending_path: Path, grader_labels: str) -> str:
    output_directory = Path(tempfile.gettempdir())
    commands = "".join(
        "  "
        + grader_command(pending_path, output_directory / f"naming-grade-{label}.json")
        + "\n"
        for label in grader_labels
    )
    grade_files = " ".join(
        str(output_directory / f"naming-grade-{label}.json") for label in grader_labels
    )
    return (
        f"Run, in parallel when there are two:\n{commands}"
        "Then run:\n"
        "  uv run python -m src.tests.architecture.naming_judge record "
        f"{grade_files}"
    )


def _write_report(
    report: CheckReport,
    root: Path,
    base_ref: str | None,
    verdicts: dict[str, dict],
) -> None:
    pending_path = _git_dir_path(root, PENDING_FILENAME)
    base_option = f" --base {base_ref}" if base_ref else ""
    for symbol, problem in report.failures:
        sys.stdout.write(
            f"{symbol.path}:{symbol.line} {symbol.kind} {symbol.qualified_name} "
            f"[{verdict_key(symbol)}]: {problem}\n"
        )
        verdict = verdicts.get(verdict_key(symbol), {})
        if suggested_names := verdict.get("suggestions"):
            sys.stdout.write(_describe_fix(symbol, suggested_names[0], root))
    if not report.pending_symbols:
        return
    held = _read_held_grades(root, report.pending_symbols)
    ungraded = [s for s in report.pending_symbols if verdict_key(s) not in held]
    # One step at a time: first grades for every name, then two more for the held ones.
    symbols_to_grade = ungraded or report.pending_symbols
    pending = [
        {
            "key": verdict_key(symbol),
            **asdict(symbol),
            "usages": read_usages(root, symbol),
        }
        for symbol in symbols_to_grade
    ]
    pending_json = json.dumps(pending, indent=2)
    size = (len(pending_json), len(pending))
    if ungraded:
        worst_case = estimate_grading_tokens(*size, GRADER_COUNT)
        budget = int(os.environ.get(BUDGET_VARIABLE, DEFAULT_TOKEN_BUDGET))
        if worst_case > budget:
            # A file left from an earlier run must not be graded instead.
            pending_path.unlink(missing_ok=True)
            sys.stdout.write(_describe_over_budget(ungraded, worst_case, budget))
            return
        sys.stdout.write(
            f"{len(pending)} new names need a first grade: about "
            f"{estimate_grading_tokens(*size, 1):,} tokens, at most {worst_case:,} "
            f"(budget {budget:,}).\n"
        )
    else:
        sys.stdout.write(
            f"{len(pending)} names need two more grades: about "
            f"{estimate_grading_tokens(*size, GRADER_COUNT - 1):,} tokens.\n"
        )
    pending_path.write_text(pending_json, encoding="utf-8")
    sys.stdout.write(
        _grader_instructions(pending_path, "a" if ungraded else "bc")
        + f"{base_option}\n  git add {LEDGER_PATH}\n"
    )


def _record(
    grade_files: list[Path], symbols: list[Symbol], root: Path, ledger: Path
) -> int:
    sys.stdout.write(describe_token_usage(grade_files))
    grade_lists = [json.loads(path.read_text(encoding="utf-8")) for path in grade_files]
    verdicts = carry_over_verdicts(symbols, read_verdicts(ledger), root)
    save_reused_verdicts(symbols, verdicts, ledger)
    report = check_symbols(symbols, verdicts)
    held = _read_held_grades(root, report.pending_symbols)
    exit_code = 0
    try:
        if len(grade_lists) == 1:
            record_first_grades(grade_lists[0], report.pending_symbols, ledger, held)
        else:
            settle_held_grades(grade_lists, report.pending_symbols, ledger, held)
    except ValueError as problem:
        sys.stdout.write(f"Not recorded, grade these again: {problem}\n")
        exit_code = 1
    _git_dir_path(root, FIRST_GRADES_FILENAME).write_text(
        json.dumps(held), encoding="utf-8"
    )
    return exit_code


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check_command = commands.add_parser("check")
    check_command.add_argument("--enforce", action="store_true")
    check_command.add_argument("--since-adoption", action="store_true")
    commands.add_parser("record").add_argument("grade_files", type=Path, nargs="+")
    override_command = commands.add_parser("override")
    override_command.add_argument("key")
    override_command.add_argument("--reason", required=True)
    rename_command = commands.add_parser("rename")
    rename_command.add_argument("key")
    rename_command.add_argument("new_name")
    for command in commands.choices.values():
        command.add_argument("--base", help="check commits since this ref, not staged")
    options = parser.parse_args(arguments)
    # pre-commit sets this at pre-push to the commit the remote already has.
    base_ref = options.base or os.environ.get("PRE_COMMIT_FROM_REF")

    root = Path.cwd()
    if getattr(options, "since_adoption", False):
        base_ref = find_adoption_base(root)
    symbols = find_new_symbols(read_changes(root, base_ref))
    ledger = root / LEDGER_PATH
    exit_code = 0
    if options.command == "record":
        if len(options.grade_files) not in {1, GRADER_COUNT - 1}:
            parser.error(
                "pass the first grader's file, or the two other graders' files"
            )
        exit_code = _record(options.grade_files, symbols, root, ledger)
    if options.command in {"override", "rename"}:
        matching = [s for s in symbols if verdict_key(s) == options.key]
        if not matching:
            parser.error(f"{options.key} is not a new name")
        if options.command == "rename":
            _rename(matching[0], options.new_name, root)
        else:
            record_override(matching[0], options.reason, ledger)
        return 0
    verdicts = carry_over_verdicts(symbols, read_verdicts(ledger), root)
    is_commit_check = options.command == "check" and options.enforce and not base_ref
    if is_commit_check and save_reused_verdicts(symbols, verdicts, ledger):
        run_git(root, "add", str(LEDGER_PATH))
    report = check_symbols(symbols, verdicts)
    _write_report(report, root, base_ref, verdicts)
    if options.command == "record":
        return exit_code
    is_blocked = options.enforce and bool(report.pending_symbols or report.failures)
    return int(is_blocked)


if __name__ == "__main__":
    sys.exit(main())
