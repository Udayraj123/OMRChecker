# Naming judge

## Goal

No new name lands unless it has a recorded verdict showing that a reader who did not write it
can tell what it means from its local context. Existing names are grandfathered.

Casing, class word counts, verb-first methods and constant shape stay in
`src/tests/architecture/test_naming.py`. The judge covers meaning.

## Flow

1. A script lists the symbols that are new in the staged files compared with `HEAD`.
2. Fixed checks run first (banned vague names, allowed short names).
3. A name without a verdict fails the hook. The script writes a pending file with each name's
   context and tells the running AI how to grade it, preferably in a fresh subagent.
4. The AI submits a level per criterion (`rubric.md`) with a reason, and a better name for a
   failure. The script validates them, computes the score and appends to a tracked verdict file.
   Verdicts are keyed on kind, path, qualified name and rubric version.
   When an owner is renamed or a file moves, the grade is reused, and the commit hook saves and
   stages it under the new name.
5. Each new name must pass on its own. The author renames it or overrides it with a reason.

At pre-push the same check reads saved verdicts for the pushed commits and only warns, because
layer folds commit with `--no-verify`. A commit hook compares with `HEAD` only, and
`pre-commit run --all-files` in CI has nothing staged. So a separate CI step checks everything
since the commit before the verdict file was added (`--since-adoption`). It warns and does not
fail the build. That step needs a full clone.

The `comment-length` hook (`comment_length.py`) uses no AI. It blocks a commit that adds or edits
a comment block over two lines, in the same files; untouched long comments are left alone.

## How the AI gives its judgement

The hook calls no model. It exits non-zero and prints the commands to run, and the AI agent (or
person) that ran `git commit` runs them. Each command starts the `naming-grader` agent
(`.claude/agents/naming-grader.md`) headless, with only file read and write tools. It needs the
`claude` CLI, signed in.

1. One grader grades every pending name. `naming_judge record <a.json>` saves the clear passes
   (score 80 or more) and holds the rest.
2. Two more graders grade only the held names. `naming_judge record <b.json> <c.json>` saves the
   median of the three.
3. `git add` the verdict file and commit again.

Each command also saves the `claude -p` usage report beside its grades, and `record` prints the
tokens and cost from it. Graders run any other way report nothing.

## Re-runs

Nothing is graded twice:

- A saved verdict is reused, whether it passed or failed.
- First grades of held names are kept in the git directory, and a second first grade is ignored.
- `record` saves every valid grade. Stale names are ignored, and only invalid ones are graded again.
- Renaming only the owner (a function's parameters, a class's attributes) or moving a file keeps the
  verdict.

A new rubric version asks for new grades.

## One grader first

Simulated on the nine saved rubric 2 runs of the 52 calibration names:

| Clear pass at | Names sent to two more | Passed although the median of three fails | Differ between two gradings |
|---|---|---|---|
| 60 | 21 | 1.22 | 2.81 |
| 75 | 28 | 0.44 | 2.74 |
| 80 | 28 | 0.11 | 2.22 |
| always three | 52 | 0 | 2.0 |

On real code, 67 of the 374 bubble-threshold names scored under 80 (18%).

## Suggestions and renaming

A failure lists up to five names, the ones more graders offered first. When a token-level rename
cannot change behaviour, the report also prints a `naming_judge rename <key> <new_name>` command.
It edits the working tree only, and the new name is graded at the next commit. It refuses when the
word is defined twice, sits in a string or outside Python, is used as someone else's attribute or
keyword, or the new name is taken.

## Word lists

- `rubric.md`, "Project words": the domain words graders treat as the repo's own.
- `naming_judge.py`: `CONVENTIONAL_SHORT_NAMES` pass without a grade; `BANNED_NAMES` always fail.

## Cost

Measured on the same 48 names, per grader:

| Setup | Tokens (final context) | Names under 80 |
|---|---|---|
| General subagent | 78,000 | 5 to 12 |
| `naming-grader`, headless | about 38,000 | 8 |
| One `claude -p` call without tools (not used) | about 30,000 | not compared |

A later run of the new flow on 64 names used 47,257 tokens for the first grader, which settled 53,
and about 17,100 for each of two more on the other 11: about 81,500 in total.

The hook estimates one grader as `10,000 + pending characters / 2 + 90 x names`, fitted to the three
`naming-grader` sizes above (11, 48 and 64 names). It blocks when three graders on every name would
exceed `NAMING_JUDGE_TOKEN_BUDGET` (default 150,000, about 65 names), writes no pending file, lists
the files with the most new names and leaves the decision to the user. It cannot see what was spent.

## Scope

Classes, functions, parameters, attributes and module constants. Local variables come later.
Test function names, their parameters, pytest's built-in fixtures and `@override`
methods are exempt.

TypeScript: hand-written `.ts` and `.mjs` under `ts/`, not `*.gen.ts`, `*.d.ts` or `ts/wasm/`.
`ts/scripts/list_symbols.mjs` lists the names with the TypeScript compiler, so the hook needs
`npm ci` in `ts/` when TypeScript files change. Interfaces, type aliases and enums count as
classes. Locals, destructured bindings, inline callback parameters and `override` members are
exempt. Renaming is by hand.

Not covered: `src/frontend` and `docs/v2/factory3d-app`. To add one, extend `is_judged_path`.

## Limits

A git hook cannot prove who graded a name or who approved an override. Overrides are for the
repository owner.

## Status

1. Extractor (`src/tests/architecture/new_symbols.py`): done.
2. Rubric and calibration: one run without labels (below). `calibration.md` still awaits labels.
3. Gate (`naming_judge.py`): done. It runs at pre-push on the commits being pushed, and
   warns in CI.
4. Blocking at commit: done, for Python and the hand-written TypeScript under `ts/`.

## Calibration run 1 (rubric version 1, no human labels)

Three fresh subagents graded the 52 examples from the snippets alone. The answer key (15 worsened
names) stood in for labels, which only shows that the judge separates obvious cases.

| Pass score | Worsened names failed | Original names failed | Names whose result differed between runs |
|---|---|---|---|
| 50 | 13 of 15 | 5 of 37 | 4 |
| 70 | 14 of 15 | 15 of 37 | 4 |
| 75 | 15 of 15 | 16 of 37 | 4 |

Scores were identical across the three runs for 34 names, within 10 points for 43, and more than
20 points apart for 6 (at most 42). The pass score stays at 70 until the owner labels
`calibration.md`.

## Decisions taken while building

- The verdict key is rubric version, kind, path and qualified name. The body is left out, so
  editing it does not ask for a new grade.
- The pending file lives in the git directory, so it is never committed.
- The commit hook blocks (`--enforce`); the push hook warns.

## Calibration run 2 (rubric version 2, usage lines, labels by Claude)

`labels_by_claude.csv` marks 17 names bad and 35 good. Claude wrote it after seeing the answer key
and the run 1 grades, so it is not an independent check.

| Rubric | Pass score | Bad names failed | Good names failed | Results that differed between runs |
|---|---|---|---|---|
| 1 | 70 | 16 of 17 | 13 of 35 | 4 |
| 2 | 70 | 16 of 17 | 12 of 35 | 11 |
| 2 | 60 | 16 of 17 | 5 of 35 | 7 |

The pass score is now 60. Version 2 scores vary more between runs (14 names more than 20 points
apart, against 6), so the hook stays warn-only.

## Rename pass 1

Renamed: `FieldMeans.values` to `bubble_values`, `ContourSplit.nearest` to `nearest_edges`,
`BubbleMarkClarity.side`/`clarity` to `mark_state`/`threshold_clarity`,
`insert_file_level_aggregates` to `merge_file_level_aggregates`,
`parse_result_to_standard_form` to `parse_result_to_candidate`, `_jumps` to `_find_gap_jumps`,
`_num` to `_read_float_setting`, `_MAX_MEAN` to `_MAX_GRAY_LEVEL`, `cnts` to `find_result`.

These were picked by hand from weak-looking names; the rest of the code has not been graded.
CSV, JSON, config and event keys are unchanged.

## Median grading

`record` takes three grade files and keeps the median level of each criterion.

Measured with rubric 2 on the 52 calibration names (9 single graders, 3 medians of three):

| | Single grader | Median of three |
|---|---|---|
| Results that differ between two gradings | 3.7 | 2.0 |
| Names that change across three gradings | 5.6 | 3 |
| Mean score difference | 6.2 | 3.4 |
| Good names failed (of 35, Claude's labels) | 5.1 | 5.3 |

On this basis the commit hook blocks. Pre-push only warns.

## Remaining rename work

`detection/bubbles_threshold` and `detection/base` have been graded as whole folders. The rest of
`src` (about 4,300 names, tests excluded) has not.

## Rename pass 2: bubbles_threshold

374 names graded once; 36 failed; two more graders on those confirmed 24. The renames are in the
branch diff. Not renamed, on purpose:

- `item_reference`, `max_jump`, `global_max_jump`, `FALLBACK_LOOSENESS`: used by
  `signals/bubbles.py` or close to it, which had uncommitted edits elsewhere.
- `FieldDecision.value`, `SheetDecisions.fields`, `GlobalThreshold.low`/`high`/`debug_threshold`,
  `GapJump.base`, `outlier_threshold`, `fallback_max_jump`: read by hand-written TypeScript or
  widely shared.
- `field_bubble_means_std`: also a dictionary key.

## Rename pass 3: detection/base

228 names graded once, 28 sent to two more graders, 11 failed by the median: about 186,000 tokens.
Renamed: `insert_field_level_aggregates`, `insert_directory_level_aggregates` and
`insert_field_level_confidence_metrics` to `merge_*`, `rotated_rectangle` to `polygon_points`,
`is_null` to `is_text_missing`, `get_value` to `get_detected_text`, and the
`get_field_interpretation` parameter `file_level_aggregates` to
`file_level_interpretation_aggregates`.

Not renamed, on purpose:

- `is_attempted` (two findings): also a key in saved output and shared by every subclass.
- `marked_image`: one name used across the drawing modules.
