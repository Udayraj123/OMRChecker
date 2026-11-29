# OMRChecker Agent Context

Evaluate OMR sheets fast and accurately using a scanner or mobile phone.

## Overview

OMRChecker is a Python-based Optical Mark Recognition (OMR) product. This branch
contains the test-driven v2 rewrite; `origin/master` remains the v1 baseline.
See **Core pipeline** and **Build order (v2)** in the plan.

One repo, **four workstreams** — don’t mix them in one change without need:

| | Workstream | Default |
|---|------------|---------|
| **A** | Core CLI pipeline (images → CSV) | Yes — v2 starts here |
| **B** | Visual template editor | No |
| **C** | Docker / HTTP `process_sheet` API | No |
| **D** | Optional few-shot ML (geometry / field detect) | No |

Cite the plan by **section headings** only (not short codes or churning doc nicknames).

**Key capabilities (core):** scanner/mobile images, JSON templates, barcode/OCR plugins, alignment, CSV/Excel scoring, debug visuals.

## Guidelines

Follow `sdlc-context/guidelines/` for standard rules. Add project-specific rules to `sdlc-context/custom/` using prefixes like `CR-001`, `DR-001`, `PC-001`. Custom rules take precedence over standard rules.

## Product

- **Project**: OMRChecker
- **Language**: Python 3.11+
- **Repository**: Personal open-source project
- **Maintainer**: udayraj123
- **License**: MIT

## Repository Workflows

| Workflow | Command | See |
|----------|---------|-----|
| Install dependencies | `uv sync` | **Getting started** |
| Run OMR checking | `uv run main.py [-i input_dir] [-o output_dir] [-m mode]` | **Getting started** |
| Layout configuration | `uv run main.py --setLayout` | **Entry Points** |
| Run tests | `uv run pytest --cov-fail-under=70` | **Testing & Coverage** |
| Code formatting | `pre-commit run -a` | **Code Formatting** |
| Type checking | `uv run pyright` | **Type checking** |
| Linting | `uv run ruff check .` | **Code Style** |

## External Dependencies & Integrations

| Component | Purpose |
|-----------|---------|
| OpenCV (`opencv-python`, `opencv-contrib-python`) | Image processing, marker detection, alignment |
| NumPy | Numerical operations, matrix transformations |
| Pandas | Data aggregation, CSV/Excel output |
| jsonschema | Config/template validation |
| Shapely | Geometric operations, bubble detection |
| pyzbar | Barcode reading (QR codes, etc.) |
| easyocr (optional) | OCR for bubble field detection |
| Rich | Terminal output formatting |
| DotMap | Configuration object access |
| Matplotlib | Visualization, debug image generation |

## Code Review (Desk)

Follow **Review Checklist** under Guidelines. For automated review across changed files:

```bash
sdlc-review-code
```

## Core Modules

### Entry Point & Configuration
- **main.py** — CLI argument parser, invokes `src.entry.entry_point()`
- **src/entry.py** — Recursive directory processor, template/config loader, orchestrates the pipeline

### Image Processing (`src/processors/`)
Plugin-based architecture for preprocessing images:
- **CropPage**, **CropOnMarkers** — Page boundary detection and cropping
- **AutoRotate** — Automatic sheet orientation correction (angle detection via feature matching)
- **Contrast**, **Levels**, **GaussianBlur**, **MedianBlur** — Contrast adjustment and noise reduction
- **FeatureBasedAlignment** — Aligns sheets using SIFT/SURF features

### Algorithm (`src/algorithm/`)

#### Template & Layout (`src/algorithm/template/`)
- **Template** — Loads and validates template.json; holds sheet geometry (bubble positions, field layouts)
- **FieldBlock** — Represents groups of bubbles (questions, options)
- **Field** — Individual bubble position and answer mapping
- **Detection** — Detects bubble marks via threshold + morphological ops
  - **BubblesThreshold** — Adaptive thresholding to isolate marked bubbles
  - **Barcode** — QR/barcode detection and decoding
  - **OCR** — Text recognition in fields (optional, via easyocr)
- **Alignment** — Aligns detected bubbles to template layout (handles skew, rotation, scale)

#### Evaluation (`src/algorithm/evaluation/`)
- **EvaluationConfig** — Parses answer keys and scoring rules
- **evaluate_concatenated_response** — Scores responses against answer keys, applies penalties

### Schema & Configuration (`src/schemas/`)
- **template_schema.py** — Validates template.json structure (fields, bubbles, preProcessors)
- **config_schema.py** — Validates config.json (output modes, debug levels, log filters)
- **evaluation_schema.py** — Validates answer keys and evaluation rules

### Utilities (`src/utils/`)
- **image.py** — Image I/O, color space conversions, visualization
- **file.py** — File discovery, directory iteration
- **parsing.py** — Config/template file loading
- **interaction.py** — User prompts, statistics aggregation
- **logger.py** — Structured logging with level filtering
- **constants.py** — Magic constants (filenames, output modes, thresholds)

### Testing (`src/tests/`)
- **test_all_samples.py** — Integration tests for all sample OMR sheets
- Sample fixtures under `src/tests/test_samples/sample{1,2}/` with template.json + images

## Architecture

### Processing Pipeline

```
Input Image(s)
    ↓
[Preprocess: Rotate, Blur, Contrast, Crop]
    ↓
[Template Alignment: Detect bubbles → Align to layout]
    ↓
[Barcode/OCR: Optional metadata extraction]
    ↓
[Evaluation: Score responses, apply rules]
    ↓
CSV/Excel Output + Debug Visuals
```

### Configuration Hierarchy
```
template.json (parent dir)
    ├── preProcessors: [CropPage, AutoRotate, Contrast, ...]
    ├── fields: [FieldBlock definitions with bubble coords]
    ├── barcode: [optional barcode detection config]
    └── ocr: [optional OCR regions]

config.json (input dir or subdirs)
    ├── outputs: { show_image_level, show_logs_by_type, ... }
    ├── evaluation: { answer key, penalty rules, ... }
    └── [tuning overrides per directory]
```

## Key Conventions

### Template JSON Structure
Templates define OMR sheet geometry. Critical fields:
- **bubbles**: List of `[x, y, width, height]` positions (pixel coordinates)
- **fields**: Grouped bubbles with answer mappings (`"A"`, `"B"`, etc.)
- **preProcessors**: Ordered image enhancement steps (see src/processors/)

### Configuration (`config.json`)
- **show_image_level** (0–4): Debug image output verbosity; 0=none, 4=all steps
- **show_logs_by_type**: Dict of logger names → log level (INFO, DEBUG, WARN)

### Answer Key & Evaluation
Specify correct answers and scoring rules in `config.json:evaluation`:
```json
{
  "evaluation": {
    "answer_key": {"Q1": "A", "Q2": "D", ...},
    "mark_per_question": 1,
    "negative_mark": 0.25
  }
}
```

### Commit practices
Use [conventional commits](https://www.conventionalcommits.org/) (`feat`, `fix`, `chore`, `docs`, `test`, `refactor`) with a scope naming the layer, e.g. `fix(processors,utils): ...` (see **How to contribute**).

- **Review-friendly layers on `v2/core-tdd` / `v2/core-tdd-on-master`.** History is one commit per layer on base `origin/master` (was `1054c439` before the master transplant), not one per session. Fold new work into the matching layer instead of stacking commits:

  | Layer commit | Paths (production **and** that layer's tests) |
  |---|---|
  | `fix(processors,utils)` | `src/processors`, `src/utils`, `src/tests/processors`, shared test harness (`conftest.py`, `src/tests/utils.py`, fixtures helpers) |
  | `feat(schemas)` | `src/schemas` (+ folded `src/constants`/`src/defaults`), schema/evaluation config tests |
  | `feat(detection,template)` | `src/algorithm`, architecture suite, detection/evaluation unit tests |
  | `feat(core,cli)` | `src/core`, `src/entry.py`, `src/tests/core`, `samples`, sample/edge snapshots; full sample suite green from here |
  | `docs,chore(scripts)` | everything else (AGENTS.md, `generated-docs`, `scripts`, config files); `src/tests/test_docs_coverage.py` |
  | `feat(server)` | `src/server`, `src/tests/server`, `Dockerfile`, `.dockerignore` |
  | `chore(frontend)` | `src/frontend`, `src/tests/test_frontend_template_schema.py` |
  | `chore(deferred)` (last, not for review) | Unwired ML prototype (`src/ml`, scripts, tests); unfinished L-corner helper + tests |

- **Fold procedure.** Back up first (`git branch -f backup/<name> HEAD`). For each layer, start with an empty index (`git diff --cached --quiet`; `git commit` takes everything staged, so stray `git rm`s land in the first fixup), `git add -A -- <paths>`, then `git commit --no-verify --fixup=<layer-commit-hash>` (prefer the hash; `:/^feat\(core` also works as a subject regex with escaped parentheses). Tag the result, run `GIT_SEQUENCE_EDITOR=: git rebase -i --autosquash origin/master`, and require `git diff <tag> HEAD` to be empty.
- **After every rewrite:** import every `src` module at each commit, and run the full suite at the `feat(core,cli)` commit in a `git worktree`. Keep the backup branch until the user confirms, then delete temporary tags.
- **Never commit:** model weights or run outputs (`outputs/` is ignored), `node_modules`, or the user's `stash@{0}` (do not pop it onto `v2/core-tdd`).
- **Never** `git push --force`, `reset --hard` a shared branch, or skip hooks on the final commit without recording the reason in **Last verification**.
- **Do not `SKIP=pretty-format-json` on push.** The hook is `--autofix --no-sort-keys` and runs on pre-push for every JSON in the branch. Let it rewrite (wrapped arrays, non-ASCII as `\uXXXX`, notebooks), then fold into the owning layer. Exclude only JSONC (`src/frontend/tsconfig.json`, `devcontainer.json`).

### Coding practices
How v2 changes are made; the rules in **Code Style** and **New files** below say what the code looks like.

- **Test first, and prove it red.** Write the failing test, run it, then fix. For a bug fix, temporarily revert the fix and confirm the test fails with the original error before keeping both.
- **Goldens are evidence, not obstacles.** Never delete or loosen a snapshot to go green. New snapshot entries must be pure additions (`git diff` on `.ambr` shows no `-` lines); record any intentional change in **Last verification** with the exact `--snapshot-update` command.
- **Check pipeline drift on every change.** Run the all-sample comparison against a HEAD worktree (outputs and exit codes); expect `differing=0` unless the change is meant to move outputs, and then list which samples moved and why.
- **Measure, don't guess.** Calibrations (template origins, zone margins, thresholds, estimates) come from measurements on the actual images: warped-page crops with a coordinate grid, per-block shift searches (kept below half a bubble row to avoid one-row aliasing), timing runs. Check readings against ground truth read off the image, and view checked images before claiming accuracy.
- **Fix pre-existing bugs when found**, each with a test that turns the code path on (many v1 bugs lived in paths no sample enabled: `REMAP_GRIDDATA`, `save_image_metrics`, explanation CSV).
- **Behavior-preserving by default.** Refactors must keep all sample outputs byte-identical; record deliberate behavior changes (thresholds, page-area constants, error routing) in **Last verification**.
- **Small footprint.** Reuse `src/utils`, registries and plugin ABCs; delete dead code in the same change; no second pipeline, no TS/browser OMR twin, no CLI flags for behavior that belongs in JSON config.
- **Optional features stay optional.** New behavior is an optional config key with a default, off unless asked; optional dependencies (easyocr, zbar, torch) are imported lazily and tests skip without them.
- **Delegated work is verified.** Re-run a subagent's key numbers and checks before reporting them; give subagents disjoint paths and forbid git operations.
- **Finish every step green:** `uv run pytest --cov=src`, `uv run pyright`, `uv run ruff check .`, `uv run ruff format --check .`, the sample comparison; then update **Mission snapshot**, **Milestone checklist**, and **Last verification** when affected.

### Code Style
- **Line length**: 88 characters (`ruff format`, Black-compatible)
- **Linter**: ruff with `select = ["ALL"]` minus the ignores in `ruff.toml`; target Python 3.11. The whole tree passes `ruff check .` and `ruff format --check .`
- **Type checking**: pyright `basic` over `src`, `scripts`, `main.py`, `conftest.py`, plus stricter rules (parameter types, unused imports, private use) for `src/core` and `src/server`; `reportImplicitOverride` is an error
- **Pre-commit hooks**: ruff check and format on commit; pyright and the full test suite on push (`.pre-commit-config.yaml`)
- **Comments ≤ 2 lines** — Prefer intention in names (`compute_bubble_means`, not `# get means`). Comments only for non-obvious constraints (units, invariants, why-not). No narrating what the next line does; no long block essays.
- **Low code footprint** — Prefer reuse over new helpers. Before adding a function, check `src/utils/`, shared detection helpers, and existing preprocessor/detection ABCs. Cross-handler logic (ROI crop, cost estimate, metrics export shape) belongs in shared utils/protocols, not copy-pasted per `FieldDetectionType`. Prefer extending a registry entry over a new parallel path. Delete dead code in the same change when safe.

### New files

1. Start every Python file with the two-line header (ruff `CPY001` enforces the first line):
   ```python
   # Copyright (c) 2024-present Udayraj Deshmukh and other contributors
   # SPDX-License-Identifier: MIT
   ```
2. A new field detection type is a package under `src/algorithm/template/detection/<type>/` with the modules the convention suite requires (`detection`, `detection_pass`, `interpretation`, `interpretation_pass`, `interpretation_drawing`, `estimate`, `metrics`), registered in `TemplateFileRunner`. A new preprocessor subclasses `ImageTemplatePreprocessor` and is added to `PROCESSOR_MANAGER` and the template schema.
3. Annotate parameters and return types; ruff `ANN001` / `ANN201` and pyright enforce this in `src/core` and `src/server`. Mark overrides with `@override` from `typing_extensions` (3.11 has no `typing.override`); take `Self` from `typing`.
4. Raise specific errors: `InputConfigurationError` (bad template / config / evaluation input), `SchemaValidationError`, `SheetDetectionError`, `ImageReadError`, `FileNotFoundError`; `NotImplementedError` for abstract methods; builtin `ValueError` / `RuntimeError` for internal invariants. ruff `TRY002` and `BLE001` reject `raise Exception` and `except Exception`.
5. Put tests under `src/tests/` mirroring the source path (`src/core/x.py` → `src/tests/core/test_x.py`). Tests write only under `tmp_path`; copy a sample into `tmp_path` before writing JSON next to it. To keep CSV path columns stable in snapshots, run from `tmp_path` with relative paths (see `src/tests/__fixtures__/run_sample.py`). New config flags need a test that turns them on.
6. No new required keys in sample JSON; new behavior is an optional `config.json` key with a default in `src/schemas/defaults/`.
7. No commented-out code (ruff `ERA001`); `# noqa` goes on the offending line with the rule code, never as a file-wide `# ruff: noqa` inside a function.

### Agent change checklist (footprint)
1. Can an existing util/ABC/registry absorb this? If yes, extend it.
2. Does a new file mirror an existing plugin layout (`detection/<type>/…`)? Keep the same contract.
3. Are names ≥2 words with an allowlisted verb? Does the name replace a comment?
4. Would samples need new required JSON keys? If yes, redesign as optional `config.json` / hooks.
5. Avoid second pipelines, intermediate persist schemas, and dual TS ports.

### Testing & Coverage
- **Framework**: pytest
- **Minimum coverage**: 70%
- **Command**: `uv run pytest --cov-fail-under=70`
- **v2:** convention tests + sample/snapshot baselines are the progress bar (see **V2 progress tracking** below). Land convention tests early; do not defer them.

## V2 progress tracking

**Agents: keep this section current.** After each meaningful step, update status, last commands run, expected vs actual, and the next command. New sessions resume from this section.

### Mission snapshot

| Field | Value |
|-------|--------|
| Goal | Ship the v2 Core, API, and editor behind preserved v1 baselines |
| Strategy | Test-driven rewrite with convention tests and sample-output comparisons |
| Current milestone | Release candidate pushed to [PR #330](https://github.com/Udayraj123/OMRChecker/pull/330) |
| Branch | `v2/core-tdd-on-master` (PR candidate); `v2/core-tdd` still at `c6acb662` |
| History | 8 reviewable path-owned commits on `origin/master` (7 production/release layers + `chore(deferred)`) |
| Blocked on | GitHub API authentication to synchronize the PR title/body, then CI and review |

### Baseline commands (output comparison)

Run from repo root after `uv sync --extra easyocr` (plus `apt install libzbar0` for the QR sample). Prefer these for drift checks; **update this subsection** if paths or flags change.

Root `conftest.py` sets `OMR_CHECKER_CONTAINER=true` (skips OpenCV GUI; matches CI), so plain `uv run pytest` works. `scripts/verify.sh [baseline-ref]` runs pytest with coverage, pyright, `ruff check .`, `ruff format --check .` and, given a ref, the all-sample comparison against a worktree of it.

| Check | Command | Expected |
|-------|---------|----------|
| Everything below except smoke | `scripts/verify.sh <baseline-ref>` | Each step passes; sample compare as in the all-sample row |
| Smoke sample | `uv run main.py -i samples/1-mobile-camera -o outputs/agent-smoke/1-mobile-camera` | Exit 0; CSV under that output dir; no crash |
| Full pytest + coverage | `OMR_CHECKER_CONTAINER=true uv run pytest --cov=src --cov-fail-under=70` | All passed; coverage ≥ 70% |
| Sample CSV snapshots | `uv run pytest src/tests/test_all_samples.py -q` | All passed; the OCR / QR samples skip without easyocr / native zbar |
| All-sample output diff | `uv run python scripts/compare_sample_outputs.py run <root>` on the baseline tree (a `git worktree`) and on the working tree, then `... compare <baseline_root> <working_root>` | `exit_code_changes=0 differing=0` unless **Last verification** records an intentional change; `failing_samples=0` with easyocr and zbar installed |
| Edge cases | `OMR_CHECKER_CONTAINER=true uv run pytest src/tests/test_edge_cases.py -q` | Prefer all passed |
| Image snapshots (subset) | Included in `test_all_samples` where `image_snapshot` is used | Expect files under `src/tests/__image_snapshots__/`; update only with `--image-snapshot-update` when intentional |
| Lint and format | `uv run ruff check .` and `uv run ruff format --check .` | Exit 0 |
| Types | `uv run pyright` | 0 errors, 0 warnings over about 200 files |
| Convention suite | `OMR_CHECKER_CONTAINER=true uv run pytest src/tests/architecture/ -q` | Production plugins green; bad-fixture meta-test proves red |

**Sample template variants:** `warp-on-points/template-*.json` are not run by tests except `template-remap.json` (edge case for `REMAP_GRIDDATA`); the inaccurate-areas, stretched-point and remap variants read inaccurately by design.

**Snapshot / baseline policy:** Do not delete goldens to pass. Intentional bumps
require a dated note in **Last verification** (why + exact refresh command).

### Convention tests (implemented)

Target package: `src/tests/architecture/`.

| Suite | Asserts |
|-------|---------|
| Plugin layout | Each `FieldDetectionType` has the shared detection plugin file layout |
| Contracts | Runners/passes subclass required ABCs / protocols |
| Naming | No single-letter public names; allowlisted verbs; ≥2-word constants/methods |
| Registry parity | Constants ↔ schema ↔ layout ↔ runners (± estimate/metrics providers) |

The suite includes deliberate bad fixtures that prove each convention fails red.

### Milestone checklist

| # | Milestone | Status | Notes |
|---|-----------|--------|-------|
| 0 | Document + run baselines; record results here | Done | Ambient 7 sample failures + missing `__image_snapshots__/`; coverage 70.53% |
| 1 | Convention test suite green + bad-fixture red | Done | 13 passed; bad fixture asserts red via meta-tests |
| 2 | `SheetResult` + `process_sheet` on rewritten Core path | Done | `src/core/`; unit tests green |
| 3 | Directory CLI uses `process_sheet`; sample baselines green | Done | Per-file template copy (parallel-safe), typed `SheetDetectionError`, loop split into log / export / record; full suite green |
| 4 | Metrics / estimate registries | Done | `estimate.py` + `metrics.py` per plugin, registered on `TemplateFileRunner`; `outputs.show_run_estimate`; confidence + image metrics go through `FieldTypeMetrics` |
| 5 | HTTP/Docker thin adapter | Done | `src/server/app.py`: `POST /process-sheet` over `process_sheet` in a temporary directory, assets uploaded alongside, 400 / 504 mapping; Dockerfile serves it. Usage in `docs/v2/User-Guide.md` |
| 6 | Editor on production template JSON | Done | Backend `/template/*` + frontend on production schema; Codespaces demo autostart; Colab; **Getting started** / **Try it online** |
| 7 | Optional ML geometry corrector prototype | Prototype measured, not wired in | `src/ml/` + two scripts, outside the pipeline; on 50 held-out pages it lifts fully correct sheets 48% → 54% (1% drift), too little to justify integration |
| 8 | Productization and release preparation | Done | Actionable diagnoses, estimate API, bounded uploads, Compose stack, editor process panel, documentation cleanup, and 8-layer review history |

### Completed work summary

- **Foundation:** convention, schema, plugin-contract, registry-parity, naming, and bad-fixture tests are enforced from the first applicable layer.
- **Core:** `process_sheet`, typed results/errors, deterministic parallel directory processing, evaluation, PDF/RTL input, metrics, estimates, diagnostics, watermarks, and share GIFs use one production pipeline.
- **Adapters:** the CLI, HTTP server, Docker image, Compose stack, and editor process panel remain thin adapters over Core; uploads are bounded and uniquely named.
- **Template tooling:** production-schema preview, generation, reference attachment, estimates, block-parametric editing, Codespaces, and Colab flows are covered.
- **Quality:** sample outputs and exit codes are compared; goldens are preserved; pyright, ruff, formatting, MkDocs strict mode, frontend tests/typecheck/build, and architecture checks are CI-gated.
- **Optional ML:** the held-out geometry prototype improved fully correct sheets only from 48% to 54% at 1% drift, so it remains unwired in `chore(deferred)`.
- **Release shape:** changes are folded into 8 path-owned review commits on `origin/master`; transient worktrees, backup branches, and temporary tags have been removed.

### Last verification (edit in place)

| Field | Value |
|-------|--------|
| Date | 2026-12-02 |
| Commands run | Folded checked-sheet + demo gaps into 8 layers; import audit on every commit; full pytest at `feat(core,cli)` worktree; `./scripts/devcontainer_ready.sh`; server + frontend smoke at HEAD |
| Result | Exactly 8 noreply commits; tree equals `pre-fold-checked-sheet-and-demo-gaps`; imports clean at every layer; core suite 274 passed / 89.44% coverage; demo proxy returns JSON; process returns checked PNG |
| Drift vs snapshots | None; no snapshots changed |
| Next command for new agent | Push with force-with-lease only when asked; keep `backup/checked-sheet-and-demo-gaps` until confirmed |

## Agent working rules (lessons from v2 sessions)

- **Check exit codes, not just output bytes.** Two crashed runs produce identical partial outputs; `scripts/compare_sample_outputs.py` records and compares exit codes.
- **Never run an edit and the command that checks it in the same parallel tool batch.** Tools in one batch run concurrently; this produced both a false pass and a false failure, and a commit that missed an edit.
- **Verify subagent claims before repeating them.** Re-run the command or read the file; a subagent report once described a missing CSV column that existed.
- **Every config flag needs a test that turns it on.** `save_image_metrics` was broken three ways for two years because only one crashing sample enabled it.
- **Compare against a `git worktree` of the baseline ref, not `git stash`.** `stash@{0}` holds unrelated work and must not be popped onto `v2/core-tdd`.
- **Never combine `RUF100` with `--select`.** With a narrowed rule set every other code looks unused, so `RUF100` strips valid `noqa` markers; run `ruff check --fix` without `--select` when `RUF100` is involved, and check `git diff | grep -i noqa` afterwards.
- **`pretty-format-json` on a new-branch push touches every JSON vs `origin`.** Compact one-line arrays and `·` become multi-line / `\u00b7`. Fold those files; skipping the hook only defers the same rewrite.
- **`ruff format` moves trailing comments when it wraps a call**, so a `# pyright: ignore[...]` can land on the wrong argument; rerun pyright after formatting.
- **Normalize volatile names when diffing outputs:** `Results_<HOUR>.csv` changes with the clock; sample images in an `images/` subfolder put outputs under `<out>/images/`.
- **Host quirks:** `rg` is not installed (use `grep -rn` or the Grep tool); zsh expands unquoted globs such as `--include=*.py`; ad-hoc scripts need `PYTHONPATH=.`; easyocr (CPU torch) and native zbar are installed, no GPU. Installing easyocr pulls `opencv-python-headless`, blocked by the uv override in `pyproject.toml`; if `cv2` loses `img_hash`, reinstall `opencv-contrib-python` with `--no-deps`.
- **A file-wide `# ruff: noqa:` inside a function suppresses for the whole file**; moving or deleting that function surfaces old findings elsewhere. Replace it with per-line `# noqa:` on the functions that need it.
- **A local dev container shares this checkout's `.git`.** Its `postStartCommand` (`pre-commit install`) rewrites `.git/hooks` to the container's Python; afterwards run `uv run pre-commit install --hook-type pre-commit --hook-type pre-push` on the host.
- **Long-running callers expose leaks the CLI hides.** Check `/proc/self/fd` (or `ResourceWarning`s) when code that ran once per directory starts running once per request.

## Anti-Patterns

- **Do not** hardcode bubble coordinates; use template.json
- **Do not** skip preprocessor plugins; always validate preProcessor order (rotation before alignment)
- **Do not** assume fixed image resolution; use template-relative coordinates
- **Do not** catch all exceptions; BLE rule enforces specific exception types
- **Do not** use wildcard imports; FA rule enforces `from __future__ import annotations`
- **Do not** skip pre-commit checks; enforce locally and in CI
- **Do not** write multi-paragraph comments or restate the function name in a comment
- **Do not** duplicate handler logic that belongs in a shared util or protocol
- **Do not** add CLI flags for behavior that belongs in `config.json` / `template.json` / `evaluation.json`

## Design direction

- Plan: cite by section headings only (**Core pipeline**, **Build order (v2)**, …).  
- New agents start from **V2 progress tracking** in this file.
- Keep **Mission snapshot** and **Last verification** current after meaningful changes.

**Optional ML:** few-shot geometry corrector or field detector — not bubble classifiers.  
**v2:** rewrite behind tests; convention tests from day one.

## Entry Points

- **CLI**: `python3 main.py [--setLayout] [-i input_dir] [-o output_dir] [-m mode]`
- **Python**: `from src.entry import entry_point; entry_point(Path("inputs"), args_dict)`

## Output Modes

| Mode | Purpose |
|------|---------|
| `default` | Standard OMR evaluation, CSV output |
| `setLayout` | Interactive template layout editor |
| `moderation` | Alternative evaluation mode |

## Troubleshooting

**Sheet alignment fails**: Adjust preProcessor order or bubble thresholds in config.json (show_image_level=4 shows debug steps).
**Missing dependencies on Linux**: Install OpenCV build deps (see **Getting started**).
**Test coverage drops**: Add tests under **Testing & Coverage**.
