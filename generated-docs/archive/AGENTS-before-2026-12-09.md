# OMRChecker Agent Guide

OMRChecker reads scanned or phone-photographed OMR (answer) sheets and writes a CSV of answers
and scores. This repository is the v2 rewrite on `v2/core-tdd-on-master`. `origin/master` is the
v1 baseline.

Read this file first. The detailed decisions live in `ts/PORTING-DECISIONS.md`. The plan lives in
`generated-docs/PLAN.md`; cite its sections by their visible heading text (for example, **Core
pipeline**), never by file name alone.

## 1. Quick start

| Task | Command |
|------|---------|
| Install | `uv sync` |
| Run on a folder | `uv run main.py -i <input_dir> -o <output_dir>` |
| Python tests | `OMR_CHECKER_CONTAINER=true uv run pytest --cov=src --cov-fail-under=70` |
| Lint and format | `uv run ruff check .` and `uv run ruff format --check .` |
| Types | `uv run pyright` |
| All pre-commit hooks | `pre-commit run -a` |
| TypeScript port tests | `cd ts && npm test` (regenerates stale fixtures first) |
| Port preflight | `cd ts && npm run port:preflight` (every convention rule, every manifest module, one run) |
| Port generate and check | `cd ts && npm run generate`, then `npm run check:generated` |
| TypeScript lint | `cd ts && npx eslint src demo scripts && npx prettier --check src demo scripts` |
| Browser demo | `cd ts && npm run demo:build`, then serve `ts/demo` over HTTP |
| Output drift check | `scripts/verify.sh <baseline-ref>` (compares against a `git worktree` of the baseline) |

## 2. What the pipeline does

```
Input image
 -> preprocessors (CropPage, CropOnMarkers, GaussianBlur, Contrast, ...), in template order
 -> resize to templateDimensions, normalize
 -> read bubble means for each field
 -> decide answers (local and file-level thresholds)
 -> CSV (and optional debug images)
```

Key files:
- `src/entry.py`: directory loop and config loading.
- `src/core/process_sheet.py`: the one sheet pipeline used by the CLI and the HTTP server.
- `src/processors/`: preprocessors. Each one is a plugin.
- `src/algorithm/template/`: template layout and bubble detection.
- `src/schemas/`: JSON schemas and defaults. New optional keys get a default here.

Templates (`template.json`) define sheet geometry. Configs (`config.json`) tune thresholds and
outputs. Never hard-code coordinates; read them from the template.

## 3. Ground rules

1. **Python is the oracle.** The TypeScript port must reproduce the Python CSVs. The sample CSVs
   and `ts/fixtures/oracle/` are the acceptance criteria.
2. **Test first, and prove it red.** Write the failing test, watch it fail, then fix. For a bug
   fix, revert the fix once and confirm the test fails.
3. **Measure, don't guess.** Compare real values (coordinates, means, thresholds) against
   Python before theorising about causes.
4. **First divergence.** When Python and TypeScript disagree, compare stage by stage in order
   (inputs, resized image, geometry, means, decisions). Fix the first stage that differs. Do not
   patch the downstream symptom.
5. **Test the full chain from raw input.** Feeding an already-processed intermediate into the
   TypeScript path can hide the bug you are looking for.
6. **Use the Python geometry.** If Python rounds, shifts, or clamps a value, the port must do the
   same. Use the generated function; do not re-implement it.
7. **Smoke-test the browser after every bundle.** A build can succeed and still fail at load time.
8. **Ask before you skip.** Do not mark a sample `todo`, drop it from a gate, or hide it from the
   demo without asking the user.
9. **Every config flag needs a test that turns it on.**
10. **Keep the output stable.** Refactors must keep sample outputs byte-identical unless the
    change is intended and recorded in **Last verification**.
11. **Never** run `git push --force`, `reset --hard` on a shared branch, or pop `stash@{0}`.
    Never commit `outputs/`, `node_modules/`, `ts/dist/`, or model weights.
12. Do not skip git hooks on a final commit unless you record the reason in **Last verification**.
13. **Preflight before generating.** Run `npm run port:preflight` first. It lists every port-convention
 violation in the manifest in one pass, so a module is fixed once instead of one generator error at a time.
14. **numpy and cv2 go through declarations and the shim.** Point conversions use `src/utils/point_arrays.py`
 and indexing uses `src/utils/checked_access.py`. Both are registered in `REGISTERED_CALLS`. Port code never
 imports numpy for real work.
15. **A new generator construct needs a checklist row.** A new regex in `ts/scripts/generate.mjs`, or a new
 Python shape the generator accepts, gets a row in **Generator constructs checklist** in `ts/PORTING-DECISIONS.md`
 with its test.
16. **Test first in TypeScript too.** A replay or unit test is written and seen to fail before the code it covers.
 Fixtures come from Python values, not from the TypeScript output.
17. **A port keeps the wrapper's side effects.** When a caller moves from a wrapper to the ported function, check what the wrapper did besides returning values (logs, debug images). Move those to the caller and test them. `logging-in-port-scope` keeps logs out of port scope.

## 4. Commit workflow

Commits are reviewed by layer. Each layer owns a set of paths:

| Layer commit | Owns |
|---|---|
| `fix(processors,utils)` | `src/processors`, `src/utils`, their tests, shared test helpers |
| `feat(schemas)` | `src/schemas`, `src/constants`, `src/defaults` |
| `feat(detection,template)` | `src/algorithm`, convention tests (`src/tests/architecture`, including `port_preflight.py`) |
| `feat(core,cli)` | `src/core`, `src/entry.py`, sample snapshots |
| `docs,chore(scripts)` | `AGENTS.md`, `generated-docs/`, `scripts/`, config files |
| `feat(server)` | `src/server`, `Dockerfile` |
| `chore(frontend)` | `src/frontend` |
| `feat(port)` | `ts/` (TypeScript port, demo, fixtures, WASM) |
| `chore(deferred)` | unwired ML prototype (not for review) |

**Rules**
- Fold new work into the layer that owns its paths. Do not stack new commits per session.
- Fold procedure: back up first (`git branch -f backup/<name> HEAD`). For each layer, check the
  index is empty, stage that layer's paths, and create a fixup:
  `git commit --no-verify --fixup=<layer-commit-hash>`. Then run
  `GIT_SEQUENCE_EDITOR=: git rebase -i --autosquash origin/master`.
- After any fold, tag the result and check `git diff <tag> HEAD` is empty.
- Import every `src` module at each commit, and run the full suite at the `feat(core,cli)` commit
  in a `git worktree`.
- Keep the backup branch until the user confirms the result.
- Do not `SKIP=pretty-format-json` on push. Let the hook rewrite JSON, then fold it into its layer.
- Use conventional commit messages: `type(scope): summary`.

## 5. TypeScript port

Goal: the TypeScript code runs the same pipeline as Python in the browser, with no Python at
runtime.

**How it is built**
- Most port code is generated by `python2ts` from the Python modules listed in
 `ts/port_modules.json`. Generated files are `*.gen.ts`, built by `ts/scripts/generate.mjs`.
- `ts/src/` mirrors `src/`: `src/a/b.py` is generated to `ts/src/a/b.gen.ts`. Hand-written code and tests sit
 beside their module. See **TS layout mirror (2026-12-06)** in `ts/PORTING-DECISIONS.md`.
- Before writing TypeScript for a Python function, check whether the generator can produce it.
  If it cannot, change the Python shape (see **Generator-friendly Python** in `ts/PORTING-DECISIONS.md`)
  and regenerate. Do not work around the generator.
- Hand-written TypeScript is allowed only for the runtime and adapter layers. Each hand-written
  module must be listed under **Hand-written exceptions** in `ts/PORTING-DECISIONS.md`.
- cv2 calls go through `ts/src/runtime/cv2_shim.ts` only. A `Mat` created by a shim call must be created
  inside `withScope`, which frees it.
- Port-scope functions that take or return a `Mat` are listed in `MAT_VALUED_FUNCTIONS`, both in
  `src/tests/port/threshold_recorder.py` and in `ts/src/testing/replay_core.ts`. A test keeps the two lists equal.
- Each new module starts with a function-level replay: Python records values (`src/tests/port/*_fixture.py`
  or the threshold recorder), and a TypeScript test replays them. The sample gate comes after that, not before.
- A hand-written orchestrator may call generated kernels. It is listed under **Hand-written exceptions** and
  its Python counterpart is a `partial` or `todo` entry in `ts/port_inventory.json` until it is ported.
- Fixtures are regenerated when a source fingerprint changes (`ts/fixtures/.source_fingerprint`); `npm test`
  does this itself, so a stale fixture cannot pass silently.
- Generated files are never edited by hand. Each one is traced in **Generated files and cleanup (2026-12-07)**.

**Gates**
- `cd ts && npm test` replays the sample CSVs. `todo` entries in `ts/fixtures/sample_cases.json`
  are known gaps and are reported, not failed.
- `npm run check:generated` confirms the generated files match the Python.
- Retrospect every five ported modules or when the status changes, under **Retrospectives** in
  `ts/PORTING-DECISIONS.md`. Refresh the status table in section 7 from `npm test`, not from memory.

**Known gaps (checked against `npm test` on 2026-12-07)**
- JoyChopra1298 (both images) passes through the TWO_LINES path (`ts/src/processors/internal/two_lines_crop.ts`, replayed by
  `two_lines_crop.test.ts`). The `todo` markers were removed on user approval (2026-12-07, after the browser smoke test). See
  **TWO_LINES steps 4 and 5 (2026-12-07)** in `ts/PORTING-DECISIONS.md`.
- UmarFarootAPS, conditional-sets, Antibodyy (WebP) and Sandeep-1507 pass the gate.
- The custom markers path is generated (`ts/src/processors/marker_crop.gen.ts`, used by `template_sheet.ts`).
- WebP input is decoded by `ts/src/runtime/webp_gray.ts` and gated by a SHA-256 of the cv2 output.
- Colored canny in `CropPage` is refused (a test pins the refusal); it is not ported.
- `ts/src/algorithm/template/detection/bubbles_threshold/bubble_stage.ts` keeps only the OpenCV bubble means and a type
  adapter; the sheet decisions come from the generated `sheet_decisions.gen.ts` in the same folder.

## 6. Code style

- Python: Python 3.14, ruff with `select = ["ALL"]` minus `ruff.toml` ignores, line length 88,
  pyright in basic mode, plus stricter rules for `src/core` and `src/server`.
- Start each Python file with the two-line copyright and SPDX header.
- Comments: at most two lines, only for non-obvious constraints. Names should explain the code.
- TypeScript: eslint and prettier. Do not use `any` or unsafe casts. Parse CSV and JSON with
  libraries, never with regular expressions.
- Keep the footprint small. Reuse `src/utils/`, the plugin base classes, and existing registries.
- A new field detection type or preprocessor follows the existing plugin layout and is registered
 in its manager and in the schema.
- No `**kwargs` in production code, and no forwarding `*args`. Name every parameter and pass values by name.
 `*args` stays only for true variadic APIs (logging, `resize_to_shape`, `normalize`, `collect_images`, `StatsByLabel`),
 each listed with a reason in `src/tests/architecture/test_no_star_args.py`.

## 7. Status

| Area | State |
|------|-------|
| Python v2 core (CLI, server, editor) | Done; see PR [#330](https://github.com/Udayraj123/OMRChecker/pull/330) |
| TypeScript port | `npm test`: 154 pass, 0 fail, 0 todo (see section 5) |
| Browser demo | All 33 demo samples match Python CSVs in the browser (run 2026-12-08, no console errors); JoyChopra1298 scans included |

### Last verification (2026-12-07)

- The canny corner step is generated. Its diagnostics are not dropped: `log_canny_split` in `CropOnDotLines.py` logs them (see
  **Canny corner step in TypeScript (2026-12-07)** in `ts/PORTING-DECISIONS.md`).
- Intentional: control-point destinations moved into `src/utils/contour_arc.py` (see **Control-point
  destinations (2026-12-07)**). The generator reports every failing module in one run.
- Checks: `npm test` 151 pass, 0 fail, 0 todo. `npm run check:generated` 30 current.
  `npm run port:preflight` 0 violations. Full `pytest --cov=src --cov-fail-under=70`: 603 passed, 108 xfailed,
  33 snapshots passed. `ruff check` and `ruff format --check` clean. `uv run pyright` reports 0 errors.
- Python moved from 3.11 to 3.14.6 (`.python-version`, `requires-python`, ruff `target-version`, pyright `pythonVersion`).
  Direct dependencies pinned to the latest PyPI releases, including opencv-python and opencv-contrib-python 5.1.0.95,
  numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, Pillow 13.0.0, fastapi 0.165.2, pytest 9.2.0 and ruff 0.17.6.
  Transitive packages were upgraded with `uv lock --upgrade`.
- OpenCV 5.1 changed 204 image outputs (checked sheets, stack and colored debug images, share GIFs) across 31 samples. No CSV
  changed, and no exit code changed. Those 13 image-snapshot baselines were updated (`--image-snapshot-update`). Pixel changes
  are about 0.6% of the pixels on the largest case, at text and bubble edges.
- The pyright unnecessary-ignore comments are removed. The remaining ignores are the ones pyright still needs.
- npm, `ts/`: `@types/node` 26, ESLint 10 (with `@eslint/js` 10) and esbuild 0.28. The demo build no longer uses the JS `u` regex
  flag. `@lezer/python` stays at the HEAD version: 1.1.21 changed the generator output and fails `check:generated`.
  TypeScript is 6.0.3, the newest version `typescript-eslint` 8.74 accepts (`typescript < 6.1`). TypeScript 7.0.2 is installed
  as the alias `typescript-7` and checked with `npm run tsc7`. This is the side-by-side workaround from
  [typescript-eslint #12518](https://github.com/typescript-eslint/typescript-eslint/issues/12518) (closed; see #10940), because
  ESLint crashes on TypeScript 7's missing API.
- npm, `src/frontend/`: React 19 (with `@types/react` 19), Vite 8, `@vitejs/plugin-react` 6, vitest 5 and TypeScript 7.0.2. TypeScript 7
  needed `src/vite-env.d.ts` (`vite/client` types) for the CSS side-effect imports. Remaining peer warnings come from `@excalidraw`.
- Pyright errors in `CropPage.py` (`np.squeeze`) and `test_crop_on_patches_common.py` (`assert gray is not None`) were fixed in code.
- Drift against the `HEAD` worktree on Python 3.14 with OpenCV 5.1: `compared=335 differing=204 exit_code_changes=0`. These are
  the image changes above, not CSV changes.
- Browser smoke test (2026-12-07, in-app browser on a new tab at `http://127.0.0.1:8765/index.html`): the page loads, OpenCV.js
  loads, sample 1 gives 21 of 21 columns matching the Python CSV, and both JoyChopra1298 scans give 90 of 90. The page's
  "Known deviation" note said CropOnMarkers and Contrast were not ported; it was stale and is removed (see below).
  The stale note is removed from the demo's sample data (rebuilt). The console was not checked.
- All-sample drift against a `HEAD` worktree: `compared=335 differing=0 exit_code_changes=0` (run 2026-12-07; `origin/master` cannot be the baseline, see the retrospect in `ts/PORTING-DECISIONS.md`).
- Not committed. `ts/fixtures/bubble_field_types.json` is deleted in the working tree (unstaged), and the
  `ts/fixtures/images/` untracking is planned for the fold.

## 8. Host notes

- `rg` is not installed. Use the Grep tool, or `grep -rn`.
- Quote arguments that contain globs in zsh, for example `--include="*.py"`.
- Ad-hoc Python scripts need `PYTHONPATH=.`.
- A local dev container shares this checkout's `.git` and rewrites `.git/hooks`. After it runs,
  reinstall the hooks on the host: `uv run pre-commit install --hook-type pre-commit --hook-type pre-push`.
- Never sleep in the shell to wait for a process. Check its output instead.
- `uv run pyright` must report 0 errors. Pyright runs with the optional `easyocr` extra installed (`uv sync --extra easyocr`);
  a plain `uv sync` removes torch and makes pyright report missing-import errors.
