# OMRChecker Agent Guide

OMRChecker reads scanned or phone-photographed OMR sheets and writes a CSV of answers and scores.
This repository is the v2 rewrite on `v2/core-tdd-on-master`. `origin/master` is the v1 baseline.

Design: `generated-docs/PLAN.md` (cite sections by their visible heading, e.g. **Core pipeline**).
Port decisions, status and known gaps: `ts/PORTING-DECISIONS.md`. Port guide: `ts/PORTING.md`.

Factory3d / metrics replay notes (v2 docs). **Purpose:** fast debugging of OMR
accuracy and confidence tuning (not a second product UI). Live UI:
`docs/v2/factory3d-app` (Vite, React, react-three-fiber, strict TS; prefer `:8765`). Devcontainer/Codespaces:
`OMR_FACTORY3D_DEMO=1` (default) runs `./scripts/run_factory3d_demo.sh` on
post-start → forwarded **8765**; template editor stays on **5173**, Pyodide
on **4173**. Set `OMR_FACTORY3D_DEMO=0` to skip the plant autostart.

When changing factory3d code (`docs/v2/factory3d-app/src/`; notes in `docs/v2/factory3d/`),
**refactor first as needed** — extract helpers, fix adjacent brittle structure,
then apply the feature/bugfix. Do not leave one-off hardcodes next to the
change when a small shared helper is the clear next step.

- Accumulate pattern (emit → host → paint): `docs/v2/factory3d/accumulate-pattern.md`
- Kind tracks → collector merge: `docs/v2/factory3d/kind-tracks.md`
- Detect fill% / blackness confidence: `docs/v2/factory3d/detect-confidence.md`
- FE latch (presentation hold for PassPlan / DetectRendezvous): `docs/v2/factory3d/fe-latch.md`
- Mid-debug save vs factory preview: `docs/v2/factory3d/mid-debug-deprecation.md`
- Metrics + Field Pass plan: `docs/v2/Metrics-Field-Pass-Plan.md`

## 1. Commands

| Task | Command |
|------|---------|
| Install | `uv sync` (add `--extra easyocr` for pyright) |
| Run on a folder | `uv run main.py -i <input_dir> -o <output_dir>` |
| Python tests | `OMR_CHECKER_CONTAINER=true uv run pytest --cov=src --cov-fail-under=70` |
| Lint and types | `uv run ruff check .`, `uv run ruff format --check .`, `uv run pyright` |
| Pre-commit | `pre-commit run -a` |
| TypeScript tests | `cd ts && npm test` (regenerates stale fixtures first) |
| Port generate and check | `cd ts && npm run generate`, then `npm run check:generated` |
| Port preflight | `cd ts && npm run port:preflight` (run before generating) |
| TypeScript lint | `cd ts && npx eslint src demo scripts && npx prettier --check src demo scripts` |
| Browser demo | `cd ts && npm run demo:build`, then serve `ts/demo` over HTTP |
| TypeScript CI | `.github/workflows/ts-port.yml` runs preflight, `check:generated`, `npm test`, lint and the demo build. The Python workflow does not cover `ts/`. |
| Rebuild the wasm decoders | `ts/wasm/jpeg_gray/build_jpeg_gray.sh`, `ts/wasm/webp_gray/build_webp_gray.sh` (pinned inputs; needs emscripten 7.0.3 and cmake on PATH). Then run the decoder tests. |

## 2. Pipeline

```
Input image -> preprocessors (template order) -> resize to templateDimensions, normalize
-> bubble means per field -> decisions (local and file-level thresholds) -> CSV (and debug images)
```

- `src/entry.py`: directory loop and config loading.
- `src/core/process_sheet.py`: the one sheet pipeline, used by the CLI and the HTTP server.
- `src/processors/`: preprocessors, each a plugin.
- `src/algorithm/template/`: template layout and bubble detection.
- `src/schemas/`: JSON schemas and defaults. A new optional key gets a default here.

Templates (`template.json`) define geometry; configs (`config.json`) tune thresholds and outputs.
Never hard-code coordinates; read them from the template.

## 3. Ground rules

1. **Python is the oracle.** Its output is the ground truth for the TypeScript port. A naive baseline
   (for example one global threshold) is a comparison to explain, not a reference to match.
2. **Test first, and see it fail.** For a bug fix, revert the fix once and confirm the test fails.
3. **Measure, don't guess.** Compare real values (coordinates, means, thresholds) with Python first.
4. **First divergence.** Compare stage by stage (inputs, resized image, geometry, means, decisions) and
   fix the first stage that differs. Do not patch the downstream symptom.
5. **Test from raw input.** An already-processed intermediate can hide the bug you are looking for.
6. **Use Python's geometry.** If Python rounds, shifts or clamps, the port does the same, through the
   generated function.
7. **Smoke-test the browser after every bundle.** A build can succeed and still fail at load time.
8. **Ask before you skip.** Do not mark a sample `todo`, drop it from a gate, or hide it from the demo
   without asking.
9. **Every config flag needs a test that turns it on.**
10. **Keep the output stable.** Intended output changes are recorded in `ts/PORTING-DECISIONS.md`.
11. **Never** run `git push --force`, `reset --hard` on a shared branch, or pop `stash@{0}`. Never commit
    `outputs/`, `node_modules/`, `ts/dist/` or model weights.
12. Do not skip git hooks on a final commit unless the reason is recorded.
13. Run `npm run port:preflight` before generating.
14. numpy and cv2 go through the declared shim (`src/utils/point_arrays.py`, `src/utils/checked_access.py`).
15. A new generator construct needs a row in **Generator constructs checklist** (`ts/PORTING-DECISIONS.md`)
    and a test.
16. Test first in TypeScript too. Fixtures come from Python values, not from TypeScript output.
17. A port keeps the wrapper's side effects (logs, debug images), moved to the caller and tested there.

## 4. Commits

Commits are reviewed by layer. Fold new work into the layer that owns its paths:

| Layer commit | Owns |
|---|---|
| `fix(processors,utils)` | `src/processors`, `src/utils`, their tests |
| `feat(schemas)` | `src/schemas`, `src/constants`, `src/defaults` |
| `feat(detection,template)` | `src/algorithm` (incl. `detection/schedule/`), convention tests |
| `feat(core,cli)` | `src/core` (incl. `metrics/`, `run_log/`), `src/visualizers/`, `src/entry.py`, sample snapshots |
| `docs,chore(scripts)` | `AGENTS.md`, `generated-docs/`, `scripts/`, config files |
| `feat(server)` | `src/server`, `Dockerfile` |
| `chore(frontend)` | `src/frontend` |
| `feat(port)` | `ts/`, `src/tests/port/`, `.github/workflows/ts-port.yml` |
| `chore(deferred)` | the unwired ML prototype |

Fold: back up the branch, stage one layer's paths, `git commit --no-verify --fixup=<layer-commit>`, then
`GIT_SEQUENCE_EDITOR=: git rebase -i --autosquash origin/master`. Tag the result and check that the diff
from the tag is empty. Keep the backup branch until the user confirms. Use conventional commit messages.

- `python scripts/fold_into_layers.py` does this for staged changes: backup branch, one fixup per owning
  layer, identical-tree check. A new file needs `--into PATH=SUBJECT_PREFIX`.
- `python -m src.tests.architecture.rename_batch` renames the staged names that failed the naming judge
  (`--base origin/master`: the whole branch). Dry run until `--write`; `--use QUALIFIED_NAME=NEW_NAME`
  overrides a suggestion.

## 5. TypeScript port

- Most port code is generated by `python2ts` from the modules in `ts/port_modules.json`, into `*.gen.ts`
  (`ts/scripts/generate.mjs`). Never edit generated files by hand. If the generator cannot produce a
  construct, change the Python shape and regenerate.
- Hand-written code is limited to the runtime and adapter layers. Each one is listed under
  **Hand-written exceptions** in `ts/PORTING-DECISIONS.md`.
- cv2 calls go through `ts/src/runtime/cv2_shim.ts`. A `Mat` created by a shim call lives inside `withScope`.
  Exception: the JPEG and WebP decoders (`ts/src/runtime/jpeg_gray.ts`, `webp_gray.ts`) create `Mat`s and call
  OpenCV.js `cvtColor` directly. Keep new decode code in those modules, not in the sheet chain.
- `ts/wasm/*/*.wasm` and their `*.mjs` glue are tracked on purpose: emscripten is not installed in CI, and the
  tests and demo need them. Rebuild them with the pinned scripts; never delete them as build output.
- Sample gate: `ts/fixtures/sample_cases.json`. A `todo` entry is a known gap, reported and never failed.
- Inventory: `ts/port_inventory.json` (`todo`, `partial`, `ported`, `exported`, `blocked`, `out_of_scope`;
  a `partial` or `out_of_scope` entry needs a reason).

## 6. Code style

- Python 3.14, ruff (`select = ["ALL"]`), line length 88, pyright basic plus stricter rules for
  `src/core` and `src/server`. Each file starts with the copyright and SPDX header.
- TypeScript: eslint and prettier. No `any` or unsafe casts. Parse CSV and JSON with libraries.
- No `**kwargs` in production code, and no forwarding `*args`.
- Comments: at most two lines, only for non-obvious constraints. Names explain the code.

## 7. Host notes

- `rg` is not installed; use the Grep tool or `grep -rn`.
- Quote zsh arguments that contain globs, e.g. `--include="*.py"`.
- Ad hoc Python scripts need `PYTHONPATH=.`.
- Never sleep in the shell to wait for a process. Check its output instead.
- A process that must outlive a shell call is started with `setsid nohup ... < /dev/null &`.
- emscripten (emsdk) is not in the repo. Put it on PATH with `source <emsdk>/emsdk_env.sh` before a wasm rebuild.
- Headless runs: anything that imports cv2 outside pytest needs `QT_QPA_PLATFORM=offscreen` (and
  `OMR_CHECKER_CONTAINER=true`) when there is no display, or it aborts with a Qt "xcb" error.
  `scripts/export_factory_traces.py` sets both itself.
- Browser smoke test of a built plant: serve it (`cd docs/v2/factory3d-app && npm run build && npx vite preview --port 4799`),
  then `npm run factory3d:smoke -- http://127.0.0.1:4799/` (needs the Playwright headless shell or `CHROME_BIN`).
- Refresh factory traces with `PYTHONPATH=. uv run python scripts/export_factory_traces.py`. It takes
  about 3 minutes, so run it in the background. It rewrites every sample, `catalog.json` and the host
  bundle together. Event order, `run_id`, `ts` and durations change on every run, so judge the result
  by content (event counts, per-field means), not by the line diff.
- The full Python suite takes about 70 seconds; run it in the background rather than under a short
  shell timeout. `pre-commit` is not on PATH: use `uv run pre-commit run --files <paths>`. The
  `pretty-format-json` hook rewrites files on its first failing pass; run it again until it passes.
- Pyright needs the `easyocr` extra; a plain `uv sync` removes torch and makes pyright report missing imports.
