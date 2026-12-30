# Porting checklist for agents

Python is the reference. `ts/` is generated from Python and never hand-edited.
Read this page before changing any module listed in `ts/port_modules.json`
or any file under `src/tests/port/` or `src/tests/architecture/`.

## Which code is ported

- Modules in `ts/port_modules.json` are transpiled by python2ts 1.4.3 into `ts/src/*.gen.ts`.
  Only these, and the modules in `PORT_SCOPE_MODULES` (`src/tests/architecture/port_conventions.py`), are checked.
- Everything else (OpenCV pipeline, I/O, CLI, server) stays Python-only. Do not port it.
- Runtime: `py_runtime.ts` delegates `range`, `zip`, `slice` to the `pythonlib` package (exact pin). The other helpers stay hand-written; see the heading **Port decisions log (2026-12-03)** in `ts/PORTING-DECISIONS.md`.
- Replay report: `node scripts/replay_report.mjs` (after `npm test`) then `uv run python scripts/plot_ts_replay.py`.
- Ported: `thresholds.py`, the field-type dispatch name mapping (`dispatch.py`), the layout geometry (`layout_geometry.py`), the corner geometry, and the field-range parser (`src/utils/field_string.py`). `ts/src/template_loader.ts` is hand-written composition of those generated modules.
  Planned but not ported: the other bubble modules. The layout classes (`Field`, `ScanBox`, `FieldBlock`) stay Python: they hold OpenCV drawing objects and the `TemplateFileRunner` registry, which python2ts cannot carry.

## When you change a ported Python module

1. Keep the port-scope rules. Run `uv run pytest src/tests/architecture -q`.
   A failure names the rule and the fix (see the table below).
2. Regenerate: `cd ts && npm run generate`. Never edit `ts/src/*.gen.ts` by hand.
3. Refresh the replay fixtures and run the TS gate:
   `OMR_CHECKER_CONTAINER=true uv run pytest src/tests/port -q` (it regenerates the fixtures and runs `npm test`).
4. Check the drift gate: `cd ts && npm run check:generated`.
5. Run sample parity against a HEAD worktree when pipeline output could move
   (`scripts/compare_sample_outputs.py`; expect `differing=0`).
6. Record the change under **Verification log** in `ts/PORTING-DECISIONS.md` if outputs or thresholds moved.

The pre-push hook `ts-port-up-to-date` runs step 4 and blocks the push when generated code is stale.

## Port-scope rules (what python2ts gets wrong)

| Rule (`port_conventions.py`) | Why it is banned | Write this instead |
|---|---|---|
| `tuple-return` | python2ts keeps only the first value | return a frozen dataclass |
| `sorted-without-key` | sorts class objects as a silent no-op | `sorted(xs, key=...)` |
| `branch-assigned-read-after` | block-scoped `let` breaks later reads | assign before the branch, or return from each branch |
| `in-operator` | arguments come out swapped | explicit loop or comparison |
| `bare-truthiness` | empty arrays are truthy in TS | `len(xs) == 0` |
| `keyword-argument` | keyword arguments collapse into one object | positional arguments |
| `type-checking-block` | runtime import in TS | import at module top, or annotate only |
| `subscript` | out-of-range index is `undefined` in TS | slices and iteration |
| `unregistered-call` | every library call needs a TS counterpart | register it (below) |
| `disabled-call` / `disabled-import` | numpy and friends differ in the last bits | use `statistics`, builtins, lists |
| `drawing-in-pure-module` | pure modules may hold classes but no OpenCV (`cv2`) or drawing imports or drawing attributes | wrap the drawing object at the call site (D6, D9) |
| `missing-module` | a scope entry points at a file that does not exist | fix `PORT_SCOPE_MODULES` |

## Library calls

- **Python stdlib or third-party call in port scope:** add it to `REGISTERED_CALLS`
  with its TS counterpart (`py_runtime.<name>`). Then add the helper to `ts/src/py_runtime.ts`.
  `src/tests/port/test_registered_calls.py` fails if the helper is missing.
- **OpenCV:** add the name to `ts/opencv_calls.json` (`calls`). Run `npm run coverage:opencv`.
  Names missing from opencv-js go under `skipped` with a reason, and the reason is also
  written as a comment in the test. SIFT is skipped this way (`FeatureBasedAlignment` is out of scope).
- **Runtime helpers** (`ts/src/py_runtime.ts`) are hand-written. Any change needs
  `npm test` and a mutation check: break one operator in the compiled JS, confirm the replay turns red, restore.

## Gates

| Gate | Where | Catches |
|---|---|---|
| Convention suite | `src/tests/architecture/` | banned constructs before transpiling |
| Generated drift | `npm run check:generated` (pre-push hook and `test_ts_port.py`) | generated code out of date |
| Threshold replay | `ts/src/replay.test.ts` (26,498 sample + 3,000 synthetic calls) | wrong numbers in generated code |
| Runtime differential | `ts/src/py_runtime.test.ts` (1,576 CPython cases) | wrong helper behavior, `-0` included |
| Registry parity | `src/tests/port/test_registered_calls.py` | registered call without a helper |
| Dispatch cases | `ts/src/replay.test.ts` (7 cases) and `src/tests/port/test_field_dispatch.py` | `setup_method_name` out of step with the registry or the fixture |
| Layout geometry | `ts/src/replay.test.ts` (sample recordings plus 114 synthetic cases in `geometry_cases.jsonl`) and `src/tests/port/test_layout_geometry.py` | origin or bounding-box arithmetic that differs from Python |
| Lint | `npm run lint` (ESLint, `eslint.config.mjs`) and `npm run format:check` (Prettier, `.prettierrc.json`); pre-commit hooks `ts-eslint` and `ts-prettier` | style and unsafe-type problems in hand-written and generated TS |
| Corner geometry replay | `ts/src/corner_geometry.test.ts` (1,209 CPython results) and `src/tests/port/test_corner_geometry.py` | corner ordering, rectangle test and cosine drifting from the NumPy formulas, including NumPy `int32` overflow |
| Generated headers | `src/tests/port/test_generated_headers.py` | a `.gen.ts` without the header, or a hand-written file that claims generation |
| OpenCV.js names | `npm run coverage:opencv` | required OpenCV call missing from the browser build |
| Sample parity | `scripts/compare_sample_outputs.py` | pipeline outputs moved |

Generated code is formatted and lint-fixed by `ts/scripts/generate.mjs` before it is written. An ESLint
error the generator cannot fix stops generation; fix the Python source, not the output.

Every fixture under `ts/fixtures/` is committed, so `npm test` and the demo build run without Python.
The two large recordings are stored as deterministic `.gz` files (`threshold_calls.jsonl.gz`,
`threshold_synthetic.jsonl.gz`). Regenerating is deterministic: `test_ts_port` writes the same bytes
twice in a row. `ts/src/generated/` holds exported Python constants (`config_thresholding.json`,
`bubble_field_types.json`, `template_schema.json`, `template_defaults.json`) written by
`scripts/export_template_schema.py`, which `npm run generate` runs first (and `generate.mjs --check` verifies); `test_template_schema.py` fails when they are stale.

## Adding a module to the port

1. Add the module to `PORT_SCOPE_MODULES` and move it out of `PLANNED_PORT_MODULES`.
2. Add an entry to `ts/port_modules.json` (python path, ts path, replayable functions, and optional `types` for exported classes). A generated module that calls a function or type from another entry gets that import automatically.
3. Make it pass the convention suite; then `npm run generate`.
4. Extend the recorder's coverage if the module is only reached through the sample run.
5. Add synthetic cases for edge inputs (short lists, ties, empty-like inputs).

## Known python2ts 1.4.3 defects

Do not trust its output for these without a rule or a replay: tuple returns truncated,
branch-scoped names, `sorted` without key, swapped `in` arguments, out-of-range
subscripts, truthiness of empty arrays, keyword arguments into one object,
`TYPE_CHECKING` emitted at runtime, unresolved `statistics` and `dataclasses` imports,
no exports, and undefined `Sequence`. `generate.mjs` asserts the substitutions it makes,
so an engine upgrade fails loudly.

## Hand-written OpenCV code

All OpenCV calls in port code go through the cv2 shim (`ts/src/cv2_shim.ts`, heading **cv2 shim (2026-12-03)** in `ts/PORTING-DECISIONS.md`): it mirrors cv2's Python positional signatures, owns Mat lifetimes through `withScope`, and returns tuples the way cv2 does. The hand-written modules below call the shim.

`ts/src/marker_search.ts` is hand-written, not transpiled, because it calls the shim directly. It is
the first step of porting `CropOnCustomMarkers`. Its gate records the sample 1
marker searches from Python (`src/tests/port/marker_search_fixture.py`) and replays them in
`ts/src/marker_search.test.ts`; the fixture is committed.

`ts/src/marker_crop.ts` is the rest of the CropOnMarkers front end (quadrant zones, marker corners,
dot centres, corner ordering, warp destinations, perspective warp), also hand-written (D14 in
`ts/PORTING-DECISIONS.md`). Its gate `ts/src/marker_crop.test.ts` replays sample 1 from the recorded 900×650 input
(`src/tests/port/marker_crop_fixture.py`). Geometry must match exactly; pixel stages are held to a
measured bound of one grey level, and the CSV decides acceptance.

`ts/src/crop_page.ts` is the CropPage perspective path for sample 1 (page contour, corners, warp), gated by
`ts/src/crop_page.test.ts` against `src/tests/port/sample1_chain_fixture.py`. `ts/src/bubble_stage.ts`
computes the file-level fallback and outlier thresholds, per-field local thresholds, multi-mark flags and
CSV assembly; it is gated by `ts/src/sample1_answers.test.ts` (sample 1 end to end from the raw page; decisions and CSV exact,
drift bounded) and by `ts/src/bubble_stage.test.ts` (synthetic multi-mark, empty value, label expansion).
The chain fixture `ts/fixtures/sample1_chain.json` is committed; it holds answer columns only (no machine paths).

Bubble decisions (attempted flags, marked values, multi-mark) are no longer hand-written: they come from the
pure module `bubble_decisions.py`, generated to `ts/src/bubble_decisions.gen.ts` (D20). The hand-written
`bubble_stage.ts` keeps only the OpenCV-facing and label-expansion parts.
