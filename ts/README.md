# TypeScript port (generated slice)

Python is the reference. Every module listed in `port_modules.json` is transpiled with
python2ts 1.4.3 into `src/*.gen.ts`, and `src/index.gen.ts` re-exports them. Do not edit
generated files; change the Python and regenerate.

Commands (run from `ts/`, after `npm ci`):

- `npm run generate`: regenerate all generated modules.
- `npm run check:generated`: fail if any generated file is stale.
- `npm test`: typecheck (strict) and replay the threshold and dispatch fixtures.
- `npm run coverage:opencv`: check that `@techstark/opencv-js` exposes the names in `opencv_calls.json`.

Refresh the replay fixture from Python (from the repo root):

```bash
OMR_TS_RECORD=$PWD/ts/fixtures/threshold_calls.jsonl OMR_CHECKER_CONTAINER=true \
  uv run pytest src/tests/test_all_samples.py -q -p src.tests.port.threshold_recorder
```

Refresh the geometry cases after changing `layout_geometry.py`:

```bash
OMR_CHECKER_CONTAINER=true uv run python -c "from src.tests.port.test_layout_geometry import write_fixture; write_fixture()"
```

Refresh the dispatch cases after changing `setup_method_name` (`dispatch.py`):

```bash
OMR_CHECKER_CONTAINER=true uv run python -c "from src.tests.port.test_field_dispatch import write_fixture; write_fixture()"
```

`src/tests/port/` runs the drift check, the replay, the registry and dispatch tests from pytest.
The TS tests skip when Node or `ts/node_modules` is missing.
