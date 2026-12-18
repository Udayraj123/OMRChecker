# Pyodide track (parallel to `ts/`)

Runs the **real Python** OMRChecker pipeline inside Pyodide. The TypeScript port
stays the main browser product track; this folder is an alternate runtime that
reuses `src/` through a shared **runtime profile**.

## Production UI

The production app (**Grade** tab in `src/frontend`, port 5173) can use this
folder as the **PyodideEngine**: same worker (`demo/worker.js`) and prepare
artifacts. Prefer that tab for product work; this standalone demo remains for
worker debugging.

## Requirements

- Node 20+ (the CI workflows use Node 20)
- Network on first run (Pyodide wheels from jsDelivr unless you mirror them;
  core runtime is served same-origin from `runtime/`)

## Commands

```bash
cd pyodide
npm install

# Smoke one gate sample (default: first entry in sample_cases.json)
npm run smoke
npm run smoke:alt     # community/celin-mampilly
OMR_SMOKE_SAMPLE=community/DomBrzezinski npm run smoke

# Full gate + experimental directory runs
npm run batch
# CI-sized subset:
OMR_BATCH_LIMIT=3 OMR_BATCH_SKIP_EXPERIMENTAL=1 npm run batch

# Browser UI (hardened static server on the repo root)
npm run demo          # prepare + serve → http://127.0.0.1:4173/pyodide/demo/
# Optional: mirror wheels into pyodide/wheels/ for same-origin package loads
npm run demo:prepare:offline

# Headless UI smoke (needs Playwright Chromium once)
npx playwright install chromium
npm run demo:smoke
# Multi-sheet directory path (progress + first-preview-only):
npm run demo:smoke:directory
```

In a Dev Container / Codespace, open forwarded port **4173** → `/pyodide/demo/`.
The page loads the runtime automatically; choose a sample or open a local folder.

Query params: `?sample=<sampleDir>` and optional `&run=1`.

## Python seams

| Module | Role |
|--------|------|
| `src/utils/runtime_profile.py` | `native` / `container` / `pyodide` capabilities |
| `src/core/directory_runner.py` | `run_planned_directory` sheet loop + CSV |
| `src/utils/display_host.py` | Null display host under Pyodide |
| `src/entry.py` | Tree walk; calls `run_planned_directory` |

JSON configs and Results CSV stay in Python. The browser mirrors files and shows CSV text.

## Layout

| Path | Role |
|------|------|
| `bootstrap.py` | Activate pyodide profile; `run_sheet` / `run_directory` / `run_entry` |
| `runtime_config.mjs` | Shared package list + CDN helper |
| `folder_io.mjs` | File System Access adapters |
| `load_runtime.mjs` | Node package loader |
| `run_smoke.mjs` | Configurable single-sample smoke |
| `run_samples.mjs` | Gate + experimental batch |
| `build_src_manifest.mjs` | Fingerprint + `src_bundle.zip` for the worker |
| `prepare_wheels.mjs` | Optional offline wheel mirror |
| `serve_demo.mjs` | Static server with CSP / no `node_modules` leak |
| `demo_browser_smoke.mjs` | Playwright Ready → CSV gate |
| `cases.json` | Exclusions + experimental list |
| `demo/` | Browser UI + worker |
| `runtime/` | Generated same-origin Pyodide core (`demo:prepare`) |
| `src_manifest.json` / `src_bundle.zip` | Generated source list + zip (`demo:prepare`) |
| `wheels/` | Optional mirrored packages (`demo:prepare:offline`) |

## Production checklist

| Item | Why |
|------|-----|
| Step timings in the UI (+ Copy timings JSON) | Diagnose cold init vs per-sample Python cost |
| Per-sheet `timing_ms` from Python | Matches oracle work, not only JS wrapper steps |
| Per-sheet progress + first-preview-only PNG | Large batches stay responsive; encode cost stays O(1) |
| CSV-first entry (artifact tree optional) | Skip MEMFS→JS walks unless an output folder is picked |
| `src_bundle.zip` + fingerprint auto-reload | One fetch on cold start; stale sources refresh without a full reload |
| Clear error if `demo:prepare` was skipped | Missing `runtime/` / manifest fails loudly |
| Checked-image preview for directory **and** entry | Same checkbox drives both paths |
| Same-origin `runtime/` (not CDN `importScripts`) | Works in embedded browsers that block cross-origin workers |
| Optional `wheels/` mirror | Offline / CDN-independent package loads |
| CSP + blocked `pyodide/node_modules` | Hardened `serve_demo.mjs` |
| Capability refuses in Python | Fail loudly for PDF/barcode/OCR instead of silent stubs |
| Gate exclusions in `cases.json` | UI omits known-unsupported samples |
| CI: smoke + short batch + Playwright | `.github/workflows/pyodide.yml` |

## Supported vs excluded

**Works:** bubble sheets, CropPage, CropOnMarkers, GaussianBlur/MedianBlur,
Contrast, Levels, AutoRotate, FeatureBasedAlignment, evaluation scoring,
checked-sheet export, directory batch, full `entry_point` CSV routing.

**Refused by profile:** PDF, barcode, OCR, setLayout ROI, share.gif, OpenCV GUI.

OpenCV in Pyodide is **4.11**; the native repo pin may be newer. Re-check the gate
after dependency bumps.
