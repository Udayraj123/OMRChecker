# OMRChecker plan

**Status:** Adopted — **v2 rewrite**, test-driven  
**Related:** [AGENTS.md](../AGENTS.md)

One product, four workstreams. Change one at a time.

| | Workstream | Default | Job |
|---|------------|---------|-----|
| **A** | Core pipeline | Yes | Folder of images + JSON → CSV |
| **B** | Template editor | No | Edit real `template.json` in the browser |
| **C** | HTTP / Docker | No | Same as A via `process_sheet` API |
| **D** | Optional ML | No | Few-shot help on hard photos |

---

## Strategy: rewrite behind frozen tests

**v1** (current tree) is the working reference. **v2** is a rewrite of orchestration and structure, not a silent behavior fork.

1. **Freeze baselines** from v1: CSV/Amber snapshots, image snapshots, sample runs.  
2. **Land convention tests first** (layout, naming, plugin contracts) — foundation, not a later cleanup.  
3. **Rewrite** modules behind those gates; progress = tests going red → green without drifting baselines (unless an intentional, reviewed baseline bump).  
4. Keep `samples/` JSON contracts; optional features never require new sample keys.

```bash
uv sync
uv run main.py -i samples/1-mobile-camera -o outputs
uv run pytest --cov-fail-under=70
```

Agents track commands, expected outputs, and milestone status in **AGENTS.md** (section **V2 progress tracking**) — update that section as work proceeds.

---

## How the pieces connect

```mermaid
flowchart TB
  subgraph inputs [Inputs]
    IMG[Images]
    TPL[template.json]
    CFG[config.json]
    EVL[evaluation.json]
  end

  subgraph A [Core pipeline]
    SETUP[setup_folder optional]
    RESOLVE[resolve_context]
    BUILD[build_pipeline]
    EST[estimate_run optional]
    SHEET[process_sheet per image]
    MET[export_metrics optional]
    FIN[finalize_directory]
  end

  subgraph adapters [Adapters]
    CLI[CLI folder walk]
    HTTP[HTTP / Docker]
    ED[Editor preview / save]
  end

  subgraph D [Optional ML]
    GEO[Geometry corrector]
    FLD[Field detector]
  end

  IMG --> SETUP
  TPL --> RESOLVE
  CFG --> RESOLVE
  EVL --> RESOLVE
  SETUP --> RESOLVE --> BUILD --> EST --> SHEET --> MET --> FIN
  CLI --> SHEET
  HTTP --> SHEET
  ED -.->|validates same schema| TPL
  GEO -.->|nudges ROIs before classical read| SHEET
  FLD -.->|optional strategy inside runners| SHEET
```

---

## Image processing inside one sheet

```mermaid
flowchart LR
  LOAD[Load gray / color] --> PRE[Preprocessors in order]
  PRE --> ALIGN[Template alignment if configured]
  ALIGN --> DET[Detection plugins by fieldDetectionType]
  DET --> EVAL[Evaluate if evaluation.json present]
  EVAL --> OUT[CSV row + optional marked image / metrics]

  PRE -.- P1[CropPage / CropOnMarkers / AutoRotate / …]
  DET -.- D1[bubbles_threshold]
  DET -.- D2[ocr]
  DET -.- D3[barcode]
```

---

## Core pipeline

**Shared call** (CLI and HTTP):

```text
process_sheet(image, template_json, config_json?, evaluation_json?) → SheetResult
```

`SheetResult`: response map, optional score, multi-mark flags, error code, artifact paths.

**Steps** (names match code):

```text
setup_folder? → resolve_context → build_pipeline → estimate_run?
  → process_sheet → export_metrics? → finalize_directory
```

| JSON file | Holds |
|-----------|--------|
| `template.json` | Field geometry + sheet preprocessors |
| `config.json` | Tuning, outputs, optional setup / estimate / extensions |
| `evaluation.json` | Answer key / scoring |

Prefer JSON over new CLI flags. Field types = plugins (detect + estimate + metrics registries).  
**Parallelism:** immutable geometry after `build_pipeline`; per-file session only.

---

## Template editor

Production `template.json` only. `preview` / `save`; generated TS types. No browser OMR engine.

---

## HTTP / Docker

Thin server around `process_sheet`. Local batches: CLI or volume mounts.

---

## Optional ML

Off by default (`config.extensions.training`).

| Mode | Does | Does not |
|------|------|----------|
| Geometry corrector | Nudge boxes (corner drift), then classical read | Replace mark reading |
| Field detector | Field answers + train/val accuracy | Binary bubble classifiers |

---

## Shared rules

- Comments ≤ 2 lines; meaning in names.  
- Reuse utils / registries; small diffs.  
- **Convention tests are required from day one** of the v2 branch.  
- Cite this plan by **section headings** only.  
- No dual full OMR port in TypeScript/WASM.

---

## Test-driven v2 layout

| Layer | Role | Starts red until… |
|-------|------|-------------------|
| **Baseline / drift** | `test_all_samples`, edge cases, image snapshots | v2 matches v1 outputs |
| **Convention** | Plugin layout, ABC contracts, naming (verbs, ≥2-word symbols, no single-letter), registry parity | New code obeys layout |
| **Unit** | `process_sheet`, preprocessors, runners | Seam exists |
| **Contract** | Schema round-trip; later OpenAPI | Editor/HTTP |
| **Optional** | ML / estimate / setup | Those workstreams |

Preserve v1 under a clear tree or tag while rewriting; **do not** delete sample goldens to “make green.”

---

## Resolved gaps (defaults)

| Gap | Decision |
|-----|----------|
| Rewrite vs extract | **Rewrite** orchestration/structure; freeze tests first to catch drift |
| Branch base | From tree that runs `samples/`; no canvas-intermediate schema as trunk |
| `SheetResult` | Typed early (response, score, errors, artifacts) |
| Parallelism | Immutable geometry; per-file session |
| Config extensions | All-optional schema + defaults |
| Convention tests | **First-class, not deferred** |
| Error / setLayout / optional eval | Preserve v1 behavior via tests |

---

## Build order (v2)

1. **Freeze & document baselines** (commands in AGENTS.md progress section)  
2. **Convention test suite** (architecture / naming / plugin layout)  
3. Rewrite Core pipeline to `process_sheet` + steps until baselines green  
4. Metrics / estimate registries  
5. HTTP/Docker  
6. Editor on real template JSON  
7. Few-shot geometry corrector — **done on `v2/geometry-corrector`**: optional
   `extensions.training.geometry_corrector` and `block_shift_corrector` (off by
   default); classical path does not import `src.ml.*`. Details in
   `ts/PORTING-DECISIONS.md` (**Geometry corrector production hook**,
   **Block-shift estimator seam**).

---

## Checks that matter

- Samples unchanged when optional features are off.  
- New field type = plugin + registry; no per-type HTTP route.  
- Editor save loads in CLI.  
- CLI and HTTP share `process_sheet`.  
- Convention suite fails on deliberate bad fixtures.  
- ML off ≡ classical baselines.
