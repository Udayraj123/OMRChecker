# v2 Core: tested CLI, API, and template editor

**Branch:** `v2/core-tdd-on-master` → `master`  
**Review scope:** first **7** commits. Final `chore(deferred)` is out of review.

## Summary

- Test-driven Core rewrite behind frozen sample baselines: `process_sheet`, per-file template copy, estimate/metrics registries, actionable sheet diagnoses, optional parallel workers, HTTP/Docker adapter.
- Template editor on production `/template/*` (block-parametric: drag field-block groups to patch `origin`/gaps; Python re-expands layout) with an upload → process → diagnosis/result panel.
- Docs (Getting started, Try-it-online, preprocessor guides, generated reference + coverage test), Codespaces/devcontainer with hosted demo autostart, Colab notebook.
- One-command local Docker Compose stack for the API and static editor.
- Product defaults: CheckedOMR watermark + directory `share.gif` (safe `{field}` substitution, auto-scale; Pillow only for GIF encode).
- Feature-flag samples (`samples/FEATURE-FLAGS.md`): custom watermark / `share_gif`, parallel workers, `allowMultiMarked`, `shouldFailIfPageNotFound`, moderation + MedianBlur, estimate/confidence on PDF, schema variants for `QTYPE_MCQ5_RTL` and `TWO_LINES_HORIZONTAL`.

## Commit-wise issues / changes

| Commit | Issues addressed | What landed |
|--------|------------------|-------------|
| `fix(processors,utils)` | [#327](https://github.com/Udayraj123/OMRChecker/issues/327), [#212](https://github.com/Udayraj123/OMRChecker/issues/212), [#215](https://github.com/Udayraj123/OMRChecker/issues/215), [#248](https://github.com/Udayraj123/OMRChecker/issues/248), [#324](https://github.com/Udayraj123/OMRChecker/issues/324), [#213](https://github.com/Udayraj123/OMRChecker/issues/213), [#309](https://github.com/Udayraj123/OMRChecker/issues/309) | • CropPage / CropOnMarkers / CropOnDotLines / AutoRotate raise `SheetDetectionError` (ErrorFiles row; continue)<br>• Shared `DOT_LINE_LAYOUT_ZONE_PRESETS` (incl. schema `TWO_LINES_HORIZONTAL`)<br>• Headless `ScreenInfoError` fallback; logger/env under `src/utils`<br>• CropPage `shouldFailIfPageNotFound`; `useColoredCanny` covered by tests<br>• Auto-contrast safely preserves uniform black/gray/white images<br>• SIFT `setRNGSeed` + sorted matches for stable alignment<br>• OpenCV text watermark + lazy-Pillow `share.gif` helpers<br>• `PathUtils.to_csv_str` for POSIX CSV/log path columns |
| `feat(schemas)` | [#191](https://github.com/Udayraj123/OMRChecker/issues/191), [#190](https://github.com/Udayraj123/OMRChecker/issues/190), [#234](https://github.com/Udayraj123/OMRChecker/issues/234), [#214](https://github.com/Udayraj123/OMRChecker/issues/214), [#278](https://github.com/Udayraj123/OMRChecker/issues/278) | • Schema simplification (`$defs`, merged OCR/barcode branches, drop unreachable keys)<br>• `outputs.show_run_estimate`, `outputs.watermark`, `outputs.share_gif` defaults<br>• Builtin `QTYPE_MCQ4_RTL` / `QTYPE_MCQ5_RTL`; field-block `allowMultiMarked`<br>• Evaluation overlay format strings document response-field placeholders<br>• Custom `CUSTOM_*` bubble types remain first-class |
| `feat(detection,template)` | [#99](https://github.com/Udayraj123/OMRChecker/issues/99), [#105](https://github.com/Udayraj123/OMRChecker/issues/105), [#259](https://github.com/Udayraj123/OMRChecker/issues/259), [#278](https://github.com/Udayraj123/OMRChecker/issues/278) / [#194](https://github.com/Udayraj123/OMRChecker/issues/194) | • Per-plugin `estimate.py` / `metrics.py` registries<br>• Per-file template copy so parallel workers do not mutate shared geometry<br>• Shared `text_field` plugin; barcode + OCR thin subclasses<br>• Score / answers-summary overlays accept sheet response fields<br>• Verdict- and section-level streak scoring covered; section streak resets on verdict changes<br>• Architecture convention suite (layout / contracts / naming / registry)<br>• Moderation mode: expose `Template.all_parsed_labels`; stable sorted CSV columns |
| `feat(core,cli)` | [#36](https://github.com/Udayraj123/OMRChecker/issues/36), [#128](https://github.com/Udayraj123/OMRChecker/issues/128), [#259](https://github.com/Udayraj123/OMRChecker/issues/259), [#209](https://github.com/Udayraj123/OMRChecker/issues/209), [#317](https://github.com/Udayraj123/OMRChecker/issues/317), [#319](https://github.com/Udayraj123/OMRChecker/issues/319), [#320](https://github.com/Udayraj123/OMRChecker/issues/320), [#126](https://github.com/Udayraj123/OMRChecker/issues/126), [#325](https://github.com/Udayraj123/OMRChecker/issues/325) | • `process_sheet` / directory loop / run reporting<br>• `processing.max_parallel_workers` (ordered merge)<br>• PDF input (`pdf_params`); sample migrations (community + PDF)<br>• Template generator + preview helpers; edge-case hardening<br>• Watermark on CheckedOMRs; `share.gif` after each directory<br>• Directory loop honors `config.json` `outputs.output_mode` (not only CLI `-m`)<br>• CSV rows use `to_csv_str`; feature-flag sample fills + `8-sorting/alphabetical` baseline<br>• Sample CSV + image snapshot baselines (CheckedOMR goldens include watermark) |
| `docs,chore(scripts)` | [#210](https://github.com/Udayraj123/OMRChecker/issues/210), [#247](https://github.com/Udayraj123/OMRChecker/issues/247), [#207](https://github.com/Udayraj123/OMRChecker/issues/207), [#38](https://github.com/Udayraj123/OMRChecker/issues/38), [#305](https://github.com/Udayraj123/OMRChecker/issues/305) | • `scripts/verify.sh`, `compare_sample_outputs.py` (exit codes + bytes)<br>• docs/v2 + generated reference + `test_docs_coverage`; mike/mkdocs<br>• Codespaces/devcontainer; Colab notebook; README share-GIF sample<br>• CI gates Python and frontend tests; Docker workflow validates Compose and builds both API/editor images<br>• Contributor docs and developer tooling; `samples/FEATURE-FLAGS.md` map |
| `feat(server)` | [#217](https://github.com/Udayraj123/OMRChecker/issues/217) | • `POST /process-sheet`; `/template/schema\|layout\|estimate\|preview\|generate\|attach-reference`<br>• Stable nullable diagnosis JSON; typed 400 / 504 mapping; duplicate, oversized and excessive upload rejection<br>• Docker image includes native zbar for QR fields<br>• Server test suite (CSV writers open per write; no leaked handles) |
| `chore(frontend)` | [#41](https://github.com/Udayraj123/OMRChecker/issues/41), [#37](https://github.com/Udayraj123/OMRChecker/issues/37) (visual editor), [#126](https://github.com/Udayraj123/OMRChecker/issues/126) | • Vite/Excalidraw editor on production `/template/*`<br>• Block-parametric groups; Generate / Attach reference<br>• Process sheet panel: score, bounded responses, diagnosis actions, JSON download<br>• Structured API errors render their actionable message<br>• Prior intermediate editor packages removed |
| `chore(deferred)` *(not for review)* | [#270](https://github.com/Udayraj123/OMRChecker/issues/270) (partial) | • Optional ML geometry / block-shift correctors (wired, off by default; torch + scripts stay deferred for review)<br>• L-corner tip helper (`markerShape: L` not wired in CropOnMarkers) |

### Intentional behavior notes

- Alignment failures raise `SheetDetectionError`, write an ErrorFiles row, and continue the directory run.
- `save_image_metrics` exports image metrics without interrupting processing.
- Default watermark changes CheckedOMR image bytes (snapshots refreshed); every directory run also writes `share.gif` (unless `share_gif.enabled` is false).
- CSV snapshot rendering preserves leading zeros / exact cell strings.
- `outputs.output_mode: moderation` in `config.json` is applied for the whole directory (CSV columns + drawing skip), not only when `-m moderation` is passed; moderation CSV columns are sorted for stability.

## Sample feature coverage

See `samples/FEATURE-FLAGS.md`.

| Feature | Sample |
|---------|--------|
| Custom watermark (`{Roll}`, position, color) | `1-mobile-camera` |
| Custom watermark + `share_gif` tuning | `2-omr-marker`, `community/EricSoOSU` |
| Watermark on, `share_gif` off | `3-answer-key/using-csv` |
| `processing.max_parallel_workers` > 1 | `1-mobile-camera`, `2-omr-marker` |
| `allowMultiMarked: false` | `1-mobile-camera` (`Roll`) |
| `shouldFailIfPageNotFound: true` | `1-mobile-camera` (`CropPage`) |
| `show_run_estimate` / `show_confidence_metrics` | `experimental/9-pdf` |
| `MedianBlur` + `output_mode: moderation` | `experimental/8-sorting/alphabetical` |
| `QTYPE_MCQ5_RTL` (schema) | `community/EricSoOSU/template-mcq5-rtl.json` |
| `TWO_LINES_HORIZONTAL` (schema) | `experimental/1-timelines-and-dots/two-lines/template-two-lines-horizontal.json` |

Coverage limitations: `markerShape: L` is not wired; standalone WarpOnPoints naming and photo-backed MCQ5_RTL / TWO_LINES_HORIZONTAL runs are deferred.

## Test plan

- [x] `scripts/verify.sh` (pytest+cov ≥70, pyright, ruff check/format)
- [x] `uv run mkdocs build --strict`
- [x] `OMR_CHECKER_CONTAINER=true uv run pytest src/tests/architecture/ -q --tb=short`
- [x] `cd src/frontend && npm test`
- [x] Dev-container API/editor survive lifecycle-command exit in detached sessions
- [x] Feature-flag sample smokes (`1-mobile-camera`, `2-omr-marker`, `using-csv`, `EricSoOSU`, `9-pdf`, `8-sorting/alphabetical`) + schema-only template loads
- [x] Editor: dev container → forwarded **5173** → Load demo renders the canvas and pipeline preview
- [ ] Docker Compose config/build smoke
- [ ] Docker: `POST /process-sheet` on a sample image

## Out of scope / deferred

- ML geometry / block-shift correctors — **wired** behind
  `extensions.training.*.enabled` (default off); TypeScript port out of scope
- L-corner CropOnMarkers `markerShape: L` wiring
- Full in-browser OMR detection (reading stays in the Python CLI / HTTP / Docker path)
- Public upload demo hosts; Codespaces Load demo is the supported try-it path
- Auto-layout from a fully bubbled sheet ([#37](https://github.com/Udayraj123/OMRChecker/issues/37) image-to-template track)
