# Factory3d accumulate pattern (preprocessors + field waves)

**Goal of factory3d:** fast visual debugging of OMR **accuracy / confidence tuning** — not a second product UI. Prefer attrs already on EventTrace spans; add new collection through one host rule or one adapter method, not scattered `attrs[...] =` at every call site.

## Pattern

```
emit (Python, one place) → attrs on finished span → host rule / adapter → bay panel paint
```

| Layer | Where                                                                                          | Rule                                                                             |
| ----- | ---------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Emit  | Signal adapter (`src/algorithm/template/detection/signals/*`) or `write_preprocessor_previews` | Add fields on the existing finished kind; keep JSON small                        |
| Host  | `DeclarativeBayActivityStrategy` / `bay_activity_host.json`                                    | New `strategy_id` + `signal_match` (kind prefix, `items_attr`, `item_value_key`) |
| Paint | `docs/v2/factory3d-app/src/paint/`                                                             | Read host frame or attrs; no invented thresholds in the app                      |
| React | `factory3d-app/src/types`                                                                      | Type the attrs; boot stays the runtime for now                                   |

## Preprocessors

- Capture **pre** before `resize_and_apply_filter`, **post** = result image; write via `write_preprocessor_previews`.
- Mid-steps: via `append_save_image` (STEPS+ keys) or `factory_preview_steps`; `write_preview_step` is the exception path only.
- FE: never alias `preview_post` → `preview_pre`; resolve paths with `resolvePreviewAssetUrl`. Latch and paint the pre\|post pair only when **both** paths exist and both images have loaded.

## Field waves (PassPlan)

- Detect / interpret / produce / reduce phases already live on finished leaves (`phase`, `bubble_items` / `sorted_bubble_items`, `confidence`, …).
- PassWave Gantt **derives** bars from those kinds (`ui/passWaveGantt.ts`) — no new kinds unless a barrier needs an explicit marker.
- Prefer `item_value_key` (`mean` | `fill_pct` | `blackness`) over a second emit path.
- Evaluate smoke: `question_scored.attrs.delta_label` plus running `verdict_counts` (FE falls back to row tallies on older NDJSON).

## Parallel evaluation

| Concern     | Guidance                                                                                                                                                                                                                                                               |
| ----------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Ordering    | Keep **seq** as the scrub authority; workers may finish out of wall-clock order                                                                                                                                                                                        |
| Scoreboard  | Reset cumulative graph when `sheet_id` changes (implemented)                                                                                                                                                                                                           |
| Panels      | **Shipped:** N columns keyed by `sheet_id` (samples lack `worker_id`), ordered by each sheet’s first eval `seq`, capped by run `sheet_workers` / `max_parallel_workers`. Active sheets first, then recent finished (sticky). Combo pop focuses the latest active lane. |
| Feasibility | Safe if every `question_scored` carries `sheet_id` + monotonic `seq`. Do **not** merge deltas across sheets                                                                                                                                                            |

## Split → bubbles bay progressive means (placement vs paint)

| Layer                  | Source of truth                                                                                                                                            |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Sheet packets          | `omr.file.process.located` / `bayForKind` → stay on the **split** / kind bays until located `bay=collector`                                                |
| Kind tracks            | `track.bubbles_detect` → `track.bubbles_interpret` / `track.ocr` / `track.barcode` between split and collector; edge streams use `value` / `detected_text` |
| Bubbles detect wall    | `bubbles_detection` / `bubbles_fill_pct` on detection leaves                                                                                               |
| Bubbles interpret wall | Host rule `bubbles_threshold` may **progressively** read detection means before `threshold_calculation` so the room is not empty mid-sheet                 |

**Bug class:** progressive attrs make a kind-bay wall look live while packets still sit at the split. **FE gate:** paint progressive bars only after a sheet has entered a kind bay (`located` or any `omr.file.interpretation.*`); until then show “waiting for sheets…”. After entry, progressive fill remains labeled `from detect (awaiting thr)`.

See also `kind-tracks.md`.

## Adding a new metric checklist

1. Emit on the existing finished kind (adapter / preview writer).
2. Add or extend a host strategy (`item_value_key` or `value_attr`).
3. Regenerate `docs/v2/samples/factory/bay_activity_host.json` via `write_bay_activity_host_bundle`.
4. Type in `factory3d-app/src/types` if React reads it.
5. Test: Python collect + one sample ndjson scrub.
