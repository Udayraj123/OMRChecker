# Detect bay — event inventory & fill / blackness confidence

## Common detection events (samples)

| Kind                                   | Role                  | Useful attrs                                                                               |
| -------------------------------------- | --------------------- | ------------------------------------------------------------------------------------------ |
| `omr.file.detection`                   | Parent span           | duration                                                                                   |
| `omr.file.detection.bubbles_threshold` | Per-field detect leaf | `bubble_items[]` (mean/fill_pct), `mean_avg`, `confidence`, `confidence_*`, `phase=detect` |
| `omr.file.template_alignment`          | Align (detect bay)    | often no means                                                                             |

OCR / barcode detection leaves use other kinds; detect wall strategies today are bubble-first.

## Bubble item shape

```json
{
  "mean": 126.99,
  "blackness": 128.01,
  "fill_pct": 0.502,
  "field": "roll1",
  "bubble": "5",
  "name": "roll1_5"
}
```

- **mean** — scanbox average intensity (0–255; lower = darker / more filled).
- **blackness** — `255 - mean`.
- **fill_pct** — `blackness / 255` (proxy for “how filled is this bubble scanbox”).
- Field **confidence** (existing) — gap / jump clarity from `bubble_field_confidence_report`, not the same as fill%.

`fill_pct` is emitted on each `bubble_items` row from Python (`signals/bubbles.py`).
Factory3d does not invent fill% from mean; re-export older traces that lack it.

## Host strategies on detect

1. `bubbles_detection` — means (`mean_0_255`).
2. `bubbles_fill_pct` — per-field fill% bars on 0–1, tinted by field `confidence` (low-confidence cells get a red wash).

### What the wall paints

- **Detect:** vertical queue of **incomplete** field panels (cap `field_plot_slots`, default **6**). Full fields vanish; only the live tip lingers. Full-width **fields** + **kind-track** progress bars sit above the queue (one bar per parallel track tag).
- **Interpret / fields:** still a 2–3 column grid of latest slots (unchanged).
- **Field means lines** — detect vs interpret spans differ:

| Span                   | What the wall draws                                                                                                                                    |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Detect**             | Sorted bubble **means**; thinkcell-style **gap** annotation (height = `confidence_max_jump`, anchored on previous bar). No split line / no `n=` count. |
| **Interpret / fields** | **local** threshold (green) + file **fallback**/thr (gray); split only until local exists                                                              |

- **Uniform fields** (largest gap below `MIN_JUMP`, e.g. an empty row of white bubbles) have no marked/unmarked groups to separate, so `c` is `1 − grayness^2.5` of the field's mean: ≈0.9–1.0 when clearly empty or clearly filled, falling to 0 near half fill. Typical white sheets (mean ≈ 214) therefore read "quick", not "think".
- **`c`** = field **confidence** (gap-clarity score 0–1 from `GapSeparationConfidenceScorer`). Mean/fill bars tint by `c`; title strips show mean/min `c` and mean gap.
- Aggregate progress: `fields done/total` plus per-track bars (`bubbles` / `ocr` / `barcode`) when those tracks are present.

`thr` / `local` are **not** detect-span decisions — they appear after reduce / interpretation.

### Wall-clock / step timing

Ndjson events carry **`ts`** (UTC ISO-8601 emit time, millisecond precision) and finished spans also carry **`duration_s`** (`perf_counter` deltas). The HUD **clock** shows `max(ts)` among events at/before the scrub cursor; **step** still shows the latest finished span’s `duration_s` in ms.

| Possible?            | Yes — wall clock from `ts`; step ms from `duration_s`                                                                                                               |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Accurate wall clock? | Emit-time only (not work-start for long spans); host NTP/skew applies                                                                                               |
| Challenges           | Parallel sheets: `seq` (telemetry lock) can disagree with wall `ts` order; unfinished spans still stamp at emit; scrub uses `seq`, clock uses lexicographic max ISO |

See **Stage pacing** in `kind-tracks.md` for why ingress→pp looks fast while crop→detect looks sequential under `rendezvous_at_detect`.

- **Bars inside a mini-plot** = that field’s bubbles (A–D, 0–9, …), labeled from `bubble_items[].bubble` / `name`.
- **`gap=…`** (detect) = `confidence_max_jump`: largest adjacent jump in sorted means; drawn as a short vertical annotation between those two bars (not a full-height divider).
- **`split=…` (yellow, interpret only)** = `confidence_split_mean`: midpoint of that gap — shown until per-field **local** exists. File-level **fallback** (`thr`) and per-field **local** appear on the fields mean-intensity wall after interpretation.

UPSC keeps bubble `bookletNo` (A–D) and adds OCR `OCR_Booklet_No` over the handwritten series box (same dual-field pattern as `samples/experimental/2-template-shifts/alignment`). Re-export factory ndjson after template changes so `track.ocr` lights up. `samples/experimental/5-ocr` remains the richer OCR+barcode sample.

## Why the wall looked “waiting”

Empty plots when the scrub cursor is before any `omr.file.detection.bubbles_threshold` finish, or the sample has no bubble fields. After means exist, both strategies should light up.

## Debug tips

1. Scrub to a known seq; dump `events.filter(e => e.seq <= cursor)` in the browser console (or copy from the sample ndjson).
2. Compare `projectL0(cursor).locations` (packet bay) vs `bayActivityDriver.layersForBay(eventsUpTo, "interpret")` (wall signals).
3. Confirm `layer.progressive === true` means the wall is reading detect attrs, not interpretation leaves.
4. Faceplate “block occupancy” = packet placement; bay load = finished field `phase` counts — they can diverge during rendezvous.

## Confusion zone (distance to the decision threshold)

A bubble is **confused** when its mean lies closer to the threshold actually used to decide
it than `thresholding.GLOBAL_THRESHOLD_MARGIN` (default 10):

- **Decision threshold** = `local_threshold_for_field` when present, else `file_level_fallback_threshold`.
- `threshold_clarity = min(1, |mean − threshold| / margin)`; `in_confusion_zone` ⇔ `|mean − threshold| < margin` (the band edge is not confused).
- `mark_state` is `marked` when the mean is darker than the threshold, else `unmarked`.

This differs from the field `confidence_*` attrs, which measure the largest gap between sorted
means (the gray/black split) and ignore where the real threshold ended up. Implementation:
`bubble_confusion` in `bubbles_threshold/confidence_score.py`; fixtures with no, one and all
bubbles confused live in `factory3d-app/src/fixtures/confusion/`.

### Choosing the cutoff

`scripts/probe_confusion_cutoffs.py` reports, per exported sample, the share of fields with at
least one bubble within `multiplier × margin` of the threshold, beside the share of fields with
`confidence < 0.55`:

| Sample           | ×0.55 | ×1.0  | confidence < 0.55 |
| ---------------- | ----- | ----- | ----------------- |
| DomBrzezinski    | 8.8%  | 23.5% | 0.0%              |
| UPSC-mock        | 0.0%  | 0.0%  | 34.5%             |
| conditional-sets | 0.0%  | 0.0%  | 17.4%             |

The cutoff is **1.0 × margin**: it is the full margin the thresholding code already treats as
ambiguous, and it keeps the flagged share below 25% where it fires at all. Fields whose bubbles
are all far from the threshold but whose gap split is noisy (UPSC, all-unmarked fields) are
low-confidence rather than confused; consumers should treat both signals separately.

### Emitted attrs

The bubbles signal adapter adds the confusion fields on the field's interpretation point
(`get_interpretation_attrs`), because the decision threshold only exists after interpretation:

| Attr                                                                               | Where                         | Meaning                                                               |
| ---------------------------------------------------------------------------------- | ----------------------------- | --------------------------------------------------------------------- |
| `bubble_items[].mark_state`                                                        | interpretation point          | `marked` / `unmarked` versus the decision threshold                   |
| `bubble_items[].threshold_clarity`                                                 | interpretation point          | `0..1` distance to the threshold in margins                           |
| `bubble_items[].fill_grayness`                                                     | interpretation point          | `0..1`, `1` at half fill, `0` fully dark or light                     |
| `bubble_items[].in_confusion_zone`                                                 | interpretation point          | `true` when closer than one margin, or gray and near                  |
| `bubble_items[].center_x_px`, `center_y_px`, `bubble_width_px`, `bubble_height_px` | detection point               | read-rectangle centre and size in processed-sheet pixels              |
| `sheet_dimensions_px`                                                              | `threshold_calculation` point | `[width, height]` of the processed sheet the pixel positions refer to |
| `confusion_cutoff`                                                                 | interpretation point          | the margin used (`max(GLOBAL_THRESHOLD_MARGIN, 1)`)                   |

- **Fill grayness term.** Besides the distance band, a bubble is confused when
  `fill_grayness >= 0.9` (mean about 115–140) and it is closer than three margins to the
  threshold. On the factory samples this adds a few points on DomBrzezinski (23.5% → 29%
  of fields) and almost nothing elsewhere, so it cannot flood a sheet; an absolute gray band
  without the distance limit flagged 15–37% of fields on sheets with a mid-gray paper tone
  and was rejected.
- The interpretation point re-emits `bubble_items` (same rows as the detect point plus the four
  fields above); the template runner already merges detection then interpretation attrs into the
  interpretation point, so consumers read one list. If a field has no local threshold the file fallback is used; with neither
  threshold no confusion fields are emitted and consumers treat the field as unconfused.
- Adapters never emit presentation keys (pace, dwell, animation, ...);
  `src/tests/architecture/test_factory3d_emit_conventions.py` enforces this and allowlists only
  the five confusion names.
- Reference dumps for the three lab fixtures: `src/tests/algorithm/goldens/bubble_confusion_attrs/`.
- Sample traces under `docs/v2/samples/factory/` are regenerated with
  `PYTHONPATH=. uv run python scripts/export_factory_traces.py`
  (it rewrites every sample, the catalog and the host bundle together).
