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
