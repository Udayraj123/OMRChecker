# Kind tracks → collector merge

## Belt

```
ingress → pp.* → detect → [track.bubbles | track.ocr | track.barcode] → collector → evaluate → chutes
```

- **Tracks** fan out after detect by field kind (PassPlan: bubbles interpret vs OCR/barcode produce).
- **`collector`** is the named merge node (formerly `fields` / `answers` / `interpret`). Legacy traces with those `located` bay ids still map here.
- Sheet packets follow `located` (detect → `track.*` → collector → evaluate). Python emits
  `omr.file.process.located` with `attrs.bay=track.*` when a kind span opens; older ndjson
  without those hops still lights tracks via kind-string fallback in `kind_tracks.js`.

## Edge streams

Field strings spawn at `track.bubbles` / `track.ocr` / `track.barcode`, fly a short noisy parabola into the **collector**, then vanish. Labels use a transparent background, larger type, and a hash tint from ≤30 colors reused from plant/chute/PassWave constants (`plant_theme.js`).

| Kind          | Attr                                                                                               |
| ------------- | -------------------------------------------------------------------------------------------------- |
| Bubbles       | `attrs.value` (answer label) on `interpretation.bubbles_threshold`                                 |
| OCR / barcode | `attrs.detected_text` (or `value`) on detection/interpretation text leaves; empty reads fly as `∅` |

## Stations

| Node                                            | Role                                                                                                   |
| ----------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| `track.bubbles` / `track.ocr` / `track.barcode` | Parallel kind lanes between **detect** and **collector** (equal distance from detect; equal Z spacing) |
| `collector`                                     | Named merge bay before evaluate                                                                        |

See `placeKindTracks` in `playground_boot.js` and `PLANT_LAYOUT` in `plant_theme.js`.

## Stage pacing (why ingress→pp feels fast, crop→detect feels sequential)

| Transition       | Why it looks that way                                                                                                                                                                                          |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ingress → pp.*   | Parallel sheet workers; no barrier. Read/decode is short; packets fan into junctions quickly.                                                                                                                  |
| crop/pp → detect | Real crop/align work (`duration_s` tens of ms). Multi-sheet factory traces also set `rendezvous_at_detect`, so sheets **wait at detect** until peers arrive — FE latch can hold them further for presentation. |
| Ideal            | Overlapping crop→detect without rendezvous when demoing throughput; keep rendezvous (or FE latch `on`/`rendezvous`) when the story is “meet on detect”. Scrub by `seq`; wall clock is `max(ts)`.               |

## Debug

1. Source line shows `tracks bubbles` (or ocr/barcode when present).
2. Scrub while interpretation runs — sprites on track→collector edges.
3. `collectPresentKindTracks(events)` / `collectFieldStringStreams(eventsUpTo)` in `kind_tracks.js`.
4. Presentation latch (optional, not emit): `docs/v2/factory3d/fe-latch.md`.
