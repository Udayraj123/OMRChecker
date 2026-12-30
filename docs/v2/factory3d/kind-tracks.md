# Kind tracks → collector merge

## Belt

```
ingress → pp.* → split → [track.bubbles_detect → track.bubbles_interpret | track.ocr | track.barcode] → collector → evaluate → chutes
```

Bubbles run in two bays so each shows only its own plots: **`track.bubbles_detect`** (field means and fill %) and **`track.bubbles_interpret`** (local + fallback thresholds, the global threshold page, the field flipbook and the tower room). The split sends a copy to each _entry_ bay (`located`, `junction: split_copy`); when interpretation starts the bubbles copy moves on (`junction: copy_advance`, `from_bay` → `bay`). OCR and barcode have a single bay. The collector merges only bays that hand over to it, so its summary lists interpret, OCR and barcode.

- **`split`** aligns the sheet template and sends one copy of the sheet to each kind bay. **Kind bays** (`track.*`) run that kind's detection and interpretation (PassPlan: bubbles detect → reduce → interpret vs OCR/barcode produce).
- **`collector`** is the named merge node. Each kind bay owns its wall plots (bubbles: means, fill %, local + fallback thresholds, the field flipbook and the tower room; OCR / barcode: text confidence). The collector wall only summarises what the kind bays handed over: fields and mean confidence per kind, plus the latest answers (`paint/collectorMerge.ts`).
- Sheet packets follow `located` (split → `track.*` → collector → evaluate). Python emits
  `omr.file.process.located` with `attrs.bay=track.*` when a kind span opens; older ndjson
  without those hops still lights tracks via kind-string fallback in `domain/kindTracks.ts`.

## Edge streams

Field strings spawn at `track.bubbles_interpret` / `track.ocr` / `track.barcode`, fly a short noisy parabola into the **collector**, then vanish. Labels use a transparent background, larger type, and a hash tint from ≤30 colors reused from plant/chute/PassWave constants (`domain/plantTheme.ts`).

| Kind          | Attr                                                                                               |
| ------------- | -------------------------------------------------------------------------------------------------- |
| Bubbles       | `attrs.value` (answer label) on `interpretation.bubbles_threshold`                                 |
| OCR / barcode | `attrs.detected_text` (or `value`) on detection/interpretation text leaves; empty reads fly as `∅` |

## Stations

| Node                                                                             | Role                                                                                                    |
| -------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `track.bubbles_detect` → `track.bubbles_interpret`, `track.ocr`, `track.barcode` | Parallel kind rows between **split** and **collector**; the bubbles row has two columns, the others one |
| `collector`                                                                      | Named merge bay before evaluate                                                                         |

See `placeKindTracks` in `plant/boot.ts` and `PLANT_LAYOUT` in `domain/plantTheme.ts`.

## Stage pacing (why ingress→pp feels fast, crop→split feels sequential)

| Transition      | Why it looks that way                                                                                                                                                                                          |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ingress → pp.*  | Parallel sheet workers; no barrier. Read/decode is short; packets fan into junctions quickly.                                                                                                                  |
| crop/pp → split | Real crop/align work (`duration_s` tens of ms). Multi-sheet factory traces also set `rendezvous_at_detect`, so sheets **wait at detect** until peers arrive — FE latch can hold them further for presentation. |
| Ideal           | Overlapping crop→split without rendezvous when demoing throughput; keep rendezvous (or FE latch `on`/`rendezvous`) when the story is “meet on detect”. Scrub by `seq`; wall clock is `max(ts)`.                |

## Debug

1. Source line shows `tracks bubbles` (or ocr/barcode when present).
2. Scrub while interpretation runs — sprites on track→collector edges.
3. `collectPresentKindTracks(events)` / `collectFieldStringStreams(eventsUpTo)` in `domain/kindTracks.ts`.
4. Presentation latch (optional, not emit): `docs/v2/factory3d/fe-latch.md`.
