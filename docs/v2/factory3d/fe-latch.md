# FE latch (PassPlan / DetectRendezvous presentation)

**Status:** v1.1 — Latch **on** by default. Footer control + Help explain modes.
Presentation only — do not change emit order.

## Modes

| Mode             | Behavior                                                                                                                                       |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| **on** (default) | Rendezvous hold + reduce hold; sheet **copies** fan onto parallel kind tracks (bubbles/OCR/…); one primary packet continues after fields merge |
| **off**          | Raw scrub — packets follow `located` seq with no presentation holds (copies still fan while multiple tracks are detecting)                     |
| **rendezvous**   | Only hold sheets at detect until peer sheets enter detect                                                                                      |
| **reduce**       | Only hold track→fields until `threshold_calculation` finishes                                                                                  |

## What “FE latch” means

An **FE latch** is a **presentation-only hold** in factory3d. While scrubbing or playing a recorded `run_events.ndjson`, the UI may briefly **group, hold, or release** packets so parallel work that was gated by a Python barrier **appears to meet together** — without rewriting `seq`, inventing spans, or faking timestamps in the log.

| Term             | Meaning                                                                                                                          |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| **FE latch**     | Client-side animation gate keyed off existing barrier/rendezvous evidence in events                                              |
| **Track copies** | When bubbles + OCR (etc.) detect in parallel, a packet copy sits on each track; after merge, copies drop and one sheet continues |
| **Not**          | A new EventTrace kind, a WaitGroup type, or reordered ndjson                                                                     |
| **Authority**    | Scrub `seq` stays the source of truth; latch only affects motion/opacity, not “what happened”                                    |

## Python barriers

Bubbles PassPlan: `detect → reduce (barrier) → interpret`. OCR/barcode: produce only.
Cross-sheet: `DetectRendezvous` when `processing.rendezvous_at_detect`.

## Code

- `docs/v2/factory3d/fe_latch.js` — `applyPresentationLatch`, `expandSheetPlacements`, `activeDetectingTracks`
- Footer `#fe-latch` + Help overlay entries

## Acceptance

- Latch **on** (default): parallel bubbles+OCR show copies; merge releases one packet to fields
- Latch **off**: truthful located order; no rendezvous/reduce holds
- Raw event list / seek seq unchanged in every mode

## Tests

Vitest `factory3d-app/src/feLatch.test.ts` covers UPSC rendezvous (sheets meet at detect) and synthetic bubbles+OCR track fan. Runs with `npm test` / `npm run check` in `factory3d-app`.
