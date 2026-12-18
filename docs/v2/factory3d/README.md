# factory3d playground modules

ES modules mounted by the Vite + React host at `../factory3d-app/` via
`playground_boot.js` (prefer `:8765`).

Prefer **factory3d-app** for new UI (typed events/bays/attrs/cache keys). Serve with
`npm run preview:8765` from `factory3d-app` (or
`vite preview --host 0.0.0.0 --port 8765`). Production gate:
`cd docs/v2/factory3d-app && npm run check && npm run build` (typecheck, ESLint for
app + this folder, Prettier). The old monolithic `factory3d-playground.html` is
archived under gitignored `docs/v2/archived/` (do not link from living docs).

| Module                    | Mirrors (Python)                                 | Role                                                                                                         |
| ------------------------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------------ |
| `playground_boot.js`      | —                                                | Mountable Three runtime (`mountFactoryPlayground`)                                                           |
| `plant_bays.js`           | `src.core.run_log.plant_bays`                    | `bayForKind`, kind tracks, `collector` merge, optional evaluate chain                                        |
| `plant_theme.js`          | —                                                | Layout knobs, stream palette (≤30 reused colors), `flexPlace`                                                |
| `plant_meshes.js`         | station / belt boxes                             | Label/badge sprites, roles/sizes/colors, edge segments                                                       |
| `belt_layout.js`          | pad / divert / chain plans                       | Pure placement specs for belt deck, pads, divert, kind tracks                                                |
| `field_flights.js`        | collector edge streams                           | Field-string label sprites + parabolic flight tick                                                           |
| `camera_room.js`          | bay-room camera                                  | Room poses, ease tween, faceplate `.room` class                                                              |
| `event_log_dom.js`        | faceplate event log                              | Virtualized log window + wall-clock / step formatters                                                        |
| `faceplate_html.js`       | faceplate HTML                                   | Stat / eval / route / span list HTML fragments                                                               |
| `faceplate_render.js`     | faceplate assemble                               | Light signature, header bits, children HTML, click/scroll wiring                                             |
| `plant_animate.js`        | animate rAF                                      | Belt rate/bounds, bay flush, ingress/PP root overlay tick                                                    |
| `plant_pick.js`           | dblclick raycast                                 | Prefer bay panel / pad / main bay over pp.*                                                                  |
| `plant_hover.js`          | hover highlight                                  | Panel/emissive hover + pointer NDC + clickable set                                                           |
| `playback_seek.js`        | play / seek                                      | Tick interval, speed clamp, cursor step, rain/entity lerp                                                    |
| `catalog_load.js`         | catalog / samples                                | URL candidates + fetchFirstOk for catalog, host, NDJSON                                                      |
| `ui_chrome.js`            | faceplate / keys                                 | Width/height clamps, beside offset, plant key → action map                                                   |
| `l0_packets.js`           | L0 sheet packets                                 | Lane slots, emissive from confidence, copy style, spawn, wall pose                                           |
| `sync_l0_meshes.js`       | L0 packet meshes                                 | Placement → mesh sync / prune (deps from boot)                                                               |
| `bay_panel_paint.js`      | bay activity walls                               | Canvas paint orchestration + sword/combo anim gates                                                          |
| `help_overlay.js`         | help overlay                                     | Open/close/toggle + wire buttons / backdrop                                                                  |
| `kind_tracks.js`          | PassPlan kinds + emit attrs                      | Present tracks, edge answer streams (`value` / `detected_text`)                                              |
| `bay_activity.js`         | `src.visualizers.bay_activity`                   | Host-rule collector / driver / evaluate HUD summary                                                          |
| `preprocessor_preview.js` | `preview_pre` / `preview_post` / `preview_steps` | LRU Image cache; paints pre\|post only when both paths exist and both images are ready (+ mid-steps in room) |
| `belt_zebra.js`           | belt deck bounds                                 | Zebra stripe layout + modulo tick (every mark wraps on the live deck)                                        |
| `ingress_scan.js`         | presentation hold                                | One beam sweep before a sheet may leave ingress visually                                                     |
| `route_encoding.js`       | `route_attrs` chute colors                       | Packet / badge colors from `route_reason` (synced with app `routeEncoding.ts`)                               |
| `plant_timing.js`         | duration → belt speed                            | `clamp` / `smoothstep` / intensity → belt scale + dwell                                                      |
| `ndjson_spans.js`         | —                                                | Parse NDJSON; uniquify overlapping span ids for hand-stitched traces                                         |
| `span_index.js`           | —                                                | Span tree index up to cursor (faceplate / drill-down)                                                        |
| `project_l0.js`           | L2 recorder view                                 | Sheet locations, bay load, routed meta, occupancy for the scrub plant                                        |
| `hud_hist.js`             | `DURATION_BUCKETS`                               | Sheet-duration spark histogram helpers                                                                       |
| `detect_bay_paint.js`     | detect / fill% wall paints                       | Mean-intensity, fill%, histograms, strategy dispatch for bay canvases                                        |
| `wall_entry.js`           | collector entry gate                             | When progressive collector layers may paint                                                                  |
| `field_flipbook.js`       | collector field pages                            | Field flipbook model + mean/threshold page paints                                                            |
| `evaluate_scoreboard.js`  | `question_scored` + `delta_label` / verdicts     | Sticky evaluate wall: live score, smoke labels, verdict bars behind score line                               |
| `pass_wave_gantt.js`      | PassPlan / `_phase_for_event`                    | Derive detect→reduce→interpret\|produce bars (no new kinds)                                                  |
| `crop_preview.js`         | deprecated re-export                             | Compatibility shim → `preprocessor_preview.js`                                                               |

Module map and change guide: [ARCHITECTURE.md](ARCHITECTURE.md).

Evaluate bay is **omitted** when the loaded NDJSON has no `omr.file.evaluation.*` events (no `evaluation.json` in that sample). Divert/sinks anchor after `collector` in that case. Kind tracks fan out between detect and collector (`kind-tracks.md`).

Routed chute attrs (Python): `route_reason`, diagnosis fields, multi-mark flags — see `src.core.run_log.route_attrs`.

Docs:

- [mid-debug-deprecation.md](mid-debug-deprecation.md) — `append_save_image` vs `record_preview_step`; `factory_preview_steps` per-pp map
- [fe-latch.md](fe-latch.md) — presentation latch; Vitest `feLatch.test.ts`
