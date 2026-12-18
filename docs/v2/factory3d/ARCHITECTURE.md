# factory3d module architecture

Runtime splits into a thin Vite React host (`../factory3d-app/`) and ESM under
this folder. The plant canvas mounts from `playground_boot.js`; pure concerns
live in sibling modules so paint rules and plant UX can change without editing
the whole boot file.

## Layers

| Layer       | Path                                                                                                                      | Role                                                          |
| ----------- | ------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| Host        | `factory3d-app/`                                                                                                          | Catalog, shell DOM, `src/types/*`, Vitest mirrors             |
| Boot        | `playground_boot.js`                                                                                                      | Three scene, scrub loop, mesh sync, room/faceplate glue       |
| Plant rules | `plant_bays.js`, `plant_theme.js`, `plant_meshes.js`, `belt_layout.js`, `kind_tracks.js`, `route_encoding.js`             | Bay ids, layout plans, station meshes, tracks, chute colors   |
| Playback    | `ndjson_spans.js`, `span_index.js`, `project_l0.js`, `plant_timing.js`, `fe_latch.js`, `ingress_scan.js`, `belt_zebra.js` | Load/uniquify, L0 projection, latch, ingress hold, zebra      |
| Motion      | `field_flights.js`, `camera_room.js`, `playback_seek.js`, `plant_animate.js`                                              | Flights, camera, play/seek, rAF overlay tick helpers          |
| Walls       | `bay_activity.js`, `detect_bay_paint.js`, `wall_entry.js`, `field_flipbook.js`, `evaluate_scoreboard.js`                  | Host rules, detect/collector paints, field flipbook, evaluate |
| Faceplate   | `event_log_dom.js`, `faceplate_html.js`, `faceplate_render.js`, `ui_chrome.js`                                            | Event-log + HTML fragments + header assembly + chrome         |
| Pick        | `plant_pick.js`, `plant_hover.js`                                                                                         | Double-click preference + hover highlights                    |
| Catalog     | `catalog_load.js`                                                                                                         | Catalog / sample / bay-host URL fetch helpers                 |
| L0 packets  | `l0_packets.js`, `sync_l0_meshes.js`                                                                                      | Packet helpers + mesh sync orchestration                      |
| Walls paint | `bay_panel_paint.js`                                                                                                      | Bay canvas paint + sword/combo anim gates                     |
| Help        | `help_overlay.js`                                                                                                         | Help overlay open/close + wire                                |
| Previews    | `preprocessor_preview.js` (+ `crop_preview.js` shim)                                                                      | PP pre\|post miniatures                                       |
| HUD helpers | `hud_hist.js`, `pass_wave_gantt.js`                                                                                       | Sparks / PassWave strip                                       |

Boot should only **wire** these modules (imports + thin closures over `events` /
`bayActivityDriver`). Prefer new behavior in a sibling module.

## Import / change guide

| Change                           | Prefer                                                      |
| -------------------------------- | ----------------------------------------------------------- |
| Bay chain / kind→bay             | `plant_bays.js`                                             |
| Packet / chute color             | `route_encoding.js` (+ keep app `routeEncoding.ts` in sync) |
| Scrub locations / bay load       | `project_l0.js`                                             |
| Presentation latch               | `fe_latch.js`                                               |
| Detect / mean / fill% wall paint | `detect_bay_paint.js`                                       |
| Collector field flipbook         | `field_flipbook.js`                                         |
| Station / belt mesh helpers      | `plant_meshes.js`                                           |
| Belt / pad / divert plans        | `belt_layout.js`                                            |
| Field-string flights             | `field_flights.js`                                          |
| Bay-room camera pose / tween     | `camera_room.js`                                            |
| Event-log / faceplate formatters | `event_log_dom.js`                                          |
| Faceplate HTML fragments         | `faceplate_html.js`                                         |
| Faceplate header / click wiring  | `faceplate_render.js`                                       |
| Plant rAF overlay tick           | `plant_animate.js`                                          |
| Plant dblclick hit preference    | `plant_pick.js`                                             |
| Hover highlight / pointer NDC    | `plant_hover.js`                                            |
| Play / seek / entity lerp        | `playback_seek.js`                                          |
| Catalog / sample URL load        | `catalog_load.js`                                           |
| Faceplate resize / keyboard map  | `ui_chrome.js`                                              |
| L0 packet lane / emissive / pose | `l0_packets.js`                                             |
| L0 packet mesh sync              | `sync_l0_meshes.js`                                         |
| Bay wall canvas paint            | `bay_panel_paint.js`                                        |
| Help overlay DOM                 | `help_overlay.js`                                           |
| Evaluate scoreboard / smoke      | `evaluate_scoreboard.js`                                    |
| PP preview decode / paint        | `preprocessor_preview.js`                                   |
| Catalog UI / typed contracts     | `factory3d-app/`                                            |

## Gradual typing

1. Extract pure JS modules (current).
2. Promote or twin stable modules as `.ts` with Vitest (as `routeEncoding` / PassWave).
3. Optional R3F canvas rewrite later (parked); not required to shrink boot.

## Still in boot (next extracts)

Boot is mostly wiring: Three scene setup, scrub/`renderFrame` orchestration,
room enter/exit, and thin closures over `events` / Maps. Further shrink is
optional (e.g. plant chrome / event-log sync) when a concern grows again.
