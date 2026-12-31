# factory3d module architecture

The plant is a strict TypeScript, React and react-three-fiber app in
`../factory3d-app/src/`. This folder holds its design notes.

## Layers

| Folder        | Owns                                                                      | May use                       |
| ------------- | ------------------------------------------------------------------------- | ----------------------------- |
| `domain/`     | Trace queries, projection, latch, frame model, location, bay rules, theme | nothing else                  |
| `paint/`      | 2D canvas drawing for walls, previews and the flipbook                    | `domain/`                     |
| `scene/`      | react-three-fiber components, pooled 3D objects, camera and picking       | `domain/`, `paint/`, `store/` |
| `ui/`         | React page components and their pure view models                          | `domain/`, `paint/`, `store/` |
| `store/`      | The zustand store: trace, cursor, location, modes and view data           | `domain/`                     |
| `plant/`      | Playback, loading, navigation and the presenter; no three.js              | all of the above              |
| `playground/` | `<Canvas>` and the page shell                                             | all of the above              |

`plant/boot.ts` is the composition root: it builds the pools and the plant modules,
wires their dependencies and returns the typed actions the page calls (`plant/actions.ts`).

## How a change reaches the screen

1. An action writes the store (cursor, location, latch mode, playing) and calls
   `present()`.
2. `plant/runtime/presenter.ts` builds one `FrameView` from `domain/frameModel.ts`,
   the ingress hold and the flipbook, and applies the pools in order.
3. Each pool (`scene/pool.ts`) has `apply(view)`, and optionally `release()` for a seek
   and `clear()` for a new trace. Sheet packets, stations, walls, previews, flights and
   the bubbles room are pools; the faceplate and event log are applied the same way.
4. `useFrame` steps move things and finish animations. They never change the cursor or
   the location.

- A play tick repaints lightly: unchanged page panels are skipped and wall plots debounce.
  `repaintKind` derives this from what changed, so callers pass no flags.
- **Page:** `plant/` publishes view data with `store/plantStore.ts`; components subscribe
  with narrow selectors. `publish` writes only values that changed.
- **Location:** one value (`domain/location.ts`): the plant, a bay room, or a path of
  drilled spans. Breadcrumbs and the Up button derive from it.
- **Viewer picks:** the flipbook page and the focused evaluate sheet are stored too,
  behind the small ports in `plant/state/`. A `faceNotice` stands in for the faceplate
  title or hint until the body is next rebuilt.
- **Scene registry:** `scene/sceneRegistry.ts` holds the refs components register and the
  per-frame steps they run. React does not re-render per frame.
- A new plant topology remounts every station, belt and pad mesh, so paint state never
  carries over.
- Sheet packets, span blocks, field flights and the collector-room set stay imperative
  pools inside component-owned groups.
- Canvas textures are passed to materials as constructor `args`: a `map` prop would retag
  them as sRGB and change their colours.

## Change guide

| Change                                  | Start in                                            |
| --------------------------------------- | --------------------------------------------------- |
| Bay chain or kind to bay                | `domain/plantBays.ts` (mirrors Python `plant_bays`) |
| Packet or chute colour                  | `domain/routeEncoding.ts`                           |
| Locations and bay load at the cursor    | `domain/projectL0.ts`                               |
| Presentation latch                      | `domain/feLatch.ts`                                 |
| Wall drawing                            | `paint/`                                            |
| A 3D object                             | `scene/`, shared parts in `scene/primitives/`       |
| A page element                          | `ui/`                                               |
| Entering or leaving a bay               | `plant/rooms/navigation.ts`                         |
| Stepping fields in the bubbles room     | `plant/rooms/flipbook.ts`                           |
| Collector (bubbles) room                | `scene/pools/collectorRoomSet.ts`                   |
| What a frame updates, and in what order | the pool list in `plant/boot.ts`                    |
| Keyboard shortcuts                      | `plant/input/keyboard.ts` (keys: `ui/uiChrome.ts`)  |

## Conventions and checks

`npm run check` in `docs/v2/factory3d-app` covers these rules:

| Rule                                                                                                                       | Enforced by                                                 |
| -------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- |
| Python signal adapters emit domain attrs only (no pace, animation or clip keys)                                            | `src/tests/architecture/test_factory3d_emit_conventions.py` |
| Wall painters do not read the clock or hardcode animation durations                                                        | `scripts/factory3d_invariants.mjs` (`painter-clock`)        |
| One `streamKey` definition; no animation birth timestamps in `plant/` or `scene/`                                          | `scripts/factory3d_invariants.mjs` (`single-stream-key`)    |
| Every module under `src/` is TypeScript                                                                                    | `scripts/factory3d_invariants.mjs` (`typescript-only`)      |
| Plant modules import runtime code only from their own folder and `state/`, never three.js; `scene/` never imports `plant/` | `scripts/factory3d_invariants.mjs` (`plant-boundaries`)     |
| Page elements are rendered by React; no `innerHTML` or element lookups                                                     | `scripts/factory3d_invariants.mjs` (`react-owns-dom`)       |

`factory3d_invariants.mjs` reports by default and fails with `--strict`; `npm run check`
runs it with `--strict`.

### Animation clock

Wall animations (threshold swords, the evaluate combo flash) are timed by
`factory3d-app/src/domain/animClock.ts`, the only module that reads the time:

- Each bay panel owns an `AnimLedger` (`panel.anim`). A painter asks
  `panel.anim.progress(kind, key)` and draws from the returned 0 to 1 value; the first read
  of a key starts the animation, so a new threshold value plays once and a repaint of the
  same value does not. A negative value means the animation's start delay is still running.
- Durations and delays live in one table (`ANIMATION_SPECS`). The "keep flushing the wall
  while animating" gate is `panel.anim.isAnimating()`, derived from that table, so it cannot
  drift from the durations.
- Seeking calls `panel.anim.clear()` so the animations replay from the new position.
- Painters must not call `performance.now()` or define durations; the `painter-clock`
  invariant enforces it.

### Bubbles room pacing

`factory3d-app/src/domain/interpretChoreography.ts` turns the emitted domain facts into a
per-field step plan: `think` when any bubble has `in_confusion_zone` or field
`confidence` is below the low-confidence bound, `quick` when nothing is confused and
`confidence >= 0.9`, otherwise `normal` (also when confidence is unknown). Runs of
consecutive `quick` fields are numbered so a character can slice through them as one
streak. The flipbook index stays the single step authority: Play waits `stepDwellMs`
for the current page's pace, Step moves one page via `nextStepIndex`, and the room hint
shows the pace. Python never sends pacing, only the confusion and confidence facts.

### Bubbles room set

While the bubbles-bay flipbook is on screen `scene/pools/collectorRoomSet.ts` keeps one `roomStage`
(`scene/roomStage.ts`): a floor carrying the sheet's preprocessed image, a footprint tile
per field (tinted by pace, current one outlined), one tower per bubble and a character.
The character walks to the front of the current field's bubbles, then thinks (confused
or low-confidence field), slices (confident streak) or idles. When it has worked the
field (`ACT_SECONDS`, and only once its towers have finished rising), the unmarked
towers (above the threshold) vanish, the marked ones stay, and each marked tower releases
its answer letter, which rises straight up through the existing field-string flights
and fades out. The set is built
on entering the room and disposed on leaving it, so no texture or geometry outlives the
room.

- **Positions** come from Python: each detection `bubble_items[]` row carries
  `center_x_px`, `center_y_px`, `bubble_width_px` and `bubble_height_px` on the processed
  sheet, and the sheet-wide `threshold_calculation` point carries `sheet_dimensions_px`.
  `domain/roomLayout.ts` turns them into sheet fractions, so the floor texture may be any size.
  The floor image is a preprocessor preview that can be stretched relative to the final
  sheet; fractions keep bubbles over their printed circles regardless. Traces without
  positions fall back to a grid of tiles and no towers.
- **Towers** (`roomTowers.ts`) stand on their bubble; height is proportional to the
  bubble's mean grey level (`towerHeight`, unfilled = tallest). Colour: confused amber,
  marked green, unmarked grey. A field's towers rise when the character reaches it.
- Floor textures are capped at 1024 px on the longest edge (`fitFloorSize`).
- The character is a primitive-shaped stand-in (`roomCharacter.ts`). A loaded glTF
  replaces it by returning the same `CharacterRig` (`object`, `apply`, `dispose`).
- the room set is the last pool applied, so it follows Play, Step and seeks through the
  flipbook index; it never keeps a timeline of its own.
- The bubbles room lives in the `track.bubbles_interpret` bay (the detect bay only carries means / fill % plots).
- The bubbles room camera aims between the wall and the floor (`scene/cameraRoom.ts`).
- **Free camera** (`scene/freeFly.ts`): `F` (or the footer Fly button) switches from OrbitControls to a
  game-style camera. Click the view to capture the mouse and look; W/A/S/D move along the view,
  Space/E go up, C/Q go down, Shift sprints, the wheel changes speed. `F` or `Esc` hands the camera back to
  orbit from where it stands. Double-click flights leave fly mode first.
- Panel animation timing, including the preprocessor preview intro, lives in the
  per-panel `anim` ledger; the invariants check bans any other birth timestamp.

### Browser smoke test

`npm run factory3d:smoke -- <url>` loads a built plant in a headless browser, steps playback
through the bubbles, collector and evaluate bays (selecting each, so the bubbles field flipbook is exercised) and fails on any uncaught exception or console
error. Serve the build first (`npm run build && npx vite preview --port 8765`).
