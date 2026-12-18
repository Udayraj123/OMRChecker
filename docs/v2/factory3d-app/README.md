# factory3d-app (Vite + React + TypeScript)

Typed React host for the factory3d playground. The Three runtime still lives in
`../factory3d/playground_boot.js` (extracted from `factory3d-playground.html`);
this app owns the DOM shell, catalog loader, and TypeScript contracts.

## Why React (and why the plant is still JS)

The **app** is typed React: catalog, shell, contracts under `src/types/`, and a
few pure helpers with Vitest (`routeEncoding.ts`, `passWaveGantt.ts`). The
**plant** stays in `playground_boot.js` on purpose — it was extracted from the
old HTML demo as one mountable Three runtime so UX could ship without freezing
a ~5k-line imperative scene into TS/R3F mid-flight. ESLint still lints the JS;
`factory3d-modules.d.ts` is the typed edge.

**“Everything typed” path (gradual, not a big bang):** (1) keep extracting pure
concerns from boot into `../factory3d/*.js`; (2) promote stable modules to
`.ts` (or mirror them in `src/` with tests, as route/PassWave already do);
(3) only then optional **R3F** — re-home the canvas under React Three Fiber and
keep paint helpers. R3F is parked (port step 4); extraction is the active lever.

## Production checks (mirror `ts/`)

```bash
cd docs/v2/factory3d-app
npm ci
npm run check    # typecheck + eslint + prettier + knip + vitest
npm run build    # typecheck + vite production bundle
```

| Script                    | Role                                           |
| ------------------------- | ---------------------------------------------- |
| `typecheck`               | `tsc --noEmit`                                 |
| `lint`                    | ESLint flat config (React/TS) + factory3d JS   |
| `format` / `format:check` | Prettier (same knobs as `ts/.prettierrc.json`) |
| `knip`                    | Unused files / exports / deps (`knip.json`)    |
| `test`                    | Vitest (`routeEncoding`, PassWave, evaluate)   |
| `check`                   | typecheck + lint + format:check + knip + test  |
| `build`                   | typecheck + Vite production build              |
| `preview:8765`            | Serve `dist/` on `0.0.0.0:8765`                |

**Lean quality set:** keep `tsc` + ESLint + Prettier + Vitest; add **Knip** (wired)
for dead deps/exports. Skip Sonar (heavy), Oxlint (overlaps ESLint), and
dependency-cruiser until module boundaries need CI gates (`ARCHITECTURE.md`).

CI: `.github/workflows/factory3d-app.yml` runs `npm run check` then `npm run build`.

## Dev

```bash
cd docs/v2/factory3d-app
npm install
# public/samples → ../samples (ndjson + preview JPEGs)
ln -sfn ../../samples public/samples
npm run dev
```

Open http://localhost:5173 — catalog loader is viewport-centered, then the plant
mounts.

### Production preview on :8765

```bash
npm run build
npm run preview:8765
```

**Working URL:** http://127.0.0.1:8765/

## Readable plant symbols

Unclear short names in the boot runtime were renamed for greppability, for
example:

| Old                   | New                                      |
| --------------------- | ---------------------------------------- |
| `L0_STATIONS`         | `plantStations`                          |
| `DIVERT_FROM`         | `divertHubOrigin`                        |
| `answerStreamSprites` | `fieldStringSprites`                     |
| `ppImageCache`        | `preprocessorPreviewCache`               |
| `lastFaceSig`         | `lastFaceplateSignature`                 |
| `rainChips`           | `durationRainChips`                      |
| `timer` (rAF)         | `playFrameRequestId` (cancelled on stop) |

Layout / stream palette hardcodes live in `../factory3d/plant_theme.js`.

## Types

| Module                 | Covers                                         |
| ---------------------- | ---------------------------------------------- |
| `src/types/events.ts`  | NDJSON `FactoryEvent` / attrs                  |
| `src/types/bays.ts`    | Stage / sink / `pp.*` bay ids                  |
| `src/types/attrs.ts`   | `route_reason`, diagnosis, routed meta         |
| `src/types/cache.ts`   | Preview LRU cache keys                         |
| `src/routeEncoding.ts` | Vivid chute / packet colors (synced with boot) |
| `src/passWaveGantt.ts` | PassWave bars derived from phase events        |

## Port order

1. Catalog + seek HUD in React (center loader) — done
2. Mount `playground_boot.js` + consume route attrs / vivid encodings — done
3. PassWave Gantt strip (derive from existing phase events) — done
4. Move canvas into R3F; keep paint helpers — **parked / later**
5. Log viewer tab (virtualized) — **shipped v1** (boot `#event-log`)
