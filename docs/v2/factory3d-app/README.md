# factory3d-app

The factory3d plant: a Vite app in strict TypeScript, React and react-three-fiber that
replays OMR traces for debugging accuracy and confidence tuning. Module map:
[`../factory3d/ARCHITECTURE.md`](../factory3d/ARCHITECTURE.md).

## Dev

```bash
cd docs/v2/factory3d-app
npm install
# public/samples links to ../../samples (NDJSON and preview JPEGs)
npm run dev
```

Production preview: `npm run build && npm run preview:8765`, then http://127.0.0.1:8765/

## Checks

| Script                     | Does                                                  |
| -------------------------- | ----------------------------------------------------- |
| `check`                    | typecheck, ESLint, Prettier, Knip, invariants, Vitest |
| `build`                    | typecheck and production bundle                       |
| `factory3d:smoke -- <url>` | loads a built plant headless and fails on any error   |

CI (`.github/workflows/factory3d-app.yml`) runs `check` then `build`.
