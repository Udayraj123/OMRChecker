# Contrast

Boosts separation between paper and marks.

## Minimal JSON

```json
--8<-- "docs/snippets/contrast.json"
```

## Key options

| Option | Role |
|--------|------|
| `mode` | `auto` adapts; other modes follow the processor schema |

## Try it

```bash
uv run main.py -i samples/community/JoyChopra1298 -o outputs/JoyChopra1298
```

## Pitfalls

- Too aggressive contrast can turn shadows into false marks — check CheckedOMRs.
