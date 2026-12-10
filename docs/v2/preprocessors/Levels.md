# Levels

Stretches intensity between `low` and `high` (fraction of the value range) before detection.

## Minimal JSON

```json
--8<-- "docs/snippets/levels.json"
```

## Key options

| Option | Role |
|--------|------|
| `low` | Black point (0–1) |
| `high` | White point (0–1) |

## Try it

```bash
uv run main.py -i samples/experimental/3-feature-based-alignment -o outputs/3-feature-based-alignment
```

## Pitfalls

- `low` ≥ `high` is invalid; keep a gap that still preserves bubble interiors.
