# MedianBlur

Removes salt-and-pepper noise while keeping edges sharper than a large Gaussian.

## Minimal JSON

```json
--8<-- "docs/snippets/median_blur.json"
```

Example enablement: `samples/experimental/8-sorting/alphabetical` (not part of the CSV snapshot suite).

## Key options

| Option | Role |
|--------|------|
| `kSize` | Odd window size |

## Pitfalls

- Odd sizes only; even values fail validation.
- Over-blurring merges neighbouring bubbles — start at 3 or 5.
