# FeatureBasedAlignment

Aligns the sheet to a clean reference using feature matching (SIFT-style). Useful when markers are weak but a good upright scan exists.

## Minimal JSON

```json
--8<-- "docs/snippets/feature_based_alignment.json"
```

## Key options

| Option | Role |
|--------|------|
| `reference` | Reference image path |
| `maxFeatures` | Feature budget |
| `goodMatchPercent` | Keep the strongest matches |
| `2d` | Planar homography vs richer warp |

## Try it

```bash
uv run main.py -i samples/experimental/3-feature-based-alignment -o outputs/3-feature-based-alignment
```

## Pitfalls

- Needs textured content; blank margins give few matches.
- Pair with [Levels](Levels.md) when the photo is flat mid-grey.
