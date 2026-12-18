# AutoRotate

Estimates sheet orientation against a reference image and rotates before other crops.

## Minimal JSON

```json
--8<-- "docs/snippets/auto_rotate.json"
```

## Key options

| Option | Role |
|--------|------|
| `referenceImage` | Upright reference photo (listed in `assets` for HTTP) |

## Try it

```bash
uv run main.py -i samples/2-omr-marker -o outputs/2-omr-marker
uv run main.py -i samples/experimental/7-auto-rotate/conditional-sets -o outputs/7-auto-rotate
```

## Pitfalls

- Reference must match the design; a different form yields a wrong angle.
- Run AutoRotate **before** CropOnMarkers when sheets arrive rotated.
