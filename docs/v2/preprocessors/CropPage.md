# CropPage

Finds the page contour and warps it to a rectangle. Use when there are **no** reliable printed markers.

## Minimal JSON

```json
--8<-- "docs/snippets/crop_page.json"
```

## Key options

| Option | Role |
|--------|------|
| `morphKernel` | Closing kernel that joins edge fragments before contour search |

## Try it

```bash
uv run main.py -i samples/community/UPSC-mock -o outputs/UPSC-mock
```

`samples/1-mobile-camera` also uses CropPage **with** CropOnMarkers (page find, then marker warp).

## Pitfalls

- Shadows and dark desk edges can look like page borders — prefer CropOnMarkers when markers exist.
- Very low resolution or clipped corners make the contour fail (`SheetDetectionError` → ErrorFiles row).
