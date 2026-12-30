# CropOnMarkers

Locates printed markers / dots / lines and warps the page to the template. Prefer this over CropPage when the design has anchors.

## Types

| `options.type` | Anchors | Sample |
|----------------|---------|--------|
| `FOUR_MARKERS` | Corner marker images | `samples/1-mobile-camera` |
| `FOUR_DOTS` | Four printed dots | `samples/experimental/1-timelines-and-dots/four-dots` |
| `TWO_DOTS_ONE_LINE` | Two dots + one line | `samples/experimental/1-timelines-and-dots/two-dots-one-line` |
| `TWO_LINES` | Two timeline lines | `samples/community/JoyChopra1298` |
| `TWO_LINES_HORIZONTAL` | Horizontal pair (top + bottom lines) | `samples/experimental/1-timelines-and-dots/two-lines/template-two-lines-horizontal.json` (+ snippet; no matching photo run yet) |

## Minimal JSON (FOUR_MARKERS)

```json
--8<-- "docs/snippets/crop_on_markers_four_markers.json"
```

### FOUR_DOTS

```json
--8<-- "docs/snippets/crop_on_markers_four_dots.json"
```

### TWO_DOTS_ONE_LINE

```json
--8<-- "docs/snippets/crop_on_markers_two_dots_one_line.json"
```

### TWO_LINES

```json
--8<-- "docs/snippets/crop_on_markers_two_lines.json"
```

### TWO_LINES_HORIZONTAL

```json
--8<-- "docs/snippets/crop_on_markers_two_lines_horizontal.json"
```

## Key options

| Option | Role |
|--------|------|
| `type` | Marker layout preset |
| `referenceImage` / `marker` assets | Template-matching image for `FOUR_MARKERS` |
| `processingImageShape` | Working `[height, width]` during detection (optional; code defaults) |
| `markerDimensions` | Expected marker size in the processing image |
| `tuningOptions` | Rescale range and match thresholds |
| Zone margins | Dot / line zones must keep the feature inside the crop |

## Warp methods

Dot / line layouts use the shared warp path (`enableCropping`, optional `REMAP_GRIDDATA`). Keep zone margins inside the image — a truncated zone collapses the homography (see `samples/experimental/1-timelines-and-dots/warp-on-points`).

## Try it

```bash
uv run main.py -i samples/1-mobile-camera -o outputs/1-mobile-camera
```

## Pitfalls

- Marker file missing → typed `FileNotFoundError` / HTTP 400.
- Zones too tight after a prior CropPage → empty ErrorFiles row for that sheet.
- Do not place a second `processingImageShape` that fights the marker crop (see conditional-sets sample history).
