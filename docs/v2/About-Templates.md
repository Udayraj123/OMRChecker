# Templates

`template.json` defines page size, ordered preprocessors, and field geometry. The same file drives the CLI, HTTP API, `--setLayout`, and the web editor.

## Core keys

| Key | Meaning |
|-----|---------|
| `templateDimensions` | `[width, height]` after preprocessors |
| `bubbleDimensions` | Default bubble `[width, height]` |
| `preProcessors` | Ordered list — see [Preprocessors](preprocessors/index.md) |
| `fieldBlocks` | Named blocks of fields / scan boxes |
| `customBubbleFieldTypes` | Custom bubble value lists (`CUSTOM_*` names) |
| `outputImageShape` | Optional final overlay size |

## Field blocks

Each block sets `fieldDetectionType` (`BUBBLES_THRESHOLD`, `OCR`, or `BARCODE_QR`), labels, origin, gaps, and for bubbles a `bubbleFieldType`.

```json
"fieldBlocks": {
  "MCQ_Block_1": {
    "fieldDetectionType": "BUBBLES_THRESHOLD",
    "bubbleFieldType": "QTYPE_MCQ4",
    "fieldLabels": ["q1..5"],
    "origin": [60, 120],
    "bubblesGap": 36,
    "labelsGap": 44
  }
}
```

Generated field-type list: [field-detection-types.md](reference/field-detection-types.md).

## Custom bubble types

```json
"customBubbleFieldTypes": {
  "CUSTOM_YES_NO": {
    "bubbleValues": ["Y", "N"],
    "direction": "horizontal"
  }
}
```

Names must start with `CUSTOM_`. Built-ins include `QTYPE_INT`, `QTYPE_MCQ4`, `QTYPE_MCQ5`, and RTL variants.

## V1 → V2 migration notes

- `pageDimensions` → `templateDimensions`
- Top-level or per-processor `processingImageShape` (CropOnMarkers no longer requires its own)
- Removed unimplemented keys: `conditionalSets`, `sortFiles`, `alignment.maxMatchCount`, `alignment.anchorWindowSize`
- Field blocks no longer accept `bubbleValues` / `direction` (always taken from `bubbleFieldType`)
- Schema `$def` → `$defs`

## Editor and preview

- CLI: `uv run main.py --setLayout -i <dir>`
- HTTP: `POST /template/layout`, `POST /template/preview`, `GET /template/schema` — see [User Guide](User-Guide.md)
- Web UI: [Try it online](Try-it-online.md) (Vite app under `src/frontend`)
