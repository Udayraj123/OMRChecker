# Concepts

## Pipeline

```
Input image
  → preprocessors (rotate, blur, contrast, crop / warp)
  → template alignment and field detection
  → optional barcode / OCR
  → optional evaluation against an answer key
  → CSV / Excel + checked images
```

The Core entry point is `process_sheet` (`src/core/`). The CLI and the HTTP adapter both call it.

## Three JSON files

| File | Owns |
|------|------|
| `template.json` | Geometry and ordered `preProcessors` |
| `config.json` | Thresholds, debug, parallel workers, PDF options |
| `evaluation.json` | Answer keys, marking scheme, conditional sets |

New behaviour is an optional `config.json` key with a default — not a new CLI flag.

## Field detection types

See the generated list: [field detection types](reference/field-detection-types.md).

Bubble fields use `BUBBLES_THRESHOLD`. OCR and barcode/QR are optional plugins (easyocr / native zbar).

## Preprocessors

Order matters: correct orientation and crop before reading bubbles. Overview: [Preprocessors](preprocessors/index.md).
