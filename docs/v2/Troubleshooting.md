# Troubleshooting

## Sheet never aligns

1. Set `"show_image_level": 4` (or higher) in `config.json` and re-run.
2. Confirm marker / dot / line zones still contain the feature after any prior CropPage.
3. Widen zone margins a few pixels; keep them below half a bubble row when shifting block origins.
4. Verify `referenceImage` / marker files sit next to `template.json` (or are uploaded as HTTP `assets`).

## Empty or multi-marked answers

- Lower `thresholding.GLOBAL_PAGE_THRESHOLD` for faint pencil (see `samples/community/samuelIkoli`).
- Check block `origin` against a warped-page grid — one-row aliasing looks like multi-marks.
- Confirm `bubbleFieldType` / `customBubbleFieldTypes` match the printed order (RTL helpers: `QTYPE_MCQ4_RTL`, `QTYPE_MCQ5_RTL`).

## OCR / QR skips

- OCR: `uv sync --extra easyocr`
- QR: host `libzbar0` (`apt install libzbar0`)

## Parallel runs look flaky

- Each sheet gets a template copy; set `processing.max_parallel_workers` (1–64) in `config.json`.
- OpenCV GUI windows force a single worker — keep `OMR_CHECKER_CONTAINER=true` in CI / Codespaces.

## Calibration checklist

| Lever | How |
|-------|-----|
| Zone margins | Inspect CropOnMarkers debug crop |
| `processingImageShape` | Match marker scale; avoid duplicate fighting shapes |
| Block origins | Darkness search under scan boxes, window &lt; half a row |
| Thresholds | Confidence metrics (`outputs.show_confidence_metrics`) |
| Debug levels | Named levels via `DebugImages` / `show_image_level` |
