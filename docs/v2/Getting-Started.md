# Getting started

Install with [uv](https://docs.astral.sh/uv/), run a bundled sample, then point `-i` at your own sheet folder.

## Install

```bash
uv sync
# Optional extras:
uv sync --extra easyocr   # OCR fields
# QR / barcode also needs the host library: sudo apt install libzbar0
```

See the [README](https://github.com/Udayraj123/OMRChecker#getting-started) for OS packages and Windows notes.

## First run

```bash
uv run main.py -i samples/1-mobile-camera -o outputs/1-mobile-camera
```

Expect exit 0 and a `Results_*.csv` under the output directory. Roll number for this sample is `E503110026`.

## What each input file does

| File | Role |
|------|------|
| `template.json` | Page geometry, preprocessors, field blocks |
| `config.json` | Thresholds, debug levels, parallel workers, PDF params |
| `evaluation.json` | Optional answer key and scoring rules |

## Outputs explained

| Artifact | Meaning |
|----------|---------|
| `Results_*.csv` | One row per sheet that read successfully |
| `MultiMarkedFiles_*.csv` | Sheets with more than one mark where a single answer was expected |
| `ErrorFiles_*.csv` | Sheets that failed alignment / marker detection |
| `CheckedOMRs/` | Overlay images of detected bubbles (when `save_detections` is on); translucent watermark by default |
| `share.gif` | Compressed social GIF sampled from CheckedOMRs (on by default; tunable / off in some samples) |
| `ImageMetrics/` | Optional confidence / image metrics when enabled in config |

Raise `outputs.show_image_level` (0–6) in `config.json` to write intermediate debug images while tuning a template. Optional flags (`watermark`, `share_gif`, parallel workers, …) mapped to samples in `samples/FEATURE-FLAGS.md`.

## Next

- [Try it online](Try-it-online.md) — Codespaces, Colab, template editor
- [Templates](About-Templates.md) and [Preprocessors](preprocessors/index.md)
- [Configuration](About-Config.md) · [Evaluation](About-Evaluation.md) · [User guide](User-Guide.md)
