# Sample feature-flag map

Where bundled samples turn on optional config / template keys (beyond defaults).

| Feature | Sample |
|---------|--------|
| Custom `outputs.watermark` (`{Roll}`, position, color) | `1-mobile-camera` |
| Custom watermark + `share_gif` tuning | `2-omr-marker`, `community/EricSoOSU` |
| Watermark on, `share_gif` off | `3-answer-key/using-csv` |
| `processing.max_parallel_workers` > 1 | `1-mobile-camera`, `2-omr-marker`, `community/UPSC-mock` |
| `allowMultiMarked: false` (roll / identifier) | `1-mobile-camera` (`Roll` block) |
| `shouldFailIfPageNotFound: true` | `1-mobile-camera` (`CropPage`) |
| `outputs.show_run_estimate` / `show_confidence_metrics` | `experimental/9-pdf` |
| `MedianBlur` preprocessor | `experimental/8-sorting/alphabetical` |
| `output_mode: moderation` | `experimental/8-sorting/alphabetical` |
| Builtin `QTYPE_MCQ5_RTL` (schema / docs) | `community/EricSoOSU/template-mcq5-rtl.json` |
| `TWO_LINES_HORIZONTAL` CropOnMarkers type | `experimental/1-timelines-and-dots/two-lines/template-two-lines-horizontal.json` |
| `extensions.training.geometry_corrector` (off by default) | no bundled sample turns it on; train via `scripts/train_geometry_corrector.py` |
| `extensions.training.block_shift_corrector` (off by default) | classical `experimental/2-template-shifts/alignment/config.json` stays off for CI; enable via sibling `config.block_shift.json` after placing gitignored `block_shift.pt` (train with `scripts/train_block_shift_corrector.py`, or copy a review checkpoint) |

`CropOnDotLines` is not a separate `preProcessors[].name`; dot/line layouts use `CropOnMarkers` with `type` presets (`FOUR_DOTS`, `TWO_LINES`, …).
