---
product: OMRChecker
generated_by: sdlc-bootstrap-agent-context
generated_at: 2026-08-18T22:40:00Z
synced_to_commit: 4f201db8a1525561f18995d59b8f359b63d935c9
---

# OMRChecker Agent Context

Evaluate OMR sheets fast and accurately using a scanner or mobile phone.

## Overview

OMRChecker is a Python-based Optical Mark Recognition (OMR) evaluation software that automatically detects and interprets human-marked data on OMR sheets. It supports flexible template-driven configurations, mobile camera images, scanner inputs, and provides detailed evaluation metrics.

**Key Capabilities:**
- Image processing from scanner and mobile camera sources
- Configurable OMR sheet templates (JSON-based)
- Barcode detection and OCR support
- Automated sheet alignment and rotation
- CSV/Excel output with score evaluation
- Rich visual debug output

## Guidelines

Follow `sdlc-context/guidelines/` for standard rules. Add project-specific rules to `sdlc-context/custom/` using prefixes like `CR-001`, `DR-001`, `PC-001`. Custom rules take precedence over standard rules.

## Product

- **Project**: OMRChecker
- **Language**: Python 3.11+
- **Repository**: Personal open-source project
- **Maintainer**: udayraj123
- **License**: MIT

## Repository Workflows

| Workflow | Command | See |
|----------|---------|-----|
| Install dependencies | `uv sync` | **Getting started** |
| Run OMR checking | `uv run main.py [-i input_dir] [-o output_dir] [-m mode]` | **Getting started** |
| Layout configuration | `uv run main.py --setLayout` | **Entry Points** |
| Run tests | `uv run pytest --cov-fail-under=70` | **Testing & Coverage** |
| Code formatting | `pre-commit run -a` | **Code Formatting** |
| Type checking | `uv run pyright` | **Type checking** |
| Linting | `uv run ruff check .` | **Code Style** |

## External Dependencies & Integrations

| Component | Purpose |
|-----------|---------|
| OpenCV (`opencv-python`, `opencv-contrib-python`) | Image processing, marker detection, alignment |
| NumPy | Numerical operations, matrix transformations |
| Pandas | Data aggregation, CSV/Excel output |
| jsonschema | Config/template validation |
| Shapely | Geometric operations, bubble detection |
| pyzbar | Barcode reading (QR codes, etc.) |
| easyocr (optional) | OCR for bubble field detection |
| Rich | Terminal output formatting |
| DotMap | Configuration object access |
| Matplotlib | Visualization, debug image generation |

## Code Review (Desk)

Follow **Review Checklist** under Guidelines. For automated review across changed files:
```bash
sdlc-review-code
```

## Core Modules

### Entry Point & Configuration
- **main.py** — CLI argument parser, invokes `src.entry.entry_point()`
- **src/entry.py** — Recursive directory processor, template/config loader, orchestrates the pipeline

### Image Processing (`src/processors/`)
Plugin-based architecture for preprocessing images:
- **CropPage**, **CropOnMarkers** — Page boundary detection and cropping
- **AutoRotate** — Automatic sheet orientation correction (angle detection via feature matching)
- **Contrast**, **Levels**, **GaussianBlur**, **MedianBlur** — Contrast adjustment and noise reduction
- **FeatureBasedAlignment** — Aligns sheets using SIFT/SURF features

### Algorithm (`src/algorithm/`)

#### Template & Layout (`src/algorithm/template/`)
- **Template** — Loads and validates template.json; holds sheet geometry (bubble positions, field layouts)
- **FieldBlock** — Represents groups of bubbles (questions, options)
- **Field** — Individual bubble position and answer mapping
- **Detection** — Detects bubble marks via threshold + morphological ops
  - **BubblesThreshold** — Adaptive thresholding to isolate marked bubbles
  - **Barcode** — QR/barcode detection and decoding
  - **OCR** — Text recognition in fields (optional, via easyocr)
- **Alignment** — Aligns detected bubbles to template layout (handles skew, rotation, scale)

#### Evaluation (`src/algorithm/evaluation/`)
- **EvaluationConfig** — Parses answer keys and scoring rules
- **evaluate_concatenated_response** — Scores responses against answer keys, applies penalties

### Schema & Configuration (`src/schemas/`)
- **template_schema.py** — Validates template.json structure (fields, bubbles, preProcessors)
- **config_schema.py** — Validates config.json (output modes, debug levels, log filters)
- **evaluation_schema.py** — Validates answer keys and evaluation rules

### Utilities (`src/utils/`)
- **image.py** — Image I/O, color space conversions, visualization
- **file.py** — File discovery, directory iteration
- **parsing.py** — Config/template file loading
- **interaction.py** — User prompts, statistics aggregation
- **logger.py** — Structured logging with level filtering
- **constants.py** — Magic constants (filenames, output modes, thresholds)

### Testing (`src/tests/`)
- **test_all_samples.py** — Integration tests for all sample OMR sheets
- Sample fixtures under `src/tests/test_samples/sample{1,2}/` with template.json + images

## Architecture

### Processing Pipeline

```
Input Image(s)
    ↓
[Preprocess: Rotate, Blur, Contrast, Crop]
    ↓
[Template Alignment: Detect bubbles → Align to layout]
    ↓
[Barcode/OCR: Optional metadata extraction]
    ↓
[Evaluation: Score responses, apply rules]
    ↓
CSV/Excel Output + Debug Visuals
```

### Configuration Hierarchy
```
template.json (parent dir)
    ├── preProcessors: [CropPage, AutoRotate, Contrast, ...]
    ├── fields: [FieldBlock definitions with bubble coords]
    ├── barcode: [optional barcode detection config]
    └── ocr: [optional OCR regions]

config.json (input dir or subdirs)
    ├── outputs: { show_image_level, show_logs_by_type, ... }
    ├── evaluation: { answer key, penalty rules, ... }
    └── [tuning overrides per directory]
```

## Key Conventions

### Template JSON Structure
Templates define OMR sheet geometry. Critical fields:
- **bubbles**: List of `[x, y, width, height]` positions (pixel coordinates)
- **fields**: Grouped bubbles with answer mappings (`"A"`, `"B"`, etc.)
- **preProcessors**: Ordered image enhancement steps (see src/processors/)

### Configuration (`config.json`)
- **show_image_level** (0–4): Debug image output verbosity; 0=none, 4=all steps
- **show_logs_by_type**: Dict of logger names → log level (INFO, DEBUG, WARN)

### Answer Key & Evaluation
Specify correct answers and scoring rules in `config.json:evaluation`:
```json
{
  "evaluation": {
    "answer_key": {"Q1": "A", "Q2": "D", ...},
    "mark_per_question": 1,
    "negative_mark": 0.25
  }
}
```

### Commit Conventions
Use [conventional commits](https://www.conventionalcommits.org/):
- `feat:` — new feature
- `fix:` — bug fix
- `chore:` — maintenance (deps, config)
- `docs:` — documentation
- `test:` — test additions/fixes
- `refactor:` — code reorganization

### Code Style
- **Line length**: 88 characters (`ruff format`)
- **Linter**: ruff with `select = ["ALL"]` minus the ignores in `ruff.toml`; target Python 3.11
- **Type checking**: pyright `basic`, stricter for `src/core` and `src/server`
- **Pre-commit hooks**: ruff check and format on commit; pyright and tests on push

### Testing & Coverage
- **Framework**: pytest
- **Minimum coverage**: 70%
- **Command**: `uv run pytest --cov-fail-under=70`

## Anti-Patterns

- **Do not** hardcode bubble coordinates; use template.json
- **Do not** skip preprocessor plugins; always validate preProcessor order (rotation before alignment)
- **Do not** assume fixed image resolution; use template-relative coordinates
- **Do not** catch all exceptions; BLE rule enforces specific exception types
- **Do not** use wildcard imports; FA rule enforces `from __future__ import annotations`
- **Do not** skip pre-commit checks; enforce locally and in CI

## Entry Points

- **CLI**: `python3 main.py [--setLayout] [-i input_dir] [-o output_dir] [-m mode]`
- **Python**: `from src.entry import entry_point; entry_point(Path("inputs"), args_dict)`

## Output Modes

| Mode | Purpose |
|------|---------|
| `default` | Standard OMR evaluation, CSV output |
| `setLayout` | Interactive template layout editor |
| `moderation` | Alternative evaluation mode |

## Troubleshooting

**Sheet alignment fails**: Adjust preProcessor order or bubble thresholds in config.json (show_image_level=4 shows debug steps).
**Missing dependencies on Linux**: Install OpenCV build deps (see **Getting started**).
**Test coverage drops**: Add tests to `src/tests/` for new detection/evaluation logic.

---

Generated by sdlc-bootstrap-agent-context on 2026-08-18.
