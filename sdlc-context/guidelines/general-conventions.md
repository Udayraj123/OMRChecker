# General Conventions

## Repository Workflows

### Setup & Installation
- **Install dependencies**: `uv sync` (installs with uv package manager)
  - Requires uv 0.7.8+ and Python 3.14+
  - See **Getting started**.

### Running OMRChecker
- **Standard execution**: `uv run main.py [-i input_dir] [-o output_dir] [-m mode]`
  - Input: Directory containing OMR sheet images + template.json + optional config.json
  - Output: CSV file with detected responses and scores
  - See **Getting started**.

- **Interactive layout setup**: `uv run main.py --setLayout`
  - Enables template.json editing and live preview of bubble detection
  - See **Entry Points**.

### Development & Testing
- **Format code**: `pre-commit run -a` (runs ruff and related hooks)
  - Must be run before committing
  - See **How to contribute** / **Code Formatting**.

- **Run tests**: `uv run pytest --cov-fail-under=70`
  - Minimum coverage: 70%
  - Test output: `./.github-pytest/pytest-output.xml`
  - See **Testing & Coverage**.

- **Type checking**: `uv run pyright` (via pre-commit)
  - Strict mode enabled in pyrightconfig.json
  - See **Type checking**.

- **Linting**: `uv run ruff check .` (via pre-commit)
  - Configuration in ruff.toml with extended rule sets
  - See **Code Style**.

## External Dependencies & Integrations

### Core Image Processing
- **OpenCV** (opencv-python + opencv-contrib-python):
  - Image I/O, color conversions, morphological operations
  - Feature detection (SIFT/SURF for alignment)
  - Used in src/processors/ and src/algorithm/template/alignment/
  - See **External Dependencies & Integrations**.

- **NumPy**:
  - Matrix operations, coordinate transformations
  - Bubble detection via threshold + morphological ops
  - See **External Dependencies & Integrations**.

- **Shapely**:
  - Geometric operations for bubble boundary detection
  - See **External Dependencies & Integrations**.

### Data & Configuration
- **Pandas**:
  - Aggregates responses into DataFrames
  - Exports to CSV/Excel
  - See **External Dependencies & Integrations**.

- **jsonschema**:
  - Validates template.json and config.json against defined schemas
  - src/schemas/ holds schema definitions
  - See **External Dependencies & Integrations**.

- **DotMap**:
  - Allows dot-notation access to config dictionaries (e.g., config.outputs.show_image_level)
  - See **External Dependencies & Integrations**.

### Specialized Detection
- **pyzbar**:
  - Barcode / QR code detection and decoding
  - Used in src/algorithm/template/detection/barcode/
  - See **External Dependencies & Integrations**.

- **easyocr** (optional):
  - Text recognition in OMR fields (e.g., question text, metadata)
  - Installed via `pip install OMRChecker[easyocr]`
  - Used in src/algorithm/template/detection/ocr/
  - See **External Dependencies & Integrations**.

### Visualization & Utilities
- **Matplotlib**:
  - Debug image generation (rotation stacks, detection steps)
  - See **External Dependencies & Integrations**.

- **Rich**:
  - Terminal tables, styled logging output
  - See **External Dependencies & Integrations**.

- **screeninfo**:
  - Display resolution detection for responsive debug windows
  - See **External Dependencies & Integrations**.

## Core Workflows

### OMR Sheet Processing Pipeline

```
Input Image(s) from Directory
    ↓
Validate Directory Structure:
    └── Check for template.json (required)
    └── Check for config.json (optional, per-directory overrides)
    ↓
Load Template:
    ├── Parse template.json (field definitions, bubble coords)
    ├── Load preProcessor plugins (order matters: Rotate → Align → Detect)
    └── Validate with jsonschema
    ↓
Preprocess Image:
    ├── Apply preProcessor chain (CropPage, AutoRotate, Contrast, Blur)
    ├── Generate debug images (show_image_level=4 shows all steps)
    └── Output: Aligned, normalized image
    ↓
Detect Bubbles:
    ├── Threshold image using Otsu or local adaptive threshold
    ├── Apply morphological ops (erode, dilate)
    ├── Contour analysis to find marked regions
    └── Output: List of detected bubble coordinates + confidence
    ↓
Align to Template:
    ├── Match detected bubbles to template layout
    ├── Handle sheet skew, rotation, scale variance
    └── Map detections to field/answer positions
    ↓
Optional: Barcode & OCR
    ├── If config.barcode enabled: detect/decode QR code
    ├── If config.ocr enabled: extract text from fields
    └── Enrich response metadata
    ↓
Evaluate Responses:
    ├── Load answer key from config.evaluation
    ├── Score each response (mark_per_question, negative_mark rules)
    ├── Compute total score
    └── Flag ambiguous/invalid responses
    ↓
Output:
    ├── CSV with columns: [Sheet ID, Q1, Q2, ..., Total Score, ...]
    ├── Debug images (if show_image_level > 0)
    └── Statistics table (processing time, detection confidence)
    ↓
Recursive: Process subdirectories with inherited/overridden config
```

### Configuration Hierarchy & Precedence
```
root/
├── template.json ← Loaded here; defines sheet geometry
├── config.json   ← Optional; global tuning (output, evaluation)
└── subdir1/
    ├── images/ ← OMR sheets to process
    └── config.json ← Overrides root config for this subtree
        └── evaluation.answer_key: {...}
```

See **Entry Point & Configuration**.

### Key Decision Points

**Q: When to use CropOnMarkers vs CropPage?**
- Use **CropOnMarkers** if sheets have reference markers (printed alignment dots)
- Use **CropPage** for auto-edge detection (more robust, no markers needed)
- See **Image Processing**.

**Q: Why does AutoRotate come before alignment?**
- AutoRotate detects sheet angle via feature matching (SIFT/SURF) and corrects it.
- Alignment then assumes a roughly axis-aligned sheet.
- Reversing the order breaks alignment quality.
- See **Image Processing**.

**Q: How to tune bubble detection for dark/light OMR sheets?**
- Adjust Contrast and Levels preprocessors in template.json.
- Use `show_image_level: 4` in config.json to debug each step.
- Tune BubblesThreshold parameters if bubbles are missed.
- See **Algorithm**.

## Python Style & Standards

### Code Formatting (Black/Ruff)
- **Line length**: 88 characters
- **Indentation**: 4 spaces
- **Target Python**: 3.14+
- All code must pass `ruff check .` and `ruff format .`
- See **Code Style**.

### Import Conventions
- Use `from __future__ import annotations` in all modules (FA rule)
- Sort imports: stdlib → third-party → local (isort; enabled via ruff)
- Avoid wildcard imports (`from x import *`) — disallowed by linter
- See **Code Style**.

### Exception Handling
- Do NOT use catch-all `except:` or `except Exception:` — use specific exceptions
- Enforce with BLE rule (disallow-blank-except)
- Example: `except IOError:` instead of `except Exception:`
- See **Code Style**.

### Variable & Module Naming
- **Modules**: lowercase with underscores (e.g., `image_utils.py`)
- **Classes**: PascalCase (e.g., `Template`, `BubblesThreshold`)
- **Functions/vars**: snake_case (e.g., `process_image`, `bubble_coords`)
- Avoid shadowing builtins (detected by A rule)
- See **Code Style**.

### Type Hints
- Use type hints on function signatures (required by pyright)
- Use `from __future__ import annotations` for forward refs
- Example: `def process_image(img: cv2.Mat) -> tuple[np.ndarray, list[tuple]]:`
- See **Type checking**.

### Comments & Docstrings
- Use minimal comments; prefer clear naming
- One-line comments only for non-obvious logic (e.g., algorithm choices)
- Do NOT add comments for every variable or function
- Example: `# Otsu's method breaks on low-contrast sheets; use adaptive threshold instead`

### Logging
- Use `src.utils.logger` (not print or logging.getLogger)
- Example: `logger.info("Processing sheet: %s", sheet_name)`
- Log levels can be tuned per module via config.json
- See **Logging**.

## Testing Standards

### Test Location & Naming
- Tests live in `src/tests/`
- Test files: `test_*.py` or `*_test.py`
- Test functions: `test_*` prefix
- Fixtures in `src/tests/__fixtures__/`
- Snapshots in `src/tests/__snapshots__/`
- See **Testing & Coverage**.

### Coverage Requirement
- Minimum: 70% (enforced in CI)
- Run locally: `uv run pytest --cov-fail-under=70`
- CI runs: `.github/workflows/test.yml`
- See **Testing & Coverage**.

### Sample Test Data
- Integration tests in `src/tests/test_all_samples.py`
- Sample OMR sheets: `src/tests/test_samples/sample{1,2}/`
  - Each sample has: template.json, config.json, images/, expected_output.csv
- See **Testing & Coverage**.

### Mocking & Fixtures
- Use pytest fixtures from `conftest.py` at root level
- Mock external dependencies (file I/O, image reading)
- Use `syrupy` for snapshot testing (in pyproject.toml dev deps)
- See **Testing & Coverage**.

## Version & Dependency Management

### Python Version
- Minimum: 3.14
- Tested: 3.14 (see .github/workflows/test.yml matrix)
- Use `uv` to manage virtual environment and lockfiles
- See **Getting started**.

### Dependency Pinning
- Core deps in pyproject.toml (versions pinned)
- Optional deps (easyocr) under [project.optional-dependencies]
- Dev deps in [dependency-groups].dev
- uv creates uv.lock for reproducible builds
- See **External Dependencies & Integrations**.

### Adding a Dependency
1. Update pyproject.toml (core) or [dependency-groups] (dev)
2. Run `uv sync`
3. Update uv.lock (auto-committed)
4. See **Getting started**.

## Documentation

### Contributing Guide
- Follow conventional commits: feat, fix, chore, docs, test, refactor
- Create separate branch per issue
- Run pre-commit before push
- See **How to contribute** / **Code Formatting**.

### Wiki & User Guide
- Main wiki: GitHub wiki (linked in README)
- Architecture diagrams, robustness notes, sample outputs
- See **Visuals**.

### Code Documentation
- Docstrings for public functions/classes (minimal)
- Inline comments for non-obvious algorithm choices
- See template.json examples in samples/
- See **Getting started**.
