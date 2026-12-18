# Validation Rules

## Configuration & Schema Validation

### Template Schema (template.json)
- [ ] **bubbles**: Array of [x, y, width, height] coordinates (all positive integers)
- [ ] **fields**: Array of field objects with:
  - [ ] **name**: Non-empty string (e.g., "Q1", "Question 1")
  - [ ] **field_blocks**: Array of bubble positions or answer mappings
  - [ ] **answers**: Mapping of detected bubble index → answer value (e.g., {0: "A", 1: "B"})
- [ ] **preProcessors**: Array of valid processor names (registered in src/processors/manager.py)
  - [ ] Processor order is sensible: AutoRotate → Alignment → Detection
- [ ] **barcode** (optional): Configuration for barcode detection (if present)
- [ ] **ocr** (optional): Configuration for OCR regions (if present)

### Config Schema (config.json)
- [ ] **outputs**: Object with:
  - [ ] **show_image_level** (0–4): Integer, default 0 (no debug images)
  - [ ] **show_logs_by_type**: Dict of logger name → log level (INFO, DEBUG, WARN, ERROR)
- [ ] **evaluation** (optional): Object with:
  - [ ] **answer_key**: Dict of question ID → answer (e.g., {"Q1": "A", "Q2": "B"})
  - [ ] **mark_per_question**: Positive number (default 1)
  - [ ] **negative_mark**: Non-negative number (default 0)
  - [ ] **correct_mark_type**: "fixed" or "percent" (if multi-mark sheets)
- [ ] **tuning** (optional): Custom tuning parameters per directory

## Image & Coordinate Validation

### Image Input
- [ ] Image file exists and is readable (use PathUtils.get_image_file_paths())
- [ ] Image format is supported (PNG, JPG, TIFF, BMP, etc.)
- [ ] Image dimensions are reasonable (min 640×480, max 8192×8192)
- [ ] Image has valid number of channels (1 = grayscale, 3 = BGR, 4 = BGRA)

See **Utilities**.

### Bubble Coordinates
- [ ] Template bubble coordinates are within image bounds (0 ≤ x,y < image.width/height)
- [ ] Bubble width/height are positive and reasonable (min 5px, max 200px for typical OMR)
- [ ] Bubbles do not overlap (or overlap tolerance is documented)
- [ ] Detected bubbles are close to template positions (tolerance: ±10px typical)

See **Algorithm**.

### Sheet Alignment
- [ ] After rotation, sheet is roughly axis-aligned (rotation angle < 10° residual)
- [ ] Detected bubble positions deviate < 5% from template (after alignment)
- [ ] Alignment confidence is > 0.5 (otherwise flag as ambiguous)

See **Algorithm**.

## Evaluation & Scoring Validation

### Answer Key Format
- [ ] All questions in answer_key map to questions defined in template fields
- [ ] Each answer is a single character (A, B, C, D, etc.) or empty string (blank)
- [ ] No duplicate questions in answer_key

See **Algorithm**.

### Response Validation
- [ ] Detected responses (marked bubbles) are within valid range (0–4 for 5-bubble field, etc.)
- [ ] Ambiguous responses (multiple bubbles marked) are flagged
- [ ] Blank responses (no bubble marked) are recorded as such
- [ ] Response confidence is recorded (for manual review if low confidence)

### Scoring Rules
- [ ] mark_per_question is non-negative (typical: 1)
- [ ] negative_mark is non-negative (typical: 0 or 0.25)
- [ ] Final score is clamped to [0, max_possible] (no negative scores unless explicitly allowed)
- [ ] max_possible = (count_questions × mark_per_question)

See **Algorithm**.

## Data Integrity & Output

### CSV/Excel Output
- [ ] Output file is created in specified output_dir
- [ ] Column headers match template fields (no reordering between runs)
- [ ] Each row corresponds to one processed sheet (in consistent order)
- [ ] CSV uses proper quoting to prevent formula injection (csv.QUOTE_NONNUMERIC)
- [ ] Numeric scores are properly formatted (e.g., 25.5, not "25.5 ")
- [ ] No trailing/leading whitespace in response data

See **Entry Point & Configuration**.

### Statistics & Metadata
- [ ] Processing time per sheet is recorded and summarized
- [ ] Detection success rate is computed (% of bubbles successfully detected)
- [ ] Average confidence across detected bubbles is logged
- [ ] Warnings/errors per sheet are aggregated and reported

See **Utilities**.

## Directory & File Structure

### Input Directory Structure
```
inputs/
├── template.json (required)
├── config.json (optional)
├── image1.jpg
├── image2.jpg
└── subdir/
    ├── config.json (optional; overrides parent)
    └── image3.jpg
```

- [ ] At least one template.json must exist (at root or parent dir)
- [ ] All images are discovered recursively (no hard limits)
- [ ] Subdirectories inherit parent template unless they have their own

See **Entry Point & Configuration**.

### Output Directory Structure
```
outputs/
├── responses.csv (main result)
├── responses_debug.csv (if evaluation enabled)
├── image1_marked.jpg (if show_image_level > 0)
├── image1_rotation.jpg (rotation debug)
├── image1_bubbles.jpg (bubble detection debug)
└── stats.txt (summary)
```

- [ ] Output directory is created if missing
- [ ] Output files use consistent naming (e.g., `{sheet_name}_{step}.jpg`)
- [ ] CSV is always created (main deliverable)
- [ ] Debug images are optional (controlled by show_image_level)

## Backwards Compatibility

### Schema Versioning
- [ ] Breaking schema changes require a version bump in src/schemas/constants.py
- [ ] Old schema versions are supported or deprecated gracefully
- [ ] Migration guide is provided in docs/ if schema changes

### Template.json Migration
- If preProcessor names change (e.g., "AutoAlign" → "FeatureBasedAlignment"):
  - [ ] Old name is still recognized (with deprecation warning)
  - [ ] New name works as expected
  - [ ] Documentation clarifies the rename

### Config.json Compatibility
- If new evaluation fields are added:
  - [ ] Defaults are applied if fields are missing
  - [ ] Unknown keys are logged as warnings (not errors)
  - [ ] No silent ignoring of typos (use schema validation)

## Performance Validation

### Processing Speed
- [ ] Baseline: 200+ OMRs per minute (without optimization)
- [ ] No significant regression in speed after changes
- [ ] Memory usage is reasonable (< 2 GB for 1000 sheets in batch)

See **Features**.

### Image Resolution
- [ ] Supports minimum 640×480 (mobile camera)
- [ ] Tested on typical scanner output (300–600 DPI = 2000–5000px)
- [ ] Handles high-res images without memory exhaustion

See **Features**.

## Testing Requirements

### Unit Tests
- [ ] All public functions have at least one test
- [ ] Edge cases are covered (empty image, blank sheet, multi-mark, no marks)
- [ ] Error conditions raise expected exceptions

See **Testing & Coverage**.

### Integration Tests
- [ ] Sample1 and Sample2 in src/tests/test_samples/ pass
- [ ] Known answer keys produce correct scores
- [ ] CSV output format is stable across runs
- [ ] Debug images are generated correctly (when enabled)

See **Testing & Coverage**.

### Coverage
- [ ] Minimum 70% code coverage (enforced in CI)
- [ ] Critical paths (detection, alignment, scoring) have > 80% coverage
- [ ] New code brings coverage up, not down

See **Testing & Coverage**.

## Runtime Validation

### Graceful Degradation
- [ ] If barcode detection fails, processing continues (barcode is optional)
- [ ] If OCR fails, processing continues (OCR is optional)
- [ ] If a single sheet fails, others are still processed (batch robustness)
- [ ] Missing config.json → use defaults, continue

### Error Reporting
- [ ] Errors are logged with context (which sheet, which step)
- [ ] Summary of failures is printed at end (count of errors, warnings)
- [ ] Debug mode (--debug) shows full stack traces
- [ ] Production mode hides internals, shows user-friendly message

See **Logging**.

## Linting & Type Checking

### Pre-commit Checks
- All code must pass:
  - [ ] `ruff check .` (formatting, imports, naming, exception handling)
  - [ ] `ruff format .` (auto-format)
  - [ ] `pyright` (strict type checking)

See **Code Formatting**.

### CI/CD Validation
- [ ] GitHub Actions run linting and tests on every PR
- [ ] PR cannot be merged if CI fails
- [ ] Coverage report is posted to PR (via pytest-coverage-comment)

See **Testing & Coverage**.

---

**Summary**: Validate all inputs (images, config, coordinates), ensure consistent output format, maintain backward compatibility, meet coverage/performance targets, and enforce linting/type checks via pre-commit and CI.
