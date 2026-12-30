---
product: OMRChecker
module: algorithm
generated_by: sdlc-bootstrap-agent-context
generated_at: 2026-08-18T23:15:00Z
synced_to_commit: 4f201db8a1525561f18995d59b8f359b63d935c9
---

# Algorithm Module — OMRChecker Agent Context

Core algorithms for OMR sheet geometry (template + alignment) and answer evaluation (scoring + response matching).

**Scope**: `src/algorithm/` — stateless template management and deterministic evaluation logic.
**Parent Context**: See root [AGENTS.md](../AGENTS.md) for repo workflows, dependencies, and guidelines.

---

## Domain

The Algorithm module is responsible for **two distinct responsibilities**:

### 1. Template & Layout Management (`src/algorithm/template/`)
Loads, validates, and manages OMR sheet geometry — bubble positions, field groupings, alignment targets, and detection parameters. The directory Template is **not mutated during processing** (one template per directory tree): `Template.apply_preprocessors` returns a per-file copy (`get_copy_for_file`) that owns its field blocks, fields, scan boxes and detection runner, so per-sheet shifts and aggregates stay on that copy.

**Key Entities:**
- **Template** — Root facade; loads template.json; holds FieldBlocks, preprocessing config, and delegates to TemplateLayout
- **TemplateLayout** — Parses bubbles, fields, custom labels, output columns; applies preprocessors
- **FieldBlock** — Groups of Fields (questions/options); stores bounding box + alignment zones
- **Field** — Individual bubble position `[x, y, width, height]`; maps to answer key (e.g., `"A"`, `"B"`, `"*"`)

**Data Flow:**
```
template.json (parent dir)
    ↓
TemplateLayout loads + parses JSON
    ↓
FieldBlocks built with Fields
    ↓
Preprocessors configured + chained
    ↓
Alignment zones + detection thresholds set
    ↓
Ready for image matching
```

### 2. Evaluation & Response Matching (`src/algorithm/evaluation/`)
Loads answer keys, scoring rules, and conditional evaluation sets (e.g., "use different keys for Set-A vs Set-B based on barcode"). Applies deterministic matching: user marks → detected response → score.

**Key Entities:**
- **EvaluationConfig** — Root loader; manages default answer key + conditional sets
- **EvaluationConfigForSet** — Answer key, marking schemes, penalty rules for one evaluation set
- **AnswerMatcher** — Parses answer items (single, multiple-correct, weighted); matches user responses to answer verdicts
- **SectionMarkingScheme** — Scores per-question; applies mark deltas (correct/incorrect/partial/bonus)

**Data Flow:**
```
config.json:evaluation (per-directory)
    ↓
EvaluationConfig loads + validates
    ↓
Conditional sets parsed (name + regex matcher)
    ↓
AnswerMatcher instantiated per question
    ↓
At score time: detect user marks → match to answer → apply deltas
    ↓
Final score + verdict array
```

---

## Conventions

### Template JSON Format

**Required Fields:**
- `bubbleDimensions: [width, height]` — Pixel size of one bubble
- `templateDimensions: [width, height]` — Full sheet page dimensions
- `fieldBlocks: []` — Groups of bubbles with positions + answer mappings

**Optional Fields (with defaults):**
- `preProcessors: []` — Ordered image enhancement steps (e.g., AutoRotate, Contrast)
- `alignment: { margins, maxDisplacement }` — Alignment tuning per field block
- `customBubbleFieldTypes: {}` — Custom field type detectors
- `emptyValue` — Default empty response marker (e.g., `"-"`)
- `outputColumns: []` — Which fields appear in CSV output
- `customLabels: {}` — User-defined column labels
- `processingImageShape: [height, width]` — Internal processing resolution (default: template dimensions)

### Answer Key & Evaluation Configuration

**Required Fields in `config.json:evaluation`:**
- `answer_key: { "Q1": "A", "Q2": ["A", "B"], ... }` — Correct answers per question
- `mark_per_question: N` — Points for a correct answer
- `negative_mark: N` — Points deducted for an incorrect answer
- `partial_mark_scheme: []` — Optional per-question overrides

**Optional Fields:**
- `conditional_sets: []` — Alternative answer keys selected by regex matcher
  - `name: "set_name"` — Unique identifier
  - `matcher: { formatString: "{field_name}", matchRegex: "pattern" }` — Condition
  - `evaluation: { ... }` — Answer key + rules for this set

**Answer Types:**
- **Standard**: Single correct answer string (e.g., `"A"`)
- **Multiple-Correct**: Array of correct answers (e.g., `["A", "B"]`)
- **Multiple-Correct-Weighted**: Array of tuples `[answer, weight]` (e.g., `[["A", 1], ["B", 0.5]]`)

### Alignment & Field Block Shifts

**Computed per image at runtime:**
- **`field_block.shifts: [dx, dy]`** — Pixel displacement applied to all bubbles in a field block after alignment
- **Alignment Zone** — Region around field block where alignment matcher searches for matching features
  - Bounded by `margins: { left, right, top, bottom }` and `maxDisplacement` pixels
  - If `maxDisplacement == 0`, alignment is skipped for that block

**Preprocessors applied BEFORE alignment:**
All preprocessors run in order (see root AGENTS.md); custom alignment processors:
- **FeatureBasedAlignment** — Uses SIFT/SURF to detect sheet rotation/skew; updates template preprocessor images
- **k-nearest interpolation** — Interpolates shifts across field blocks when only some blocks have alignment data

---

## Rules

### Critical Patterns & Constraints

**Template Immutability:**
- Per-sheet state lives on the copy from `Template.get_copy_for_file`; `src/tests/core/test_parallel_safety.py` guards this. Debug image state (`save_image_ops`, preprocessor debug stacks) is still shared.
- Load template once per directory tree (cached in `Template` instance)
- Shifts are computed per-image and stored in FieldBlocks; template geometry never changes
- Do not mutate field positions or bubble coordinates at runtime

**Bubble Detection & Thresholding:**
- Bubbles are detected via adaptive thresholding + morphological operations in preprocessor chain
- Threshold value is configurable per field block in `config.json` (see `show_image_level=4` for debug output)
- Bubble marks are **binary decisions** (marked vs unmarked); no partial marks from detection alone
- Detected bubble centers must be within tolerance of template bubble positions (post-alignment)

**Answer Matching Verdicts:**
- User mark → detected response string (e.g., `"A"`, `"*"`, `"AB"`)
- Response matched against answer key → verdict: `"correct"`, `"incorrect"`, `"partial"`, `"bonus"`, etc.
- If user response is not in any answer option, verdict is `"no-match"` (typically scored as incorrect)

**Conditional Set Selection:**
- When multiple evaluation sets exist, router selects set via regex on formatted response + file metadata
- Selection happens ONCE per image file (not per-question)
- If no conditional set matches, default evaluation config is used
- Conditional sets must have unique names (validated at load time)

**Preprocessing Order:**
1. **CropPage** / **CropOnMarkers** — Crop to sheet boundaries
2. **AutoRotate** — Detect and correct sheet rotation (angle detection via SIFT)
3. **Contrast**, **Levels**, **GaussianBlur**, **MedianBlur** — Enhance bubble visibility
4. **FeatureBasedAlignment** — Detect per-block shifts (SIFT/SURF matching)

Do **not** reorder without validating alignment robustness. Rotation must occur before alignment.

---

## Architecture

### Module Interaction Map

```
src/entry.py (orchestrator)
    ↓
[For each image]
    ├─→ Template.apply_preprocessors()
    │   ├─→ TemplateLayout.apply_preprocessors()
    │   └─→ [Runs CropPage, AutoRotate, Contrast, etc.]
    │
    ├─→ apply_template_alignment(image, template)
    │   ├─→ [For each FieldBlock]
    │   │   ├─→ Compute alignment zone (margins + maxDisplacement)
    │   │   ├─→ Match features (SIFT/SURF)
    │   │   └─→ Store shifts in FieldBlock
    │   └─→ apply_k_nearest_interpolation_inplace()
    │
    ├─→ TemplateFileRunner.process_image()
    │   ├─→ Detect bubbles (per FieldBlock)
    │   ├─→ Read barcode/OCR (optional)
    │   └─→ Concatenate detected marks → response string
    │
    └─→ EvaluationConfig.get_evaluation_config_for_response()
        └─→ AnswerMatcher.get_matched_answer_groups()
            └─→ Score + build response array
```

### Key Data Structures

**TemplateLayout (in-memory parsed template.json):**
```python
template_layout = TemplateLayout(template_path, tuning_config)
# Exposes:
# - .field_blocks: List[FieldBlock]
# - .bubble_dimensions: [width, height]
# - .template_dimensions: [page_width, page_height]
# - .alignment: { margins, maxDisplacement, ... }
# - .pre_processors: List[PreProcessor]
```

**FieldBlock (groups of bubbles):**
```python
field_block.name: str                    # e.g., "Q1"
field_block.fields: List[Field]          # Individual bubbles
field_block.bounding_box_origin: [x, y]  # Top-left corner
field_block.bounding_box_dimensions: [w, h]
field_block.shifts: [dx, dy]             # Computed alignment shift (per image)
field_block.alignment: { margins, maxDisplacement }  # Per-block override
```

**Field (one bubble):**
```python
field.position: [x, y, width, height]    # Pixel coordinates (template space)
field.answer: str                         # E.g., "A", "B", "*" (for multi-select)
field.field_type: FieldDetectionType     # Standard, OCR, Barcode, CustomType
```

**EvaluationConfigForSet (parsed answer key + rules):**
```python
eval_config.answer_key: Dict[str, AnswerItem]    # { "Q1": "A", "Q2": ["A","B"] }
eval_config.set_name: str                        # DEFAULT_SET_NAME or custom
eval_config.section_marking_schemes: Dict[str, SectionMarkingScheme]
eval_config.default_marking_scheme: SectionMarkingScheme
```

---

## Critical Files

| File | Role | Key Classes / Functions |
|------|------|-------------------------|
| `template.py` | Template root facade | `Template.__init__`, `apply_preprocessors()` |
| `template_layout.py` | Geometry + preprocessor setup | `TemplateLayout`, parses bubbles, fields, alignment config |
| `field_block/__init__.py` | FieldBlock entity | `FieldBlock` — groups, bounding boxes, shifts |
| `field/__init__.py` | Field entity | `Field` — bubble position + answer mapping |
| `detection/template_file_runner.py` | Bubble detection + concatenation | `TemplateFileRunner.process_image()` |
| `alignment/template_alignment.py` | Per-block shift computation | `apply_template_alignment()`, alignment zone logic |
| `alignment/sift_matcher.py` | Feature-based matching | SIFT/SURF keypoint detection and matching |
| `evaluation_config.py` | Answer key loader | `EvaluationConfig`, conditional set selection |
| `evaluation_config_for_set.py` | Single evaluation set | `EvaluationConfigForSet`, answer key parsing |
| `answer_matcher.py` | Response → verdict matching | `AnswerMatcher`, verdict computation |
| `section_marking_scheme.py` | Scoring per question | `SectionMarkingScheme`, mark deltas |

---

## Integration Points

### Upstream Dependencies
- **`src/entry.py`** — Calls `Template()`, `EvaluationConfig()`, orchestrates pipeline
- **`src/processors/`** — Preprocessor plugins called by `TemplateLayout.apply_preprocessors()`
- **`src/schemas/`** — Validation schemas for template.json and config.json

### Downstream Usage
- **`src/entry.py`** → Receives aligned image + response array → writes CSV/Excel
- **CSV/Excel output** — Columns driven by `TemplateLayout.output_columns`

### Configuration Sources
- **template.json** — Loaded from parent directory of input images; one template per directory tree
- **config.json** — Loaded from input directory or inherited from parent; evaluation rules + output config
- **Preprocessor images** — Optional alignment reference images stored adjacent to template.json (e.g., `alignment_image.png`)

---

## Testing & Validation

**Unit Test Scope:**
- Template parsing + validation (field blocks, bubble coords, alignment zones)
- Answer matching logic (standard, multiple-correct, weighted variants)
- Conditional set selection (regex matchers)
- Field block shift computation and interpolation

**Integration Test Scope:**
- End-to-end: template.json + config.json + sample image → CSV output
- Sample fixtures under `src/tests/test_samples/`

**How to Test Changes:**
```bash
uv run pytest src/tests/ -v                      # All tests
uv run pytest src/tests/test_all_samples.py -v  # Integration tests
uv run pytest --cov-fail-under=70               # Coverage check
```

---

## Anti-Patterns

- **Do not** hardcode bubble coordinates — always define in template.json and load via TemplateLayout
- **Do not** assume fixed alignment success — check `field_block.shifts` and degrade gracefully if alignment fails
- **Do not** bypass AnswerMatcher verdict logic — always use `get_matched_answer_groups()` for answer matching
- **Do not** skip conditional set validation — duplicate or malformed matchers will cause silent fallback to default
- **Do not** mutate FieldBlock geometry after template load — shifts only, never positions
- **Do not** apply preprocessors out of order — rotation must precede alignment for correctness

See **Anti-Patterns**.

---

**Navigation:**
- Root context: [AGENTS.md](../AGENTS.md)
- Repo guidelines: [sdlc-context/guidelines/](../sdlc-context/guidelines/)
- Schemas & validation: [src/schemas/](../schemas/)
- Image processors: [src/processors/](../processors/)
