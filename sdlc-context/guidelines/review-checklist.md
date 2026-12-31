# Code Review Checklist

Use this checklist for manual code reviews and as a guide for automated desk reviews via `sdlc-review-code`.

## Code Quality

### Structure & Modularity
- [ ] Changes are focused to a single concern or feature (not a "bag of diffs")
- [ ] No cyclic imports between modules
- [ ] New modules follow existing directory structure (e.g., `src/algorithm/*`, `src/processors/*`, `src/utils/*`)
- [ ] Constants are centralized (e.g., in `src/utils/constants.py` or module-level consts)

### Python Style & Formatting
- [ ] Code passes `ruff check .` (line length, import sorting, naming conventions)
- [ ] Code passes `pyright` type checking (no `Any` types unless unavoidable; see pyrightconfig.json)
- [ ] No wildcard imports (`from x import *`) — use explicit imports
- [ ] Type hints present on function signatures (`def foo(x: int) -> str:`)
- [ ] Use `from __future__ import annotations` in all modules
- [ ] Exception handling uses specific exception types (not bare `except:` or `except Exception:`)

### Naming
- [ ] Variables/functions use snake_case
- [ ] Classes use PascalCase
- [ ] Module names are lowercase with underscores
- [ ] No shadowing of builtins (int, list, dict, etc.) — ruff rule A catches this

### Comments & Documentation
- [ ] Comments explain *why*, not *what* (code already says what it does)
- [ ] One-line comments only; no multi-line comment blocks
- [ ] No comments for obvious logic (e.g., `i += 1  # increment i`)
- [ ] Docstrings for public functions/classes (brief, one-line preferred)

### Testing
- [ ] New code has corresponding unit/integration tests
- [ ] Existing tests still pass (`uv run pytest --cov-fail-under=70`)
- [ ] Coverage does not decrease (70% minimum enforced)
- [ ] Sample integration tests in `src/tests/test_all_samples.py` pass
- [ ] Snapshots in `src/tests/__snapshots__/` are updated if behavior changed

## OMRChecker-Specific Rules

### Image Processing & Preprocessors
- [ ] New preprocessor plugins inherit from correct base class (see `src/processors/interfaces/`)
- [ ] Plugin is registered in `src/processors/manager.py`
- [ ] Order in template.json preProcessors is correct (rotation before alignment, alignment before detection)
- [ ] No hardcoded magic values (use template.json, config.json, or src/utils/constants.py)
- [ ] Handles edge cases: low-resolution images, rotated sheets, xeroxed/colored pages

### Template & Schema Validation
- [ ] Changes to schema (template_schema.py, config_schema.py) are backward compatible
- [ ] Schema changes include version bump in src/schemas/constants.py
- [ ] Sample templates in samples/ and tests are updated to match schema version
- [ ] Config/template defaults in src/schemas/defaults/ are aligned

### Bubble Detection & Alignment
- [ ] Detected bubble coordinates are validated against template bounds (no out-of-bounds)
- [ ] Alignment handles skewed/rotated sheets correctly (test with angled sample images)
- [ ] Confidence scores are populated for ambiguous detections
- [ ] Edge case: fully blank/unmarked sheets are handled gracefully

### Evaluation & Scoring
- [ ] Answer key format is consistent (single-char answers, question IDs)
- [ ] Scoring rules (mark_per_question, negative_mark) are applied correctly
- [ ] Edge case: multi-mark-per-question handling is tested
- [ ] Score totals are accurate (test with known answer keys)

### Barcode & OCR (if applicable)
- [ ] Barcode detection fallback when QR code is missing/damaged
- [ ] OCR results are validated before use (confidence threshold)
- [ ] Optional features don't crash when dependencies (easyocr) are missing

### Configuration & Directory Structure
- [ ] Config loading respects directory hierarchy (recursive overrides)
- [ ] Tuning parameters have sensible defaults (no required manual tweaking for basic use)
- [ ] Paths in config are relative or absolute; no hardcoded paths
- [ ] New config keys are documented in README or docs/

### Output & Logging
- [ ] CSV output format is stable (columns don't shift between runs)
- [ ] Debug images use consistent naming (match show_image_level specification)
- [ ] Logging uses `src.utils.logger` (not print or logging.getLogger)
- [ ] Log levels are appropriate (DEBUG for detection details, INFO for milestones, WARN for recoverable issues)

### Performance
- [ ] No unnecessary image copies (OpenCV operations modify in-place where safe)
- [ ] Large data structures (image arrays) are not duplicated in loops
- [ ] Processing speed remains ~200 OMRs/min (no significant regression)

## Anti-Patterns (Must Not Do)

- [ ] Do NOT hardcode bubble coordinates; use template.json
- [ ] Do NOT skip preprocessor plugins or alter their order without testing
- [ ] Do NOT assume fixed image resolution; use template-relative coordinates
- [ ] Do NOT catch all exceptions; use specific exception types
- [ ] Do NOT use wildcard imports
- [ ] Do NOT skip pre-commit checks; enforce locally before push
- [ ] Do NOT break backward compatibility in template.json / config.json without migration path
- [ ] Do NOT add "print" statements; use logger instead
- [ ] Do NOT commit debug code or TODOs without tracking in GitHub issues

## Git & Commit Standards

### Commit Messages
- [ ] Message follows [conventional commits](https://www.conventionalcommits.org/) format
  - `feat: describe new feature`
  - `fix: describe bug fix`
  - `chore: describe maintenance task`
  - `test: describe test additions`
  - `docs: describe documentation update`
  - `refactor: describe code reorganization`
- [ ] First line is present tense, imperative mood (e.g., "Add bubble detection" not "Added…")
- [ ] First line is under 50 characters (title)
- [ ] Body (if present) is separated by blank line and explains *why* the change is needed

### Branch & History
- [ ] Feature branch is based on `master` (not `dev`)
- [ ] Branch name is descriptive (e.g., `fix/bubble-detection-low-res`, not `fix1`, `feature-x`)
- [ ] History is clean: no merge commits, no accidental rollbacks
- [ ] All commits are included in the PR (no cherry-picks or dropped commits)

### PR Checklist (before submitting)
- [ ] Branch is up-to-date with `master` (rebase if needed)
- [ ] Local tests pass: `uv run pytest --cov-fail-under=70`
- [ ] Local linting passes: `pre-commit run -a`
- [ ] CI will pass (no failing workflows in draft)
- [ ] PR description explains what changed and why
- [ ] Link to GitHub issue (if applicable)
- [ ] No merge conflicts

## Reviewer Notes

### When to Approve
- All checklist items above are satisfied (or explicitly exempted with explanation)
- Code is better than before the change
- No technical debt is introduced without a tracking issue

### When to Request Changes
- Checklist items are not met (especially style, testing, or anti-patterns)
- Logic is unclear or potentially buggy
- Performance regression is suspected
- Backward compatibility is broken without migration

### When to Ask Questions
- Design intent is unclear
- Trade-offs (e.g., speed vs accuracy) are not explained
- Edge cases are not addressed

---

For automated reviews across changed files, run:
```bash
sdlc-review-code
```

Write review notes under a dated file only when a desk review is requested.
