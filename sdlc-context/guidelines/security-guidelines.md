# Security Guidelines

## Input Validation

### File Paths & Input Directory
- [ ] Always validate input directory exists before processing: `input_dir.exists()`
- [ ] Reject paths with `..` or absolute paths that escape the allowed root
- [ ] Use `Path.resolve()` to normalize and validate paths
- [ ] Limit file size for images (prevent memory exhaustion from huge files)

See **Entry Point & Configuration**.

### Configuration Files (template.json, config.json)
- [ ] Validate JSON structure against jsonschema before loading
- [ ] Use jsonschema library for validation (already in pipeline)
- [ ] Reject unknown config keys (no silent ignoring of typos)
- [ ] Bounds-check numeric values (e.g., bubble coordinates must be positive)

See **Schema & Configuration**.

### Image Files
- [ ] Verify image format (PNG, JPG, TIFF, etc.) before opening
- [ ] Use OpenCV's error handling for malformed images
- [ ] Reject images with invalid channel counts or data types
- [ ] Limit image resolution to prevent memory exhaustion

See **Utilities**.

### Barcode & OCR Data
- [ ] Sanitize barcode/QR code content before use (may contain injection payloads)
- [ ] Validate OCR text output (max length, character set) before writing to CSV
- [ ] Do not execute barcode content as code or commands
- [ ] Log suspicious barcode patterns (e.g., SQL keywords, shell metacharacters)

See **Algorithm**.

## Output Safety

### CSV/Excel Export
- [ ] Use pandas.to_csv() with proper quoting: `quoting=csv.QUOTE_NONNUMERIC`
- [ ] Escape special characters in response data (no formula injection via `=`, `@`, `+`, `-`)
- [ ] Validate that output file path is within output_dir (no path traversal)
- [ ] Do not write sensitive metadata (e.g., OMR sheet raw coordinates) to CSV by default

See **Entry Point & Configuration**.

### Debug Images & Logs
- [ ] Debug images (show_image_level > 0) may contain sensitive sheet content
- [ ] Warn users before enabling high debug levels on production data
- [ ] Do not log raw image data; use image statistics (mean, std) instead
- [ ] Sanitize file paths in log output (remove user home directory or secrets)

See **Logging**.

## Dependency & Supply Chain

### Third-Party Dependencies
- [ ] All dependencies are pinned in pyproject.toml (explicit versions, no `>=` alone)
- [ ] Review security advisories for major versions (uv sync handles this)
- [ ] Do not add dependencies without justification (minimize attack surface)
- [ ] Optional dependencies (easyocr) are off by default; document installation

See **External Dependencies & Integrations**.

### CI/CD & Actions
- [ ] GitHub Actions use pinned versions (e.g., `actions/checkout@v4`)
- [ ] Secrets (if any) are managed via GitHub Secrets, not hardcoded
- [ ] CI runs on pull requests before merge to master
- [ ] Linting (ruff, pyright) is enforced in CI to catch security issues early

See **Testing & Coverage**.

## Error Handling & Information Disclosure

### Exception Handling
- [ ] Catch specific exceptions (not bare `except:` or `except Exception:`)
- [ ] Do not expose full stack traces in user-facing output (use --debug mode)
- [ ] Log exceptions with context but sanitize sensitive data (file paths, data)
- [ ] Fail safely: missing config defaults to safe values, not crash

See **Logging**.

### Debug Mode
- [ ] `--debug` flag enables full stack traces and verbose logs
- [ ] By default (--debug off), users see error summary only
- [ ] Debug mode should not be enabled in production CI/CD

See **Entry Points**.

## Sensitive Data

### Handling of Student/Exam Data
- [ ] OMR sheets may contain personally identifiable information (PII: names, roll numbers)
- [ ] Do not log raw student data; log only processed results
- [ ] Warn users about data retention in output CSV/Excel files
- [ ] Document that debug images may contain PII

See **Getting started** and **How to contribute**.

### Configuration Files
- [ ] Do not commit passwords, API keys, or credentials to Git
- [ ] Use environment variables or .env files (not in repo) for sensitive config
- [ ] gitignore sensitive files: `.env`, `secrets.json`, config with credentials
- [ ] Template.json and config.json should not contain PII (only OMR geometry)

## Malicious Input Handling

### Image-Based Attacks
- [ ] Maliciously crafted images (e.g., zip bombs, PNG bombs) could exhaust memory
- [ ] Limit image size and resolution to reasonable bounds
- [ ] Use OpenCV's safe image loading; let it fail gracefully on corrupt data

### Data Injection
- [ ] CSV injection: Prevent special characters (=, @, +, -) in first position of fields
- [ ] Formula injection in Excel: Use quoting and escaping
- [ ] Barcode injection: Sanitize barcode content before any downstream use

## Testing & Validation

### Security Test Coverage
- [ ] Test rejection of invalid paths (outside root, with ..)
- [ ] Test rejection of malformed JSON config and template files
- [ ] Test CSV output is properly escaped (no formula injection)
- [ ] Test large image handling (memory limits, timeout)

See **Testing & Coverage**.

### Fuzz Testing
- [ ] Consider adding fuzz tests for image parsing (if doing security audit)
- [ ] Fuzz test config file parsing with invalid/oversized values

## Pre-commit & Enforcement

### Linting for Security
- [ ] ruff rule BLE catches bare/broad exception handlers
- [ ] ruff rule A catches shadowing of builtins (potential security confusion)
- [ ] pyright in strict mode catches type errors that could lead to data mishandling

See **Code Style**.

### Environment Variables
- [ ] Do not use environment variables for sensitive data (prefer .env files)
- [ ] Document required env vars in README (if any)
- [ ] Test code does not leak environment state to output

See **Entry Points**.

## Reporting Security Issues

- [ ] If you discover a security vulnerability, do NOT open a public GitHub issue
- [ ] Contact the maintainer privately (via email if necessary)
- [ ] Allow time for a patch before public disclosure (responsible disclosure)
- [ ] See **How to contribute** / **Code Formatting**.

---

**Summary**: Validate all inputs (paths, config, images), sanitize outputs (CSV, logs, images), minimize dependencies, fail safely, and avoid exposing sensitive data in logs or debug output.
