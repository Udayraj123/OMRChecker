# User guide

Day-to-day CLI, HTTP, and template-editor usage. Install steps: [Getting started](Getting-Started.md).

## CLI

```bash
uv run main.py -i <input_dir> -o <output_dir> [-m default|moderation]
uv run main.py --setLayout -i <input_dir>
```

`input_dir` is walked recursively. Each folder may override `config.json` / `evaluation.json`; `template.json` is discovered from the nearest parent.

### Useful config knobs

| Key | Effect |
|-----|--------|
| `outputs.show_image_level` | Debug image verbosity (0–6) |
| `outputs.show_run_estimate` | Print a pre-run cost table (see `samples/experimental/9-pdf`) |
| `outputs.show_confidence_metrics` | Per-field confidence into image metrics (see `samples/experimental/9-pdf`) |
| `outputs.watermark` | Text stamp on CheckedOMRs (`enabled` default true; `{field}` from the sheet response) |
| `outputs.share_gif` | Write `share.gif` after each directory (default true; samples ≤25 frames) |
| `processing.max_parallel_workers` | Thread pool size (1–64) |
| `pdf_params` | Rasterise PDF inputs (see README) |

Evaluation overlays (`evaluation.json` → `outputs_configuration.draw_score` / `draw_answers_summary`) accept `{score}`, verdict counts, and any sheet response / `customLabels` field name in their format strings.

## HTTP server

The server processes one sheet per request with the same pipeline as the CLI.

```bash
uv run uvicorn src.server.app:app --host 0.0.0.0 --port 8000
# or
docker build -t omrchecker . && docker run -p 8000:8000 omrchecker
```

`POST /process-sheet` takes a multipart form:

| Part | Required | Content |
|------|----------|---------|
| `image` | yes | The sheet image |
| `template_json` | yes | `template.json` |
| `config_json` | no | `config.json`; `show_image_level` and `save_image_level` are forced to 0 |
| `evaluation_json` | no | `evaluation.json` |
| `assets` | no | Repeat for every file the JSON parts refer to by relative path (marker and reference images, answer key csv or image), named as referenced |
| `include_marked_image` | no | `true` returns multipart form data: a `result` JSON part and, when the sheet was read, a `marked` PNG of the checked sheet the CLI saves. Omit it for JSON only |

```bash
curl -X POST localhost:8000/process-sheet \
  -F image=@samples/2-omr-marker/ScanBatch1/camscanner-1.jpg \
  -F template_json=@samples/2-omr-marker/template.json \
  -F evaluation_json=@samples/2-omr-marker/evaluation.json \
  -F assets=@samples/2-omr-marker/reference.jpg \
  -F assets=@samples/2-omr-marker/omr_marker.jpg
```

Without `include_marked_image`, the response is JSON with `file_id`, `response`, `raw_response`, `score`, `is_multi_marked`, `error_code` and `evaluation_meta`. With it, the same JSON is the `result` part and the checked sheet is the `marked` PNG part. A sheet whose page or markers are not found is still a `200` with `error_code` set and no PNG.

| Status | Meaning |
|--------|---------|
| `400` | Invalid JSON, a JSON part that fails its schema (one `key: message` line per schema error), an inconsistent template or answer key, an unreadable image, a missing asset or an unsafe upload name |
| `504` | The sheet ran past the 60 second deadline (checked between pipeline stages) |
| `GET /health` | Returns `{"status": "ok"}` |

### Template editor endpoints

These work on the production `template.json`, loaded exactly as the CLI loads it. They take the same `template_json`, `config_json` and `assets` parts as `/process-sheet`.

| Endpoint | Returns |
|----------|---------|
| `GET /template/schema` | The template JSON schema, for client-side validation and generated types |
| `POST /template/layout` | `template_dimensions` and every field block, field and scan box (`x`, `y`, `dimensions`, bubble values) as the pipeline resolves them. A `200` means the template is safe to save; a `400` gives the reason |
| `POST /template/preview` | With an `image` part: a PNG of the layout drawn on the preprocessed sheet, the same image `--setLayout` shows. `422` if the page or markers are not found |

```bash
curl -X POST localhost:8000/template/preview -o preview.png \
  -F image=@samples/2-omr-marker/ScanBatch1/camscanner-1.jpg \
  -F template_json=@samples/2-omr-marker/template.json \
  -F assets=@samples/2-omr-marker/reference.jpg \
  -F assets=@samples/2-omr-marker/omr_marker.jpg
```

### Web template editor

The React app in `src/frontend` talks only to `/template/*` (and `/health`) through the Vite proxy so Codespaces same-origin works.

```bash
uv run uvicorn src.server.app:app --host 0.0.0.0 --port 8000
cd src/frontend && npm ci && npm run dev -- --host 0.0.0.0 --port 5173
```

Open port **5173**. Load demo / import `template.json` / preview a sheet / export.

**Block-parametric editing:** each field block is one Excalidraw group. Dragging
the group patches `fieldBlocks.<name>.origin` (OCR/QR use the same origin key).
The side panel edits the detector, bubble type, gaps, dimensions, scan-zone
margins, and labels as one local draft. Enter one label or range per line,
paste a JSON string array, or build a numbered range from a prefix, start, and
count. Converting a detector keeps common values and any source settings in the
draft; Apply remains disabled until the target detector's required settings are
complete. Only a successful Apply changes the template.

Layout is always re-expanded by Python `/template/layout` — estimates and
scan-box geometry stay in the Core registries, not in TypeScript. Layout and
preview requests run concurrently after Apply, and stale responses cannot
replace a newer edit. The committed schema copy under
`src/frontend/src/generated/` is kept in sync by
`scripts/export_template_schema.py` (run by `npm run generate` in `ts/`) and
`src/tests/test_frontend_template_schema.py`.

**Printing:** **Print layout** creates a filtered SVG in the browser and opens
the system print dialog, where it can be saved as PDF. The live editor scene is
not modified. Block frames and OCR/QR scan zones are omitted; bubble regions
become empty outlines with labels outside the mark area. User-added Excalidraw
images, markers, and text remain printable.

After a block move or parameter edit, the status panel reports debounce, layout,
preview round-trip, and total time. The preview response also exposes
`Server-Timing` phases for upload, template setup, preprocessing/drawing, and
PNG encoding.

More: [Try it online](Try-it-online.md).

## Optional ML prototype

`src/ml/` holds a geometry-corrector experiment. It is **not** wired into the pipeline. See the Session log in `AGENTS.md` before considering it.
