# Try it online

Run OMRChecker without a local install. Each option uses **your** compute quota
(Codespaces / Colab / Dev Container), not a shared maintainer server. There is
no public upload host — sheets stay on compute you control, using **bundled
samples** or folders you open yourself.

| Path | Best for | Port / entry |
|------|----------|--------------|
| **Template editor + Grade** | Layout editing, server grading, optional in-browser Pyodide | **5173** (API **8000**) → **Grade** tab |
| **Pyodide standalone demo** | Legacy worker UI (same engine as Grade→Pyodide) | **4173** → `/pyodide/demo/` |
| **Docker Compose** | Local API + editor without Codespaces | `docker compose up` |
| **Colab** | Notebook / GPU extras | `notebooks/omrchecker_colab.ipynb` |

## Docker Compose (local demo)

With Docker and the Compose plugin installed, run the API and editor locally:

```bash
git clone https://github.com/Udayraj123/OMRChecker
cd OMRChecker
docker compose up --build
```

Open <http://localhost:5173>, click **Load demo**, then click **Process** in the
Process sheet panel. The editor shows the score, response summary, or actionable
failure diagnosis and can download the JSON result. It sends `/template/*` and
`/process-sheet` requests through its same-origin proxy to the API container.

Use the **Grade** tab for batch/sample grading: **Server API** (default) or
**Pyodide** (in-browser Python; run `cd pyodide && npm run demo:prepare` first).
The API is also available directly on <http://localhost:8000>; verify both paths
with:

```bash
curl http://localhost:8000/health
curl -o /dev/null -w '%{http_code}\n' http://localhost:5173/template/schema
# Must be application/json — HTML means Vite is not proxying to the API
curl -sI http://localhost:5173/template/editor-options | grep -i content-type
```

To process a bundled mobile-camera sheet through the API:

```bash
curl -X POST http://localhost:8000/process-sheet \
  -F image=@samples/1-mobile-camera/MobileCamera/sheet1.jpg \
  -F template_json=@samples/1-mobile-camera/template.json \
  -F config_json=@samples/1-mobile-camera/config.json \
  -F assets=@samples/1-mobile-camera/omr_marker.jpg
```

To estimate a larger run without processing an image, send the template parts
to `POST /template/estimate` with a positive `sheet_count`. The response includes
rough per-sheet, warm-up and total seconds, compute devices, field counts, and
missing optional modules:

```bash
curl -X POST http://localhost:8000/template/estimate \
  -F template_json=@samples/1-mobile-camera/template.json \
  -F config_json=@samples/1-mobile-camera/config.json \
  -F assets=@samples/1-mobile-camera/omr_marker.jpg \
  -F sheet_count=100
```

Compose mounts `./samples` read-only and `./outputs` writable in the API
container. The default image is CPU-only and does not require OCR. For later OCR
development outside this demo, install the optional dependency with
`uv sync --extra easyocr`.

Stop and remove the containers with `docker compose down`. Uploaded sheets stay
on your machine; this stack does not send them to a public upload service.

## GitHub Codespaces (hosted demo, autostarts)

1. Open [Codespaces for this repo](https://codespaces.new/Udayraj123/OMRChecker).
2. Wait for post-create (`uv sync`, `npm ci`) and **post-start** (hooks + demo).
3. When the container is ready, the **template editor** should already be up:
   - API on forwarded **8000**
   - Editor on forwarded **5173** (Codespaces opens this in the browser)
4. In the editor, click **Load demo** (bundled Antibodyy sheet + template), then
   **Process** to see its result. Drag a field-block group to patch `origin`; use
   the side panel for gaps / bubble size. **Print layout** opens a clean,
   client-side print view that can be saved as PDF. Export downloads production
   `template.json`.
5. Optional CLI sample in the terminal:

```bash
uv run main.py -i samples/1-mobile-camera -o outputs/1-mobile-camera
```

Autostart is controlled by `OMR_DEMO_AUTOSTART` (default `1` in `.devcontainer/devcontainer.json`). Set it to `0` to skip. Restart the demo anytime with:

```bash
./scripts/run_template_editor.sh          # foreground
./scripts/run_template_editor.sh --background
```

### Pyodide in the browser (port 4173)

The same Codespace can also run the **real Python** pipeline in your browser
(Pyodide: `entry_point` / `process_sheet`, no upload server). Post-start serves
it on forwarded **4173** when `OMR_PYODIDE_DEMO=1` (default). The static server
is `pyodide/serve_demo.mjs` (CSP, no `node_modules` leak); it prepares
`runtime/` and a fingerprint + `src_bundle.zip` before listening.

1. Open `/pyodide/demo/` on port **4173** (runtime loads automatically).
2. Choose a bundled sample from the list, or **Open local folder…** (Chrome /
   Edge File System Access). Optionally pick a writable output folder for CSV
   and artifacts.
3. Click **Run sample**. Use **Download CSV** when results appear.

Tips:

- Deep-link: `/pyodide/demo/?sample=community/dxuian` or add `&run=1` to start
  after the runtime is ready.
- **Step timings** list each phase (load runtime, fetch source zip, Python run,
  per-sheet `timing_ms`). Use **Copy timings** for a JSON dump. The worker
  auto-reloads `src/` when the prepare fingerprint changes; **Reload Python
  sources** forces a refresh.
- Prefer **checked-image preview** works for both directory and full-entry runs.
- Optional offline wheels: `cd pyodide && npm run demo:prepare:offline` (mirrors
  packages into `pyodide/wheels/`).
- Samples that need PDF / barcode / OCR are omitted or refused with a clear
  error (see `pyodide/cases.json` and the runtime profile).
- Disable autostart with `OMR_PYODIDE_DEMO=0`. Restart anytime with:

```bash
./scripts/run_pyodide_demo.sh             # foreground
./scripts/run_pyodide_demo.sh --background
```

Pyodide logs (background): `/tmp/omr-pyodide-demo.log`. Details: `pyodide/README.md`.
Local checks: `cd pyodide && npm run smoke` and `npm run demo:smoke`.

Template-editor logs (background): `/tmp/omrchecker-demo/api.log` and `editor.log`. The start script restarts Vite when port 5173 is open but `/template/*` returns HTML instead of JSON. The API uses `--reload` by default (`OMR_DEMO_RELOAD=0` to disable). From the host, `./scripts/devcontainer_ready.sh` re-runs post-start and checks the editor ports.

Codespaces gives each forwarded port its own hostname, so the editor talks to the API through the Vite proxy (same origin), not a second public URL. The canvas groups bubbles by field block; after each edit the editor re-calls Python `POST /template/layout` (no TypeScript OMR twin).

For OCR samples inside Codespaces: `uv sync --frozen --extra easyocr`.

The same autostart works locally with the VS Code / Cursor **Dev Containers** extension.

## Google Colab

Open the notebook [`notebooks/omrchecker_colab.ipynb`](https://github.com/Udayraj123/OMRChecker/blob/master/notebooks/omrchecker_colab.ipynb) (or the Colab badge in the README). It installs system libraries, clones or uploads the project, runs a sample or your zip of sheets, and lets you download the output folder.

## Why not a public upload demo?

Exam-sheet privacy and abuse handling make open upload hosts a poor default. Codespaces / Dev Containers / Colab keep sheets on **your** quota. A free-tier Docker Space that only serves bundled samples (still no uploads) remains optional later.
