# Try it online

Run OMRChecker without a local install. Each option uses **your** compute quota (Codespaces / Colab), not a shared maintainer server. There is no public upload host — demos only use compute you control and **bundled samples** (or files you add in your own space).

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

Logs (background): `/tmp/omrchecker-demo/api.log` and `editor.log`. The start script restarts Vite when port 5173 is open but `/template/*` returns HTML instead of JSON. The API uses `--reload` by default (`OMR_DEMO_RELOAD=0` to disable). From the host, `./scripts/devcontainer_ready.sh` re-runs post-start and checks both ports.

Codespaces gives each forwarded port its own hostname, so the editor talks to the API through the Vite proxy (same origin), not a second public URL. The canvas groups bubbles by field block; after each edit the editor re-calls Python `POST /template/layout` (no TypeScript OMR twin).

For OCR samples inside Codespaces: `uv sync --frozen --extra easyocr`.

The same autostart works locally with the VS Code / Cursor **Dev Containers** extension.

## Google Colab

Open the notebook [`notebooks/omrchecker_colab.ipynb`](https://github.com/Udayraj123/OMRChecker/blob/master/notebooks/omrchecker_colab.ipynb) (or the Colab badge in the README). It installs system libraries, clones or uploads the project, runs a sample or your zip of sheets, and lets you download the output folder.

## Why not a public upload demo?

Exam-sheet privacy and abuse handling make open upload hosts a poor default. Codespaces / Dev Containers / Colab keep sheets on **your** quota. A free-tier Docker Space that only serves bundled samples (still no uploads) remains optional later.
