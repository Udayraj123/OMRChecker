# Metrics

A long folder run can be watched live. Two ways to see progress:

- **Python CLI and server:** set `processing.metrics_port` in `config.json` to a port (for example `9100`). The run serves Prometheus text at `http://127.0.0.1:9100/metrics` while it works, and stops serving when the folder is done. The server (`/metrics` on the API) serves the same text.
- **Browser demo:** "Run a folder of sheets" shows a progress bar and the same text in the page. The text is also on `window.omrMetrics.renderPrometheus()`.

Set `outputs.save_run_summary` to `true` to write `run_summary.json` next to the CSVs at the end of a run.

Set `outputs.save_run_events` to `true` to write `run_events.ndjson` (append-only run/sheet transitions plus field/wave ops when emitted) next to the CSVs, and a self-contained `replay.html` playground for scrubbing that log. Default is off.

Set `processing.max_parallel_fields` above `1` to process fields concurrently within one sheet after PassPlan barriers. Default is `1`. When sheet workers are greater than `1`, field workers are forced to `1` (v1 has no override cap). Field workers are always `1` on Pyodide.

## Metrics

| Name | Type | Meaning |
|---|---|---|
| `omr_run_active` | gauge | 1 while a folder run is in progress |
| `omr_run_sheets_planned` | gauge | Sheets planned for the run |
| `omr_sheets_in_flight` | gauge | Sheets being processed now |
| `omr_sheets_processed_total{destination}` | counter | Sheets finished, by `Results`, `MultiMarked` or `Errors` |
| `omr_sheet_duration_seconds` | histogram | Wall time per sheet |

The browser and Python registries use the same names, labels and bucket bounds, so one dashboard reads both.

## Prometheus scrape example

```yaml
scrape_configs:
  - job_name: omrchecker
    scrape_interval: 2s
    static_configs:
      - targets: ["127.0.0.1:9100"]
```

## Notes

- The listener binds to `127.0.0.1`. Do not expose it on a shared network: it has no authentication.
- Port `0` disables the listener. The listener is not available in the Pyodide runtime, where a browser cannot listen on a port.
- **Folder vs server gauges:** a CLI folder run calls `reset_run` at the start (planned count and counters restart). The HTTP server does **not** reset: gauges accumulate across requests for the process lifetime.
- Structured JSON logs with request IDs are not fully wired yet; `sheet_id` / `request_id` are bound on the ContextVar path for future exporters.
- Grafana/Prometheus scrape targets are external; this repo does not ship a Grafana stack.
- Implementation roadmap (events, field passes, visualizer plugins): [Metrics-Field-Pass-Plan](Metrics-Field-Pass-Plan.md).
- Offline scrubbing: open the [pipeline.v1 playground](replay-playground.html) or the [factory3d.v1 host](factory3d-app/) (`npm run preview:8765` in that folder; prefer http://127.0.0.1:8765/). The factory loads traces from [samples/factory/catalog.json](samples/factory/catalog.json) and paint rules from [samples/factory/bay_activity_host.json](samples/factory/bay_activity_host.json) (regenerate both with `PYTHONPATH=. uv run python scripts/export_factory_traces.py` for samples that have images in-tree). Folder runs also write `replay.html` next to the NDJSON when `save_run_events` is on. Detect / evaluate side panels are driven by `src/visualizers/bay_activity` strategies (bubbles means + real thresholds, OCR/barcode confidence, evaluate durations), fed by field-type signal adapters under `src/algorithm/template/detection/signals`.
