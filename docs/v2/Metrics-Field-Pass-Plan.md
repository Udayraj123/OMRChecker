# Metrics, field passes, and visualizer plugins — implementation plan

This plan turns the design discussion on `v2/core-tdd-on-master` into sequenced work.
Python remains the oracle. TypeScript consumes generated pure modules and hand-written adapters.
Prefer one phase per PR slice; if a later phase lands early, keep its exit criteria and commit layers intact.

Related: [Metrics](Metrics.md), root `AGENTS.md` (layer commits, port rules), `ts/PORTING.md`.

---

## Locked decisions

### Metrics and consumers

1. **Prometheus text + `/metrics` stay** (CLI loopback listener and FastAPI). No in-repo Grafana/Prometheus deploy.
2. **Grafana is an external sink**, not an L3 visualizer plugin.
3. **Sheet gauges stay the ops contract** (`omr_run_*`, `omr_sheets_*`). Field/wave detail is additive events.
4. **Emit path is stable**: a thin telemetry façade updates gauges and appends domain events (Phase 1+). Visualizers never hook OpenCV.
5. **Clocks**: `seq` (required on every event), sheet `duration_s` (wall seconds on `sheet.transition` finished), plugin-owned `play_t` (may diverge). Optional `wall_*` metadata is **not** in v1 (defer to a later phase if needed).
6. **Python and TS `RunMetrics` golden Prometheus text must stay identical** when render output changes.

### Field processing

7. **Sheet parallelism stays** (`max_parallel_workers` + `process_in_input_order`).
8. **Field parallelism is in scope**, via map → barrier → map. Production may ThreadPool **OpenCV means** in the detect map; interpret stays after the reduce barrier. The pure `schedule_bubble_sheet` path is the generated PassPlan target (decision 12); it is not a second copy of today’s whole OpenCV loops.
9. **Bubbles**: detect (parallel) → **SET** frozen `BubbleFileContext.thresholds` (one file-threshold reduce) → `decide_field` (parallel). Other kinds may declare more than one reduce barrier via PassPlan.
10. **OCR / barcode (text)**: PassPlan declares a single **produce** wave; optional **analytics** never blocks answers. The runner emits `field.op` with phase `produce` (not interpret) and skips a fake reduce for produce-only sheets. Answer packaging still goes through the existing interpretation API (detection already holds the string).
11. **PassPlan per field kind** (1..N required waves + optional analytics). New detectors declare a plan; the scheduler does not hard-code two passes for everyone.
12. **Three bubble answer paths (same barriers, different roles):** `decide_sheet` = sequential oracle / TS `bubble_stage`; `schedule_bubble_sheet` = pure PassPlan path (generated, bag + events); `TemplateFileRunner` = production OpenCV + CSV aggregates. Do not grow a fourth path.
13. **Growing aggregates** live in a separate contributions bag (`AggregatesBag`) / analytics reduce—not inside frozen `BubbleFileContext`.
14. **Directory-level aggregates** update only on sheet finished / per-sheet reduce—never from concurrent field workers.
15. **Drawing / debug stacks** stay on the coordinator (or per-field buffers merged after the wave)—not from worker threads into shared state.
16. **CSV / response assemble** preserves template field order, not thread completion order.
17. **Nested pools (v1):** when sheet workers are `> 1`, field workers are forced to `1` (no product-cap override yet). Config default for `max_parallel_fields` is `1`.
18. **Pyodide / debug GUI**: field workers forced to 1 (same spirit as sheet workers).

### Visualizers

19. **Layers**: four emit/consume layers — L0 domain events, L1 topology, L2 pure `project(events, cursor)`, L3 visualizer plugins. No live fork / drain / branch re-run host.
20. **L3 plugins** (`pipeline.v1`, `factory3d.v1`, …) take `(topology, events, plugin_config)` from a **recorded** timeline (`run_events.ndjson`); each has JSON Schema params and a `TimingPolicy`. Playback shows what already happened; it does not mutate a live run.
21. **Prometheus** is a **sink**, not a `VisualizerPlugin`. v1 dual-writes gauges inside the telemetry façade; a separate event→Prometheus projector is optional later.
22. **Config A/B or full re-runs** are ordinary new folder runs (fresh `run_id` / `reset_run`), not forked suffixes of a parent event log.
23. **No event-status FSM** replacing gauges; status is derived by reducing transitions.
24. **Factory motion / locate events:** v1 originally allowed coarse sheet motion (enter → bays → chute) until junction enter/exit existed. Emit now includes `omr.file.process.located` (`attrs.bay` / `junction`) at stage boundaries plus `output_path` on routed; factory hosts prefer located over kind-prefix guesses. Fine preprocessor junction topology in L1 remains a topology task **before Phase 6**, not part of the field PassPlan phase (Phase 3).

### Port

25. Pure schedule/ops are generated; `ThreadPoolExecutor` (and any browser worker pool) stays outside generated modules.
26. Unique type names across port modules (no colliding `FileThresholds`-style exports).
27. Hand-written TS (`bubble_stage.ts`, `template_sheet.ts`) must follow the same wave/barrier semantics when the Python runner changes.

---

## Architecture snapshot

```text
Emit (orchestration)
  RunTelemetry → gauges (/metrics, Grafana scrape)
               → optional RunEvent log (L0)

Field schedule (per sheet)
  PassPlan(kind) → waves of FieldOps (parallel-safe)
                → reduce SET BubbleFileContext (and any PassPlan barriers)
                → assemble response (stable order)
                → optional analytics wave

Consume
  L2 project(events, cursor) → aggregates + entity locations
  L3 visualizers (pipeline | factory3d | …)     # recorded timeline only
  Sinks (Prometheus text, run_summary.json, optional run_events.ndjson, replay.html)
```

Paths: see **Package layout**. Phase numbers below are exit-criteria labels, not “code absent until then.”

---

## Status (working tree)

| Phase | Status | Notes |
|-------|--------|-------|
| 0 Prep | **done** | `core/metrics/*`, injectable registry, `sheet_id`, Metrics.md |
| 1 Sheet events + L1/L2 | **done** | `core/run_log/*`, `save_run_events`, projection ≡ snapshot tests |
| 2 Ops polish | **done** | listener/`/metrics`, `run_summary`, docs; JSON logs still separate |
| 3 PassPlan sequential | **done** | schedule + bag + runner waves; text events use **produce**; packaging via interpretation API |
| 4 Parallel fields | **done** | schema + nesting + detect pool + bubbles sample + mixed OCR stress (skip without easyocr) |
| 5 Field/wave events | **done** | `field.op` / `file.reduce.finished` into NDJSON; `wave_id` not required in v1 |
| 6 pipeline.v1 + playground | **done** | contract, playback, plugins, replay.html / docs playground |
| 7 factory3d.v1 | **done** | same events; hierarchical Three.js host (`docs/v2/factory3d-app/`, prefer `:8765`) with sample catalog, L0 belt, click-to-zoom L1 child spans; `located` + `pp.*` junctions, duration intensity, chute/bay reactions; **bay activity** via strategy scheduler (`src/visualizers/bay_activity`) + thin JS host loading `bay_activity_host.json` |
| 8 L4 branch | **dropped** | drain/fork / overlay suffix / branch CLI removed; recorded playback only |
| 9 TS port | **done** | `schedule/*` + `bubble_pass_schedule` generated; `bubble_stage.decideSheet` calls `schedule_bubble_sheet` |
| Package layout | **done** | tree under AGENTS roots; hard import cut (no flat `run_*.py` shims) |

---

## Package layout

Filesystem mirrors the layers above under existing AGENTS roots (no new top-level product packages):

```text
src/core/
  directory_runner.py, process_sheet.py, run_reporting.py, …   # orchestration
  metrics/                    # ops gauges + façade (emit)
    registry.py               # Prometheus RunMetrics
    listener.py               # loopback /metrics
    telemetry.py              # RunTelemetry façade
  run_log/                    # L0 + L1 + L2
    events.py                 # kinds, NDJSON write, project_*
    topology.py               # coarse L1

src/visualizers/
  contract.py                 # plugin Protocol / TimingPolicy
  playback.py                 # PlaybackSession host
  replay_html.py              # sink / attach helper (not a VisualizerPlugin)
  bay_activity/               # strategy scheduler for detect/evaluate panels
    contract.py               # ActivitySignal / BayActivityStrategy Protocol
    scheduler.py              # BayActivityScheduler (central driver)
    strategies.py             # bubbles / text / evaluate collectors
  plugins/
    pipeline_v1.py
    factory3d_v1.py           # projects bay_activity into factory frame

src/algorithm/template/detection/
  schedule/                   # cross-kind PassPlan + AggregatesBag
    pass_plan.py
    aggregates_bag.py
  signals/                    # FieldTypeSignalAdapter registry (emit attrs)
    contract.py
    bubbles.py
    text.py                   # OCR + barcode
  bubbles_threshold/
    bubble_pass_schedule.py   # pure bubble waves
    bubble_pass_parallel.py   # ThreadPool host (not generated)
  template_file_runner.py
```


---

## Phases

### Phase 0 — Prep (Prometheus text unchanged; additive plumbing only)

**Goal:** Call sites ready for events and injectable registries. Sheet gauges / listener / `save_run_summary` already ship; this phase does not re-land them.

| Task | Notes |
|------|--------|
| Telemetry façade over `RUN_METRICS` | `directory_runner` + server call façade only |
| Injectable registry | Default = process `RUN_METRICS`; folder runner accepts override |
| Bind `sheet_id` / `request_id` in worker and server | `bind_logging_context` inside `process_numbered_sheet` (required for Phase 1) |
| `SheetContext.sheet_id` | Same id as telemetry where the sheet session is created |
| Snapshot may add `in_flight` | Additive for run_summary / ops; Prometheus golden text unchanged |
| Document folder `reset_run` vs server cumulative gauges | Metrics.md note (user-facing metrics docs stay valid) |

**Exit:** Existing Prometheus golden text (Python + TS) and sample CSV outputs unchanged; façade tests green; TS `getSnapshot` stays in lockstep if snapshot keys change.

**Commits (AGENTS layers):** `feat(core,cli)` (+ `feat(server)` if app wiring moves; `feat(port)` if TS snapshot parity; `docs,chore(scripts)` for Metrics.md / this plan).

---

### Phase 1 — Sheet-level domain events (L0) + coarse topology (L1)

**Goal:** Append-only sheet/run transitions; gauges dual-written from the same façade.

| Task | Notes |
|------|--------|
| `RunEvent` schema (v1 kinds) | `run.transition`, `sheet.transition`, `sheet.routed`; open `attrs` |
| Optional `outputs.save_run_events` → NDJSON | Default off; **`feat(schemas)`** |
| Emit from façade at existing sheet sites | Include `run_id`, `seq`, `sheet_id`, optional top-level `duration_s` on sheet finished |
| Directory runner: events required with folder `run_id` | Server: per-request `run_id` / `request_id` without resetting process gauges |
| Coarse L1 topology | source → detect/evaluate-ish bays → destination sinks |
| L2 `project(events, cursor)` for sheet aggregates | Must match gauge snapshot at end of a folder run |
| Tests | Golden events for a tiny folder; projection ≡ `get_snapshot` |

**Exit:** Event log optional; Prometheus unchanged; projection tests lock aggregate parity.

**Out of scope here:** field ops, visualizer plugins, branching, preprocessor junction motion events.

**Preprocessor / fine junctions:** build L1 preprocessor junction nodes in a topology pass **before Phase 6** (not in Phase 3). Coarse L0 `omr.file.process.located` bay hops are emitted now (decision 24 unblocked); fine preprocessor enter–exit still waits on that topology pass.

---

### Phase 2 — Sinks and ops polish

| Task | Notes |
|------|--------|
| Keep listener + FastAPI `/metrics` / `/ready` | Already shipped; polish / harden only |
| `run_summary.json` from snapshot / projection | Flag already in schemas; optional L2 projection parity later |
| Docs: Metrics.md + scrape example | Keep in sync with shipped flags; Grafana external only |
| Structured JSON logs + request IDs | **Separate task** (ContextVars may already be bound; do not block this plan) |

**Exit:** Ops story complete for sheet-level metrics without visualizers.

---

### Phase 3 — Field PassPlan + pure map/reduce (still sequential)

**Goal:** Correct architecture under `max_parallel_fields == 1` (bit-identical outputs, including metrics files when those flags are on).

| Task | Notes |
|------|--------|
| PassPlan registry per `field_detection_type` | Bubbles: detect → reduce → interpret; text: produce; optional analytics later |
| Pure detect / reduce / interpret functions | Bubbles: reuse `file_thresholds` + `decide_field`; no aggregate writes in map |
| Frozen `BubbleFileContext` built only in reduce | Set-once by construction (production name, not Proto*) |
| `AggregatesBag` / contributions | **`save_image_metrics` / confidence trees must still populate correctly** in this phase |
| Refactor `TemplateFileRunner` to scheduler | Sequential executor first; text events use produce (decision 10) |
| Multi-mark + `get_omr_metrics_for_file` | Read reduce outputs |
| Drawing after waves or merge buffers | No shared debug stack from workers |
| Sample drift gate | `differing=0` vs pre-refactor |
| Retire `field_pass_proto` | Removed; Python under `detection/schedule/` + `bubble_pass_schedule.py` |
| Port generate | **Not** a Phase 3 exit gate — Phase 9 after convention reshape |

**Exit:** All samples byte-identical under `max_parallel_fields == 1`; schedule/bag unit tests green. Full TS sheet-chain parity and `npm run generate` for schedule modules are **Phase 9**.

**Commits:** `feat(detection,template)`; runner wiring may touch `feat(core,cli)`; new generated modules → `feat(port)` as needed.

---

### Phase 4 — Parallel fields

| Task | Notes |
|------|--------|
| `processing.max_parallel_fields` (default `1`) | **`feat(schemas)`** + defaults + runtime profile |
| Thread pool over pure ops per wave | Wait-group / barrier between waves |
| Nesting policy | Field workers `> 1` only if sheet workers == 1 (v1: no override cap) |
| Tests | Sequential ≡ parallel answers on a real sample; mixed bubbles+OCR stress optional if a sample exists |
| `estimate_run` | Optional note or rough speedup factor—do not claim false precision |

**Exit:** `max_parallel_fields > 1` matches sequential answer CSVs; Pyodide stays 1.

---

### Phase 5 — Field/wave events for metrics and zoom

| Task | Notes |
|------|--------|
| Emit `field.op` and `file.reduce.finished` | One kind per op; attrs carry `phase`, `pass_index`, `field_id` (`wave_id` not required in v1) |
| L2 projections: fields in wave, waves done | HUD scrubbing stays sheet-based on the recorded log |
| Optional Prometheus field histograms | Behind a flag; sheet gauges remain primary |
| Analytics wave events (optional) | Richer confidence/timing signals; **does not replace Phase 3 metrics-file correctness** |

**Exit:** NDJSON (if enabled) shows detect→reduce→interpret; answers unchanged.

---

### Phase 6 — Visualizer plugin contract + first plugin

| Task | Notes |
|------|--------|
| Freeze plugin interface | `configSchema`, `defaults`, `build_scene`, `TimingPolicy`; `attach_host` is host-optional (plugins may no-op) |
| Host `PlaybackSession` | `start_playback` / `stop_playback` / `move_play_steps` / `set_play_time` / speed; aggregates from L2 |
| Ship `pipeline.v1` | 2D nodes/packets; aesthetic or hybrid timing; may attach on coarse L1 alone |
| Prerequisite: preprocessor junctions | From the pre-Phase-6 topology pass only if the view needs them (not PassPlan work) |
| Wire demo or docs playground | Consume saved `run_events.ndjson` + topology (`replay.html` and/or browser demo) |
| Hand-written exceptions / inventory | Python event modules `out_of_scope` or partial as appropriate |

**Exit:** Replay a recorded run in pipeline view; switching plugin config does not rewrite L0.

---

### Phase 7 — Factory 3D plugin (later)

| Task | Notes |
|------|--------|
| `factory3d.v1` | Belts, junctions from L1, chutes by destination |
| Zoom hook `on_select(entity)` | Faceplate from L2; detail artifacts later |
| TimingPolicy hybrid/aesthetic | Wall durations optional metadata only |
| Motion source | Prefer `omr.file.process.located`; kind-prefix fallback (decision 24) |

**Exit:** Same event file drives pipeline and factory.

---

### Phase 8 — Experiment host / branching (dropped)

**Dropped.** Live drain/fork, config-overlay suffix re-runs, and branch CLI are out of scope. L3 plugins scrub a recorded `run_events.ndjson` only. A threshold A/B is a new folder run with a fresh metrics registry (`reset_run`), not a forked parent timeline.

---

### Phase 9 — TypeScript port alignment (with Phases 3–5)

| Task | Notes |
|------|--------|
| Generate pure schedule/ops modules | Already started in Phase 3; keep conventions |
| Keep `bubble_stage.ts` barrier parity | `decideSheet` calls generated `schedule_bubble_sheet` (PassPlan path); OpenCV means stay shim-side |
| Fixtures record wave boundaries if asserted | Python oracle |
| Inventory + PORTING-DECISIONS | PassPlan, parallel fields, name-collision lesson |
| No generated ThreadPool | Browser/Node adapter optional later |
| Golden Prometheus text | Keep `run_metrics.test.ts` in lockstep with Python |

**Exit:** `npm test` + `check:generated` green; sample 1 answers unchanged.

---

## Feature adaptation checklist

Use when touching a phase; tick in PRs.

| Area | Phase | Adaptation |
|------|-------|------------|
| `TemplateFileRunner` | 3–4 | Scheduler + PassPlan |
| Bubbles / OCR / barcode runners | 3 | Ops + plans |
| File/directory aggregates | 3–5 | Contributions + reduce |
| `save_image_metrics` / confidence | **3** (correctness), 5 (wave events) | Analytics bag |
| Multi-mark / `get_omr_metrics_for_file` | 3 | Post-reduce reads |
| Drawing / debug | 3–4 | Coordinator or merge |
| Conditional evaluation | 3 | After assemble only |
| CSV / labels / columns | 3–4 | Stable field order |
| `RunMetrics` / listener / server | 0–2, 5 | Façade + optional field series (`core/metrics/`) |
| Config schema flags | 1, 4 (+ shipped `metrics_port` / `save_run_summary`) | `feat(schemas)` |
| `estimate_run` | 4 | Nesting-aware notes |
| Runtime profile | 4 | Field-worker caps (metrics listener capability already ships) |
| Package layout | — | `metrics/`, `run_log/`, `visualizers/`, `detection/schedule/` |
| Preprocessors / alignment | — | Unchanged before field waves |
| L1 preprocessor junctions | done (coarse) | `build_sheet_topology` / `pp.*` located bays; fine enter–exit still optional |
| TS bubble/template sheet | 9 | Wave parity |
| Visualizers | 6–7 | L3 only (`src/visualizers/`); recorded timeline |

---

## Explicit non-goals (until a phase says otherwise)

- Replacing Prometheus gauges with an event-only world
- In-repo Grafana/Loki stacks
- Parallel preprocessors or parallel fields without PassPlan
- Interpreting bubbles before `BubbleFileContext` thresholds are set
- Live drain/fork / branch re-run of a parent event log (use a fresh run instead)
- Generating ThreadPool / Three.js inside python2ts modules
- Structured JSON logging as a blocker for Phases 0–2
- Treating Grafana as a visualizer plugin
- Requiring fine preprocessor enter/exit beyond coarse `pp.*` located bays
- Long-lived import shims for flat `src/core/run_*.py` after **Package layout** (hard cut only)

---

## Naming / call-depth conventions (schedule surface)

Public verbs stay short; port workarounds stay private:

| Public | Role |
|--------|------|
| `pass_plan_for` | kind → `PassPlan` |
| `file_wave_schedule` | kinds → merged ordered waves |
| `schedule_bubble_sheet` | pure bubble result (`BubbleScheduleResult`) |
| `empty_bag` / `bag_extend` / `values_by_label` | contributions bag |
| `read_run_events` / `project_field_op_counts` / `project_field_op_duration_histogram` | recorded log load + phase counts / duration buckets |

Private helpers in `pass_plan.py`: `_find_wave`, `_upsert_wave`, `_merge_waves`, `_order_waves` only. Do not add micro-folds (`_rest`, `_fold_*`) back. Constants (`KIND_*`, `PHASE_*`) live in `pass_plan.py` and are listed under `constants` in `ts/port_modules.json` so siblings import them (no local copies).

---

## Remaining work (next slices)

Phases 0–7 and 9 exit criteria are met on this tree; Phase 8 (L4 fork) is **dropped**. Optional follow-ups (not blockers):

1. ~~Field-op analytics counts behind a flag~~ — `outputs.emit_field_op_counts` writes `field_op_counts` into `run_summary.json` via `project_field_op_counts`.
2. ~~Field duration histograms behind a flag~~ — `outputs.emit_field_duration_histogram` writes `field_duration_histogram` via `project_field_op_duration_histogram` (per-phase buckets from finished detect/interpret/threshold leaves). TS mirror: `ts/src/app/field_op_projections.ts`.
2b. ~~Confusion-zone counts behind a flag~~ — `outputs.emit_confusion_counts` writes `confusion_counts` (`folder` and per-`sheets` totals of interpreted fields, fields with a confused bubble, and confused bubbles) into `run_summary.json` via `project_confusion_counts`. Not mirrored in `ts/`.
3. ~~Hierarchical `omr.*` event names + spans~~ — L0 kinds follow `omr.directory.*` / `omr.file.*`; every child kind is a dotted extension of its parent (e.g. `omr.directory.setup.load_template`, `omr.file.output_generation.save_results`, `omr.file.interpretation.bubbles_threshold.threshold_calculation`). `replay.html` drills by `parent_id`. Analytics PassPlan wave stays deferred (no consumer yet).
3. ~~`AggregatesBag` ↔ `TemplateFileRunner`~~ — **closed deferred.** Schedule bag values match `decide_sheet` oracle answers (tested). Production `save_image_metrics` / confidence trees stay on interpretation aggregates; do not merge stores until a consumer needs one bag.

**Spike / port status:** `field_pass_proto` was removed. Event kinds are `field.op` and `file.reduce.finished`. See **Package layout** and **Status**.

---

## Verification bar (every phase)

- `OMR_CHECKER_CONTAINER=true uv run pytest --cov=src --cov-fail-under=70` (or the touched subset + architecture)
- Sample drift `differing=0` when detection/runner outputs can move (Phases 3–4)
- `cd ts && npm run port:preflight && npm run generate && npm run check:generated && npm test` when port modules change
- Prometheus golden text parity in **Python and TS** when touch `RunMetrics` / façade render
- Update `ts/port_inventory.json` paths when moving Python modules
- No skip of sample gates without asking (AGENTS rule 8)
