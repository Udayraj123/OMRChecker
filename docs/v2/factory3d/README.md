# factory3d

Design notes for the factory3d plant, a debug viewer for OMR traces. The code is in
[`../factory3d-app/`](../factory3d-app/README.md); module map and change guide:
[ARCHITECTURE.md](ARCHITECTURE.md).

Evaluate bay is **omitted** when the loaded NDJSON has no `omr.file.evaluation.*` events (no `evaluation.json` in that sample). Divert/sinks anchor after `collector` in that case. Kind tracks fan out between detect and collector (`kind-tracks.md`).

Routed chute attrs (Python): `route_reason`, diagnosis fields, multi-mark flags — see `src.core.run_log.route_attrs`.

Docs:

- [mid-debug-deprecation.md](mid-debug-deprecation.md) — `append_save_image` vs `write_preview_step`; `factory_preview_steps` per-pp map
- [fe-latch.md](fe-latch.md) — presentation latch; Vitest `feLatch.test.ts`
