# Excalidraw Template Editor — Project Plan

**Feature slug**: `excalidraw-template-editor`  
**Goal**: Replace the current text-based `--setLayout` CLI workflow with a visual, interactive Excalidraw canvas for designing OMR sheet templates, scan zones, and OCR regions.  
**Owner**: To be assigned  
**Created**: 2026-08-19

---

## Executive Summary

Current OMRChecker template design requires manual JSON editing of bubble coordinates, field blocks, and alignment zones — error-prone and not discoverable to non-technical users. This feature introduces a visual canvas (Excalidraw-based) where users can:

1. **Place bubble blocks** on a sheet grid
2. **Configure scan zones** for CropOnMarkers preprocessing  
3. **Define OCR regions** for text-based field detection
4. **Generate template.json** and config.json automatically from the canvas

**Success criteria**:
- Users can design a 10-question template (50 bubbles + 3 scan zones) in <5 minutes (vs. 20+ min manual JSON)
- Output template.json/config.json are valid and processable by existing OMRChecker pipeline
- New and existing templates can round-trip (import → edit → export)

---

## Phases & Milestones

### Phase 1: Canvas Infrastructure & Bubble Blocks (6–8 weeks)
**Goal**: Establish Excalidraw integration and core bubble block placement workflow.

**Deliverables**:
- [ ] Excalidraw canvas embedded in web UI (or CLI wrapper)
- [ ] Bubble block drawing tool (drag-and-drop or right-click menu)
- [ ] Bubble properties editor (position, dimensions, answer mapping)
- [ ] Grid overlay with template dimensions (configurable paper size)
- [ ] Export bubble layout → template.json (bubbleDimensions, templateDimensions, fieldBlocks)
- [ ] Import existing template.json → Excalidraw canvas
- [ ] Unit tests for bubble placement logic
- [ ] Integration tests (import → edit → export round-trip)

**Effort**: ~40–50 story points  
**Dependencies**: 
- Excalidraw React library (`@excalidraw/excalidraw`)
- Web server infrastructure (if moving from CLI-only)
- Template schema validation (existing `src/schemas/template_schema.py`)

**Risks**:
- Excalidraw embedding complexity (library stability, canvas rendering performance)
- Round-trip fidelity (ensure exported JSON matches imported coordinates exactly)

---

### Phase 2: CropOnMarkers Scan Zone Configuration (4–6 weeks)
**Goal**: Allow users to visually define scan zones for the CropOnMarkers preprocessor.

**Deliverables**:
- [ ] Scan zone drawing tool (rectangle primitives on canvas)
- [ ] Scan zone properties editor (margins, maxDisplacement per zone)
- [ ] Scan zone → preProcessors config generation (CropOnMarkers with zone boundaries)
- [ ] Visual feedback: highlight scan zone coverage over bubbles
- [ ] Export scan zones → config.json (outputs.preprocessing or separate section)
- [ ] Unit tests for zone geometry validation
- [ ] Integration tests (scan zone configuration + bubble detection)

**Effort**: ~25–30 story points  
**Dependencies**:
- Phase 1 (canvas infra)
- Existing CropOnMarkers preprocessor logic (src/processors/)
- Preprocessor schema validation

**Risks**:
- Overlapping/conflicting scan zones (validation logic)
- Zone margin constraints (prevent zones from exceeding canvas bounds)

---

### Phase 3: OCR Region Definition (4–6 weeks)
**Goal**: Enable users to define OCR regions for text-based field detection.

**Deliverables**:
- [ ] OCR region drawing tool (zone primitives, similar to scan zones)
- [ ] OCR region properties editor (language, field name, confidence threshold)
- [ ] OCR region → template.json (new or extended ocr: { regions: [] })
- [ ] Visual conflict detection: warn if OCR regions overlap bubble blocks
- [ ] Export OCR config → template.json
- [ ] Unit tests for OCR region geometry
- [ ] Integration tests with easyocr pipeline (when available)

**Effort**: ~20–25 story points  
**Dependencies**:
- Phase 1 (canvas infra)
- Existing OCR detection logic (src/algorithm/template/detection/)
- easyocr integration (optional, deferred if not critical)

**Risks**:
- OCR region accuracy (requires calibration on real sheets)
- Language/confidence tuning (may need separate UX for advanced settings)

---

### Phase 4: Polish, Integration & Deployment (3–4 weeks)
**Goal**: Hardening, documentation, and production readiness.

**Deliverables**:
- [ ] Undo/redo support in canvas
- [ ] Template validation on export (schema checks, dimension bounds)
- [ ] Error messaging and recovery (invalid zones, missing bubbles, etc.)
- [ ] Sample template gallery (pre-built examples users can import)
- [ ] End-to-end demo: canvas → template → OMRChecker evaluation
- [ ] User guide (visual walkthrough, keyboard shortcuts, tips)
- [ ] Performance optimization (canvas responsiveness with 100+ bubbles)
- [ ] Accessibility (keyboard navigation, screen reader support)
- [ ] Deployment: Docker image, cloud-hosted option, or CLI wrapper
- [ ] Documentation (README update, API reference if web service)

**Effort**: ~30–35 story points  
**Dependencies**:
- Phases 1–3 completion
- CI/CD pipeline for web service (if applicable)
- User feedback from beta testing (recommend internal pilot with 3–5 users)

**Risks**:
- Scope creep on polish (keep iterating via feedback post-launch)
- Performance bottleneck on large templates (monitor canvas rendering)

---

## Timeline

| Phase | Duration | Start (est.) | End (est.) |
|-------|----------|--------------|-----------|
| Phase 1 | 6–8 weeks | Week 1 | Week 8 |
| Phase 2 | 4–6 weeks | Week 8 | Week 14 |
| Phase 3 | 4–6 weeks | Week 14 | Week 20 |
| Phase 4 | 3–4 weeks | Week 20 | Week 24 |
| **Total** | **~24 weeks** | — | — |

**Parallelization opportunity**: Phase 2 and Phase 3 can overlap (weeks 12–20); Phase 4 parallelizes with late Phase 3.  
**Realistic range**: 18–22 weeks with overlap; 24 weeks with sequential waterfall.

---

## Dependencies & Blockers

### External
- **Excalidraw library stability** — Confirm React integration works with existing frontend stack (if web-based)
- **Frontend infrastructure** — Does OMRChecker currently have a web UI, or build one?
- **easyocr performance** — OCR region testing requires easyocr; defer Phase 3 if not installed in test env

### Internal
- **Template schema evolution** — Ensure `templateDimensions`, `fieldBlocks`, `preProcessors`, and `ocr` schema are finalized before Phase 1 (current: stable per root AGENTS.md)
- **Preprocessor plugin registry** — Phase 2 depends on CropOnMarkers being a registered preprocessor (current: ✅ exists in `src/processors/`)

### Team
- **Frontend engineer** (React/Excalidraw expertise) — Phases 1–4 lead
- **Backend engineer** (Python, template/processor logic) — Phases 1–3 integration + validation
- **QA engineer** — E2E testing, sample template library curation
- **Product/UX** — Phase 4 polish, user testing, documentation

---

## Success Metrics

### Phase 1
- [ ] Bubble placement round-trip: import → edit → export (zero coordinate loss)
- [ ] Canvas responsiveness: <100ms redraw at 100 bubbles
- [ ] Test coverage: >80% for bubble geometry logic

### Phase 2
- [ ] Scan zone configuration: CropOnMarkers preprocessor generates valid config.json
- [ ] User time reduction: template with 5 scan zones designed in <3 min (vs. manual JSON)
- [ ] No overlapping zone conflicts undetected

### Phase 3
- [ ] OCR region round-trip: import → edit → export preserves all region data
- [ ] Integration: export template.json accepted by easyocr detection pipeline
- [ ] Test coverage: >75% for OCR region logic

### Phase 4
- [ ] 3–5 beta users successfully design new templates without support
- [ ] Zero data loss during undo/redo (100-action depth min)
- [ ] Deployment: one-command launch (Docker/CLI/web service)

---

## Open Questions & Decisions

| Question | Owner | Impact | Target Resolution |
|----------|-------|--------|-------------------|
| Web UI vs CLI wrapper for Excalidraw? | Product | Tech stack, deployment, UX | Week 1 kickoff |
| Excalidraw as embedded lib or iframe wrapper? | Frontend | Security, state management | Phase 1 spike |
| Sample template gallery: bundled or crowdsourced? | Product | Maintenance, adoption | Phase 4 design |
| OCR region confidence tuning: UI sliders or advanced JSON? | UX | Complexity vs power | Phase 3 design |
| Mobile support for canvas editing? | Product | Scope, responsiveness | Post-Phase 4 |

---

## Risks & Mitigation

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|-----------|
| Excalidraw library instability or breaking changes | Medium | Schedule slip 2–4 weeks | Pin version, monitor releases, prototype early |
| Round-trip coordinate precision loss | Medium | Rework in Phase 1 | Unit tests with synthetic templates; validate against real scans in Phase 4 |
| Performance degradation (100+ bubbles) | Medium | Poor UX | Canvas optimization checkpoint at 50 bubbles in Phase 1 |
| Scope creep on polish (Phase 4) | High | Timeline slip 2–6 weeks | Define MVP feature set in Phase 1; track scope requests as future epics |
| User adoption: templates designed in canvas but not used in production | Low | Feature ROI | Secure internal pilot users; gather feedback early (post-Phase 2) |
| OCR region accuracy unpredictable | Medium | Phase 3 delay or demotion | Start easyocr spike in Phase 1; validate with real templates early |

---

## Effort Estimate Summary

| Phase | Story Points | Engineer-Weeks (1 FTE) | Status |
|-------|--------------|------------------------|--------|
| Phase 1 | 40–50 | 8–10 | Not started |
| Phase 2 | 25–30 | 5–6 | Not started |
| Phase 3 | 20–25 | 4–5 | Not started |
| Phase 4 | 30–35 | 6–7 | Not started |
| **Total** | **115–140** | **23–28** | — |

**Assumption**: 1 frontend engineer + 1 backend engineer (60/40 split front/back). Total calendar time: 18–24 weeks (with Phase 2/3 overlap).

---

## Next Steps (Pre-Phase 1)

1. **Week 1**: Architecture spike on Excalidraw integration (web vs CLI, embedding strategy)
2. **Week 1**: Finalize template schema (confirm all fields stable)
3. **Week 2**: Prototype bubble placement in Excalidraw (1–2 day POC)
4. **Week 2**: Secure frontend engineer assignment and kickoff planning
5. **Week 3**: Phase 1 design review + acceptance criteria sign-off

---

## Related Documents

- **HLD**: `generated-docs/hld/excalidraw-template-editor/HLD.md` (generated after this plan)
- **Template Schema**: [src/schemas/template_schema.py](../../../src/schemas/template_schema.py)
- **Existing Template Layout Editor**: [src/algorithm/template/layout/](../../../src/algorithm/template/layout/) (reference for round-trip logic)
- **Preprocessor Registry**: [src/processors/](../../../src/processors/)
- **Excalidraw React Docs**: https://excalidraw.com/ (external reference)

---

**Status**: Plan drafted; awaiting kickoff approval and Phase 1 spike planning.
