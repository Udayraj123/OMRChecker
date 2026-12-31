// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it, vi } from "vitest";
import { projectL0 } from "./domain/projectL0.ts";
import { createFaceplatePanel } from "./plant/hud/faceplatePanel.ts";
import {
  plantStore,
  resetPlantStore,
  type PlantViewState,
} from "./store/plantStore.ts";

function setup() {
  const published: Partial<PlantViewState>[] = [];
  const view = {
    cursor: 3,
    maxSeq: 9,
    events: [],
    selectedBayId: null as string | null,
    atRoot: true,
    focus: { id: null, label: "run", kind: "omr.directory.process" },
    focusParent: null,
    plantIncludesEvaluate: false,
    activeKindTracks: [],
    bubblesRoomSelected: false,
    inFlipbookRoom: false,
  };
  const sources = {
    evaluateHudSummary: () => ({
      score: null,
      explanation: null,
      confidence: null,
    }),
    topSlowFields: () => [],
    sheetsAtBay: () => [],
    sheetConfidenceSummary: () => ({}),
    latestSignalCentrePoints: () => [],
    durationHistogram: () => ({ title: "", spark: { bars: [], labels: [] } }),
    currentStepDuration: () => null,
    maxWallTs: () => null,
  };
  const panel = createFaceplatePanel({
    view: () => view,
    projectL0: vi.fn(),
    sources,
    flipbookHintText: () => "Field 1",
    updatePlantChrome: vi.fn(),
    fileSpanForSheet: () => null,
    drillInto: vi.fn(),
    rerender: vi.fn(),
    publishView: (patch) => published.push(patch),
  });
  const deps = { locatedBay: () => null, bayForKind: () => null };
  const state = { ...projectL0([], 0, deps), intensity: 0.5 };
  const render = (light = false) => {
    panel.render([], state, { light });
  };
  const latest = () => Object.assign({}, ...published) as Partial<PlantViewState>;
  const bodies = () => published.filter((patch) => patch.faceBody).length;
  const clears = () => published.filter((patch) => patch.faceNotice === null).length;
  return { panel, render, view, latest, bodies, clears };
}

describe("faceplate panel", () => {
  it("publishes the clock and title", () => {
    const { render, latest } = setup();
    render();
    expect(latest().clockText).toBe("seq 3 / 9 · 0 at this level · intensity 0.50");
    expect(latest().faceTitle).toBe("run");
  });

  it("skips an unchanged light render until invalidated", () => {
    const { panel, render, bodies } = setup();
    render();
    render(true);
    expect(bodies()).toBe(1);
    panel.invalidate();
    render(true);
    expect(bodies()).toBe(2);
  });

  it("shows the flipbook hint inside the flipbook room", () => {
    const { render, view, latest } = setup();
    view.inFlipbookRoom = true;
    render();
    expect(latest().faceHint).toBe("Field 1 · Up leaves the room.");
  });

  it("has no table to scroll and no sheets to cycle outside evaluate", () => {
    const { panel, render, latest } = setup();
    render();
    expect(panel.scrollEvalTable(2)).toBe(false);
    expect(panel.cycleEvalFocus(1)).toBe(false);
    panel.resetEvalFocus();
    expect(latest().evalScrollReset).toBeGreaterThan(0);
  });

  it("drops a passing notice only when the body is rebuilt", () => {
    const { render, clears } = setup();
    render();
    render(true);
    expect(clears()).toBe(1);
  });

  it("keeps the focused evaluate sheet in the store", () => {
    resetPlantStore();
    const { panel } = setup();
    panel.focusEvalSheet("b.jpg");
    expect(plantStore.getState().evalFocusSheetId).toBe("b.jpg");
  });
});
