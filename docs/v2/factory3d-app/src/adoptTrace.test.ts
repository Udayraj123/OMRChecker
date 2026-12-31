// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { beforeEach, describe, expect, it, vi } from "vitest";

import { bayLocation, PLANT_LOCATION } from "./domain/location.ts";
import { viewerLocation } from "./plant/state/location.ts";
import { createSession } from "./plant/state/session.ts";
import { createTraceAdopter } from "./plant/trace/adoptTrace.ts";
import { plantStore, resetPlantStore } from "./store/plantStore.ts";

const ndjson = [
  { seq: 1, span_id: "a", sheet_id: "a.jpg", kind: "omr.file.process" },
  { seq: 7, kind: "omr.file.process.located", attrs: { bay: "pp.crop" } },
]
  .map((event) => JSON.stringify(event))
  .join("\n");

function setup() {
  const session = createSession();
  const calls: string[] = [];
  const note = (name: string) => () => {
    calls.push(name);
  };
  const rebuild = vi.fn(note("rebuild"));
  const adopt = createTraceAdopter({
    session,
    location: viewerLocation,
    stage: { resetView: note("resetView") },
    queries: { resetIndex: note("resetIndex") },
    presenter: () => ({ release: note("release"), clear: note("clear") }),
    onRebuilt: note("onRebuilt"),
    layout: { rebuild, junctionIds: ["pp.crop"], kindTracks: [] },
    camera: { cancel: note("cancelCamera") },
    room: { close: note("closeRoom") },
    faceplate: { invalidate: note("invalidate") },
    transport: { stop: note("stop") },
    present: note("present"),
  });
  return { session, adopt, calls, rebuild };
}

describe("trace adoption", () => {
  beforeEach(resetPlantStore);

  it("takes the trace into the session and rewinds", () => {
    const { session, adopt } = setup();
    session.cursor = 5;
    viewerLocation.set(bayLocation("split"));
    adopt(ndjson, "Sample");
    expect(session.events).toHaveLength(2);
    expect(session.maxSeq).toBe(7);
    expect(session.cursor).toBe(0);
    expect(viewerLocation.get()).toBe(PLANT_LOCATION);
    expect(plantStore.getState().controlsEnabled).toBe(true);
    expect(plantStore.getState().sourceText).toContain("Sample");
  });

  it("clears the old views, builds the plant, then presents", () => {
    const { adopt, calls } = setup();
    adopt(ndjson, "Sample");
    expect(calls).toEqual([
      "resetIndex",
      "invalidate",
      "closeRoom",
      "cancelCamera",
      "resetView",
      "stop",
      "release",
      "clear",
      "rebuild",
      "onRebuilt",
      "present",
    ]);
  });

  it("builds stations from the whole trace", () => {
    const { adopt, rebuild } = setup();
    adopt(ndjson, "Sample");
    expect(rebuild).toHaveBeenCalledWith(
      ["pp.crop"],
      expect.objectContaining({ includeEvaluate: false }),
    );
  });
});
