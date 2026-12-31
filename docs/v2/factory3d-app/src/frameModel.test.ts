// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";

import { frameModel, placeSheets, repaintKind } from "./domain/frameModel.ts";
import { projectL0 } from "./domain/projectL0.ts";

const events = [
  { seq: 1, sheet_id: "a.jpg", kind: "omr.file.process", status: "started" },
  { seq: 5, sheet_id: "b.jpg", kind: "omr.file.process", status: "started" },
];
const deps = { locatedBay: () => null, bayForKind: () => null };
const project = (cursor: number) => projectL0(events, cursor, deps);
const inputs = { cursor: 3, playing: true, location: "plant", page: 0 };

describe("frame model", () => {
  it("shows only the events up to the cursor", () => {
    const model = frameModel({ events, cursor: 3, latchMode: "off" }, project);
    expect(model.shownEvents.map((event) => event.seq)).toEqual([1]);
  });

  it("counts the placed sheets per bay", () => {
    const model = frameModel({ events, cursor: 9, latchMode: "off" }, project);
    const { placements, viewState } = placeSheets(model, { "a.jpg": "split" });
    expect(placements.map((place) => place.nodeId)).toEqual(["split"]);
    expect(viewState.occupancy.split).toBe(1);
  });
});

describe("repaint kind", () => {
  it("is light while play only moves the cursor", () => {
    expect(repaintKind(inputs, { ...inputs, cursor: 4 })).toEqual({
      light: true,
      force: false,
    });
  });

  it("forces the walls when play turns a flipbook page", () => {
    expect(repaintKind(inputs, { ...inputs, cursor: 4, page: 1 })).toEqual({
      light: true,
      force: true,
    });
  });

  it.each([
    ["paused", { playing: false, cursor: 4 }],
    ["a location change", { location: "bay", cursor: 4 }],
    ["an explicit refresh", {}],
  ])("is full after %s", (_name, change) => {
    expect(repaintKind(inputs, { ...inputs, ...change })).toEqual({
      light: false,
      force: true,
    });
  });
});
