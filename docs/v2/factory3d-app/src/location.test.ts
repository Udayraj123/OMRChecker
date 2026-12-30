// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";

import {
  atRoot,
  bayLocation,
  canGoUp,
  crumbsOf,
  drilledLocation,
  focusParent,
  PLANT_LOCATION,
  selectedBayId,
  truncatedLocation,
} from "./domain/location.ts";

const file = { id: "span-a", label: "process", kind: "omr.file.process" };
const field = { id: "span-b", label: "field", kind: "omr.field" };
const labels = (location: Parameters<typeof crumbsOf>[0]) =>
  crumbsOf(location).map((crumb) => crumb.label);

describe("plant location", () => {
  it("stays at the plant root inside a bay room, but can go up", () => {
    const bay = bayLocation("track.ocr");
    expect(canGoUp(PLANT_LOCATION)).toBe(false);
    expect(canGoUp(bay)).toBe(true);
    expect(atRoot(bay)).toBe(true);
    expect(selectedBayId(bay)).toBe("track.ocr");
    expect(labels(bay)).toEqual(["run", "ocr"]);
  });

  it("drills from a bay into spans, leaving the bay behind", () => {
    const deeper = drilledLocation(drilledLocation(bayLocation("split"), file), field);
    expect(selectedBayId(deeper)).toBeNull();
    expect(focusParent(deeper)).toBe("span-b");
    expect(atRoot(deeper)).toBe(false);
    expect(labels(deeper)).toEqual(["run", "process", "field"]);
  });

  it("walks back up to a crumb depth", () => {
    const deeper = drilledLocation(drilledLocation(PLANT_LOCATION, file), field);
    expect(focusParent(truncatedLocation(deeper, 1))).toBe("span-a");
    expect(truncatedLocation(deeper, 0)).toBe(PLANT_LOCATION);
    expect(truncatedLocation(bayLocation("split"), 0)).toBe(PLANT_LOCATION);
    expect(selectedBayId(truncatedLocation(bayLocation("split"), 1))).toBe("split");
  });
});
