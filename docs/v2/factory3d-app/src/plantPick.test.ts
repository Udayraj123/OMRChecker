// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import { resolveDblclickTarget } from "./domain/plantPick.ts";

const lookups = {
  fileNodeForSheet: (sheetId: string | undefined) => `file:${sheetId}`,
  firstSpan: (kind: string): string | null => `first:${kind}`,
  spanUnderFocus: (kind: string): string | null => `under:${kind}`,
  firstSheetId: (): string | undefined => "s1",
};
const nested = { atRoot: false, plantIncludesEvaluate: true, ...lookups };
const resolve = (
  data: Record<string, unknown>,
  overrides: Partial<typeof nested> = {},
) => resolveDblclickTarget(data, { ...nested, ...overrides });
const station = (stationId: string) => ({ kind: "station", stationId });

describe("plant double-click target", () => {
  it("enters a bay from the root for panels and stations", () => {
    const select = { action: "selectBay", stationId: "split" };
    const panel = { kind: "bayPanel", stationId: "split" };
    expect(resolve(panel, { atRoot: true })).toEqual(select);
    expect(resolve(station("split"), { atRoot: true })).toEqual(select);
    expect(resolve(panel)).toBeNull();
  });

  it("drills into an entity node or its sheet", () => {
    expect(resolve({ kind: "entity", node: "n1" })).toEqual({
      action: "drill",
      node: "n1",
    });
    expect(resolve({ kind: "entity", sheetId: "s2" })).toEqual({
      action: "drill",
      node: "file:s2",
    });
  });

  it.each([
    ["ingress", "first:omr.directory.setup"],
    ["pp.crop", "first:omr.directory.setup"],
    ["split", "under:omr.file.detection"],
    ["collector", "under:omr.file.interpretation"],
    ["track.ocr", "under:omr.file.interpretation"],
    ["evaluate", "under:omr.file.evaluation"],
  ])("drills a nested %s station", (stationId, node) => {
    expect(resolve(station(stationId))).toEqual({ action: "drill", node });
  });

  it("falls back to the preprocessor span, then the file", () => {
    const only = (wanted: string) => (kind: string) => (kind === wanted ? "hit" : null);
    const missing = () => null;
    expect(
      resolve(station("pp.crop"), {
        firstSpan: missing,
        spanUnderFocus: only("omr.file.preprocessor.crop"),
      }),
    ).toEqual({ action: "drill", node: "hit" });
    expect(resolve(station("split"), { spanUnderFocus: missing })).toEqual({
      action: "drill",
      node: "file:s1",
    });
  });

  it("ignores stations with nothing to open", () => {
    expect(resolve(station("Results"))).toBeNull();
    expect(resolve(station("evaluate"), { plantIncludesEvaluate: false })).toBeNull();
  });
});
