// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";

import {
  BARCODE_BAY,
  BUBBLES_DETECT_BAY,
  BUBBLES_INTERPRET_BAY,
  KIND_TRACK_IDS,
  OCR_BAY,
} from "./domain/plantBays.ts";
import { beltStationPlan } from "./scene/beltLayout.ts";
import { OVERVIEW } from "./scene/overview.ts";

/** How close each kind lane is to the overview camera; larger is nearer. */
function nearness(kindTracks: readonly string[]) {
  const towardCamera = Math.sign(OVERVIEW.position.z);
  const { stations } = beltStationPlan([], { kindTracks });
  return (id: string) => towardCamera * stations.find((s) => s.id === id)!.z;
}

describe("kind lanes", () => {
  it("puts both bubble bays in the lane nearest the camera", () => {
    const near = nearness(KIND_TRACK_IDS);
    expect(near(BUBBLES_INTERPRET_BAY)).toBe(near(BUBBLES_DETECT_BAY));
    expect(near(BUBBLES_DETECT_BAY)).toBeGreaterThan(near(OCR_BAY));
    expect(near(OCR_BAY)).toBeGreaterThan(near(BARCODE_BAY));
  });

  it("keeps a lone bubble lane on the camera's side of the belt", () => {
    const near = nearness([BUBBLES_DETECT_BAY, BUBBLES_INTERPRET_BAY]);
    expect(near(BUBBLES_DETECT_BAY)).toBeGreaterThan(0);
  });
});
