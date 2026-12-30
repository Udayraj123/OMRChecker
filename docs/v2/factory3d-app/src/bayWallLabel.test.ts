// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import { describe, expect, it } from "vitest";
import {
  bayWallLabelPose,
  bayWallPanelHeight,
  bayWallPanelPose,
} from "./domain/l0Packets.ts";

const STATION = { x: 4, y: 0, z: -2 };

describe("bay wall label pose", () => {
  it("sits above the wall billboard top edge, in the billboard plane", () => {
    for (const bayId of ["track.bubbles_interpret", "evaluate"]) {
      const panel = bayWallPanelPose(bayId, STATION) as { y: number; z: number };
      const label = bayWallLabelPose(bayId, STATION) as {
        x: number;
        y: number;
        z: number;
      };
      const top = panel.y + bayWallPanelHeight(bayId) / 2;
      expect(label.y).toBeGreaterThan(top);
      expect(label.z).toBe(panel.z);
      expect(label.x).toBe(STATION.x);
    }
  });

  it("is absent without a station", () => {
    expect(bayWallLabelPose("collector", null)).toBeNull();
  });
});
