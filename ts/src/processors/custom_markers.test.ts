// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays best_marker_match results recorded by src/tests/port/test_custom_markers_fixture.py.
// Positions and scales must match exactly; scores within float32 noise between OpenCV builds.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import { best_marker_match } from "./custom_markers.gen.js";
import { type Mat, withScope } from "../runtime/cv2_shim.js";
import { loadOpenCv } from "../testing/test_support.js";
import { tsRoot } from "../testing/paths.js";

interface MatchCase {
  patch: number[][];
  marker: number[][];
  rescaleLow: number;
  rescaleHigh: number;
  steps: number;
  match: { x: number; y: number; scale: number; score: number } | null;
}

const CASES = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/custom_markers_cases.json"), "utf8"),
) as MatchCase[];

function matFrom(cv: Awaited<ReturnType<typeof loadOpenCv>>, rows: number[][]): Mat {
  const height = rows.length;
  const width = rows[0]?.length ?? 0;
  return cv.matFromArray(height, width, cv.CV_8UC1, Uint8Array.from(rows.flat()));
}

void test("best_marker_match matches Python on every fixture case", async () => {
  const cv = await loadOpenCv();
  for (const testCase of CASES) {
    const patch = matFrom(cv, testCase.patch);
    const marker = matFrom(cv, testCase.marker);
    const best = withScope(() =>
      best_marker_match(
        patch,
        marker,
        testCase.rescaleLow,
        testCase.rescaleHigh,
        testCase.steps,
      ),
    );
    if (testCase.match === null) {
      assert.equal(best, null);
    } else {
      assert.ok(best !== null, "expected a match");
      assert.equal(best.x, testCase.match.x);
      assert.equal(best.y, testCase.match.y);
      assert.equal(best.scale, testCase.match.scale);
      assert.ok(Math.abs(best.score - testCase.match.score) <= 1e-5);
    }
    patch.delete();
    marker.delete();
  }
});
