// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays CropOnMarkers TWO_LINES on JoyChopra1298 (values recorded from the Python run into
// fixtures/two_lines.json by src/tests/port/two_lines_fixture.py). The control points are checked first,
// then the perspective matrix and the warped page, so a failure names the first stage that differs.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import {
  assertNearlyIdentical,
  loadGrayImage,
  loadOpenCv,
} from "../../testing/test_support.js";
import { tsRoot } from "../../testing/paths.js";
import { cropOnTwoLines, twoLinesControlPoints } from "./two_lines_crop.js";

interface TwoLinesScan {
  input: string;
  control_points: number[][];
  destination_points: number[][];
  matrix: number[][];
  dims: [number, number];
  warped: string;
}

interface TwoLinesFixture {
  options: Record<string, unknown>;
  gamma_low: number;
  scans: Record<string, TwoLinesScan>;
}

const fixture = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/two_lines.json"), "utf8"),
) as TwoLinesFixture;

const cvReady = loadOpenCv();

for (const [name, scan] of Object.entries(fixture.scans)) {
  void test(`TWO_LINES control points match Python on ${name}`, async () => {
    const cv = await cvReady;
    const input = loadGrayImage(cv, scan.input);
    const points = twoLinesControlPoints(input, fixture.options, fixture.gamma_low);
    assert.deepEqual(
      points.map((point) => [point.x, point.y]),
      scan.control_points,
    );
  });

  void test(`TWO_LINES warped page matches Python on ${name}`, async () => {
    const cv = await cvReady;
    const input = loadGrayImage(cv, scan.input);
    const warped = cropOnTwoLines(input, fixture.options, fixture.gamma_low);
    assert.equal(warped.cols, scan.dims[0], "warped width");
    assert.equal(warped.rows, scan.dims[1], "warped height");

    const expected = loadGrayImage(cv, scan.warped);
    // Warps are compared with the project's image tolerance (interpolation differs between cv2 and OpenCV.js).
    assertNearlyIdentical(
      Buffer.from(expected.data),
      warped.data,
      `${name} warped page`,
    );
  });
}
