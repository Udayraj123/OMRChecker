// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays morph_line_zone on the Python oracle zone: 40x60 light (200) with a dark bar (40)
// at rows 18..20, columns 5..54. The kernel is an all-ones 3x15 block (numpy ones, uint8).

import assert from "node:assert/strict";
import { test } from "node:test";

import * as cv2 from "../../runtime/cv2_shim.js";
import { morph_line_zone } from "./line_morphology.gen.js";
import { loadOpenCv } from "../../testing/test_support.js";

void test("morph_line_zone matches the Python oracle", async () => {
  const cv = await loadOpenCv();
  const measured = cv2.withScope(() => {
    const zone = new cv.Mat(40, 60, cv.CV_8UC1, new cv.Scalar(200));
    cv.rectangle(
      zone,
      new cv.Point(5, 18),
      new cv.Point(54, 20),
      new cv.Scalar(40),
      -1,
    );
    const kernel = new cv.Mat(3, 15, cv.CV_8UC1, new cv.Scalar(1));
    const steps = morph_line_zone(zone, 0.5, 140, kernel);
    const morphed = steps.line_morphed;
    const data = Array.from(morphed.data);
    return {
      rows: morphed.rows,
      cols: morphed.cols,
      sum: data.reduce((total, value) => total + value, 0),
      row19Head: data.slice(19 * 60, 19 * 60 + 12),
      row19Tail: data.slice(19 * 60 + 48, 19 * 60 + 60),
      col30: Array.from({ length: 40 }, (_, row) => data[row * 60 + 30] ?? -1),
      darkerTopLeft: steps.darker_image.data[0],
      normalisedSum: Array.from(steps.normalised.data).reduce(
        (total, value) => total + value,
        0,
      ),
    };
  });
  // Oracle values recorded from Python (src/processors/internal/line_morphology.py).
  assert.equal(measured.rows, 40);
  assert.equal(measured.cols, 60);
  assert.equal(measured.sum, 573750);
  assert.deepEqual(measured.row19Head, [255, 255, 255, 255, 255, 0, 0, 0, 0, 0, 0, 0]);
  assert.deepEqual(measured.row19Tail, [0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255]);
  assert.equal(measured.darkerTopLeft, 156);
  assert.equal(measured.normalisedSum, 573750);
  assert.equal(measured.col30[18], 0);
  assert.equal(measured.col30[0], 255);
});
