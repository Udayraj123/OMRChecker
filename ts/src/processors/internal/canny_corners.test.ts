// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays find_canny_corners on the Python oracle image (a 7x7 block at x 3..9, y 2..8 of 12x12).

import assert from "node:assert/strict";
import { test } from "node:test";

import * as cv2 from "../../runtime/cv2_shim.js";
import { find_canny_corners } from "./canny_corners.gen.js";
import { loadOpenCv } from "../../testing/test_support.js";

void test("find_canny_corners matches the Python oracle for dot and line scanners", async () => {
  const cv = await loadOpenCv();
  const image = new cv.Mat(12, 12, cv.CV_8UC1, new cv.Scalar(0));
  cv.rectangle(image, new cv.Point(3, 2), new cv.Point(9, 8), new cv.Scalar(255), -1);
  const measured = cv2.withScope(() => {
    const dot = find_canny_corners(image, "PATCH_DOT");
    const line = find_canny_corners(image, "PATCH_LINE");
    const none = find_canny_corners(
      new cv.Mat(12, 12, cv.CV_8UC1, new cv.Scalar(0)),
      "PATCH_DOT",
    );
    return {
      dot: {
        corners: dot?.ordered_patch_corners.rows,
        edges: dot ? edgePairs(dot.edge_contours_map) : undefined,
      },
      line: {
        corners: line?.ordered_patch_corners.rows,
        edges: line ? edgePairs(line.edge_contours_map) : undefined,
      },
      none: none === null,
    };
  });
  // Oracle (Python, same image): the dot path keeps the exclusive far side at 10 and 9.
  assert.deepEqual(measured.dot.corners, [
    [3, 2],
    [10, 2],
    [10, 9],
    [3, 9],
  ]);
  assert.deepEqual(measured.dot.edges, {
    TOP: [
      [3, 2],
      [9, 2],
      [10, 2],
    ],
    RIGHT: [
      [10, 2],
      [10, 9],
    ],
    BOTTOM: [
      [10, 9],
      [9, 8],
      [3, 9],
    ],
    LEFT: [
      [3, 9],
      [3, 8],
      [3, 2],
      [3, 2],
    ],
  });
  // The line path uses the rotated box, which is the block itself.
  assert.deepEqual(measured.line.corners, [
    [3, 2],
    [9, 2],
    [9, 8],
    [3, 8],
  ]);
  assert.deepEqual(measured.line.edges, {
    TOP: [
      [3, 2],
      [9, 2],
    ],
    RIGHT: [
      [9, 2],
      [9, 2],
      [9, 8],
    ],
    BOTTOM: [
      [9, 8],
      [9, 8],
      [3, 8],
      [3, 8],
    ],
    LEFT: [
      [3, 8],
      [3, 2],
      [3, 2],
    ],
  });
  assert.equal(measured.none, true);
  image.delete();
});

// Edge maps as plain pairs, read from LayoutPoint objects.
function edgePairs(
  edges: Record<string, { x: number; y: number }[]>,
): Record<string, number[][]> {
  return Object.fromEntries(
    Object.entries(edges).map(([edge, points]) => [
      edge,
      points.map((point) => [point.x, point.y]),
    ]),
  );
}
