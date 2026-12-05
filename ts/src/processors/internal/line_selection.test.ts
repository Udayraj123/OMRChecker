// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays select_line_points on the same cases as src/tests/processors/test_line_selection.py (values recorded from
// the Python run): a 3-point top contour, a line at y = 10, and budget 3.

import assert from "node:assert/strict";
import { test } from "node:test";

import { LayoutPoint } from "../../algorithm/template/layout/layout_geometry.gen.js";
import { select_line_points } from "./line_selection.gen.js";

const contour = [new LayoutPoint(0, 0), new LayoutPoint(20, 0), new LayoutPoint(40, 0)];
const lineStart = new LayoutPoint(0, 10);
const lineEnd = new LayoutPoint(40, 10);

function xy(points: LayoutPoint[]): [number, number][] {
  return points.map((p) => [p.x, p.y]);
}

void test("selected edge equal to target keeps the order", () => {
  const found = select_line_points(contour, "TOP", "TOP", lineStart, lineEnd, 3);
  assert.deepEqual(xy(found.control_points), [
    [0, 0],
    [20, 0],
    [40, 0],
  ]);
  assert.deepEqual(xy(found.destination_points), [
    [0, 10],
    [20, 10],
    [40, 10],
  ]);
});

void test("selected edge other than target reverses contour and line together", () => {
  const found = select_line_points(contour, "TOP", "BOTTOM", lineStart, lineEnd, 3);
  assert.deepEqual(xy(found.control_points), [
    [40, 0],
    [20, 0],
    [0, 0],
  ]);
  assert.deepEqual(xy(found.destination_points), [
    [40, 10],
    [20, 10],
    [0, 10],
  ]);
});

void test("a budget below two is refused", () => {
  assert.throws(
    () => select_line_points(contour, "TOP", "TOP", lineStart, lineEnd, 1),
    /max_points=1 < 2/,
  );
});
