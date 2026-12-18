// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Same recorded values as src/tests/port/test_rectangle_points.py (CPython MathUtils before the move).

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  add_points,
  get_rectangle_points,
  get_rectangle_points_from_box,
  select_edge_from_rectangle,
  shift_points_from_origin,
} from "./rectangle_points.gen.js";

const RECTANGLE: [
  [number, number],
  [number, number],
  [number, number],
  [number, number],
] = [
  [3, 5],
  [43, 5],
  [43, 25],
  [3, 25],
];

void test("rectangle corners are recorded in tl, tr, br, bl order", () => {
  assert.deepEqual(get_rectangle_points(3, 5, 40, 20), [
    [3, 5],
    [43, 5],
    [43, 25],
    [3, 25],
  ]);
  assert.deepEqual(get_rectangle_points(-2.5, 0, 7, 9.5), [
    [-2.5, 0],
    [4.5, 0],
    [4.5, 9.5],
    [-2.5, 9.5],
  ]);
});

void test("the box form matches the plain form", () => {
  assert.deepEqual(get_rectangle_points_from_box([3, 5], [40, 20]), [
    [3, 5],
    [43, 5],
    [43, 25],
    [3, 25],
  ]);
});

void test("shift and add move points by the origin", () => {
  assert.deepEqual(
    shift_points_from_origin(
      [10, 7],
      [
        [1, 2],
        [3, 4],
      ],
    ),
    [
      [11, 9],
      [13, 11],
    ],
  );
  assert.deepEqual(add_points([1, 2], [3.5, 4]), [4.5, 6]);
});

void test("edges pick their two corners and unknown edges fall back to TOP", () => {
  assert.deepEqual(select_edge_from_rectangle(RECTANGLE, "TOP"), [
    [3, 5],
    [43, 5],
  ]);
  assert.deepEqual(select_edge_from_rectangle(RECTANGLE, "RIGHT"), [
    [43, 5],
    [43, 25],
  ]);
  assert.deepEqual(select_edge_from_rectangle(RECTANGLE, "BOTTOM"), [
    [43, 25],
    [3, 25],
  ]);
  assert.deepEqual(select_edge_from_rectangle(RECTANGLE, "LEFT"), [
    [3, 25],
    [3, 5],
  ]);
  assert.deepEqual(select_edge_from_rectangle(RECTANGLE, "X"), [
    [3, 5],
    [43, 5],
  ]);
});
