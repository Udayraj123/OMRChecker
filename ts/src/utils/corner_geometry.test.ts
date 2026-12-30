// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays CPython results for the generated corner geometry (fixture written by
// src/tests/port/corner_geometry_fixture.py). Comparison is exact: Object.is.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import {
  cosine_angle,
  is_rectangle,
  order_corner_indices,
} from "./corner_geometry.gen.js";
import {
  CornerQuad,
  LayoutPoint,
} from "../algorithm/template/layout/layout_geometry.gen.js";
import { tsRoot } from "../testing/paths.js";

interface Point {
  x: number;
  y: number;
}

type Case =
  | { op: "cosine_angle"; p1: Point; p2: Point; p0: Point; expected: number }
  | { op: "is_rectangle"; corners: [Point, Point, Point, Point]; expected: boolean }
  | { op: "order_corner_indices"; points: Point[]; expected: number[] };

function layoutPoint(point: Point): LayoutPoint {
  return new LayoutPoint(point.x, point.y);
}

const fixturePath = resolve(tsRoot, "fixtures/corner_geometry_cases.jsonl");

function loadCases(): Case[] {
  return readFileSync(fixturePath, "utf8")
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line) as Case);
}

function replay(testCase: Case): unknown {
  switch (testCase.op) {
    case "cosine_angle":
      return cosine_angle(
        layoutPoint(testCase.p1),
        layoutPoint(testCase.p2),
        layoutPoint(testCase.p0),
      );
    case "is_rectangle": {
      const [first, second, third, fourth] = testCase.corners.map(layoutPoint);
      if (
        first === undefined ||
        second === undefined ||
        third === undefined ||
        fourth === undefined
      ) {
        throw new Error("is_rectangle fixture needs four corners");
      }
      return is_rectangle(new CornerQuad(first, second, third, fourth));
    }
    case "order_corner_indices": {
      const found = order_corner_indices(testCase.points.map(layoutPoint));
      return [found.top_left, found.top_right, found.bottom_right, found.bottom_left];
    }
  }
}

void test("every recorded corner geometry call replays exactly", () => {
  const cases = loadCases();
  assert.ok(cases.length > 1000, "fixture should hold the recorded cases");
  for (const testCase of cases) {
    const actual = replay(testCase);
    assert.ok(
      Object.is(actual, testCase.expected) ||
        JSON.stringify(actual) === JSON.stringify(testCase.expected),
      `${testCase.op} mismatch: expected ${JSON.stringify(testCase.expected)}, got ${JSON.stringify(actual)}`,
    );
  }
});
