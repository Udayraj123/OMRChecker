// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays CPython results for the generated arc-length destinations (fixture written by
// src/tests/port/contour_arc_fixture.py). Comparison is exact.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import {
  arc_length_destinations,
  destinations_for_contour,
} from "./contour_arc.gen.js";
import { LayoutPoint } from "../algorithm/template/layout/layout_geometry.gen.js";
import { tsRoot } from "../testing/paths.js";

interface Point {
  x: number;
  y: number;
}

interface Case {
  source: Point[];
  start: Point;
  end: Point;
  maxPoints: number;
  expected?: Point[];
  error?: string;
}

const fixturePath = resolve(tsRoot, "fixtures/contour_arc_cases.jsonl");

function loadCases(): Case[] {
  return readFileSync(fixturePath, "utf8")
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line) as Case);
}

function layoutPoint(point: Point): LayoutPoint {
  return new LayoutPoint(point.x, point.y);
}

void test("every recorded arc-length destination replays exactly", () => {
  const cases = loadCases();
  assert.ok(cases.length > 300, "fixture should hold the recorded cases");
  let replayed = 0;
  for (const testCase of cases) {
    if (testCase.error !== undefined) {
      assert.throws(() =>
        arc_length_destinations(
          testCase.source.map(layoutPoint),
          layoutPoint(testCase.start),
          layoutPoint(testCase.end),
          testCase.maxPoints,
        ),
      );
      continue;
    }
    const actual = arc_length_destinations(
      testCase.source.map(layoutPoint),
      layoutPoint(testCase.start),
      layoutPoint(testCase.end),
      testCase.maxPoints,
    ).map((point) => ({ x: point.x, y: point.y }));
    assert.deepStrictEqual(actual, testCase.expected);
    replayed += 1;
  }
  assert.ok(replayed > 300, "most cases are successful replays");
});

// Oracle (Python, same points): three rows spread over the line, and a budget of two refused.
void test("destinations_for_contour spreads each row and refuses a budget below two", () => {
  const source = [
    new LayoutPoint(0, 0),
    new LayoutPoint(10, 0),
    new LayoutPoint(20, 0),
  ];
  const warped = destinations_for_contour(
    source,
    new LayoutPoint(0, 0),
    new LayoutPoint(40, 0),
    3,
  );
  assert.deepEqual(
    warped.map((point) => [point.x, point.y]),
    [
      [0, 0],
      [20, 0],
      [40, 0],
    ],
  );
  assert.throws(
    () =>
      destinations_for_contour(
        source,
        new LayoutPoint(0, 0),
        new LayoutPoint(40, 0),
        1,
      ),
    /max_points=1 < 2/,
  );
});
