// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays CPython results for the portable image operations (fixture written by
// src/tests/port/image_ops_fixture.py). Integers and corner copies compare exactly; distances
// compare within 1e-9, the same formula evaluated on the same floats.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import {
  EdgeSegment,
  clip_zone_to_bounds,
  gamma_lookup_table,
  nearest_edge,
  pad_range_from_center,
  point_segment_distance,
  resize_target_size,
  split_contour_on_corners,
} from "./image_ops.gen.js";
import { LayoutPoint } from "../algorithm/template/layout/layout_geometry.gen.js";
import { tsRoot } from "../testing/paths.js";

interface Point {
  x: number;
  y: number;
}

interface SplitExpected {
  corners: Point[];
  TOP: Point[];
  RIGHT: Point[];
  BOTTOM: Point[];
  LEFT: Point[];
  nearest: { distance: number; edgeType: string }[];
}

type Case =
  | { family: "gamma"; gamma: number; expected: number[] }
  | {
      family: "clip";
      start: Point;
      end: Point;
      width: number;
      height: number;
      expected: number[][];
    }
  | {
      family: "resize";
      imageHeight: number;
      imageWidth: number;
      targetWidth: number | null;
      targetHeight: number | null;
      expected: number[];
    }
  | {
      family: "pad";
      inputHeight: number;
      inputWidth: number;
      paddingWidth: number;
      paddingHeight: number;
      expected: number[];
    }
  | { family: "distance"; point: Point; start: Point; end: Point; expected: number }
  | {
      family: "nearest";
      point: Point;
      edges: [Point, Point][];
      expected: { distance: number; edgeType: string };
    }
  | {
      family: "split";
      corners: Point[];
      contour: Point[];
      expected: SplitExpected;
    };

const fixturePath = resolve(tsRoot, "fixtures/image_ops_cases.jsonl");

function loadCases(): Case[] {
  return readFileSync(fixturePath, "utf8")
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line) as Case);
}

function layoutPoint(point: Point): LayoutPoint {
  return new LayoutPoint(point.x, point.y);
}

function pointsOf(points: LayoutPoint[]): Point[] {
  return points.map((point) => ({ x: point.x, y: point.y }));
}

void test("gamma lookup tables replay the CPython table level for level", () => {
  let replayed = 0;
  for (const testCase of loadCases()) {
    if (testCase.family === "gamma") {
      assert.deepEqual(gamma_lookup_table(testCase.gamma), testCase.expected);
      replayed += 1;
    }
  }
  assert.equal(replayed, 5);
});

void test("zone clipping, resize sizes and pad ranges replay exactly", () => {
  for (const testCase of loadCases()) {
    if (testCase.family === "clip") {
      const clipped = clip_zone_to_bounds(
        layoutPoint(testCase.start),
        layoutPoint(testCase.end),
        testCase.width,
        testCase.height,
      );
      assert.deepEqual(clipped, testCase.expected);
    } else if (testCase.family === "resize") {
      const size = resize_target_size(
        testCase.imageHeight,
        testCase.imageWidth,
        testCase.targetWidth,
        testCase.targetHeight,
      );
      assert.deepEqual([size.width, size.height], testCase.expected);
    } else if (testCase.family === "pad") {
      const border = pad_range_from_center(
        testCase.inputHeight,
        testCase.inputWidth,
        testCase.paddingWidth,
        testCase.paddingHeight,
      );
      assert.deepEqual(
        [border.top, border.bottom, border.left, border.right],
        testCase.expected,
      );
    }
  }
});

void test("point-to-segment distances replay within 1e-9", () => {
  for (const testCase of loadCases()) {
    if (testCase.family !== "distance") continue;
    const distance = point_segment_distance(
      layoutPoint(testCase.point),
      layoutPoint(testCase.start),
      layoutPoint(testCase.end),
    );
    assert.ok(Math.abs(distance - testCase.expected) <= 1e-9);
  }
});

void test("nearest edges replay the CPython choice and distance", () => {
  for (const testCase of loadCases()) {
    if (testCase.family !== "nearest") continue;
    const edges = testCase.edges.map(
      ([start, end]) => new EdgeSegment(layoutPoint(start), layoutPoint(end)),
    );
    const found = nearest_edge(layoutPoint(testCase.point), edges);
    assert.equal(found.edge_type, testCase.expected.edgeType);
    assert.ok(Math.abs(found.distance - testCase.expected.distance) <= 1e-9);
  }
});

void test("contour split on patch corners replays the CPython partition", () => {
  for (const testCase of loadCases()) {
    if (testCase.family !== "split") continue;
    const split = split_contour_on_corners(
      testCase.corners.map(layoutPoint),
      testCase.contour.map(layoutPoint),
    );
    assert.deepEqual(pointsOf(split.corners), testCase.expected.corners);
    assert.deepEqual(pointsOf(split.top), testCase.expected.TOP);
    assert.deepEqual(pointsOf(split.right), testCase.expected.RIGHT);
    assert.deepEqual(pointsOf(split.bottom), testCase.expected.BOTTOM);
    assert.deepEqual(pointsOf(split.left), testCase.expected.LEFT);
    assert.deepEqual(
      split.nearest_edges.map((found) => found.edge_type),
      testCase.expected.nearest.map((found) => found.edgeType),
    );
  }
});
