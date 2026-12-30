// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays the field-op projection oracle (fixtures/field_op_projections_cases.json).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import { tsRoot } from "../testing/paths.js";
import {
  type FieldDurationHistogram,
  type FieldOpCounts,
  type FieldOpEvent,
  projectFieldOpCounts,
  projectFieldOpDurationHistogram,
} from "./field_op_projections.js";

interface CountsCase {
  events: FieldOpEvent[];
  expected: FieldOpCounts;
  cursor: number;
  expected_at_cursor: FieldOpCounts;
}

interface HistogramCase {
  events: FieldOpEvent[];
  expected: FieldDurationHistogram;
}

interface Fixture {
  counts: CountsCase;
  histogram: HistogramCase;
  bound_edge: HistogramCase;
}

const fixture = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/field_op_projections_cases.json"), "utf8"),
) as Fixture;

void test("projectFieldOpCounts matches the Python oracle", () => {
  assert.deepEqual(
    projectFieldOpCounts(fixture.counts.events),
    fixture.counts.expected,
  );
  assert.deepEqual(
    projectFieldOpCounts(fixture.counts.events, fixture.counts.cursor),
    fixture.counts.expected_at_cursor,
  );
});

void test("projectFieldOpDurationHistogram matches the Python oracle", () => {
  assert.deepEqual(
    projectFieldOpDurationHistogram(fixture.histogram.events),
    fixture.histogram.expected,
  );
});

void test("a duration exactly on a field bucket bound falls into that bucket", () => {
  assert.deepEqual(
    projectFieldOpDurationHistogram(fixture.bound_edge.events),
    fixture.bound_edge.expected,
  );
  assert.equal(fixture.bound_edge.expected.detect.buckets["0.025"], 1);
  assert.equal(fixture.bound_edge.expected.detect.buckets["0.01"], 0);
});
