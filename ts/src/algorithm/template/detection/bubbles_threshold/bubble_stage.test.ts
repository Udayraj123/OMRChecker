// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Unit tests for the bubble stage on synthetic inputs: multi-mark, empty value, and CSV assembly.

import assert from "node:assert/strict";
import { test } from "node:test";

import { decideSheet, type Thresholding } from "./bubble_stage.js";
import { concatenate_custom_columns } from "../../layout/custom_columns.gen.js";

const THRESHOLDING: Thresholding = {
  MIN_GAP_TWO_BUBBLES: 30,
  MIN_JUMP: 25,
  MIN_JUMP_SURPLUS_FOR_GLOBAL_FALLBACK: 5,
  JUMP_DELTA: 30,
  GLOBAL_PAGE_THRESHOLD: 200,
  MIN_JUMP_STD: 15,
  JUMP_DELTA_STD: 5,
  GLOBAL_PAGE_THRESHOLD_STD: 10,
};

void test("a field with two dark bubbles is multi-marked and concatenates both values", () => {
  const result = decideSheet(
    [
      { label: "q1", means: [40, 45, 230, 225], values: ["A", "B", "C", "D"] },
      { label: "q2", means: [230, 228, 40, 232], values: ["A", "B", "C", "D"] },
    ],
    THRESHOLDING,
  );
  const first = result.fields[0];
  const second = result.fields[1];
  assert.ok(first !== undefined && second !== undefined);
  assert.deepEqual(first.attempted, [true, true, false, false]);
  assert.equal(first.is_multi_marked, true);
  assert.equal(first.value, "AB");
  assert.equal(second.is_multi_marked, false);
  assert.equal(second.value, "C");
});

void test("a field with no dark bubble gets the empty value", () => {
  const result = decideSheet(
    [{ label: "q3", means: [230, 229, 231, 228], values: ["A", "B", "C", "D"] }],
    THRESHOLDING,
    "",
  );
  const field = result.fields[0];
  assert.ok(field !== undefined);
  assert.equal(field.value, "");
  assert.equal(field.is_multi_marked, false);
});

void test("custom columns concatenate their parsed keys, in order", () => {
  const values = new Map([
    ["Medium", "E"],
    ["roll1", "5"],
    ["roll2", "0"],
    ["roll3", ""],
    ["q1", "B"],
  ]);
  const columns = new Map(
    Object.entries(
      concatenate_custom_columns(
        Object.fromEntries(values),
        { Roll: ["Medium", "roll1", "roll2", "roll3"] },
        ["q1"],
      ),
    ),
  );
  assert.equal(columns.get("Roll"), "E50");
  assert.equal(columns.get("q1"), "B");
  assert.equal(columns.has("roll1"), false);
});
