// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays the former regex sort results (fixture written by src/tests/port/output_columns_fixture.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import {
  missing_output_columns,
  split_label_key,
  sorted_output_columns,
} from "./output_columns.gen.js";
import { tsRoot } from "../../../testing/paths.js";

type OutputColumnsCase =
  | { op: "split"; input: string; prefix?: string; number?: number; error?: boolean }
  | {
      op: "sort";
      columns: string[];
      sort_type: string;
      sort_order: string;
      result: string[];
    }
  | {
      op: "missing";
      output: string[];
      custom: string[];
      parsed: string[];
      result: string[];
    };

const fixturePath = resolve(tsRoot, "fixtures/output_columns_cases.jsonl");

function loadCases(): OutputColumnsCase[] {
  return readFileSync(fixturePath, "utf8")
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line) as OutputColumnsCase);
}

void test("every recorded label key and column order matches the former regex sort", () => {
  const cases = loadCases();
  assert.ok(cases.length > 5000, "fixture should hold the recorded cases");
  for (const testCase of cases) {
    if (testCase.op === "split") {
      if (testCase.error === true) {
        assert.throws(() => split_label_key(testCase.input), /no label text/);
        continue;
      }
      const key = split_label_key(testCase.input);
      assert.deepEqual(
        { prefix: key.prefix, number: key.number },
        { prefix: testCase.prefix, number: testCase.number },
        `label ${JSON.stringify(testCase.input)}`,
      );
    } else if (testCase.op === "sort") {
      assert.deepEqual(
        sorted_output_columns(
          testCase.columns,
          testCase.sort_type,
          testCase.sort_order,
        ),
        testCase.result,
        `sort ${testCase.sort_type} ${testCase.sort_order} ${JSON.stringify(testCase.columns)}`,
      );
    } else {
      assert.deepEqual(
        missing_output_columns(testCase.output, testCase.custom, testCase.parsed),
        testCase.result,
      );
    }
  }
});

void test("alphanumeric order puts numbers in value order and text before digits", () => {
  assert.deepEqual(
    sorted_output_columns(["q10", "q9", "Roll", "q1"], "ALPHANUMERIC", "ASC"),
    ["Roll", "q1", "q9", "q10"],
  );
  assert.deepEqual(sorted_output_columns(["q1", "q10", "q9"], "ALPHANUMERIC", "DESC"), [
    "q10",
    "q9",
    "q1",
  ]);
});
