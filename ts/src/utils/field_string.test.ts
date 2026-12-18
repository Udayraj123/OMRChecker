// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays the former regex results (fixture written by src/tests/port/field_string_fixture.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import { expand_field_range, split_field_range } from "./field_string.gen.js";
import { tsRoot } from "../testing/paths.js";

interface FieldStringCase {
  input: string;
  status: string;
  prefix: string;
  start: number;
  end: number;
  labels: string[] | null;
}

const fixturePath = resolve(tsRoot, "fixtures/field_string_cases.jsonl");

function loadCases(): FieldStringCase[] {
  return readFileSync(fixturePath, "utf8")
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line) as FieldStringCase);
}

void test("every recorded field range parses exactly like the former regex", () => {
  const cases = loadCases();
  assert.ok(cases.length > 3000, "fixture should hold the recorded cases");
  for (const testCase of cases) {
    const parsed = split_field_range(testCase.input);
    assert.deepEqual(
      {
        status: parsed.status,
        prefix: parsed.prefix,
        start: parsed.start,
        end: parsed.end,
      },
      {
        status: testCase.status,
        prefix: testCase.prefix,
        start: testCase.start,
        end: testCase.end,
      },
      `input ${JSON.stringify(testCase.input)}`,
    );
  }
  for (const testCase of cases) {
    if (testCase.labels === null) {
      continue;
    }
    const labels = expand_field_range(split_field_range(testCase.input));
    assert.deepEqual(
      labels,
      testCase.labels,
      `labels for ${JSON.stringify(testCase.input)}`,
    );
  }
});
