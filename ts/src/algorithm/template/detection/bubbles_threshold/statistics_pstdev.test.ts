// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays CPython statistics.pstdev results (src/tests/port/test_statistics_pstdev_fixture.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import { statistics } from "../../../../runtime/py_runtime.js";
import { tsRoot } from "../../../../testing/paths.js";

interface PstdevCase {
  values: number[];
  pstdev: number;
}

const CASES = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/pstdev_cases.json"), "utf8"),
) as PstdevCase[];

void test("pstdev matches CPython bit for bit on every fixture case", () => {
  for (const testCase of CASES) {
    assert.equal(
      statistics.pstdev(testCase.values),
      testCase.pstdev,
      JSON.stringify(testCase.values),
    );
  }
});

void test("pstdev rejects an empty sequence", () => {
  assert.throws(() => statistics.pstdev([]), /requires at least one/);
});
