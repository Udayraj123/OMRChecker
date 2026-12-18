// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays the Python auto contrast parameters (src/tests/port/test_contrast_stretch_fixture.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import { auto_contrast_stretch } from "./contrast_stretch.gen.js";
import { tsRoot } from "../testing/paths.js";

interface ContrastCase {
  histogram: number[];
  clip: number;
  alpha: number;
  beta: number;
  isIdentity: boolean;
}

const CASES = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/contrast_stretch_cases.json"), "utf8"),
) as ContrastCase[];

void test("auto contrast parameters match Python on every fixture case", () => {
  for (const testCase of CASES) {
    const stretch = auto_contrast_stretch(testCase.histogram, testCase.clip);
    assert.equal(stretch.is_identity, testCase.isIdentity);
    assert.equal(stretch.alpha, testCase.alpha);
    assert.equal(stretch.beta, testCase.beta);
  }
});
