// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Parity with Python: the generated CropPage option resolver must match the cases the Python
// resolver recorded in fixtures/crop_page_options_cases.json (see the Python port test that checks it).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import {
  closes_morph_kernel,
  resolve_crop_page_options,
} from "./crop_page_options.gen.js";
import { tsRoot } from "../testing/paths.js";

interface Case {
  input: Record<string, unknown>;
  expected: {
    morph_kernel: number[];
    use_colored_canny: boolean;
    should_fail_if_page_not_found: boolean;
    closes_morph_kernel: boolean;
  };
}

const cases = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/crop_page_options_cases.json"), "utf8"),
) as Case[];

for (const { input, expected } of cases) {
  void test(`CropPage options for ${JSON.stringify(input)} match Python`, () => {
    const resolved = resolve_crop_page_options(input);
    assert.deepEqual([...resolved.morph_kernel], expected.morph_kernel);
    assert.equal(resolved.use_colored_canny, expected.use_colored_canny);
    assert.equal(
      resolved.should_fail_if_page_not_found,
      expected.should_fail_if_page_not_found,
    );
    assert.equal(
      closes_morph_kernel(resolved.morph_kernel),
      expected.closes_morph_kernel,
    );
  });
}
