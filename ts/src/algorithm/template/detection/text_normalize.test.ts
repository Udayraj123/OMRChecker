// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays the Python text normaliser (src/tests/port/test_text_normalize_fixture.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import { is_python_space, normalize_text } from "./text_normalize.gen.js";
import { ord } from "../../../runtime/py_runtime.js";
import { tsRoot } from "../../../testing/paths.js";

interface NormalizeCase {
  text: string;
  clear: boolean;
  maxLength: number | null;
  charset: string | null;
  expected: string;
}

interface TextNormalizeFixture {
  spaceRanges: [number, number][];
  cases: NormalizeCase[];
}

const FIXTURE = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/text_normalize_cases.json"), "utf8"),
) as TextNormalizeFixture;

const MAX_CODE_POINT = 0x110000;

void test("whitespace set equals CPython str.isspace() on every code point", () => {
  const expected = new Set<number>();
  for (const [start, end] of FIXTURE.spaceRanges) {
    for (let code = start; code <= end; code += 1) {
      expected.add(code);
    }
  }
  for (let code = 0; code < MAX_CODE_POINT; code += 1) {
    const char = String.fromCodePoint(code);
    assert.equal(is_python_space(char), expected.has(code), `code point ${code}`);
  }
});

void test("normalize_text matches Python on every fixture case", () => {
  for (const testCase of FIXTURE.cases) {
    const actual = normalize_text(
      testCase.text,
      testCase.clear,
      testCase.maxLength,
      testCase.charset,
    );
    assert.equal(actual, testCase.expected, JSON.stringify(testCase));
  }
});

void test("ord returns the code point of one character", () => {
  assert.equal(ord("A"), 65);
  assert.equal(ord("\u00e9"), 233);
  assert.equal(ord("\u{1f600}"), 0x1f600);
  assert.throws(() => ord(""), TypeError);
});
