// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays CPython reference results (fixtures/runtime_cases.jsonl) through py_runtime.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import {
  contains,
  float,
  float_repr,
  repr,
  str,
  floorDiv,
  fsum,
  max,
  min,
  pow,
  range,
  round,
  slice,
  sorted,
  statistics,
  sum,
  zip,
} from "./py_runtime.js";
import { tsRoot } from "../testing/paths.js";

interface Item {
  id: number;
  k: number;
}

interface RuntimeCase {
  op: string;
  value?: number;
  values?: number[];
  dividend?: number;
  divisor?: number;
  start?: number | null;
  stop?: number | null;
  items?: unknown[];
  first?: unknown[];
  second?: unknown[];
  a?: number;
  b?: number;
  expected: unknown;
}

const fixturePath = resolve(tsRoot, "fixtures/runtime_cases.jsonl");

function loadCases(): RuntimeCase[] {
  return readFileSync(fixturePath, "utf8")
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line) as RuntimeCase);
}

// Python slice bounds: null means omitted, which the runtime takes as undefined.
function bound(value: number | null | undefined): number | undefined {
  return value ?? undefined;
}

function evaluate(testCase: RuntimeCase): unknown {
  switch (testCase.op) {
    case "fsum":
      return fsum(testCase.values ?? []);
    case "sum":
      return sum(testCase.values ?? []);
    case "fmean":
      return statistics.fmean(testCase.values ?? []);
    case "floorDiv":
      return floorDiv(need(testCase.dividend), need(testCase.divisor));
    case "range":
      return range(need(testCase.start), need(testCase.stop));
    case "range1":
      return range(need(testCase.stop));
    case "slice":
      return slice(
        testCase.items as number[],
        bound(testCase.start),
        bound(testCase.stop),
      );
    case "max":
      return max(need(testCase.values));
    case "min":
      return min(need(testCase.values));
    case "round":
      return round(need(testCase.value));
    case "max2":
      return max(need(testCase.a), need(testCase.b));
    case "max_key":
      return max<Item>(testCase.items as Item[], { key: (item) => item.k }).id;
    case "min_key":
      return min<Item>(testCase.items as Item[], { key: (item) => item.k }).id;
    case "sorted_key":
      return sorted(testCase.items as Item[], { key: (item) => item.k }).map(
        (item) => item.id,
      );
    case "zip":
      return zip(need(testCase.first), need(testCase.second)).map((pair) => [...pair]);
    default:
      throw new Error(`unknown op ${testCase.op}`);
  }
}

// Exact comparison: Object.is distinguishes -0 from 0, which JSON.stringify does not.
function sameValue(actual: unknown, expected: unknown): boolean {
  if (Array.isArray(actual) && Array.isArray(expected)) {
    return (
      actual.length === expected.length &&
      actual.every((item, index) => sameValue(item, expected[index]))
    );
  }
  return Object.is(actual, expected);
}

function need<T>(value: T | null | undefined): T {
  if (value === undefined || value === null) {
    throw new Error("runtime fixture case is missing a required field");
  }
  return value;
}

void test("py_runtime matches CPython for every fixture case", () => {
  const cases = loadCases();
  assert.ok(cases.length > 0, "fixture has no cases");
  const mismatches: string[] = [];
  for (const testCase of cases) {
    const actual = evaluate(testCase);
    if (!sameValue(actual, testCase.expected)) {
      mismatches.push(`${JSON.stringify(testCase)} -> ts=${JSON.stringify(actual)}`);
    }
  }
  assert.deepEqual(mismatches.slice(0, 20), [], `${mismatches.length} mismatches`);
});

void test("sum of floats is compensated like CPython 3.12+ (ten 0.1s give 1.0)", () => {
  assert.equal(sum(Array.from({ length: 10 }, () => 0.1)), 1);
  assert.equal(sum([1e16, 1, -1e16]), 1);
  assert.equal(sum([]), 0);
});

void test("string slices stay strings and clamp like Python", () => {
  assert.equal(slice("abc", 1, 2), "b");
  assert.equal(slice("abc", 3, 4), "");
  assert.equal(slice("abc", 1, 1), "");
});

void test("contains follows Python's `item in items` for lists and strings", () => {
  assert.equal(contains("q1", ["q1", "q2"]), true);
  assert.equal(contains("q3", ["q1", "q2"]), false);
  assert.equal(contains("q", "q1"), true);
  assert.equal(contains("z", "q1"), false);
});

// CPython: sorted(["b1", "a1", "a2", "B1"], key=lambda s: s[0], reverse=True)
void test("sorted with reverse keeps equal keys in input order, as CPython does", () => {
  const items = ["b1", "a1", "a2", "B1"];
  assert.deepEqual(sorted(items, { key: (item) => item.slice(0, 1), reverse: true }), [
    "b1",
    "a1",
    "a2",
    "B1",
  ]);
  assert.deepEqual(sorted([3, 1, 2], { reverse: true }), [3, 2, 1]);
});

void test("float parses decimal strings like Python and rejects anything else", () => {
  assert.equal(float("2"), 2);
  assert.equal(float(" -0.5 "), -0.5);
  assert.equal(float("1e3"), 1000);
  assert.equal(float(4), 4);
  assert.throws(() => float(""), /ValueError/);
  assert.throws(() => float("0x10"), /ValueError/);
  assert.throws(() => float("inf"), /ValueError/);
});

void test("float_repr matches Python repr(float) for scores", () => {
  assert.equal(float_repr(-4), "-4.0");
  assert.equal(float_repr(2.5), "2.5");
  assert.equal(float_repr(0.6666666666666685), "0.6666666666666685");
  assert.equal(float_repr(0), "0.0");
  assert.equal(float_repr(1e16), "1e+16");
  assert.equal(float_repr(0.1 + 0.2 - 0.3), "5.551115123125783e-17");
  assert.equal(float_repr(1.5e-5), "1.5e-05");
});

void test("round(x, digits) matches CPython, including exact ties going to the even digit", () => {
  // CPython 3.14 values: round(0.125, 2) == 0.12 (tie, even), round(0.375, 2) == 0.38 (tie, even).
  assert.equal(round(0.125, 2), 0.12);
  assert.equal(round(0.375, 2), 0.38);
  assert.equal(round(-0.125, 2), -0.12);
  assert.equal(round(-0.375, 2), -0.38);
  // 2.675 and 1.005 are binary values just below the tie, so they round down.
  assert.equal(round(2.675, 2), 2.67);
  assert.equal(round(1.005, 2), 1);
  assert.equal(round(-0.6666666666666666, 2), -0.67);
  assert.equal(round(0.6666666666666685, 2), 0.67);
  // round(-0.001, 2) is -0.0 in Python, which repr shows as "-0.0".
  assert.equal(float_repr(round(-0.001, 2)), "-0.0");
  assert.equal(float_repr(round(2, 2)), "2.0");
});

void test("str of a float is Python repr for the port's float values", () => {
  assert.equal(str(2), "2.0");
  assert.equal(str(-0.67), "-0.67");
  assert.equal(str("abc"), "abc");
});

void test("pow matches Python float ** float for gamma levels", () => {
  // Python: int(((level / 255.0) ** (1 / 2.2)) * 255) for level 1, 128 and 254.
  const inverse = 1 / 2.2;
  assert.equal(Math.trunc(pow(1 / 255, inverse) * 255), 20);
  assert.equal(Math.trunc(pow(128 / 255, inverse) * 255), 186);
  assert.equal(Math.trunc(pow(254 / 255, inverse) * 255), 254);
});

// Expected values are CPython's repr(str), checked with Python 3.14.
void test("repr of a string follows CPython quoting and escapes", () => {
  const cases: [string, string][] = [
    ["plain", "'plain'"],
    ["it's", '"it\'s"'],
    ['say "hi"', `'say "hi"'`],
    ["both ' and \"", `'both \\' and "'`],
    ["a\\b", "'a\\\\b'"],
    ["tab\tnl\n", "'tab\\tnl\\n'"],
    ["é", "'é'"],
    ["\u0001", "'\\x01'"],
    ["\u200b", "'\\u200b'"],
    ["\u007f", "'\\x7f'"],
  ];
  for (const [input, expected] of cases) {
    assert.equal(repr(input), expected, JSON.stringify(input));
  }
});

void test("repr of a float is float_repr", () => {
  assert.equal(repr(3), "3.0");
  assert.equal(repr(1.5), "1.5");
});
