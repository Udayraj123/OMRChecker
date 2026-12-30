// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays production scores (fixture: src/tests/port/sheet_scoring_fixture.py): sheets over the
// sample 3-answer-key/using-image-grouping config, plus the Python Results score for angle-1.jpg.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import { expand_fields, parse_mark, sheet_score } from "./sheet_scoring.gen.js";
import { tsRoot } from "../../testing/paths.js";

interface SheetCase {
  op: "sheet";
  questions: string[];
  answers: string[][];
  weights: number[][];
  marked: string[];
  empty: string;
  section_questions: string[][];
  section_marks: number[][];
  result: number;
}
interface MarkCase {
  op: "mark";
  text: string;
  result: number;
}
interface FieldsCase {
  op: "fields";
  input: string[];
  error: boolean;
  result: string[];
}

const fixturePath = resolve(tsRoot, "fixtures/sheet_scoring_cases.jsonl");

function loadCases(): (SheetCase | MarkCase | FieldsCase)[] {
  return readFileSync(fixturePath, "utf8")
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line) as SheetCase | MarkCase | FieldsCase);
}

void test("sheet_score equals production sheet score on every fixture sheet (standard, multiple-correct and weighted)", () => {
  const sheets = loadCases().filter((item): item is SheetCase => item.op === "sheet");
  assert.ok(sheets.length >= 500, `expected 500+ sheets, got ${sheets.length}`);
  assert.ok(
    sheets.some((item) => item.weights.some((weights) => weights.length > 0)),
    "the fixture has weighted sheets",
  );
  for (const item of sheets) {
    const got = sheet_score(
      item.questions,
      item.answers,
      item.weights,
      item.marked,
      item.empty,
      item.section_questions,
      item.section_marks,
    );
    assert.equal(got, item.result, JSON.stringify(item.marked));
  }
});

void test("parse_mark equals production parse_float_or_fraction", () => {
  for (const item of loadCases()) {
    if (item.op !== "mark") {
      continue;
    }
    assert.equal(parse_mark(item.text), item.result, item.text);
  }
});

void test("expand_fields equals production parse_fields, and rejects what it rejects", () => {
  for (const item of loadCases()) {
    if (item.op !== "fields") {
      continue;
    }
    if (item.error) {
      assert.throws(() => expand_fields(item.input));
    } else {
      assert.deepEqual(
        expand_fields(item.input),
        item.result,
        JSON.stringify(item.input),
      );
    }
  }
});
