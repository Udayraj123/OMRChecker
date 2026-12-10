// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays production AnswerMatcher deltas (fixture: src/tests/port/question_scoring_fixture.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import {
  question_delta,
  question_verdict,
  sheet_total,
  weighted_question_delta,
} from "./question_scoring.gen.js";
import { tsRoot } from "../../testing/paths.js";

type ScoringCase =
  | {
      op: "delta";
      allowed: string[];
      marked: string;
      empty: string;
      correct: number;
      incorrect: number;
      unmarked: number;
      verdict: string;
      result: number;
    }
  | {
      op: "weighted";
      allowed: string[];
      weights: number[];
      marked: string;
      empty: string;
      incorrect: number;
      unmarked: number;
      result: number;
    }
  | { op: "total"; deltas: number[]; result: number };

const fixturePath = resolve(tsRoot, "fixtures/question_scoring_cases.jsonl");

function loadCases(): ScoringCase[] {
  return readFileSync(fixturePath, "utf8")
    .split("\n")
    .filter((line) => line.trim() !== "")
    .map((line) => JSON.parse(line) as ScoringCase);
}

void test("question_delta equals production AnswerMatcher delta on every fixture case", () => {
  const deltaCases = loadCases().filter(
    (item): item is Extract<ScoringCase, { op: "delta" }> => item.op === "delta",
  );
  assert.ok(
    deltaCases.length >= 500,
    `expected many delta cases, got ${deltaCases.length}`,
  );
  for (const item of deltaCases) {
    const got = question_delta(
      item.allowed,
      item.marked,
      item.empty,
      item.correct,
      item.incorrect,
      item.unmarked,
    );
    assert.equal(got, item.result, JSON.stringify(item));
  }
});

void test("question_verdict equals production AnswerMatcher verdict on every fixture case", () => {
  for (const item of loadCases()) {
    if (item.op !== "delta") {
      continue;
    }
    assert.equal(
      question_verdict(item.allowed, item.marked, item.empty),
      item.verdict,
      JSON.stringify(item),
    );
  }
});

void test("weighted_question_delta equals production AnswerMatcher delta on every fixture case", () => {
  const weightedCases = loadCases().filter(
    (item): item is Extract<ScoringCase, { op: "weighted" }> => item.op === "weighted",
  );
  assert.ok(
    weightedCases.length >= 300,
    `expected many weighted cases, got ${weightedCases.length}`,
  );
  for (const item of weightedCases) {
    const got = weighted_question_delta(
      item.allowed,
      item.weights,
      item.marked,
      item.empty,
      item.incorrect,
      item.unmarked,
    );
    assert.equal(got, item.result, JSON.stringify(item));
  }
});

void test("sheet_total sums deltas in order, as production does", () => {
  for (const item of loadCases()) {
    if (item.op !== "total") {
      continue;
    }
    assert.equal(sheet_total(item.deltas), item.result, JSON.stringify(item));
  }
});

void test("question_delta: unmarked, match and mismatch use the three marks", () => {
  assert.equal(question_delta(["C"], "", "", 4, -1, 0), 0);
  assert.equal(question_delta(["C"], "C", "", 4, -1, 0), 4);
  assert.equal(question_delta(["C"], "B", "", 4, -1, 0), -1);
  assert.equal(question_delta(["1", "01"], "01", "", 3, -1, 0), 3);
});
