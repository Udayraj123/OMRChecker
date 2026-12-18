// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays the Python candidate rules (src/tests/port/test_text_candidate_fixture.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import {
  TextCandidate,
  best_candidate,
  filter_candidates,
  sort_candidates,
} from "./text_candidate.gen.js";
import { tsRoot } from "../../../testing/paths.js";

interface CandidateCase {
  items: [string, number][];
  threshold: number;
  filtered: string[];
  sorted: string[];
  best: string | null;
}

const CASES = (
  JSON.parse(
    readFileSync(resolve(tsRoot, "fixtures/text_candidate_cases.json"), "utf8"),
  ) as { cases: CandidateCase[] }
).cases;

function candidate(text: string, confidence: number): TextCandidate {
  return new TextCandidate(
    text,
    [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ],
    [
      [0, 0],
      [1, 0],
      [1, 1],
      [0, 1],
    ],
    confidence,
  );
}

void test("filter, sort and best read match Python on every fixture case", () => {
  for (const testCase of CASES) {
    const candidates = testCase.items.map(([text, score]) => candidate(text, score));
    const filtered = filter_candidates(candidates, testCase.threshold);
    assert.deepEqual(
      filtered.map((item) => item.text),
      testCase.filtered,
      JSON.stringify(testCase),
    );
    assert.deepEqual(
      sort_candidates(filtered).map((item) => item.text),
      testCase.sorted,
      JSON.stringify(testCase),
    );
    assert.equal(
      best_candidate(candidates, testCase.threshold)?.text ?? null,
      testCase.best,
      JSON.stringify(testCase),
    );
  }
});
