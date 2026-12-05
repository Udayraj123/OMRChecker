// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays the colour oracle (fixtures/bgr_colour_cases.json, written by
// src/tests/port/bgr_colour_fixture.py) through bgrOfColour.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import { bgrOfColour } from "./colour_bgr.js";
import { tsRoot } from "../testing/paths.js";

type ColourCase =
  { colour: string; bgr: [number, number, number] } | { colour: string; error: string };

interface Fixture {
  cases: ColourCase[];
}

const fixture: Fixture = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/bgr_colour_cases.json"), "utf8"),
) as Fixture;

void test("every recorded colour converts to the BGR that Python's convert_to_bgr gives", () => {
  const valid = fixture.cases.filter((item) => "bgr" in item);
  assert.ok(valid.length > 1000, "the oracle has the named colours");
  for (const item of valid) {
    if (!("bgr" in item)) {
      continue;
    }
    assert.deepEqual(bgrOfColour(item.colour), item.bgr, item.colour);
  }
});

void test("an unknown colour or a bad hex code is refused, as Python raises ValueError", () => {
  const refused = fixture.cases.filter((item) => "error" in item);
  assert.equal(refused.length, 2);
  for (const item of refused) {
    assert.throws(() => bgrOfColour(item.colour), Error, item.colour);
  }
});
