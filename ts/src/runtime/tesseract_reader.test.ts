// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import { createOcrReader } from "./tesseract_reader.js";
import { tsRoot } from "../testing/paths.js";

// The zone EasyOCR reads in the Python run of samples/experimental/5-ocr (OCR_BOOKLET_CODE = "M").
const ZONE_PNG = resolve(tsRoot, "fixtures/ocr/ocr_zone_booklet_code.png");
// The English model ships with the repo (no download at run time).
const MODEL_DIR = resolve(tsRoot, "node_modules/@tesseract.js-data/eng/4.0.0_best_int");

void test("tesseract reads the booklet code zone as M, with confidence on the 0-1 scale", async () => {
  const reader = await createOcrReader(MODEL_DIR);
  try {
    // Node reads a Buffer; the browser passes a Blob from the page canvas.
    const candidates = await reader.read(readFileSync(ZONE_PNG));

    assert.deepEqual(
      candidates.map((candidate) => candidate.text),
      ["M"],
    );
    const [candidate] = candidates;
    assert.ok(candidate !== undefined);
    assert.ok(
      candidate.confidence > 0.9 && candidate.confidence <= 1,
      `${candidate.confidence}`,
    );
    assert.equal(candidate.box.length, 4);
  } finally {
    await reader.terminate();
  }
});
