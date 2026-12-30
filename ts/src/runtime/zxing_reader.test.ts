// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import assert from "node:assert/strict";
import { test } from "node:test";

import { writeBarcode } from "zxing-wasm";

import { readBarcodeCandidates } from "./zxing_reader.js";

// The text the Python run reads from samples/experimental/6-qrcode (pyzbar, quality 1).
const PAPER_CODE = "this will contain papercode";

void test("zxing reads the QR text with confidence 1, like pyzbar on the sample sheets", async () => {
  const encoded = await writeBarcode(PAPER_CODE, { format: "QRCode", scale: 4 });
  assert.ok(encoded.image instanceof Blob);

  const candidates = await readBarcodeCandidates(encoded.image);

  assert.equal(candidates.length, 1);
  const [candidate] = candidates;
  assert.ok(candidate !== undefined);
  assert.equal(candidate.text, PAPER_CODE);
  assert.equal(candidate.confidence, 1);
  assert.equal(candidate.box.length, 4);
  assert.equal(candidate.polygon.length, 4);
});
