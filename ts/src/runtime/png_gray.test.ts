// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Gate for the PNG grey read: cv2.imread(path, IMREAD_GRAYSCALE) on sample PNGs, pixel for pixel.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import { PNG } from "pngjs";

import { repoRoot } from "../testing/paths.js";
import { pngGreyFromRgba } from "./png_gray.js";

// sha256 of cv2.imread(path, cv2.IMREAD_GRAYSCALE) as row-major uint8 (OpenCV 5.1.0).
const CASES = [
  {
    file: "samples/community/Sandeep-1507/NEET-2021/omr-1.png",
    rows: 1000,
    cols: 662,
    sha256: "6f8988b92420e887fb8ff23ad0f2ac8998e94192fb3a52a5f505114add0c959e",
  },
  {
    file: "samples/experimental/7-auto-rotate/conditional-sets/reference.png",
    rows: 96,
    cols: 54,
    sha256: "0984a7e317e6c61b1fbf74ec3753d7a4eb6cb965277ec262dd76378271a15f69",
  },
  {
    file: "samples/3-answer-key/weighted-answers/images/adrian_omr.png",
    rows: 700,
    cols: 525,
    sha256: "638e5867c302f7b2173bce84e3ab5452bf4e8696de92edad0e61990bcb168a74",
  },
];

for (const sample of CASES) {
  void test(`PNG grey equals cv2 IMREAD_GRAYSCALE: ${sample.file}`, () => {
    const png = PNG.sync.read(readFileSync(resolve(repoRoot, sample.file)));
    assert.equal(png.height, sample.rows);
    assert.equal(png.width, sample.cols);
    const grey = pngGreyFromRgba(png.data, png.width, png.height);
    assert.equal(createHash("sha256").update(grey).digest("hex"), sample.sha256);
  });
}

void test("the truncated grey differs from the rounded colour read on the palette sample", () => {
  // (75, 50, 45): 0.299R + 0.587G + 0.114B = 56.9. cv2's grey read gives 56 (truncation).
  const grey = pngGreyFromRgba(new Uint8Array([75, 50, 45, 255]), 1, 1);
  assert.equal(grey[0], 56);
});
