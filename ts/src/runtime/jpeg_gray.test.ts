// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Gate for the JPEG decode modes: the colour read (IMREAD_COLOR then BGR2GRAY, colored_outputs_enabled)
// and the grey read (IMREAD_GRAYSCALE). Each must equal cv2 pixel for pixel on a sample JPEG.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

import { test } from "node:test";

import { repoRoot } from "../testing/paths.js";
import { loadOpenCv } from "../testing/test_support.js";
import { createJpegGrayDecoder, decodeJpegGray } from "./jpeg_gray.js";

const conditionalSet = resolve(
  repoRoot,
  "samples/3-answer-key/conditional-sets/set-1.jpg",
);

// sha256 of cv2.imread(path, IMREAD_COLOR) converted with cvtColor(BGR2GRAY), and of
// cv2.imread(path, IMREAD_GRAYSCALE), both row-major uint8, 1500 rows x 1125 columns (OpenCV 5.1.0, bundled libjpeg-turbo 3.1.2).
// The two differ on 5,306 pixels, so each test fails if the wrong mode is decoded.
const CV2_COLOUR_GREY_SHA256 =
  "33d21c5d6869fb6773343921ce71fc9b93f13d2dc295dd29bb5436f6ef053303";
const CV2_GREYSCALE_SHA256 =
  "0ab46aeb69f6b21def2b9c1884c562370ee00853051f4fd25cb7ccf982732d25";

async function decoder() {
  return createJpegGrayDecoder(
    readFileSync(
      fileURLToPath(new URL("../../wasm/jpeg_gray/jpeg_gray.wasm", import.meta.url)),
    ),
  );
}

void test("colour JPEG read equals cv2 IMREAD_COLOR then BGR2GRAY on every pixel", async () => {
  const cv = await loadOpenCv();
  const mat = decodeJpegGray(
    cv,
    await decoder(),
    readFileSync(conditionalSet),
    "set-1.jpg",
    true,
  );
  try {
    assert.equal(mat.rows, 1500);
    assert.equal(mat.cols, 1125);
    assert.equal(
      createHash("sha256").update(Buffer.from(mat.data)).digest("hex"),
      CV2_COLOUR_GREY_SHA256,
    );
  } finally {
    mat.delete();
  }
});

void test("grey JPEG read equals cv2 IMREAD_GRAYSCALE on every pixel", async () => {
  const cv = await loadOpenCv();
  const mat = decodeJpegGray(
    cv,
    await decoder(),
    readFileSync(conditionalSet),
    "set-1.jpg",
    false,
  );
  try {
    assert.equal(
      createHash("sha256").update(Buffer.from(mat.data)).digest("hex"),
      CV2_GREYSCALE_SHA256,
    );
  } finally {
    mat.delete();
  }
});

void test("a colour read of bytes that are not a JPEG is refused", async () => {
  const cv = await loadOpenCv();
  const module = await decoder();
  assert.throws(
    () => decodeJpegGray(cv, module, new Uint8Array([1, 2, 3]), "notes.txt", true),
    /not a JPEG: notes.txt/,
  );
});
