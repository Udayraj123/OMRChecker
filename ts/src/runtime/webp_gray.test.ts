// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Gate for the WebP gray decoder: the sample file is WebP data under a .jpg name, and its gray
// must equal cv2.imread(path, cv2.IMREAD_GRAYSCALE) pixel for pixel.

import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import { isJpeg } from "./jpeg_gray.js";
import { loadEncodedGray, loadOpenCv, loadWebpGray } from "../testing/test_support.js";
import { createWebpGrayDecoder, decodeWebpGray, isWebp } from "./webp_gray.js";
import { repoRoot, tsRoot } from "../testing/paths.js";

const antibodyy = resolve(repoRoot, "samples/community/Antibodyy/simple_omr_sheet.jpg");

// sha256 of cv2.imread(antibodyy, cv2.IMREAD_GRAYSCALE) as row-major uint8 bytes, 280 x 260
// (OpenCV 5.0.0): `hashlib.sha256(gray.tobytes())`. A changed coefficient or upsampler moves it.
const CV2_GRAY_SHA256 =
  "acc45e2875ff1d613c6dcfa632b42634d6ed82a5387df68a127718511079375b";

void test("the Antibodyy sample is WebP by content, not by file name", () => {
  const bytes = readFileSync(antibodyy);
  assert.ok(isWebp(bytes));
  assert.ok(!isJpeg(bytes));
  // A RIFF container of another form type (AVI) is not WebP.
  const avi = new Uint8Array([
    0x52, 0x49, 0x46, 0x46, 0, 0, 0, 0, 0x41, 0x56, 0x49, 0x20,
  ]);
  assert.ok(!isWebp(avi));
});

void test("WebP gray equals cv2 IMREAD_GRAYSCALE on every pixel", async () => {
  const cv = await loadOpenCv();
  const mat = await loadEncodedGray(cv, antibodyy);
  try {
    assert.equal(mat.rows, 280);
    assert.equal(mat.cols, 260);
    assert.equal(mat.type(), cv.CV_8UC1);
    const digest = createHash("sha256").update(mat.data).digest("hex");
    assert.equal(digest, CV2_GRAY_SHA256);
  } finally {
    mat.delete();
  }
});

void test("the WebP loader and the content dispatch give the same pixels", async () => {
  const cv = await loadOpenCv();
  const direct = await loadWebpGray(cv, antibodyy);
  const dispatched = await loadEncodedGray(cv, antibodyy);
  try {
    assert.deepEqual(Buffer.from(dispatched.data), Buffer.from(direct.data));
  } finally {
    direct.delete();
    dispatched.delete();
  }
});

void test("bytes that are not WebP are rejected with a clear error", async () => {
  const cv = await loadOpenCv();
  const decoder = await createWebpGrayDecoder(
    readFileSync(resolve(tsRoot, "wasm/webp_gray/webp_gray.wasm")),
  );
  const notWebp = new Uint8Array(readFileSync(antibodyy)).subarray(0, 64);
  assert.throws(() => decodeWebpGray(cv, decoder, notWebp, "truncated"), /not a WebP/);
});
