// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import assert from "node:assert/strict";
import { test } from "node:test";

import { PNG } from "pngjs";

import { encodeGrayPng } from "./png_encode.js";

function greyPixels(width: number, height: number): Uint8Array {
  const grey = new Uint8Array(width * height);
  for (let index = 0; index < grey.length; index++) {
    grey[index] = (index * 37 + (index >> 8)) & 0xff;
  }
  return grey;
}

for (const [width, height] of [
  [3, 2],
  [380, 345],
  [400, 300],
] as const) {
  void test(`a ${width}x${height} grey PNG decodes to the same pixels (pngjs)`, () => {
    const grey = greyPixels(width, height);
    const decoded = PNG.sync.read(Buffer.from(encodeGrayPng(width, height, grey)));
    assert.equal(decoded.width, width);
    assert.equal(decoded.height, height);
    for (let index = 0; index < grey.length; index++) {
      assert.equal(decoded.data[index * 4], grey[index], `pixel ${index}`);
      assert.equal(decoded.data[index * 4 + 3], 255);
    }
  });
}

void test("a size that does not match the buffer is refused", () => {
  assert.throws(() => encodeGrayPng(2, 2, new Uint8Array(3)), /grey buffer/);
});
