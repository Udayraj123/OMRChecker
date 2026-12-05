// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Why: cv2.imread(IMREAD_GRAYSCALE) on a PNG truncates (no rounding term); the colour read rounds (cvtColor).
// Matches cv2 on every sample PNG (7 palette, 1 RGBA): 0 differing pixels, see png_gray.test.ts.
// Other PNG variants (16-bit, grey, interlaced, colour-managed) are not verified; the warning covers them.

const WEIGHT_RED = 4899;
const WEIGHT_GREEN = 9617;
const WEIGHT_BLUE = 1868;
const SHIFT = 14;

// rgba: interleaved RGBA bytes (alpha is ignored). Returns width*height grey bytes.
export function pngGreyFromRgba(
  rgba: Uint8Array,
  width: number,
  height: number,
): Uint8Array {
  const pixels = width * height;
  const grey = new Uint8Array(pixels);
  for (let index = 0; index < pixels; index++) {
    const offset = index * 4;
    const sum =
      (rgba[offset] ?? 0) * WEIGHT_RED +
      (rgba[offset + 1] ?? 0) * WEIGHT_GREEN +
      (rgba[offset + 2] ?? 0) * WEIGHT_BLUE;
    grey[index] = sum >> SHIFT;
  }
  return grey;
}
