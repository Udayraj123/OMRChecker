// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Why: the grey PNG rule (png_gray.ts) is verified on the 8 sample PNGs only. Other PNG variants (16-bit,
// grey, interlaced, colour-managed) may differ from cv2, so the run says so instead of hiding it.
const PNG_SIGNATURE = [0x89, 0x50, 0x4e, 0x47];

export function greyPngWarning(
  bytes: Uint8Array,
  coloredOutputs: boolean,
): string | null {
  const isPng = PNG_SIGNATURE.every((byte, index) => bytes[index] === byte);
  if (!isPng || coloredOutputs) {
    return null;
  }
  return "grey PNG read is verified only on the sample PNGs (palette and RGBA); other PNG variants may differ from cv2, so bubble results may differ from Python";
}
