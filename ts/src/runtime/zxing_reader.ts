// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Barcode and QR reader for the browser port: zxing-wasm in place of pyzbar. Hand-written adapter:
// it only calls the library and converts each result to the generated TextCandidate.
import { prepareZXingModule, readBarcodes } from "zxing-wasm/reader";

import { TextCandidate } from "../algorithm/template/detection/text_candidate.gen.js";

interface Point {
  readonly x: number;
  readonly y: number;
}

// pyzbar reports quality 1 for every successful decode (measured on samples/experimental/6-qrcode).
const DECODED_CONFIDENCE = 1;

function boundingBox(corners: readonly Point[]): number[][] {
  const xs = corners.map((point) => point.x);
  const ys = corners.map((point) => point.y);
  const left = Math.min(...xs);
  const top = Math.min(...ys);
  const right = Math.max(...xs);
  const bottom = Math.max(...ys);
  return [
    [left, top],
    [right, top],
    [right, bottom],
    [left, bottom],
  ];
}

export async function readBarcodeCandidates(
  image: Blob | Uint8Array,
): Promise<TextCandidate[]> {
  const options = { formats: [] };
  const results = await readBarcodes(image, options);
  return results
    .filter((result) => result.isValid)
    .map((result) => {
      const corners = [
        result.position.topLeft,
        result.position.topRight,
        result.position.bottomRight,
        result.position.bottomLeft,
      ];
      return new TextCandidate(
        result.text,
        boundingBox(corners),
        corners.map((point) => [point.x, point.y]),
        DECODED_CONFIDENCE,
      );
    });
}

// zxing-wasm loads its wasm from jsDelivr unless told otherwise. The demo serves the pinned file itself.
export function setZxingWasmUrl(wasmUrl: string): void {
  prepareZXingModule({
    overrides: {
      locateFile: (path: string, prefix: string) =>
        path.endsWith(".wasm") ? wasmUrl : prefix + path,
    },
  });
}
