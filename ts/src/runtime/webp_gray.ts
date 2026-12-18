// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Why: cv2.imread decodes WebP with libwebp and converts to gray with OpenCV's BGR2GRAY. The TS
// gray reader had no WebP decoder, so a WebP file under a .jpg name (Antibodyy) could not load.
// The WASM build (libwebp 1.5.0, wasm/webp_gray) reproduces that conversion exactly.

import createWebpGray, {
  type WebpGrayModule,
} from "../../wasm/webp_gray/webp_gray.mjs";
import type { Mat, OpenCv } from "./cv2_shim.js";

export async function createWebpGrayDecoder(
  wasmBinary: Uint8Array,
): Promise<WebpGrayModule> {
  // The Emscripten build ignores wasmBinary, so the bytes go through instantiateWasm.
  return createWebpGray({
    instantiateWasm(imports, receive) {
      const instantiated = WebAssembly.instantiate(wasmBinary as BufferSource, imports);
      void instantiated.then((source) => {
        receive(source.instance, source.module);
      });
      return {};
    },
  });
}

export function decodeWebpGray(
  cv: OpenCv,
  module: WebpGrayModule,
  bytes: Uint8Array,
  label: string,
): Mat {
  const source = module._malloc(bytes.length);
  const widthPointer = module._malloc(4);
  const heightPointer = module._malloc(4);
  module.HEAPU8.set(bytes, source);
  const pixels = module._decode_gray(source, bytes.length, widthPointer, heightPointer);
  try {
    if (pixels === 0) {
      throw new Error(`not a WebP: ${label}`);
    }
    const view = new DataView(module.HEAPU8.buffer);
    const width = view.getInt32(widthPointer, true);
    const height = view.getInt32(heightPointer, true);
    const mat = new cv.Mat(height, width, cv.CV_8UC1);
    mat.data.set(module.HEAPU8.subarray(pixels, pixels + width * height));
    return mat;
  } finally {
    module._free(source);
    module._free(widthPointer);
    module._free(heightPointer);
    if (pixels !== 0) {
      module._free(pixels);
    }
  }
}

// RIFF container with a WEBP form type, as cv2 detects it by content rather than file name.
export function isWebp(bytes: Uint8Array): boolean {
  return (
    bytes.length >= 12 &&
    String.fromCharCode(...bytes.subarray(0, 4)) === "RIFF" &&
    String.fromCharCode(...bytes.subarray(8, 12)) === "WEBP"
  );
}
