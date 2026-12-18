// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Why: cv2.imread decodes JPEG with libjpeg-turbo. The grey read (IMREAD_GRAYSCALE) is libjpeg's Y
// channel; the colour read (IMREAD_COLOR, config colored_outputs_enabled) is libjpeg's RGB output
// converted with OpenCV's cvtColor, as read_image_util does. The WASM decode costs about 2-9 ms per sheet.

import createJpegGray, {
  type JpegGrayModule,
} from "../../wasm/jpeg_gray/jpeg_gray.mjs";
import { openCvNumber, type Mat, type OpenCv } from "./cv2_shim.js";

export async function createJpegGrayDecoder(
  wasmBinary: Uint8Array,
): Promise<JpegGrayModule> {
  // The Emscripten build ignores wasmBinary, so the bytes go through instantiateWasm.
  return createJpegGray({
    instantiateWasm(imports, receive) {
      const instantiated = WebAssembly.instantiate(wasmBinary as BufferSource, imports);
      void instantiated.then((source) => {
        receive(source.instance, source.module);
      });
      return {};
    },
  });
}

// Python: read_image_util. coloredOutputs false is IMREAD_GRAYSCALE; true is IMREAD_COLOR then BGR2GRAY.
export function decodeJpegGray(
  cv: OpenCv,
  module: JpegGrayModule,
  bytes: Uint8Array,
  label: string,
  coloredOutputs: boolean,
): Mat {
  const source = module._malloc(bytes.length);
  const widthPointer = module._malloc(4);
  const heightPointer = module._malloc(4);
  module.HEAPU8.set(bytes, source);
  const pixels = coloredOutputs
    ? module._decode_rgb(source, bytes.length, widthPointer, heightPointer)
    : module._decode_gray(source, bytes.length, widthPointer, heightPointer);
  try {
    if (pixels === 0) {
      throw new Error(`not a JPEG: ${label}`);
    }
    const view = new DataView(module.HEAPU8.buffer);
    const width = view.getInt32(widthPointer, true);
    const height = view.getInt32(heightPointer, true);
    if (!coloredOutputs) {
      const grey = new cv.Mat(height, width, cv.CV_8UC1);
      grey.data.set(module.HEAPU8.subarray(pixels, pixels + width * height));
      return grey;
    }
    const rgb = new cv.Mat(height, width, cv.CV_8UC3);
    rgb.data.set(module.HEAPU8.subarray(pixels, pixels + width * height * 3));
    const grey = new cv.Mat();
    cv.cvtColor(rgb, grey, openCvNumber(cv.COLOR_RGB2GRAY, "COLOR_RGB2GRAY"));
    rgb.delete();
    return grey;
  } finally {
    module._free(source);
    module._free(widthPointer);
    module._free(heightPointer);
    if (pixels !== 0) {
      module._free(pixels);
    }
  }
}

export function isJpeg(bytes: Uint8Array): boolean {
  return bytes[0] === 0xff && bytes[1] === 0xd8;
}
