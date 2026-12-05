// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Browser-side image decoding. JPEG goes through the libjpeg Y-channel wasm decoder and WebP
// through the libwebp wasm decoder: the same grey that cv2.IMREAD_GRAYSCALE reads. Other formats
// are read with the canvas and converted with the BT.601 luma weights.

import type { JpegGrayModule } from "../wasm/jpeg_gray/jpeg_gray.mjs";
import type { WebpGrayModule } from "../wasm/webp_gray/webp_gray.mjs";
import {
  createJpegGrayDecoder,
  decodeJpegGray,
  isJpeg,
} from "../src/runtime/jpeg_gray.js";
import {
  createWebpGrayDecoder,
  decodeWebpGray,
  isWebp,
} from "../src/runtime/webp_gray.js";
import type { Mat, OpenCv } from "../src/runtime/cv2_shim.js";
import { pngGreyFromRgba } from "../src/runtime/png_gray.js";
import jpegGrayWasm from "../wasm/jpeg_gray/jpeg_gray.wasm";
import webpGrayWasm from "../wasm/webp_gray/webp_gray.wasm";

let jpegGrayModule: Promise<JpegGrayModule> | undefined;
function jpegGray(): Promise<JpegGrayModule> {
  jpegGrayModule ??= createJpegGrayDecoder(jpegGrayWasm);
  return jpegGrayModule;
}

let webpGrayModule: Promise<WebpGrayModule> | undefined;
function webpGray(): Promise<WebpGrayModule> {
  webpGrayModule ??= createWebpGrayDecoder(webpGrayWasm);
  return webpGrayModule;
}

// coloredOutputs follows the folder's colored_outputs_enabled (Python read_image_util).
export async function grayMatFromBlob(
  cv: OpenCv,
  blob: Blob,
  coloredOutputs: boolean,
): Promise<Mat> {
  const bytes = new Uint8Array(await blob.arrayBuffer());
  if (isJpeg(bytes)) {
    return decodeJpegGray(
      cv,
      await jpegGray(),
      bytes,
      blob.type || "jpeg",
      coloredOutputs,
    );
  }
  if (isWebp(bytes)) {
    if (coloredOutputs) {
      throw new Error("colour WebP read is not ported");
    }
    return decodeWebpGray(cv, await webpGray(), bytes, blob.type || "webp");
  }
  return grayMatFromCanvas(cv, blob);
}

async function grayMatFromCanvas(cv: OpenCv, blob: Blob): Promise<Mat> {
  const bitmap = await createImageBitmap(blob);
  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (context === null) {
    throw new Error("2D canvas is not available in this browser");
  }
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  const { data } = context.getImageData(0, 0, canvas.width, canvas.height);

  const mat = new cv.Mat(canvas.height, canvas.width, cv.CV_8UC1);
  mat.data.set(
    pngGreyFromRgba(new Uint8Array(data.buffer), canvas.width, canvas.height),
  );
  return mat;
}

export async function grayMatFromUrl(
  cv: OpenCv,
  url: string,
  coloredOutputs: boolean,
): Promise<Mat> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`could not fetch ${url}: HTTP ${response.status}`);
  }
  return grayMatFromBlob(cv, await response.blob(), coloredOutputs);
}
