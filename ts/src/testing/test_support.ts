// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Shared helpers for the replay gates: OpenCV.js loading, Mat construction from fixture bytes, and
// the bounded pixel comparison used where OpenCV.js interpolation differs from cv2 by last bits (D14).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { fileURLToPath } from "node:url";

import cvModule from "@techstark/opencv-js";
import { PNG } from "pngjs";

import { bindOpenCv, openCvNumber, type OpenCv } from "../runtime/cv2_shim.js";
import { createJpegGrayDecoder, decodeJpegGray } from "../runtime/jpeg_gray.js";
import { pngGreyFromRgba } from "../runtime/png_gray.js";
import type { JpegGrayModule } from "../../wasm/jpeg_gray/jpeg_gray.mjs";
import { createWebpGrayDecoder, decodeWebpGray, isWebp } from "../runtime/webp_gray.js";
import type { WebpGrayModule } from "../../wasm/webp_gray/webp_gray.mjs";
import { tsRoot } from "./paths.js";

export const MAX_GREY_DELTA = 1;
export const MAX_DIFFERING_FRACTION = 0.0005;

export async function loadOpenCv(): Promise<OpenCv> {
  const loader = cvModule as unknown as (() => Promise<OpenCv>) | OpenCv;
  // OpenCV.js can be a thenable rather than a factory: await it in both cases.
  const instance = await (typeof loader === "function" ? loader() : loader);
  bindOpenCv(instance);
  return instance;
}

export { openCvNumber } from "../runtime/cv2_shim.js";

const fixturesDir = resolve(tsRoot, "fixtures");

// Grayscale PNG fixtures from src/tests/port/image_files.py; pngjs decodes them as RGBA.
export function loadGrayImage(
  cv: OpenCv,
  relativePath: string,
): InstanceType<OpenCv["Mat"]> {
  const png = PNG.sync.read(readFileSync(resolve(fixturesDir, relativePath)));
  const mat = new cv.Mat(png.height, png.width, cv.CV_8UC1);
  for (let index = 0; index < png.width * png.height; index++) {
    mat.data[index] = png.data[index * 4] ?? 0;
  }
  return mat;
}

let jpegGrayModule: Promise<JpegGrayModule> | undefined;
function jpegGray(): Promise<JpegGrayModule> {
  jpegGrayModule ??= createJpegGrayDecoder(
    readFileSync(
      fileURLToPath(new URL("../../wasm/jpeg_gray/jpeg_gray.wasm", import.meta.url)),
    ),
  );
  return jpegGrayModule;
}

export async function loadJpegGray(
  cv: OpenCv,
  absolutePath: string,
): Promise<InstanceType<OpenCv["Mat"]>> {
  return decodeJpegGray(
    cv,
    await jpegGray(),
    readFileSync(absolutePath),
    absolutePath,
    false,
  );
}

let webpGrayModule: Promise<WebpGrayModule> | undefined;
function webpGray(): Promise<WebpGrayModule> {
  webpGrayModule ??= createWebpGrayDecoder(
    readFileSync(
      fileURLToPath(new URL("../../wasm/webp_gray/webp_gray.wasm", import.meta.url)),
    ),
  );
  return webpGrayModule;
}

export async function loadWebpGray(
  cv: OpenCv,
  absolutePath: string,
): Promise<InstanceType<OpenCv["Mat"]>> {
  return decodeWebpGray(cv, await webpGray(), readFileSync(absolutePath), absolutePath);
}

// Dispatch by content, as cv2.imread does: a WebP file may carry a .jpg name (Antibodyy).
export async function loadEncodedGray(
  cv: OpenCv,
  absolutePath: string,
): Promise<InstanceType<OpenCv["Mat"]>> {
  if (isWebp(readFileSync(absolutePath))) {
    return loadWebpGray(cv, absolutePath);
  }
  return loadJpegGray(cv, absolutePath);
}

export function assertNearlyIdentical(
  expected: Buffer,
  actual: Uint8Array | Buffer,
  label: string,
): void {
  assert.equal(actual.length, expected.length, `${label}: size`);
  let differing = 0;
  let largest = 0;
  for (let index = 0; index < expected.length; index += 1) {
    const delta = Math.abs((actual[index] ?? 0) - (expected[index] ?? 0));
    if (delta > 0) {
      differing += 1;
      largest = Math.max(largest, delta);
    }
  }
  assert.ok(largest <= MAX_GREY_DELTA, `${label}: largest grey-level delta ${largest}`);
  assert.ok(
    differing / expected.length <= MAX_DIFFERING_FRACTION,
    `${label}: ${differing} pixels differ`,
  );
}

// Decodes encoded bytes the way cv2.imread does for the folder's config: coloredOutputs false reads
// grey (IMREAD_GRAYSCALE), true reads colour and converts with BGR2GRAY (IMREAD_COLOR, read_image_util).
// PNG grey is truncated fixed-point luma (runtime/png_gray.ts), verified on the sample PNGs.
export async function grayFromEncodedBytes(
  cv: OpenCv,
  bytes: Uint8Array,
  name: string,
  coloredOutputs: boolean,
): Promise<InstanceType<OpenCv["Mat"]>> {
  const buffer = Buffer.from(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (buffer.subarray(0, 4).toString("hex") === "89504e47") {
    const png = PNG.sync.read(buffer);
    if (coloredOutputs) {
      const rgb = new cv.Mat(png.height, png.width, cv.CV_8UC3);
      for (let index = 0; index < png.width * png.height; index++) {
        rgb.data[index * 3] = png.data[index * 4] ?? 0;
        rgb.data[index * 3 + 1] = png.data[index * 4 + 1] ?? 0;
        rgb.data[index * 3 + 2] = png.data[index * 4 + 2] ?? 0;
      }
      const grey = new cv.Mat();
      cv.cvtColor(rgb, grey, openCvNumber(cv.COLOR_RGB2GRAY, "COLOR_RGB2GRAY"));
      rgb.delete();
      return grey;
    }
    const mat = new cv.Mat(png.height, png.width, cv.CV_8UC1);
    mat.data.set(pngGreyFromRgba(png.data, png.width, png.height));
    return mat;
  }
  if (isWebp(buffer)) {
    if (coloredOutputs) {
      throw new Error(`colour WebP read is not ported: ${name}`);
    }
    return decodeWebpGray(cv, await webpGray(), buffer, name);
  }
  return decodeJpegGray(cv, await jpegGray(), buffer, name, coloredOutputs);
}

// The per-folder decoder the sheet run takes (sheet_bridge GrayDecoder), in the folder's colour mode.
export function grayDecoderFor(
  cv: OpenCv,
  coloredOutputs: boolean,
): (bytes: Uint8Array, name: string) => Promise<InstanceType<OpenCv["Mat"]>> {
  return (bytes, name) => grayFromEncodedBytes(cv, bytes, name, coloredOutputs);
}
