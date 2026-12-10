// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// OpenCV.js for the browser: the same loader as the test harness, without Node-only helpers.

import cvModule from "@techstark/opencv-js";

import { bindOpenCv, type OpenCv } from "../src/runtime/cv2_shim.js";

export async function loadOpenCvBrowser(): Promise<OpenCv> {
  const loader = cvModule as unknown as (() => Promise<OpenCv>) | OpenCv;
  // OpenCV.js can be a thenable rather than a factory: await it in both cases.
  const instance = await (typeof loader === "function" ? loader() : loader);
  bindOpenCv(instance);
  return instance;
}
