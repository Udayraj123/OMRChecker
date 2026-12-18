// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Checks that the OpenCV.js build exposes every OpenCV call the TS port needs.
// The call list lives in opencv_calls.json; a missing name is a port blocker.
// Usage: node scripts/opencv_coverage.mjs

import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import cvModule from "@techstark/opencv-js";

const here = dirname(fileURLToPath(import.meta.url));
const manifest = JSON.parse(
  readFileSync(resolve(here, "../opencv_calls.json"), "utf8"),
);

// Skipped names are documented in opencv_calls.json; SIFT_create is one of them
// (feature alignment is out of port scope until a build includes SIFT).
const cv = await (typeof cvModule === "function" ? cvModule() : cvModule);
const missing = manifest.calls.filter((name) => {
  const value = cv[name];
  return value === undefined;
});
const present = manifest.calls.length - missing.length;
console.log(
  `opencv-js ${cv.getBuildInformation ? "loaded" : "loaded (no build info)"}: ${present}/${manifest.calls.length} required names present`,
);
for (const [name, reason] of Object.entries(manifest.skipped ?? {})) {
  console.log(`SKIPPED ${name}: ${reason}`);
}
for (const name of missing) {
  console.log(`MISSING ${name}: ${manifest.notes?.[name] ?? "no note"}`);
}
process.exit(missing.length === 0 ? 0 : 1);
