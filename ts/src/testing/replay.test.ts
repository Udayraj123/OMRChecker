// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays Python calls (sample-run recordings, synthetic cases, dispatch and geometry cases) through
// the generated TS exports and requires exact (Object.is) agreement on every result.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  describeMismatch,
  fixturePaths,
  loadCalls,
  MAT_VALUED_FUNCTIONS,
  replayCall,
} from "./replay_core.js";
import { loadOpenCv } from "./test_support.js";

void test("every recorded, synthetic, dispatch and geometry Python call replays exactly", async () => {
  // The shim needs OpenCV.js bound before any recorded cv2-backed call replays.
  await loadOpenCv();
  const calls = loadCalls(fixturePaths).filter(
    (call) => !MAT_VALUED_FUNCTIONS.has(call.function),
  );
  assert.ok(calls.length > 0, "fixtures have no recorded calls");
  const mismatches = calls
    .map(replayCall)
    .filter((outcome) => !outcome.ok)
    .map(describeMismatch);
  assert.deepEqual(mismatches.slice(0, 20), [], `${mismatches.length} mismatches`);
});
