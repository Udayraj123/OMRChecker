// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// The colored-canny branch is not ported; turning it on must fail loudly, not run the wrong edges.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import { cropPage } from "./crop_page.js";
import { loadGrayImage, loadOpenCv } from "../testing/test_support.js";
import { tsRoot } from "../testing/paths.js";

const fixture = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/crop_page_error.json"), "utf8"),
) as { file: string };

void test("CropPage with useColoredCanny true is refused, not silently run", async () => {
  const cv = await loadOpenCv();
  const raw = loadGrayImage(cv, fixture.file);
  try {
    assert.throws(() => cropPage(raw, { useColoredCanny: true }), /not ported/);
  } finally {
    raw.delete();
  }
});
