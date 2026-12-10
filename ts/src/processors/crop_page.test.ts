// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays CropPage on sample 1 from the recorded raw page (src/tests/port/sample1_chain_fixture.py).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import { cropPage } from "./crop_page.js";
import {
  assertNearlyIdentical,
  loadGrayImage,
  loadOpenCv,
} from "../testing/test_support.js";
import { tsRoot } from "../testing/paths.js";

interface ImageRef {
  file: string;
}

interface ChainFixture {
  crop_page_input: ImageRef;
  crop_page_output: ImageRef;
  crop_page_sheet: [number, number][];
  matrices: {
    CropPage: {
      control: [number, number][];
      destination: [number, number][];
      dims: [number, number];
    };
  };
}

const chain = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/sample1_chain.json"), "utf8"),
) as ChainFixture;

void test("CropPage finds the recorded page corners, ordering and warp size", async () => {
  const cv = await loadOpenCv();
  const raw = loadGrayImage(cv, chain.crop_page_input.file);
  const page = cropPage(raw, { morphKernel: [15, 15] });
  assert.deepEqual(page.sheet, chain.crop_page_sheet);
  assert.deepEqual(page.ordered, chain.matrices.CropPage.control);
  assert.deepEqual(page.destination, chain.matrices.CropPage.destination);
  assert.deepEqual(page.dims, chain.matrices.CropPage.dims);
  const expectedWarp = loadGrayImage(cv, chain.crop_page_output.file);
  assertNearlyIdentical(
    Buffer.from(expectedWarp.data),
    page.warped.data,
    "crop page warp",
  );
  expectedWarp.delete();
  raw.delete();
});
