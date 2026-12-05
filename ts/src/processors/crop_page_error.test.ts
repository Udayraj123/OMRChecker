// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// CropPage on a blank page must raise the same SheetDetectionError as Python (requirement R10).
// The expected payload is recorded by src/tests/port/crop_page_error_fixture.py.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import { cropPage } from "./crop_page.js";
import { SheetDetectionError } from "./exceptions.js";
import { loadGrayImage, loadOpenCv } from "../testing/test_support.js";
import { tsRoot } from "../testing/paths.js";

interface ErrorFixture {
  file: string;
  message: string;
  stage: string;
  code: string;
  suggested_actions: string[];
  details: Record<string, string>;
}

const fixture = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/crop_page_error.json"), "utf8"),
) as ErrorFixture;

void test("CropPage on a blank page raises the Python PAGE_NOT_FOUND error", async () => {
  const cv = await loadOpenCv();
  const blank = loadGrayImage(cv, fixture.file);
  let caught: unknown = null;
  try {
    cropPage(blank);
  } catch (error) {
    caught = error;
  } finally {
    blank.delete();
  }
  if (!(caught instanceof SheetDetectionError)) {
    assert.fail("expected a SheetDetectionError");
  }
  assert.equal(caught.message, fixture.message);
  assert.equal(caught.stage, fixture.stage);
  assert.equal(caught.code, fixture.code);
  assert.deepEqual(caught.suggestedActions, fixture.suggested_actions);
  assert.deepEqual(caught.details, fixture.details);
});

void test("CropPage soft-fail returns the unchanged input when no page is found", async () => {
  const cv = await loadOpenCv();
  const blank = loadGrayImage(cv, fixture.file);
  const page = cropPage(blank, { shouldFailIfPageNotFound: false });
  try {
    assert.equal(page.found, false);
    assert.deepEqual(page.sheet, []);
    assert.deepEqual(page.dims, [blank.cols, blank.rows]);
    assert.deepEqual(Buffer.from(page.warped.data), Buffer.from(blank.data));
  } finally {
    page.warped.delete();
    blank.delete();
  }
});
