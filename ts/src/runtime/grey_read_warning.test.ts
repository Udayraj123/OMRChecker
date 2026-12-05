// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import assert from "node:assert/strict";
import { test } from "node:test";

import { greyPngWarning } from "./grey_read_warning.js";

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
const JPEG = new Uint8Array([0xff, 0xd8, 0xff, 0xe0]);

void test("a grey PNG read warns that it is approximate", () => {
  const warning = greyPngWarning(PNG, false);
  assert.ok(warning?.includes("verified only on the sample PNGs"));
});

void test("a colour PNG read does not warn: the colour path is cvtColor on RGB", () => {
  assert.equal(greyPngWarning(PNG, true), null);
});

void test("JPEG input never triggers the PNG warning", () => {
  assert.equal(greyPngWarning(JPEG, false), null);
});
