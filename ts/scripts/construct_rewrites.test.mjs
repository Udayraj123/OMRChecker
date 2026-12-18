// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import assert from "node:assert/strict";
import { test } from "node:test";
import { exportTopLevelConstants, rewriteBareRaise } from "./construct_rewrites.mjs";

test("bare raise becomes an instance: throw X -> throw new X()", () => {
  const text = "function f() {\n    throw NotImplementedError\n}\n";
  assert.equal(
    rewriteBareRaise(text),
    "function f() {\n    throw new NotImplementedError()\n}\n",
  );
});

test("raise with a call is left alone", () => {
  const text = "    throw new ValueError('bad');\n";
  assert.equal(rewriteBareRaise(text), text);
});

test("a throw that is part of a longer expression is left alone", () => {
  const text = "    x = throwing_helper\n";
  assert.equal(rewriteBareRaise(text), text);
});

test("top-level capital constants are exported; other consts and indented ones are not", () => {
  const text =
    "let FALLBACK_LOOSENESS = 4;\nconst LIMIT = 2;\nconst local = 1;\nfunction f() {\n  const MAX_X = 2;\n}\n";
  assert.equal(
    exportTopLevelConstants(text),
    "export let FALLBACK_LOOSENESS = 4;\nexport const LIMIT = 2;\nconst local = 1;\nfunction f() {\n  const MAX_X = 2;\n}\n",
  );
});
