// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// ajv must give the same verdict as production jsonschema for every fixture case, and the
// validated loader must reject what the schema rejects (fixtures from test_ts_port).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import {
  loadValidatedLayout,
  type BubbleFieldType,
} from "../algorithm/template/layout/template_loader.js";
import { findTemplateIssues, TemplateValidationError } from "./template_schema.js";
import { repoRoot, tsRoot } from "../testing/paths.js";

interface SchemaCase {
  name: string;
  template: unknown;
  python_valid: boolean;
}

const casesPath = resolve(tsRoot, "fixtures/template_schema_cases.json");
const typesPath = resolve(tsRoot, "src/schemas/generated/bubble_field_types.json");
const templatePath = resolve(repoRoot, "samples/1-mobile-camera/template.json");

const cases = JSON.parse(readFileSync(casesPath, "utf8")) as SchemaCase[];

void test("ajv verdict equals the production verdict for every fixture case", () => {
  assert.ok(cases.length >= 15, "fixture should cover every mutation");
  for (const schemaCase of cases) {
    const valid = findTemplateIssues(schemaCase.template).length === 0;
    assert.equal(valid, schemaCase.python_valid, schemaCase.name);
  }
});

void test("rejected templates carry a path and a message", () => {
  const sheetCase = cases.find(
    (schemaCase) => schemaCase.name === "bubbleDimensions is a string",
  );
  assert.ok(sheetCase);
  const issues = findTemplateIssues(sheetCase.template);
  assert.ok(
    issues.some((issue) => issue.path === "/bubbleDimensions" && issue.message),
  );
});

void test("the validated loader rebuilds sample 1 and rejects an invalid template", () => {
  const builtinTypes = JSON.parse(readFileSync(typesPath, "utf8")) as Record<
    string,
    BubbleFieldType
  >;
  const sample = JSON.parse(readFileSync(templatePath, "utf8")) as unknown;
  assert.ok(loadValidatedLayout(sample, builtinTypes).fields.length > 0);

  const broken = cases.find((schemaCase) => schemaCase.name === "origin missing");
  assert.ok(broken);
  assert.throws(
    () => loadValidatedLayout(broken.template, builtinTypes),
    (error) => {
      assert.ok(error instanceof TemplateValidationError);
      assert.ok(error.issues.length > 0);
      return true;
    },
  );
});
