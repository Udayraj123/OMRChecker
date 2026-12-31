// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// The TS template loader must rebuild sample 1's bubble geometry and custom labels from
// template.json exactly as the Python layout did (fixtures written by test_ts_port).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import { parse } from "csv-parse/sync";

import {
  type BubbleFieldType,
  expandCustomLabels,
  expandFieldLabels,
  loadTemplateFields,
  type TemplateJson,
} from "./template_loader.js";
import { repoRoot, tsRoot } from "../../../testing/paths.js";
import { loadValidatedLayout } from "./template_loader.js";

interface ChainField {
  label: string;
  bubbles: { value: string; x: number; y: number; w: number; h: number }[];
}

interface Chain {
  fields: ChainField[];
  custom_labels: Record<string, string[]>;
}

const templatePath = resolve(repoRoot, "samples/1-mobile-camera/template.json");
const chainPath = resolve(tsRoot, "fixtures/sample1_chain.json");
const typesPath = resolve(tsRoot, "src/schemas/generated/bubble_field_types.json");
const thresholdingPath = resolve(
  tsRoot,
  "src/schemas/generated/config_thresholding.json",
);

void test("sample 1 template.json rebuilds the Python bubble geometry exactly", () => {
  const template = JSON.parse(readFileSync(templatePath, "utf8")) as TemplateJson;
  const builtinTypes = JSON.parse(readFileSync(typesPath, "utf8")) as Record<
    string,
    BubbleFieldType
  >;
  const chain = JSON.parse(readFileSync(chainPath, "utf8")) as Chain;

  const fields = loadTemplateFields(template, builtinTypes);
  assert.deepEqual(
    fields.map(({ label, bubbles }) => ({ label, bubbles })),
    chain.fields.map((field) => ({
      label: field.label,
      bubbles: field.bubbles.map(({ value, x, y, w, h }) => ({ value, x, y, w, h })),
    })),
  );
  // Python allowMultiMarked: a block that sets it false marks all its fields as identifier fields.
  const disallowed = Object.values(template.fieldBlocks)
    .filter((block) => block.allowMultiMarked === false)
    .flatMap((block) => expandFieldLabels(block.fieldLabels));
  assert.deepEqual(
    fields.filter((field) => !field.allowMultiMarked).map((field) => field.label),
    disallowed,
  );
  assert.ok(disallowed.length > 0, "sample 1 has a block that disallows multi-marks");
});

void test("custom labels expand to the Python parse of each range", () => {
  const template = JSON.parse(readFileSync(templatePath, "utf8")) as TemplateJson;
  const chain = JSON.parse(readFileSync(chainPath, "utf8")) as Chain;
  assert.deepEqual(
    expandCustomLabels(template.customLabels ?? {}),
    chain.custom_labels,
  );
});

void test("generated thresholding defaults equal the values the Python chain used", () => {
  const chain = JSON.parse(readFileSync(chainPath, "utf8")) as {
    thresholding: unknown;
  };
  const generated = JSON.parse(readFileSync(thresholdingPath, "utf8")) as unknown;
  assert.deepEqual(generated, chain.thresholding);
});

// Python: the CSV header is the output columns after the four metadata columns.
const CSV_METADATA_COLUMNS = new Set(["file_id", "input_path", "output_path", "score"]);

void test("response columns from template.json equal the Python CSV header for every oracle sample", () => {
  const builtinTypes = JSON.parse(readFileSync(typesPath, "utf8")) as Record<
    string,
    BubbleFieldType
  >;
  const samples = JSON.parse(
    readFileSync(resolve(tsRoot, "fixtures/sample_cases.json"), "utf8"),
  ) as { sampleDir: string; oracle: string }[];
  let compared = 0;
  for (const sample of samples) {
    const template = JSON.parse(
      readFileSync(
        resolve(repoRoot, "samples", sample.sampleDir, "template.json"),
        "utf8",
      ),
    ) as unknown;
    // The first record's keys are the header; reading two lines keeps a header-only file valid too.
    const [first = {}] = parse<Record<string, string>>(
      readFileSync(resolve(tsRoot, "fixtures/oracle", `${sample.oracle}.csv`), "utf8"),
      { columns: true, to_line: 2 },
    );
    const oracleColumns = Object.keys(first).filter(
      (column) => !CSV_METADATA_COLUMNS.has(column),
    );
    const layout = loadValidatedLayout(template, builtinTypes);
    assert.deepEqual(layout.responseColumns, oracleColumns, sample.sampleDir);
    compared += 1;
  }
  assert.ok(compared >= 15, `expected to compare every oracle sample, got ${compared}`);
});
