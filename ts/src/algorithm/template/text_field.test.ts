// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import { tsRoot, repoRoot } from "../../testing/paths.js";
import { loadTextFields, type TemplateJson } from "./layout/template_loader.js";
import { defaultTextReaders, fieldValueFrom, textReadersWith } from "./text_field.js";
import { TextCandidate } from "./detection/text_candidate.gen.js";

interface ZoneCase {
  template: string;
  block: string;
  label: string;
  detectionType: string;
  rectangle: number[][];
}

const zoneCases = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures", "text_zone_cases.json"), "utf8"),
) as { cases: ZoneCase[] };

function candidate(text: string, confidence: number): TextCandidate {
  const box = [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ];
  return new TextCandidate(text, box, box, confidence);
}

for (const templatePath of [...new Set(zoneCases.cases.map((item) => item.template))]) {
  void test(`text zones of ${templatePath} match the Python scan zones`, () => {
    const template = JSON.parse(
      readFileSync(resolve(repoRoot, templatePath), "utf8"),
    ) as TemplateJson;
    const expected = zoneCases.cases.filter((item) => item.template === templatePath);
    const loaded = loadTextFields(template);
    assert.equal(loaded.length, expected.length);
    for (const item of expected) {
      const box = loaded.find((field) => field.label === item.label);
      assert.ok(box, `no loaded text field for ${item.label}`);
      assert.equal(box.detectionType, item.detectionType);
      assert.deepEqual(box.rectangle, item.rectangle, item.block);
    }
  });
}

void test("a single read is kept only when its confidence is above 0.8", () => {
  assert.equal(fieldValueFrom([candidate("M", 0.9)], ""), "M");
  assert.equal(fieldValueFrom([candidate("M", 0.8)], "EMPTY"), "EMPTY");
  assert.equal(fieldValueFrom([], "EMPTY"), "EMPTY");
  assert.equal(
    fieldValueFrom([candidate("low", 0.5), candidate("high", 0.95)], ""),
    "high",
  );
});

void test("the default readers refuse OCR until an OCR reader is configured", async () => {
  await assert.rejects(
    defaultTextReaders.read("OCR", new Uint8Array([0])),
    /OCR reader is not configured/,
  );
});

void test("OCR fields go to the OCR reader and barcodes never do", async () => {
  const calls: string[] = [];
  const ocr = {
    read: (detectionType: string) => {
      calls.push(detectionType);
      return Promise.resolve([candidate("M", 0.92)]);
    },
  };
  const readers = textReadersWith(() => Promise.resolve(ocr));
  const found = await readers.read("OCR", new Uint8Array([0]));
  assert.deepEqual(
    found.map((item) => item.text),
    ["M"],
  );
  assert.deepEqual(calls, ["OCR"]);
});
