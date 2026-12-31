// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays the pandas oracle (fixtures/pandas_csv_cases.json, written by
// src/tests/port/pandas_csv_fixture.py) through the CSV shim.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import { formatCsvRow, formatCsvRows, readAnswerKeyCsv } from "./pandas_csv_shim.js";
import { tsRoot } from "../testing/paths.js";

interface WriterCase {
  kind: "header" | "rows";
  rows: (string | null)[][];
  bytes: string;
}

interface TableCase {
  kind: "table";
  headers: string[];
  rows: string[][];
  bytes: string;
}

interface AnswerKeyCase {
  kind: "answer_key";
  csv: string;
  questions?: string[];
  answers?: unknown[];
  error?: string;
}

interface Fixture {
  writer: WriterCase[];
  table: TableCase[];
  reader: AnswerKeyCase[];
}

const fixture: Fixture = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/pandas_csv_cases.json"), "utf8"),
) as Fixture;

void test("row and header lines equal the pandas bytes (QUOTE_NONNUMERIC)", () => {
  for (const item of fixture.writer) {
    const [row] = item.rows;
    assert.ok(row, "writer case has a row");
    assert.equal(formatCsvRow(row), item.bytes, JSON.stringify(row));
  }
});

void test("explanation table bytes equal table_to_df(...).to_csv", () => {
  for (const item of fixture.table) {
    assert.equal(formatCsvRows([item.headers, ...item.rows]), item.bytes);
  }
});

void test("answer-key CSV reads like read_csv_answer_key, including its errors", () => {
  for (const item of fixture.reader) {
    if (item.error !== undefined) {
      assert.throws(() => readAnswerKeyCsv(item.csv), Error, item.csv);
      continue;
    }
    assert.deepEqual(
      readAnswerKeyCsv(item.csv),
      {
        questions: item.questions,
        answers: item.answers,
      },
      item.csv,
    );
  }
});
