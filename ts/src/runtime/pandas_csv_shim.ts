// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replaces the pandas calls the port's CSV paths make (answer keys, results rows, explanation
// tables). Output and errors match the pandas calls recorded in fixtures/pandas_csv_cases.json.
// Hand-written runtime layer: listed under Hand-written exceptions in ts/PORTING-DECISIONS.md.

import * as aq from "arquero";
import { parse } from "csv-parse/sync";

export type AnswerValue = string | unknown[];

export interface AnswerKey {
  questions: string[];
  answers: AnswerValue[];
}

// Every field is quoted (csv.QUOTE_NONNUMERIC on string frames); None becomes "".
export function formatCsvRow(fields: readonly (string | null)[]): string {
  const quoted = fields.map((field) => `"${(field ?? "").replaceAll('"', '""')}"`);
  return `${quoted.join(",")}\n`;
}

export function formatCsvRows(rows: readonly (readonly (string | null)[])[]): string {
  return rows.map((row) => formatCsvRow(row)).join("");
}

// read_csv_answer_key: no header; a row of three fields puts the first one in pandas' index,
// so the question is the second field and the answer the third.
export function readAnswerKeyCsv(text: string): AnswerKey {
  const rows: string[][] = parse(text, { skip_empty_lines: true });
  const questions: string[] = [];
  const answers: AnswerValue[] = [];
  for (const row of rows) {
    const [question, answer] = fieldsOf(row);
    questions.push(question.trim());
    answers.push(parseAnswerColumn(answer));
  }
  const table = aq.table({ question: questions, answer: answers });
  return {
    questions: table.array("question") as string[],
    answers: table.array("answer") as AnswerValue[],
  };
}

function fieldsOf(row: string[]): [string, string] {
  if (row.length === 2) {
    return [row[0] ?? "", row[1] ?? ""];
  }
  if (row.length === 3) {
    return [row[1] ?? "", row[2] ?? ""];
  }
  throw new RangeError(`answer key row has ${row.length} fields`);
}

// Same order as parse_answer_column: strip spaces, then JSON, then comma split, else as is.
function parseAnswerColumn(raw: string): AnswerValue {
  const answer = raw.replaceAll(" ", "");
  const first = answer.charAt(0);
  if (first === "") {
    // Python raises IndexError on answer_column[0] for an empty cell.
    throw new RangeError("empty answer cell");
  }
  if (first === "[") {
    const parsed: unknown = JSON.parse(answer);
    if (!isUnknownArray(parsed)) {
      throw new TypeError("answer JSON is not an array");
    }
    return parsed;
  }
  if (answer.includes(",")) {
    return answer.split(",");
  }
  return answer;
}

function isUnknownArray(value: unknown): value is unknown[] {
  return Array.isArray(value);
}
