// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Bridge gate: one folder's template and config drive the sheet chain on raw sheet bytes, and the
// rows written to the Results file must equal the Python CSV (fixtures/oracle) for each column.
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";

import { parse } from "csv-parse/sync";
import { PNG } from "pngjs";

import type { Thresholding } from "../algorithm/template/detection/bubbles_threshold/bubble_stage.js";
import {
  answer_cell,
  sheet_explanation,
  weighted_answer_cell,
} from "../algorithm/evaluation/sheet_scoring.gen.js";
import { manual_file_name, results_file_name } from "../utils/folder_plan.gen.js";
import type { FolderSink, FolderSource } from "./folder_source.js";
import {
  answerItemsFrom,
  csvAnswerKey,
  filterOutMultiMarkedFrom,
  outcomeFromAnswers,
  explanationRecords,
  runTemplateFolder,
  scorerFrom,
  thresholdingFrom,
  type EvaluationJson,
  type TemplateFolder,
} from "./sheet_bridge.js";
import {
  FieldDecision,
  SheetDecisions,
} from "../algorithm/template/detection/bubbles_threshold/sheet_decisions.gen.js";
import {
  loadValidatedLayout,
  type BubbleFieldType,
  type TemplateField,
  type TemplateJson,
} from "../algorithm/template/layout/template_loader.js";
import {
  answersFromTemplateSheet,
  sheetSpecFrom,
  type SheetTemplate,
} from "../algorithm/template/template_sheet.js";
import { plotItemsOf } from "./threshold_chart.js";
import type { Mat } from "../runtime/cv2_shim.js";
import {
  grayDecoderFor,
  grayFromEncodedBytes,
  loadOpenCv,
} from "../testing/test_support.js";
import { repoRoot, tsRoot } from "../testing/paths.js";

const samplesRoot = resolve(repoRoot, "samples");
const fixturesRoot = resolve(tsRoot, "fixtures");
const HOUR = "bridge";

const cvReady = loadOpenCv();
const builtinTypes = JSON.parse(
  readFileSync(
    resolve(tsRoot, "src/schemas/generated/bubble_field_types.json"),
    "utf8",
  ),
) as Record<string, BubbleFieldType>;
const defaultThresholding = JSON.parse(
  readFileSync(
    resolve(tsRoot, "src/schemas/generated/config_thresholding.json"),
    "utf8",
  ),
) as Thresholding;

function memorySource(files: Map<string, Uint8Array>): FolderSource {
  return {
    fileNames: () => Promise.resolve([...files.keys()]),
    readFile: (name) => {
      const bytes = files.get(name);
      if (bytes === undefined) {
        return Promise.reject(new Error(`missing ${name}`));
      }
      return Promise.resolve(bytes);
    },
  };
}

function memorySink(): FolderSink & { files: Map<string, string> } {
  const files = new Map<string, string>();
  return {
    files,
    exists: (name) => Promise.resolve(files.has(name)),
    appendText: (name, text) => {
      files.set(name, (files.get(name) ?? "") + text);
      return Promise.resolve();
    },
    replaceText: (path, text) => {
      files.set(path, text);
      return Promise.resolve();
    },
  };
}

function readOracle(name: string): {
  header: string[];
  rows: Record<string, string>[];
} {
  const text = readFileSync(resolve(fixturesRoot, "oracle", `${name}.csv`), "utf8");
  const rows = parse<Record<string, string>>(text, {
    columns: true,
    skip_empty_lines: true,
  });
  const header = Object.keys(rows[0] ?? {});
  return { header, rows };
}

function sampleFolder(sampleDir: string): TemplateFolder {
  const dir = resolve(samplesRoot, sampleDir);
  const template = JSON.parse(
    readFileSync(resolve(dir, "template.json"), "utf8"),
  ) as TemplateJson & SheetTemplate;
  const config = existsSync(resolve(dir, "config.json"))
    ? (JSON.parse(readFileSync(resolve(dir, "config.json"), "utf8")) as {
        thresholding?: Partial<Thresholding>;
        outputs?: {
          filter_out_multimarked_files?: boolean;
          colored_outputs_enabled?: boolean;
        };
      })
    : null;
  const references = new Map<string, Uint8Array>();
  for (const processor of template.preProcessors ?? []) {
    const reference = processor.options?.referenceImage;
    if (processor.name === "CropOnMarkers" && typeof reference === "string") {
      references.set(reference, readFileSync(resolve(dir, reference)));
    }
  }
  return {
    template,
    thresholding: thresholdingFrom(defaultThresholding, config),
    coloredOutputsEnabled: config?.outputs?.colored_outputs_enabled === true,
    filterOutMultiMarked: filterOutMultiMarkedFrom(config),
    evaluation: loadEvaluation(dir),
    references,
    builtinTypes,
    hourLabel: HOUR,
  };
}

function loadEvaluation(dir: string): EvaluationJson | null {
  const path = resolve(dir, "evaluation.json");
  return existsSync(path)
    ? (JSON.parse(readFileSync(path, "utf8")) as EvaluationJson)
    : null;
}

function field(label: string, allowMultiMarked: boolean): TemplateField {
  return { label, bubbles: [], allowMultiMarked };
}

void test("config thresholding overrides the defaults key by key", () => {
  const merged = thresholdingFrom(
    { GAMMA_LOW: 0.7, MIN_JUMP: 25 },
    { thresholding: { MIN_JUMP: 30 } },
  );
  assert.deepEqual(merged, { GAMMA_LOW: 0.7, MIN_JUMP: 30 });
  assert.deepEqual(thresholdingFrom({ MIN_JUMP: 25 }, null), { MIN_JUMP: 25 });
});

void test("filter-out-multimarked is off unless config.json turns it on", () => {
  assert.equal(filterOutMultiMarkedFrom(null), false);
  assert.equal(filterOutMultiMarkedFrom({ outputs: {} }), false);
  assert.equal(
    filterOutMultiMarkedFrom({ outputs: { filter_out_multimarked_files: true } }),
    true,
  );
});

function evaluationWith(patch: Partial<EvaluationJson>): EvaluationJson {
  return {
    source_type: "local",
    options: { questions_in_order: ["q1..2"], answers_in_order: ["A", "B"] },
    marking_schemes: { DEFAULT: { correct: "1", incorrect: "0", unmarked: "0" } },
    ...patch,
  };
}

void test("explanation export prints a plain answer with a quote as is (Python str of a str)", () => {
  const exporting = { should_export_explanation_csv: true };
  assert.doesNotThrow(() =>
    scorerFrom(
      evaluationWith({
        options: { questions_in_order: ["q1"], answers_in_order: ["B's"] },
        outputs_configuration: exporting,
      }),
      "",
    ),
  );
});

void test("explanation export prints a list answer with a quote as Python repr", () => {
  assert.equal(answer_cell(["B's", "C"], []), `["B's", 'C']`);
  assert.equal(answer_cell(["B's"], []), "B's");
  assert.equal(
    weighted_answer_cell(["B's", "C"], [1.5, 2]),
    `[["B's", 1.5], ['C', 2.0]]`,
  );
  assert.doesNotThrow(() =>
    scorerFrom(
      evaluationWith({
        options: { questions_in_order: ["q1"], answers_in_order: [["B's", "C"]] },
        outputs_configuration: { should_export_explanation_csv: true },
      }),
      "",
    ),
  );
});

void test("no evaluation.json means no scorer, so the score stays 0", () => {
  assert.equal(scorerFrom(null, ""), null);
});

void test("evaluation features the port does not score are refused, not scored as zero", () => {
  assert.throws(
    () => scorerFrom(evaluationWith({ source_type: "image_and_csv" }), ""),
    /csv and image keys/,
  );
  assert.throws(
    () =>
      scorerFrom(
        evaluationWith({
          options: { questions_in_order: ["q1"], answers_in_order: [[1, 2]] },
        }),
        "",
      ),
    /is not a standard, multiple-correct or weighted answer/,
  );
  assert.throws(
    () => scorerFrom(evaluationWith({ conditional_sets: [] }), ""),
    /conditional_sets/,
  );
  assert.throws(
    () =>
      scorerFrom(
        evaluationWith({
          marking_schemes: {
            DEFAULT: {
              correct: "1",
              incorrect: "0",
              unmarked: "0",
              marking_type: "verdict-level-streak",
            },
          },
        }),
        "",
      ),
    /streaks/,
  );
});

void test("a local key scores the sheet with section marks and Python float text", () => {
  const scorer = scorerFrom(
    evaluationWith({
      marking_schemes: {
        DEFAULT: { correct: "2", incorrect: "-2/3", unmarked: "0" },
        BONUS: {
          questions: ["q2"],
          marking: { correct: 2, incorrect: 2, unmarked: 0 },
        },
      },
    }),
    "",
  );
  assert.ok(scorer);
  // q1 correct (+2), q2 is BONUS: marked B against answer B gives +2, total 4.0.
  assert.equal(
    scorer(
      new Map([
        ["q1", "A"],
        ["q2", "B"],
      ]),
    ).score,
    "4.0",
  );
  // q1 incorrect (-2/3), q2 unmarked (0): total is -2/3 as a float.
  assert.equal(
    scorer(
      new Map([
        ["q1", "C"],
        ["q2", ""],
      ]),
    ).score,
    "-0.6666666666666666",
  );
});

void test("the using-image-grouping sheet's score equals the Python Results score", async () => {
  const cv = await cvReady;
  const folder = sampleFolder("3-answer-key/using-image-grouping");
  const sheetBytes = readFileSync(
    resolve(samplesRoot, "3-answer-key/using-image-grouping/angle-1.jpg"),
  );
  const sink = memorySink();
  await runTemplateFolder(
    cv,
    memorySource(new Map([["angle-1.jpg", new Uint8Array(sheetBytes)]])),
    sink,
    folder,
    grayDecoderFor(cv, folder.coloredOutputsEnabled),
  );
  const [row] = parse<Record<string, string>>(
    sink.files.get(results_file_name(HOUR)) ?? "",
    { columns: true },
  );
  assert.ok(row, "bridge row for angle-1.jpg");
  // Python Results score for this sheet (main.py run on samples/3-answer-key/using-image-grouping).
  assert.equal(row.score, "0.6666666666666685");
});

void test("multi-marked fields flag the sheet; identifier flags need a block that disallows it", () => {
  const decisions = new SheetDecisions(0, 0, [
    new FieldDecision("q1", [], [], 0, "AB", true),
    new FieldDecision("q2", [], [], 0, "A", false),
  ]);
  const answers = {
    decisions,
    columns: new Map([
      ["q1", "AB"],
      ["q2", "A"],
    ]),
    fieldMeans: [],
  };
  const allowed = outcomeFromAnswers(
    answers,
    [field("q1", true), field("q2", true)],
    ["q2", "q1"],
  );
  assert.deepEqual(allowed, {
    noMarker: false,
    identifierMultiMarked: false,
    multiMarked: true,
    score: "0",
    response: ["A", "AB"],
    explanationRows: null,
    fieldMeans: [],
  });
  const identifier = outcomeFromAnswers(
    answers,
    [field("q1", false), field("q2", true)],
    ["q1", "q2"],
  );
  assert.equal(identifier.identifierMultiMarked, true);
});

void test("a folder's sheets match the Python Results rows from the raw bytes", async () => {
  const cv = await cvReady;
  const folder = sampleFolder("1-mobile-camera");
  const sheetBytes = readFileSync(
    resolve(samplesRoot, "1-mobile-camera/MobileCamera/sheet1.jpg"),
  );
  const sink = memorySink();
  const report = await runTemplateFolder(
    cv,
    memorySource(new Map([["sheet1.jpg", new Uint8Array(sheetBytes)]])),
    sink,
    folder,
    grayDecoderFor(cv, folder.coloredOutputsEnabled),
  );
  assert.equal(report.sheets, 1);
  const results = sink.files.get(results_file_name(HOUR)) ?? "";
  const oracle = readOracle("1-mobile-camera");
  const [row] = parse<Record<string, string>>(results, { columns: true });
  assert.ok(row, "bridge row for sheet1.jpg");
  // The oracle keeps only file_id, score and the answers; the bridge also writes the two path columns.
  assert.deepEqual(
    Object.keys(row).filter(
      (column) => column !== "input_path" && column !== "output_path",
    ),
    oracle.header,
  );
  const expected = oracle.rows.find((entry) => entry.file_id === "sheet1.jpg");
  assert.ok(expected, "oracle row for sheet1.jpg");
  assert.equal(row.score, "0");
  const differing = loadValidatedLayout(folder.template, folder.builtinTypes)
    .responseColumns.filter(
      (column) => (row[column] ?? "") !== (expected[column] ?? ""),
    )
    .map(
      (column) => `${column}: ts=${row[column] ?? ""} python=${expected[column] ?? ""}`,
    );
  assert.deepEqual(differing, []);
});

void test("a sheet without its marker is routed to the Errors file with NA", async () => {
  const cv = await cvReady;
  const folder = sampleFolder("1-mobile-camera");
  const blank = new PNG({ width: 800, height: 1000 });
  blank.data.fill(255);
  const sink = memorySink();
  await runTemplateFolder(
    cv,
    memorySource(new Map([["blank.png", new Uint8Array(PNG.sync.write(blank))]])),
    sink,
    folder,
    grayDecoderFor(cv, folder.coloredOutputsEnabled),
  );
  assert.equal(sink.files.has(results_file_name(HOUR)), true);
  const errors = sink.files.get(manual_file_name("Errors")) ?? "";
  const [row] = parse<Record<string, string>>(errors, { columns: true });
  assert.ok(row, "Errors row for blank.png");
  assert.equal(row.file_id, "blank.png");
  assert.equal(row.score, "NA");
  assert.equal(sink.files.get(results_file_name(HOUR))?.split("\n").length, 2);
});

async function runUsingImageGrouping(
  exportExplanation: boolean,
  logExplanation = false,
): Promise<Map<string, string>> {
  const cv = await cvReady;
  const folder = sampleFolder("3-answer-key/using-image-grouping");
  const evaluation = folder.evaluation;
  assert.ok(evaluation, "using-image-grouping has evaluation.json");
  folder.evaluation = {
    ...evaluation,
    outputs_configuration: { should_export_explanation_csv: exportExplanation },
  };
  folder.logExplanation = logExplanation;
  const sheetBytes = readFileSync(
    resolve(samplesRoot, "3-answer-key/using-image-grouping/angle-1.jpg"),
  );
  const sink = memorySink();
  await runTemplateFolder(
    cv,
    memorySource(new Map([["angle-1.jpg", new Uint8Array(sheetBytes)]])),
    sink,
    folder,
    grayDecoderFor(cv, folder.coloredOutputsEnabled),
  );
  return sink.files;
}

void test("should_export_explanation_csv writes the Python Evaluations table for the sheet", async () => {
  const files = await runUsingImageGrouping(true);
  // Python: main.py with should_export_explanation_csv on writes Evaluations/angle-1.csv (fixtures/oracle/explanations).
  const oracle = readFileSync(
    resolve(fixturesRoot, "oracle", "explanations", "using-image-grouping-angle-1.csv"),
    "utf8",
  );
  assert.equal(files.get("Evaluations/angle-1.csv"), oracle);
});

void test("without should_export_explanation_csv no Evaluations file is written", async () => {
  const files = await runUsingImageGrouping(false);
  assert.equal(
    [...files.keys()].some((name) => name.startsWith("Evaluations/")),
    false,
  );
});

// Runs a sample folder's sheets through the bridge; sheets are [file name, path under the sample].
async function runSampleFolder(
  sampleDir: string,
  sheets: [string, string][],
  exportExplanation: boolean | null,
  extraFiles: [string, string][] = [],
): Promise<Map<string, string>> {
  const cv = await cvReady;
  const folder = sampleFolder(sampleDir);
  if (exportExplanation !== null && folder.evaluation !== null) {
    folder.evaluation = {
      ...folder.evaluation,
      outputs_configuration: { should_export_explanation_csv: exportExplanation },
    };
  }
  const files = new Map<string, Uint8Array>();
  for (const [name, path] of [...sheets, ...extraFiles]) {
    files.set(
      name,
      new Uint8Array(readFileSync(resolve(samplesRoot, sampleDir, path))),
    );
  }
  const sink = memorySink();
  await runTemplateFolder(
    cv,
    memorySource(files),
    sink,
    folder,
    grayDecoderFor(cv, folder.coloredOutputsEnabled),
  );
  return sink.files;
}

void test("a multiple-correct answer scores the standard mark when any allowed answer is marked", () => {
  const scorer = scorerFrom(
    evaluationWith({
      options: {
        questions_in_order: ["q1", "q2"],
        answers_in_order: [["A", "C"], "B"],
      },
      marking_schemes: { DEFAULT: { correct: "2", incorrect: "-1", unmarked: "0" } },
    }),
    "",
  );
  assert.ok(scorer);
  assert.equal(
    scorer(
      new Map([
        ["q1", "C"],
        ["q2", "B"],
      ]),
    ).score,
    "4.0",
  );
  assert.equal(
    scorer(
      new Map([
        ["q1", "AC"],
        ["q2", "A"],
      ]),
    ).score,
    "-2.0",
  );
});

void test("a weighted answer scores its own weight, and a negative weight counts as scored", () => {
  const scorer = scorerFrom(
    evaluationWith({
      options: {
        questions_in_order: ["q1", "q2", "q3"],
        answers_in_order: [
          [
            ["A", 3],
            ["C", "-2"],
          ],
          [["B", "3/2"]],
          "E",
        ],
      },
      marking_schemes: { DEFAULT: { correct: "3", incorrect: "-1", unmarked: "0" } },
    }),
    "",
  );
  assert.ok(scorer);
  // q1 weight 3 for A, q2 weight 1.5 for B, q3 standard E marked D is incorrect (-1).
  assert.equal(
    scorer(
      new Map([
        ["q1", "A"],
        ["q2", "B"],
        ["q3", "D"],
      ]),
    ).score,
    "3.5",
  );
  // q1 weight -2 for C, q2 not marked (0), q3 standard E marked E (3).
  assert.equal(
    scorer(
      new Map([
        ["q1", "C"],
        ["q2", ""],
        ["q3", "E"],
      ]),
    ).score,
    "1.0",
  );
});

void test("answer items outside the three Python shapes are refused, and repeated weighted answers too", () => {
  assert.throws(
    () => answerItemsFrom([["A"]]),
    /is not a standard, multiple-correct or weighted answer/,
  );
  assert.throws(() => answerItemsFrom([[["A", true]]]), /is not a standard/);
  assert.throws(
    () =>
      answerItemsFrom([
        [
          ["A", 1],
          ["A", 2],
        ],
      ]),
    /repeats an allowed answer/,
  );
  assert.deepEqual(answerItemsFrom(["A", ["A", "B"], [["A", 2]]]), {
    allowed: [["A"], ["A", "B"], ["A"]],
    weights: [[], [], [2]],
    hasWeighted: true,
  });
});

void test("the weighted-answers sample's explanation tables equal the Python Evaluations CSVs", async () => {
  const files = await runSampleFolder(
    "3-answer-key/weighted-answers",
    [
      ["adrian_omr.png", "images/adrian_omr.png"],
      ["adrian_omr_2.png", "images/adrian_omr_2.png"],
    ],
    true,
  );
  // Python: main.py on a copy of samples/3-answer-key/weighted-answers with should_export_explanation_csv on.
  for (const sheet of ["adrian_omr", "adrian_omr_2"]) {
    const oracle = readFileSync(
      resolve(fixturesRoot, "oracle", "explanations", `weighted-answers-${sheet}.csv`),
      "utf8",
    );
    assert.equal(files.get(`Evaluations/${sheet}.csv`), oracle);
  }
});

void test("a weighted answer with one pair is named as a weighted verdict in the explanation", () => {
  const rows = sheet_explanation(
    ["q1"],
    [["A"]],
    [[1]],
    ["A"],
    "",
    [[]],
    ["DEFAULT"],
    [[3, -1, 0]],
    true,
  );
  const explanation = rows[1];
  assert.ok(explanation);
  assert.equal(explanation[3], "[['A', 1.0]]");
  assert.equal(explanation[4], "Correct (answer-match-A)");
});

void test("the weighted-answers sample's sheets score as the Python Results do", async () => {
  const files = await runSampleFolder(
    "3-answer-key/weighted-answers",
    [
      ["adrian_omr.png", "images/adrian_omr.png"],
      ["adrian_omr_2.png", "images/adrian_omr_2.png"],
    ],
    null,
  );
  const rows = parse<Record<string, string>>(files.get(results_file_name(HOUR)) ?? "", {
    columns: true,
  });
  // Python Results scores (main.py run on samples/3-answer-key/weighted-answers): 4.25 and 4.0.
  assert.deepEqual(
    rows.map((row) => [row.file_id, row.score]),
    [
      ["adrian_omr.png", "4.25"],
      ["adrian_omr_2.png", "4.0"],
    ],
  );
});

void test("the csv answer key sample scores the Python Results and writes its Evaluations table", async () => {
  const files = await runSampleFolder(
    "3-answer-key/using-csv",
    [["adrian_omr.png", "adrian_omr.png"]],
    true,
    [["answer_key.csv", "answer_key.csv"]],
  );
  // Python: main.py on a copy of samples/3-answer-key/using-csv with should_export_explanation_csv on.
  const oracle = readFileSync(
    resolve(fixturesRoot, "oracle", "explanations", "using-csv-adrian_omr.csv"),
    "utf8",
  );
  assert.equal(files.get("Evaluations/adrian_omr.csv"), oracle);
  const rows = parse<Record<string, string>>(files.get(results_file_name(HOUR)) ?? "", {
    columns: true,
  });
  assert.equal(rows[0]?.score, "5.0");
});

void test("a csv answer key is read from its two-column rows, with spaces removed from answers", () => {
  assert.deepEqual(csvAnswerKey('q1,C\n q2 , E \n\nq3,"A,B"\n'), {
    questions: ["q1", "q2", "q3"],
    answers: ["C", "E", ["A", "B"]],
  });
});

void test("csv answer key rows follow pandas: a three-field row shifts to its second and third fields", () => {
  assert.deepEqual(csvAnswerKey("1,q1,C\n"), {
    questions: ["q1"],
    answers: ["C"],
  });
  assert.throws(() => csvAnswerKey("q1,\n"), RangeError);
  assert.deepEqual(csvAnswerKey('q5,"[[""A"", ""1""], [""B"", ""2""]]"\n'), {
    questions: ["q5"],
    answers: [
      [
        ["A", "1"],
        ["B", "2"],
      ],
    ],
  });
  assert.deepEqual(csvAnswerKey('q6,"[""A"", ""B""]"\n'), {
    questions: ["q6"],
    answers: [["A", "B"]],
  });
  assert.throws(() => csvAnswerKey("q1,\"[['A', 1]]\"\n"), SyntaxError);
});

void test("a csv answer key scorer needs the key text, and refuses a missing one", () => {
  const csvEvaluation = evaluationWith({
    source_type: "csv",
    options: { answer_key_csv_path: "answer_key.csv" },
  });
  assert.throws(() => scorerFrom(csvEvaluation, ""), /answer key csv is needed/);
});

void test("the bonus-marking sample's explanation table equals the Python Evaluations CSV", async () => {
  const files = await runSampleFolder(
    "3-answer-key/bonus-marking",
    [["IMG_20201116_143512.jpg", "IMG_20201116_143512.jpg"]],
    true,
  );
  // Python: main.py on a copy of samples/3-answer-key/bonus-marking with should_export_explanation_csv on.
  const oracle = readFileSync(
    resolve(
      fixturesRoot,
      "oracle",
      "explanations",
      "bonus-marking-IMG_20201116_143512.csv",
    ),
    "utf8",
  );
  assert.equal(files.get("Evaluations/IMG_20201116_143512.csv"), oracle);
  const rows = parse<Record<string, string>>(files.get(results_file_name(HOUR)) ?? "", {
    columns: true,
  });
  assert.equal(rows[0]?.score, "33.0");
});

void test("explanationRecords turns header-first rows into one record per row", () => {
  const records = explanationRecords([
    ["Question", "Verdict"],
    ["q1", "Correct"],
    ["q2", "Incorrect"],
  ]);
  assert.deepEqual(records, [
    { Question: "q1", Verdict: "Correct" },
    { Question: "q2", Verdict: "Incorrect" },
  ]);
  assert.deepEqual(explanationRecords([]), []);
  assert.throws(() => explanationRecords([["Question", "Verdict"], ["q1"]]), /1 cells/);
});

void test("logExplanation sends the scoring explanation to console.table once per sheet", async (t) => {
  const tables: unknown[] = [];
  t.mock.method(console, "log", () => undefined);
  t.mock.method(console, "table", (data: unknown) => {
    tables.push(data);
  });
  await runUsingImageGrouping(true, true);
  assert.equal(tables.length, 1);
  const [first] = tables;
  assert.ok(Array.isArray(first) && first.length > 0, "a non-empty record list");
  assert.ok(
    Object.keys(first[0] as Record<string, unknown>).includes("Question"),
    "records are keyed by the explanation header",
  );
});

void test("without logExplanation console.table is not called", async (t) => {
  const tables: unknown[] = [];
  t.mock.method(console, "table", (data: unknown) => {
    tables.push(data);
  });
  await runUsingImageGrouping(true, false);
  assert.equal(tables.length, 0);
});

interface RecordedPlotItem {
  name: string;
  binName: string;
  mean: number;
}

void test("the TypeScript sheet pipeline's bubble means on sample 1 match the items Python plotted within the warp budget", async () => {
  const cv = await cvReady;
  const folder = sampleFolder("1-mobile-camera");
  const layout = loadValidatedLayout(folder.template, folder.builtinTypes);
  const spec = sheetSpecFrom(folder.template, folder.thresholding);
  const references = new Map<string, Mat>();
  for (const [name, bytes] of folder.references) {
    references.set(
      name,
      await grayFromEncodedBytes(cv, bytes, name, folder.coloredOutputsEnabled),
    );
  }
  const sheetBytes = readFileSync(
    resolve(samplesRoot, "1-mobile-camera/MobileCamera/sheet1.jpg"),
  );
  const raw = await grayFromEncodedBytes(
    cv,
    new Uint8Array(sheetBytes),
    "sheet1.jpg",
    folder.coloredOutputsEnabled,
  );
  const answers = answersFromTemplateSheet(cv, raw, layout, spec, references);
  const recorded = (
    JSON.parse(
      readFileSync(resolve(fixturesRoot, "threshold_plot_cases.json"), "utf8"),
    ) as { sampleCalls: { title: string; items: RecordedPlotItem[] }[] }
  ).sampleCalls.find((call) => call.title.startsWith("Mean"));
  assert.ok(recorded, "the mean plot of sample 1 is recorded");
  const items = plotItemsOf(answers.fieldMeans);
  assert.equal(items.length, recorded.items.length, "one item per bubble");
  items.forEach((item, index) => {
    const expected = recorded.items[index];
    assert.ok(expected, "the recorded item exists");
    assert.equal(item.name, expected.name, `item ${index} name`);
    assert.equal(item.binName, expected.binName, `item ${index} bin`);
    assert.ok(
      // Warp rounding (OpenCV.js against native cv2) moves a mean by at most 0.0375 on this sheet.
      Math.abs(item.mean - expected.mean) <= 0.05,
      `item ${index} mean ${item.mean} vs ${expected.mean}`,
    );
  });
  raw.delete();
  for (const mat of references.values()) {
    mat.delete();
  }
});
