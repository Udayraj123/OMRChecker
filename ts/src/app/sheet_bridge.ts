// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Bridge from one folder's template.json and config.json to the sheet chain: decodes each sheet,
// runs the template-driven chain, and turns its answers into the SheetOutcome that folder_run.ts
// writes. Python: process_sheet_with_template and entry.py append_row. The score is 0 without
// evaluation.json, and the E1 subset of evaluation.json otherwise (scorerFrom).

import type { Thresholding } from "../algorithm/template/detection/bubbles_threshold/bubble_stage.js";
import type { Mat, OpenCv } from "../runtime/cv2_shim.js";
import {
  resolve_question_delta,
  expand_fields,
  parse_mark,
  section_index_for,
  sheet_explanation,
} from "../algorithm/evaluation/sheet_scoring.gen.js";
import { float_repr, require_index } from "../runtime/py_runtime.js";
import { greyPngWarning } from "../runtime/grey_read_warning.js";
import { readAnswerKeyCsv as parseAnswerKeyCsv } from "../runtime/pandas_csv_shim.js";
import type { FolderSink, FolderSource } from "./folder_source.js";
import { SheetDetectionError } from "../processors/exceptions.js";
import {
  runFolderSheets,
  type FolderRunOptions,
  type FolderRunReport,
  type SheetOutcome,
} from "./folder_run.js";
import {
  loadValidatedLayout,
  type BubbleFieldType,
  type TemplateField,
  type TemplateJson,
  type ValidatedLayout,
} from "../algorithm/template/layout/template_loader.js";
import {
  answersFromTemplateSheet,
  MarkerNotFoundError,
  sheetSpecFrom,
  type SheetTemplate,
  type TemplateSheetAnswers,
  type TemplateSheetSpec,
} from "../algorithm/template/template_sheet.js";

// Decodes an encoded image (PNG, JPEG or WebP) to the gray Mat the chain reads: IMREAD_GRAYSCALE, or
// IMREAD_COLOR then BGR2GRAY when the folder's colored_outputs_enabled is set.
export type GrayDecoder = (bytes: Uint8Array, name: string) => Promise<Mat>;

// Python: config.json `thresholding` overrides the defaults key by key (flat map, so a shallow merge
// is the same as Python's deep merge).
export function thresholdingFrom(
  defaults: Thresholding,
  config: { thresholding?: Partial<Thresholding> } | null,
): Thresholding {
  return { ...defaults, ...(config?.thresholding ?? {}) };
}

// Python: outputs.filter_out_multimarked_files, false when config.json does not set it.
export function filterOutMultiMarkedFrom(
  config: { outputs?: { filter_out_multimarked_files?: boolean } } | null,
): boolean {
  return config?.outputs?.filter_out_multimarked_files === true;
}

// The parts of evaluation.json the port reads.
export interface MarkingSchemeJson {
  correct?: string | number;
  incorrect?: string | number;
  unmarked?: string | number;
  questions?: string[];
  marking?: {
    correct: string | number;
    incorrect: string | number;
    unmarked: string | number;
  };
  marking_type?: string;
}

export interface EvaluationJson {
  source_type: string;
  options: {
    questions_in_order?: string[];
    answers_in_order?: unknown[];
    answer_key_csv_path?: string;
  };
  marking_schemes: Record<string, MarkingSchemeJson>;
  conditional_sets?: unknown;
  outputs_configuration?: { should_export_explanation_csv?: boolean };
}

export interface SheetScore {
  score: string;
  // Python: ScoringExplanation rows (header first), only when should_export_explanation_csv is on.
  explanationRows: string[][] | null;
}

export type SheetScorer = (columns: Map<string, string>) => SheetScore;

const DEFAULT_SCHEME = "DEFAULT";

function marksOf(scheme: MarkingSchemeJson): number[] {
  const source = scheme.marking ?? scheme;
  return [source.correct, source.incorrect, source.unmarked].map((value) => {
    if (value === undefined) {
      throw new Error("marking scheme is missing a verdict mark");
    }
    return parse_mark(String(value));
  });
}

// Python: AnswerMatcher.get_answer_type. A standard answer is a string, a multiple-correct answer a
// list of two or more strings, and a weighted answer a list of [answer, score] pairs. Returns the
// allowed answers per question and the weights of weighted questions (empty for the other two).
export interface AnswerItems {
  allowed: string[][];
  weights: number[][];
  hasWeighted: boolean;
}

function isNonEmptyString(value: unknown): value is string {
  return typeof value === "string" && value.length > 0;
}

export function answerItemsFrom(answersInOrder: unknown[]): AnswerItems {
  const allowed: string[][] = [];
  const weights: number[][] = [];
  for (const answer of answersInOrder) {
    if (isNonEmptyString(answer)) {
      allowed.push([answer]);
      weights.push([]);
    } else if (
      Array.isArray(answer) &&
      answer.every(isNonEmptyString) &&
      answer.length >= 2
    ) {
      allowed.push(answer);
      weights.push([]);
    } else if (Array.isArray(answer) && answer.length >= 1 && answer.every(isPair)) {
      const answers = answer.map((pair) => pair[0]);
      if (new Set(answers).size !== answers.length) {
        throw new Error("a weighted answer key repeats an allowed answer (not ported)");
      }
      allowed.push(answers);
      weights.push(answer.map((pair) => parse_mark(String(pair[1]))));
    } else {
      throw new Error(
        `answer item ${JSON.stringify(answer)} is not a standard, multiple-correct or weighted answer`,
      );
    }
  }
  return {
    allowed,
    weights,
    hasWeighted: weights.some((item) => item.length > 0),
  };
}

// A [answer, score] pair of a weighted answer: a non-empty answer and a string or number score.
function isPair(value: unknown): value is [string, string | number] {
  return (
    Array.isArray(value) &&
    value.length === 2 &&
    isNonEmptyString(value[0]) &&
    (typeof value[1] === "string" || typeof value[1] === "number")
  );
}

// Python: evaluation_meta adds each delta to a running score, and that is the Results CSV value.
// sum() differs from it in the last bit for some sheets, so the running total is kept here.
function csvScore(deltas: number[]): number {
  let score = 0;
  for (const delta of deltas) {
    score += delta;
  }
  return score;
}

// Python: EvaluationConfigForSet and get_sheet_score for the port's subset: a local key with standard,
// multiple-correct or weighted answers, default and section marks. Refused, not scored as if absent:
// conditional sets, csv and image keys, and streak marking.
// Python: read_csv_answer_key (pandas, no header). The reader is the shared pandas shim, so its
// three-field index quirk and its answer parsing match Python.
export function csvAnswerKey(text: string): {
  questions: string[];
  answers: unknown[];
} {
  return parseAnswerKeyCsv(text);
}

// Python: EvaluationConfigForSet reads answer_key_csv_path relative to the sample folder. A missing
// csv is refused here; Python's fallback to an answer key image is not ported.
async function readAnswerKeyCsv(
  source: FolderSource,
  evaluation: EvaluationJson,
): Promise<string> {
  const path = evaluation.options.answer_key_csv_path;
  if (path === undefined) {
    throw new Error("csv answer key has no answer_key_csv_path");
  }
  let bytes: Uint8Array;
  try {
    bytes = await source.readFile(path);
  } catch {
    throw new Error(
      `answer key csv not found at '${path}' (image fallback not ported)`,
    );
  }
  return new TextDecoder().decode(bytes);
}

export function scorerFrom(
  evaluation: EvaluationJson | null,
  emptyValue: string,
  answerKeyCsv: string | null = null,
): SheetScorer | null {
  if (evaluation === null) {
    return null;
  }
  if (evaluation.source_type !== "local" && evaluation.source_type !== "csv") {
    throw new Error(
      `evaluation source_type '${evaluation.source_type}' is not ported yet (csv and image keys)`,
    );
  }
  if (evaluation.conditional_sets !== undefined) {
    throw new Error("evaluation conditional_sets are not ported yet");
  }
  const schemes = evaluation.marking_schemes;
  for (const [key, scheme] of Object.entries(schemes)) {
    if (scheme.marking_type !== undefined && scheme.marking_type !== "default") {
      throw new Error(`marking_type of ${key} is not ported yet (streaks)`);
    }
  }
  let questionLabels: string[];
  let answersInOrder: unknown[];
  if (evaluation.source_type === "csv") {
    if (answerKeyCsv === null) {
      throw new Error("answer key csv is needed for a csv answer key");
    }
    const key = csvAnswerKey(answerKeyCsv);
    questionLabels = key.questions;
    answersInOrder = key.answers;
  } else {
    if (
      evaluation.options.questions_in_order === undefined ||
      evaluation.options.answers_in_order === undefined
    ) {
      throw new Error("local answer key needs questions_in_order and answers_in_order");
    }
    questionLabels = expand_fields(evaluation.options.questions_in_order);
    answersInOrder = evaluation.options.answers_in_order;
  }
  const items = answerItemsFrom(answersInOrder);
  const questions = questionLabels;
  if (questions.length !== items.allowed.length) {
    throw new Error("questions_in_order and answers_in_order differ in length");
  }
  const sectionKeys = Object.keys(schemes).filter((key) => key !== DEFAULT_SCHEME);
  const defaultScheme = schemes[DEFAULT_SCHEME];
  if (defaultScheme === undefined) {
    throw new Error("marking_schemes has no DEFAULT scheme");
  }
  const sectionQuestions: string[][] = [
    [],
    ...sectionKeys.map((key) => {
      const questionsOfSection = schemes[key]?.questions;
      if (questionsOfSection === undefined) {
        throw new Error(`marking scheme ${key} has no questions`);
      }
      return expand_fields(questionsOfSection);
    }),
  ];
  const sectionMarks = [
    marksOf(defaultScheme),
    ...sectionKeys.map((key) => marksOf(schemes[key] ?? {})),
  ];
  const exportExplanation =
    evaluation.outputs_configuration?.should_export_explanation_csv === true;
  const sectionKeysWithDefault = [DEFAULT_SCHEME, ...sectionKeys];
  // Python: a weighted answer also sets has_custom_marking (evaluation_config_for_set.py).
  const hasCustomMarking = sectionKeys.length > 0 || items.hasWeighted;
  return (columns) => {
    const marked = questions.map((question) => {
      const value = columns.get(question);
      if (value === undefined) {
        throw new Error(`no answer for question ${question}`);
      }
      return value;
    });
    const deltas = questions.map((question, index) =>
      resolve_question_delta(
        require_index(items.allowed, index),
        require_index(items.weights, index),
        require_index(marked, index),
        emptyValue,
        require_index(sectionMarks, section_index_for(question, sectionQuestions)),
      ),
    );
    const score = float_repr(csvScore(deltas));
    const explanationRows = exportExplanation
      ? sheet_explanation(
          questions,
          items.allowed,
          items.weights,
          marked,
          emptyValue,
          sectionQuestions,
          sectionKeysWithDefault,
          sectionMarks,
          hasCustomMarking,
        )
      : null;
    return { score, explanationRows };
  };
}

// Python: is_multi_marked is set when any field is multi-marked; is_identifier_multi_marked when a
// multi-marked field belongs to a block that disallows multi-marks (template.py read_response_flags).
export function outcomeFromAnswers(
  answers: TemplateSheetAnswers,
  fields: TemplateField[],
  responseColumns: string[],
): SheetOutcome {
  const allowMultiMarked = new Map(
    fields.map((field) => [field.label, field.allowMultiMarked]),
  );
  const multiMarkedLabels = answers.decisions.fields
    .filter((field) => field.is_multi_marked)
    .map((field) => field.label);
  const response = responseColumns.map((column) => {
    const value = answers.columns.get(column);
    if (value === undefined) {
      throw new Error(`output column ${column} has no answer`);
    }
    return value;
  });
  return {
    noMarker: false,
    identifierMultiMarked: multiMarkedLabels.some(
      (label) => allowMultiMarked.get(label) === false,
    ),
    multiMarked: multiMarkedLabels.length > 0,
    score: "0",
    response,
    fieldMeans: answers.fieldMeans,
    explanationRows: null,
  };
}

// Python: any SheetDetectionError (no page, no marker) ends the sheet with NO_MARKER_ERR, which routes
// it to Errors with NA scores and empty answers (process_sheet.py, entry.py record_sheet_row).
function noMarkerOutcome(responseColumns: string[]): SheetOutcome {
  return {
    noMarker: true,
    identifierMultiMarked: false,
    multiMarked: false,
    score: "NA",
    response: responseColumns.map(() => ""),
    explanationRows: null,
  };
}

export interface TemplateFolder {
  template: TemplateJson & SheetTemplate;
  thresholding: Thresholding;
  filterOutMultiMarked: boolean;
  // Python: outputs.colored_outputs_enabled. The decoder must read the sheets in this mode (read_image_util).
  coloredOutputsEnabled: boolean;
  evaluation: EvaluationJson | null;
  // Reference images by the name the template gives them (CropOnMarkers referenceImage).
  references: Map<string, Uint8Array>;
  builtinTypes: Record<string, BubbleFieldType>;
  hourLabel: string;
  // Python: should_explain_scoring prints the table per sheet; here it goes to console.table.
  logExplanation?: boolean;
}

// Header-first rows become one record per sheet row, the shape console.table prints as columns.
export function explanationRecords(rows: string[][]): Record<string, string>[] {
  const [header, ...body] = rows;
  if (header === undefined) {
    return [];
  }
  return body.map((row) => {
    if (row.length !== header.length) {
      throw new Error(
        `explanation row has ${row.length} cells, header has ${header.length}`,
      );
    }
    const record: Record<string, string> = {};
    header.forEach((name, index) => {
      record[name] = row[index] ?? "";
    });
    return record;
  });
}

interface SheetContext {
  cv: OpenCv;
  coloredOutputsEnabled: boolean;
  layout: ValidatedLayout;
  spec: TemplateSheetSpec;
  references: Map<string, Mat>;
  responseColumns: string[];
  scorer: SheetScorer | null;
  logExplanation: boolean;
}

async function decodeReferences(
  decodeGray: GrayDecoder,
  references: Map<string, Uint8Array>,
): Promise<Map<string, Mat>> {
  const decoded = new Map<string, Mat>();
  for (const [name, bytes] of references) {
    decoded.set(name, await decodeGray(bytes, name));
  }
  return decoded;
}

async function processSheet(
  context: SheetContext,
  decodeGray: GrayDecoder,
  fileName: string,
  bytes: Uint8Array,
): Promise<SheetOutcome> {
  const warning = greyPngWarning(bytes, context.coloredOutputsEnabled);
  if (warning !== null) {
    console.warn(`${fileName}: ${warning}`);
  }
  const raw = await decodeGray(bytes, fileName);
  try {
    const answers = answersFromTemplateSheet(
      context.cv,
      raw,
      context.layout,
      context.spec,
      context.references,
    );
    const outcome = outcomeFromAnswers(
      answers,
      context.layout.fields,
      context.responseColumns,
    );
    if (context.scorer !== null) {
      const scored = context.scorer(answers.columns);
      outcome.score = scored.score;
      outcome.explanationRows = scored.explanationRows;
      if (context.logExplanation && scored.explanationRows !== null) {
        console.log(`Scoring explanation for ${fileName}`);
        console.table(explanationRecords(scored.explanationRows));
      }
    }
    return outcome;
  } catch (error) {
    if (error instanceof SheetDetectionError || error instanceof MarkerNotFoundError) {
      return noMarkerOutcome(context.responseColumns);
    }
    throw error;
  } finally {
    raw.delete();
  }
}

// Runs one folder: writes the three headers when missing, then appends each sheet's row in order.
export async function runTemplateFolder(
  cv: OpenCv,
  source: FolderSource,
  sink: FolderSink,
  folder: TemplateFolder,
  decodeGray: GrayDecoder,
): Promise<FolderRunReport> {
  const layout = loadValidatedLayout(folder.template, folder.builtinTypes);
  const responseColumns = layout.responseColumns;
  const answerKeyCsv =
    folder.evaluation !== null && folder.evaluation.source_type === "csv"
      ? await readAnswerKeyCsv(source, folder.evaluation)
      : null;
  const scorer = scorerFrom(
    folder.evaluation,
    folder.template.emptyValue ?? "",
    answerKeyCsv,
  );
  const spec = sheetSpecFrom(folder.template, folder.thresholding);
  const references = await decodeReferences(decodeGray, folder.references);
  try {
    const context: SheetContext = {
      cv,
      coloredOutputsEnabled: folder.coloredOutputsEnabled,
      layout,
      spec,
      references,
      responseColumns,
      scorer,
      logExplanation: folder.logExplanation === true,
    };
    const options: FolderRunOptions = {
      responseColumns,
      hourLabel: folder.hourLabel,
      filterOutMultiMarked: folder.filterOutMultiMarked,
    };
    return await runFolderSheets(source, sink, options, (fileName, bytes) =>
      processSheet(context, decodeGray, fileName, bytes),
    );
  } finally {
    for (const reference of references.values()) {
      reference.delete();
    }
  }
}
