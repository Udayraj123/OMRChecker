// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Shared replay logic: loads recorded Python calls and compares each TS result exactly.
// Used by replay.test.ts (the gate) and scripts/replay_report.mjs (the chart).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { gunzipSync } from "node:zlib";

import * as targets from "../index.gen.js";
import { tsRoot } from "./paths.js";

// Sample-run calls first, then synthetic cases, then dispatch and geometry cases.
export const fixturePaths = [
  resolve(tsRoot, "fixtures/threshold_calls.jsonl.gz"),
  resolve(tsRoot, "fixtures/threshold_synthetic.jsonl.gz"),
  resolve(tsRoot, "fixtures/dispatch_cases.jsonl"),
  resolve(tsRoot, "fixtures/geometry_cases.jsonl"),
];

export interface RecordedCall {
  function: string;
  args: unknown[];
  result: unknown;
}

export interface ReplayOutcome {
  function: string;
  args: unknown[];
  expected: unknown;
  actual: unknown;
  ok: boolean;
  microseconds: number;
}

type Replayable = (...args: unknown[]) => unknown;

function readFixtureText(path: string): string {
  const raw = readFileSync(path);
  return (path.endsWith(".gz") ? gunzipSync(raw) : raw).toString("utf8");
}

// Functions that take and return OpenCV Mats. Their recorded arguments are pixel lists, which this
// replay cannot turn into Mats; the sample gate (template_sheet.test.ts) replays them end to end.
export const MAT_VALUED_FUNCTIONS: ReadonlySet<string> = new Set([
  "prepare_scan_image",
  "normalize_scan",
  "erode_by_five",
  "normalize_marker",
  "prepare_marker",
  "crop_box",
  "best_marker_match",
  "resize_image",
  "normalize_image",
  "adjust_gamma",
  "copy_make_border_constant",
  "morph_line_zone",
  "pad_image_from_center",
  "rotate_image",
  "rotate_keep_shape",
  "find_canny_corners",
  "patch_corners_for_scanner",
  "overlay_image",
  "extract_contours_from_find_result",
]);

export function loadCalls(paths: string[]): RecordedCall[] {
  return paths.flatMap((path) =>
    readFixtureText(path)
      .split("\n")
      .filter((line) => line.trim() !== "")
      .map((line) => JSON.parse(line) as RecordedCall),
  );
}

function exportFor(name: string): Replayable {
  const exported = (targets as unknown as Record<string, Replayable | undefined>)[name];
  assert.ok(exported, `no generated export for ${name}`);
  return exported;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

// Arrays and objects compare element by element; leaves compare with Object.is (so -0 matters).
export function exactEqual(actual: unknown, expected: unknown): boolean {
  if (Array.isArray(expected)) {
    return (
      Array.isArray(actual) &&
      actual.length === expected.length &&
      expected.every((item, index) => exactEqual(actual[index], item))
    );
  }
  if (isRecord(expected)) {
    return (
      isRecord(actual) &&
      Object.entries(expected).every(([key, value]) => exactEqual(actual[key], value))
    );
  }
  return Object.is(actual, expected);
}

// Dataclass results are objects and compare per field; lists and scalars compare as a whole.
function matches(actual: unknown, expected: unknown): boolean {
  if (!isRecord(expected) || Array.isArray(expected)) {
    return exactEqual(actual, expected);
  }
  const fields = actual as Record<string, unknown>;
  return Object.entries(expected).every(([field, value]) =>
    exactEqual(fields[field], value),
  );
}

export function replayCall(call: RecordedCall): ReplayOutcome {
  const invoke = exportFor(call.function);
  const started = performance.now();
  const actual = invoke(...call.args);
  const microseconds = (performance.now() - started) * 1000;
  return {
    function: call.function,
    args: call.args,
    expected: call.result,
    actual,
    ok: matches(actual, call.result),
    microseconds,
  };
}

export function describeMismatch(outcome: ReplayOutcome): string {
  const label = `${outcome.function}(${JSON.stringify(outcome.args)})`;
  return `${label}: python=${JSON.stringify(outcome.expected)} ts=${JSON.stringify(outcome.actual)}`;
}
