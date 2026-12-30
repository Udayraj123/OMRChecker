// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// The golden text is the same string as src/tests/core/test_run_metrics.py (GOLDEN_TEXT).
import assert from "node:assert/strict";
import { test } from "node:test";

import { RunMetrics } from "./run_metrics.js";

const GOLDEN_TEXT = `# HELP omr_run_sheets_planned Sheets planned for the current run.
# TYPE omr_run_sheets_planned gauge
omr_run_sheets_planned 4
# HELP omr_run_active 1 while a directory run is in progress.
# TYPE omr_run_active gauge
omr_run_active 1
# HELP omr_sheets_in_flight Sheets being processed now.
# TYPE omr_sheets_in_flight gauge
omr_sheets_in_flight 1
# HELP omr_sheets_processed_total Sheets finished, by destination.
# TYPE omr_sheets_processed_total counter
omr_sheets_processed_total{destination="Results"} 1
omr_sheets_processed_total{destination="MultiMarked"} 1
omr_sheets_processed_total{destination="Errors"} 1
# HELP omr_sheet_duration_seconds Wall time to process one sheet.
# TYPE omr_sheet_duration_seconds histogram
omr_sheet_duration_seconds_bucket{le="0.05"} 1
omr_sheet_duration_seconds_bucket{le="0.1"} 1
omr_sheet_duration_seconds_bucket{le="0.25"} 1
omr_sheet_duration_seconds_bucket{le="0.5"} 2
omr_sheet_duration_seconds_bucket{le="1"} 2
omr_sheet_duration_seconds_bucket{le="2.5"} 2
omr_sheet_duration_seconds_bucket{le="5"} 2
omr_sheet_duration_seconds_bucket{le="10"} 2
omr_sheet_duration_seconds_bucket{le="+Inf"} 3
omr_sheet_duration_seconds_sum 12.530000
omr_sheet_duration_seconds_count 3
`;

function scriptedRun(): RunMetrics {
  const metrics = new RunMetrics();
  metrics.resetRun(4);
  for (const [destination, seconds] of [
    ["Results", 0.03],
    ["MultiMarked", 0.5],
    ["Errors", 12.0],
  ] as const) {
    metrics.updateSheetStarted();
    metrics.updateSheetFinished(destination, seconds);
  }
  metrics.updateSheetStarted();
  return metrics;
}

void test("renders the same Prometheus text as the Python registry", () => {
  assert.equal(scriptedRun().renderPrometheus(), GOLDEN_TEXT);
});

void test("snapshot is plain data for the run summary", () => {
  assert.deepEqual(scriptedRun().getSnapshot(), {
    sheets_planned: 4,
    sheets_processed: { Results: 1, MultiMarked: 1, Errors: 1 },
    in_flight: 1,
    duration_seconds: { sum: 12.53, count: 3 },
  });
});

void test("resetRun resets the per-run counts", () => {
  const metrics = scriptedRun();
  metrics.resetRun(2);
  const text = metrics.renderPrometheus();
  assert.ok(text.includes("omr_run_sheets_planned 2\n"));
  assert.ok(text.includes('omr_sheets_processed_total{destination="Results"} 0\n'));
  assert.ok(text.includes("omr_sheet_duration_seconds_count 0\n"));
});

void test("subscribers hear every change until they unsubscribe", () => {
  const metrics = new RunMetrics();
  let calls = 0;
  const stop = metrics.subscribe(() => {
    calls += 1;
  });
  metrics.resetRun(1);
  metrics.updateSheetStarted();
  metrics.updateSheetFinished("Results", 0.2);
  assert.equal(calls, 3);
  stop();
  metrics.closeRun();
  assert.equal(calls, 3);
});

void test("a duration exactly on a bound falls into that bucket, as bisect_left does", () => {
  const metrics = new RunMetrics();
  metrics.resetRun(1);
  metrics.updateSheetFinished("Results", 0.25);
  assert.ok(
    metrics
      .renderPrometheus()
      .includes('omr_sheet_duration_seconds_bucket{le="0.1"} 0\n'),
  );
  assert.ok(
    metrics
      .renderPrometheus()
      .includes('omr_sheet_duration_seconds_bucket{le="0.25"} 1\n'),
  );
});
