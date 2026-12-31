// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Replays the matplotlib oracle (fixtures/threshold_plot_cases.json, written by
// src/tests/port/threshold_plot_fixture.py) through thresholdChartConfig.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { test } from "node:test";

import {
  meanPlotConfig,
  plotItemsOf,
  thresholdChartConfig,
  thresholdFromMeans,
  type PlotField,
  type ThresholdChartConfig,
} from "./threshold_chart.js";
import { tsRoot } from "../testing/paths.js";

interface Case {
  input: {
    title: string;
    threshold: number;
    debugThreshold: number;
    items: [string, string, number][];
  };
  expected: ThresholdChartConfig;
}

interface Fixture {
  cases: Case[];
}

const fixture: Fixture = JSON.parse(
  readFileSync(resolve(tsRoot, "fixtures/threshold_plot_cases.json"), "utf8"),
) as Fixture;

void test("the chart config matches matplotlib after plot_global_threshold", () => {
  assert.ok(fixture.cases.length >= 2, "the oracle has the sample cases");
  for (const item of fixture.cases) {
    const config = thresholdChartConfig({
      title: item.input.title,
      threshold: item.input.threshold,
      debugThreshold: item.input.debugThreshold,
      items: item.input.items.map(([name, binName, mean]) => ({
        name,
        binName,
        mean,
      })),
    });
    assert.deepEqual(config, item.expected, item.input.title);
  }
});

interface SampleCall {
  title: string;
  items: { name: string; binName: string; mean: number }[];
  threshold: number;
  debugThreshold: number;
  thresholdCall: {
    values: number[];
    pageThreshold: number;
    minJump: number;
    jumpDelta: number;
    looseness: number | null;
    threshold: number;
    debugThreshold: number;
  };
}

const sampleCalls = (
  JSON.parse(
    readFileSync(resolve(tsRoot, "fixtures/threshold_plot_cases.json"), "utf8"),
  ) as { sampleCalls: SampleCall[] }
).sampleCalls;

// The fields of a sheet, as the pipeline holds them: a label, the bubble values and one mean per bubble.
function fieldsOf(items: SampleCall["items"]): PlotField[] {
  const fields: PlotField[] = [];
  for (const item of items) {
    const current = fields[fields.length - 1];
    const value = item.name.slice(item.binName.length + 1);
    if (current?.label === item.binName) {
      current.values.push(value);
      current.means.push(item.mean);
    } else {
      fields.push({ label: item.binName, values: [value], means: [item.mean] });
    }
  }
  return fields;
}

void test("plot items are named field_value and binned by field, in pipeline order (Python item_reference)", () => {
  assert.ok(sampleCalls.length === 2, "both plot calls of sample 1 are recorded");
  for (const call of sampleCalls) {
    if (call.title.startsWith("Mean")) {
      assert.deepEqual(plotItemsOf(fieldsOf(call.items)), call.items, call.title);
    } else {
      // The std-dev plot holds one item per field, named by its label (field_base.py).
      assert.ok(
        call.items.every((item) => item.name === item.binName),
        call.title,
      );
    }
  }
});

void test("global_threshold on the recorded means gives the thresholds Python plotted", () => {
  for (const call of sampleCalls) {
    const spec = call.thresholdCall;
    const result = thresholdFromMeans(
      spec.values,
      spec.pageThreshold,
      spec.minJump,
      spec.jumpDelta,
      spec.looseness ?? undefined,
    );
    assert.equal(result.threshold, spec.threshold, call.title);
    assert.equal(result.debugThreshold, spec.debugThreshold, call.title);
    assert.equal(result.threshold, call.threshold, call.title);
    assert.equal(result.debugThreshold, call.debugThreshold, call.title);
  }
});

void test("the mean plot config from the sheet's fields and default thresholding matches the recorded plot", () => {
  const recorded = sampleCalls.find((call) => call.title.startsWith("Mean"));
  assert.ok(recorded, "the mean plot of sample 1 is recorded");
  const config = meanPlotConfig(fieldsOf(recorded.items), {});
  assert.equal(config.lines[0]?.y, recorded.threshold);
  assert.equal(config.lines[1]?.y, recorded.debugThreshold);
  const byMean = [...recorded.items].sort((a, b) => a.mean - b.mean);
  assert.deepEqual(
    config.barLabels,
    byMean.map((item) => item.name),
  );
  assert.deepEqual(
    config.bars,
    byMean.map((item) => item.mean),
  );
});
