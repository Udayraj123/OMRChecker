// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Chart config for the global threshold debug plot. Python draws it with matplotlib (debug only, never
// ported); this builds the same deterministic parts (bar order, y-range, natural legend order, threshold
// lines) for Chart.js. The oracle is fixtures/threshold_plot_cases.json.

import { global_threshold } from "../algorithm/template/detection/bubbles_threshold/thresholds.gen.js";
import {
  FALLBACK_LOOSENESS,
  sheet_thresholding_from,
} from "../algorithm/template/detection/bubbles_threshold/interpretation_pass.gen.js";

export interface ThresholdItem {
  name: string;
  binName: string;
  mean: number;
}

// One field of the sheet as the pipeline holds it: a label, its bubble values and one mean per bubble.
export interface PlotField {
  label: string;
  values: string[];
  means: number[];
}

// Python: a bubble's plot item is named "<field label>_<bubble value>" and binned by its field label
// (layout/field/bubble_field.py). Fields keep their pipeline order, bubbles keep theirs.
export function plotItemsOf(fields: PlotField[]): ThresholdItem[] {
  return fields.flatMap((field) => {
    if (field.means.length !== field.values.length) {
      throw new Error(
        `field ${field.label} has ${field.values.length} bubbles and ${field.means.length} means`,
      );
    }
    return field.values.map((value, index) => ({
      name: `${field.label}_${value}`,
      binName: field.label,
      mean: field.means[index] ?? 0,
    }));
  });
}

// Python: global_threshold(means, page, min_jump, jump_delta[, looseness]) as the debug plot calls it.
export function thresholdFromMeans(
  means: number[],
  pageThreshold: number,
  minJump: number,
  jumpDelta: number,
  looseness?: number,
): { threshold: number; debugThreshold: number } {
  const result = global_threshold(means, pageThreshold, minJump, jumpDelta, looseness);
  return { threshold: result.threshold, debugThreshold: result.debug_threshold };
}

export interface ThresholdChartInput {
  items: ThresholdItem[];
  title: string;
  threshold: number;
  debugThreshold: number;
}

export interface ThresholdChartConfig {
  title: string;
  bars: number[];
  barLabels: string[];
  ylim: [number, number];
  legendLabels: string[];
  lines: { label: string; y: number }[];
}

// Python: plot_global_threshold. Bars are sorted by mean; the y-range is the mean range widened by 10%
// on each side and rounded up; the legend uses a natural sort of the item names.
export function thresholdChartConfig(input: ThresholdChartInput): ThresholdChartConfig {
  if (input.items.length === 0) {
    throw new Error("the threshold chart needs at least one item");
  }
  const plotItems = [...input.items].sort((a, b) => a.mean - b.mean);
  const values = plotItems.map((item) => item.mean);
  const low = Math.min(...values);
  const high = Math.max(...values);
  const marginFactor = 0.1;
  const margin = marginFactor * (high - low);
  const legendLabels = [...new Set(plotItems.map((item) => item.name))].sort((a, b) =>
    compareNatural(a, b),
  );
  return {
    title: input.title,
    bars: values,
    barLabels: plotItems.map((item) => item.name),
    ylim: [Math.ceil(low - margin), Math.ceil(high + margin)],
    legendLabels,
    lines: [
      { label: "Global Threshold", y: input.threshold },
      { label: "THR2 Line", y: input.debugThreshold },
    ],
  };
}

// Python: re.split("(\\d+)") with int for digit runs and lower() for text. Digit runs land on odd
// indices of the split, so comparing by position compares like with like.
function naturalKey(label: string): (string | number)[] {
  return label
    .split(/(\d+)/)
    .map((token, index) => (index % 2 === 1 ? Number(token) : token.toLowerCase()));
}

function compareNatural(a: string, b: string): number {
  const keyA = naturalKey(a);
  const keyB = naturalKey(b);
  for (let index = 0; index < Math.min(keyA.length, keyB.length); index += 1) {
    const left = keyA[index];
    const right = keyB[index];
    if (typeof left === "number" && typeof right === "number") {
      if (left !== right) {
        return left < right ? -1 : 1;
      }
    } else if (typeof left === "string" && typeof right === "string") {
      if (left !== right) {
        return left < right ? -1 : 1;
      }
    } else {
      throw new Error("natural keys of different kinds cannot be compared");
    }
  }
  return keyA.length - keyB.length;
}

// Python: get_fallback_threshold's debug plot, "Mean Intensity Barplot": the global threshold of the bubble
// means, with the sheet's thresholding and the fallback looseness.
export function meanPlotConfig(
  fields: PlotField[],
  thresholding: Record<string, unknown>,
): ThresholdChartConfig {
  const items = plotItemsOf(fields);
  const sheet = sheet_thresholding_from(thresholding);
  const { threshold, debugThreshold } = thresholdFromMeans(
    items.map((item) => item.mean),
    sheet.global_page_threshold,
    sheet.min_jump,
    sheet.jump_delta,
    FALLBACK_LOOSENESS,
  );
  return thresholdChartConfig({
    items,
    title: "Mean Intensity Barplot",
    threshold,
    debugThreshold,
  });
}
