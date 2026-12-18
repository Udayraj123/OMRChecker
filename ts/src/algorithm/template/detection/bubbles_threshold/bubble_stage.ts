// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Bubble means come from OpenCV.js (D18); sheet decisions come from the generated PassPlan schedule.

import type { Mat } from "../../../../runtime/cv2_shim.js";
import { BubblesFieldDetection } from "./bubble_field_detection.gen.js";
import { schedule_bubble_sheet } from "./bubble_pass_schedule.gen.js";
import { sheet_thresholding_from } from "./interpretation_pass.gen.js";
import { FieldMeans, type SheetDecisions } from "./sheet_decisions.gen.js";

export interface BubbleBox {
  value: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface FieldInput {
  label: string;
  bubbles: BubbleBox[];
}

// Config thresholding keys (src/schemas/defaults/config.py); resolved by sheet_thresholding_from.
export type Thresholding = Record<string, unknown>;

export type { SheetDecisions };

export interface FieldMeansInput {
  label: string;
  values: string[];
  means: number[];
}

// The generated BubblesFieldDetection.read_bubble_mean_value (bubble_field_detection.py) reads the
// rectangle and its mean; this adapter gives it the scan box's dimensions and shifted position.
export function bubbleMean(gray: Mat, box: BubbleBox): number {
  const unitBubble = {
    bubble_dimensions: [box.w, box.h] as [number, number],
    get_shifted_position: (): [number, number] => [box.x, box.y],
  };
  return BubblesFieldDetection.read_bubble_mean_value(unitBubble, gray).mean_value;
}

export function decideSheet(
  fields: FieldMeansInput[],
  thresholding: Thresholding,
  emptyValue = "",
): SheetDecisions {
  const means = fields.map(
    (field) => new FieldMeans(field.label, field.values, field.means),
  );
  return schedule_bubble_sheet(means, sheet_thresholding_from(thresholding), emptyValue)
    .decisions;
}
