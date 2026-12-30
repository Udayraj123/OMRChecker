// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Builds bubble geometry from template.json for BUBBLES_THRESHOLD blocks. Hand-written
// composition of the generated field-string parser and layout geometry; gated by
// template_loader.test.ts against the Python layout for sample 1.

import {
  expand_field_range,
  split_field_range,
} from "../../../utils/field_string.gen.js";
import { openTemplateWithDefaults } from "../../../schemas/template_schema.js";
import { sorted } from "../../../runtime/py_runtime.js";
import { non_custom_labels } from "./custom_columns.gen.js";
import { missing_output_columns, sorted_output_columns } from "./output_columns.gen.js";
import {
  compute_bubble_origins,
  compute_scan_box_origin,
  compute_field_origins,
  compute_scan_zone_corners,
  LayoutPoint,
} from "./layout_geometry.gen.js";
import { corners_to_lists } from "../../../utils/corner_geometry.gen.js";
import type { TextDetectionType, TextFieldBox } from "../text_field.js";

export interface BubbleFieldType {
  bubbleValues: string[];
  direction: string;
}

export interface FieldBlockJson {
  fieldDetectionType: string;
  bubbleFieldType: string;
  fieldLabels: string[];
  bubblesGap: number;
  labelsGap: number;
  origin: [number, number];
  allowMultiMarked?: boolean;
  scanZone?: ScanZoneJson;
}

export interface ScanZoneJson {
  dimensions: [number, number];
  margins: { top: number; bottom: number; left: number; right: number };
}

export interface OutputColumnsJson {
  customOrder?: string[];
  sortType?: string;
  sortOrder?: string;
}

export interface TemplateJson {
  bubbleDimensions: [number, number];
  customLabels?: Record<string, string[]>;
  customBubbleFieldTypes?: Record<string, BubbleFieldType>;
  emptyValue?: string;
  outputColumns?: OutputColumnsJson;
  fieldBlocks: Record<string, FieldBlockJson>;
}

export interface BubbleBox {
  value: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface TemplateField {
  label: string;
  bubbles: BubbleBox[];
  // Python: field_block.allow_multi_marked; a multi-marked field of a block that disallows it is an identifier error.
  allowMultiMarked: boolean;
}

const BUBBLES_THRESHOLD = "BUBBLES_THRESHOLD";
const TEXT_DETECTION_TYPES: readonly string[] = ["OCR", "BARCODE_QR"];

// Python parse_fields: each entry expands to labels, and no label may repeat across entries.
export function expandFieldLabels(fieldStrings: string[]): string[] {
  const labels: string[] = [];
  const seen = new Set<string>();
  for (const fieldString of fieldStrings) {
    const parsed = split_field_range(fieldString);
    if (parsed.status === "malformed") {
      throw new Error(`Malformed range in fields string: '${fieldString}'`);
    }
    if (parsed.status === "reversed") {
      throw new Error(
        `Invalid range in fields string: '${fieldString}', start: ${parsed.start} is not less than end: ${parsed.end}`,
      );
    }
    const entryLabels = expand_field_range(parsed);
    for (const label of entryLabels) {
      if (seen.has(label)) {
        throw new Error(
          `Given field string '${fieldString}' has overlapping field(s) in: ${JSON.stringify(fieldStrings)}`,
        );
      }
    }
    for (const label of entryLabels) {
      seen.add(label);
      labels.push(label);
    }
  }
  return labels;
}

export function expandCustomLabels(
  customLabels: Record<string, string[]>,
): Record<string, string[]> {
  const expanded: Record<string, string[]> = {};
  for (const [name, fieldStrings] of Object.entries(customLabels)) {
    expanded[name] = expandFieldLabels(fieldStrings);
  }
  return expanded;
}

export function loadTemplateFields(
  template: TemplateJson,
  builtinTypes: Record<string, BubbleFieldType>,
): TemplateField[] {
  const bubbleTypes = { ...builtinTypes, ...template.customBubbleFieldTypes };
  const [bubbleWidth, bubbleHeight] = template.bubbleDimensions;
  const fields: TemplateField[] = [];
  for (const [blockName, block] of Object.entries(template.fieldBlocks)) {
    if (TEXT_DETECTION_TYPES.includes(block.fieldDetectionType)) {
      continue;
    }
    if (block.fieldDetectionType !== BUBBLES_THRESHOLD) {
      throw new Error(`Unsupported field detection type: ${block.fieldDetectionType}`);
    }
    const bubbleType = bubbleTypes[block.bubbleFieldType];
    if (bubbleType === undefined) {
      throw new Error(
        `Unknown bubble field type '${block.bubbleFieldType}' in ${blockName}`,
      );
    }
    const labels = expandFieldLabels(block.fieldLabels);
    const origin = new LayoutPoint(block.origin[0], block.origin[1]);
    const fieldOrigins = compute_field_origins(
      origin,
      bubbleType.direction,
      block.labelsGap,
      labels.length,
    );
    for (const [index, label] of labels.entries()) {
      const fieldOrigin = fieldOrigins.at(index);
      if (fieldOrigin === undefined) {
        throw new Error(`no origin for field ${label} in ${blockName}`);
      }
      const bubbleOrigins = compute_bubble_origins(
        fieldOrigin,
        bubbleType.direction,
        block.bubblesGap,
        bubbleType.bubbleValues.length,
      );
      const bubbles: BubbleBox[] = [];
      for (const [valueIndex, value] of bubbleType.bubbleValues.entries()) {
        const point = bubbleOrigins.at(valueIndex);
        if (point === undefined) {
          throw new Error(`no origin for bubble ${value} of ${label}`);
        }
        // Python ScanBox rounds its origin (compute_scan_box_origin) before any slicing.
        const scanOrigin = compute_scan_box_origin(point);
        bubbles.push({
          value,
          x: scanOrigin.x,
          y: scanOrigin.y,
          w: bubbleWidth,
          h: bubbleHeight,
        });
      }
      fields.push({ label, bubbles, allowMultiMarked: block.allowMultiMarked ?? true });
    }
  }
  return fields;
}

// Python TextField: one scan zone per OCR or barcode block (origin and scanZone; no label grid).
// The zone is the scan zone grown by its margins, as ShapeUtils.compute_scan_zone_rectangle returns it.
export function loadTextFields(template: TemplateJson): TextFieldBox[] {
  const boxes: TextFieldBox[] = [];
  for (const [blockName, block] of Object.entries(template.fieldBlocks)) {
    if (!TEXT_DETECTION_TYPES.includes(block.fieldDetectionType)) {
      continue;
    }
    const labels = expandFieldLabels(block.fieldLabels);
    if (labels.length !== 1) {
      throw new Error(
        `${blockName} must have exactly one field label, found ${labels.length}`,
      );
    }
    if (block.scanZone === undefined) {
      throw new Error(`${blockName} has no scanZone`);
    }
    const { dimensions, margins } = block.scanZone;
    const corners = compute_scan_zone_corners(
      new LayoutPoint(block.origin[0], block.origin[1]),
      dimensions[0],
      dimensions[1],
      margins.left,
      margins.right,
      margins.top,
      margins.bottom,
      true,
    );
    boxes.push({
      label: labels[0] ?? blockName,
      detectionType: block.fieldDetectionType as TextDetectionType,
      rectangle: corners_to_lists(corners),
    });
  }
  return boxes;
}

export interface ValidatedLayout {
  fields: TemplateField[];
  textFields: TextFieldBox[];
  customLabels: Record<string, string[]>;
  // The CSV response columns in output order (TemplateLayout.output_columns).
  responseColumns: string[];
}

// Python TemplateLayout.parse_output_columns and fill_output_columns, then validate_template_columns.
// Expects the merged template (defaults applied), and the expanded custom labels.
export function responseColumnsFrom(
  template: TemplateJson,
  fieldLabels: string[],
  customLabels: Record<string, string[]>,
): string[] {
  const output = template.outputColumns ?? {};
  const customOrder = expandFieldLabels(output.customOrder ?? []);
  const sortType = output.sortType ?? "ALPHANUMERIC";
  if (customOrder.length > 0 && sortType !== "CUSTOM") {
    throw new Error(`Invalid sort type: ${sortType} for custom columns`);
  }
  const parsedLabels = sorted(fieldLabels);
  const customColumns = Object.keys(customLabels);
  const nonCustom = sorted(non_custom_labels(parsedLabels, customLabels));
  const columns =
    customOrder.length > 0
      ? customOrder
      : sorted_output_columns(
          [...nonCustom, ...customColumns],
          sortType,
          output.sortOrder ?? "ASC",
        );
  const missing = missing_output_columns(columns, customColumns, parsedLabels);
  if (missing.length > 0) {
    throw new Error(
      "Some columns are missing in the field blocks for the given output columns",
    );
  }
  return columns;
}

// Validates the raw template (defaults merged, schema checked), then builds the geometry.
export function loadValidatedLayout(
  userTemplate: unknown,
  builtinTypes: Record<string, BubbleFieldType>,
): ValidatedLayout {
  const checked = openTemplateWithDefaults(userTemplate) as TemplateJson;
  const fields = loadTemplateFields(checked, builtinTypes);
  const textFields = loadTextFields(checked);
  const customLabels = expandCustomLabels(checked.customLabels ?? {});
  return {
    fields,
    textFields,
    customLabels,
    responseColumns: responseColumnsFrom(
      checked,
      [
        ...fields.map((field) => field.label),
        ...textFields.map((field) => field.label),
      ],
      customLabels,
    ),
  };
}
