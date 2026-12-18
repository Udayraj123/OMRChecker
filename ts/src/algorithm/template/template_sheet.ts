// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Template-driven sheet chain for templates without markers: optional CropPage, resize to
// templateDimensions, normalize, read bubble means, decide each field. Driven by template.json
// and config.json only; no sample-specific constants.

import {
  bubbleMean,
  decideSheet,
  type SheetDecisions,
  type Thresholding,
} from "./detection/bubbles_threshold/bubble_stage.js";
import { cropPage } from "../../processors/crop_page.js";
import {
  calcHist,
  cloneMat,
  convertScaleAbs,
  GaussianBlur,
  INTER_LINEAR,
  type Mat,
  type OpenCv,
  withScope,
} from "../../runtime/cv2_shim.js";
import {
  concatenate_custom_columns,
  non_custom_labels,
} from "./layout/custom_columns.gen.js";
import { auto_contrast_stretch } from "../../processors/contrast_stretch.gen.js";
import { cropOnTwoLines } from "../../processors/internal/two_lines_crop.js";
import { resolve_marker_tuning } from "../../processors/marker_tuning.gen.js";
import {
  crop_on_four_markers,
  default_marker_zones,
  default_reference_zone,
  MarkerSearch,
  normalize_scan,
  prepare_marker,
} from "../../processors/marker_crop.gen.js";
import type { ValidatedLayout } from "./layout/template_loader.js";
import { mergeTemplateDefaults } from "../../schemas/template_schema.js";

export interface TemplateSheetSpec {
  // Python: template.templateDimensions as (width, height), where bubbles are read.
  templateDimensions: [number, number];
  // Python: processingImageShape as (height, width); the scan is resized to it before preprocessors.
  processingImageShape: [number, number];
  // Python: preProcessors in template order (applied one after another to the scan).
  steps: PreProcessorStep[];
  thresholding: Thresholding;
  emptyValue: string;
}

// Python: GaussianBlur and CropPage options, as written in template.json.
export interface PreProcessorStep {
  name: "GaussianBlur" | "CropPage" | "Contrast" | "CropOnMarkers";
  options: Record<string, unknown>;
}

// The template fields this chain reads; template.json is validated by the loader first.
export interface SheetTemplate {
  templateDimensions: [number, number];
  processingImageShape?: [number, number];
  emptyValue?: string;
  preProcessors?: { name: string; options?: Record<string, unknown> }[];
  fieldBlocks: Record<string, { emptyValue?: string }>;
}

// After mergeTemplateDefaults, every key the chain reads is present.
type MergedSheetTemplate = SheetTemplate & {
  processingImageShape: [number, number];
};

// Python: NO_MARKER_ERR. The sheet is routed to the Errors file instead of failing the run.
export class MarkerNotFoundError extends Error {
  constructor() {
    super("MARKER_NOT_FOUND: no marker matched above min_matching_threshold");
    this.name = "MarkerNotFoundError";
  }
}

// One field as the sheet pipeline read it: its label, bubble values and one mean per bubble (the debug plot's input).
export interface SheetFieldMeans {
  label: string;
  values: string[];
  means: number[];
}

export interface TemplateSheetAnswers {
  decisions: SheetDecisions;
  columns: Map<string, string>;
  fieldMeans: SheetFieldMeans[];
}

// Python: preprocessors on this path. CropOnMarkers covers FOUR_MARKERS and TWO_LINES; other layouts need a port.
export function preProcessorSteps(
  preProcessors: { name: string; options?: Record<string, unknown> }[] | undefined,
): PreProcessorStep[] {
  const processors = preProcessors ?? [];
  const unsupported = processors.filter(
    (processor) =>
      processor.name !== "CropPage" &&
      processor.name !== "GaussianBlur" &&
      processor.name !== "Contrast" &&
      !(
        processor.name === "CropOnMarkers" &&
        (processor.options?.type === "FOUR_MARKERS" ||
          processor.options?.type === "TWO_LINES")
      ),
  );
  if (unsupported.length > 0) {
    const names = unsupported.map((processor) => processor.name).join(", ");
    throw new Error(`preprocessors not yet ported: ${names}`);
  }
  return processors.map((processor) => ({
    name: processor.name as PreProcessorStep["name"],
    options: processor.options ?? {},
  }));
}

// Python: emptyValue is per block; this chain uses the first block's value for every field.
export function sheetSpecFrom(
  template: SheetTemplate,
  thresholding: Thresholding,
): TemplateSheetSpec {
  // Python merges TEMPLATE_DEFAULTS into every template (utils/parsing.py), so absent keys take the generated defaults.
  const merged = mergeTemplateDefaults(template) as MergedSheetTemplate;
  const block = Object.values(merged.fieldBlocks)[0];
  return {
    templateDimensions: merged.templateDimensions,
    processingImageShape: merged.processingImageShape,
    steps: preProcessorSteps(merged.preProcessors),
    thresholding,
    emptyValue: block?.emptyValue ?? merged.emptyValue ?? "",
  };
}

// Python: TemplateLayout.get_concatenated_omr_response, through the generated pure functions.
export function customColumns(
  values: Map<string, string>,
  customLabels: Record<string, string[]>,
): Map<string, string> {
  const labels = [...values.keys()];
  const columns = concatenate_custom_columns(
    Object.fromEntries(values),
    customLabels,
    non_custom_labels(labels, customLabels),
  );
  return new Map(Object.entries(columns));
}

// Python: GaussianBlur defaults kSize (3, 3) and sigmaX 0 when the template omits them.
function gaussianKernel(options: Record<string, unknown>): [number, number] {
  const kSize = (options.kSize as number[] | undefined) ?? [3, 3];
  return [kSize[0] ?? 3, kSize[1] ?? 3];
}

function gaussianSigma(options: Record<string, unknown>): number {
  return (options.sigmaX as number | undefined) ?? 0;
}

// Python: Contrast reads mode, alpha, beta and clipPercentage from tuningOptions only (Processor).
function contrastStep(image: Mat, options: Record<string, unknown>): Mat {
  const tuning = (options.tuningOptions ?? {}) as Record<string, unknown>;
  if (tuning.mode === "auto") {
    const hist = calcHist([image], [0], null, [256], [0, 256]);
    const clip = (tuning.clipPercentage as number | undefined) ?? 1;
    const stretch = auto_contrast_stretch(Array.from(hist.data32F), clip);
    return stretch.is_identity
      ? cloneMat(image)
      : convertScaleAbs(image, stretch.alpha, stretch.beta);
  }
  const alpha = (tuning.alpha as number | undefined) ?? 1.75;
  const beta = (tuning.beta as number | undefined) ?? 0;
  return convertScaleAbs(image, alpha, beta);
}

// Python: ImageTemplatePreprocessor.resize_and_apply_filter resizes the input to the step's own
// processingImageShape (the template default when the step sets none) before its filter runs.
function stepShape(step: PreProcessorStep, spec: TemplateSheetSpec): [number, number] {
  const shape = step.options.processingImageShape;
  if (Array.isArray(shape) && shape.length === 2) {
    return [Number(shape[0]), Number(shape[1])];
  }
  return spec.processingImageShape;
}

function fitToShape(cv: OpenCv, image: Mat, shape: [number, number]): Mat {
  const [height, width] = shape;
  if (image.rows === height && image.cols === width) {
    return image;
  }
  const resized = new cv.Mat();
  cv.resize(image, resized, new cv.Size(width, height), 0, 0, INTER_LINEAR);
  return resized;
}

// Options that Python reads but the TypeScript marker path does not implement yet.
const UNSUPPORTED_MARKER_OPTIONS = ["scanZones", "customOptions"] as const;

// Python: CropOnCustomMarkers (FOUR_MARKERS, PERSPECTIVE_TRANSFORM) through the generated marker_crop.
// Every zone uses the top-level referenceImage, as the template schema defaults do.
function markerCrop(
  image: Mat,
  options: Record<string, unknown>,
  references: Map<string, Mat>,
): Mat {
  const referenceName = String(options.referenceImage);
  const reference = references.get(referenceName);
  if (reference === undefined) {
    throw new Error(`marker reference image not loaded: ${referenceName}`);
  }
  for (const key of UNSUPPORTED_MARKER_OPTIONS) {
    if (key in options) {
      throw new Error(`CropOnMarkers option "${key}" is not ported to TypeScript yet`);
    }
  }
  const tuning = resolve_marker_tuning(
    (options.tuningOptions ?? {}) as Record<string, unknown>,
  );
  const applyErodeSubtract = tuning.apply_erode_subtract;
  const referenceZone = default_reference_zone(reference.rows, reference.cols);
  const [markerWidth, markerHeight] = (options.markerDimensions as
    [number, number] | undefined) ?? [referenceZone.width, referenceZone.height];
  const marker = prepare_marker(
    reference,
    referenceZone,
    markerWidth,
    markerHeight,
    [5, 5],
    applyErodeSubtract,
  );
  const zones = default_marker_zones(
    image,
    marker,
    marker,
    marker,
    marker,
    typeof options.defaultSelector === "string" ? options.defaultSelector : "CENTERS",
  );
  const search = new MarkerSearch(
    tuning.rescale_low,
    tuning.rescale_high,
    tuning.rescale_steps,
    tuning.min_matching_threshold,
    applyErodeSubtract,
  );
  const warped = crop_on_four_markers(image, zones, search);
  if (warped === null) {
    throw new MarkerNotFoundError();
  }
  return warped;
}

// Python: CropOnMarkers TWO_LINES (CropOnDotLines). Options the port does not implement are refused, not ignored.
function twoLinesCrop(
  image: Mat,
  options: Record<string, unknown>,
  thresholding: Thresholding,
): Mat {
  for (const key of ["scanZones", "customOptions"]) {
    if (key in options) {
      throw new Error(`CropOnMarkers option "${key}" is not ported to TypeScript yet`);
    }
  }
  const tuning = (options.tuningOptions ?? {}) as Record<string, unknown>;
  const warpMethod = tuning.warpMethod ?? "PERSPECTIVE_TRANSFORM";
  if (warpMethod !== "PERSPECTIVE_TRANSFORM" || options.enableCropping === false) {
    throw new Error(
      "CropOnMarkers TWO_LINES is ported for PERSPECTIVE_TRANSFORM with cropping only",
    );
  }
  return cropOnTwoLines(image, options, Number(thresholding.GAMMA_LOW));
}

// Python: TemplateFileRunner read path with ImageUtils.resize_to_dimensions then normalize.
// references: gray reference images keyed by the template's referenceImage (loaded by the caller).
export function answersFromTemplateSheet(
  cv: OpenCv,
  rawGray: Mat,
  layout: ValidatedLayout,
  spec: TemplateSheetSpec,
  references = new Map<string, Mat>(),
): TemplateSheetAnswers {
  // Python: TemplateLayout resizes the scan to processingImageShape before any preprocessor runs.
  const [processingHeight, processingWidth] = spec.processingImageShape;
  const processed = new cv.Mat();
  if (rawGray.rows !== processingHeight || rawGray.cols !== processingWidth) {
    cv.resize(
      rawGray,
      processed,
      new cv.Size(processingWidth, processingHeight),
      0,
      0,
      INTER_LINEAR,
    );
  } else {
    rawGray.copyTo(processed);
  }
  // Python: each preprocessor replaces the image in template order; shim Mats are freed by withScope.
  const answers = withScope(() => {
    let current: Mat = processed;
    for (const step of spec.steps) {
      current = fitToShape(cv, current, stepShape(step, spec));
      if (step.name === "GaussianBlur") {
        current = GaussianBlur(
          current,
          gaussianKernel(step.options),
          gaussianSigma(step.options),
        );
      } else if (step.name === "Contrast") {
        current = contrastStep(current, step.options);
      } else if (step.name === "CropOnMarkers" && step.options.type === "TWO_LINES") {
        current = twoLinesCrop(current, step.options, spec.thresholding);
      } else if (step.name === "CropOnMarkers") {
        current = markerCrop(current, step.options, references);
      } else {
        current = cropPage(current, step.options).warped;
      }
    }
    const resized = new cv.Mat();
    const [width, height] = spec.templateDimensions;
    cv.resize(current, resized, new cv.Size(width, height), 0, 0, INTER_LINEAR);
    const detection = normalize_scan(resized);

    const fields = layout.fields.map((field) => ({
      label: field.label,
      values: field.bubbles.map((bubble) => bubble.value),
      means: field.bubbles.map((bubble) => bubbleMean(detection, bubble)),
    }));
    const decisions = decideSheet(fields, spec.thresholding, spec.emptyValue);
    const values = new Map(
      decisions.fields.map((decision) => [decision.label, decision.value]),
    );
    resized.delete();
    return {
      decisions,
      columns: customColumns(values, layout.customLabels),
      fieldMeans: fields,
    };
  });
  processed.delete();
  return answers;
}
