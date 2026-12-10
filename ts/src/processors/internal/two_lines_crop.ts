// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Hand-written orchestrator for CropOnMarkers with type TWO_LINES (Python: CropOnDotLines through
// CropOnPatchesCommon and WarpOnPointsCommon). Each step calls a generated kernel; the cv2 calls go through
// the shim. The debug images and the Python-only logs stay in src/processors/internal/CropOnDotLines.py.

import { SheetDetectionError } from "../exceptions.js";
import {
  LayoutPoint,
  compute_scan_zone_corners,
} from "../../algorithm/template/layout/layout_geometry.gen.js";
import { corners_to_lists, order_corners } from "../../utils/corner_geometry.gen.js";
import {
  get_rectangle_points_from_box,
  select_edge_from_rectangle,
  shift_points_from_origin,
} from "../../utils/rectangle_points.gen.js";
import {
  Canny,
  crop,
  GaussianBlur,
  getStructuringElement,
  MORPH_RECT,
  type Mat,
  withScope,
} from "../../runtime/cv2_shim.js";
import { find_canny_corners } from "./canny_corners.gen.js";
import { morph_line_zone } from "./line_morphology.gen.js";
import {
  selected_edge_for_line,
  select_line_points,
  target_edge_for_line,
} from "./line_selection.gen.js";
import { warp_to_page } from "../marker_crop.gen.js";

type Options = Record<string, unknown>;
type Pair = [number, number];

// Python: CropOnDotLines.TWO_LINES presets, in the order scanZones are injected.
const TWO_LINE_PRESETS = ["leftLine", "rightLine"] as const;

// Python: CropOnDotLines.default_scan_zone_descriptions for PATCH_LINE zones, merged under each zone.
const LINE_ZONE_DEFAULTS = {
  scannerType: "PATCH_LINE",
  selector: "LINE_OUTER_EDGE",
};

// Python: find_corners_and_contours_map_using_canny (Canny thresholds are fixed there).
const CANNY_LOW = 185;
const CANNY_HIGH = 55;

// Python: lineThreshold default in find_line_corners_and_contours.
const DEFAULT_LINE_THRESHOLD = 180;

// Python: scanZone defaults to a 2x10 line kernel.
const DEFAULT_LINE_KERNEL = [2, 10];

function asRecord(value: unknown, what: string): Options {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error(`${what} must be an object`);
  }
  return value as Options;
}

function asPair(values: number[], what: string): Pair {
  if (values.length !== 2) {
    throw new Error(`${what} must have two coordinates`);
  }
  return [values[0] ?? 0, values[1] ?? 0];
}

function asPairs(points: number[][], what: string): Pair[] {
  return points.map((point) => asPair(point, what));
}

function asQuad(points: number[][]): [Pair, Pair, Pair, Pair] {
  const pairs = asPairs(points, "rectangle corner");
  if (pairs.length !== 4) {
    throw new Error("rectangle must have four corners");
  }
  const [a, b, c, d] = pairs;
  if (a === undefined || b === undefined || c === undefined || d === undefined) {
    throw new Error("rectangle must have four corners");
  }
  return [a, b, c, d];
}

function asEdgeLine(points: Pair[]): [Pair, Pair] {
  const [start, end] = points;
  if (start === undefined || end === undefined) {
    throw new Error("edge must have two endpoints");
  }
  return [start, end];
}

// Python: ImageUtils-free geometry of one zone. Options hold the Python zone_description keys.
interface LineZone {
  label: string;
  origin: Pair;
  dimensions: Pair;
  margins: { top: number; right: number; bottom: number; left: number };
  selector: string;
  maxPoints: number | undefined;
}

function lineZoneFrom(preset: string, raw: Options): LineZone {
  const merged: Options = { ...LINE_ZONE_DEFAULTS, label: preset, ...raw };
  const margins = asRecord(merged.margins, `${preset}.margins`);
  return {
    label: preset,
    origin: asPair(asNumbers(merged.origin, preset), `${preset}.origin`),
    dimensions: asPair(asNumbers(merged.dimensions, preset), `${preset}.dimensions`),
    margins: {
      top: Number(margins.top),
      right: Number(margins.right),
      bottom: Number(margins.bottom),
      left: Number(margins.left),
    },
    selector: String(merged.selector),
    maxPoints: typeof merged.maxPoints === "number" ? merged.maxPoints : undefined,
  };
}

function asNumbers(value: unknown, what: string): number[] {
  if (!Array.isArray(value) || !value.every((item) => typeof item === "number")) {
    throw new Error(`${what} must be a list of numbers`);
  }
  return value;
}

// Python: parse_and_apply_scan_zone_presets_and_defaults and validate_points_layouts for TWO_LINES.
function lineZonesFrom(options: Options): LineZone[] {
  return TWO_LINE_PRESETS.map((preset) => {
    if (!(preset in options)) {
      throw new Error(
        `Missing a few zonePresets for the pointsLayout TWO_LINES: ${preset}`,
      );
    }
    return lineZoneFrom(preset, asRecord(options[preset], preset));
  });
}

// Python: ShapeUtils.compute_scan_zone_rectangle(include_margins=True), the rectangle the zone is cut from.
function scanRectangle(zone: LineZone): number[][] {
  const { margins, origin, dimensions } = zone;
  return corners_to_lists(
    compute_scan_zone_corners(
      new LayoutPoint(origin[0], origin[1]),
      dimensions[0],
      dimensions[1],
      margins.left,
      margins.right,
      margins.top,
      margins.bottom,
      true,
    ),
  );
}

// Python: ShapeUtils.extract_image_from_zone_rectangle_strict. A zone outside the image is refused.
function extractZone(image: Mat, zone: LineZone, rectangle: number[][]): Mat {
  const [x0, y0] = asPair(rectangle[0] ?? [], "zone start");
  const [x1, y1] = asPair(rectangle[2] ?? [], "zone end");
  const left = Math.trunc(x0);
  const top = Math.trunc(y0);
  const right = Math.trunc(x1);
  const bottom = Math.trunc(y1);
  if (left < 0 || top < 0 || right > image.cols || bottom > image.rows) {
    throw new Error(
      `Zone '${zone.label}' with scan rectangle: ${JSON.stringify([
        [left, top],
        [right, bottom],
      ])} overflows the image boundary ${JSON.stringify([image.cols, image.rows])}.`,
    );
  }
  return crop(image, top, bottom, left, right);
}

// Python: find_line_corners_and_contours. Returns the edge contours of the line, in page coordinates.
// The Mats are local to the scope: only plain points leave it.
function lineEdgeContours(
  image: Mat,
  zone: LineZone,
  tuning: Options,
  gammaLow: number,
): Record<string, LayoutPoint[]> {
  return withScope(() => lineEdgeContoursInScope(image, zone, tuning, gammaLow));
}

function lineEdgeContoursInScope(
  image: Mat,
  zone: LineZone,
  tuning: Options,
  gammaLow: number,
): Record<string, LayoutPoint[]> {
  const rectangle = scanRectangle(zone);
  let zoneImage = extractZone(image, zone, rectangle);

  const blurKernel = tuning.lineBlurKernel;
  if (Array.isArray(blurKernel) && blurKernel.length > 0) {
    const [blurHeight, blurWidth] = asPair(blurKernel as number[], "lineBlurKernel");
    if (!(zoneImage.rows > blurHeight && zoneImage.cols > blurWidth)) {
      throw new Error(
        `The zone '${zone.label}' is smaller than provided lineBlurKernel: ${JSON.stringify([zoneImage.rows, zoneImage.cols])} < ${JSON.stringify(blurKernel)}`,
      );
    }
    zoneImage = GaussianBlur(zoneImage, blurKernel as number[], 0);
  }

  const lineThreshold =
    typeof tuning.lineThreshold === "number"
      ? tuning.lineThreshold
      : DEFAULT_LINE_THRESHOLD;
  const lineKernelSize = Array.isArray(tuning.lineKernel)
    ? (tuning.lineKernel as number[])
    : DEFAULT_LINE_KERNEL;
  const lineKernel = getStructuringElement(MORPH_RECT, lineKernelSize);
  const steps = morph_line_zone(zoneImage, gammaLow, lineThreshold, lineKernel);

  const edges = Canny(steps.line_morphed, CANNY_LOW, CANNY_HIGH);
  const corners = find_canny_corners(edges, LINE_ZONE_DEFAULTS.scannerType);
  if (corners === null) {
    throw new SheetDetectionError(
      `No line match found at origin: ${JSON.stringify(zone.origin)} with dimensions: ${JSON.stringify(zone.dimensions)}`,
      {
        stage: "preprocess.CropOnDotLines",
        code: "MARKER_LINE_NOT_FOUND",
        suggestedActions: [
          "Set outputs.show_image_level to 4 to inspect line detection",
          "Adjust the marker scanZone margins around the printed line",
        ],
        details: { preprocessor: "CropOnDotLines", marker_zone: zone.label },
      },
    );
  }

  // Python: shift_points_from_origin(zone_start, ...) with zone_start the margin-inclusive rectangle corner.
  const zoneStart = asPair(rectangle[0] ?? [], "zone start");
  const shifted: Record<string, LayoutPoint[]> = {};
  for (const [edge, points] of Object.entries(corners.edge_contours_map)) {
    const pairs = points.map((point) => [point.x, point.y] as Pair);
    shifted[edge] = shift_points_from_origin(zoneStart, pairs).map((point) => {
      const [x, y] = asPair(point, "edge point");
      return new LayoutPoint(x, y);
    });
  }
  return shifted;
}

// Python: find_and_select_points_from_line. Returns the control points on the chosen line.
function selectLinePoints(
  zone: LineZone,
  edgeContours: Record<string, LayoutPoint[]>,
): LayoutPoint[] {
  const selectedEdge = selected_edge_for_line(zone.label, zone.selector);
  const targetEdge = target_edge_for_line(zone.label);
  const selectedContour = edgeContours[selectedEdge] ?? [];
  // Python: destinations use the scan zone without margins.
  const destinationRectangle = asQuad(
    get_rectangle_points_from_box(zone.origin, zone.dimensions),
  );
  const [lineStart, lineEnd] = asEdgeLine(
    select_edge_from_rectangle(destinationRectangle, selectedEdge),
  );
  const budget = zone.maxPoints ?? selectedContour.length;
  const found = select_line_points(
    selectedContour,
    selectedEdge,
    targetEdge,
    new LayoutPoint(lineStart[0], lineStart[1]),
    new LayoutPoint(lineEnd[0], lineEnd[1]),
    budget,
  );
  return found.control_points;
}

// Python: WarpOnPointsCommon.parse_control_destination_points_for_image de-duplicates control points.
function uniqueByCoordinates(points: LayoutPoint[]): LayoutPoint[] {
  const seen = new Set<string>();
  const unique: LayoutPoint[] = [];
  for (const point of points) {
    const key = `${point.x},${point.y}`;
    if (!seen.has(key)) {
      seen.add(key);
      unique.push(point);
    }
  }
  return unique;
}

/**
 * Four page corners for the perspective warp, in Python's order_four_points order (TL, TR, BR, BL).
 * Each line contributes its first and last control point.
 */
export function twoLinesControlPoints(
  image: Mat,
  options: Options,
  gammaLow: number,
): LayoutPoint[] {
  const tuning = asRecord(options.tuningOptions ?? {}, "tuningOptions");
  const pageCorners: LayoutPoint[] = [];
  for (const zone of lineZonesFrom(options)) {
    const edgeContours = lineEdgeContours(image, zone, tuning, gammaLow);
    const controlPoints = selectLinePoints(zone, edgeContours);
    const first = controlPoints[0];
    const last = controlPoints[controlPoints.length - 1];
    if (first === undefined || last === undefined) {
      throw new Error(`No control points on ${zone.label}`);
    }
    pageCorners.push(first, last);
  }
  const unique = uniqueByCoordinates(pageCorners);
  if (unique.length > 4) {
    throw new Error(
      `Expected 4 control points for perspective transform, found ${unique.length}.`,
    );
  }
  const ordered = order_corners(unique);
  return [
    ordered.top_left,
    ordered.top_right,
    ordered.bottom_right,
    ordered.bottom_left,
  ];
}

/**
 * The page warped from the two line zones (Python: CropOnMarkers TWO_LINES with PERSPECTIVE_TRANSFORM).
 */
export function cropOnTwoLines(image: Mat, options: Options, gammaLow: number): Mat {
  return withScope(() =>
    warp_to_page(image, twoLinesControlPoints(image, options, gammaLow)),
  );
}
