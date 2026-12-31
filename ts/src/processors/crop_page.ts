// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// CropPage (perspective path, no colored canny) in OpenCV.js. Hand-written, like marker_crop.ts (D14).
// Gated by ts/src/sample1_answers.test.ts and ts/src/crop_page.test.ts against sample1_chain.json.

import {
  closes_morph_kernel,
  resolve_crop_page_options,
} from "./crop_page_options.gen.js";
import {
  default_page_sheet_rules,
  PageCandidate,
  select_page_candidate,
} from "./page_sheet.gen.js";
import * as cv2 from "../runtime/cv2_shim.js";
import type { Mat } from "../runtime/cv2_shim.js";
import { require_index } from "../runtime/py_runtime.js";
import { SheetDetectionError } from "./exceptions.js";
import {
  CornerQuad,
  LayoutPoint,
} from "../algorithm/template/layout/layout_geometry.gen.js";
import {
  compute_warp_box_dimensions,
  compute_warp_destination_points,
  order_corners,
} from "../utils/corner_geometry.gen.js";
import { normalize_scan, warp_to_page } from "./marker_crop.gen.js";

type Point = [number, number];

function pointsOf(quad: CornerQuad): Point[] {
  return [quad.top_left, quad.top_right, quad.bottom_right, quad.bottom_left].map(
    (point): Point => [point.x, point.y],
  );
}

// Python: CropPage._quad_from_polygon. Only the shape is checked here; the rectangle test is generated.
function asQuad(points: Point[]): CornerQuad | null {
  if (points.length !== 4) {
    return null;
  }
  const [tl, tr, br, bl] = points;
  if (tl === undefined || tr === undefined || br === undefined || bl === undefined) {
    return null;
  }
  return new CornerQuad(
    new LayoutPoint(tl[0], tl[1]),
    new LayoutPoint(tr[0], tr[1]),
    new LayoutPoint(br[0], br[1]),
    new LayoutPoint(bl[0], bl[1]),
  );
}

function matPoints(mat: Mat): Point[] {
  return Array.from({ length: mat.rows }, (_, row): Point => [
    mat.intAt(row, 0),
    mat.intAt(row, 1),
  ]);
}

// Python: CropPage.find_page_contour_and_corners. Returns null when no page edge is found.
export function findPageSheet(prepared: Mat, morphKernel: number[]): Point[] | null {
  return cv2.withScope(() => {
    const [, truncated] = cv2.threshold(prepared, 210, 255, cv2.THRESH_TRUNC);
    const normalizedOnce = normalize_scan(truncated);
    const [, truncatedAgain] = cv2.threshold(
      normalizedOnce,
      200,
      255,
      cv2.THRESH_TRUNC,
    );
    const normalizedTwice = normalize_scan(truncatedAgain);

    const closed = closeWithKernel(normalizedTwice, morphKernel);
    const edges = cv2.Canny(closed, 185, 55);

    const [contours] = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE);
    const hulls = contours.map((contour) => {
      const hull = cv2.convexHull(contour);
      return { hull, area: cv2.contourArea(hull) };
    });
    // Stable descending sort, as sorted(..., reverse=True) in Python.
    hulls.sort((a, b) => b.area - a.area);

    const rules = default_page_sheet_rules();
    const top = hulls.slice(0, rules.candidate_count);
    const approxes = top.map(({ hull }) => {
      const peri = cv2.arcLength(hull, true);
      return matPoints(cv2.approxPolyDP(hull, 0.025 * peri, true));
    });
    const candidates = top.map(
      ({ area }, index) => new PageCandidate(area, asQuad(approxes[index] ?? [])),
    );
    const selected = select_page_candidate(candidates, rules);
    return selected === null ? null : (approxes[selected] ?? null);
  });
}

export interface CropPageResult {
  found: boolean;
  sheet: Point[];
  ordered: Point[];
  destination: Point[];
  dims: Point;
  warped: Mat;
}

// Python: cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel), skipped when the kernel is 1 wide.
function closeWithKernel(image: Mat, morphKernel: number[]): Mat {
  if (!closes_morph_kernel(morphKernel)) {
    return image;
  }
  const kernel = cv2.getStructuringElement(cv2.MORPH_RECT, [
    require_index(morphKernel, 0),
    require_index(morphKernel, 1),
  ]);
  return cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel, null, null, 1);
}

function pageNotFoundError(): SheetDetectionError {
  return new SheetDetectionError("Paper boundary not found", {
    stage: "preprocess.CropPage",
    code: "PAGE_NOT_FOUND",
    suggestedActions: [
      "Set outputs.show_image_level to 4 to inspect page boundaries",
      "Tune thresholding.GLOBAL_PAGE_THRESHOLD for the page contrast",
      "Set shouldFailIfPageNotFound to false only when cropping is optional",
    ],
    details: { preprocessor: "CropPage" },
  });
}

// Python: CropPage.apply_filter on the perspective path. Input is the raw page (before prepare).
// Soft-fail returns a copy of the raw input, as Python returns the input image unchanged.
// The copy is outside the Mat scope, so the caller owns and frees it.
// Options are the template's JSON shape; resolution (defaults included) is the generated Python port.
export function cropPage(
  raw: Mat,
  options: Record<string, unknown> = {},
): CropPageResult {
  const resolved = resolve_crop_page_options(options);
  // Python's colored-canny branch (HSV white mask) is not ported; refuse rather than run the wrong edges.
  if (resolved.use_colored_canny) {
    throw new Error("CropPage useColoredCanny is not ported to TypeScript");
  }
  const shouldFail = resolved.should_fail_if_page_not_found;
  const morphKernel = resolved.morph_kernel;
  const found = cv2.withScope(() => {
    const prepared = normalize_scan(raw);
    const sheet = findPageSheet(prepared, morphKernel);
    if (sheet === null) {
      return null;
    }
    const points = sheet.map(([x, y]) => new LayoutPoint(x, y));
    const ordered = order_corners(points);
    const dims = compute_warp_box_dimensions(ordered);
    const destination = compute_warp_destination_points(ordered);
    const warped = warp_to_page(prepared, points);
    return {
      sheet,
      ordered: pointsOf(ordered),
      destination: pointsOf(destination),
      dims: [dims.x, dims.y] as Point,
      warped,
    };
  });
  if (found !== null) {
    return { found: true, ...found };
  }
  if (shouldFail) {
    throw pageNotFoundError();
  }
  return {
    found: false,
    sheet: [],
    ordered: [],
    destination: [],
    dims: [raw.cols, raw.rows],
    warped: raw.clone(),
  };
}
