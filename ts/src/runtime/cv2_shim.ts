// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Shim for the cv2 and numpy names that port-scope Python uses (surface in
// src/tests/architecture/port_conventions.py). Signatures follow cv2's Python positional forms, so
// the Python source stays valid cv2 and the generated TS calls this module instead of OpenCV.js.
//
// Responsibilities: name and constant mapping; tuple-shaped returns (threshold, findContours);
// Mat lifetimes (temporaries freed at the end of withScope); numpy-style point arrays becoming
// Mats; drawing onto a Mat. Out of scope: file I/O, keyword arguments, and algorithms missing
// from OpenCV.js (getTextSize, SIFT). Drawing belongs to kernel modules, never to pure modules.
// Constants are checked against OpenCV.js by ts/src/cv2_shim.test.ts.

import type * as CvTypes from "@techstark/opencv-js";

export type OpenCv = typeof CvTypes;
export type Mat = CvTypes.Mat;
export type Dtype = "float32" | "int32" | "uint8";

// numpy array of [x, y] rows, built by array(); converted to a Mat when a cv2 function takes it.
export interface PointArray {
  readonly rows: number[][];
  readonly dtype: Dtype;
}
export type Points = Mat | PointArray;
export type ndarray = Mat | PointArray;

export const float32: Dtype = "float32";
export const int32: Dtype = "int32";

export const INTER_LINEAR = 1;
export const THRESH_TRUNC = 2;
export const NORM_MINMAX = 32;
export const MORPH_RECT = 0;
export const MORPH_OPEN = 2;
export const MORPH_CLOSE = 3;
export const RETR_LIST = 1;
export const CHAIN_APPROX_SIMPLE = 2;
export const TM_CCOEFF_NORMED = 5;
export const FONT_HERSHEY_SIMPLEX = 0;
export const LINE_8 = 8;
export const LINE_AA = 16;
export const BORDER_CONSTANT = 0;

// Drawing arguments: a pixel position and a colour as cv2 takes them (lists, never tuples).
export type Point = [number, number];

let bound: OpenCv | null = null;

// Called once by the loader (tests: test_support.loadOpenCv).
export function bindOpenCv(instance: OpenCv): void {
  bound = instance;
}

function openCv(): OpenCv {
  if (bound === null) {
    throw new Error("cv2 shim: call bindOpenCv(cv) before using the shim");
  }
  return bound;
}

// Mats created by shim calls, one list per open withScope.
const frames: Mat[][] = [];

function track<T extends Mat>(mat: T): T {
  const frame = frames[frames.length - 1];
  if (frame === undefined) {
    throw new Error("cv2 shim: create Mats inside withScope so they are freed");
  }
  frame.push(mat);
  return mat;
}

function reachableMats(value: unknown, depth = 0): Set<unknown> {
  const found = new Set<unknown>();
  if (depth > 3 || value === null || typeof value !== "object") {
    return found;
  }
  if (Array.isArray(value)) {
    for (const item of value) {
      reachableMats(item, depth + 1).forEach((mat) => found.add(mat));
    }
    return found;
  }
  if (typeof (value as Mat).delete === "function") {
    found.add(value);
    return found;
  }
  for (const item of Object.values(value)) {
    reachableMats(item, depth + 1).forEach((mat) => found.add(mat));
  }
  return found;
}

// Runs body, then frees the Mats it created except those in its result. A result Mat moves to the
// enclosing scope; at top level it is returned to the caller, who owns it.
export function withScope<T>(body: () => T): T {
  const frame: Mat[] = [];
  frames.push(frame);
  let result: T;
  try {
    result = body();
  } catch (error) {
    frames.pop();
    frame.forEach((mat) => {
      mat.delete();
    });
    throw error;
  }
  frames.pop();
  const kept = reachableMats(result);
  const parent = frames[frames.length - 1];
  for (const mat of frame) {
    if (!kept.has(mat)) {
      mat.delete();
    } else if (parent !== undefined) {
      parent.push(mat);
    }
  }
  return result;
}

// numpy.array(values, dtype), positional dtype only (see NUMPY_SHIM_SURFACE).
export function array(values: number[][], dtype: Dtype): PointArray {
  return { rows: values, dtype };
}

export function toPointMat(points: Points): Mat {
  if (!("dtype" in points)) {
    return points;
  }
  const cv = openCv();
  const flat = points.rows.flat();
  // Typed arrays give OpenCV.js exact element types; nested JS arrays were reported to yield NaN.
  if (points.dtype === "float32") {
    return track(
      cv.matFromArray(points.rows.length, 1, cv.CV_32FC2, Float32Array.from(flat)),
    );
  }
  return track(
    cv.matFromArray(points.rows.length, 1, cv.CV_32SC2, Int32Array.from(flat)),
  );
}

// Image slice used by the hand-written modules (numpy slicing has no surface name; see the heading **cv2 shim (2026-12-03)** in `ts/PORTING-DECISIONS.md`).
export function roi(
  src: Mat,
  x: number,
  y: number,
  width: number,
  height: number,
): Mat {
  return track(src.roi(new (openCv().Rect)(x, y, width, height)));
}

export function cloneMat(src: Mat): Mat {
  return track(src.clone());
}

export function resize(src: Mat, dsize: number[]): Mat {
  const cv = openCv();
  const dst = track(new cv.Mat());
  cv.resize(src, dst, new cv.Size(dsize[0] ?? 0, dsize[1] ?? 0), 0, 0, INTER_LINEAR);
  return dst;
}

export function threshold(
  src: Mat,
  thresh: number,
  maxval: number,
  type: number,
): [number, Mat] {
  const cv = openCv();
  const dst = track(new cv.Mat());
  const returned = cv.threshold(src, dst, thresh, maxval, type);
  return [returned, dst];
}

export function normalize(
  src: Mat,
  dst: Mat | null,
  alpha: number,
  beta: number,
  normType: number,
): Mat {
  const cv = openCv();
  const out = dst ?? track(new cv.Mat());
  cv.normalize(src, out, alpha, beta, normType);
  return out;
}

export function getStructuringElement(shape: number, ksize: number[]): Mat {
  const cv = openCv();
  return track(
    cv.getStructuringElement(shape, new cv.Size(ksize[0] ?? 0, ksize[1] ?? 0)),
  );
}

// cv2.morphologyEx(src, op, kernel, dst, anchor, iterations), positional as in cv2; dst null allocates.
export function morphologyEx(
  src: Mat,
  op: number,
  kernel: Mat,
  dst: Mat | null,
  anchor: [number, number] | null,
  iterations: number,
): Mat {
  const cv = openCv();
  const out = dst ?? track(new cv.Mat());
  const cvAnchor =
    anchor === null ? new cv.Point(-1, -1) : new cv.Point(anchor[0], anchor[1]);
  cv.morphologyEx(src, out, op, kernel, cvAnchor, iterations);
  return out;
}

// cv2 BORDER_DEFAULT is BORDER_REFLECT_101; typings omit border constants.
const BORDER_REFLECT_101 = 4;

// cv2.GaussianBlur(src, ksize, sigmaX): sigmaY and borderType take cv2's defaults.
export function GaussianBlur(src: Mat, ksize: number[], sigmaX: number): Mat {
  const cv = openCv();
  const dst = track(new cv.Mat());
  cv.GaussianBlur(
    src,
    dst,
    new cv.Size(ksize[0] ?? 0, ksize[1] ?? 0),
    sigmaX,
    0,
    BORDER_REFLECT_101,
  );
  return dst;
}

// cv2.erode(src, kernel, dst, anchor, iterations), positional as in cv2; dst null allocates.
export function erode(
  src: Mat,
  kernel: Mat,
  dst: Mat | null,
  anchor: [number, number],
  iterations: number,
): Mat {
  const cv = openCv();
  const out = dst ?? track(new cv.Mat());
  cv.erode(
    src,
    out,
    kernel,
    new cv.Point(anchor[0], anchor[1]),
    iterations,
    BORDER_CONSTANT,
    new cv.Scalar(Number.POSITIVE_INFINITY),
  );
  return out;
}

// Image slice src[y0:y1, x0:x1] (numpy order: rows first). Bounds must already lie inside src.
// A copy, not a view: OpenCV.js Mat.data on an ROI reads the parent buffer, so later .data reads would be wrong.
export function crop(src: Mat, y0: number, y1: number, x0: number, x1: number): Mat {
  const cv = openCv();
  const view = roi(src, x0, y0, x1 - x0, y1 - y0);
  const copy = track(new cv.Mat());
  view.copyTo(copy);
  return copy;
}

// cv2.subtract(src1, src2): saturating, as cv2 (not numpy wrap-around).
export function subtract(src1: Mat, src2: Mat): Mat {
  const cv = openCv();
  const dst = track(new cv.Mat());
  cv.subtract(src1, src2, dst);
  return dst;
}

export function Canny(image: Mat, threshold1: number, threshold2: number): Mat {
  const cv = openCv();
  const edges = track(new cv.Mat());
  cv.Canny(image, edges, threshold1, threshold2);
  return edges;
}

// Returns [contours, hierarchy] as cv2 does; each contour is a Mat owned by the enclosing scope.
export function findContours(image: Mat, mode: number, method: number): [Mat[], Mat] {
  const cv = openCv();
  const contours = new cv.MatVector();
  const hierarchy = track(new cv.Mat());
  cv.findContours(image, contours, hierarchy, mode, method);
  const list: Mat[] = [];
  for (let index = 0; index < contours.size(); index += 1) {
    list.push(track(contours.get(index).clone()));
  }
  contours.delete();
  return [list, hierarchy];
}

export function convexHull(points: Points): Mat {
  const cv = openCv();
  const hull = track(new cv.Mat());
  cv.convexHull(toPointMat(points), hull, false, true);
  return hull;
}

export function contourArea(contour: Points): number {
  return openCv().contourArea(toPointMat(contour), false);
}

// cv2.minAreaRect: ((cx, cy), (width, height), angle). The angle convention matches cv2 5.0.0.
export interface RotatedRect {
  center: Point;
  size: [number, number];
  angle: number;
}

export function minAreaRect(points: Points): RotatedRect {
  const rect = openCv().minAreaRect(toPointMat(points));
  return {
    center: [rect.center.x, rect.center.y],
    size: [rect.size.width, rect.size.height],
    angle: rect.angle,
  };
}

// cv2.boxPoints: the four corners in cv2's order. OpenCV.js returns {x, y} objects.
export function boxPoints(rect: RotatedRect): Point[] {
  const cv = openCv();
  const corners = cv.boxPoints(
    new cv.RotatedRect(
      new cv.Point(rect.center[0], rect.center[1]),
      new cv.Size(rect.size[0], rect.size[1]),
      rect.angle,
    ),
  );
  return corners.map((corner): Point => [corner.x, corner.y]);
}

// cv2.boundingRect: (x, y, width, height) of the upright box around the points.
export function boundingRect(points: Points): [number, number, number, number] {
  const rect = openCv().boundingRect(toPointMat(points));
  return [rect.x, rect.y, rect.width, rect.height];
}

export function arcLength(curve: Points, closed: boolean): number {
  return openCv().arcLength(toPointMat(curve), closed);
}

export function approxPolyDP(curve: Points, epsilon: number, closed: boolean): Mat {
  const cv = openCv();
  const approx = track(new cv.Mat());
  cv.approxPolyDP(toPointMat(curve), approx, epsilon, closed);
  return approx;
}

export function getPerspectiveTransform(src: Points, dst: Points): Mat {
  return track(openCv().getPerspectiveTransform(toPointMat(src), toPointMat(dst)));
}

export function warpPerspective(
  src: Mat,
  transform: Mat,
  dsize: number[],
  dst: Mat | null,
  flags: number,
): Mat {
  const cv = openCv();
  const out = dst ?? track(new cv.Mat());
  cv.warpPerspective(
    src,
    out,
    transform,
    new cv.Size(dsize[0] ?? 0, dsize[1] ?? 0),
    flags,
  );
  return out;
}

export function matchTemplate(image: Mat, templ: Mat, method: number): Mat {
  const cv = openCv();
  const result = track(new cv.Mat());
  cv.matchTemplate(image, templ, result, method);
  return result;
}

// Four channel values, as cv2.mean returns them.
export function mean(src: Mat, mask: Mat | null): [number, number, number, number] {
  const cv = openCv();
  const values = mask === null ? cv.mean(src) : cv.mean(src, mask);
  return [values[0] ?? 0, values[1] ?? 0, values[2] ?? 0, values[3] ?? 0];
}

// OpenCV.js Point and Scalar are plain JS values; only MatVector is a heap object to free.
function withMatVector<R>(contours: Mat[], body: (vector: CvTypes.MatVector) => R): R {
  const cv = openCv();
  const vector = new cv.MatVector();
  try {
    for (const contour of contours) {
      vector.push_back(contour);
    }
    return body(vector);
  } finally {
    vector.delete();
  }
}

function scalarOf(cv: OpenCv, color: number[]): CvTypes.Scalar {
  const [c0 = 0, c1 = 0, c2 = 0, c3 = 0] = color;
  return new cv.Scalar(c0, c1, c2, c3);
}

// Drawing functions paint onto img in place and return it, as cv2 does.
export function rectangle(
  img: Mat,
  pt1: Point,
  pt2: Point,
  color: number[],
  thickness = 1,
  lineType = LINE_8,
): Mat {
  const cv = openCv();
  cv.rectangle(
    img,
    new cv.Point(pt1[0], pt1[1]),
    new cv.Point(pt2[0], pt2[1]),
    scalarOf(cv, color),
    thickness,
    lineType,
    0,
  );
  return img;
}

export function line(
  img: Mat,
  pt1: Point,
  pt2: Point,
  color: number[],
  thickness = 1,
  lineType = LINE_8,
): Mat {
  const cv = openCv();
  cv.line(
    img,
    new cv.Point(pt1[0], pt1[1]),
    new cv.Point(pt2[0], pt2[1]),
    scalarOf(cv, color),
    thickness,
    lineType,
    0,
  );
  return img;
}

export function arrowedLine(
  img: Mat,
  pt1: Point,
  pt2: Point,
  color: number[],
  thickness: number,
  lineType: number,
  shift: number,
  tipLength: number,
): Mat {
  const cv = openCv();
  cv.arrowedLine(
    img,
    new cv.Point(pt1[0], pt1[1]),
    new cv.Point(pt2[0], pt2[1]),
    scalarOf(cv, color),
    thickness,
    lineType,
    shift,
    tipLength,
  );
  return img;
}

export function drawContours(
  image: Mat,
  contours: Mat[],
  contourIdx: number,
  color: number[],
  thickness = 1,
  lineType = LINE_8,
): Mat {
  const cv = openCv();
  const colour = scalarOf(cv, color);
  withMatVector(contours, (vector) => {
    cv.drawContours(image, vector, contourIdx, colour, thickness, lineType);
  });
  return image;
}

export function putText(
  img: Mat,
  text: string,
  org: Point,
  fontFace: number,
  fontScale: number,
  color: number[],
  thickness = 1,
  lineType = LINE_8,
): Mat {
  const cv = openCv();
  cv.putText(
    img,
    text,
    new cv.Point(org[0], org[1]),
    fontFace,
    fontScale,
    scalarOf(cv, color),
    thickness,
    lineType,
    false,
  );
  return img;
}

// Returns a new Mat, as cv2.addWeighted does for dst=None.
export function addWeighted(
  src1: Mat,
  alpha: number,
  src2: Mat,
  beta: number,
  gamma: number,
): Mat {
  const cv = openCv();
  const dst = track(new cv.Mat());
  cv.addWeighted(src1, alpha, src2, beta, gamma, dst, -1);
  return dst;
}

// cv2.calcHist(images, channels, mask, histSize, ranges) for one 8-bit channel: a 256 x 1 float Mat.
export function calcHist(
  images: Mat[],
  channels: number[],
  mask: Mat | null,
  histSize: number[],
  ranges: number[],
): Mat {
  const cv = openCv();
  const vector = new cv.MatVector();
  const hist = track(new cv.Mat());
  try {
    for (const image of images) {
      vector.push_back(image);
    }
    cv.calcHist(vector, channels, mask ?? new cv.Mat(), hist, histSize, ranges, false);
  } finally {
    vector.delete();
  }
  return hist;
}

// cv2.convertScaleAbs(src, alpha=, beta=): saturated absolute values of src * alpha + beta.
export function convertScaleAbs(src: Mat, alpha: number, beta: number): Mat {
  const cv = openCv();
  const dst = track(new cv.Mat());
  cv.convertScaleAbs(src, dst, alpha, beta);
  return dst;
}

// cv2.minMaxLoc(src): [minVal, maxVal, minLoc, maxLoc], locations as [x, y]; the first extreme in
// row-major order, as cv2 reports it.
export function minMaxLoc(
  src: Mat,
): [number, number, [number, number], [number, number]] {
  const cv = openCv();
  const mask = track(new cv.Mat());
  const result = cv.minMaxLoc(src, mask);
  return [
    result.minVal,
    result.maxVal,
    [result.minLoc.x, result.minLoc.y],
    [result.maxLoc.x, result.maxLoc.y],
  ];
}

// np.amin(image) / np.amax(image): over every element, so every channel counts.
export function amin(image: Mat): number {
  if (image.data.length === 0) {
    throw new RangeError("zero-size array to reduction operation minimum");
  }
  let smallest = image.data[0] ?? 0;
  for (const value of image.data) {
    smallest = Math.min(smallest, value);
  }
  return smallest;
}

export function amax(image: Mat): number {
  if (image.data.length === 0) {
    throw new RangeError("zero-size array to reduction operation maximum");
  }
  let largest = image.data[0] ?? 0;
  for (const value of image.data) {
    largest = Math.max(largest, value);
  }
  return largest;
}

// cv2.LUT(src, lut): lut is a 256 x 1 uint8 table, built with np.array(rows, "uint8").
export function LUT(src: Mat, lut: PointArray): Mat {
  const cv = openCv();
  const table = track(
    cv.matFromArray(lut.rows.length, 1, cv.CV_8UC1, Uint8Array.from(lut.rows.flat())),
  );
  const dst = track(new cv.Mat());
  cv.LUT(src, table, dst);
  return dst;
}

// cv2.copyMakeBorder(src, top, bottom, left, right, borderType, dst, value). cv2 reads the value
// from the eighth argument only when dst is None, so the port passes None there.
export function copyMakeBorder(
  src: Mat,
  top: number,
  bottom: number,
  left: number,
  right: number,
  borderType: number,
  _dst: null,
  value: number,
): Mat {
  const cv = openCv();
  const dst = track(new cv.Mat());
  cv.copyMakeBorder(
    src,
    dst,
    top,
    bottom,
    left,
    right,
    borderType,
    new cv.Scalar(value, 0, 0, 0),
  );
  return dst;
}

// cv2.rotate(src, rotateCode): quarter turns; the codes are cv2's ROTATE_* values.
export function rotate(src: Mat, rotateCode: number): Mat {
  const cv = openCv();
  const dst = track(new cv.Mat());
  cv.rotate(src, dst, rotateCode);
  return dst;
}

// One [x, y] pair from a row; a missing coordinate reads as 0 (rows always hold two).
function pairOf(row: number[]): [number, number] {
  const [x = 0, y = 0] = row;
  return [x, y];
}

// numpy.squeeze of a contour Mat (CV_32SC2, one row per boundary point) as int32 rows.
export function squeeze(points: Points): PointArray {
  if (!("dtype" in points)) {
    const rows: number[][] = [];
    const flat = Array.from(points.data32S);
    for (let index = 0; index + 1 < flat.length; index += 2) {
      rows.push([flat[index] ?? 0, flat[index + 1] ?? 0]);
    }
    return { rows, dtype: "int32" };
  }
  return points;
}

// The [x, y] pairs of any point input, as numbers (point_arrays.point_pairs).
export function pointPairs(points: Points): Point[] {
  const rows = "dtype" in points ? points.rows : squeeze(points).rows;
  return rows.map((row) => pairOf(row));
}

// np.intp cast: truncates toward zero, as numpy does (point_arrays.int_pairs).
export function intPairs(rows: number[][]): Point[] {
  return rows.map((row) => {
    const [x, y] = pairOf(row);
    return [Math.trunc(x), Math.trunc(y)];
  });
}

// np.asarray(..., dtype=np.float32): each coordinate rounded to float32 (point_arrays.float32_pairs).
export function float32Pairs(rows: number[][]): Point[] {
  return rows.map((row) => {
    const [x, y] = pairOf(row);
    return [Math.fround(x), Math.fround(y)];
  });
}

// OpenCV.js declares its constants as any; a checked read keeps the value typed.
export function openCvNumber(value: unknown, name: string): number {
  if (typeof value !== "number") {
    throw new TypeError(`OpenCV.js constant ${name} is not a number`);
  }
  return value;
}
