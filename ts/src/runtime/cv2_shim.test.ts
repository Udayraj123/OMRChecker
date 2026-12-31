// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Shim gates: constants match OpenCV.js, cv2-shaped returns, Mat lifetimes, and point arrays.

import assert from "node:assert/strict";
import { test } from "node:test";

import type { Mat } from "./cv2_shim.js";
import * as cv2 from "./cv2_shim.js";
import * as np from "./cv2_shim.js";
import { loadOpenCv, openCvNumber } from "../testing/test_support.js";

void test("shim constants equal the OpenCV.js values they stand for", async () => {
  const cv = await loadOpenCv();
  assert.deepEqual(
    {
      INTER_LINEAR: cv2.INTER_LINEAR,
      THRESH_TRUNC: cv2.THRESH_TRUNC,
      NORM_MINMAX: cv2.NORM_MINMAX,
      MORPH_RECT: cv2.MORPH_RECT,
      MORPH_CLOSE: cv2.MORPH_CLOSE,
      RETR_LIST: cv2.RETR_LIST,
      CHAIN_APPROX_SIMPLE: cv2.CHAIN_APPROX_SIMPLE,
      TM_CCOEFF_NORMED: cv2.TM_CCOEFF_NORMED,
      LINE_8: cv2.LINE_8,
      LINE_AA: cv2.LINE_AA,
      FONT_HERSHEY_SIMPLEX: cv2.FONT_HERSHEY_SIMPLEX,
    },
    {
      INTER_LINEAR: openCvNumber(cv.INTER_LINEAR, "INTER_LINEAR"),
      THRESH_TRUNC: openCvNumber(cv.THRESH_TRUNC, "THRESH_TRUNC"),
      NORM_MINMAX: openCvNumber(cv.NORM_MINMAX, "NORM_MINMAX"),
      MORPH_RECT: openCvNumber(cv.MORPH_RECT, "MORPH_RECT"),
      MORPH_CLOSE: openCvNumber(cv.MORPH_CLOSE, "MORPH_CLOSE"),
      RETR_LIST: openCvNumber(cv.RETR_LIST, "RETR_LIST"),
      CHAIN_APPROX_SIMPLE: openCvNumber(cv.CHAIN_APPROX_SIMPLE, "CHAIN_APPROX_SIMPLE"),
      TM_CCOEFF_NORMED: openCvNumber(cv.TM_CCOEFF_NORMED, "TM_CCOEFF_NORMED"),
      LINE_8: openCvNumber(cv.LINE_8, "LINE_8"),
      LINE_AA: openCvNumber(cv.LINE_AA, "LINE_AA"),
      FONT_HERSHEY_SIMPLEX: openCvNumber(
        cv.FONT_HERSHEY_SIMPLEX,
        "FONT_HERSHEY_SIMPLEX",
      ),
    },
  );
});

void test("threshold returns the cv2 pair (retval, dst) and truncates above the level", async () => {
  const cv = await loadOpenCv();
  const src = new cv.Mat(1, 2, cv.CV_8UC1);
  src.data.set([250, 100]);
  const [returned, dst] = cv2.withScope(() =>
    cv2.threshold(src, 210, 255, cv2.THRESH_TRUNC),
  );
  assert.equal(returned, 210);
  assert.deepEqual(Array.from(dst.data), [210, 100]);
  dst.delete();
  src.delete();
});

void test("findContours returns a contour list and hierarchy, as cv2 does", async () => {
  const cv = await loadOpenCv();
  const image = new cv.Mat(20, 20, cv.CV_8UC1, new cv.Scalar(0));
  image.roi(new cv.Rect(5, 5, 10, 10)).setTo(new cv.Scalar(255));
  const found = cv2.withScope(() => {
    const [contours, hierarchy] = cv2.findContours(
      image,
      cv2.RETR_LIST,
      cv2.CHAIN_APPROX_SIMPLE,
    );
    return { count: contours.length, rows: hierarchy.rows };
  });
  assert.equal(found.count, 1);
  assert.equal(found.rows, 1);
  image.delete();
});

void test("np.array point lists are accepted by the functions that need Mats", async () => {
  await loadOpenCv();
  const square = np.array(
    [
      [0, 0],
      [10, 0],
      [10, 10],
      [0, 10],
    ],
    np.int32,
  );
  assert.equal(
    cv2.withScope(() => cv2.contourArea(square)),
    100,
  );
  const transform = cv2.withScope(() =>
    cv2.getPerspectiveTransform(
      np.array(
        [
          [0, 0],
          [10, 0],
          [10, 10],
          [0, 10],
        ],
        np.float32,
      ),
      np.array(
        [
          [0, 0],
          [9, 0],
          [9, 9],
          [0, 9],
        ],
        np.float32,
      ),
    ),
  );
  assert.equal(transform.rows, 3);
  transform.delete();
});

void test("a Mat created outside withScope is refused, so no temporary can leak unseen", async () => {
  const cv = await loadOpenCv();
  const stray = new cv.Mat(2, 2, cv.CV_8UC1);
  assert.throws(() => cv2.resize(stray, [1, 1]), /withScope/);
  stray.delete();
});

void test("a Mat returned from withScope stays alive for the caller", async () => {
  const cv = await loadOpenCv();
  const source = new cv.Mat(4, 4, cv.CV_8UC1, new cv.Scalar(7));
  const resized = cv2.withScope(() => cv2.resize(source, [2, 2]));
  assert.equal(resized.rows, 2);
  assert.equal(resized.cols, 2);
  resized.delete();
  source.delete();
});

// Expected counts are cv2 5.0.0 results for the same inputs, measured in Python.
void test("drawing primitives paint the same pixels as cv2 (measured with cv2 5.0.0)", async () => {
  const cv = await loadOpenCv();
  const blank = (rows: number, cols: number): Mat =>
    cv.Mat.zeros(rows, cols, openCvNumber(cv.CV_8UC1, "CV_8UC1"));
  const ink = (mat: Mat): number => openCvNumber(cv.countNonZero(mat), "countNonZero");
  const square = cv.matFromArray(
    4,
    1,
    cv.CV_32SC2,
    Int32Array.from([1, 1, 8, 1, 8, 8, 1, 8]),
  );

  const rect = blank(10, 10);
  cv2.rectangle(rect, [1, 1], [8, 8], [255, 0, 0, 0], 1);
  assert.equal(ink(rect), 28);

  const filled = blank(10, 10);
  cv2.rectangle(filled, [2, 2], [7, 7], [255, 0, 0, 0], -1);
  assert.equal(ink(filled), 36);

  const segment = blank(10, 10);
  cv2.line(segment, [0, 0], [9, 9], [255, 0, 0, 0], 1);
  assert.equal(ink(segment), 10);

  const arrow = blank(20, 20);
  cv2.arrowedLine(arrow, [2, 2], [15, 15], [255, 0, 0, 0], 1, cv2.LINE_8, 0, 0.3);
  assert.equal(ink(arrow), 26);

  const contourFilled = blank(10, 10);
  cv2.drawContours(contourFilled, [square], -1, [255, 0, 0, 0], -1);
  assert.equal(ink(contourFilled), 64);

  const text = blank(40, 120);
  cv2.putText(text, "A", [5, 30], cv2.FONT_HERSHEY_SIMPLEX, 1, [255, 0, 0, 0], 2);
  assert.equal(ink(text), 249);

  const weighted = cv2.withScope(() => {
    const a = blank(4, 4);
    a.setTo(new cv.Scalar(100));
    const b = blank(4, 4);
    b.setTo(new cv.Scalar(50));
    return cv2.addWeighted(a, 0.5, b, 0.5, 0);
  });
  assert.equal(weighted.data[0], 75);
});

void test("subtract saturates at zero as cv2 does", async () => {
  const cv = await loadOpenCv();
  const left = new cv.Mat(1, 2, cv.CV_8UC1);
  const right = new cv.Mat(1, 2, cv.CV_8UC1);
  left.data.set([10, 200]);
  right.data.set([30, 50]);
  const diff = cv2.withScope(() => cv2.subtract(left, right));
  assert.deepEqual(Array.from(diff.data), [0, 150]);
  diff.delete();
  left.delete();
  right.delete();
});

void test("erode keeps a white image white at the edges (cv2 default border)", async () => {
  const cv = await loadOpenCv();
  const src = new cv.Mat(5, 5, cv.CV_8UC1);
  src.data.fill(255);
  const eroded = cv2.withScope(() =>
    cv2.erode(
      src,
      cv2.getStructuringElement(cv2.MORPH_RECT, [3, 3]),
      null,
      [-1, -1],
      2,
    ),
  );
  assert.ok(Array.from(eroded.data).every((value) => value === 255));
  eroded.delete();
  src.delete();
});

void test("GaussianBlur keeps a flat image flat", async () => {
  const cv = await loadOpenCv();
  const src = new cv.Mat(6, 6, cv.CV_8UC1);
  src.data.fill(77);
  const blurred = cv2.withScope(() => cv2.GaussianBlur(src, [5, 5], 0));
  assert.ok(Array.from(blurred.data).every((value) => value === 77));
  blurred.delete();
  src.delete();
});

// Oracle: cv2 5.0.0 (the Python env) on the same points, run once and pasted here.
void test("minAreaRect, boxPoints and boundingRect match cv2 for an axis-aligned and a tilted rectangle", async () => {
  await loadOpenCv();
  const measured = cv2.withScope(() => {
    const axis = np.array(
      [
        [0, 0],
        [10, 0],
        [10, 5],
        [0, 5],
      ],
      "int32",
    );
    const tilted = np.array(
      [
        [3, 1],
        [9, 2],
        [8, 7],
        [2, 6],
      ],
      "int32",
    );
    const axisRect = cv2.minAreaRect(axis);
    return {
      axisRect,
      axisCorners: cv2.boxPoints(axisRect),
      axisBox: cv2.boundingRect(axis),
      tiltedRect: cv2.minAreaRect(tilted),
      tiltedBox: cv2.boundingRect(tilted),
      tiltedCorners: cv2.boxPoints(cv2.minAreaRect(tilted)),
    };
  });
  assert.deepEqual(measured.axisRect.center, [5, 2.5]);
  assert.deepEqual(measured.axisRect.size, [5, 10]);
  assert.equal(measured.axisRect.angle, -90);
  assert.deepEqual(
    // Python gives -1.5e-16 for one corner; rounding keeps the sign of zero out of the comparison.
    measured.axisCorners.map((corner) => corner.map((value) => Math.round(value) || 0)),
    [
      [10, 5],
      [0, 5],
      [0, 0],
      [10, 0],
    ],
  );
  assert.deepEqual(measured.axisBox, [0, 0, 11, 6]);
  assert.ok(Math.abs(measured.tiltedRect.angle - -80.53767395019531) < 1e-9);
  assert.deepEqual(measured.tiltedBox, [2, 1, 8, 7]);
  const second = measured.tiltedCorners[1];
  assert.ok(second !== undefined);
  assert.ok(Math.abs(second[0] - 2) < 1e-9 && Math.abs(second[1] - 6) < 1e-9);
});

void test("LUT, copyMakeBorder and rotate match cv2 on the recorded oracle values", async () => {
  const cv = await loadOpenCv();
  const image = new cv.Mat(2, 4, cv.CV_8UC1);
  image.data.set([0, 64, 128, 255, 1, 2, 3, 4]);
  const table = Array.from({ length: 256 }, (_, level) => [255 - level]);
  const border = new cv.Mat(2, 2, cv.CV_8UC1);
  border.data.set([1, 2, 3, 4]);
  const turn = new cv.Mat(2, 3, cv.CV_8UC1);
  turn.data.set([1, 2, 3, 4, 5, 6]);
  const measured = cv2.withScope(() => {
    const inverted = cv2.LUT(image, cv2.array(table, "uint8"));
    const bordered = cv2.copyMakeBorder(
      border,
      1,
      0,
      0,
      1,
      cv2.BORDER_CONSTANT,
      null,
      255,
    );
    const clockwise = cv2.rotate(turn, 0);
    const halfTurn = cv2.rotate(turn, 1);
    return {
      inverted: Array.from(inverted.data),
      bordered: [bordered.rows, bordered.cols, Array.from(bordered.data)],
      clockwise: [clockwise.rows, clockwise.cols, Array.from(clockwise.data)],
      halfTurn: [halfTurn.rows, halfTurn.cols, Array.from(halfTurn.data)],
    };
  });
  // cv2: the table inverts each level; the border row and right column are 255; rotations as cv2.
  assert.deepEqual(measured.inverted, [255, 191, 127, 0, 254, 253, 252, 251]);
  assert.deepEqual(measured.bordered, [3, 3, [255, 255, 255, 1, 2, 255, 3, 4, 255]]);
  assert.deepEqual(measured.clockwise, [3, 2, [4, 1, 5, 2, 6, 3]]);
  assert.deepEqual(measured.halfTurn, [2, 3, [6, 5, 4, 3, 2, 1]]);
  assert.equal(cv2.BORDER_CONSTANT, cv.BORDER_CONSTANT);
  image.delete();
  border.delete();
  turn.delete();
});

void test("squeeze, pointPairs, intPairs and float32Pairs match numpy on cv2 contours", async () => {
  const cv = await loadOpenCv();
  // Same 7x7 block as the Python oracle: one contour of four corners.
  const image = new cv.Mat(12, 12, cv.CV_8UC1, new cv.Scalar(0));
  cv.rectangle(image, new cv.Point(3, 2), new cv.Point(9, 8), new cv.Scalar(255), -1);
  const measured = cv2.withScope(() => {
    const [contours] = cv2.findContours(image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE);
    const contour = contours[0];
    if (contour === undefined) {
      throw new Error("the block has no contour");
    }
    return {
      squeezed: cv2.squeeze(contour).rows,
      pairs: cv2.pointPairs(contour),
      truncated: cv2.intPairs([[-1.7, 2.9]]),
      rounded: cv2.float32Pairs([[0.1, 1 / 3]]),
    };
  });
  // Oracle (cv2 5.0.0): squeeze gives the four corners, and the cast truncates toward zero.
  assert.deepEqual(measured.squeezed, [
    [3, 2],
    [3, 8],
    [9, 8],
    [9, 2],
  ]);
  assert.deepEqual(measured.pairs, measured.squeezed);
  assert.deepEqual(measured.truncated, [[-1, 2]]);
  assert.deepEqual(measured.rounded, [[Math.fround(0.1), Math.fround(1 / 3)]]);
  image.delete();
});

void test("crop returns pixels that read back correctly through .data (numpy slice is a copy-safe view)", async () => {
  const cv = await loadOpenCv();
  const sums = cv2.withScope(() => {
    const image = new cv.Mat(10, 12, cv.CV_8UC1, new cv.Scalar(0));
    cv.rectangle(image, new cv.Point(3, 2), new cv.Point(6, 4), new cv.Scalar(7), -1);
    const region = cv2.crop(image, 2, 6, 3, 9);
    const data = Array.from(region.data);
    return { total: data.reduce((a, b) => a + b, 0), length: data.length };
  });
  // The 4x6 region holds the 4x3 block of 7s at rows 2..3, cols 3..5: 12 * 7 = 84.
  assert.equal(sums.length, 24);
  assert.equal(sums.total, 84);
});
