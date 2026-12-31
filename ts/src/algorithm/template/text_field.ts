// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// OCR and barcode fields of the sheet chain: the zone crop, the single read and the field value.
// Python: TextFieldDetection.run_detection, BarcodeFieldDetection / OCRFieldDetection and
// TextFieldInterpretation. Hand-written glue; the threshold rule and the candidate filter are generated.

import { best_candidate, type TextCandidate } from "./detection/text_candidate.gen.js";
import { crop, type Mat } from "../../runtime/cv2_shim.js";
import { readBarcodeCandidates } from "../../runtime/zxing_reader.js";

export type TextDetectionType = "OCR" | "BARCODE_QR";

// A text block's single field: its label and the scan zone as four corners (top-left first).
export interface TextFieldBox {
  label: string;
  detectionType: TextDetectionType;
  rectangle: number[][];
}

// Python: BarcodeFieldDetection and OCRFieldDetection both call get_single_text_detection(..., 0.8).
export const TEXT_CONFIDENCE_THRESHOLD = 0.8;

// The readers the chain uses. Each takes the zone as an encoded PNG and returns every candidate.
export interface TextReaders {
  read(detectionType: TextDetectionType, png: Uint8Array): Promise<TextCandidate[]>;
}

// Barcodes read in the browser without any setup. OCR needs a model path (see createOcrTextReaders).
export const defaultTextReaders: TextReaders = {
  read: (detectionType, png) => {
    if (detectionType === "BARCODE_QR") {
      return readBarcodeCandidates(png);
    }
    return Promise.reject(
      new Error(
        "OCR reader is not configured: pass OCR TextReaders to the sheet chain",
      ),
    );
  },
};

// Barcodes through zxing, OCR through the given reader (created on first use by the caller).
export function textReadersWith(ocr: () => Promise<TextReaders>): TextReaders {
  return {
    read: async (detectionType, png) => {
      if (detectionType === "BARCODE_QR") {
        return defaultTextReaders.read(detectionType, png);
      }
      return (await ocr()).read(detectionType, png);
    },
  };
}

// Python TextFieldInterpretation: one detection gives the value; no detection gives the empty value.
export function fieldValueFrom(
  candidates: TextCandidate[],
  emptyValue: string,
): string {
  const best = best_candidate(candidates, TEXT_CONFIDENCE_THRESHOLD);
  return best === null ? emptyValue : best.text;
}

// A zone crop of the grey image, copied out of the scope. Python extract_image_from_zone_rectangle
// clips the zone to the image (int() of each corner, then the bounds), so the port does the same.
export interface ZoneCrop {
  label: string;
  detectionType: TextDetectionType;
  width: number;
  height: number;
  grey: Uint8Array;
}

// Must run inside withScope: the crop is a shim Mat.
export function cropZone(gray: Mat, field: TextFieldBox): ZoneCrop {
  const start = field.rectangle[0];
  const end = field.rectangle[2];
  const x0 = Math.max(0, Math.trunc(start?.[0] ?? 0));
  const y0 = Math.max(0, Math.trunc(start?.[1] ?? 0));
  const x1 = Math.min(gray.cols, Math.trunc(end?.[0] ?? 0));
  const y1 = Math.min(gray.rows, Math.trunc(end?.[1] ?? 0));
  if (x1 <= x0 || y1 <= y0) {
    throw new Error(`zone ${field.label} lies outside the image`);
  }
  const copy = crop(gray, y0, y1, x0, x1);
  return {
    label: field.label,
    detectionType: field.detectionType,
    width: copy.cols,
    height: copy.rows,
    grey: new Uint8Array(copy.data),
  };
}
