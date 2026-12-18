// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// OCR reader for the browser port: tesseract.js in place of EasyOCR. Hand-written adapter: it only
// calls the library, scales tesseract's 0-100 confidence to 0-1, and returns generated TextCandidates.
import type { TextReaders } from "../algorithm/template/text_field.js";
import { createWorker } from "tesseract.js";

import { TextCandidate } from "../algorithm/template/detection/text_candidate.gen.js";

export interface OcrReader {
  read(image: Blob | Buffer): Promise<TextCandidate[]>;
  terminate(): Promise<void>;
}

// tesseract.js reports confidence on 0-100; the shared candidate rules use 0-1 (EasyOCR's scale).
const PERCENT = 100;

// Browser builds serve the worker and the core from the demo; Node uses the installed package.
export interface OcrAssetPaths {
  workerPath: string;
  corePath: string;
}

export async function createOcrReader(
  langPath: string,
  assets?: OcrAssetPaths,
): Promise<OcrReader> {
  // The model is already on disk at langPath, so tesseract must not write its cache into the working directory.
  const worker = await createWorker("eng", 1, {
    langPath,
    gzip: true,
    cacheMethod: "none",
    ...assets,
  });
  return {
    read: async (image) => {
      const { data } = await worker.recognize(image, {}, { blocks: true });
      const words = (data.blocks ?? []).flatMap((block) =>
        block.paragraphs.flatMap((paragraph) =>
          paragraph.lines.flatMap((line) => line.words),
        ),
      );
      return words.map(
        (word) =>
          new TextCandidate(
            word.text,
            [
              [word.bbox.x0, word.bbox.y0],
              [word.bbox.x1, word.bbox.y0],
              [word.bbox.x1, word.bbox.y1],
              [word.bbox.x0, word.bbox.y1],
            ],
            [
              [word.bbox.x0, word.bbox.y0],
              [word.bbox.x1, word.bbox.y0],
              [word.bbox.x1, word.bbox.y1],
              [word.bbox.x0, word.bbox.y1],
            ],
            word.confidence / PERCENT,
          ),
      );
    },
    terminate: async () => {
      await worker.terminate();
    },
  };
}

// Text readers for the sheet chain: OCR zones are read through one tesseract worker, created on first use.
export async function createOcrTextReaders(
  langPath: string,
  assets?: OcrAssetPaths,
): Promise<TextReaders> {
  const reader = await createOcrReader(langPath, assets);
  return {
    read: async (detectionType, png) => {
      if (detectionType !== "OCR") {
        throw new Error(`OCR TextReaders cannot read ${detectionType} fields`);
      }
      return reader.read(Buffer.from(png));
    },
  };
}
