// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Gate for the template-driven chain on real samples: each image is decoded in TypeScript and its
// answers must equal the Python CSV committed under fixtures/oracle (D13 acceptance criterion).

import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import { resolve } from "node:path";

import { test } from "node:test";
import { parse } from "csv-parse/sync";
import deepmerge from "deepmerge";
import { PNG } from "pngjs";
import type { Mat } from "../../runtime/cv2_shim.js";

import type { Thresholding } from "./detection/bubbles_threshold/bubble_stage.js";
import {
  answersFromTemplateSheet,
  sheetSpecFrom,
  type SheetTemplate,
} from "./template_sheet.js";
import {
  type BubbleFieldType,
  loadValidatedLayout,
  type TemplateJson,
} from "./layout/template_loader.js";
import { loadEncodedGray, loadOpenCv } from "../../testing/test_support.js";
import { repoRoot, tsRoot } from "../../testing/paths.js";

interface SampleCase {
  name: string;
  sampleDir: string;
  images: string[];
  oracle: string;
  // Known per-image deviations are reported as todo with their columns; they do not fail the suite.
  todo?: Record<string, string>;
}

type CvModule = Awaited<ReturnType<typeof loadOpenCv>>;

const samplesRoot = resolve(repoRoot, "samples");
const fixturesRoot = resolve(tsRoot, "fixtures");
const CASES = JSON.parse(
  readFileSync(resolve(fixturesRoot, "sample_cases.json"), "utf8"),
) as SampleCase[];

const cvReady = loadOpenCv();
const builtinTypes = JSON.parse(
  readFileSync(
    resolve(tsRoot, "src/schemas/generated/bubble_field_types.json"),
    "utf8",
  ),
) as Record<string, BubbleFieldType>;
const defaultThresholding = JSON.parse(
  readFileSync(
    resolve(tsRoot, "src/schemas/generated/config_thresholding.json"),
    "utf8",
  ),
) as Thresholding;

function readOracle(name: string): Record<string, string>[] {
  return parse<Record<string, string>>(
    readFileSync(resolve(fixturesRoot, "oracle", `${name}.csv`), "utf8"),
    { columns: true, skip_empty_lines: true },
  );
}

// Python: ImageUtils.read_image_util with IMREAD_GRAYSCALE. PNG uses luma; JPEG uses libjpeg's Y channel (wasm/jpeg_gray).
async function grayFromPath(cv: CvModule, path: string) {
  const bytes = readFileSync(path);
  if (bytes.subarray(0, 4).toString("hex") !== "89504e47") {
    return loadEncodedGray(cv, path);
  }
  const png = PNG.sync.read(bytes);
  const mat = new cv.Mat(png.height, png.width, cv.CV_8UC1);
  for (let index = 0; index < png.width * png.height; index++) {
    const red = png.data[index * 4] ?? 0;
    const green = png.data[index * 4 + 1] ?? 0;
    const blue = png.data[index * 4 + 2] ?? 0;
    mat.data[index] = Math.round(0.299 * red + 0.587 * green + 0.114 * blue);
  }
  return mat;
}

// Python: CropOnMarkers reads its referenceImage relative to the template directory.
async function referencesFor(
  cv: CvModule,
  template: TemplateJson & SheetTemplate,
  sampleDir: string,
): Promise<Map<string, Mat>> {
  const references = new Map<string, Mat>();
  for (const processor of template.preProcessors ?? []) {
    const reference = processor.options?.referenceImage;
    if (processor.name === "CropOnMarkers" && typeof reference === "string") {
      references.set(reference, await grayFromPath(cv, resolve(sampleDir, reference)));
    }
  }
  return references;
}

// config.json may override thresholding per sample (Python: config merge over defaults).
function thresholdingFor(sampleDir: string): Thresholding {
  const configPath = resolve(sampleDir, "config.json");
  if (!existsSync(configPath)) {
    return defaultThresholding;
  }
  const config = JSON.parse(readFileSync(configPath, "utf8")) as {
    thresholding?: Partial<Thresholding>;
  };
  return deepmerge(defaultThresholding, config.thresholding ?? {});
}

for (const sample of CASES) {
  for (const image of sample.images) {
    const fileId = image.split("/").pop() ?? image;
    void test(
      `${sample.name}/${fileId} matches the Python CSV`,
      { todo: sample.todo?.[fileId] },
      async () => {
        const cv = await cvReady;
        const sampleDir = resolve(samplesRoot, sample.sampleDir);
        const template = JSON.parse(
          readFileSync(resolve(sampleDir, "template.json"), "utf8"),
        ) as TemplateJson & SheetTemplate;
        const layout = loadValidatedLayout(template, builtinTypes);
        const spec = sheetSpecFrom(template, thresholdingFor(sampleDir));
        const row = readOracle(sample.oracle).find((entry) => entry.file_id === fileId);
        assert.ok(row, `no oracle row for ${fileId}`);
        const raw = await grayFromPath(cv, resolve(sampleDir, image));
        const references = await referencesFor(cv, template, sampleDir);
        const { columns } = answersFromTemplateSheet(cv, raw, layout, spec, references);
        raw.delete();
        for (const reference of references.values()) {
          reference.delete();
        }
        const differing = [...columns]
          .filter(([column, value]) => value !== (row[column] ?? ""))
          .map(
            ([column, value]) => `${column}: ts=${value} python=${row[column] ?? ""}`,
          );
        assert.deepEqual(differing, [], fileId);
      },
    );
  }
}
