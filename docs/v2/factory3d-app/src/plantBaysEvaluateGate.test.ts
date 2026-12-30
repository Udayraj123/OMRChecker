/**
 * Evaluate bay gate — shown only when some sheet was scored.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { gunzipSync } from "node:zlib";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { sampleHasEvaluation } from "./domain/plantBays.ts";
import type { FactoryEvent } from "./types/index.ts";

const samplesRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../samples/factory",
);

function loadNdjson(fileName: string): FactoryEvent[] {
  const text = gunzipSync(
    readFileSync(path.join(samplesRoot, `${fileName}.gz`)),
  ).toString("utf8");
  return text
    .trim()
    .split("\n")
    .filter(Boolean)
    .map((line: string) => JSON.parse(line) as FactoryEvent);
}

describe("sampleHasEvaluation", () => {
  it("is false when the run never reaches evaluate", () => {
    expect(
      sampleHasEvaluation([
        {
          kind: "omr.file.process.located",
          attrs: { bay: "collector" },
        },
      ]),
    ).toBe(false);
  });

  it("is true for evaluation spans", () => {
    expect(
      sampleHasEvaluation([{ kind: "omr.file.evaluation.score_calculation" }]),
    ).toBe(true);
  });

  it("is false when outputs are only written, without evaluation", () => {
    expect(
      sampleHasEvaluation([
        { kind: "omr.file.output_generation.save_results" },
        {
          kind: "omr.file.process.located",
          attrs: { bay: "collector", junction: "output_generation" },
        },
      ]),
    ).toBe(false);
  });

  it("is false for 1-mobile-camera, which has no evaluation.json", () => {
    expect(sampleHasEvaluation(loadNdjson("1-mobile-camera.ndjson"))).toBe(false);
  });
});
