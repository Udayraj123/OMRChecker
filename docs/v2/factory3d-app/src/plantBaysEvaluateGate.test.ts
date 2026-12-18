/**
 * Evaluate bay gate — show when output locates to evaluate, not only evaluation*.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { sampleHasEvaluation } from "@factory3d/plant_bays.js";

const samplesRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../samples/factory",
);

function loadNdjson(fileName: string): Record<string, unknown>[] {
  const text = readFileSync(path.join(samplesRoot, fileName), "utf8");
  return text
    .trim()
    .split("\n")
    .filter(Boolean)
    .map((line: string) => JSON.parse(line) as Record<string, unknown>);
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

  it("is true for output_generation locate (no evaluation.json)", () => {
    expect(
      sampleHasEvaluation([
        {
          kind: "omr.file.process.located",
          attrs: { bay: "evaluate", junction: "output_generation" },
        },
      ]),
    ).toBe(true);
  });

  it("is true for 1-mobile-camera (output locate, no evaluation*)", () => {
    const events = loadNdjson("1-mobile-camera.ndjson");
    expect(
      events.some((event) =>
        String(event.kind || "").startsWith("omr.file.evaluation"),
      ),
    ).toBe(false);
    expect(sampleHasEvaluation(events)).toBe(true);
  });
});
