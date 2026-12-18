/**
 * Resolve a gate sample from ts/fixtures/sample_cases.json.
 * Shared by Node smoke and the Playwright demo smoke.
 */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");
export const SAMPLE_CASES_PATH = resolve(
  REPO_ROOT,
  "ts/fixtures/sample_cases.json",
);

export function loadGateCases() {
  return JSON.parse(readFileSync(SAMPLE_CASES_PATH, "utf8"));
}

/**
 * @param {string} [wanted] sampleDir or name; empty → first gate case
 */
export function resolveGateSample(wanted = "") {
  const cases = loadGateCases();
  const key = String(wanted || "").trim();
  if (key) {
    const match = cases.find(
      (entry) => entry.sampleDir === key || entry.name === key,
    );
    if (!match) {
      throw new Error(
        `Sample ${JSON.stringify(key)} not found in ts/fixtures/sample_cases.json`,
      );
    }
    return match;
  }
  if (!cases.length) {
    throw new Error("ts/fixtures/sample_cases.json has no samples");
  }
  return cases[0];
}
