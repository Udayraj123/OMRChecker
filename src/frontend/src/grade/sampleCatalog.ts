import type { GradeSampleRef } from './types';

interface SampleCaseRow {
  name: string;
  sampleDir: string;
  images: string[];
}

/**
 * Load gate samples for Grade.
 *
 * Pyodide exclusions stay in `pyodide/cases.json` for the standalone demo /
 * batch runner; the production Grade catalog follows the TypeScript gate so
 * Server API can still offer every listed sample.
 */
export async function loadGradeSamples(
  baseUrl: string = '',
): Promise<GradeSampleRef[]> {
  const root = baseUrl.replace(/\/$/, '');
  const response = await fetch(`${root}/ts/fixtures/sample_cases.json`);
  if (!response.ok) {
    throw new Error('Failed to load sample_cases.json');
  }
  const cases = (await response.json()) as SampleCaseRow[];
  if (!Array.isArray(cases)) {
    throw new Error('sample_cases.json must be an array');
  }
  return cases.map((sample) => ({
    name: sample.name,
    sampleDir: sample.sampleDir,
    images: sample.images,
  }));
}
