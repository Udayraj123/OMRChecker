#!/usr/bin/env node
/**
 * Node smoke: load Pyodide, mount the repo via NODEFS, run one gate sample.
 *
 * Usage:
 *   npm run smoke
 *   OMR_SMOKE_SAMPLE=community/dxuian npm run smoke
 */
import { existsSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseCsv } from "./csv_parse.mjs";
import { createOmrPyodide, PYODIDE_VERSION } from "./load_runtime.mjs";
import {
  MEMFS_REPO_ROOT,
  MEMFS_SMOKE_OUT,
} from "./runtime_config.mjs";
import { resolveGateSample } from "./sample_resolve.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");

function loadOracleRow(oraclePath, fileId) {
  const rows = parseCsv(readFileSync(oraclePath, "utf8"));
  if (!rows.length) {
    throw new Error(`Oracle CSV empty: ${oraclePath}`);
  }
  const match = rows.find((row) => row.file_id === fileId) || rows[0];
  return match;
}

function compareResponses(oracle, response) {
  const skip = new Set(["file_id", "score", "input_path", "output_path"]);
  const mismatches = [];
  for (const [key, expected] of Object.entries(oracle)) {
    if (skip.has(key)) continue;
    const actual = response[key] ?? "";
    if (String(actual) !== String(expected)) {
      mismatches.push({ key, expected, actual: String(actual) });
    }
  }
  return mismatches;
}

async function main() {
  const sample = resolveGateSample(process.env.OMR_SMOKE_SAMPLE || "");
  const imageRel = sample.images[0];
  if (!imageRel) {
    throw new Error(`Sample ${sample.sampleDir} has no images`);
  }
  const sampleRoot = `samples/${sample.sampleDir}`;
  const oracleName = sample.oracle || sample.sampleDir.split("/").pop();
  const oraclePath = resolve(REPO_ROOT, "ts/fixtures/oracle", `${oracleName}.csv`);
  const configRel = `${sampleRoot}/config.json`;
  const configJson = existsSync(resolve(REPO_ROOT, configRel))
    ? `${MEMFS_REPO_ROOT}/${configRel}`
    : null;

  console.log(
    `Loading Pyodide ${PYODIDE_VERSION} (smoke sample: ${sample.sampleDir})`,
  );
  const pyodide = await createOmrPyodide({
    packageCacheDir: resolve(__dirname, `.pyodide-cache-${PYODIDE_VERSION}`),
    messageCallback: (msg) => console.log(`  ${msg}`),
  });

  pyodide.FS.mkdirTree(MEMFS_REPO_ROOT);
  pyodide.FS.mount(
    pyodide.FS.filesystems.NODEFS,
    { root: REPO_ROOT },
    MEMFS_REPO_ROOT,
  );
  pyodide.FS.mkdirTree(MEMFS_SMOKE_OUT);

  const bootstrapSrc = readFileSync(resolve(__dirname, "bootstrap.py"), "utf8");
  pyodide.FS.writeFile(`${MEMFS_REPO_ROOT}/pyodide/bootstrap.py`, bootstrapSrc);

  console.log(`Running process_sheet on ${sampleRoot}/${imageRel}…`);
  const started = performance.now();
  const result = await pyodide.runPythonAsync(`
import json
import sys

sys.path[:0] = [${JSON.stringify(`${MEMFS_REPO_ROOT}/pyodide`)}, ${JSON.stringify(MEMFS_REPO_ROOT)}]
from bootstrap import run_sheet

out = run_sheet(
    repo_root=${JSON.stringify(MEMFS_REPO_ROOT)},
    image=${JSON.stringify(`${MEMFS_REPO_ROOT}/${sampleRoot}/${imageRel}`)},
    template_json=${JSON.stringify(`${MEMFS_REPO_ROOT}/${sampleRoot}/template.json`)},
    config_json=${configJson == null ? "None" : JSON.stringify(configJson)},
    output_dir=${JSON.stringify(MEMFS_SMOKE_OUT)},
)
json.dumps(out)
`);
  const elapsedMs = performance.now() - started;
  const parsed = JSON.parse(result);

  console.log(`Done in ${(elapsedMs / 1000).toFixed(2)}s`);
  console.log(JSON.stringify(parsed, null, 2));

  const oracle = loadOracleRow(oraclePath, parsed.file_id);
  const mismatches = compareResponses(oracle, parsed.response);
  if (mismatches.length === 0) {
    console.log(`\nPARITY: ${sample.sampleDir} matches oracle CSV columns.`);
    process.exitCode = 0;
  } else {
    console.error(`\nPARITY: ${mismatches.length} mismatched column(s):`);
    for (const row of mismatches) {
      console.error(
        `  ${row.key}: expected=${JSON.stringify(row.expected)} actual=${JSON.stringify(row.actual)}`,
      );
    }
    process.exitCode = 1;
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
