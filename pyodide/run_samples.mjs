#!/usr/bin/env node
/**
 * Full gate + experimental Pyodide batch.
 * - Gate cases: compare answer columns to ts/fixtures/oracle
 * - Experimental: run_directory / run_sheet; success = no exception
 * - Uses evaluation.json when present (scores in output)
 *
 * Usage:
 *   npm run batch
 *   OMR_BATCH_LIMIT=3 npm run batch          # first N gate sheets only
 *   OMR_BATCH_SKIP_EXPERIMENTAL=1 npm run batch
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseCsv } from "./csv_parse.mjs";
import { createOmrPyodide, PYODIDE_VERSION } from "./load_runtime.mjs";
import {
  MEMFS_BATCH_OUT,
  MEMFS_REPO_ROOT,
} from "./runtime_config.mjs";
import { SAMPLE_CASES_PATH } from "./sample_resolve.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");
const SAMPLE_CASES = SAMPLE_CASES_PATH;
const CASES_EXTRA = resolve(__dirname, "cases.json");
const ORACLE_DIR = resolve(REPO_ROOT, "ts/fixtures/oracle");
const REPORT_PATH = resolve(__dirname, "last_batch_report.json");

function envFlag(name) {
  const value = (process.env[name] || "").trim().toLowerCase();
  return value === "1" || value === "true" || value === "yes";
}

function envPositiveInt(name) {
  const raw = (process.env[name] || "").trim();
  if (!raw) return null;
  const value = Number(raw);
  if (!Number.isInteger(value) || value < 1) {
    throw new Error(`${name} must be a positive integer, got ${JSON.stringify(raw)}`);
  }
  return value;
}

function loadOracle(oracleName) {
  const path = resolve(ORACLE_DIR, `${oracleName}.csv`);
  if (!existsSync(path)) return null;
  const rows = parseCsv(readFileSync(path, "utf8"));
  return Object.fromEntries(rows.map((r) => [r.file_id, r]));
}

function compareResponse(oracleRow, response) {
  if (!oracleRow) {
    return [{ key: "file_id", expected: "(missing oracle row)", actual: "" }];
  }
  const skip = new Set(["file_id", "score", "input_path", "output_path"]);
  const mismatches = [];
  for (const [key, expected] of Object.entries(oracleRow)) {
    if (skip.has(key)) continue;
    const actual = response[key] ?? "";
    if (String(actual) !== String(expected)) {
      mismatches.push({ key, expected, actual: String(actual) });
    }
  }
  return mismatches;
}

function pyNoneOrStr(value) {
  return value == null ? "None" : JSON.stringify(value);
}

async function main() {
  const gateCases = JSON.parse(readFileSync(SAMPLE_CASES, "utf8"));
  const extra = JSON.parse(readFileSync(CASES_EXTRA, "utf8"));
  const batchLimit = envPositiveInt("OMR_BATCH_LIMIT");
  const skipExperimental = envFlag("OMR_BATCH_SKIP_EXPERIMENTAL");
  const experimentalCases = skipExperimental ? [] : extra.experimental;

  console.log(
    `Loading Pyodide; gate=${gateCases.length} cases, experimental=${experimentalCases.length}` +
      (batchLimit ? `, limit=${batchLimit} sheets` : "") +
      (skipExperimental ? ", experimental skipped" : ""),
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
  pyodide.FS.mkdirTree(MEMFS_BATCH_OUT);
  pyodide.FS.writeFile(
    `${MEMFS_REPO_ROOT}/pyodide/bootstrap.py`,
    readFileSync(resolve(__dirname, "bootstrap.py")),
  );

  await pyodide.runPythonAsync(`
import logging, sys
logging.disable(logging.INFO)
sys.path[:0] = [${JSON.stringify(`${MEMFS_REPO_ROOT}/pyodide`)}, ${JSON.stringify(MEMFS_REPO_ROOT)}]
from bootstrap import install_stubs, run_sheet, run_directory, capabilities
install_stubs()
CAPS = capabilities()
`);
  const caps = pyodide.globals.get("CAPS").toJs({ dict_converter: Object.fromEntries });
  console.log("capabilities:", JSON.stringify(caps));

  const results = [];
  let pass = 0;
  let fail = 0;
  let error = 0;

  // --- Gate samples (oracle parity) ---
  let sheetBudget = batchLimit;
  gateLoop: for (const sample of gateCases) {
    const sampleRoot = `${MEMFS_REPO_ROOT}/samples/${sample.sampleDir}`;
    const hostSample = resolve(REPO_ROOT, "samples", sample.sampleDir);
    const templateJson = `${sampleRoot}/template.json`;
    const configJson = existsSync(resolve(hostSample, "config.json"))
      ? `${sampleRoot}/config.json`
      : null;
    const evaluationJson = existsSync(resolve(hostSample, "evaluation.json"))
      ? `${sampleRoot}/evaluation.json`
      : null;
    const oracleById = loadOracle(sample.oracle);

    for (const imageRel of sample.images) {
      if (sheetBudget != null && sheetBudget <= 0) {
        break gateLoop;
      }
      if (sheetBudget != null) {
        sheetBudget -= 1;
      }
      const image = `${sampleRoot}/${imageRel}`;
      const label = `gate:${sample.name} :: ${imageRel}`;
      const outDir = `${MEMFS_BATCH_OUT}/gate/${sample.oracle}`;
      pyodide.FS.mkdirTree(outDir);
      const started = performance.now();
      let parsed = null;
      let errMsg = null;
      try {
        const raw = await pyodide.runPythonAsync(`
import json
out = run_sheet(
    repo_root=${JSON.stringify(MEMFS_REPO_ROOT)},
    image=${JSON.stringify(image)},
    template_json=${JSON.stringify(templateJson)},
    config_json=${pyNoneOrStr(configJson)},
    evaluation_json=${pyNoneOrStr(evaluationJson)},
    output_dir=${JSON.stringify(outDir)},
)
json.dumps(out)
`);
        parsed = JSON.parse(raw);
      } catch (err) {
        errMsg = String(err.message ?? err);
      }
      const ms = performance.now() - started;
      if (errMsg) {
        error += 1;
        results.push({ label, status: "error", ms, error: errMsg.split("\n")[0] });
        console.log(`ERROR  ${(ms / 1000).toFixed(2)}s  ${label}`);
        continue;
      }
      const mismatches = compareResponse(oracleById?.[parsed.file_id], parsed.response);
      if (mismatches.length === 0) {
        pass += 1;
        results.push({
          label,
          status: "pass",
          ms,
          score: parsed.score,
          fileId: parsed.file_id,
        });
        const scoreBit =
          parsed.score == null ? "" : `  score=${parsed.score}`;
        console.log(`PASS   ${(ms / 1000).toFixed(2)}s  ${label}${scoreBit}`);
      } else {
        fail += 1;
        results.push({
          label,
          status: "fail",
          ms,
          mismatches: mismatches.slice(0, 5),
        });
        console.log(
          `FAIL   ${(ms / 1000).toFixed(2)}s  ${label}  (${mismatches.length} cols)`,
        );
      }
    }
  }

  // --- Experimental directory runs (no oracle; must not throw for all sheets) ---
  for (const sample of experimentalCases) {
    const sampleDir = `${MEMFS_REPO_ROOT}/samples/${sample.sampleDir}`;
    const label = `exp:${sample.name}`;
    const outDir = `${MEMFS_BATCH_OUT}/exp/${sample.name.replaceAll("/", "_")}`;
    pyodide.FS.mkdirTree(outDir);
    const started = performance.now();
    let parsed = null;
    let errMsg = null;
    try {
      const raw = await pyodide.runPythonAsync(`
import json
out = run_directory(
    repo_root=${JSON.stringify(MEMFS_REPO_ROOT)},
    sample_dir=${JSON.stringify(sampleDir)},
    output_dir=${JSON.stringify(outDir)},
    include_checked_png=False,
)
thrown = [s for s in out["sheets"] if "error" in s]
undetected = [
    s for s in out["sheets"]
    if "error" not in s and s.get("error_code") is not None
]
ok = [
    s for s in out["sheets"]
    if "error" not in s and s.get("error_code") is None
]
json.dumps({
    "sheet_count": out["sheet_count"],
    "thrown": thrown,
    "undetected": [{"file_id": s["file_id"], "error_code": s.get("error_code")} for s in undetected],
    "ok_count": len(ok),
})
`);
      parsed = JSON.parse(raw);
    } catch (err) {
      errMsg = String(err.message ?? err);
    }
    const ms = performance.now() - started;
    if (errMsg) {
      error += 1;
      results.push({ label, status: "error", ms, error: errMsg.split("\n")[0] });
      console.log(`ERROR  ${(ms / 1000).toFixed(2)}s  ${label}`);
      continue;
    }
    const problemCount = parsed.thrown.length + parsed.undetected.length;
    if (problemCount === 0 && parsed.sheet_count > 0) {
      pass += 1;
      results.push({
        label,
        status: "pass",
        ms,
        sheetCount: parsed.sheet_count,
      });
      console.log(
        `PASS   ${(ms / 1000).toFixed(2)}s  ${label}  (${parsed.sheet_count} sheets)`,
      );
    } else if (parsed.sheet_count === 0) {
      fail += 1;
      results.push({ label, status: "fail", ms, error: "no sheets found" });
      console.log(`FAIL   ${(ms / 1000).toFixed(2)}s  ${label}  (no sheets)`);
    } else {
      fail += 1;
      results.push({
        label,
        status: "fail",
        ms,
        sheetCount: parsed.sheet_count,
        thrown: parsed.thrown.slice(0, 3),
        undetected: parsed.undetected.slice(0, 3),
      });
      console.log(
        `FAIL   ${(ms / 1000).toFixed(2)}s  ${label}  (${problemCount}/${parsed.sheet_count} bad; ok=${parsed.ok_count})`,
      );
      for (const e of parsed.thrown.slice(0, 2)) {
        console.log(`         throw ${e.file_id}: ${e.error}`);
      }
      for (const e of parsed.undetected.slice(0, 2)) {
        console.log(`         undetected ${e.file_id}: code=${e.error_code}`);
      }
    }
  }

  const allMs = results.map((r) => r.ms);
  const warmMs = allMs.slice(1);
  const passMs = results.filter((r) => r.status === "pass").map((r) => r.ms);
  const avg = (xs) => xs.reduce((s, x) => s + x, 0) / Math.max(xs.length, 1);

  const summary = {
    sheetsOrDirs: results.length,
    pass,
    fail,
    error,
    avgAllSec: avg(allMs) / 1000,
    avgWarmSec: warmMs.length ? avg(warmMs) / 1000 : null,
    avgPassSec: passMs.length ? avg(passMs) / 1000 : null,
    firstSec: allMs[0] / 1000,
    capabilities: caps,
    excluded: extra.excluded,
  };

  console.log("\n=== Summary ===");
  console.log(
    `items: ${results.length}  pass=${pass}  fail=${fail}  error=${error}`,
  );
  console.log(`avg (all):  ${summary.avgAllSec.toFixed(2)}s`);
  if (summary.avgWarmSec != null) {
    console.log(`avg (warm): ${summary.avgWarmSec.toFixed(2)}s`);
  }
  if (summary.avgPassSec != null) {
    console.log(`avg (pass): ${summary.avgPassSec.toFixed(2)}s`);
  }
  console.log(`first:      ${summary.firstSec.toFixed(2)}s`);
  console.log(`excluded:   ${extra.excluded.map((e) => e.sampleDir).join(", ")}`);

  writeFileSync(
    REPORT_PATH,
    `${JSON.stringify({ summary, results }, null, 2)}\n`,
  );
  console.log(`Wrote ${REPORT_PATH}`);

  process.exitCode = error + fail > 0 ? 1 : 0;
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
