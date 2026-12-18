#!/usr/bin/env node
/**
 * Prove the Pyodide path reads host Python (bootstrap) instead of a stale bundle.
 * Expects pyodide/bootstrap.py to temporarily expose live_source_probe.
 */
import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createOmrPyodide, PYODIDE_VERSION } from "./load_runtime.mjs";
import { MEMFS_REPO_ROOT } from "./runtime_config.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(__dirname, "..");
const expected = process.env.OMR_LIVE_PROBE || "PYODIDE_LIVE_PROBE_OK";
const mustSeeProbe = process.env.OMR_EXPECT_LIVE_PROBE === "1";

const pyodide = await createOmrPyodide({
  packageCacheDir: resolve(__dirname, `.pyodide-cache-${PYODIDE_VERSION}`),
});
pyodide.FS.mkdirTree(`${MEMFS_REPO_ROOT}/pyodide`);
pyodide.FS.mount(
  pyodide.FS.filesystems.NODEFS,
  { root: REPO_ROOT },
  MEMFS_REPO_ROOT,
);
const bootstrap = readFileSync(resolve(__dirname, "bootstrap.py"), "utf8");
pyodide.FS.writeFile(`${MEMFS_REPO_ROOT}/pyodide/bootstrap.py`, bootstrap);

const capsJson = await pyodide.runPythonAsync(`
import json
import sys
sys.path[:0] = [${JSON.stringify(`${MEMFS_REPO_ROOT}/pyodide`)}, ${JSON.stringify(MEMFS_REPO_ROOT)}]
from bootstrap import capabilities
json.dumps(capabilities())
`);
const caps = JSON.parse(capsJson);
const probe = caps.live_source_probe;
console.log(
  `capabilities: python=${caps.python} opencv=${caps.opencv} probe=${JSON.stringify(probe)}`,
);
if (mustSeeProbe && probe !== expected) {
  console.error(
    `LIVE SOURCE CHECK FAILED: expected live_source_probe=${JSON.stringify(expected)} got ${JSON.stringify(probe)}`,
  );
  process.exit(1);
}
if (mustSeeProbe) {
  console.log(`LIVE SOURCE CHECK OK: live_source_probe=${probe}`);
}
