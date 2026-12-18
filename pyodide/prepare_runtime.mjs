#!/usr/bin/env node
/**
 * Copy the npm pyodide core into pyodide/runtime/ so the browser worker can
 * load it same-origin (importScripts/CDN is blocked in some embedded browsers).
 * Package wheels still come from the public CDN via packageBaseUrl.
 */
import { cpSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const __dirname = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const pkgJson = require("pyodide/package.json");
const srcDir = dirname(require.resolve("pyodide/package.json"));
const outDir = resolve(__dirname, "runtime");

const files = [
  "pyodide.js",
  "pyodide.mjs",
  "pyodide.asm.js",
  "pyodide.asm.mjs",
  "pyodide.asm.wasm",
  "python_stdlib.zip",
  "pyodide-lock.json",
  "package.json",
];

rmSync(outDir, { recursive: true, force: true });
mkdirSync(outDir, { recursive: true });

for (const name of files) {
  try {
    cpSync(resolve(srcDir, name), resolve(outDir, name));
  } catch (error) {
    if (name.endsWith(".asm.js")) {
      // Optional in some builds that only ship .asm.mjs.
      continue;
    }
    throw error;
  }
}

writeFileSync(
  resolve(outDir, "VERSION.json"),
  `${JSON.stringify(
    {
      version: pkgJson.version,
      source: "node_modules/pyodide",
      generatedAt: new Date().toISOString(),
    },
    null,
    2,
  )}\n`,
);

console.log(`Prepared pyodide runtime ${pkgJson.version} → ${outDir}`);
