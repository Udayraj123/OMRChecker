#!/usr/bin/env node
/**
 * Mirror Pyodide wheels needed by the demo into pyodide/wheels/ for offline /
 * same-origin package loads. Optional: `npm run demo:prepare:offline`.
 */
import { createWriteStream, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { finished } from "node:stream/promises";
import { Readable } from "node:stream";
import { createRequire } from "node:module";
import { PACKAGES, PYODIDE_VERSION, pyodideCdnBase } from "./runtime_config.mjs";

const __dirname = dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const pkgDir = dirname(require.resolve("pyodide/package.json"));
const lock = JSON.parse(readFileSync(resolve(pkgDir, "pyodide-lock.json"), "utf8"));
const outDir = resolve(__dirname, "wheels");
const cdn = pyodideCdnBase(PYODIDE_VERSION);

mkdirSync(outDir, { recursive: true });

function resolvePackageKey(packages, name) {
  if (packages[name]) return name;
  const hyphen = name.replaceAll("_", "-");
  if (packages[hyphen]) return hyphen;
  const underscore = name.replaceAll("-", "_");
  if (packages[underscore]) return underscore;
  return null;
}

function collectNeeded() {
  const packages = lock.packages || {};
  const needed = new Set();
  const queue = [...PACKAGES];
  while (queue.length) {
    const name = queue.pop();
    const key = resolvePackageKey(packages, name);
    if (!key || needed.has(key)) continue;
    needed.add(key);
    const deps = packages[key].depends || [];
    for (const dep of deps) queue.push(dep);
  }
  return [...needed].sort();
}

async function download(fileName) {
  const url = `${cdn}${fileName}`;
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to download ${url}: ${response.status}`);
  }
  const target = resolve(outDir, fileName);
  const body = Readable.fromWeb(response.body);
  const output = createWriteStream(target);
  body.pipe(output);
  await finished(output);
  return fileName;
}

const needed = collectNeeded();
const files = [];
for (const name of needed) {
  const info = lock.packages[name];
  if (!info?.file_name) continue;
  process.stdout.write(`wheel ${info.file_name}… `);
  await download(info.file_name);
  files.push(info.file_name);
  console.log("ok");
}

writeFileSync(
  resolve(outDir, "pyodide-lock.json"),
  `${JSON.stringify(lock, null, 2)}\n`,
);
writeFileSync(
  resolve(outDir, "MIRROR.json"),
  `${JSON.stringify(
    {
      version: PYODIDE_VERSION,
      generatedAt: new Date().toISOString(),
      packages: needed,
      files,
      cdn,
    },
    null,
    2,
  )}\n`,
);
console.log(`Mirrored ${files.length} wheels → ${outDir}`);
