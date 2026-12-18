#!/usr/bin/env node
/**
 * Build src_manifest.json + src_bundle.zip for the browser worker.
 * One zip fetch replaces hundreds of per-file requests on cold start.
 */
import { createHash } from "node:crypto";
import {
  createWriteStream,
  existsSync,
  readdirSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { finished } from "node:stream/promises";
import { ZipFile } from "yazl";

const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(__dirname, "..");
const SRC = resolve(REPO, "src");

function walk(dir, out = []) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name);
    if (entry.isDirectory()) {
      if (
        entry.name === "__pycache__" ||
        entry.name === "tests" ||
        entry.name === "ml"
      ) {
        continue;
      }
      walk(full, out);
    } else if (entry.isFile() && entry.name.endsWith(".py")) {
      out.push(relative(REPO, full).split("\\").join("/"));
    }
  }
  return out;
}

const files = walk(SRC).sort();
const hash = createHash("sha256");
for (const rel of files) {
  hash.update(rel);
  hash.update("\0");
  hash.update(readFileSync(resolve(REPO, rel)));
  hash.update("\0");
}
const bootstrapRel = "pyodide/bootstrap.py";
hash.update(bootstrapRel);
hash.update("\0");
hash.update(readFileSync(resolve(REPO, bootstrapRel)));
const fingerprint = hash.digest("hex").slice(0, 16);

const manifestPath = resolve(__dirname, "src_manifest.json");
const zipPath = resolve(__dirname, "src_bundle.zip");
let generatedAt = new Date().toISOString();
if (existsSync(manifestPath)) {
  try {
    const previous = JSON.parse(readFileSync(manifestPath, "utf8"));
    if (
      previous?.fingerprint === fingerprint &&
      existsSync(zipPath) &&
      Array.isArray(previous.files) &&
      previous.files.length === files.length
    ) {
      console.log(
        `src_manifest unchanged (fp=${fingerprint}, ${files.length} files) — skipped rewrite`,
      );
      process.exit(0);
    }
    if (typeof previous?.generatedAt === "string") {
      generatedAt = previous.generatedAt;
    }
  } catch {
    /* rewrite below */
  }
}

const manifest = {
  generatedAt,
  fingerprint,
  bundle: "src_bundle.zip",
  files,
};
writeFileSync(manifestPath, `${JSON.stringify(manifest, null, 2)}\n`);

const zipfile = new ZipFile();
const output = createWriteStream(zipPath);
zipfile.outputStream.pipe(output);
for (const rel of files) {
  zipfile.addFile(resolve(REPO, rel), rel);
}
zipfile.addFile(resolve(REPO, bootstrapRel), bootstrapRel);
zipfile.end();
await finished(output);

console.log(
  `Wrote ${files.length} paths + bootstrap → ${manifestPath} / ${zipPath} (fp=${fingerprint})`,
);
